"""CPU regression tests for native file-backed PLE and patcher integration."""
import io
import sys
import threading
import types
import unittest
from unittest.mock import Mock,patch

try:
    import torch
except ImportError:
    torch=None


class NativeReaderTests(unittest.TestCase):
    def test_native_reader_uses_comfy_and_preserves_original_tensor(self):
        from qwen4.checkpoint_reader import checkpoint_reader
        memory=types.ModuleType("comfy.memory_management")
        memory.aimdo_enabled=True
        utils=types.ModuleType("comfy.utils")
        utils.load_safetensors=Mock()
        tensor=types.SimpleNamespace(shape=(2,3))
        utils.load_torch_file=Mock(return_value=({"weight":tensor},{"test":"metadata"}))
        comfy=types.ModuleType("comfy")
        comfy.memory_management=memory
        comfy.utils=utils
        with patch.dict(sys.modules,{"comfy":comfy,"comfy.memory_management":memory,"comfy.utils":utils}):
            with checkpoint_reader("test.safetensors",dynamic=True) as reader:
                self.assertEqual(list(reader.keys()),["weight"])
                self.assertIs(reader.get_tensor("weight"),tensor)
                self.assertEqual(reader.get_slice("weight").get_shape(),[2,3])
                self.assertEqual(reader.metadata(),{"test":"metadata"})
        utils.load_torch_file.assert_called_once_with("test.safetensors",safe_load=True,return_metadata=True)


class FakeHostBuffer:
    """Mimic the AIMDO API, including explicit unregistered decommit."""
    def __init__(self,size,prewarm,max_grow_size):
        assert size==prewarm==0
        self.capacity=max_grow_size
        self.size=0
        self.data=None

    def extend(self,size,register=True):
        assert not register
        assert size<=self.capacity
        self.size=size
        self.data=torch.empty(size,dtype=torch.uint8)

    def read_file_slice(self,f,offset,size,offset_unused=0,**kw):
        # Native takes the file offset positionally and destination offset
        # by keyword. Keep them distinct in the test adapter.
        raise AssertionError("Incorrect test adapter signature")

    def truncate(self,size,do_unregister=True):
        assert not do_unregister and size==0
        self.size=0
        self.data=None


# Same calling convention as the native HostBuffer.
def _read_file_slice(self,file_obj,file_offset,size,offset=0):
    file_obj.seek(file_offset)
    data=bytearray(file_obj.read(size))
    assert len(data)==size
    self.data[offset:offset+size].copy_(torch.frombuffer(data,dtype=torch.uint8))


FakeHostBuffer.read_file_slice=_read_file_slice


@unittest.skipIf(torch is None,"PyTorch unavailable")
class NativeHostTests(unittest.TestCase):
    def make_table(self):
        from qwen4.memory import CPUEmbeddingTable
        w=torch.arange(48,dtype=torch.int8).reshape(12,4)-24
        scale=torch.arange(1,13,dtype=torch.float32).reshape(12,1)/16
        # Different nonzero offsets, to detect bad block-relative addressing.
        file=io.BytesIO(b"header!"+w.numpy().tobytes()+b"pad"+scale.numpy().tobytes())
        lock=threading.Lock()
        for t,off in ((w,7),(scale,7+w.nbytes+3)):
            t.untyped_storage()._comfy_tensor_file_slice=types.SimpleNamespace(
                file_ref=file,lock=lock,offset=off,size=t.nbytes)
        return CPUEmbeddingTable(w,scale)

    def make_store(self):
        from qwen4.native_host import NativeEmbeddingStore
        table=self.make_table()
        # Three row blocks of 4 rows, 32 bytes each.
        store=NativeEmbeddingStore([table],FakeHostBuffer,lambda b:b.data,block_bytes=32)
        self.addCleanup(store.release,float("inf"))
        return table,store

    def test_exact_rows_partial_eviction_and_restore(self):
        table,store=self.make_store()
        self.assertEqual(len(store.blocks),3)
        self.assertEqual(store.capacity,96)
        ids=torch.tensor([[11,0,4,4,8,2]])
        expected=(table.weight.float()*table.scale).bfloat16()[ids]
        with patch("qwen4.native_host.available_bytes",return_value=1024):
            self.assertEqual(store.prepare(100,lambda:None),"native")
        self.assertEqual(store.committed,96)
        result=table.lookup(ids,"cpu",torch.bfloat16)
        torch.testing.assert_close(result,expected,rtol=0,atol=0)
        with store.use():
            self.assertEqual(store.release(1),0)
        self.assertEqual(store.release(1),32)
        self.assertEqual(store.committed,64)
        torch.testing.assert_close(table.lookup(ids,"cpu",torch.bfloat16),expected,rtol=0,atol=0)
        # Previously returned output is independent of the evicted buffer.
        torch.testing.assert_close(result,expected,rtol=0,atol=0)
        # Adaptive admission must not recopy blocks just evicted by another
        # model. The missing rows remain bit-identical through mmap backing.
        with patch.dict("os.environ",{"QWEN4_PLE_ADMISSION":"adaptive"}), \
             patch("qwen4.native_host.available_bytes",return_value=1024):
            self.assertEqual(store.prepare(100,lambda:None),"native_partial")
        self.assertEqual(store.committed,64)
        torch.testing.assert_close(table.lookup(ids,"cpu",torch.bfloat16),expected,rtol=0,atol=0)
        # The explicit eager/strict path still supports full restoration.
        with patch.dict("os.environ",{"QWEN4_PLE_ADMISSION":"eager"}), \
             patch("qwen4.native_host.available_bytes",return_value=1024):
            self.assertEqual(store.prepare(100,lambda:None),"native")
        self.assertEqual(store.release(float("inf")),96)
        torch.testing.assert_close(table.lookup(ids,"cpu",torch.bfloat16),expected,rtol=0,atol=0)

    def test_lazy_cold_admission_never_bulk_populates_and_rows_remain_exact(self):
        table,store=self.make_store()
        ids=torch.tensor([[11,0,4,4,8,2]])
        expected=(table.weight.float()*table.scale).bfloat16()[ids]
        with patch("qwen4.native_host.available_bytes") as available, \
             patch("qwen4.native_host.request_native_host_ram") as reclaim:
            self.assertEqual(store.prepare(100,lambda:None,lazy=True),"native_mapped")
            available.assert_not_called()
            reclaim.assert_not_called()
        self.assertEqual(store.committed,0)
        torch.testing.assert_close(table.lookup(ids,"cpu",torch.bfloat16),expected,rtol=0,atol=0)
        with patch("qwen4.native_host.available_bytes",side_effect=[140,140,108]), \
             patch("qwen4.native_host.request_native_host_ram"), \
             patch.dict("os.environ",{"QWEN4_PLE_ADMISSION":"eager"}):
            self.assertEqual(store.prepare(100,lambda:None,strict=False),"native_partial")
        self.assertEqual(store.committed,32)
        self.assertEqual(store.prepare(100,lambda:None,lazy=True),"native_partial")
        self.assertEqual(store.committed,32)
        torch.testing.assert_close(table.lookup(ids,"cpu",torch.bfloat16),expected,rtol=0,atol=0)

    def test_partial_admission_retains_committed_blocks_and_rechecks_reserve(self):
        table,store=self.make_store()
        # Initial whole-table target=196; enough for one block only.
        reclaim=Mock()
        with patch("qwen4.native_host.available_bytes",side_effect=[140,140,108]), \
             patch("qwen4.native_host.request_native_host_ram",reclaim):
            self.assertEqual(store.prepare(100,lambda:None),"native_partial")
        self.assertEqual(store.committed,32)
        self.assertEqual(reclaim.call_args.args[:2],(196,140))
        with patch("qwen4.native_host.available_bytes",return_value=140), \
             patch("qwen4.native_host.request_native_host_ram"), \
             self.assertRaisesRegex(RuntimeError,"could not admit"):
            store.prepare(lambda:200,lambda:None,strict=True)
        self.assertEqual(store.committed,32)

    def test_sparse_rows_match_mapped_and_resident_blocks(self):
        import os
        import tempfile
        from qwen4.sparse_ple import sparse_ple_context,file_identity
        from qwen4.native_host import NativeEmbeddingStore
        if not all(hasattr(os,n) for n in ("pread","posix_fadvise","POSIX_FADV_RANDOM")):
            self.skipTest("POSIX positional reads unavailable")
        table=self.make_table()
        original=table.weight.untyped_storage()._comfy_tensor_file_slice.file_ref
        ids=torch.tensor([[11,0,4,4,8,2]])
        expected=(table.weight.float()*table.scale).bfloat16()[ids]
        with tempfile.NamedTemporaryFile() as f:
            f.write(original.getvalue())
            f.flush()
            store=NativeEmbeddingStore([table],FakeHostBuffer,lambda b:b.data,block_bytes=32)
            self.addCleanup(store.release,float("inf"))
            identity=file_identity(os.stat(f.name))
            with sparse_ple_context(f.name,identity) as stats:
                torch.testing.assert_close(table.lookup(ids,"cpu",torch.bfloat16),expected,rtol=0,atol=0)
            self.assertEqual(stats["rows"],10)
            self.assertEqual(stats["payload_bytes"],40)
            self.assertGreaterEqual(stats["requested_bytes"],40)
            # Mixed native-resident + sparse rows remain bit-identical.
            with patch("qwen4.native_host.available_bytes",return_value=1024):
                store.prepare(0,lambda:None,strict=True)
            store.release(1)
            with sparse_ple_context(f.name,identity) as stats:
                torch.testing.assert_close(table.lookup(ids,"cpu",torch.bfloat16),expected,rtol=0,atol=0)
            self.assertEqual(stats["rows"],4)
            with self.assertRaisesRegex(RuntimeError,"checkpoint changed"):
                with sparse_ple_context(f.name,(*identity[:-1],identity[-1]+1)):
                    pass

    def test_generation_sparse_context_covers_prefill_worker_decode_and_cleanup(self):
        import os
        import tempfile
        from qwen4.runtime import Qwen4TextEncoder
        from qwen4.sparse_ple import current_sparse_rows,file_identity
        from qwen4.host_ple import PrefillPipeline
        if not all(hasattr(os,n) for n in ("pread","posix_fadvise","POSIX_FADV_RANDOM")):
            self.skipTest("POSIX positional reads unavailable")
        table,store=self.make_store()
        original=table.weight.untyped_storage()._comfy_tensor_file_slice.file_ref
        with tempfile.NamedTemporaryFile() as f:
            f.write(original.getvalue())
            f.flush()
            runtime=types.SimpleNamespace(transformer=types.SimpleNamespace(_qwen4_native_store=store),
                _qwen4_checkpoint_path=f.name,_qwen4_checkpoint_stat=file_identity(os.stat(f.name)))
            class Host:
                entries=[1]
                context_len=1
                def prepare_host(self,ids,previous):
                    self.reader=current_sparse_rows()
                    result=table.lookup(torch.tensor([ids]),"cpu",torch.bfloat16)
                    return result,[],{"host_wait_ms":0.}
            host=Host()
            self.assertIsNone(current_sparse_rows())
            with Qwen4TextEncoder.generation_sparse_ple(runtime):
                reader=current_sparse_rows()
                self.assertIsNotNone(reader)
                with PrefillPipeline(host,[1,2,3,4],2,True) as pipeline:
                    result,_,_=pipeline.take(0)
                    torch.testing.assert_close(result,(table.weight.float()*table.scale).bfloat16()[[1,2]][None])
                    pipeline.take(2)
                self.assertIs(host.reader,reader)
                result=table.lookup(torch.tensor([[7,8]]),"cpu",torch.bfloat16)
                torch.testing.assert_close(result,(table.weight.float()*table.scale).bfloat16()[[7,8]][None])
                self.assertGreater(reader.stats["serial_gathers"],0)
            self.assertIsNone(current_sparse_rows())
            with self.assertRaisesRegex(RuntimeError,"cancel"):
                with Qwen4TextEncoder.generation_sparse_ple(runtime):
                    raise RuntimeError("cancel")
            self.assertIsNone(current_sparse_rows())
            with patch("qwen4.native_host.available_bytes",return_value=1024):
                store.prepare(0,lambda:None,strict=True)
            with Qwen4TextEncoder.generation_sparse_ple(runtime):
                self.assertIsNone(current_sparse_rows())

    def test_generate_dispatch_uses_sparse_context_for_early_returns(self):
        from contextlib import contextmanager
        from qwen4.runtime import Qwen4TextEncoder
        events=[]
        @contextmanager
        def scope():
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")
        def inner(*args):
            events.append(args[-1])
            return [7]
        runtime=types.SimpleNamespace(generation_sparse_ple=scope,_generate=inner)
        self.assertEqual(Qwen4TextEncoder.generate(runtime,{},mtp=False),[7])
        self.assertEqual(Qwen4TextEncoder.generate(runtime,{},mtp="2_graph_ple_stage"),[7])
        self.assertEqual(events,["enter",False,"exit","enter","2_graph_ple_stage","exit"])

    def test_sparse_spans_are_bounded_and_preserve_row_order(self):
        from qwen4.sparse_ple import row_spans
        self.assertEqual(list(row_spans([1,2,5,40],512,max_gap=1024,max_span=4096)),
                         [(0,3,512,3072),(3,4,20480,20992)])
        self.assertEqual(list(row_spans([],512)),[])
        with self.assertRaisesRegex(ValueError,"sorted"):
            list(row_spans([1,1],512))

    def test_patcher_accounting_and_eviction_tiers(self):
        from qwen4.residency import attach_host_accounting
        table,store=self.make_store()
        with patch("qwen4.native_host.available_bytes",return_value=1024):
            store.prepare(0,lambda:None)
        model=types.SimpleNamespace(transformer=types.SimpleNamespace(_qwen4_native_store=store),
                                    host_embedding_bytes=999)
        class Patcher:
            def __init__(self): self.model=model
            def loaded_ram_size(self): return 10
            def partially_unload_ram(self,requested,subsets=None): return 0
        a,b=Patcher(),Patcher()
        attach_host_accounting(a)
        attach_host_accounting(b)
        self.assertEqual(a.loaded_ram_size(),106)
        self.assertEqual(a.partially_unload_ram(1,subsets=["weights-fast"]),0)
        self.assertEqual(a.partially_unload_ram(1,subsets=["weights"]),32)
        self.assertEqual(b.loaded_ram_size(),74)
        self.assertEqual(b.partially_unload_ram(float("inf")),64)
        self.assertEqual(a.loaded_ram_size(),10)
