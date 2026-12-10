"""CPU coverage for Qwen4 native residency policy and writable-cache adapter."""
import json
import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch not installed")
class ResidencyTests(unittest.TestCase):
    def test_auto_full_and_explicit_dynamic(self):
        from qwen4.residency import choose_mode
        gpu, cpu = torch.device("cuda:0"), torch.device("cpu")
        self.assertEqual(choose_mode(gpu, "auto", True, True, True), "dynamic")
        self.assertEqual(choose_mode(gpu, "full", True, True, True), "full")
        self.assertEqual(choose_mode(cpu, "auto", True, True, True), "full")
        for capabilities in ((False, True, True), (True, False, True), (True, True, False)):
            self.assertEqual(choose_mode(gpu, "auto", *capabilities), "full")
            with self.assertRaises(RuntimeError):
                choose_mode(gpu, "dynamic", *capabilities)
        with self.assertRaises(ValueError):
            choose_mode(gpu, "wrong", True, True, True)

    def test_packed_page_slicing_and_metadata(self):
        from qwen4.residency import slice_expert_state
        meta = torch.tensor(list(json.dumps({"format": "test", "num_experts": 5}).encode()), dtype=torch.uint8)
        weight = torch.arange(5 * 4 * 3, dtype=torch.uint8).reshape(5, 4, 3)
        scales = torch.randn(5, 4, 1)
        codebook = torch.arange(8, dtype=torch.float32)
        state = {"weight": weight, "weight_s_rel": scales, "weight_codebook": codebook,
                 "comfy_quant": meta}
        page = slice_expert_state(state, 5, 2, 4)
        torch.testing.assert_close(page["weight"], weight[2:4])
        torch.testing.assert_close(page["weight_s_rel"], scales[2:4])
        self.assertIs(page["weight_codebook"], codebook)
        self.assertEqual(page["weight"].untyped_storage().data_ptr(), weight.untyped_storage().data_ptr())
        self.assertEqual(json.loads(page["comfy_quant"].numpy().tobytes())["num_experts"], 2)
        with self.assertRaises(ValueError):
            slice_expert_state({"weight": weight[:3]}, 5, 2, 4)

    def test_cpu_table_accounting_does_not_inflate_model_size(self):
        from qwen4.runtime import CPUEmbedding
        from qwen4.memory import CPUEmbeddingTable, ShardedCPUEmbedding
        from qwen4.residency import embedding_backing_bytes, attach_host_accounting
        from torch import nn
        source = torch.zeros(12, 4, dtype=torch.int8)
        scales = torch.ones(12, 1)
        a = CPUEmbeddingTable(source[:5], scales[:5])
        b = CPUEmbeddingTable(source[5:], scales[5:])
        model = nn.Module()
        model.embed = CPUEmbedding(ShardedCPUEmbedding([a, b]), torch.float32)
        model.same_table = CPUEmbedding(a, torch.float32)
        model.host_embedding_bytes = embedding_backing_bytes(model)
        self.assertEqual(model.host_embedding_bytes, source.nbytes + scales.nbytes)
        self.assertFalse(list(model.parameters()))
        class Patcher:
            def __init__(self): self.model = model
            def model_size(self): return 123
            def loaded_size(self): return 100
            def loaded_ram_size(self): return 42
        p = Patcher()
        attach_host_accounting(p)
        attach_host_accounting(p)
        self.assertEqual(p.loaded_ram_size(), 42 + source.nbytes + scales.nbytes)
        self.assertEqual(p.model_size(), 123)
        self.assertEqual(p.loaded_size(), 100)

    def test_direct_access_residency_audit(self):
        from qwen4.residency import assert_execution_ready
        from torch import nn
        model = nn.Linear(2, 2)
        assert_execution_ready(model, torch.device("cpu"), False)
        with self.assertRaises(RuntimeError):
            assert_execution_ready(model, torch.device("cuda:0"), True)
        model.comfy_cast_weights = True
        assert_execution_ready(model, torch.device("cuda:0"), True)
        with self.assertRaises(RuntimeError):
            assert_execution_ready(model, torch.device("cuda:0"), False)
        model.register_buffer("state", torch.ones(1))
        with self.assertRaises(RuntimeError):
            assert_execution_ready(model, torch.device("cuda:0"), True)

    def test_native_vram_admission_protects_current_prompt_and_requested_models(self):
        from unittest.mock import Mock
        from qwen4.residency import request_native_vram,GIB
        gpu=torch.device("cuda:0")
        class Patcher:
            def __init__(self,size,loaded,current=False,dynamic=True,model=None):
                self.load_device=gpu
                self.size,self.loaded=size*GIB,loaded*GIB
                self.dynamic=dynamic
                self.model=model if model is not None else types.SimpleNamespace(
                    dynamic_pins={gpu:{"current_prompt":current}})
            def model_size(self): return self.size
            def loaded_size(self): return self.loaded
            def is_dynamic(self): return self.dynamic
            def is_clone(self,other): return self.model is other.model
            def model_patches_models(self): return []
        text=Patcher(16,0)
        vision=Patcher(1,1)
        clone=Patcher(16,0,model=text.model)
        other=Patcher(10,8)
        active=Patcher(2,2,current=True)
        standard=Patcher(1,1,dynamic=False)
        entries=[types.SimpleNamespace(model=p) for p in (clone,vision,other,active,standard)]
        mm=types.SimpleNamespace(current_loaded_models=entries,
            get_free_memory=Mock(side_effect=[4*GIB,12*GIB]),
            get_total_memory=Mock(return_value=24*GIB),
            extra_reserved_memory=lambda:0,free_memory=Mock())
        request_native_vram([text,vision],4*GIB,mm)
        mm.free_memory.assert_called_once_with(20*GIB,gpu,
            keep_loaded=[entries[i] for i in (0,1,3,4)],for_dynamic=False)

        # Oversized model: request scratch only, not impossible residency.
        text.size=32*GIB
        mm.get_free_memory=Mock(side_effect=[GIB,4*GIB])
        mm.free_memory.reset_mock()
        request_native_vram([text],4*GIB,mm)
        self.assertEqual(mm.free_memory.call_args.args[0],4*GIB)

        # Enough space: no eviction.
        mm.get_free_memory=Mock(return_value=5*GIB)
        mm.free_memory.reset_mock()
        request_native_vram([text],4*GIB,mm)
        mm.free_memory.assert_not_called()

    def test_prompt_leases_preserve_external_ownership(self):
        from qwen4.residency import prompt_lease,prompt_pin_state
        gpu=torch.device("cuda:0")
        state={"prompt_refs":1}
        class P:
            load_device=gpu
            model=types.SimpleNamespace(dynamic_pins={gpu:state})
            def is_dynamic(self): return True
            def acquire_prompt_ref(self): state["prompt_refs"]+=1
            def release_prompt_ref(self): state["prompt_refs"]-=1
        p=P()
        with self.assertRaisesRegex(RuntimeError,"cancel"):
            with prompt_lease(p):
                self.assertEqual(state["prompt_refs"],2)
                raise RuntimeError("cancel")
        self.assertEqual(state["prompt_refs"],1)
        self.assertTrue(prompt_pin_state(p))
        state["prompt_refs"]=0
        self.assertFalse(prompt_pin_state(p))
        del state["prompt_refs"]
        state["current_prompt"]=True
        class Legacy:
            load_device=gpu
            model=p.model
            def is_dynamic(self): return True
            def set_in_use_by_current_prompt(self,v): state["current_prompt"]=v
        with prompt_lease(Legacy()):
            self.assertTrue(state["current_prompt"])
        self.assertTrue(state["current_prompt"])

    def test_reclaim_allocator_without_eligible_models(self):
        from unittest.mock import Mock
        from qwen4.residency import reclaim_native_headroom,GIB
        gpu=torch.device("cuda:0")
        mm=types.SimpleNamespace(get_free_memory=Mock(side_effect=[GIB,4*GIB,4*GIB]),
             current_loaded_models=[],free_memory=Mock(),soft_empty_cache=Mock())
        after,count=reclaim_native_headroom(mm,gpu,3*GIB,stage="before_graph_capture")
        self.assertEqual((after,count),(4*GIB,0))
        mm.soft_empty_cache.assert_called_once()
        mm.free_memory.assert_not_called()

    def test_new_prompt_refs_and_unused_ordinary_patchers(self):
        from unittest.mock import Mock
        from qwen4.residency import reclaim_native_headroom,GIB
        gpu=torch.device("cuda:0")
        class P:
            load_device=gpu
            def __init__(self,refs,dynamic=True):
                self.model=types.SimpleNamespace(dynamic_pins={gpu:{"prompt_refs":refs}})
                self.dynamic=dynamic
            def loaded_size(self): return GIB
            def is_dynamic(self): return self.dynamic
            def is_clone(self,other): return self.model is other.model
        requested,active,inactive,ordinary=(P(0),P(1),P(0),P(0,False))
        entries=[types.SimpleNamespace(model=p,currently_used=False)
                 for p in (requested,active,inactive,ordinary)]
        mm=types.SimpleNamespace(get_free_memory=Mock(side_effect=[GIB,4*GIB]),
             current_loaded_models=entries,free_memory=Mock())
        after,count=reclaim_native_headroom(mm,gpu,3*GIB,[requested])
        self.assertEqual((after,count),(4*GIB,2))
        mm.free_memory.assert_called_once_with(3*GIB,gpu,keep_loaded=entries[:2],for_dynamic=False)

    def test_managed_load_and_auxiliary_release(self):
        from qwen4.residency import load_managed, release_auxiliary
        from torch import nn
        calls = []
        class Patcher:
            def __init__(self, dynamic):
                self.dynamic = dynamic
                self.load_device = torch.device("cpu")
                self.model = nn.Linear(2, 2)
            def is_dynamic(self): return self.dynamic
            def set_in_use_by_current_prompt(self, value): calls.append(("active", value))
        text, aux = Patcher(True), Patcher(True)
        mm = types.ModuleType("comfy.model_management")
        mm.load_models_gpu = lambda p, **kw: calls.append(("load", p, kw))
        mm.current_loaded_models = [types.SimpleNamespace(model=text), types.SimpleNamespace(model=aux)]
        mm.free_memory = lambda *a, **kw: calls.append(("free", kw["keep_loaded"]))
        mm.soft_empty_cache = lambda: calls.append(("empty",))
        comfy = types.ModuleType("comfy")
        comfy.model_management = mm
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": mm}):
            load_managed([text, aux], 4096)
            self.assertEqual(calls[0][2], {"memory_required": 4096, "force_full_load": False})
            with self.assertRaises(RuntimeError):
                load_managed([text, Patcher(False)], 4096)
            release_auxiliary(aux)
            self.assertEqual(calls[-2][1], [mm.current_loaded_models[0]])
            load_managed([Patcher(False)], 4096)
            self.assertTrue(calls[-1][2]["force_full_load"])

    def test_cache_budget_and_storage_deduplication(self):
        from qwen4.residency import cache_reservation, cache_storage_bytes
        cfg = types.SimpleNamespace(layer_types=["linear_attention", "indexed_attention"],
                                    hidden_size=32, num_key_value_heads=1, head_dim=16,
                                    linear_num_key_heads=2, linear_num_value_heads=2,
                                    linear_key_head_dim=16, linear_value_head_dim=16,
                                    indexer_compress_ratio=4, indexer_head_dim=16,
                                    ple_layer_ids=[1])
        a = cache_reservation(cfg, 32, torch.bfloat16)
        self.assertGreater(cache_reservation(cfg, 128, torch.bfloat16), a)
        self.assertGreater(cache_reservation(cfg, 32, torch.bfloat16, True), a)
        t = torch.zeros(32, dtype=torch.float32)
        layer = types.SimpleNamespace(keys=t, values=t[:4], nested={"a": [t[4:]]},
                                      unbacked=torch.empty(1024, device="meta"))
        self.assertEqual(cache_storage_bytes(types.SimpleNamespace(layers=[layer])), {"cpu": t.nbytes})

    def test_writable_module_names(self):
        from qwen4.paged_cache import Qwen4WritableCache
        from torch import nn
        class WritableWeight(nn.Module):
            def __init__(self, shape, dtype):
                super().__init__()
                self.weight = nn.Parameter(torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False)
        ops = types.ModuleType("comfy.ops")
        ops.WritableWeight = WritableWeight
        comfy = types.ModuleType("comfy")
        comfy.ops = ops
        layout = [{"keys": ((1, 2, 16, 4), torch.bfloat16),
                   "values": ((1, 2, 16, 4), torch.bfloat16)}]
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.ops": ops}):
            m = Qwen4WritableCache(layout)
            self.assertEqual(list(m.layers[0]), ["tensor_keys", "tensor_values"])
            self.assertTrue(m.comfy_writable)

    def test_paged_append_capacity_and_rollback(self):
        from qwen4.paged_cache import append_kv
        k, v = torch.zeros(1, 1, 4, 2), torch.zeros(1, 1, 4, 2)
        layer = types.SimpleNamespace(is_initialized=False, keys=None, values=None,
                                      _qwen4_active_kv=(k, v))
        row = torch.tensor([[[[1., 2.], [3., 4.]]]])
        a, b = append_kv(layer, row, row * 2)
        torch.testing.assert_close(a, row)
        torch.testing.assert_close(b, row * 2)
        append_kv(layer, row + 5, row + 6)
        with self.assertRaises(RuntimeError):
            append_kv(layer, row, row)
        layer.keys = layer.keys[..., :-1, :]
        layer.values = layer.values[..., :-1, :]
        a, b = append_kv(layer, row[..., :1, :], row[..., :1, :])
        self.assertEqual(a.shape[-2], 4)
        torch.testing.assert_close(a[..., -1:, :], row[..., :1, :])
        layer._qwen4_active_kv = None
        with self.assertRaises(RuntimeError):
            append_kv(layer, row, row)
