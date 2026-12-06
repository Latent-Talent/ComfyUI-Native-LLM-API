"""Memory estimates and CPU embedding lookup (torch tests optional in lightweight CI)."""
import unittest

from qwen4.memory import (component, placement_report, exact_component_sizes,
                          CPUEmbeddingTable, ShardedCPUEmbedding, GIB)
try:
    import torch
except ImportError:
    torch = None


class PlacementTests(unittest.TestCase):
    def test_component_policy(self):
        p = "model.language_model.layers.1."
        self.assertEqual(component(p + "ple.ple_embedding.ngram_embedding.shard_0.weight"), "ple_cpu")
        self.assertEqual(component("model.language_model.embed_tokens.weight"), "token_cpu")
        self.assertEqual(component("mtp.layers.0.mlp.experts.down_proj"), "mtp_on_demand")
        self.assertEqual(component("model.visual.blocks.0.attn.qkv.weight"), "vision_on_demand")
        self.assertEqual(component("lm_head.weight"), "output_head")
        self.assertEqual(component(p + "mlp.experts.down_proj"), "routed_experts")
        self.assertEqual(component(p + "ple.ple_proj.weight"), "core")

    def test_budget_and_mtp(self):
        p = placement_report({"ple_cpu": 20*GIB, "token_cpu": GIB,
                              "core": 16*GIB, "routed_experts": 2*GIB,
                              "vision_on_demand": GIB, "mtp_on_demand": 2*GIB})
        self.assertEqual(p["cpu_tables_bytes"], 21*GIB)
        self.assertEqual(p["text_excess_bytes"], 0)
        self.assertEqual(p["text_mtp_excess_bytes"], 2*GIB)

    def test_actual_bytes_include_fallback(self):
        name = "model.language_model.layers.0.mlp.experts.down_proj"
        records = [(None, 0, name, {}, "expert-w3a8"), (None, 0, "lm_head.weight", {}, "head-int8")]
        manifest = {"expert_banks": {name: {"groups": [
            {"tensors": {"packed": "q", "weight_s_rel": "s"}},
            {"tensors": {"packed": "fallback"}}]}}, "quantized": {}}
        header = {"q": {"data_offsets": [0, 5]}, "s": {"data_offsets": [5, 7]},
                  "fallback": {"data_offsets": [7, 17]}, "lm_head.weight": {"data_offsets": [17, 37]}}
        self.assertEqual(exact_component_sizes(records, manifest, header), {"routed_experts": 17, "output_head": 20})


@unittest.skipIf(torch is None, "PyTorch not installed")
class LookupTests(unittest.TestCase):
    def test_int8_rows_and_repeated_ids(self):
        w = torch.tensor([[2, -4], [1, 3], [8, 2]], dtype=torch.int8)
        s = torch.tensor([[0.5], [2.0], [0.25]])
        table = CPUEmbeddingTable(w, s, chunk_rows=1)
        ids = torch.tensor([[2, 0], [2, 1]])
        actual = table.lookup(ids, "cpu", torch.float32)
        torch.testing.assert_close(actual, (w.float() * s)[ids])
        self.assertEqual(table.weight.dtype, torch.int8)
        self.assertEqual(table.lookup(torch.tensor([], dtype=torch.long)).shape, (0, 2))
        with self.assertRaises(IndexError):
            table.lookup(torch.tensor([-1]))

    def test_shards_preserve_order(self):
        a = CPUEmbeddingTable(torch.tensor([[1., 2.], [3., 4.]]), chunk_rows=1)
        b = CPUEmbeddingTable(torch.tensor([[5, 6], [7, 8]], dtype=torch.int8),
                              torch.ones(2, 1), chunk_rows=1)
        table = ShardedCPUEmbedding([a, b])
        ids = torch.tensor([3, 0, 2, 1, 3])
        torch.testing.assert_close(table.lookup(ids, "cpu", torch.float32),
                                   torch.tensor([[7.,8.], [1.,2.], [5.,6.], [3.,4.], [7.,8.]]))

    def test_sorted_deduplicated_sharded_reads_and_cache_eviction(self):
        from unittest.mock import patch
        a=CPUEmbeddingTable(torch.arange(24,dtype=torch.int8).reshape(6,4),
                            torch.arange(1,7,dtype=torch.float32)[:,None])
        b=CPUEmbeddingTable(torch.arange(24,48,dtype=torch.float32).reshape(6,4).bfloat16())
        expected=torch.cat((a.weight.float()*a.scale,b.weight.float()))
        table=ShardedCPUEmbedding([a,b],cache_rows=4)
        for dtype in (torch.float32,torch.bfloat16,torch.float16):
            with patch.object(a,"gather_sorted",wraps=a.gather_sorted) as ga, \
                 patch.object(b,"gather_sorted",wraps=b.gather_sorted) as gb:
                ids=torch.tensor([[10,1,10],[7,1,2]])
                result=table.lookup(ids,"cpu",dtype)
                torch.testing.assert_close(result,expected.to(dtype)[ids],rtol=0,atol=0)
                self.assertEqual(table.last_lookup,{"requested":6,"unique":4,"cache_hits":0,"backing_reads":4})
                self.assertEqual(ga.call_args.args[0].tolist(),[1,2])
                self.assertEqual(gb.call_args.args[0].tolist(),[1,4])
                ga.reset_mock()
                gb.reset_mock()
                torch.testing.assert_close(table.lookup(ids.flip(0),"cpu",dtype),
                                           expected.to(dtype)[ids.flip(0)],rtol=0,atol=0)
                self.assertEqual(table.last_lookup["cache_hits"],4)
                ga.assert_not_called()
                gb.assert_not_called()
                ids=torch.arange(12)
                torch.testing.assert_close(table.lookup(ids,"cpu",dtype),expected.to(dtype),rtol=0,atol=0)
                self.assertLessEqual(len(table._cache.entries),4)
                for ids in (torch.tensor([11,5,1,7,11]),torch.tensor([1,7,1]),torch.tensor([],dtype=torch.long)):
                    torch.testing.assert_close(table.lookup(ids,"cpu",dtype),
                                               expected.to(dtype)[ids],rtol=0,atol=0)

    def test_anonymous_ram_backing_and_budget(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from qwen4.host_memory import configure_host_embeddings,io_delta
        table=CPUEmbeddingTable(torch.arange(12,dtype=torch.int8).reshape(3,4),torch.ones(3,1))
        old=table.weight
        model=SimpleNamespace(modules=lambda:[SimpleNamespace(table=ShardedCPUEmbedding([table]))])
        with patch("qwen4.host_memory.available_bytes",return_value=0):
            self.assertEqual(configure_host_embeddings(model,"auto",100),"mapped")
            self.assertIs(table.weight,old)
            with self.assertRaises(RuntimeError):
                configure_host_embeddings(model,"ram",100)
        with patch("qwen4.host_memory.available_bytes",return_value=1<<30):
            self.assertEqual(configure_host_embeddings(model,"ram",100),"ram")
        self.assertNotEqual(table.weight.data_ptr(),old.data_ptr())
        torch.testing.assert_close(table.weight,old,rtol=0,atol=0)
        self.assertEqual(io_delta({"major_faults":3,"read_bytes":8},{"major_faults":7,"read_bytes":24}),
                         {"major_faults":4,"read_bytes":16})

    def test_native_ram_admission_requests_absolute_target_then_shortfall(self):
        import sys
        import types
        from unittest.mock import Mock, patch
        from qwen4.host_memory import request_native_host_ram, RAM_RECLAIM_MARGIN
        memory=types.ModuleType("comfy.memory_management")
        mm=types.ModuleType("comfy.model_management")
        comfy=types.ModuleType("comfy")
        comfy.memory_management=memory
        comfy.model_management=mm
        memory.extra_ram_release=Mock(return_value=300)
        mm.free_pins=Mock(return_value=400)
        mm.should_free_pins_for_ram_pressure=Mock(return_value=True)
        mm.args=types.SimpleNamespace(high_ram=False)
        modules={"comfy":comfy,"comfy.memory_management":memory,"comfy.model_management":mm}
        with patch.dict(sys.modules,modules), \
             patch("qwen4.host_memory.available_bytes",side_effect=[600,1000]):
            self.assertEqual(request_native_host_ram(1000,300),1000)
        memory.extra_ram_release.assert_called_once_with(1000+RAM_RECLAIM_MARGIN,free_active=False)
        mm.free_pins.assert_called_once_with(400+RAM_RECLAIM_MARGIN,evict_active=False)
        mm.should_free_pins_for_ram_pressure.assert_called_once_with(400)

        # Reported release bytes do not prove that actual RAM is available.
        memory.extra_ram_release.reset_mock()
        mm.free_pins.reset_mock()
        with patch.dict(sys.modules,modules), \
             patch("qwen4.host_memory.available_bytes",return_value=300), \
             patch("qwen4.host_memory.sleep"):
            self.assertEqual(request_native_host_ram(1000,300),300)
        self.assertEqual(mm.free_pins.call_count,3)
        mm.free_pins.assert_called_with(700+RAM_RECLAIM_MARGIN,evict_active=False)

        # A delayed decommit can meet admission without further eviction.
        mm.free_pins.reset_mock()
        with patch.dict(sys.modules,modules), \
             patch("qwen4.host_memory.available_bytes",side_effect=[600,960,1000]), \
             patch("qwen4.host_memory.sleep"):
            self.assertEqual(request_native_host_ram(1000,300),1000)
        mm.free_pins.assert_called_once_with(400+RAM_RECLAIM_MARGIN,evict_active=False)

        mm.args.high_ram=True
        mm.free_pins.reset_mock()
        with patch.dict(sys.modules,modules), \
             patch("qwen4.host_memory.available_bytes",return_value=300):
            self.assertEqual(request_native_host_ram(1000,300),300)
        mm.free_pins.assert_not_called()

    def test_embedding_copy_reclaims_before_fallback(self):
        from types import SimpleNamespace
        from unittest.mock import Mock,patch
        from qwen4.host_memory import configure_host_embeddings
        table=CPUEmbeddingTable(torch.arange(12,dtype=torch.int8).reshape(3,4),torch.ones(3,1))
        original=table.weight
        model=SimpleNamespace(modules=lambda:[SimpleNamespace(table=table)])
        target=table.weight.nbytes+table.scale.nbytes+100
        reclaim=Mock(return_value=1024)
        interrupt=Mock()
        with patch("qwen4.host_memory.available_bytes",side_effect=[0,1024]):
            self.assertEqual(configure_host_embeddings(model,"auto",100,interrupt=interrupt,
                                                       reclaim=reclaim),"ram")
        reclaim.assert_called_once_with(target,0,interrupt)
        self.assertNotEqual(table.weight.data_ptr(),original.data_ptr())
        torch.testing.assert_close(table.weight,original,rtol=0,atol=0)

        # Explicit mapped mode must never attempt reclamation.
        reclaim.reset_mock()
        self.assertEqual(configure_host_embeddings(model,"mapped",100,reclaim=reclaim),"mapped")
        reclaim.assert_not_called()

    def test_identical_checkpoint_reuses_ram_before_budget_check(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from qwen4.host_memory import configure_host_embeddings
        def make():
            table=CPUEmbeddingTable(torch.arange(12,dtype=torch.int8).reshape(3,4),torch.ones(3,1))
            model=SimpleNamespace(modules=lambda:[SimpleNamespace(table=table)])
            return model,table
        a,ta=make()
        b,tb=make()
        c,tc=make()
        with patch("qwen4.host_memory.available_bytes",return_value=1<<30):
            self.assertEqual(configure_host_embeddings(a,"ram",100,identity="same-file"),"ram")
        with patch("qwen4.host_memory.available_bytes",return_value=0):
            self.assertEqual(configure_host_embeddings(b,"auto",100,identity="same-file"),"ram")
            self.assertEqual(configure_host_embeddings(c,"auto",100,identity="other-file"),"mapped")
        self.assertIs(ta.weight,tb.weight)
        self.assertIs(ta.scale,tb.scale)
        self.assertIsNot(ta.weight,tc.weight)

    def test_bfloat16_gather_matches_reference_and_bypass_is_local(self):
        from qwen4.memory import prefill_row_cache_mode, _float32_to_bfloat16
        gen=torch.Generator().manual_seed(52)
        w=torch.randint(-127,128,(257,128),dtype=torch.int8,generator=gen)
        ids=torch.tensor([[17,9,256,17,0,2]])
        for scale_dtype in (torch.float16,torch.bfloat16,torch.float32):
            s=(torch.rand(257,1,generator=gen)*0.03).to(scale_dtype)
            t=ShardedCPUEmbedding([CPUEmbeddingTable(w,s,chunk_rows=3)])
            expected=(w.float()*s.float()).bfloat16()[ids]
            torch.testing.assert_close(t.lookup(ids,"cpu"),expected,rtol=0,atol=0)
            with prefill_row_cache_mode("bypass"):
                torch.testing.assert_close(t.lookup(ids,"cpu"),expected,rtol=0,atol=0)
                self.assertEqual(t.last_lookup["cache_hits"],0)
                self.assertEqual(t.last_lookup["backing_reads"],5)
            torch.testing.assert_close(t.lookup(ids,"cpu"),expected,rtol=0,atol=0)
            self.assertEqual(t.last_lookup["cache_hits"],5)
        x=torch.tensor([-float("inf"),-0.,0.,float("inf"),1.00390625,
                        1.01171875,1.e-39,-1.e-39,float("nan")],dtype=torch.float32)
        actual=_float32_to_bfloat16(x.numpy())
        torch.testing.assert_close(actual,x.bfloat16(),rtol=0,atol=0,equal_nan=True)
        self.assertTrue(torch.signbit(actual[1]))

    def test_gpu_selected_rows_only(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        table = CPUEmbeddingTable(torch.ones((100, 8), dtype=torch.int8), torch.ones(100, 1))
        result = table.lookup(torch.tensor([4, 99], device="cuda"))
        self.assertEqual(result.device.type, "cuda")
        self.assertEqual(result.shape, (2, 8))
        self.assertEqual(table.weight.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
