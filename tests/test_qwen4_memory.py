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
