"""CPU reference runtime unit checks, independent of ComfyUI installation."""
import unittest
try:
    import torch
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "PyTorch not installed")
class RuntimeTests(unittest.TestCase):
    def test_route_map(self):
        from qwen4.runtime import routing_map, ordered_shard_names
        self.assertEqual(routing_map([{"expert_indices": [0, 2]}, {"expert_indices": [1]}], 3),
                         [(0, 0), (1, 0), (0, 1)])
        with self.assertRaises(ValueError):
            routing_map([{"expert_indices": [0, 0]}], 2)
        self.assertEqual(ordered_shard_names(["x.shard_1.weight", "x.shard_0.weight"], "x"),
                         ["x.shard_0.weight", "x.shard_1.weight"])
        with self.assertRaises(ValueError):
            ordered_shard_names(["x.shard_2.weight"], "x")

    def test_cpu_embedding_not_registered(self):
        from qwen4.runtime import CPUEmbedding
        from qwen4.memory import CPUEmbeddingTable
        table = CPUEmbeddingTable(torch.tensor([[1., 2.], [3., 4.]]))
        m = CPUEmbedding(table, torch.float32)
        self.assertFalse(list(m.parameters()))
        self.assertFalse(list(m.buffers()))
        torch.testing.assert_close(m(torch.tensor([1])), torch.tensor([[3., 4.]]))

    def test_sampling_and_token_contract(self):
        from qwen4.runtime import token_ids, sample_token
        self.assertEqual(token_ids({"qwen4": [[(1, 1.), (2, 1.)]]}), [1, 2])
        gen = torch.Generator().manual_seed(1)
        scores = torch.tensor([0., 2., 1.])
        self.assertEqual(sample_token(scores, [], gen, False, 1., 0, 1., 0., 1., 0.), 1)
        self.assertEqual(sample_token(scores, [], gen, True, 1., 1, 1., 0., 1., 0.), 1)
