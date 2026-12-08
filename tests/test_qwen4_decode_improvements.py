"""CPU parity checks for the opt-in decode overhead reductions."""
import unittest
from qwen4.optimization_policy import execution_policy, tuning_policy, fast_ple


class DecodeImprovementTests(unittest.TestCase):
    def test_policy_is_nested_and_restored_on_error(self):
        self.assertEqual(tuning_policy(),"legacy")
        self.assertFalse(fast_ple())
        with self.assertRaises(RuntimeError):
            with execution_policy("robust",True):
                self.assertEqual(tuning_policy(),"robust")
                self.assertTrue(fast_ple())
                with execution_policy("legacy",False):
                    self.assertEqual(tuning_policy(),"legacy")
                    self.assertFalse(fast_ple())
                self.assertEqual(tuning_policy(),"robust")
                raise RuntimeError("test")
        self.assertEqual(tuning_policy(),"legacy")
        self.assertFalse(fast_ple())

    def test_sampling_matches_legacy(self):
        import torch
        from qwen4.decode_sampling import DecodeSampler
        gen=torch.Generator().manual_seed(55)
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            logits=torch.randn(512,generator=gen).to(dtype)
            original=logits.clone()
            for sampled,rep,presence in ((False,1.,0.),(False,1.2,.2),(True,1.,0.),(True,1.2,.2)):
                a=DecodeSampler(logits,[1,5],torch.Generator().manual_seed(7),sampled,.8,64,.9,.05,rep,presence)
                b=DecodeSampler(logits,[1,5],torch.Generator().manual_seed(7),sampled,.8,64,.9,.05,rep,presence,fast=True)
                for _ in range(8):
                    x,y=a.sample(logits),b.sample(logits)
                    self.assertEqual(x,y)
                    a.append(x)
                    b.append(y)
            torch.testing.assert_close(logits,original,rtol=0,atol=0)

    def test_small_row_lookup_preserves_duplicates_stats_and_eviction(self):
        import torch
        from qwen4.memory import CPUEmbeddingTable, ShardedCPUEmbedding
        def table():
            weights=torch.arange(48,dtype=torch.float32).reshape(12,4).bfloat16()
            return ShardedCPUEmbedding([CPUEmbeddingTable(weights[:6]),CPUEmbeddingTable(weights[6:])],cache_rows=4)
        a,b=table(),table()
        for ids in ([3,2,3],[2,3,2],[9,2,9],[4,5,6,7,8],[7,7,8],[0,2,3]):
            ids=torch.tensor([ids],dtype=torch.long)
            expected,stats=a.lookup_with_stats(ids,"cpu",torch.bfloat16)
            with execution_policy("legacy",True):
                actual,actual_stats=b.lookup_with_stats(ids,"cpu",torch.bfloat16)
            self.assertEqual(stats,actual_stats)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            self.assertEqual(list(a._cache.entries),list(b._cache.entries))


if __name__=="__main__":
    unittest.main()
