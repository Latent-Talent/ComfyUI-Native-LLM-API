import unittest
import torch
from qwen4.cache_validation import tensor_error,logical_indices,CacheProbe


class CacheValidationTests(unittest.TestCase):
    def test_logical_index_set(self):
        self.assertEqual(logical_indices(torch.tensor([3,2,3,-1,7]),5).tolist(),[2,3])

    def test_tensor_error(self):
        a=torch.tensor([1.,2.])
        self.assertTrue(tensor_error(a,a)["exact"])
        self.assertEqual(tensor_error(a,a+1)["max_abs"],1.)
        self.assertFalse(tensor_error(a,a[:1])["shape_match"])
        self.assertTrue(tensor_error(a,torch.tensor([float("nan"),2.]))["nonfinite"])

    def test_no_observations_not_parity(self):
        from types import SimpleNamespace
        model=SimpleNamespace(config=SimpleNamespace(indexer_compress_ratio=4))
        probe=CacheProbe(model,55,{},False)
        self.assertEqual(probe.report()["status"],"missing_observations")
