import unittest
import torch
from qwen4.cache_validation import tensor_error,logical_indices


class CacheValidationTests(unittest.TestCase):
    def test_logical_index_set(self):
        self.assertEqual(logical_indices(torch.tensor([3,2,3,-1,7]),5).tolist(),[2,3])

    def test_tensor_error(self):
        a=torch.tensor([1.,2.])
        self.assertTrue(tensor_error(a,a)["exact"])
        self.assertEqual(tensor_error(a,a+1)["max_abs"],1.)
        self.assertFalse(tensor_error(a,a[:1])["shape_match"])
