import unittest
import torch
from qwen4.speculative_cache import conv_midpoint,compression_midpoint


class SpeculativeCacheTests(unittest.TestCase):
    def test_conv_boundary(self):
        old=torch.tensor([[[1.,2.,3.]]])
        pair=torch.tensor([[[4.,5.]]])
        torch.testing.assert_close(conv_midpoint(old,pair,3),torch.tensor([[[2.,3.,4.]]]))

    def test_compression_boundary_before_group_completion(self):
        mask=torch.tensor([[0,1,2,3,4]])
        groups=torch.tensor([[[[10.],[20.],[30.],[40.]]]])
        tail=torch.zeros(1,4,1)
        expected=torch.tensor([[[10.],[20.],[30.],[0.]]])
        torch.testing.assert_close(compression_midpoint(mask,groups,tail,4),expected)

    def test_compression_boundary_after_group_completion(self):
        mask=torch.tensor([[1,2,3,4,5]])
        groups=torch.tensor([[[[10.],[20.],[30.],[40.]]]])
        tail=torch.tensor([[[50.],[0.],[0.],[0.]]])
        torch.testing.assert_close(compression_midpoint(mask,groups,tail,4),torch.zeros_like(tail))
