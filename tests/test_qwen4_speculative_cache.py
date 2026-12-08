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

    def test_fixed_linear_transaction_matches_upstream_crop(self):
        try:
            from transformers.cache_utils import LinearAttentionLayer
        except ImportError:
            self.skipTest("Rollback-capable Transformers required")
        from types import SimpleNamespace
        from qwen4.speculative_cache import SpeculativePairCache
        def layer():
            value=LinearAttentionLayer(number_of_states=3)
            value.update_conv_state(torch.tensor([[[1.,2.,3.]]]),state_idx=0,conv_kernel_size=3)
            value.update_conv_state(torch.tensor([[5,6]]),state_idx=2,conv_kernel_size=2)
            value.update_recurrent_state(torch.tensor([[[[10.]]]]))
            return value
        fixed,ref=layer(),layer()
        cache=SimpleNamespace(layers=[fixed],
                              get_recurrent_state=lambda i,state_idx:fixed.recurrent_states[state_idx],
                              get_conv_state=lambda i,state_idx:fixed.conv_states[state_idx])
        config=SimpleNamespace(layer_types=["linear_attention"])
        pointers=[fixed.conv_states[0].data_ptr(),fixed.conv_states[2].data_ptr(),
                  fixed.recurrent_states[0].data_ptr()]
        with SpeculativePairCache(cache,config) as tx:
            for rejected in (True,False,True):
                tx.begin()
                ref.activate_past_recording(recurrent_states_to_keep=1)
                for item in (fixed,ref):
                    item.update_conv_state(torch.tensor([[[4.,5.]]]),state_idx=0,conv_kernel_size=3)
                    item.update_conv_state(torch.tensor([[7,8]]),state_idx=2,conv_kernel_size=2)
                middle=ref.recurrent_states[0]+1
                end=middle+1
                ref.update_recurrent_state([middle,end])
                fixed._qwen4_pair_recurrent.copy_(middle)
                fixed.update_recurrent_state(end)
                crop=-1 if rejected else 0
                tx.finish(crop)
                ref.crop(crop)
                for idx in (0,2):
                    torch.testing.assert_close(fixed.conv_states[idx],ref.conv_states[idx])
                torch.testing.assert_close(fixed.recurrent_states[0],ref.recurrent_states[0])
                torch.testing.assert_close(fixed.cumulative_length_linear,ref.cumulative_length_linear)
                self.assertEqual(pointers,[fixed.conv_states[0].data_ptr(),fixed.conv_states[2].data_ptr(),
                                          fixed.recurrent_states[0].data_ptr()])
        self.assertNotIn("update_conv_state",vars(fixed))
