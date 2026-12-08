import unittest
import torch
from qwen4.pair_delta import pair_delta,eligible,triton


@unittest.skipUnless(torch.cuda.is_available() and triton is not None,"requires CUDA and Triton")
class PairDeltaTests(unittest.TestCase):
    def test_fixed_pair_matches_two_fla_calls_and_rollback(self):
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
        for dtype in (torch.float16,torch.bfloat16):
            for heads,value_heads in ((2,2),(2,4)):
                with self.subTest(dtype=dtype,heads=heads,value_heads=value_heads):
                    torch.manual_seed(77)
                    q=torch.randn(1,2,heads,128,device="cuda",dtype=dtype)
                    k=torch.randn_like(q)
                    v=torch.randn(1,2,value_heads,128,device="cuda",dtype=dtype)
                    g=-torch.rand(1,2,value_heads,device="cuda")
                    beta=torch.rand(1,2,value_heads,device="cuda",dtype=dtype)
                    initial=torch.randn(1,value_heads,128,128,device="cuda")*.05
                    expected=[]
                    states=[]
                    state=initial
                    for i in range(2):
                        out,state=fused_recurrent_gated_delta_rule(
                            q[:,i:i+1].contiguous(),k[:,i:i+1].contiguous(),v[:,i:i+1].contiguous(),
                            g=g[:,i:i+1].contiguous(),beta=beta[:,i:i+1].contiguous(),
                            initial_state=state,output_final_state=True,use_qk_l2norm_in_kernel=True)
                        expected.append(out)
                        states.append(state)
                    saved=initial.clone()
                    y,actual=pair_delta(q,k,v,g,beta,initial)
                    torch.testing.assert_close(initial,saved,rtol=0,atol=0)
                    torch.testing.assert_close(y,torch.cat(expected,1),rtol=.025,atol=.003)
                    for a,b in zip(actual,states):
                        torch.testing.assert_close(a,b,rtol=.025,atol=.003)
                    midpoint=torch.empty_like(saved)
                    y2,actual2=pair_delta(q,k,v,g,beta,saved,middle=midpoint,final=saved)
                    self.assertIs(actual2[-1],saved)
                    torch.testing.assert_close(y2,y,rtol=0,atol=0)
                    torch.testing.assert_close(midpoint,actual[0],rtol=0,atol=0)
                    torch.testing.assert_close(saved,actual[1],rtol=0,atol=0)
                    # Reject proposal, then replay an identical pair from the
                    # first-token boundary. Fixed addresses remain unchanged.
                    saved.copy_(midpoint)
                    self.assertTrue(eligible(q,k,v,g,beta,saved))
                    ptr=saved.data_ptr()
                    y3,states3=pair_delta(q,k,v,g,beta,saved)
                    pair_delta(q,k,v,g,beta,saved,middle=midpoint,final=saved)
                    self.assertEqual(saved.data_ptr(),ptr)
                    torch.testing.assert_close(saved,states3[-1],rtol=0,atol=0)
                    torch.testing.assert_close(midpoint,states3[0],rtol=0,atol=0)


if __name__=="__main__":
    unittest.main()
