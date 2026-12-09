import unittest
from types import SimpleNamespace
import torch

from qwen4.block_speculation import HistoryLookup,lookup_proposals,verified_prefix,finish_recording,BlockHead


class BlockSpeculationTests(unittest.TestCase):
    def test_lookup_incremental(self):
        prefix=[1,2,3,4,5,1,2]
        index=HistoryLookup(prefix)
        self.assertEqual(index.propose(3),[3,4,5])
        index.extend([3,4])
        self.assertEqual(index.propose(3),[5,1,2])
        self.assertEqual(lookup_proposals([1,2,3],3),[])
        self.assertEqual(index.propose(0),[])

    def test_verified_prefix_all_boundaries(self):
        proposals=[2,3,4,5]
        for n in range(len(proposals)+1):
            preds=proposals[:n]+[9]+proposals[n+1:]+[10] if n<len(proposals) else proposals+[10]
            accepted,next_token,stop=verified_prefix(proposals,preds,{99})
            self.assertEqual(accepted,proposals[:n])
            self.assertEqual(next_token,9 if n<len(proposals) else 10)
            self.assertFalse(stop)
        self.assertEqual(verified_prefix([2,99,4],[2,99,4,5],{99}),([2],99,True))
        self.assertEqual(verified_prefix([2],[2,99],{99}),([2],99,True))

    def test_compact_rollback(self):
        original=torch.tensor([3.])
        recorded=torch.tensor([[1.],[2.]])
        layer=SimpleNamespace(recurrent_states={0:original},record_past=True,recurrent_states_to_keep=2)
        class Cache:
            layers=[layer]
            def crop(self,n):
                self.layers[0].recurrent_states[0]=recorded[n]
        finish_recording(Cache(),1)
        self.assertIs(layer.recurrent_states[0],original)
        self.assertEqual(original.item(),2.)
        self.assertFalse(layer.record_past)
        self.assertEqual(layer.recurrent_states_to_keep,0)

    def test_block_head_exact(self):
        head=BlockHead(lambda x:x)
        x=torch.tensor([[[1.,2.],[3.,1.],[4.,5.]]])
        for _ in range(3):
            self.assertEqual(head.predict(x),[1,0,1])
        self.assertEqual(head.dispatches,1)


@unittest.skipUnless(torch.cuda.is_available(),"requires CUDA")
class BlockKernelTests(unittest.TestCase):
    def test_every_rollback_boundary(self):
        from qwen4.pair_delta import block_delta,triton
        if triton is None:
            self.skipTest("Triton unavailable")
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
        for n in (4,8,16,32):
            q=torch.randn(1,n,2,128,device="cuda",dtype=torch.bfloat16)
            k=torch.randn_like(q)
            v=torch.randn(1,n,4,128,device="cuda",dtype=q.dtype)
            g=-torch.rand(1,n,4,device="cuda")
            beta=torch.rand(1,n,4,device="cuda",dtype=q.dtype)
            initial=torch.zeros(1,4,128,128,device="cuda")
            y,states=block_delta(q,k,v,g,beta,initial)
            h=initial
            expected=[]
            for i in range(n):
                a,h=fused_recurrent_gated_delta_rule(q[:,i:i+1].contiguous(),
                         k[:,i:i+1].contiguous(),v[:,i:i+1].contiguous(),
                         g=g[:,i:i+1].contiguous(),beta=beta[:,i:i+1].contiguous(),
                         initial_state=h,output_final_state=True,use_qk_l2norm_in_kernel=True)
                expected.append(a)
                torch.testing.assert_close(states[i],h,rtol=.025,atol=.003)
            torch.testing.assert_close(y,torch.cat(expected,dim=1),rtol=.025,atol=.003)
            self.assertEqual(initial.abs().max().item(),0.)
