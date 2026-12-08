"""Pair recurrence keeps both rollback states and isolates expert policy."""
import unittest
from collections import Counter
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch unavailable")
class PairTests(unittest.TestCase):
    def test_pair_states_and_fallback(self):
        from qwen4.prefill_delta import pair_recurrence
        module=SimpleNamespace(layer_idx=3)
        q=torch.tensor([[[[1.]],[[2.]]]])
        state=torch.zeros(1,1,1,1)
        def step(q,k,v,*,initial_state,**kwargs):
            new=initial_state+q.sum()
            return q+initial_state,new
        ref=SimpleNamespace(torch_chunk_gated_delta_rule=step,torch_recurrent_gated_delta_rule=step)
        stats=Counter()
        y,states=pair_recurrence(module,step,ref,q,q,q,q,q,state,stats)
        self.assertEqual([float(x.item()) for x in states],[1.,3.])
        self.assertEqual(y.flatten().tolist(),[1.,3.])
        self.assertEqual(stats["pair_verified"],1)
        self.assertEqual(float(state.item()),0.)
        bad=SimpleNamespace(layer_idx=3)
        def wrong(*args,**kwargs):
            y,s=step(*args,**kwargs)
            return y+10,s+10
        y,states=pair_recurrence(bad,wrong,ref,q,q,q,q,q,state,stats)
        self.assertEqual([float(x.item()) for x in states],[1.,3.])
        self.assertEqual(stats["pair_fallback"],1)

    def test_expert_policy(self):
        from qwen4.grouped_experts import use_grouped_gemm,mtp_pair_gemm
        self.assertFalse(use_grouped_gemm(2))
        with mtp_pair_gemm(True):
            self.assertTrue(use_grouped_gemm(2))
            self.assertFalse(use_grouped_gemm(1))
        self.assertFalse(use_grouped_gemm(2))
        self.assertTrue(use_grouped_gemm(9))


    def test_batched_pair_head_exact_and_rejected(self):
        from qwen4.mtp import BatchedPairHead
        timing=SimpleNamespace(call=lambda _name,fn,*args:fn(*args))
        hidden=torch.tensor([[[1.,2.,3.],[3.,2.,1.]]])
        head=BatchedPairHead(lambda x:x,timing,True)
        for _ in range(4):
            self.assertEqual(head.predictions(hidden),[2,0])
        self.assertEqual(head.checks,2)
        self.assertEqual(head.calls,2)
        self.assertIsNone(BatchedPairHead(lambda x:x,timing,False).predictions(hidden))
        bad=BatchedPairHead(lambda x:x+1 if x.shape[0]==2 else x,timing,True)
        self.assertEqual(bad.predictions(hidden),[2,0])
        self.assertTrue(bad.rejected)
        self.assertIsNone(bad.predictions(hidden))

    def test_pair_dispatch_deltas_are_request_local(self):
        from qwen4.mtp import pair_dispatch_snapshot,pair_dispatch_delta
        model=torch.nn.Sequential(torch.nn.Linear(2,2))
        model[0]._qwen4_reuse_gate_dispatches=7
        before=pair_dispatch_snapshot(model)
        self.assertEqual(pair_dispatch_delta(before,pair_dispatch_snapshot(model))["reuse_gate_modules"],0)
        model[0]._qwen4_reuse_gate_dispatches+=3
        after=pair_dispatch_delta(before,pair_dispatch_snapshot(model))
        self.assertEqual(after["reuse_gate_dispatches"],3)
        self.assertEqual(after["reuse_gate_modules"],1)
