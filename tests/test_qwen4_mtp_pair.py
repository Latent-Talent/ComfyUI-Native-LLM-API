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
