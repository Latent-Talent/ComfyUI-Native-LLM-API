"""Single-token FLA validation and CUDA recurrence parity."""
import unittest
from collections import Counter
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch unavailable")
class RecurrentValidationTests(unittest.TestCase):
    def test_decode_validation_is_independent_of_prefill(self):
        from qwen4.prefill_delta import chunk_with_validation
        from unittest.mock import Mock
        q=torch.zeros(1,1,2,4)
        v=torch.zeros(1,1,4,4)
        g=torch.zeros(1,1,4)
        state=torch.ones(1,4,4,4)
        mod=SimpleNamespace(layer_idx=0)
        expected=(v.clone(),state.clone())
        ref=Mock(return_value=expected)
        fast=Mock(return_value=expected)
        stats=Counter()
        chunk_with_validation(mod,fast,ref,q,q,v,g,g,state,stats)
        chunk_with_validation(mod,fast,ref,q,q,v,g,g,state,stats,recurrent_step=True)
        chunk_with_validation(mod,fast,ref,q,q,v,g,g,state,stats,recurrent_step=True)
        self.assertEqual(ref.call_count,2)
        self.assertEqual(stats["verified"],2)
        self.assertEqual(stats["fla"],3)
        self.assertEqual(len(mod._qwen4_fla_checked),2)
        torch.testing.assert_close(state,torch.ones_like(state))

    def test_bad_decode_state_uses_reference_without_disabling_prefill(self):
        from qwen4.prefill_delta import chunk_with_validation
        from unittest.mock import Mock
        q=torch.zeros(1,1,2,4)
        v=torch.zeros(1,1,4,4)
        g=torch.zeros(1,1,4)
        state=torch.ones(1,4,4,4)
        mod=SimpleNamespace(layer_idx=0)
        ref=Mock(return_value=(v,state.clone()))
        fast=Mock(return_value=(v,state.clone()+1))
        stats=Counter()
        for _ in range(2):
            out,h=chunk_with_validation(mod,fast,ref,q,q,v,g,g,state,stats,recurrent_step=True)
            torch.testing.assert_close(h,state)
        self.assertEqual(fast.call_count,1)
        self.assertEqual(stats["fallback"],1)
        self.assertEqual(stats["reference"],1)
        fast.return_value=(v,state.clone())
        chunk_with_validation(mod,fast,ref,q,q,v,g,g,state,stats)
        self.assertEqual(stats["verified"],1)


@unittest.skipIf(torch is None or not torch.cuda.is_available(),"CUDA unavailable")
class RecurrentCudaTests(unittest.TestCase):
    def test_fla_grouped_value_recurrence_and_graph_replay(self):
        try:
            from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as fast
            from transformers.models.qwen4_moe.modeling_qwen4_moe import torch_recurrent_gated_delta_rule as reference
        except ImportError as exc:
            self.skipTest(str(exc))
        from qwen4.prefill_delta import check_chunk_parity
        torch.manual_seed(89)
        device="cuda"
        q=torch.randn(1,1,8,128,device=device,dtype=torch.bfloat16)
        k=torch.randn_like(q)
        v=torch.randn(1,1,16,128,device=device,dtype=q.dtype)
        g=-torch.rand(1,1,16,device=device)
        beta=torch.randn_like(g).sigmoid().to(q.dtype)
        state=torch.randn(1,16,128,128,device=device)*.05
        kw=dict(g=g,beta=beta,initial_state=state,output_final_state=True,use_qk_l2norm_in_kernel=True)
        original=state.clone()
        check_chunk_parity(fast(q,k,v,**kw),reference(q,k,v,**kw))
        torch.testing.assert_close(state,original,rtol=0,atol=0)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fast(q,k,v,**kw)
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            result=fast(q,k,v,**kw)
        for _ in range(4):
            q.normal_()
            k.normal_()
            v.normal_()
            expected=reference(q,k,v,**kw)
            graph.replay()
            check_chunk_parity(result,expected)
            state.copy_(expected[1])


if __name__=="__main__":
    unittest.main()
