"""Prefill projection reuse, FLA parity/fallback, and optional GPU checks."""
import os
import unittest
from collections import Counter
from types import SimpleNamespace
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch unavailable")
class PrefillAccelerationTests(unittest.TestCase):
    def test_shared_activation_retains_only_last_input_and_checks_version(self):
        from qwen4.prefill_quant import SharedActivation
        cache=SharedActivation()
        calls=[]
        def quantize(x,group):
            calls.append(group)
            return x.clone(),torch.ones(1)
        x=torch.randn(2,3,256)
        self.assertFalse(cache.get(x,quantize)[1])
        self.assertTrue(cache.get(x,quantize)[1])
        x.add_(1)
        self.assertFalse(cache.get(x,quantize)[1])
        y=x.clone()
        self.assertFalse(cache.get(y,quantize)[1])
        self.assertIs(cache.source,y)
        self.assertEqual(calls,[256,256,256])
        cache.clear()
        self.assertIsNone(cache.source)

    def test_canonical_convrot_weight_geometry(self):
        from qwen4.prefill_quant import canonical_weight
        p=SimpleNamespace(convrot=True,convrot_groupsize=256,
                          scale=torch.ones(16),mma_packed=False)
        w=SimpleNamespace(_qdata=torch.zeros(16,256,dtype=torch.int8),_params=p)
        self.assertIsNotNone(canonical_weight(w,256,16))
        p.mma_packed=True
        self.assertIsNone(canonical_weight(w,256,16))
        p.mma_packed=False
        p.convrot=False
        self.assertIsNone(canonical_weight(w,256,16))

    def test_delta_validation_and_failed_state_fallback(self):
        from qwen4.prefill_delta import chunk_with_validation
        q=torch.randn(1,8,2,16)
        v=q.clone()
        g=torch.zeros(1,8,2)
        beta=torch.ones_like(g)
        h=torch.zeros(1,2,16,16)
        module=SimpleNamespace(layer_idx=1)
        stats=Counter()
        def ref(q,k,v,**kw):
            return v.clone(),kw["initial_state"].clone()+1
        def fast(q,k,v,**kw):
            return ref(q,k,v,**kw)
        actual=chunk_with_validation(module,fast,ref,q,q,v,g,beta,h,stats)
        torch.testing.assert_close(actual[1],h+1)
        self.assertEqual(stats["verified"],1)
        chunk_with_validation(module,fast,ref,q,q,v,g,beta,h,stats)
        self.assertEqual(stats["verified"],1)
        self.assertEqual(stats["fla"],2)
        bad=SimpleNamespace(layer_idx=2)
        def wrong(q,k,v,**kw):
            out,state=ref(q,k,v,**kw)
            return out,state+2
        actual=chunk_with_validation(bad,wrong,ref,q,q,v,g,beta,h,stats)
        torch.testing.assert_close(actual[1],h+1)
        self.assertEqual(stats["fallback"],1)
        chunk_with_validation(bad,wrong,ref,q,q,v,g,beta,h,stats)
        self.assertEqual(stats["reference"],1)
        self.assertEqual(stats["fallback"],1)

    def test_delta_prefill_sequence_matches_pinned_reference(self):
        from qwen4.prefill_delta import _ordinary_prefill
        from qwen4.runtime import reference_classes
        try:
            refs=reference_classes()
            from transformers.models.qwen4_moe import modeling_qwen4_moe as ref
        except (RuntimeError,ImportError):
            if os.environ.get("QWEN4_REQUIRE_REFERENCE")=="1":
                raise
            self.skipTest("Pinned reference unavailable")
        cfg=refs.config(hidden_size=32,num_hidden_layers=1,
                        layer_types=["linear_attention"],ple_layer_ids=[],
                        linear_key_head_dim=16,linear_value_head_dim=16,
                        linear_num_key_heads=2,linear_num_value_heads=4,
                        linear_conv_kernel_dim=4)
        torch.manual_seed(17)
        mod=ref.Qwen4MoeTextGatedDeltaNet(cfg,0).eval()
        a,b=refs.cache(config=cfg),refs.cache(config=cfg)
        stats=Counter()
        with torch.no_grad():
            for t in (3,7,2):
                x=torch.randn(1,t,32)
                expected=mod(x,cache=a)
                actual=_ordinary_prefill(mod,x,b,None,{},ref.torch_chunk_gated_delta_rule,ref,stats)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                torch.testing.assert_close(a.get_conv_state(0),b.get_conv_state(0),rtol=0,atol=0)
                torch.testing.assert_close(a.get_recurrent_state(0),b.get_recurrent_state(0),rtol=0,atol=0)
                torch.testing.assert_close(a.get_seq_length(),b.get_seq_length(),rtol=0,atol=0)

    def test_optional_cuda_fla_grouped_value_state(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            from transformers.models.qwen4_moe.modeling_qwen4_moe import torch_chunk_gated_delta_rule
        except ImportError:
            self.skipTest("FLA and reference required")
        from qwen4.prefill_delta import check_chunk_parity
        torch.manual_seed(19)
        for dtype in (torch.bfloat16,torch.float16):
            state=None
            for t in (128,65):
                q=torch.randn(1,t,4,128,device="cuda",dtype=dtype)
                k=torch.randn_like(q)
                v=torch.randn(1,t,8,128,device="cuda",dtype=dtype)
                g=-torch.rand(1,t,8,device="cuda",dtype=torch.float32)*.1
                beta=torch.rand(1,t,8,device="cuda",dtype=dtype)
                kw=dict(g=g,beta=beta,initial_state=state,output_final_state=True,
                        use_qk_l2norm_in_kernel=True)
                with torch.no_grad():
                    actual=chunk_gated_delta_rule(q,k,v,**kw)
                    expected=torch_chunk_gated_delta_rule(q,k,v,**kw)
                check_chunk_parity(actual,expected)
                state=expected[1]

    def test_optional_native_shared_quant_dispatch(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        try:
            import comfy.ops as ops
            import comfy_kitchen.backends.cuda as backend
            from comfy_kitchen.tensor.int8 import TensorCoreINT8Layout
        except ImportError:
            self.skipTest("Native ComfyUI/Kitchen INT8 required")
        # Real native checkpoint compatibility is additionally checked by
        # runtime exact parity before enabling each sibling projection.
        from qwen4.prefill_quant import SharedActivation
        cache=SharedActivation()
        x=torch.randn(128,256,device="cuda",dtype=torch.bfloat16)
        (a,s),hit=cache.get(x,backend.quantize_int8_rowwise_convrot64)
        self.assertFalse(hit)
        (b,t),hit=cache.get(x,backend.quantize_int8_rowwise_convrot64)
        self.assertTrue(hit)
        self.assertIs(a,b)
        self.assertIs(s,t)
