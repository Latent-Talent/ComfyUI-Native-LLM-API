"""Reuse native ConvRot INT8 activations across sibling text projections.

Uses Kitchen's existing CUDA CUTLASS GEMM on the canonical quantized
weight, within Comfy's native cast lease. Does not concatenate weights,
retain device weight pointers, change quantization, or intercept decode.
"""
from collections import Counter
from contextlib import contextmanager
from types import MethodType
import logging
import torch

LOG=logging.getLogger("native_llm_api.qwen4.prefill_quant")


def supported_linear(module):
    return (getattr(module,"quant_format",None)=="int8_tensorwise"
            and getattr(module,"bias",None) is None
            and getattr(module,"pre_quant_scale",None) is None
            and getattr(module,"input_scale",None) is None
            and getattr(module,"in_features",0)%256==0
            and getattr(module,"out_features",0)%16==0)


def canonical_weight(weight,k,n):
    p=getattr(weight,"_params",None)
    q=getattr(weight,"_qdata",None)
    if (p is None or q is None or not getattr(p,"convrot",False)
            or getattr(p,"convrot_groupsize",None)!=256
            or getattr(p,"transposed",False) or getattr(p,"mma_packed",False)
            or getattr(p,"tiled",False) or getattr(p,"correction",None) is not None
            or q.dtype!=torch.int8 or tuple(q.shape)!=(n,k)
            or not q.is_contiguous()):
        return None
    scale=getattr(p,"scale",None)
    if scale is None or scale.numel()!=n:
        return None
    return q,scale


class SharedActivation:
    """At most one input and its quantized representation stay live."""
    def __init__(self):
        self.clear()
    def clear(self):
        self.source=None
        self.version=None
        self.value=None
    def get(self,x,quantize):
        try:
            version=x._version
        except RuntimeError:
            # Inference tensors lack a version counter. Eligible sibling
            # projections do not modify their source in place.
            version=None
        hit=self.source is x and self.version==version
        if not hit:
            self.clear()
            self.value=quantize(x.reshape(-1,x.shape[-1]).contiguous(),256)
            self.source=x
            self.version=version
        return self.value,hit


def projection_groups(model):
    """Known shared-input groups of the pinned Qwen4 reference model."""
    for layer in model.layers:
        for hc in (getattr(layer,"attn_hyper_connection",None),
                   getattr(layer,"mlp_hyper_connection",None)):
            if hc is not None:
                yield tuple(getattr(hc,n,None) for n in ("input_mix_weight_down","block_inject_weight"))
        delta=getattr(layer,"linear_attn",None)
        if delta is not None:
            yield tuple(getattr(delta,n,None) for n in
                        ("in_proj_qkv","in_proj_z","in_proj_b","in_proj_a"))
        attn=getattr(layer,"self_attn",None)
        if attn is not None:
            yield (attn.q_proj,attn.k_proj,attn.v_proj,attn.indexer.index_qk_proj)
        shared=getattr(getattr(layer,"mlp",None),"shared_expert",None)
        if shared is not None:
            yield (shared.gate_proj,shared.up_proj)


class NativeSharedGemm:
    def __init__(self,backend,ops,validate_new=True):
        self.backend,self.ops=backend,ops
        self.validate_new=validate_new
        self.cache=SharedActivation()
        self.stats=Counter()

    def run(self,mod,x,original):
        k,n=mod.in_features,mod.out_features
        if (not x.is_cuda or x.ndim<2 or x.shape[-1]!=k
                or x.dtype not in (torch.bfloat16,torch.float16)
                or x.numel()//k<16 or mod.training
                or getattr(mod,"_full_precision_mm",True)
                or getattr(mod,"comfy_force_forward",False)
                or getattr(mod,"comfy_force_cast_weights",False)
                or getattr(mod,"weight_function",()) or getattr(mod,"bias_function",())
                or getattr(mod,"weight_lowvram_function",None) is not None
                or getattr(mod,"bias_lowvram_function",None) is not None
                or getattr(mod,"_combined_linear",None) is not None
                or getattr(mod,"_qwen4_shared_quant_failed",False)
                or canonical_weight(mod.weight,k,n) is None):
            return original(x)
        b=self.backend
        if (not b._cuda_device_supports_cutlass_int8_dequant(x)
                or b._DISABLE_CUTLASS_INT8
                or k>b._CONVROT_FUSED_MAX_K
                or not b._convrot_fused_shared_memory_fits(x.reshape(-1,k),k,256)):
            return original(x)
        # Short conditioning requests should not execute both the native
        # and experimental projection on every cold module. Already-verified
        # modules still reuse activations; otherwise execute the native path.
        signature=(x.device,x.dtype)
        checked=getattr(mod,"_qwen4_shared_quant_checked",set())
        if not self.validate_new and signature not in checked:
            self.stats["native_unverified"]+=1
            return original(x)
        expected=None
        try:
            self.ops.run_every_op()
            (q,xscale),hit=self.cache.get(x,b.quantize_int8_rowwise_convrot64)
            with self.ops.CastBiasWeightContext(
                    mod,input=None,dtype=mod.weight.dtype,device=x.device,
                    bias_dtype=x.dtype,offloadable=True,
                    compute_dtype=x.dtype,want_requant=True) as (weight,bias):
                if bias is not None or canonical_weight(weight,k,n) is None:
                    raise ValueError("Incompatible resident INT8 weight")
                w,scale=canonical_weight(weight,k,n)
                scale=b._int8_weight_scale_arg(scale,x.device).reshape(-1)
                out=torch.empty((q.shape[0],n),device=x.device,dtype=x.dtype)
                wrap=b._wrap_for_dlpack
                used=b._C.cutlass_int8_dequant(
                    wrap(q),wrap(w),wrap(xscale),wrap(scale),
                    wrap(b._empty_cuda_tensor(x.device,x.dtype)),wrap(out),
                    b.DTYPE_TO_CODE[x.dtype],torch.cuda.current_stream(x.device).cuda_stream)
                if not used:
                    raise RuntimeError("Native CUTLASS declined shared projection")
            result=out.reshape(*x.shape[:-1],n)
            signature=(x.device,x.dtype)
            checked=getattr(mod,"_qwen4_shared_quant_checked",set())
            if signature not in checked:
                expected=original(x)
                torch.testing.assert_close(result,expected,rtol=0,atol=0)
                checked.add(signature)
                mod._qwen4_shared_quant_checked=checked
                self.stats["verified"]+=1
            self.stats["projections"]+=1
            self.stats["quant_reused" if hit else "quantized"]+=1
            return result
        except Exception as exc:
            from .kernel_errors import fatal_cuda_error
            if fatal_cuda_error(exc):
                raise
            mod._qwen4_shared_quant_failed=True
            self.cache.clear()
            self.stats["fallback"]+=1
            LOG.warning("Qwen4 shared INT8 projection rejected: %s",str(exc).splitlines()[0])
            return expected if expected is not None else original(x)


@contextmanager
def shared_quant_context(model,enabled,device,*,validate_new=True):
    if not enabled or device.type!="cuda":
        yield Counter()
        return
    try:
        import comfy.ops as ops
        import comfy_kitchen.backends.cuda as b
        names=("quantize_int8_rowwise_convrot64","_C","_wrap_for_dlpack",
               "_int8_weight_scale_arg","_empty_cuda_tensor","DTYPE_TO_CODE",
               "_DISABLE_CUTLASS_INT8","_CONVROT_FUSED_MAX_K",
               "_convrot_fused_shared_memory_fits","_cuda_device_supports_cutlass_int8_dequant")
        if not all(hasattr(b,n) for n in names) or not hasattr(b._C,"cutlass_int8_dequant"):
            raise ImportError("Kitchen native prequantized CUTLASS interface unavailable")
    except (ImportError,AttributeError,RuntimeError) as exc:
        LOG.info("Qwen4 shared quantization unavailable: %s",exc)
        yield Counter()
        return
    engine=NativeSharedGemm(b,ops,validate_new=validate_new)
    originals=[]
    seen=set()
    try:
        for group in projection_groups(model):
            members=[m for m in group if m is not None and supported_linear(m)]
            if len(members)<2:
                continue
            for mod in members:
                if mod in seen:
                    continue
                seen.add(mod)
                original=mod.forward
                originals.append((mod,"forward" in vars(mod),vars(mod).get("forward")))
                def wrapped(self,x,*args,_original=original,**kwargs):
                    if args or kwargs:
                        return _original(x,*args,**kwargs)
                    return engine.run(self,x,_original)
                mod.forward=MethodType(wrapped,mod)
        yield engine.stats
    finally:
        engine.cache.clear()
        for mod,had,old in reversed(originals):
            if had:
                mod.forward=old
            else:
                del mod.forward
        LOG.info("Qwen4 prefill shared quantization: eligible_modules=%d %s",len(seen),dict(engine.stats))
