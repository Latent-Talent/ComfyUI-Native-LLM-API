"""Shared single-row ConvRot quantization for sibling native INT8 projections.

Kitchen v0.2.42's fused M=1 path performs rotation/quantization inside each
GEMV block. Where several projections read the same activation, quantize it
once, use the native prequantized GEMV, and keep all scratch local to the
group. No persistent weight pointers, tensor caches, or graph-crossing
activation references. Ordinary forwards remain the exact-parity fallback.
"""
import logging
import os
import torch
from .prefill_quant import supported_linear, canonical_weight
from .kernel_errors import fatal_cuda_error

LOG=logging.getLogger("native_llm_api.qwen4.decode_quant")


def eligible_linear(mod):
    return (supported_linear(mod)
            and not mod.training
            and not getattr(mod,"_full_precision_mm",True)
            and not getattr(mod,"comfy_force_forward",False)
            and not getattr(mod,"comfy_force_cast_weights",False)
            and not getattr(mod,"weight_function",())
            and not getattr(mod,"bias_function",())
            and getattr(mod,"weight_lowvram_function",None) is None
            and getattr(mod,"bias_lowvram_function",None) is None
            and getattr(mod,"_combined_linear",None) is None
            and canonical_weight(mod.weight,mod.in_features,mod.out_features) is not None)


def shared_decode_projections(owner, name, x, modules):
    """Run siblings with one quantized activation after actual output checks.

    Invoked explicitly by the decoder (not a global Linear monkey patch).
    It is safe to record inside a native graph once the warmup has validated
    the group. All inputs, activations and results obey the enclosing native
    graph's allocation lifetime.
    """
    def reference():
        return tuple(mod(x) for mod in modules)
    if (os.environ.get("QWEN4_SHARED_DECODE_QUANT","auto").lower() in ("0","off","false")
            or not x.is_cuda or x.ndim<2 or x.numel()!=x.shape[-1]
            or x.dtype not in (torch.bfloat16,torch.float16)
            or x.shape[-1]%256):
        return reference()
    key=(name,str(x.device),str(x.dtype),tuple(x.shape))
    checks=getattr(owner,"_qwen4_shared_decode_checks",None)
    if checks is None:
        checks=owner._qwen4_shared_decode_checks={}
    decision=checks.get(key)
    if decision is False:
        return reference()
    capture=torch.cuda.is_current_stream_capturing()
    if capture and decision is not True:
        return reference()
    try:
        import comfy.ops as ops
        import comfy_kitchen.backends.cuda as b
        eligible=tuple(eligible_linear(mod) and mod.in_features==x.shape[-1]
                       for mod in modules)
        if (sum(eligible)<2 or not hasattr(b,"int8_gemv_dequant")
                or not hasattr(b,"quantize_int8_rowwise_convrot64")
                or not hasattr(b,"_int8_weight_scale_arg")
                or not hasattr(b,"_convrot_fused_shared_memory_fits")
                or not b._convrot_fused_shared_memory_fits(
                    x.reshape(1,-1),x.shape[-1],256)):
            return reference()
        q,xscale=b.quantize_int8_rowwise_convrot64(x.reshape(1,-1).contiguous(),256)
        actual=[]
        for mod,enabled in zip(modules,eligible):
            if not enabled:
                actual.append(mod(x))
                continue
            ops.run_every_op()
            with ops.CastBiasWeightContext(
                    mod,input=None,dtype=mod.weight.dtype,device=x.device,
                    bias_dtype=x.dtype,offloadable=True,compute_dtype=x.dtype,
                    want_requant=True) as (weight,bias):
                canonical=canonical_weight(weight,mod.in_features,mod.out_features)
                if canonical is None or bias is not None:
                    raise RuntimeError("Native resident INT8 layout changed")
                w,scale=canonical
                scale=b._int8_weight_scale_arg(scale,x.device)
                y=b.int8_gemv_dequant(q,w,xscale,scale,None,x.dtype)
                actual.append(y.reshape(*x.shape[:-1],mod.out_features))
        actual=tuple(actual)
        if decision is True:
            return actual
        expected=reference()
        for a,e in zip(actual,expected):
            torch.testing.assert_close(a,e,rtol=0,atol=0)
        count=1 if decision is None else decision+1
        checks[key]=True if count>=2 else count
        if count>=2:
            LOG.debug("Qwen4 shared decode INT8 verified %s: %d projections",
                      name,sum(eligible))
        return expected
    except Exception as exc:
        if fatal_cuda_error(exc) or capture:
            raise
        checks[key]=False
        LOG.info("Qwen4 shared decode INT8 retained native forwards for %s: %s",
                 name,str(exc).splitlines()[0])
        return reference()
