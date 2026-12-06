"""Single-token native RMSNorm fusion.

The caller holds the ComfyUI cast lease. No weight pointer escapes that
lease. Grouped and ungrouped RMS normalization preserve the reference's
float32 normalization and weight arithmetic; unsupported or nonmatching
implementations fall back before CUDA graph recording.
"""
import logging
import os
import torch
from .kernel_errors import fatal_cuda_error

LOG=logging.getLogger("native_llm_api.qwen4.decode_norm")
try:
    import triton
    import triton.language as tl
except ImportError:
    triton=None

if triton is not None:
    @triton.jit
    def _rms(X,W,Y,H:tl.constexpr,G:tl.constexpr,EPS:tl.constexpr,B:tl.constexpr):
        p=tl.program_id(0)
        i=tl.arange(0,B)
        col=(p%(H//G))*G+i
        x=tl.load(X+p*G+i,i<G,0).to(tl.float32)
        w=tl.load(W+col,i<G,0).to(tl.float32)
        variance=tl.sum(x*x,0)/G
        norm=x*tl.rsqrt(variance+EPS)
        tl.store(Y+p*G+i,norm*(1.+w),i<G)


def managed_rms(module,x,w,reference):
    if (triton is None or os.environ.get("QWEN4_FUSED_DECODE_NORM","auto").lower()
            in ("0","off","false") or not x.is_cuda or torch.version.hip is not None
            or module.training or x.dtype not in (torch.float16,torch.bfloat16)
            or not x.is_contiguous() or not w.is_contiguous()
            or w.ndim!=1 or x.shape[-1]!=w.numel() or x.ndim<1
            or x.numel()//x.shape[-1]>32):
        return reference()
    h=x.shape[-1]
    g=getattr(module,"group_size",None) or h
    eps=getattr(module,"eps",None)
    if not isinstance(g,int) or g<=0 or h%g or g>16384 or not isinstance(eps,(float,int)):
        return reference()
    key=(str(x.device),str(x.dtype),str(w.dtype),h,g)
    checks=getattr(module,"_qwen4_decode_norm_checks",None)
    if checks is None:
        checks=module._qwen4_decode_norm_checks={}
    decision=checks.get(key)
    capture=torch.cuda.is_current_stream_capturing()
    if decision is False or (capture and decision is not True):
        return reference()
    try:
        y=torch.empty_like(x)
        _rms[(x.numel()//g,)](x,w,y,h,g,float(eps),triton.next_power_of_2(g),
                               num_warps=4 if g<=4096 else 8,enable_fp_fusion=False)
        if decision is True:
            return y
        expected=reference()
        # Require exact output on two independent activations. The reference
        # reduction order may differ for some shapes, so do not force fusion.
        torch.testing.assert_close(y,expected,rtol=0,atol=0)
        count=1 if decision is None else decision+1
        checks[key]=True if count>=2 else count
        return expected
    except Exception as exc:
        if fatal_cuda_error(exc) or capture:
            raise
        checks[key]=False
        LOG.debug("Qwen4 fused RMSNorm retained reference: %s",str(exc).splitlines()[0])
        return reference()
