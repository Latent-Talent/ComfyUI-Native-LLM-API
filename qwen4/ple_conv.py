"""Instance-local Qwen4 PLE dilated depthwise causal convolution.

The stock causal-conv1d kernel cannot handle dilation. Preserve the reference
cache update and activation rounding; use a compact Triton kernel on CUDA.
"""
import logging
from types import MethodType

import torch
import torch.nn.functional as F

LOG = logging.getLogger("native_llm_api.qwen4.ple")
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

if triton is not None:
    @triton.jit
    def _causal_conv(X, W, Y, C: tl.constexpr, T: tl.constexpr,
                     XSB: tl.constexpr, XSC: tl.constexpr, XST: tl.constexpr,
                     WSC: tl.constexpr, WSK: tl.constexpr,
                     WIDTH: tl.constexpr, DIL: tl.constexpr,
                     BLOCK: tl.constexpr, BATCH: tl.constexpr):
        # Output layout B,T,C for contiguous downstream residual streams.
        b = tl.program_id(0)
        i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        t = i // C
        c = i % C
        acc = tl.full((BLOCK,), 0., tl.float32)
        for j in tl.static_range(WIDTH):
            src = t - (WIDTH - 1 - j) * DIL
            x = tl.load(X + b * XSB + c * XSC + src * XST,
                        (t < T) & (src >= 0), 0).to(tl.float32)
            w = tl.load(W + c * WSC + j * WSK).to(tl.float32)
            acc += x * w
        rounded = acc.to(Y.dtype.element_ty).to(tl.float32)
        y = rounded / (1. + tl.exp(-rounded))
        tl.store(Y + b * T * C + i, y, t < T)


def reference_conv(x, w, dilation):
    length = x.shape[-1]
    return F.silu(F.conv1d(x.to(w.dtype), w.unsqueeze(1),
                          padding=(w.shape[-1] - 1) * dilation,
                          groups=x.shape[1], dilation=dilation)[..., :length]).to(x.dtype)


def fused_conv(x, w, dilation):
    if (triton is None or not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16)
            or x.dtype != w.dtype or w.device != x.device or x.ndim != 3
            or w.ndim != 2 or w.shape[0] != x.shape[1] or not 1 <= w.shape[1] <= 16):
        return reference_conv(x, w, dilation)
    b,c,t = x.shape
    if not t:
        return reference_conv(x, w, dilation)
    y = torch.empty((b,t,c), device=x.device, dtype=x.dtype)
    _causal_conv[(b,triton.cdiv(t*c,256))](
        x,w,y,c,t,*x.stride(),*w.stride(),w.shape[1],dilation,256,b,
        num_warps=4, enable_fp_fusion=False)
    return y.transpose(1,2)


def _short_conv(self, hidden_states, cache, **kwargs):
    seq_len = hidden_states.shape[1]
    x = hidden_states.transpose(1,2)
    w = self.conv1d.weight.squeeze(1)
    dilation = self.conv1d.dilation[0]
    if cache is not None:
        x = cache.update_conv_state(x, self.layer_idx, state_idx=1,
                                    conv_kernel_size=self.short_conv_state_len)
    use_fused = self._qwen4_ple_mode == "auto" and not getattr(self, "_qwen4_ple_failed", False)
    if use_fused:
        try:
            y = fused_conv(x,w,dilation)
            if x.is_cuda and not getattr(self, "_qwen4_ple_checked", False):
                # Check the actual full convolution once, before using it.
                torch.testing.assert_close(y, reference_conv(x,w,dilation), rtol=.02, atol=.01)
                self._qwen4_ple_checked = True
        except (RuntimeError, AssertionError, ValueError, ImportError, AttributeError) as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                raise
            self._qwen4_ple_failed = True
            LOG.warning("Qwen4 PLE fused convolution unavailable: %s", exc)
            y = reference_conv(x,w,dilation)
    else:
        y = reference_conv(x,w,dilation)
    if cache is not None:
        y = y[..., -seq_len:]
    return y.transpose(1,2)


def install_ple(model, mode="auto"):
    if mode == "reference":
        return
    if mode not in ("auto", "torch"):
        raise ValueError("Invalid PLE convolution backend")
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextPLELayer
    for module in model.modules():
        if isinstance(module, Qwen4MoeTextPLELayer):
            module._qwen4_ple_mode = mode
            module._short_conv = MethodType(_short_conv, module)
