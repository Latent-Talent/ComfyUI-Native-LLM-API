"""Fused HyperConnection pointwise math, preserving intermediate dtype rounding.

The projections and weight placement remain native ComfyUI ops. Only the
stateless mix/reinjection math is fused; no cache or weight pointer is retained.
"""
from types import MethodType
import logging
import torch
import torch.nn.functional as F

LOG=logging.getLogger("native_llm_api.qwen4.hyper")
try:
    import triton
    import triton.language as tl
except ImportError:
    triton=None

if triton is not None:
    @triton.jit
    def _mix(X,G,Y,H:tl.constexpr,C:tl.constexpr,R:tl.constexpr,B:tl.constexpr):
        i=tl.program_id(0)*B+tl.arange(0,B)
        row=i//H
        col=i%H
        acc=tl.full((B,),0.,tl.float32)
        for j in tl.static_range(C):
            offset=row*(C*H)+j*H+col
            x=tl.load(X+offset,row<R,0).to(tl.float32)
            g=tl.load(G+offset,row<R,0).to(tl.float32)
            sig=(1./(1.+tl.exp(-g))).to(G.dtype.element_ty).to(tl.float32)
            acc+=(sig*x).to(X.dtype.element_ty).to(tl.float32)
        tl.store(Y+i,acc/C,row<R)

    @triton.jit
    def _inject(X,Y,G,O,H:tl.constexpr,C:tl.constexpr,R:tl.constexpr,B:tl.constexpr):
        i=tl.program_id(0)*B+tl.arange(0,B)
        row=i//(H*C)
        stream=(i//H)%C
        col=i%H
        valid=row<R
        old=tl.load(X+i,valid,0).to(tl.float32)
        new=tl.load(Y+row*H+col,valid,0).to(tl.float32)
        w=tl.load(G+row*C+stream,valid,0).to(tl.float32)
        injection=(new*w).to(Y.dtype.element_ty).to(tl.float32)
        tl.store(O+i,old+injection,valid)


def reference_mix(x,gate,count,h):
    return (gate.sigmoid().unflatten(-1,(count,h))*x.unflatten(-1,(count,h))).mean(dim=-2)


def reference_inject(x,y,gate):
    return x+(y.unsqueeze(-2)*gate.unsqueeze(-1)).flatten(-2)


def can_fuse(*tensors):
    return (triton is not None and all(t.is_cuda and t.is_contiguous()
            and t.dtype==tensors[0].dtype and t.dtype in (torch.float16,torch.bfloat16)
            for t in tensors))


def mix(x,gate,count,h):
    if not can_fuse(x,gate) or count not in (2,4,8):
        return reference_mix(x,gate,count,h)
    rows=x.numel()//(count*h)
    y=torch.empty((*x.shape[:-1],h),device=x.device,dtype=x.dtype)
    _mix[(triton.cdiv(rows*h,256),)](x,gate,y,h,count,rows,256,
                                     num_warps=4,enable_fp_fusion=False)
    return y


def inject(x,y,gate):
    if not can_fuse(x,y,gate):
        return reference_inject(x,y,gate)
    h,c=y.shape[-1],gate.shape[-1]
    rows=y.numel()//h
    result=torch.empty_like(x)
    _inject[(triton.cdiv(rows*h*c,256),)](x,y,gate,result,h,c,rows,256,
                                         num_warps=4,enable_fp_fusion=False)
    return result


def checked(module,name,fast,reference,args):
    flag="_qwen4_"+name+"_checked"
    failed="_qwen4_"+name+"_failed"
    if getattr(module,failed,False):
        return reference(*args)
    try:
        result=fast(*args)
        if args[0].is_cuda and not getattr(module,flag,False):
            torch.testing.assert_close(result,reference(*args),rtol=.015,atol=.008)
            setattr(module,flag,True)
        return result
    except Exception as exc:
        from .kernel_errors import fatal_cuda_error
        if fatal_cuda_error(exc) or (args[0].is_cuda and torch.cuda.is_current_stream_capturing()):
            raise
        setattr(module,failed,True)
        LOG.warning("Qwen4 fused %s unavailable: %s",name,exc)
        return reference(*args)


def _hyper_forward(self,hyper_input):
    if self.training or hyper_input.shape[-1]!=self.hc_count*self.hidden_size:
        return type(self).forward(self,hyper_input)
    norm=self.hc_norm(hyper_input)
    # Both projections read the same normalized activation. Quantize it once
    # for ordinary decode, keeping native cast leases local to the helper.
    inject_logits=None
    if self.block_inject_weight is not None and norm.numel()==norm.shape[-1]:
        from .decode_quant import shared_decode_projections
        w,inject_logits=shared_decode_projections(
            self,"hyper",norm,(self.input_mix_weight_down,self.block_inject_weight))
    else:
        w=self.input_mix_weight_down(norm)
    w=F.silu(w/self.hc_count)
    gate=self.input_mix_weight_up(w)
    mixed=checked(self,"hyper_mix",mix,reference_mix,(norm,gate,self.hc_count,self.hidden_size))
    if self.block_inject_weight is None:
        return mixed
    if inject_logits is None:
        inject_logits=self.block_inject_weight(norm)
    weights=2*torch.sigmoid(inject_logits/self.hc_count)
    return mixed,hyper_input,weights


def _decoder_forward(self,hidden_states,position_embeddings,attention_mask=None,
                     conv_mask=None,cache=None,ple_input_ids=None,**kwargs):
    # Preserve reference layer sequencing, including cache writes and PLE.
    if self.ple is not None:
        hidden_states=hidden_states+self.ple(hidden_states,ple_input_ids,cache,conv_mask=conv_mask,**kwargs)
    hidden_states,hyper_input,weights=self.attn_hyper_connection(hidden_states)
    if self.layer_type=="linear_attention":
        hidden_states=self.linear_attn(hidden_states,cache=cache,attention_mask=conv_mask,**kwargs)
    else:
        hidden_states,_=self.self_attn(hidden_states,position_embeddings,
                                     attention_mask=attention_mask,cache=cache,**kwargs)
    hidden_states=checked(self,"hyper_inject_attn",inject,reference_inject,(hyper_input,hidden_states,weights))
    compiler=getattr(self,"_qwen4_decode_compiler",None)
    if compiler is not None:
        return compiler.tail(self,hidden_states,lambda x:_mlp_tail(self,x))
    return _mlp_tail(self,hidden_states)


def _mlp_tail(self,hidden_states):
    hidden_states,hyper_input,weights=self.mlp_hyper_connection(hidden_states)
    hidden_states=self.mlp(hidden_states)
    return checked(self,"hyper_inject_mlp",inject,reference_inject,(hyper_input,hidden_states,weights))


def install_hyper(model):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextGatedResidual,Qwen4MoeTextDecoderLayer)
    for module in model.modules():
        if type(module) is Qwen4MoeTextGatedResidual:
            module.forward=MethodType(_hyper_forward,module)
        elif type(module) is Qwen4MoeTextDecoderLayer:
            module.forward=MethodType(_decoder_forward,module)
