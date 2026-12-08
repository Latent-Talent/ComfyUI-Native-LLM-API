"""Graph-safe direct indexed GQA for single-token static QSA decode.

Split the selected index list into small tiles and reduce their online
softmax states. No full-capacity dense mask, KV gather tensors, host index
readback, or materialized repeated KV heads. Upstream indexer selections
are unique except for invalid padding. Prefill remains unchanged.
"""
import logging
import torch
from types import MethodType

LOG=logging.getLogger("native_llm_api.qwen4.indexed_decode")
try:
    import triton
    import triton.language as tl
except ImportError:
    triton=None

if triton is not None:
    @triton.jit
    def _partial(Q,K,V,I,P,M,L,
                 N:tl.constexpr,S:tl.constexpr,D:tl.constexpr,G:tl.constexpr,
                 QH:tl.constexpr,KH:tl.constexpr,KT:tl.constexpr,KD:tl.constexpr,
                 VH:tl.constexpr,VT:tl.constexpr,VD:tl.constexpr,
                 TILES:tl.constexpr,B:tl.constexpr,SCALE:tl.constexpr,PRECISION:tl.constexpr):
        tile=tl.program_id(0)
        head=tl.program_id(1)
        j=tile*B+tl.arange(0,B)
        h=tl.arange(0,16)
        d=tl.arange(0,D)
        ids=tl.load(I+j,j<S,other=-1)
        valid=(j<S)&(ids>=0)&(ids<N)
        q=tl.load(Q+(head*G+h[:,None])*QH+d[None,:],h[:,None]<G,0)
        k=tl.load(K+head*KH+ids[:,None]*KT+d[None,:]*KD,valid[:,None],0)
        v=tl.load(V+head*VH+ids[:,None]*VT+d[None,:]*VD,valid[:,None],0)
        scores=tl.dot(q,tl.trans(k))*SCALE
        # Finite sentinel avoids NaNs for a tile containing only padding.
        scores=tl.where(valid[None,:],scores,-1.0e30)
        maximum=tl.max(scores,axis=1)
        probs=tl.where(valid[None,:],tl.exp(scores-maximum[:,None]),0.)
        sums=tl.sum(probs,axis=1)
        if PRECISION == "fp32":
            # IEEE FP32 (not TF32): isolate intermediate probability rounding.
            out=tl.dot(probs,v.to(tl.float32),input_precision="ieee")
        elif PRECISION == "compensated":
            # Two BF16/FP16 tensor-core products, retaining the FP32
            # probability residual. V is already stored in the input dtype.
            hi=probs.to(v.dtype)
            lo=(probs-hi.to(tl.float32)).to(v.dtype)
            out=tl.dot(hi,v)+tl.dot(lo,v)
        else:
            out=tl.dot(probs.to(v.dtype),v)
        base=(head*G+h)*TILES+tile
        tl.store(P+base[:,None]*D+d[None,:],out,h[:,None]<G)
        tl.store(M+base,maximum,h<G)
        tl.store(L+base,sums,h<G)

    @triton.jit
    def _merge(P,M,L,O,TILES:tl.constexpr,D:tl.constexpr,T:tl.constexpr):
        head=tl.program_id(0)
        t=tl.arange(0,T)
        d=tl.arange(0,D)
        idx=head*TILES+t
        m=tl.load(M+idx,t<TILES,other=-1.0e30)
        l=tl.load(L+idx,t<TILES,other=0.)
        peak=tl.max(m,axis=0)
        w=tl.exp(m-peak)
        denom=tl.sum(w*l,axis=0)
        p=tl.load(P+idx[:,None]*D+d[None,:],t[:,None]<TILES,0.)
        out=tl.sum(p*w[:,None],axis=0)/tl.maximum(denom,1.0e-20)
        tl.store(O+head*D+d,out)


def eligible(q,k,v,indices):
    return (triton is not None and q.is_cuda and q.ndim==4 and q.shape[0]==1
            and q.shape[2]==1 and q.shape[-1] in (64,128,256)
            and k.shape==v.shape and k.ndim==4 and k.shape[0]==1
            and k.shape[-1]==q.shape[-1] and k.shape[1]>0
            and q.shape[1]%k.shape[1]==0 and 1<=q.shape[1]//k.shape[1]<=16
            and q.dtype==k.dtype==v.dtype and q.dtype in (torch.bfloat16,torch.float16)
            and q.device==k.device==v.device==indices.device
            and q.stride(-1)==1 and indices.ndim==3 and indices.shape[:2]==(1,1)
            and indices.shape[-1]>0 and indices.dtype in (torch.int32,torch.int64))


def indexed_attention(q,k,v,indices,scale,precision="legacy"):
    if precision not in ("legacy","compensated","fp32"):
        raise ValueError("Unsupported indexed attention precision")
    if not eligible(q,k,v,indices):
        raise ValueError("Unsupported indexed decode geometry")
    h,d=q.shape[1],q.shape[-1]
    kv=k.shape[1]
    n,s=k.shape[-2],indices.shape[-1]
    block=32
    tiles=triton.cdiv(s,block)
    if tiles>256:
        raise ValueError("Indexed decode selection exceeds supported tile count")
    partial=torch.empty((h,tiles,d),dtype=torch.float32,device=q.device)
    maxima=torch.empty((h,tiles),dtype=torch.float32,device=q.device)
    sums=torch.empty_like(maxima)
    out=torch.empty((1,1,h,d),dtype=q.dtype,device=q.device)
    ids=indices.contiguous()
    _partial[(tiles,kv)](q,k,v,ids,partial,maxima,sums,n,s,d,h//kv,
        q.stride(1),k.stride(1),k.stride(2),k.stride(3),
        v.stride(1),v.stride(2),v.stride(3),tiles,block,float(scale),precision,num_warps=4)
    _merge[(h,)](partial,maxima,sums,out,tiles,d,triton.next_power_of_2(tiles),
                 num_warps=8 if tiles>=64 else 4)
    return out


def reference_attention(module,q,k,v,indices,kwargs):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import build_attention_mask_from_topk
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    mask=build_attention_mask_from_topk(module.config,topk_indices=indices,
                                       query_states=q,kv_length=k.shape[-2])
    out,_=sdpa_attention_forward(module,q,k,v,mask,dropout=0.,
                                scaling=module.scaling,indices=indices,**kwargs)
    return out


def _measure(fn,repeats=5):
    from .optimization_policy import tuning_policy
    if tuning_policy()=="robust":
        from .grouped_experts import _event_kernel_ms
        return _event_kernel_ms(fn,torch.cuda.current_device(),repeats=repeats)
    start=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)/repeats


class Selector:
    """Request-local calibration; never benchmark or synchronize in capture."""
    def __init__(self, mode="legacy"):
        self.mode=mode
        self.choices={}
        self.used=0

    def run(self,module,q,k,v,indices,kwargs):
        ref=lambda:reference_attention(module,q,k,v,indices,kwargs)
        if self.mode == "static_sdpa" or not eligible(q,k,v,indices):
            return ref()
        # Shape/stride signature matters to the Triton specialization. Use
        # one decision per geometry, but check parity on every layer before
        # its first capture.
        signature=(q.device,q.dtype,tuple(q.shape),q.stride(),tuple(k.shape),
                   k.stride(),v.stride(),tuple(indices.shape),indices.dtype,float(module.scaling))
        key=(id(module),signature)
        choice=self.choices.get(key)
        if choice is False:
            return ref()
        fast=lambda:indexed_attention(q,k,v,indices,module.scaling,precision=self.mode)
        if choice is True:
            return fast()
        if torch.cuda.is_current_stream_capturing():
            return ref()
        try:
            actual=fast()
            expected=ref()
            torch.testing.assert_close(actual,expected,rtol=.015,atol=.003)
            # Only use the new kernel if measured attention time improves.
            # Includes mask construction/allocations for the reference.
            fast_ms=_measure(fast)
            ref_ms=_measure(ref)
            # Explicit precision experiments must measure the requested
            # kernel, even if slower. Keep the existing automatic legacy
            # speed gate and all per-layer numerical checks.
            use=self.mode!="legacy" or fast_ms<.95*ref_ms
            self.choices[key]=use
            self.used+=int(use)
            LOG.info("Qwen4 indexed QSA layer=%d fast=%.3fms sdpa=%.3fms selected=%s precision=%s max_abs=%.6g rmse=%.6g",
                     module.layer_idx,fast_ms,ref_ms,"indexed" if use else "sdpa",self.mode,
                     (actual.float()-expected.float()).abs().max().item(),
                     (actual.float()-expected.float()).square().mean().sqrt().item())
            return expected
        except Exception as exc:
            from .kernel_errors import fatal_cuda_error
            if fatal_cuda_error(exc):
                raise
            self.choices[key]=False
            LOG.warning("Qwen4 indexed QSA unavailable for layer %s: %s",module.layer_idx,exc)
            return ref()


def install_static_attention(layers, mode="legacy", pair_mode=False):
    """Only intercept post-prefill static QSA, restore every instance on exit."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb
    selector=Selector(mode)
    originals=[]
    if mode == "static_upstream" or (triton is None and mode != "static_sdpa"):
        return originals,selector
    for layer in layers:
        if layer.layer_type!="indexed_attention":
            continue
        module=layer.self_attn
        original=module.forward
        originals.append((module,"forward" in vars(module),vars(module).get("forward")))
        def forward(self,hidden_states,position_embeddings,attention_mask=None,cache=None,
                    _original=original,**kwargs):
            shapes=((1,1),(1,2)) if pair_mode else ((1,1),)
            if (self.training or not hidden_states.is_cuda or tuple(hidden_states.shape[:2]) not in shapes
                    or cache is None or not getattr(cache.layers[self.layer_idx],"_qwen4_static_qsa",False)
                    or kwargs.get("output_attentions",False) or kwargs.get("softcap") is not None
                    or kwargs.get("position_bias") is not None):
                return _original(hidden_states,position_embeddings,attention_mask=attention_mask,
                                 cache=cache,**kwargs)
            # Same projection, rotary, cache update and indexer as pinned
            # upstream. A fallback must reuse these states, not append again.
            shape=hidden_states.shape[:-1]
            hs=(*shape,-1,self.head_dim)
            from .decode_quant import shared_pair_projections
            qp,kp,vp=shared_pair_projections(self,"qsa_pair",hidden_states,
                                            (self.q_proj,self.k_proj,self.v_proj))
            q,gate=qp.view(*shape,-1,self.head_dim*2).chunk(2,dim=-1)
            gate=gate.reshape(*shape,-1)
            q=self.q_norm(q.view(hs)).transpose(1,2)
            k=self.k_norm(kp.view(hs)).transpose(1,2)
            v=vp.view(hs).transpose(1,2)
            q,k=apply_rotary_pos_emb(q,k,*position_embeddings)
            k,v=cache.update(k,v,self.layer_idx,kwargs=kwargs)
            indices=self.indexer(hidden_states=hidden_states,position_embeddings=position_embeddings,
                                 attention_mask=attention_mask,cache=cache,**kwargs)
            if q.shape[2]==2:
                # One pair projection/indexer update, independent selected
                # rows for each causal query. Keep the proven single-query
                # indexed kernel and its layer-specific validation.
                out=torch.cat([selector.run(self,q[:,:,i:i+1],k,v,indices[:,i:i+1],kwargs)
                               for i in range(2)],dim=1)
            else:
                out=selector.run(self,q,k,v,indices,kwargs)
            out=out.reshape(*shape,-1).contiguous()*torch.sigmoid(gate)
            return self.o_proj(out),None
        module.forward=MethodType(forward,module)
    return originals,selector


def restore_static_attention(originals):
    for module,had,old in reversed(originals):
        if had:
            module.forward=old
        else:
            del module.forward
