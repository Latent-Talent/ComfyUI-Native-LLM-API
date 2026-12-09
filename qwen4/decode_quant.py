"""Shared single-row ConvRot quantization for sibling native INT8 projections.

Kitchen v0.2.42's fused M=1 path performs rotation/quantization inside each
GEMV block. Where several projections read the same activation, quantize it
once, use the native prequantized GEMV, and keep all scratch local to the
group. No persistent weight pointers, tensor caches, or graph-crossing
activation references. Ordinary forwards remain the exact-parity fallback.
"""
import logging
import os
from contextvars import ContextVar
from contextlib import contextmanager,ExitStack
import torch
from .prefill_quant import supported_linear, canonical_weight
from .kernel_errors import fatal_cuda_error

LOG=logging.getLogger("native_llm_api.qwen4.decode_quant")
try:
    import triton
    import triton.language as tl
except ImportError:
    triton=None

_DENSE_TIMINGS={}
_QUANT_TIMINGS={}
_PAIR_DENSE=ContextVar("qwen4_pair_dense",default=False)
_PAIR_BUNDLE=ContextVar("qwen4_pair_bundle",default=False)


@contextmanager
def pair_bundle_mode(enabled):
    token=_PAIR_BUNDLE.set(bool(enabled))
    try:
        yield
    finally:
        _PAIR_BUNDLE.reset(token)



@contextmanager
def pair_dense_mode(enabled):
    token=_PAIR_DENSE.set(bool(enabled))
    try:
        yield
    finally:
        _PAIR_DENSE.reset(token)


def pair_dense_enabled():
    return _PAIR_DENSE.get()


if triton is not None:
    @triton.jit
    def _dense_dp4a(X,W,XS,WS,Y,K4:tl.constexpr,N:tl.constexpr,
                    BN:tl.constexpr,BK:tl.constexpr):
        rows=tl.program_id(0)*BN+tl.arange(0,BN)
        cols=tl.arange(0,BK)
        acc=tl.full((BN,BK),0,tl.int32)
        for step in range(tl.cdiv(K4,BK)):
            c=step*BK+cols
            w=tl.load(W+rows[:,None]*K4+c[None,:],
                      (rows[:,None]<N)&(c[None,:]<K4),0)
            x=tl.load(X+c,c<K4,0)
            acc=tl.inline_asm_elementwise(
                "dp4a.s32.s32 $0, $1, $2, $3;",
                constraints="=r,r,r,r",args=[w,x[None,:],acc],
                dtype=tl.int32,is_pure=True,pack=1)
        total=tl.sum(acc,1).to(tl.float32)
        ws=tl.load(WS+rows,rows<N,0.).to(tl.float32)
        xs=tl.load(XS).to(tl.float32)
        tl.store(Y+rows,total*xs*ws,rows<N)

    @triton.jit
    def _dense_pair_dp4a(X,W,XS,WS,Y,K4:tl.constexpr,N:tl.constexpr,
                         BN:tl.constexpr,BK:tl.constexpr):
        rows=tl.program_id(0)*BN+tl.arange(0,BN)
        cols=tl.arange(0,BK)
        a0=tl.full((BN,BK),0,tl.int32)
        a1=tl.full((BN,BK),0,tl.int32)
        for step in range(tl.cdiv(K4,BK)):
            c=step*BK+cols
            w=tl.load(W+rows[:,None]*K4+c[None,:],(rows[:,None]<N)&(c[None,:]<K4),0)
            x0=tl.load(X+c,c<K4,0)
            x1=tl.load(X+K4+c,c<K4,0)
            a0=tl.inline_asm_elementwise("dp4a.s32.s32 $0, $1, $2, $3;",
                constraints="=r,r,r,r",args=[w,x0[None,:],a0],dtype=tl.int32,is_pure=True,pack=1)
            a1=tl.inline_asm_elementwise("dp4a.s32.s32 $0, $1, $2, $3;",
                constraints="=r,r,r,r",args=[w,x1[None,:],a1],dtype=tl.int32,is_pure=True,pack=1)
        ws=tl.load(WS+rows,rows<N,0.).to(tl.float32)
        for t in tl.static_range(2):
            total=tl.sum(a0 if t==0 else a1,1).to(tl.float32)
            xs=tl.load(XS+t).to(tl.float32)
            tl.store(Y+t*N+rows,total*xs*ws,rows<N)


    @triton.jit
    def _dense_pair_bundle_tile(X,W,XS,WS,Y,tile,K4:tl.constexpr,N:tl.constexpr,
                         BN:tl.constexpr,BK:tl.constexpr):
        rows=tile*BN+tl.arange(0,BN)
        cols=tl.arange(0,BK)
        a0=tl.full((BN,BK),0,tl.int32)
        a1=tl.full((BN,BK),0,tl.int32)
        for step in range(tl.cdiv(K4,BK)):
            c=step*BK+cols
            w=tl.load(W+rows[:,None]*K4+c[None,:],(rows[:,None]<N)&(c[None,:]<K4),0)
            x0=tl.load(X+c,c<K4,0)
            x1=tl.load(X+K4+c,c<K4,0)
            a0=tl.inline_asm_elementwise("dp4a.s32.s32 $0, $1, $2, $3;",
                constraints="=r,r,r,r",args=[w,x0[None,:],a0],dtype=tl.int32,is_pure=True,pack=1)
            a1=tl.inline_asm_elementwise("dp4a.s32.s32 $0, $1, $2, $3;",
                constraints="=r,r,r,r",args=[w,x1[None,:],a1],dtype=tl.int32,is_pure=True,pack=1)
        ws=tl.load(WS+rows,rows<N,0.).to(tl.float32)
        for t in tl.static_range(2):
            total=tl.sum(a0 if t==0 else a1,1).to(tl.float32)
            xs=tl.load(XS+t).to(tl.float32)
            tl.store(Y+t*N+rows,total*xs*ws,rows<N)


    @triton.jit
    def _dense_pair_bundle(X,XS,W0,S0,Y0,W1,S1,Y1,W2,S2,Y2,
                          K4:tl.constexpr,N0:tl.constexpr,N1:tl.constexpr,N2:tl.constexpr,
                          BN:tl.constexpr,BK:tl.constexpr):
        i=tl.program_id(0)
        a=tl.cdiv(N0,BN)
        b=tl.cdiv(N1,BN)
        if i<a:
            _dense_pair_bundle_tile(X,W0,XS,S0,Y0,i,K4,N0,BN,BK)
        elif i<a+b:
            _dense_pair_bundle_tile(X,W1,XS,S1,Y1,i-a,K4,N1,BN,BK)
        else:
            if N2>0:
                _dense_pair_bundle_tile(X,W2,XS,S2,Y2,i-a-b,K4,N2,BN,BK)


def dense_pair_bundle(q,xscale,weights,dtype,tile=(8,64)):
    """One launch for sibling projections, no copied or concatenated weights."""
    if (triton is None or q.ndim!=2 or q.shape[0]!=2 or q.dtype!=torch.int8
            or not q.is_contiguous() or q.shape[1]%4 or len(weights) not in (2,3)
            or xscale.numel()!=2 or not xscale.is_contiguous()):
        raise ValueError("Unsupported pair bundle geometry")
    bn,bk=tile
    args=[]
    outputs=[]
    sizes=[]
    for w,scale in weights:
        if (w.ndim!=2 or w.shape[1]!=q.shape[1] or w.dtype!=torch.int8
                or not w.is_contiguous() or scale.numel()!=w.shape[0]
                or not scale.is_contiguous() or w.device!=q.device or scale.device!=q.device):
            raise ValueError("Unsupported pair bundle weight")
        n=w.shape[0]
        y=torch.empty((2,n),device=q.device,dtype=dtype)
        args.extend((w.view(torch.int32),scale,y))
        outputs.append(y)
        sizes.append(n)
    if len(weights)==2:
        args.extend(args[:3])
        sizes.append(0)
    _dense_pair_bundle[(sum(triton.cdiv(n,bn) for n in sizes),)](
        q.view(torch.int32),xscale,*args,K4=q.shape[1]//4,
        N0=sizes[0],N1=sizes[1],N2=sizes[2],BN=bn,BK=bk,
        num_warps=4,enable_fp_fusion=False)
    return tuple(outputs)


def dense_pair_dp4a(q,w,xscale,scale,dtype,tile=(8,64)):
    if (triton is None or q.ndim!=2 or q.shape[0]!=2 or w.ndim!=2
            or q.shape[1]!=w.shape[1] or w.shape[1]%4
            or q.dtype!=torch.int8 or w.dtype!=torch.int8
            or not q.is_contiguous() or not w.is_contiguous()
            or xscale.numel()!=2 or not xscale.is_contiguous()
            or scale.numel()!=w.shape[0] or not scale.is_contiguous()):
        raise ValueError("Incompatible packed pair INT8 geometry")
    n,k=w.shape
    bn,bk=tile
    out=torch.empty((2,n),device=q.device,dtype=dtype)
    _dense_pair_dp4a[(triton.cdiv(n,bn),)](
        q.view(torch.int32),w.view(torch.int32),xscale,scale,out,
        K4=k//4,N=n,BN=bn,BK=bk,num_warps=4,enable_fp_fusion=False)
    return out


def shared_pair_projections(owner,name,x,modules):
    """Quantize two rows once; load each dense INT8 weight tile once.
    
    Exact native output comparison on two distinct warmup pairs. No
    graph-crossing derived weights, and no approximation of the quantizer.
    """
    def reference():
        return tuple(mod(x) for mod in modules)
    if (not pair_dense_enabled() or triton is None or not x.is_cuda
            or x.ndim!=3 or x.shape[:2]!=(1,2)
            or x.dtype not in (torch.float16,torch.bfloat16) or x.shape[-1]%256):
        return reference()
    bundle=_PAIR_BUNDLE.get()
    def fallback():
        if bundle:
            with pair_bundle_mode(False):
                return shared_pair_projections(owner,name,x,modules)
        return reference()
    key=(name,str(x.device),str(x.dtype),tuple(x.shape),bundle)
    checks=getattr(owner,"_qwen4_pair_dense_checks",None)
    if checks is None:
        checks=owner._qwen4_pair_dense_checks={}
    count=checks.get(key,0)
    capturing=torch.cuda.is_current_stream_capturing()
    if count<0 or (capturing and count<2):
        return fallback()
    try:
        import comfy.ops as ops
        import comfy_kitchen.backends.cuda as b
        from .grouped_experts import quantize_decode_activation
        eligible=tuple(eligible_linear(m) and m.in_features==x.shape[-1] for m in modules)
        if sum(eligible)<2 or (bundle and sum(eligible)>3):
            checks[key]=-1
            return fallback()
        q,xscale=quantize_decode_activation(x.reshape(2,-1).contiguous())
        actual=[]
        if bundle:
            # All native leases remain live through the combined enqueue.
            with ExitStack() as leases:
                weights=[]
                for mod,enabled in zip(modules,eligible):
                    if not enabled:
                        continue
                    ops.run_every_op()
                    weight,bias=leases.enter_context(ops.CastBiasWeightContext(mod,input=None,
                        dtype=mod.weight.dtype,device=x.device,bias_dtype=x.dtype,offloadable=True,
                        compute_dtype=x.dtype,want_requant=True))
                    canonical=canonical_weight(weight,mod.in_features,mod.out_features)
                    if canonical is None or bias is not None:
                        raise ValueError("Native bundled pair INT8 layout changed")
                    w,scale=canonical
                    weights.append((w,b._int8_weight_scale_arg(scale,x.device).reshape(-1)))
                outputs=iter(dense_pair_bundle(q,xscale,weights,x.dtype))
                for mod,enabled in zip(modules,eligible):
                    actual.append(next(outputs).reshape(*x.shape[:-1],mod.out_features) if enabled else mod(x))
        else:
            for mod,enabled in zip(modules,eligible):
                if not enabled:
                    actual.append(mod(x))
                    continue
                ops.run_every_op()
                with ops.CastBiasWeightContext(mod,input=None,dtype=mod.weight.dtype,
                        device=x.device,bias_dtype=x.dtype,offloadable=True,
                        compute_dtype=x.dtype,want_requant=True) as (weight,bias):
                    canonical=canonical_weight(weight,mod.in_features,mod.out_features)
                    if canonical is None or bias is not None:
                        raise ValueError("Native resident pair INT8 layout changed")
                    w,scale=canonical
                    scale=b._int8_weight_scale_arg(scale,x.device).reshape(-1)
                    y=dense_pair_dp4a(q,w,xscale,scale,x.dtype)
                    actual.append(y.reshape(*x.shape[:-1],mod.out_features))
        actual=tuple(actual)
        if count>=2:
            owner._qwen4_pair_dense_dispatches=getattr(owner,"_qwen4_pair_dense_dispatches",0)+1
            if bundle:
                owner._qwen4_pair_bundle_dispatches=getattr(owner,"_qwen4_pair_bundle_dispatches",0)+1
            return actual
        expected=reference()
        for a,e in zip(actual,expected):
            torch.testing.assert_close(a,e,rtol=0,atol=0)
        checks[key]=count+1
        if count+1==2:
            LOG.info("Qwen4 shared pair dense verified: %s projections=%d bundled=%s",name,sum(eligible),bundle)
        return expected
    except Exception as exc:
        if fatal_cuda_error(exc) or capturing:
            raise
        checks[key]=-1
        LOG.info("Qwen4 shared pair dense rejected: %s bundled=%s: %s",name,bundle,str(exc).splitlines()[0])
        return fallback()


def dense_dp4a(q,w,xscale,scale,dtype,tile):
    if (triton is None or q.dtype!=torch.int8 or w.dtype!=torch.int8
            or not q.is_contiguous() or not w.is_contiguous()
            or not scale.is_contiguous() or scale.numel()!=w.shape[0]
            or xscale.numel()!=1 or w.shape[1]%4):
        raise ValueError("Incompatible packed dense INT8 GEMV layout")
    n,k=w.shape
    bn,bk=tile
    out=torch.empty((1,n),device=q.device,dtype=dtype)
    _dense_dp4a[(triton.cdiv(n,bn),)](
        q.view(torch.int32),w.view(torch.int32),xscale,scale,out,
        K4=k//4,N=n,BN=bn,BK=bk,num_warps=4,enable_fp_fusion=False)
    return out


def dense_timing(b,x,q,xscale,w,scale):
    """Compare actual backend kernels under the caller's native weight lease.

    Timing excludes casts and Python launch gaps, but still uses warm weights.
    All transformed inputs/graphs are local to this lease. Exact parity with
    the original Linear is separately checked for every real projection group.
    """
    from .grouped_experts import _graph_kernel_ms
    from .optimization_policy import tuning_policy
    key=(str(x.device),str(x.dtype),tuple(w.shape),str(scale.dtype),tuning_policy())
    if key in _DENSE_TIMINGS:
        return _DENSE_TIMINGS[key]
    baseline=lambda:b.int8_linear(x.reshape(1,-1),w,scale,None,x.dtype,
                                  convrot=True,convrot_groupsize=256)
    native=lambda:b.int8_gemv_dequant(q,w,xscale,scale,None,x.dtype)
    expected=baseline()
    torch.testing.assert_close(native(),expected,rtol=0,atol=0)
    base_ms=_graph_kernel_ms(baseline,x.device)
    best_ms=_graph_kernel_ms(native,x.device)
    best=None
    if triton is not None:
        for tile in ((8,64),(16,64),(8,128)):
            try:
                fn=lambda:dense_dp4a(q,w,xscale,scale,x.dtype,tile)
                torch.testing.assert_close(fn(),expected,rtol=0,atol=0)
                ms=_graph_kernel_ms(fn,x.device)
                if ms<best_ms*.95:
                    best_ms,best=ms,tile
            except Exception as exc:
                if fatal_cuda_error(exc):
                    raise
                LOG.debug("Qwen4 dense DP4A candidate %s rejected: %s",tile,str(exc).splitlines()[0])
    if len(_DENSE_TIMINGS)>=128:
        _DENSE_TIMINGS.clear()
    result=(base_ms,best_ms,best)
    _DENSE_TIMINGS[key]=result
    LOG.info("Qwen4 dense INT8 graph tuning: shape=%s fused_ms=%.4f shared_ms=%.4f tile=%s",
             tuple(w.shape),base_ms,best_ms,best)
    return result


def shared_quantizer_ms(b,x):
    from .grouped_experts import _graph_kernel_ms
    from .optimization_policy import tuning_policy
    key=(str(x.device),str(x.dtype),x.shape[-1],tuning_policy())
    if key not in _QUANT_TIMINGS:
        if len(_QUANT_TIMINGS)>=32:
            _QUANT_TIMINGS.clear()
        _QUANT_TIMINGS[key]=_graph_kernel_ms(
            lambda:b.quantize_int8_rowwise_convrot64(x.reshape(1,-1).contiguous(),256),
            x.device)
    return _QUANT_TIMINGS[key]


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
    from .optimization_policy import shared_decode_mode
    mode=shared_decode_mode()
    if (mode=="native" or os.environ.get("QWEN4_SHARED_DECODE_QUANT","auto").lower() in ("0","off","false")
            or not x.is_cuda or x.ndim<2 or x.numel()!=x.shape[-1]
            or x.dtype not in (torch.bfloat16,torch.float16)
            or x.shape[-1]%256):
        return reference()
    from .optimization_policy import tuning_policy
    key=(name,str(x.device),str(x.dtype),tuple(x.shape),mode,tuning_policy())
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
        # Store only immutable tile choices, never live weight pointers.
        plans=getattr(owner,"_qwen4_shared_decode_plans",None)
        if plans is None:
            plans=owner._qwen4_shared_decode_plans={}
        tuning=decision is None
        if tuning:
            base_ms=0.
            shared_ms=shared_quantizer_ms(b,x)
            tiles=[]
        else:
            tiles=plans.get(key)
            if tiles is None:
                return reference()
        for index,(mod,enabled) in enumerate(zip(modules,eligible)):
            if not enabled:
                actual.append(mod(x))
                if tuning:
                    tiles.append(None)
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
                scale=b._int8_weight_scale_arg(scale,x.device).reshape(-1)
                if tuning:
                    base,shared,tile=dense_timing(b,x,q,xscale,w,scale)
                    base_ms+=base
                    shared_ms+=shared
                    tiles.append(tile)
                else:
                    tile=tiles[index]
                y=(b.int8_gemv_dequant(q,w,xscale,scale,None,x.dtype) if tile is None
                   else dense_dp4a(q,w,xscale,scale,x.dtype,tile))
                actual.append(y.reshape(*x.shape[:-1],mod.out_features))
        actual=tuple(actual)
        if tuning:
            if mode=="auto" and shared_ms>=base_ms*.95:
                checks[key]=False
                LOG.debug("Qwen4 shared decode group %s retained fused native: %.4f vs %.4fms",
                          name,base_ms,shared_ms)
                return reference()
            plans[key]=tuple(tiles)
            LOG.debug("Qwen4 shared decode group %s selected: %.4f vs %.4fms",
                      name,base_ms,shared_ms)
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
