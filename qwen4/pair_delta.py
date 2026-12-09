"""Single-launch speculative DeltaNet update for the fixed two-token cache.

The existing FLA pair is the independent baseline. A CTA owns a disjoint
slice of the recurrent matrix, so the final state may safely alias the
initial state after validation; the first-token state is always saved for
rollback. No state is shared across CTAs.
"""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton=None


if triton is not None:
    @triton.jit
    def _pair(Q,K,V,G,BETA,S,M,E,Y,H:tl.constexpr,HV:tl.constexpr,
              DK:tl.constexpr,DV:tl.constexpr,BK:tl.constexpr,BV:tl.constexpr,
              SCALE:tl.constexpr):
        b=tl.program_id(0)
        vh=tl.program_id(1)
        tile=tl.program_id(2)
        h=vh//(HV//H)
        ik=tl.arange(0,BK)
        iv=tile*BV+tl.arange(0,BV)
        smask=(ik[:,None]<DK)&(iv[None,:]<DV)
        soff=((b*HV+vh)*DK+ik[:,None])*DV+iv[None,:]
        state=tl.load(S+soff,smask,0).to(tl.float32)
        for t in tl.static_range(2):
            qi=((b*2+t)*H+h)*DK+ik
            vi=((b*2+t)*HV+vh)*DV+iv
            gi=(b*2+t)*HV+vh
            q=tl.load(Q+qi,ik<DK,0).to(tl.float32)
            k=tl.load(K+qi,ik<DK,0).to(tl.float32)
            v=tl.load(V+vi,iv<DV,0).to(tl.float32)
            q=(q/tl.sqrt(tl.sum(q*q,0)+1.e-6))*SCALE
            k=k/tl.sqrt(tl.sum(k*k,0)+1.e-6)
            decay=tl.exp(tl.load(G+gi).to(tl.float32))
            beta=tl.load(BETA+gi).to(tl.float32)
            state=state*decay
            residual=beta*(v-tl.sum(state*k[:,None],0))
            state=state+k[:,None]*residual[None,:]
            y=tl.sum(state*q[:,None],0)
            tl.store(Y+vi,y,iv<DV)
            if t==0:
                tl.store(M+soff,state,smask)
        tl.store(E+soff,state,smask)


    @triton.jit
    def _block(Q,K,V,G,BETA,S,STATES,Y,T:tl.constexpr,BATCH:tl.constexpr,H:tl.constexpr,HV:tl.constexpr,
              DK:tl.constexpr,DV:tl.constexpr,BK:tl.constexpr,BV:tl.constexpr,
              SCALE:tl.constexpr):
        b=tl.program_id(0)
        vh=tl.program_id(1)
        tile=tl.program_id(2)
        h=vh//(HV//H)
        ik=tl.arange(0,BK)
        iv=tile*BV+tl.arange(0,BV)
        smask=(ik[:,None]<DK)&(iv[None,:]<DV)
        soff=((b*HV+vh)*DK+ik[:,None])*DV+iv[None,:]
        state=tl.load(S+soff,smask,0).to(tl.float32)
        for t in range(T):
            qi=((b*T+t)*H+h)*DK+ik
            vi=((b*T+t)*HV+vh)*DV+iv
            gi=(b*T+t)*HV+vh
            q=tl.load(Q+qi,ik<DK,0).to(tl.float32)
            k=tl.load(K+qi,ik<DK,0).to(tl.float32)
            v=tl.load(V+vi,iv<DV,0).to(tl.float32)
            q=(q/tl.sqrt(tl.sum(q*q,0)+1.e-6))*SCALE
            k=k/tl.sqrt(tl.sum(k*k,0)+1.e-6)
            decay=tl.exp(tl.load(G+gi).to(tl.float32))
            beta=tl.load(BETA+gi).to(tl.float32)
            state=state*decay
            residual=beta*(v-tl.sum(state*k[:,None],0))
            state=state+k[:,None]*residual[None,:]
            y=tl.sum(state*q[:,None],0)
            tl.store(Y+vi,y,iv<DV)
            tl.store(STATES+t*BATCH*HV*DK*DV+soff,state,smask)


def eligible(q,k,v,g,beta,state):
    if triton is None or not q.is_cuda or torch.version.hip is not None:
        return False
    if q.ndim!=4 or q.shape[1]!=2 or k.shape!=q.shape or v.ndim!=4:
        return False
    b,_,h,dk=q.shape
    if v.shape[:2]!=(b,2):
        return False
    hv,dv=v.shape[2:]
    return (h>0 and hv%h==0 and dk in (64,128,256) and dv in (64,128,256)
            and q.dtype==k.dtype==v.dtype and q.dtype in (torch.float16,torch.bfloat16)
            and tuple(g.shape)==tuple(beta.shape)==(b,2,hv)
            and state.shape==(b,hv,dk,dv) and state.dtype==torch.float32
            and state.is_contiguous()
            and all(x.device==q.device for x in (k,v,g,beta,state)))


def pair_delta(q,k,v,g,beta,state,middle=None,final=None):
    if not eligible(q,k,v,g,beta,state):
        raise ValueError("Unsupported fixed-pair DeltaNet geometry")
    b,_,h,dk=q.shape
    hv,dv=v.shape[2:]
    middle=torch.empty_like(state) if middle is None else middle
    final=torch.empty_like(state) if final is None else final
    for dst in (middle,final):
        if (dst.shape!=state.shape or dst.dtype!=state.dtype or dst.device!=state.device
                or not dst.is_contiguous()):
            raise ValueError("Incompatible fixed-pair output buffer")
    if middle.data_ptr() in (state.data_ptr(),final.data_ptr()):
        raise ValueError("Rollback midpoint must not alias recurrent state")
    y=torch.empty_like(v,memory_format=torch.contiguous_format)
    _pair[(b,hv,triton.cdiv(dv,8))](
        q.contiguous(),k.contiguous(),v.contiguous(),g.contiguous(),beta.contiguous(),
        state,middle,final,y,H=h,HV=hv,DK=dk,DV=dv,
        BK=triton.next_power_of_2(dk),BV=8,SCALE=dk**-.5,
        num_warps=1,num_stages=1)
    return y,[middle,final]


def block_delta(q,k,v,g,beta,state):
    """One launch per layer, retaining all boundaries for arbitrary crop."""
    if q.ndim!=4 or not 2<=q.shape[1]<=32:
        raise ValueError("Unsupported block width")
    if not eligible(q[:,:2],k[:,:2],v[:,:2],g[:,:2],beta[:,:2],state):
        raise ValueError("Unsupported block geometry")
    b,t,h,dk=q.shape
    hv,dv=v.shape[2:]
    if k.shape!=q.shape or v.shape[:2]!=(b,t) or g.shape!=beta.shape or g.shape!=(b,t,hv):
        raise ValueError("Inconsistent block geometry")
    states=torch.empty((t,*state.shape),device=state.device,dtype=state.dtype)
    y=torch.empty_like(v,memory_format=torch.contiguous_format)
    _block[(b,hv,triton.cdiv(dv,8))](
        q.contiguous(),k.contiguous(),v.contiguous(),g.contiguous(),beta.contiguous(),
        state,states,y,T=t,BATCH=b,H=h,HV=hv,DK=dk,DV=dv,
        BK=triton.next_power_of_2(dk),BV=8,SCALE=dk**-.5,num_warps=1,num_stages=1)
    return y,list(states.unbind(0))
