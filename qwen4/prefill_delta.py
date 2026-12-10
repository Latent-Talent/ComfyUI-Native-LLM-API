"""Optional FLA prefill for ordinary unpadded Qwen4 DeltaNet.

Only the chunk recurrence is replaced; native projections, convolution,
gating, cache update, and output projection preserve the pinned reference
model's sequence. No global Transformers or ComfyUI monkey patches.
"""
from contextlib import contextmanager
from types import MethodType
from collections import Counter
import logging
from time import perf_counter
import torch
import torch.nn.functional as F

LOG=logging.getLogger("native_llm_api.qwen4.prefill_delta")


def check_chunk_parity(actual, expected):
    out,state=actual
    ref_out,ref_state=expected
    if out.dtype!=ref_out.dtype or state is None or ref_state is None or state.dtype!=ref_state.dtype:
        raise AssertionError("FLA output/state dtype or presence mismatch")
    # BF16 attention output, FP32 recurrent state. Use both per-element and
    # relative RMS bounds to catch changed state layout and widespread drift.
    for a,b in ((out,ref_out),(state,ref_state)):
        torch.testing.assert_close(a,b,rtol=.025,atol=.003)
        err=(a.float()-b.float()).square().mean().sqrt()
        scale=b.float().square().mean().sqrt().clamp_min(1e-6)
        if (err/scale).item()>.012:
            raise AssertionError("FLA relative RMS error exceeds 1.2%")


def chunk_with_validation(module, fast, reference, q,k,v,g,beta,state,stats,recurrent_step=False,
                          conditioning_geometries=None):
    """Use ordinary full checks by default; H3 short prefill may use a
    separate bounded validation policy (one full layer per geometry plus
    causal-prefix output AND recurrent-state checks on other layers)."""

    # Validate independently on initial and continued chunks for each layer.
    key=(q.dtype,q.device,q.shape[2:],v.shape[2:],state is None)
    if recurrent_step:
        key=("recurrent",*key)
    checked=getattr(module,"_qwen4_fla_checked",set())
    failed=getattr(module,"_qwen4_fla_failed",set())
    kw=dict(g=g,beta=beta,initial_state=state,output_final_state=True,
            use_qk_l2norm_in_kernel=True)
    short_policy=conditioning_geometries is not None and not recurrent_step
    geometry=(*key, q.shape[1])
    sampled=getattr(module,"_qwen4_fla_h3_sampled",set())
    h3_failed=getattr(module,"_qwen4_fla_h3_failed",set())
    if key in failed or (short_policy and geometry in h3_failed):
        stats["reference"]+=1
        return reference(q,k,v,**kw)
    # All validation must finish during ordinary warmup, before graph
    # recording. Do not compare tensors or switch kernels inside capture.
    capturing=q.is_cuda and torch.cuda.is_current_stream_capturing()
    if capturing and key not in checked:
        return reference(q,k,v,**kw)
    expected=None
    try:
        # The reference does not mutate the initial state. FLA's public
        # contract also returns a new state rather than updating h0.
        actual=fast(q.contiguous(),k.contiguous(),v.contiguous(),**kw)
        if key in checked and short_policy:
            conditioning_geometries.add(geometry)
        if key not in checked:
            use_sample=(short_policy and q.shape[1]>64 and geometry in conditioning_geometries)
            if not use_sample or geometry not in sampled:
                began=perf_counter() if short_policy else 0.
                if use_sample:
                    # Recurrence is causal. Probe the actual first 64 tokens
                    # with the real initial state, compare the full launch's
                    # prefix and validate the probe's final recurrent state.
                    # Never promote this check to the generation/full flag.
                    n=64
                    q0,k0,v0=(t[:,:n].contiguous() for t in (q,k,v))
                    probe_kw={**kw,"g":g[:,:n].contiguous(),"beta":beta[:,:n].contiguous()}
                    probe=fast(q0,k0,v0,**probe_kw)
                    wanted=reference(q0,k0,v0,**probe_kw)
                    check_chunk_parity(probe,wanted)
                    torch.testing.assert_close(actual[0][:,:n],wanted[0],rtol=.025,atol=.003)
                    if actual[1] is None or actual[1].shape!=wanted[1].shape or actual[1].dtype!=wanted[1].dtype:
                        raise AssertionError("H3 FLA final state geometry mismatch")
                    sampled.add(geometry)
                    module._qwen4_fla_h3_sampled=sampled
                    stats["sampled_verified"]+=1
                else:
                    expected=reference(q,k,v,**kw)
                    check_chunk_parity(actual,expected)
                    checked.add(key)
                    module._qwen4_fla_checked=checked
                    stats["verified"]+=1
                    if short_policy:
                        conditioning_geometries.add(geometry)
                if short_policy:
                    stats["validation_ms"]+=round((perf_counter()-began)*1000,3)
        stats["fla"]+=1
        return actual
    except Exception as exc:
        from .kernel_errors import fatal_cuda_error
        if fatal_cuda_error(exc) or capturing:
            raise
        if short_policy and expected is None:
            h3_failed.add(geometry)
            module._qwen4_fla_h3_failed=h3_failed
        else:
            failed.add(key)
            module._qwen4_fla_failed=failed
        stats["fallback"]+=1
        LOG.warning("Qwen4 FLA %s rejected at layer %s: %s",
                    "decode" if recurrent_step else "prefill",module.layer_idx,
                    str(exc).splitlines()[0])
        return expected if expected is not None else reference(q,k,v,**kw)


def pair_recurrence(module,fast,ref,q,k,v,g,beta,state,stats):
    """Two single-token recurrent kernels; retain the intermediate state.

    Match upstream's rollback contract: [state after first, state after second].
    Validate against upstream's chunk-first/recurrent-second pair, including
    both states, before enabling the fast pair on this layer/device/dtype.
    """
    key=(q.device,q.dtype,tuple(q.shape),tuple(v.shape),state.dtype)
    checked=getattr(module,"_qwen4_pair_fla_checked",set())
    failed=getattr(module,"_qwen4_pair_fla_failed",set())
    def run(first,second):
        h=state
        outputs=[]
        states=[]
        for i,fn in enumerate((first,second)):
            y,h=fn(q[:,i:i+1].contiguous(),k[:,i:i+1].contiguous(),
                   v[:,i:i+1].contiguous(),g=g[:,i:i+1].contiguous(),
                   beta=beta[:,i:i+1].contiguous(),initial_state=h,
                   output_final_state=True,use_qk_l2norm_in_kernel=True)
            outputs.append(y)
            states.append(h)
        return torch.cat(outputs,dim=1),states
    def reference():
        return run(ref.torch_chunk_gated_delta_rule,ref.torch_recurrent_gated_delta_rule)
    if key in failed or (q.is_cuda and torch.cuda.is_current_stream_capturing() and key not in checked):
        stats["pair_reference"]+=1
        return reference()
    expected=None
    try:
        actual=run(fast,fast)
        if key not in checked:
            expected=reference()
            for a,b in zip(actual[1],expected[1]):
                check_chunk_parity((actual[0],a),(expected[0],b))
            checked.add(key)
            module._qwen4_pair_fla_checked=checked
            stats["pair_verified"]+=1
        stats["pair_fla"]+=1
        return actual
    except Exception as exc:
        from .kernel_errors import fatal_cuda_error
        if fatal_cuda_error(exc) or (q.is_cuda and torch.cuda.is_current_stream_capturing()):
            raise
        failed.add(key)
        module._qwen4_pair_fla_failed=failed
        stats["pair_fallback"]+=1
        LOG.warning("Qwen4 MTP pair FLA rejected at layer %s: %s",module.layer_idx,str(exc).splitlines()[0])
        return expected if expected is not None else reference()


def single_pair_checked(module,fast,ref,q,k,v,g,beta,state,middle,stats):
    """Require two real-pair comparisons before mutating persistent buffers.

    The first two calls return the established FLA result. A failure leaves
    both persistent states untouched and disables only the new specialization.
    Once enabled, a failed in-place execution must abort the request rather
    than retry a partially updated state.
    """
    from .pair_delta import eligible,pair_delta
    if not eligible(q,k,v,g,beta,state):
        stats["pair_single_ineligible"]+=1
        return pair_recurrence(module,fast,ref,q,k,v,g,beta,state,stats)
    key=(q.device,q.dtype,tuple(q.shape),tuple(v.shape),state.dtype)
    decisions=getattr(module,"_qwen4_single_pair_checks",None)
    if decisions is None:
        decisions=module._qwen4_single_pair_checks={}
    count=decisions.get(key,0)
    if count>=2:
        stats["pair_single_kernel"]+=1
        return pair_delta(q,k,v,g,beta,state,middle=middle,final=state)
    baseline=pair_recurrence(module,fast,ref,q,k,v,g,beta,state,stats)
    if count<0 or torch.cuda.is_current_stream_capturing():
        return baseline
    try:
        actual=pair_delta(q,k,v,g,beta,state)
        for a,b in zip(actual[1],baseline[1]):
            check_chunk_parity((actual[0],a),(baseline[0],b))
        # Also validate the aliasing form with disposable buffers. Do not
        # risk a real cache until both warmup calls have passed.
        clone=state.clone()
        rollback=torch.empty_like(clone)
        inplace=pair_delta(q,k,v,g,beta,clone,middle=rollback,final=clone)
        for a,b in zip(inplace[1],actual[1]):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(inplace[0],actual[0],rtol=0,atol=0)
        decisions[key]=count+1
        if count+1==2:
            stats["pair_single_verified"]+=1
    except Exception as exc:
        from .kernel_errors import fatal_cuda_error
        if fatal_cuda_error(exc):
            raise
        decisions[key]=-1
        stats["pair_single_rejected"]+=1
        LOG.warning("Qwen4 single-launch MTP recurrence rejected at layer %s: %s",
                    module.layer_idx,str(exc).splitlines()[0])
    return baseline


def block_recurrence(module,fast,ref,q,k,v,g,beta,state,stats):
    """Validate every retained boundary before enabling a fused block kernel."""
    key=(q.device,q.dtype,tuple(q.shape),tuple(v.shape),state.dtype)
    decisions=getattr(module,"_qwen4_block_checks",None)
    if decisions is None:
        decisions=module._qwen4_block_checks={}
    count=decisions.get(key,0)
    def run(fn,first=None):
        h=state
        outputs=[]
        states=[]
        for i in range(q.shape[1]):
            kernel=first if i==0 and first is not None else fn
            y,h=kernel(q[:,i:i+1].contiguous(),k[:,i:i+1].contiguous(),
                       v[:,i:i+1].contiguous(),g=g[:,i:i+1].contiguous(),
                       beta=beta[:,i:i+1].contiguous(),initial_state=h,
                       output_final_state=True,use_qk_l2norm_in_kernel=True)
            outputs.append(y)
            states.append(h)
        return torch.cat(outputs,dim=1),states
    if count==-2:
        stats["block_reference"]+=1
        return run(ref.torch_recurrent_gated_delta_rule,ref.torch_chunk_gated_delta_rule)
    from .kernel_errors import fatal_cuda_error
    from .pair_delta import block_delta
    if count>=2:
        try:
            result=block_delta(q,k,v,g,beta,state)
            stats["block_fused"]+=1
            return result
        except Exception as exc:
            if fatal_cuda_error(exc):
                raise
            decisions[key]=-1
            count=-1
    try:
        baseline=run(fast)
        if count==0:
            reference=run(ref.torch_recurrent_gated_delta_rule,ref.torch_chunk_gated_delta_rule)
            for a,b in zip(baseline[1],reference[1]):
                check_chunk_parity((baseline[0],a),(reference[0],b))
    except Exception as exc:
        if fatal_cuda_error(exc):
            raise
        decisions[key]=-2
        stats["block_reference"]+=1
        LOG.warning("Qwen4 block FLA rejected layer=%s: %s",module.layer_idx,str(exc).splitlines()[0])
        return run(ref.torch_recurrent_gated_delta_rule,ref.torch_chunk_gated_delta_rule)
    stats["block_fla"]+=1
    if count>=0 and q.shape[1]>1:
        try:
            actual=block_delta(q,k,v,g,beta,state)
            for a,b in zip(actual[1],baseline[1]):
                check_chunk_parity((actual[0],a),(baseline[0],b))
            decisions[key]=count+1
            if count+1==2:
                stats["block_fused_verified"]+=1
        except Exception as exc:
            if fatal_cuda_error(exc):
                raise
            decisions[key]=-1
            stats["block_fused_rejected"]+=1
    return baseline


def _ordinary_prefill(module,hidden_states,cache,attention_mask,kwargs,fast,ref,stats,recurrent_step=False,recording_pair=False,single_pair=False,recording_block=False,
                      conditioning_geometries=None):
    # Mirrors pinned Qwen4MoeTextGatedDeltaNet.forward for seq_len>1,
    # ordinary (non-recording) cache, no packed/variable-length inputs.
    b,t,_=hidden_states.shape
    recurrent=cache.get_recurrent_state(module.layer_idx,state_idx=0)
    if recurrent_step and not recording_pair and not recording_block:
        from .decode_quant import shared_decode_projections
        mixed,z,beta,a=shared_decode_projections(
            module,"deltanet",hidden_states,
            (module.in_proj_qkv,module.in_proj_z,module.in_proj_b,module.in_proj_a))
        mixed=mixed.transpose(1,2)
        z=z.reshape(b,t,-1,module.head_v_dim)
        beta=beta.sigmoid()
    else:
        from .decode_quant import shared_pair_projections
        mixed,z,beta,a=shared_pair_projections(module,"deltanet_pair",hidden_states,
                    (module.in_proj_qkv,module.in_proj_z,module.in_proj_b,module.in_proj_a))
        mixed=mixed.transpose(1,2)
        z=z.reshape(b,t,-1,module.head_v_dim)
        beta=beta.sigmoid()
    mixed=ref.causal_conv1d_forward(module.conv1d,mixed,cache,module.layer_idx,
                                    activation=module.activation,**kwargs).transpose(1,2)
    q,k,v=mixed.split((module.key_dim,module.key_dim,module.value_dim),dim=-1)
    q=q.reshape(b,t,-1,module.head_k_dim)
    k=k.reshape(b,t,-1,module.head_k_dim)
    v=v.reshape(b,t,-1,module.head_v_dim)
    g=-module.A_log.float().exp()*F.softplus(a.float()+module.dt_bias)
    inplace=False
    if recording_block:
        y,state=block_recurrence(module,fast,ref,q,k,v,g,beta,recurrent,stats)
    elif recording_pair:
        layer=cache.layers[module.layer_idx]
        middle=getattr(layer,"_qwen4_pair_recurrent",None)
        if single_pair and middle is not None:
            y,state=single_pair_checked(module,fast,ref,q,k,v,g,beta,recurrent,middle,stats)
        else:
            y,state=pair_recurrence(module,fast,ref,q,k,v,g,beta,recurrent,stats)
        if middle is not None:
            if state[0] is not middle:
                middle.copy_(state[0])
            inplace=state[-1] is recurrent
            state=state[-1]
    else:
        reference=ref.torch_recurrent_gated_delta_rule if recurrent_step else ref.torch_chunk_gated_delta_rule
        y,state=chunk_with_validation(module,fast,reference,
                                        q,k,v,g,beta,recurrent,stats,recurrent_step=recurrent_step,
                                        conditioning_geometries=conditioning_geometries)
    if not inplace:
        cache.update_recurrent_state(state,module.layer_idx)
    y=module.norm(y.reshape(-1,module.head_v_dim),z.reshape(-1,module.head_v_dim))
    return module.out_proj(y.reshape(b,t,-1))


@contextmanager
def prefill_delta_context(model,mode,device,recurrent_step=False,recording_pair=False,single_pair=False,recording_block=False,
                          *,conditioning=False):
    stats=Counter()
    conditioning_geometries=set() if conditioning and not recurrent_step else None
    if mode!="fla" or device.type!="cuda":
        yield stats
        return
    try:
        if recurrent_step:
            from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as fast
        else:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fast
        from transformers.models.qwen4_moe import modeling_qwen4_moe as ref
        cls=ref.Qwen4MoeTextGatedDeltaNet
    except (ImportError,AttributeError,RuntimeError) as exc:
        LOG.info("Qwen4 FLA unavailable; using reference DeltaNet: %s",exc)
        yield stats
        return
    originals=[]
    try:
        for mod in model.modules():
            if type(mod) is not cls:
                continue
            original=mod.forward
            originals.append((mod,"forward" in vars(mod),vars(mod).get("forward")))
            def wrapped(self,hidden_states,cache=None,attention_mask=None,_original=original,**kwargs):
                # Skip masked/packed input, MTP rollback, short sequences and
                # nonstandard kwargs. Cache mutation only occurs in the known
                # ordinary branch; kernel fallback never repeats convolution.
                fixed=(cache is not None and getattr(cache.layers[self.layer_idx],"_qwen4_pair_recurrent",None) is not None)
                pair=(recording_pair and recurrent_step and cache is not None
                      and hidden_states.ndim==3 and hidden_states.shape[1]==2
                      and (fixed or (cache.is_recording_past(self.layer_idx)
                      and cache.get_recurrent_states_to_keep(self.layer_idx)==1)))
                block=(recording_block and recurrent_step and cache is not None
                       and hidden_states.ndim==3 and 2<=hidden_states.shape[1]<=32
                       and cache.is_recording_past(self.layer_idx)
                       and cache.get_recurrent_states_to_keep(self.layer_idx)==hidden_states.shape[1]-1)
                if (self.training or not hidden_states.is_cuda or hidden_states.ndim!=3
                        or (hidden_states.shape[1]!=1 and not pair and not block if recurrent_step else hidden_states.shape[1]<2)
                        or cache is None or attention_mask is not None
                        or (recurrent_step and cache.get_recurrent_state(self.layer_idx,state_idx=0) is None)
                        or (not pair and not block and (cache.is_recording_past(self.layer_idx)
                            or cache.get_recurrent_states_to_keep(self.layer_idx)))
                        or any(kwargs.get(k) is not None for k in
                               ("cu_seq_lens_q","cu_seq_lens_k","seq_idx","cache_params"))
                        or any(k not in ("output_attentions","output_hidden_states","use_cache",
                                         "cu_seq_lens_q","cu_seq_lens_k","seq_idx","cache_params")
                               for k in kwargs)
                        or self.conv1d.weight.device!=hidden_states.device
                        or self.A_log.device!=hidden_states.device
                        or self.dt_bias.device!=hidden_states.device):
                    if fixed and hidden_states.shape[1]==2:
                        raise RuntimeError("Fixed MTP pair requires the rollback-aware DeltaNet path")
                    stats["reference"]+=1
                    return _original(hidden_states,cache=cache,attention_mask=attention_mask,**kwargs)
                return _ordinary_prefill(self,hidden_states,cache,attention_mask,kwargs,fast,ref,stats,
                                         recurrent_step=recurrent_step,recording_pair=pair,single_pair=single_pair,recording_block=block,
                                         conditioning_geometries=conditioning_geometries)
            mod.forward=MethodType(wrapped,mod)
        yield stats
    finally:
        for mod,had,old in reversed(originals):
            if had:
                mod.forward=old
            else:
                del mod.forward
        LOG.info("Qwen4 %s DeltaNet: %s (Python dispatch counts; graph replays excluded)",
                 "decode" if recurrent_step else "prefill",dict(stats))
