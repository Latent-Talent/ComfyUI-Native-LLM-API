"""Experimental multi-token verification on the upstream rollback cache.

The target is authoritative at every accepted position. Recursive MTP uses
its own pre-mixer residuals only to *propose* tokens; after verification its
cache is repaired with true target residuals. No unverified token is emitted.
The first implementation deliberately does not reuse fixed pair CUDA graphs.
"""
from collections import Counter
from contextlib import ExitStack
import logging
import torch

from .performance_clock import performance_seconds,audit_seconds

LOG=logging.getLogger("native_llm_api.qwen4.block_speculation")
BLOCK_MODES=tuple("block"+str(n) for n in (4,8,16,32))+("lookup16","lookup32")


class HistoryLookup:
    """Incremental suffix index. Keep the two latest occurrences of each key."""
    def __init__(self,prefix,min_match=2,max_match=8):
        self.tokens=[]
        self.ends={}
        self.min_match=min_match
        self.max_match=max_match
        self.extend(prefix)

    def extend(self,values):
        for token in values:
            self.tokens.append(int(token))
            end=len(self.tokens)
            for n in range(self.min_match,min(self.max_match,end)+1):
                key=tuple(self.tokens[-n:])
                old=self.ends.get(key,(None,None))
                self.ends[key]=(old[1],end)

    def propose(self,limit):
        if limit<=0:
            return []
        end=len(self.tokens)
        for n in range(min(self.max_match,end),self.min_match-1,-1):
            previous,current=self.ends.get(tuple(self.tokens[-n:]),(None,None))
            if current==end and previous is not None:
                return self.tokens[previous:min(previous+limit,end)]
        return []


def lookup_proposals(prefix,limit,min_match=2,max_match=8):
    """Longest recent matching suffix, followed by known tokens only.

    No overlapping self-copy or speculation beyond the recorded prefix.
    A miss returns an empty list and the caller may use the native MTP head.
    """
    return HistoryLookup(prefix,min_match,max_match).propose(limit)


def verified_prefix(proposals,predictions,stop_ids):
    """Greedy target predictions are shifted one position relative to input.

    Returns accepted draft tokens, next target token, and EOS disposition.
    A proposed EOS is never counted as an emitted token.
    """
    accepted=[]
    for proposal,actual in zip(proposals,predictions):
        actual=int(actual)
        if actual in stop_ids:
            return accepted,actual,True
        if int(proposal)!=actual:
            return accepted,actual,False
        accepted.append(actual)
    next_token=int(predictions[len(accepted)])
    return accepted,next_token,next_token in stop_ids


def finish_recording(cache,rejected):
    """Commit the accepted prefix and discard all temporary history buffers.

    Dynamic LinearAttentionLayer.crop may assign a view into recorded
    history. Restore the original compact recurrent buffer to avoid keeping
    the entire block's storage alive. Compression and convolution rollback
    remain the pinned Transformers cache's responsibility.
    """
    live=[]
    for layer in cache.layers:
        states=getattr(layer,"recurrent_states",None)
        if isinstance(states,dict):
            for i,state in states.items():
                if isinstance(state,torch.Tensor):
                    live.append((layer,i,state))
        elif isinstance(states,list):
            for i,state in enumerate(states):
                if isinstance(state,torch.Tensor):
                    live.append((layer,i,state))
    cache.crop(-int(rejected))
    for layer,i,old in live:
        new=layer.recurrent_states[i]
        if new is not old:
            old.copy_(new)
            layer.recurrent_states[i]=old
    for layer in cache.layers:
        if hasattr(layer,"record_past"):
            layer.record_past=False
        if hasattr(layer,"recurrent_states_to_keep"):
            layer.recurrent_states_to_keep=0


class BlockHead:
    """Select batched target logits only after two exact real-input checks."""
    def __init__(self,head):
        self.head=head
        self.checks={}
        self.dispatches=0
        self.rejections=0

    def predict(self,hidden):
        width=hidden.shape[1]
        def reference():
            return torch.cat([self.head(hidden[:,i,:]) for i in range(width)],dim=0)
        count=self.checks.get(width,0)
        if width==1 or count<0:
            return reference().argmax(dim=-1).tolist()
        if count>=2:
            self.dispatches+=1
            return self.head(hidden[0].contiguous()).argmax(dim=-1).tolist()
        expected=reference()
        try:
            actual=self.head(hidden[0].contiguous())
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            self.checks[width]=count+1
        except Exception as exc:
            from .kernel_errors import fatal_cuda_error
            if fatal_cuda_error(exc):
                raise
            self.checks[width]=-1
            self.rejections+=1
        return expected.argmax(dim=-1).tolist()


def run_block_decode(runtime,draft,cache,draft_cache,history,max_length,device,
                     pending,last,captured,target,target_prefix,embeddings,report,
                     interrupt,mode,decode_started):
    from .benchmark_clocks import begin_window,end_window
    from .prefill_delta import prefill_delta_context
    from .prefill_quant import shared_quant_context
    from .grouped_experts import prefill_gemm_mode,mtp_pair_gemm,mtp_pair_fused,block_expert_mode
    from .memory import prefill_row_cache_mode
    width=int(mode.removeprefix("lookup") if mode.startswith("lookup") else mode.removeprefix("block"))
    lookup_only=mode.startswith("lookup")
    lookup=HistoryLookup(history) if lookup_only else None
    generated=[]
    stats=Counter()
    widths=Counter()
    phase=Counter()
    accepted_lengths=Counter()
    steady_started=None
    steady_epoch=None
    steady_count=0
    head=BlockHead(runtime.lm_head)
    stop_ids=runtime.stop_ids
    # Measure total phase wall intervals with the same raw clock. These
    # overlap GPU work; they are not isolated kernel execution timings.
    def timed(name,fn,*args):
        started=performance_seconds()
        out=fn(*args)
        phase[name]+=performance_seconds()-started
        return out
    with ExitStack() as stack:
        stack.enter_context(prefill_delta_context(runtime.transformer,runtime.decode_deltanet,
                                                  device,recurrent_step=True,recording_block=True))
        stack.enter_context(shared_quant_context(runtime.transformer,runtime.prefill_shared_quant,device))
        stack.enter_context(shared_quant_context(draft,runtime.prefill_shared_quant,device))
        stack.enter_context(prefill_gemm_mode(runtime.prefill_gemm))
        stack.enter_context(prefill_row_cache_mode(runtime.prefill_row_cache))
        stack.enter_context(mtp_pair_fused(True))
        stack.enter_context(mtp_pair_gemm(False))
        stack.enter_context(block_expert_mode(True))
        while len(generated)<max_length and pending not in stop_ids:
            interrupt()
            generated.append(int(pending))
            if len(generated)>=max_length:
                report(generated)
                break
            limit=min(width-1,max_length-len(generated))
            if lookup is not None:
                lookup.extend([pending])
            proposals=lookup.propose(limit) if lookup is not None else []
            stats["cycles"]+=1
            # The draft first processes (true preceding residual, pending).
            # Recursive speculative residuals are used only after this row.
            if proposals:
                timed("draft",lambda: draft(last,embeddings([pending]),draft_cache))
                stats["lookup_hits"]+=1
            else:
                draft_cache.activate_past_recording(recurrent_states_to_keep=0)
                x,last_draft=timed("draft",lambda: draft(last,embeddings([pending]),draft_cache,readout="recursive"))
                proposal=int(timed("draft_head",lambda: runtime.lm_head(x[:,-1,:])[0].argmax().item()))
                proposals=[proposal]
                if not lookup_only:
                    while len(proposals)<limit and proposals[-1] not in stop_ids:
                        value=proposals[-1]
                        x,last_draft=timed("draft",lambda: draft(last_draft,embeddings([value]),draft_cache,readout="recursive"))
                        proposals.append(int(timed("draft_head",lambda: runtime.lm_head(x[:,-1,:])[0].argmax().item())))
                # The first input was real. Every subsequent draft residual
                # must be repaired, even if the predicted token was accepted.
                timed("draft_rollback",finish_recording,draft_cache,len(proposals)-1)
            block=[int(pending),*proposals]
            widths[len(block)]+=1
            stats["proposed"]+=len(proposals)
            cache.activate_past_recording(recurrent_states_to_keep=len(block)-1)
            out=timed("target",target,block)
            wide=captured[0]
            predictions=timed("target_head",head.predict,out.last_hidden_state)
            accepted,next_pending,stop=verified_prefix(proposals,predictions,stop_ids)
            rejected=len(proposals)-len(accepted)
            timed("target_rollback",finish_recording,cache,rejected)
            if rejected:
                if target_prefix[-rejected:]!=proposals[-rejected:]:
                    raise RuntimeError("Block speculation target history mismatch")
                del target_prefix[-rejected:]
            stats["accepted"]+=len(accepted)
            accepted_lengths[len(accepted)+1]+=1
            if accepted:
                # Align the draft with the *target* pre-mixer states, not
                # the recursively generated approximations.
                timed("draft_repair",lambda: draft(wide[:,:len(accepted)],embeddings(accepted),draft_cache))
                generated.extend(accepted)
                if lookup is not None:
                    lookup.extend(accepted)
            last=wide[:,len(accepted):len(accepted)+1].clone()
            report(generated)
            pending=next_pending
            if len(generated)>=64 and steady_started is None and not stop and len(generated)<max_length:
                mark=begin_window("steady_decode",device)
                if mark is None:
                    torch.cuda.synchronize(device)
                    steady_started=performance_seconds()
                else:
                    steady_started=audit_seconds(mark)
                    steady_epoch=mark["realtime_ns"]/1e9
                steady_count=len(generated)
            if stop:
                break
    mark=end_window("steady_decode",len(generated)-steady_count) if steady_started is not None else None
    torch.cuda.synchronize(device)
    finished=audit_seconds(mark) if mark is not None else performance_seconds()
    if steady_started is not None and len(generated)>steady_count:
        duration=finished-steady_started
        if steady_epoch is not None and mark is not None:
            LOG.info("Qwen4 steady window: start=%.6f end=%.6f",steady_epoch,mark["realtime_ns"]/1e9)
        LOG.info("Qwen4 MTP steady decode: %d tokens in %.3fs (%.2f tokens/s; excludes first %d tokens)",
                 len(generated)-steady_count,duration,(len(generated)-steady_count)/max(duration,1e-9),steady_count)
    elapsed=finished-decode_started
    LOG.info("Qwen4 block speculation: %s",dict(mode=mode,width=width,cycles=stats["cycles"],
             proposed=stats["proposed"],accepted=stats["accepted"],lookup_hits=stats["lookup_hits"],
             widths=dict(widths),emitted_per_cycle=dict(accepted_lengths),
             head_dispatches=head.dispatches,head_rejections=head.rejections,
             host_phase_seconds=dict(phase)))
    LOG.info("Qwen4 MTP complete: %d tokens in %.3fs (%.2f tokens/s), accepted=%d/%d",
             len(generated),elapsed,len(generated)/max(elapsed,1e-9),stats["accepted"],stats["proposed"])
    return generated
