"""Experimental native Qwen4 MTP: one draft token, target-verified.

The published model has one QSA/MoE draft layer, shared token embeddings and
output head, and a pre-mixer hyper-connection input. No second text model.
Only the target sampler chooses emitted tokens. Draft disagreement rolls back
the target's QSA, DeltaNet and PLE cache using the upstream negative-crop API.
"""
import copy
import logging
import math
import os
from contextlib import contextmanager, ExitStack, nullcontext
from time import time as epoch_time
from .performance_clock import performance_seconds as perf_counter,audit_seconds

import torch
from torch import nn

LOG = logging.getLogger("native_llm_api.qwen4.mtp")


class Qwen4MTPTextEncoder(nn.Module):
    def __init__(self, config, refs):
        super().__init__()
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextDecoderLayer, Qwen4MoeTextGatedResidual, Qwen4MoeTextRMSNorm)
        self.config = config
        h = config.hidden_size
        self.pre_fc_norm_embedding = Qwen4MoeTextRMSNorm(h, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen4MoeTextRMSNorm(h * config.hc_count, eps=config.rms_norm_eps)
        self.fc_embedding = nn.Linear(h, h, bias=False)
        self.fc_hidden = nn.Linear(h, h, bias=False)
        self.layers = nn.ModuleList([Qwen4MoeTextDecoderLayer(config, 0)])
        self.hyper_connection_mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
        self.rotary_emb = refs.rotary(config)

    def get_dynamic_vram__units(self):
        return [self.fc_embedding, self.fc_hidden, *self.layers, self.hyper_connection_mixer], []

    def compiled_steps(self,wide,embeddings,cache,readout=True,position_ids=None):
        """One or two sequential draft updates, one native graph lease.

        Keep the two one-token attention calls (not two-row attention).
        Compute changing positions and masks outside capture. The cache
        addresses and complete auxiliary weight lease must be validated.
        """
        compiler=getattr(self,"_qwen4_mtp_compiler",None)
        width=wide.shape[1]
        if width not in (1,2) or embeddings.shape[:2]!=wide.shape[:2]:
            raise ValueError("Invalid compiled MTP draft geometry")
        def fallback():
            result=None
            for i in range(width):
                result=self.forward(wide[:,i:i+1],embeddings[:,i:i+1],cache,
                                    readout=readout and i==width-1,
                                    position_ids=None if position_ids is None else position_ids[:,:,i:i+1])
            return result
        if compiler is None or not compiler.active:
            return fallback()
        layer=self.layers[0]
        roots=(layer,self.fc_embedding,self.fc_hidden,self.hyper_connection_mixer)
        from .static_qsa import static_qsa_tensors
        states=static_qsa_tensors(cache.layers[0])
        if (not states or not compiler._eligible(layer,wide)
                or not compiler.auxiliary_roots_eligible(roots,self)):
            compiler.skips["draft_full_ineligible"]+=1
            return fallback()
        from transformers.masking_utils import create_compression_mask
        h=self.config.hidden_size
        if position_ids is None:
            start=cache.get_seq_length()
            position=torch.arange(width,device=wide.device,dtype=torch.long)+start
            position=position.view(1,1,width).expand(3,wide.shape[0],width)
        else:
            position=position_ids
        first_mask=create_compression_mask(config=self.config,
                  inputs_embeds=wide[:,:1],attention_mask=None,cache=cache)
        dynamic=[]
        for i in range(width):
            dynamic.extend((*self.rotary_emb(wide[:,i:i+1],position[:,:,i:i+1]),first_mask+i))
        def core(value,emb,*args):
            for i in range(width):
                e=self.fc_embedding(self.pre_fc_norm_embedding(emb[:,i:i+1]))
                r=self.fc_hidden(self.pre_fc_norm_hidden(value[:,i:i+1]).unflatten(-1,(self.config.hc_count,h)))
                x=(r+e.unsqueeze(-2)).flatten(-2)
                cos,sin,mask=args[3*i:3*i+3]
                x=layer(x,position_embeddings=(cos,sin),attention_mask=mask,cache=cache)
            return self.hyper_connection_mixer(x[:,-1:,:])
        # Independent reference: compare against the existing sequential
        # draft forward, including freshly computed positions and masks.
        # The native compiler's own capture checks compare core vs core.
        from .decode_compiler import state_copies,restore_state,tensor_identity
        checks=getattr(compiler,"draft_core_checks",None)
        if checks is None:
            checks=compiler.draft_core_checks={}
        key=(id(self),width,tensor_identity(states))
        status=checks.get(key,0)
        if status<0:
            return fallback()
        if status<2:
            before=state_copies(states)
            actual=core(wide,embeddings,*dynamic)
            after=state_copies(states)
            restore_state(states,before)
            previous_active=compiler.active
            compiler.active=False
            try:
                # Always compute the final readout for the comparison, even
                # when this caller only wants to update the draft cache.
                expected=None
                for i in range(width):
                    expected=self.forward(wide[:,i:i+1],embeddings[:,i:i+1],cache,
                                          readout=i==width-1,
                                          position_ids=None if position_ids is None else position_ids[:,:,i:i+1])
            finally:
                compiler.active=previous_active
            try:
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                for a,b in zip(after,states):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)
                checks[key]=status+1
                if status+1==2:
                    LOG.info("Qwen4 draft core exact sequential parity: width=%d",width)
            except AssertionError as exc:
                checks[key]=-1
                LOG.warning("Qwen4 draft core rejected width=%d: %s",width,str(exc).splitlines()[0])
            return expected if readout else None
        result=compiler.run(layer,wide,"mtp_draft_full" if width==1 else "mtp_draft_double",
                    core,states,roots=roots,already_eligible=True,
                    inputs=(embeddings,*dynamic),output_like=wide[:,-1:,:h])
        return result if readout else None

    def forward(self, wide, embeddings, cache, readout=False, position_ids=None):
        from transformers.masking_utils import create_compression_mask
        if wide.shape[:-1] != embeddings.shape[:-1]:
            raise ValueError("Qwen4 MTP input alignment mismatch")
        h = self.config.hidden_size
        e = self.fc_embedding(self.pre_fc_norm_embedding(embeddings))
        r = self.fc_hidden(self.pre_fc_norm_hidden(wide).unflatten(-1, (self.config.hc_count, h)))
        x = (r + e.unsqueeze(-2)).flatten(-2)
        # The shifted token stream uses the positions of its target hidden states.
        if position_ids is None:
            start = cache.get_seq_length()
            pos = torch.arange(x.shape[1], device=x.device, dtype=torch.long) + start
            pos = pos.view(1, 1, -1).expand(3, x.shape[0], -1)
        else:
            if position_ids.shape!=(3,x.shape[0],x.shape[1]):
                raise ValueError("Qwen4 MTP rotary position alignment mismatch")
            pos=position_ids
        rope = self.rotary_emb(x, pos)
        mask = create_compression_mask(config=self.config, inputs_embeds=x,
                                       attention_mask=None, cache=cache)
        layer=self.layers[0]
        compiler=getattr(self,"_qwen4_mtp_compiler",None)
        if compiler is not None and compiler.active and x.shape[:2]==(1,1):
            from .static_qsa import static_qsa_tensors
            states=static_qsa_tensors(cache.layers[0])
            if states:
                def core(value,cos,sin,counts):
                    return layer(value,position_embeddings=(cos,sin),attention_mask=counts,cache=cache)
                x=compiler.run(layer,x,"mtp_draft",core,states,inputs=(*rope,mask))
            else:
                x=layer(x,position_embeddings=rope,attention_mask=mask,cache=cache)
        else:
            x=layer(x,position_embeddings=rope,attention_mask=mask,cache=cache)
        if readout=="recursive":
            return self.hyper_connection_mixer(x[:,-1:,:]),x[:,-1:,:].clone()
        return self.hyper_connection_mixer(x[:, -1:, :]) if readout else None


DraftHead = Qwen4MTPTextEncoder


class MTPSource:
    def __init__(self, path, config, refs, dtype):
        self.path, self.config, self.refs, self.dtype = path, config, refs, dtype

    def build(self, device, dynamic=False, page_size=None, execution="auto", attention="eager", layer_prefetch=False, hyper_fusion=False):
        from .checkpoint_reader import checkpoint_reader
        import comfy.ops
        from .bundle import read_manifest
        from .runtime import WeightReader, RoutedExperts
        from .residency import expert_chunk_size, adapt_text_direct_modules
        cfg = copy.deepcopy(self.config)
        if cfg.num_mtp_layers != 1 or cfg.mtp_layer_types != ["indexed_attention"]:
            raise ValueError("Only the single indexed-attention Qwen4 MTP head is supported")
        cfg.num_hidden_layers = 1
        cfg.layer_types = ["indexed_attention"]
        cfg.ple_layer_ids = []
        cfg.number_of_conv_states = 1
        cfg.num_mtp_layers = None
        cfg.mtp_layer_types = None
        cfg._attn_implementation = "eager" if attention == "sparse" else attention
        with checkpoint_reader(self.path,dynamic=dynamic) as reader:
            keys = [k for k in reader.keys() if k.startswith("mtp.")]
            if not keys:
                raise ValueError("Checkpoint has no embedded Qwen4 MTP weights")
            # Conservative storage estimate: all tensor payloads, with extra
            # room for temporary casts, draft KV and target rollback states.
            size = sum(math.prod(reader.get_slice(k).get_shape()) * 2 for k in keys)
            if (not dynamic and device.type == "cuda"
                    and torch.cuda.mem_get_info(device)[0] < size + (1 << 30)):
                raise RuntimeError("Insufficient free VRAM for full-residency Qwen4 MTP head; "
                                   "use dynamic mode or disable MTP")
            manifest = read_manifest(reader)
            ops = comfy.ops.mixed_precision_ops(compute_dtype=self.dtype)
            with torch.device("meta"):
                draft = DraftHead(cfg, self.refs)
            # Rotary buffers are derived, not checkpoint weights. WeightReader
            # recreates them outside meta while loading every actual weight.
            weights = WeightReader(reader, manifest, ops, self.dtype,
                                   bank_chunk=expert_chunk_size('dynamic' if dynamic else 'full', page_size))
            weights.populate(draft, "mtp", self.refs)
            extra = set(keys) - weights.used
            if extra:
                raise ValueError(f"Unexpected Qwen4 MTP weights: {sorted(extra)[:8]}")
            if any(x.is_meta for x in list(draft.parameters()) + list(draft.buffers())):
                raise RuntimeError("Qwen4 MTP contains uninitialized tensors")
        if dynamic:
            adapt_text_direct_modules(draft)
        # ModelPatcher owns all subsequent placement; no untracked .to(cuda).
        for module in draft.modules():
            if isinstance(module, RoutedExperts):
                module.execution = execution
        if hyper_fusion:
            from .hyper import install_hyper
            install_hyper(draft)
        if attention == "sparse":
            from .qsa import install_sparse_attention
            install_sparse_attention(draft)
        if layer_prefetch:
            from .prefetch import install_prefetch
            install_prefetch(draft.layers)
        return draft.eval()


@contextmanager
def capture_wide(model):
    """Request-local pre-mixer residual capture; never persist it on the model."""
    result = []
    def capture(_module, args):
        result[:] = [args[0]]
    handle = model.hyper_connection_mixer.register_forward_pre_hook(capture)
    try:
        yield result
    finally:
        handle.remove()
        result.clear()


def verify_pair(cache, forward, first, proposed, sample_next, crop=None, begin=None):
    """Return the verified next token and output; crop only the rejected suffix."""
    if begin is None:
        cache.activate_past_recording(recurrent_states_to_keep=1)
    else:
        begin()
    out = forward([first, proposed])
    actual = sample_next(out, 0)
    accepted = actual == proposed
    (cache.crop if crop is None else crop)(0 if accepted else -1)
    return actual, accepted, out


def should_disable_mtp(baseline_seconds, baseline_tokens, spec_seconds, spec_tokens, accepted, proposed):
    if min(baseline_tokens, spec_tokens, proposed) <= 0:
        return False
    baseline = baseline_seconds / baseline_tokens
    speculative = spec_seconds / spec_tokens
    return speculative > baseline * 1.10 or accepted / proposed < 0.20


class MTPPhaseTiming:
    """Opt-in benchmark instrumentation. CUDA events remain on the caller stream.

    Synchronize once at the end, not once per operation. GPU event elapsed time
    includes stream gaps; host time is inclusive enqueue wall time.
    """
    def __init__(self,device):
        self.enabled=os.environ.get("QWEN4_MTP_PHASE_TIMING","0")=="1" and device.type=="cuda"
        self.active=False
        self.events=[]

    def call(self,name,fn,*args,**kwargs):
        if not self.enabled or not self.active:
            return fn(*args,**kwargs)
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start=perf_counter()
        a.record()
        result=fn(*args,**kwargs)
        b.record()
        self.events.append((name,a,b,(perf_counter()-start)*1000))
        return result

    def report(self):
        totals={}
        for name,a,b,host in self.events:
            item=totals.setdefault(name,[0,0.,0.])
            item[0]+=1
            item[1]+=a.elapsed_time(b)
            item[2]+=host
        for name,(n,gpu,host) in totals.items():
            LOG.info("Qwen4 MTP phase %s: calls=%d gpu_ms=%.3f host_ms=%.3f",name,n,gpu,host)


PLE_DRAFT_VARIANTS=("ple_deferred","ple_deferred_hot","ple_deferred_bundle")
NEXT_VARIANTS=("fused_direct","reuse","dense","head","next","guarded","guarded_next","hotpath","hotpath_next","draft_full","draft_deferred","reuse_down","tensorcore","rollback","ple_stage","cycle_combined",*PLE_DRAFT_VARIANTS)


def pair_dispatch_snapshot(model):
    """Monotonic Python dispatch counters; subtract the request entry snapshot.

    A dispatch during graph recording does not imply a launch on each replay.
    The compiler separately reports graph replay counts.
    """
    names=("reuse_gate","pair_gate","pair_down","pair_dense","reuse_down","tensorcore","pair_bundle")
    return {name:{id(m):getattr(m,"_qwen4_"+name+"_dispatches",0)
                  for m in model.modules()} for name in names}


def pair_dispatch_delta(before,after):
    result={}
    for name,counts in after.items():
        changes=[count-before.get(name,{}).get(mid,0) for mid,count in counts.items()]
        result[name+"_dispatches"]=sum(changes)
        result[name+"_modules"]=sum(n>0 for n in changes)
    return result


class BatchedPairHead:
    """Use the same output head for both verified tokens in one call.

    Only unpenalized greedy sampling can bypass the existing sampler.
    Require exact logits for two real pairs before enabling batched argmax.
    Rejection never samples the second row or consumes an RNG draw.
    """
    def __init__(self,head,timing,enabled):
        self.head=head
        self.timing=timing
        self.enabled=bool(enabled)
        self.checks=0
        self.calls=0
        self.rejected=False

    def predictions(self,hidden):
        if not self.enabled or self.rejected or hidden.ndim!=3 or hidden.shape[:2]!=(1,2):
            return None
        if self.checks<2:
            reference=torch.cat([self.timing.call("output_head",self.head,hidden[:,i,:])
                                 for i in range(2)],dim=0)
            try:
                actual=self.timing.call("output_head_pair",self.head,hidden[0].contiguous())
                torch.testing.assert_close(actual,reference,rtol=0,atol=0)
                self.checks+=1
                if self.checks==2:
                    LOG.info("Qwen4 MTP batched head exact parity verified")
            except Exception as exc:
                from .kernel_errors import fatal_cuda_error
                if fatal_cuda_error(exc):
                    raise
                self.rejected=True
                LOG.info("Qwen4 MTP batched head rejected: %s",str(exc).splitlines()[0])
            return reference.argmax(dim=-1).tolist()
        actual=self.timing.call("output_head_pair",self.head,hidden[0].contiguous())
        self.calls+=1
        return actual.argmax(dim=-1).tolist()


@torch.no_grad()
def run_mtp(runtime, draft, history, max_length, device, sample, report, interrupt, adaptive=False,
            pair_fla=False,pair_gemm=False,graph_variant=None,dynamic=False,greedy_plain=False,
            media_prefill=None):
    """One-token deterministic proposal; target sampling remains authoritative.

    At the start of each iteration the target has processed every emitted
    token, and the draft cache contains shifted pairs through that same prefix
    minus one. On rejection the draft cache already ends at the accepted
    first token; on acceptance advance it with the true target residual.
    """
    from comfy.ops import use_quantized_matmul
    from .residency import log_cache_storage
    from .runtime import CPUEmbedding
    from .prefill_delta import prefill_delta_context
    from .prefill_quant import shared_quant_context
    from .grouped_experts import mtp_pair_gemm,mtp_pair_fused,mtp_pair_reuse,pair_expert_mode
    from .host_ple import pair_ple_mode
    from .decode_quant import pair_dense_mode,pair_bundle_mode
    LOG.info("Qwen4 MTP pair options: fla=%s gemm=%s",pair_fla,pair_gemm)
    capacity = len(history) + max_length
    with runtime.cache_context(runtime.config, capacity, device, runtime.transformer.layers) as cache, \
         runtime.cache_context(draft.config, capacity, device, draft.layers) as draft_cache:
        if not callable(getattr(cache, "activate_past_recording", None)):
            raise RuntimeError("Qwen4 MTP requires rollback-capable Transformers DynamicCache")
        model = runtime.transformer
        generated = []
        compiler=None
        transaction=None
        target_steps=draft_steps=0
        draft_compiled=False
        from .block_speculation import BLOCK_MODES,run_block_decode
        block_mode=graph_variant in BLOCK_MODES
        if media_prefill is not None and block_mode:
            raise ValueError("Qwen4 multimodal MTP currently supports pair verification only")
        if media_prefill is not None:
            if media_prefill.prompt_length!=len(history):
                raise ValueError("Qwen4 multimodal MTP token/embedding length mismatch")
            LOG.info("Qwen4 multimodal MTP: prompt_tokens=%d shifted vision-conditioned draft prefill and M-RoPE continuation",len(history))
        optimized_prefill=block_mode or graph_variant in ("prefill","pair_kernel","direct","combined",*NEXT_VARIANTS)
        direct_pair=graph_variant in ("direct","combined",*NEXT_VARIANTS)
        combined=graph_variant=="cycle_combined"
        new_cycle=graph_variant in ("reuse_down","tensorcore","rollback","ple_stage","cycle_combined",*PLE_DRAFT_VARIANTS)
        expert_mode="tensorcore" if graph_variant=="tensorcore" else "reuse_down" if combined or graph_variant=="reuse_down" else "baseline"
        batched_rollback=combined or graph_variant=="rollback"
        fast_pair_ple=combined or graph_variant in ("ple_stage",*PLE_DRAFT_VARIANTS)
        ple_uploads_before=getattr(runtime.host_ple,"pair_staged_uploads",0)
        full_draft=graph_variant in ("draft_full","draft_deferred",*PLE_DRAFT_VARIANTS)
        defer_draft=graph_variant in ("draft_deferred",*PLE_DRAFT_VARIANTS)
        deferred_wide=deferred_embedding=None
        deferred_steps=0
        reuse_gate=graph_variant in ("reuse","next","guarded_next","hotpath_next","draft_full","draft_deferred") or new_cycle
        dense_pair=graph_variant in ("dense","next","guarded_next","hotpath_next","draft_full","draft_deferred") or new_cycle
        guarded=graph_variant in ("guarded","guarded_next","hotpath","hotpath_next","draft_full","draft_deferred") or new_cycle
        hotpath=graph_variant in ("hotpath","hotpath_next","ple_deferred_hot")
        reuse_embedding=hotpath and isinstance(model.embed_tokens,CPUEmbedding)
        pending_embedding=pair_embedding=None
        embedding_reuses=0
        dispatch_before=pair_dispatch_snapshot(model)
        prefill_embedding=None
        draft_cursor=0
        prefill_wait_ms=prefill_reads=prefill_hits=0
        from .benchmark_clocks import begin_window,end_window
        steady_started=None
        steady_count=0
        steady_ended=None
        timing=MTPPhaseTiming(device)
        pair_head=BatchedPairHead(runtime.lm_head,timing,
                                 greedy_plain and (graph_variant in ("head","next","guarded_next","hotpath_next","draft_full","draft_deferred") or new_cycle))
        LOG.info("Qwen4 MTP next policies: reuse_gate=%s dense_pair=%s batched_head=%s",
                 reuse_gate,dense_pair,pair_head.enabled)
        LOG.info("Qwen4 MTP capture/embedding policy: guarded=%s reuse_embedding=%s",
                 guarded,reuse_embedding)
        proposed_count = accepted_count = 0
        def clock():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return perf_counter()
        def ids(values):
            return torch.tensor([values], dtype=torch.long, device=device)
        # The target prefix includes only rows that actually advanced its
        # cache. Verification temporarily appends the proposal; rejection
        # removes exactly that token after DynamicCache.crop(-1).
        target_prefix = []
        def embeddings(values):
            embedding=model.embed_tokens
            if isinstance(embedding,CPUEmbedding):
                return embedding.table.lookup(
                    torch.tensor([values],dtype=torch.long,device="cpu"),device,embedding.dtype)
            return embedding(ids(values))
        def target_impl(values,prepared=None):
            nonlocal prefill_embedding,prefill_wait_ms,prefill_reads,prefill_hits,pair_embedding,embedding_reuses
            token_ids=ids(values)
            start=len(target_prefix)
            media_positions=media_prefill.positions(start,len(values),device) if media_prefill is not None else None
            context_len=runtime.host_ple.context_len if runtime.host_ple is not None else 0
            previous=target_prefix[-context_len:] if context_len else []
            with runtime.prepare_ple(values,previous,cache,device,prepared=prepared) as stats:
                if media_prefill is not None and not timing.active:
                    selected=media_prefill.embedding_slice(start,len(values),device)
                elif reuse_embedding and timing.active and len(values)==2 and pending_embedding is not None:
                    # The first target token is the exact draft proposal input.
                    # Retain only this request's pair, outside captured segments.
                    selected=torch.cat((pending_embedding,embeddings(values[1:])),dim=1)
                    pair_embedding=selected[:,1:2].contiguous()
                    embedding_reuses+=1
                else:
                    selected=embeddings(values) if isinstance(model.embed_tokens,CPUEmbedding) else None
                if (optimized_prefill or media_prefill is not None) and not timing.active:
                    prefill_embedding=selected
                if not timing.active:
                    prefill_wait_ms+=stats["host_wait_ms"]
                    prefill_reads+=stats["backing_reads"]
                    prefill_hits+=stats["cache_hits"]
                def reference():
                    position_options={} if media_positions is None else {"position_ids":media_positions}
                    if selected is not None:
                        return model(inputs_embeds=selected,ple_input_ids=token_ids,
                                     cache=cache,use_cache=True,**position_options)
                    return model(input_ids=token_ids,cache=cache,use_cache=True,**position_options)
                if direct_pair and compiler is not None and timing.active and len(values)==2:
                    from types import SimpleNamespace
                    pos=media_positions if media_positions is not None else (torch.arange(2,device=device,dtype=torch.long)+len(target_prefix)).view(1,1,2).expand(3,1,2)
                    with compiler.probe_direct(token_ids,pos,cache,selected):
                        hidden=compiler.direct_forward(token_ids,pos,cache,selected)
                        out=reference() if hidden is None else SimpleNamespace(last_hidden_state=hidden,cache=cache)
                else:
                    out=reference()
            if out.cache is not cache:
                raise RuntimeError("Qwen4 MTP requires in-place target cache updates")
            target_prefix.extend(values)
            return out
        def target(values):
            nonlocal target_steps
            paired=timing.active and len(values)==2
            if paired:
                target_steps+=1
            scope=compiler.step(target_steps) if paired and compiler is not None else nullcontext()
            with mtp_pair_gemm(pair_gemm and paired), \
                    mtp_pair_fused(graph_variant in ("fused","combined",*NEXT_VARIANTS) and paired), \
                    mtp_pair_reuse(reuse_gate and paired), pair_dense_mode(dense_pair and paired), \
                    pair_expert_mode(expert_mode if paired else "baseline"), pair_ple_mode(fast_pair_ple and paired), \
                    pair_bundle_mode(graph_variant=="ple_deferred_bundle" and paired), scope:
                return timing.call("target_pair" if len(values)==2 else "target_single",target_impl,values)
        def draft_at(wide,selected,readout=False,compiled=False):
            nonlocal draft_cursor
            width=wide.shape[1]
            if not width:
                return None
            options={} if media_prefill is None else {"position_ids":media_prefill.positions(draft_cursor,width,device)}
            if compiled:
                result=draft.compiled_steps(wide,selected,draft_cache,readout=readout,**options)
            else:
                result=draft(wide,selected,draft_cache,readout=readout,**options)
            draft_cursor+=width
            return result

        def advance(wide, values, readout=False, prepared_embeddings=None):
            nonlocal draft_steps
            def draft_forward():
                selected=embeddings(values) if prepared_embeddings is None else prepared_embeddings
                return draft_at(wide,selected,readout=readout,compiled=full_draft and timing.active)
            if draft_compiled and (len(values)==1 or (full_draft and len(values)==2)):
                draft_steps+=len(values)
                with compiler.step(draft_steps):
                    return timing.call("draft_proposal" if readout else "draft_advance",
                                       draft_forward)
            return timing.call("draft_proposal" if readout else "draft_advance",
                               draft_forward)
        def head(hidden):
            return timing.call("output_head",runtime.lm_head,hidden)[0]
        def crop(n):
            return timing.call("rollback" if n else "commit_pair",
                               cache.crop if transaction is None else transaction.finish,n)

        started = clock()
        target_prefill = draft_prefill = 0.0
        with use_quantized_matmul(draft, device), capture_wide(model) as captured, ExitStack() as graph_stack:
            last = None
            chunk_size = runtime.prefill_chunk_size
            from .grouped_experts import prefill_gemm_mode
            from .memory import prefill_row_cache_mode
            from .host_ple import PrefillPipeline
            use_pipeline=optimized_prefill and runtime.prefill_pipeline and device.type=="cuda"
            # On the optimized path keep GPU work queued on the caller stream.
            # Events measure intervals without per-chunk device synchronization.
            # The old path is retained as a benchmark control.
            event_pairs=[]
            def mark():
                if optimized_prefill and device.type=="cuda":
                    event=torch.cuda.Event(enable_timing=True)
                    event.record()
                    return event
                return clock()
            def duration(a,b,kind):
                if optimized_prefill and device.type=="cuda":
                    event_pairs.append((kind,a,b))
                    return 0.
                return b-a
            with ExitStack() as prefill_stack:
                prefill_stack.enter_context(prefill_delta_context(model,runtime.prefill_deltanet,device))
                prefill_stack.enter_context(shared_quant_context(model,runtime.prefill_shared_quant,device))
                if optimized_prefill:
                    prefill_stack.enter_context(prefill_row_cache_mode(runtime.prefill_row_cache))
                    prefill_stack.enter_context(prefill_gemm_mode(runtime.prefill_gemm))
                    prefill_stack.enter_context(shared_quant_context(draft,runtime.prefill_shared_quant,device))
                pipeline=prefill_stack.enter_context(PrefillPipeline(runtime.host_ple,history,chunk_size,use_pipeline))
                for start in range(0,len(history),chunk_size):
                    interrupt()
                    chunk=history[start:start+chunk_size]
                    t0=mark()
                    out=target_impl(chunk,prepared=pipeline.take(start))
                    t1=mark()
                    target_prefill+=duration(t0,t1,"target")
                    wide=captured[0]
                    # Target and draft use the same input embedding table.
                    # Reuse the exact selected target rows for the shifted draft.
                    if media_prefill is not None:
                        from .media import shifted_media_draft_chunk
                        shifted,selected=shifted_media_draft_chunk(last,wide,prefill_embedding)
                        draft_at(shifted,selected)
                    elif last is None:
                        if len(chunk)>1:
                            if prefill_embedding is not None:
                                draft_at(wide[:,:-1],prefill_embedding[:,1:])
                            else:
                                advance(wide[:,:-1],chunk[1:])
                    else:
                        shifted=torch.cat((last,wide[:,:-1]),dim=1)
                        if prefill_embedding is not None:
                            draft_at(shifted,prefill_embedding)
                        else:
                            advance(shifted,chunk)
                    last=wide[:,-1:].clone()
                    prefill_embedding=None
                    draft_prefill+=duration(t1,mark(),"draft")
            if media_prefill is not None:
                if draft_cursor!=len(history)-1 or len(target_prefix)!=len(history):
                    raise RuntimeError("Qwen4 multimodal MTP prefill cache alignment mismatch")
                LOG.info("Qwen4 multimodal MTP prefill aligned: target=%d draft=%d",len(target_prefix),draft_cursor)
            logits=runtime.lm_head(out.last_hidden_state[:,-1,:])[0]
            decode_started=clock()
            for kind,a,b in event_pairs:
                seconds=a.elapsed_time(b)/1000
                if kind=="target":
                    target_prefill+=seconds
                else:
                    draft_prefill+=seconds
            LOG.info("Qwen4 MTP prefill policy: optimized=%s gemm=%s row_cache=%s pipeline=%s",
                     optimized_prefill,runtime.prefill_gemm,runtime.prefill_row_cache,use_pipeline)
            LOG.info("Qwen4 prefill rows: hits=%d backing_reads=%d exposed_host_wait_ms=%.2f",
                     prefill_hits,prefill_reads,prefill_wait_ms)
            log_cache_storage("MTP target prefill", cache)
            log_cache_storage("MTP draft prefill", draft_cache)
            LOG.info("Qwen4 MTP prefill breakdown: target %.3fs; draft %.3fs", target_prefill, draft_prefill)
            LOG.info("Qwen4 MTP prefill: %d tokens in %.3fs (%.2f tokens/s)",
                     len(history), decode_started - started,
                     len(history) / max(decode_started - started, 1e-9))
            if block_mode:
                if not greedy_plain or device.type!="cuda":
                    raise RuntimeError("Multi-token verification requires plain greedy CUDA decoding")
                timing.active=True
                return run_block_decode(runtime,draft,cache,draft_cache,history,max_length,device,
                         sample(logits,history),last,captured,target_impl,target_prefix,embeddings,report,
                         interrupt,graph_variant,decode_started)
            if graph_variant is not None:
                from .decode_compiler import DecodeCompiler
                from .speculative_cache import SpeculativePairCache
                from .static_qsa import promote_qsa_cache
                from .indexed_decode import install_static_attention,restore_static_attention
                candidate=DecodeCompiler(runtime,device,dynamic,pair_mode=True)
                if guarded:
                    candidate.warmup_steps=8
                if candidate.enabled and runtime.decode_deltanet=="fla":
                    # Resolve the FLA dependency before changing any cache.
                    try:
                        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
                    except (ImportError,RuntimeError):
                        LOG.warning("Qwen4 MTP graph unavailable: FLA dependency missing")
                    else:
                        compiler=graph_stack.enter_context(candidate)
                        if graph_variant!="recurrent":
                            compiler.prepare_qsa(cache,capacity,precision="static_upstream" if graph_variant=="static" else "legacy")
                        transaction=graph_stack.enter_context(SpeculativePairCache(cache,runtime.config,batched_rollback=batched_rollback))
                        if graph_variant in ("full","fused","prefill","pair_kernel","direct","combined",*NEXT_VARIANTS) and promote_qsa_cache(draft_cache,draft.config,capacity):
                            originals,_=install_static_attention(draft.layers,mode="legacy")
                            graph_stack.callback(restore_static_attention,originals)
                            draft._qwen4_mtp_compiler=compiler
                            graph_stack.callback(delattr,draft,"_qwen4_mtp_compiler")
                            draft_compiled=True
                        LOG.info("Qwen4 MTP graph admitted: variant=%s static_target=%s draft_graph=%s",
                                 graph_variant,compiler.qsa_enabled,draft_compiled)
                if compiler is None:
                    LOG.warning("Qwen4 MTP graph unavailable; retaining eager pair verification")
            timing.active=True
            pending = sample(logits, history)
            # Auto mode measures ordinary target decode before trying MTP.
            # Prime the draft cache with the real shifted target residuals
            # during the baseline; the target cache never needs to restart.
            tune = adaptive and max_length >= 96
            baseline_seconds = 0.0
            baseline_tokens = 0
            spec_started = None
            spec_tokens = 0
            spec_accepted = 0
            disabled = False
            # FLA's own guards decline rollback-recording pair forwards.
            # Non-speculative warmup/fallback retains the optimized recurrent path.
            with prefill_delta_context(model,runtime.decode_deltanet,device,recurrent_step=True,
                                       recording_pair=pair_fla,single_pair=graph_variant in ("pair_kernel","combined")):
                while len(generated) < max_length:
                    interrupt()
                    if pending in runtime.stop_ids:
                        break
                    generated.append(pending)
                    report(generated)
                    if len(generated) >= max_length:
                        break
                    if disabled or (tune and len(generated) <= 8):
                        t0 = clock() if not disabled else None
                        out = target([pending])
                        logits = head(out.last_hidden_state[:, -1, :])
                        next_token = sample(logits, history + generated)
                        if not disabled:
                            elapsed = clock() - t0
                            if len(generated) > 2:
                                baseline_seconds += elapsed
                                baseline_tokens += 1
                            advance(last, [pending])
                            last = captured[0][:,-1:].clone()
                            if len(generated) == 8:
                                LOG.info("Qwen4 MTP auto target baseline: %.2f tokens/s",
                                         baseline_tokens / max(baseline_seconds, 1e-9))
                        elif len(generated) % 32 == 0:
                            LOG.info("Qwen4 MTP auto ordinary decode: %d tokens, %.2f tokens/s",
                                     len(generated), len(generated) / max(perf_counter()-decode_started,1e-9))
                        pending = next_token
                        continue
                    pending_embedding=embeddings([pending]) if reuse_embedding else None
                    pair_embedding=None
                    if deferred_wide is not None:
                        selected=pending_embedding if pending_embedding is not None else embeddings([pending])
                        draft_hidden=advance(torch.cat((deferred_wide,last),dim=1),
                              [0,pending],readout=True,
                              prepared_embeddings=torch.cat((deferred_embedding,selected),dim=1))
                        deferred_wide=deferred_embedding=None
                        deferred_steps+=1
                    else:
                        draft_hidden = advance(last,[pending],readout=True,prepared_embeddings=pending_embedding)
                    proposal = int(head(draft_hidden[:, -1, :]).argmax().item())
                    predictions=None
                    def verify_first(result,i):
                        nonlocal predictions
                        predictions=pair_head.predictions(result.last_hidden_state)
                        return int(predictions[0]) if predictions is not None else sample(
                            head(result.last_hidden_state[:,i,:]),history+generated)
                    actual, accepted, out = verify_pair(
                        cache, target, pending, proposal,verify_first,crop=crop,
                        begin=None if transaction is None else transaction.begin)
                    if not accepted:
                        if not target_prefix or target_prefix.pop()!=proposal:
                            raise RuntimeError("Qwen4 MTP host history diverged from rollback")
                    proposed_count += 1
                    wide = captured[0]
                    if accepted:
                        accepted_count += 1
                        if actual in runtime.stop_ids:
                            break
                        generated.append(actual)
                        report(generated)
                        if len(generated) >= max_length:
                            break
                        if defer_draft and draft_compiled:
                            deferred_wide=wide[:,:1].clone()
                            deferred_embedding=pair_embedding if pair_embedding is not None else embeddings([actual])
                        else:
                            advance(wide[:,:1],[actual],prepared_embeddings=pair_embedding)
                        if pair_embedding is not None:
                            embedding_reuses+=1
                        last = wide[:, 1:2].clone()
                        pending = (int(predictions[1]) if predictions is not None else
                                   sample(head(out.last_hidden_state[:,1,:]),history+generated))
                    else:
                        last = wide[:, :1].clone()
                        pending = actual
                    if tune and proposed_count == 4:
                        # Exclude initial GEMV compilation and per-bank checks.
                        spec_started = clock()
                        spec_tokens = len(generated)
                        spec_accepted = accepted_count
                    elif tune and proposed_count == 20 and spec_started is not None:
                        elapsed = clock()-spec_started
                        emitted = len(generated)-spec_tokens
                        disabled = should_disable_mtp(baseline_seconds, baseline_tokens, elapsed,
                                                      emitted, accepted_count-spec_accepted,16)
                        LOG.info("Qwen4 MTP auto: measured speculative %.2f vs ordinary %.2f tokens/s; %s",
                                 emitted/max(elapsed,1e-9), baseline_tokens/max(baseline_seconds,1e-9),
                                 "switching to ordinary decode" if disabled else "retaining MTP")
                    if proposed_count>=16 and steady_started is None:
                        mark=begin_window("steady_decode",device)
                        steady_started=audit_seconds(mark) if mark is not None else clock()
                        steady_epoch=mark["realtime_ns"]/1e9 if mark is not None else epoch_time()
                        steady_count=len(generated)
                    if proposed_count % 16 == 0:
                        LOG.info("Qwen4 MTP: generated=%d accepted=%d/%d (%.1f%%), %.2f tokens/s",
                                 len(generated), accepted_count, proposed_count,
                                 100 * accepted_count / proposed_count,
                                 len(generated) / max(perf_counter() - decode_started, 1e-9))
            if steady_started is not None:
                mark=end_window("steady_decode",len(generated)-steady_count)
                steady_ended=audit_seconds(mark) if mark is not None else clock()
                steady_end_epoch=mark["realtime_ns"]/1e9 if mark is not None else epoch_time()
        elapsed = clock() - decode_started
        if steady_ended is not None and len(generated)>steady_count:
            steady_seconds=steady_ended-steady_started
            LOG.info("Qwen4 steady window: start=%.6f end=%.6f",steady_epoch,steady_end_epoch)
            LOG.info("Qwen4 MTP steady decode: %d tokens in %.3fs (%.2f tokens/s; excludes first %d tokens)",
                     len(generated)-steady_count,steady_seconds,
                     (len(generated)-steady_count)/max(steady_seconds,1e-9),steady_count)
        timing.report()
        LOG.info("Qwen4 MTP pair PLE staging: uploads=%d",getattr(runtime.host_ple,"pair_staged_uploads",0)-ple_uploads_before)
        LOG.info("Qwen4 MTP deferred draft: enabled=%s joined_steps=%d",defer_draft,deferred_steps)
        LOG.info("Qwen4 MTP embedding reuse: %d lookups avoided",embedding_reuses)
        LOG.info("Qwen4 MTP request dispatch: %s",
                 pair_dispatch_delta(dispatch_before,pair_dispatch_snapshot(model)))
        LOG.info("Qwen4 MTP batched head: enabled=%s checks=%d calls=%d rejected=%s",
                 pair_head.enabled,pair_head.checks,pair_head.calls,pair_head.rejected)
        from .runtime import report_experts
        report_experts(runtime)
        report_experts(draft)
        log_cache_storage('MTP target final', cache)
        log_cache_storage('MTP draft final', draft_cache)
        LOG.info("Qwen4 MTP complete: %d tokens in %.3fs (%.2f tokens/s), accepted=%d/%d",
                 len(generated), elapsed, len(generated) / max(elapsed, 1e-9),
                 accepted_count, proposed_count)
        return generated
