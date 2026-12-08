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
from time import perf_counter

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

    def forward(self, wide, embeddings, cache, readout=False):
        from transformers.masking_utils import create_compression_mask
        if wide.shape[:-1] != embeddings.shape[:-1]:
            raise ValueError("Qwen4 MTP input alignment mismatch")
        h = self.config.hidden_size
        e = self.fc_embedding(self.pre_fc_norm_embedding(embeddings))
        r = self.fc_hidden(self.pre_fc_norm_hidden(wide).unflatten(-1, (self.config.hc_count, h)))
        x = (r + e.unsqueeze(-2)).flatten(-2)
        # The shifted token stream uses the positions of its target hidden states.
        start = cache.get_seq_length()
        pos = torch.arange(x.shape[1], device=x.device, dtype=torch.long) + start
        pos = pos.view(1, 1, -1).expand(3, x.shape[0], -1)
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


@torch.no_grad()
def run_mtp(runtime, draft, history, max_length, device, sample, report, interrupt, adaptive=False,
            pair_fla=False,pair_gemm=False,graph_variant=None,dynamic=False):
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
    from .grouped_experts import mtp_pair_gemm,mtp_pair_fused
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
        timing=MTPPhaseTiming(device)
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
        def target_impl(values):
            token_ids=ids(values)
            context_len=runtime.host_ple.context_len if runtime.host_ple is not None else 0
            previous=target_prefix[-context_len:] if context_len else []
            with runtime.prepare_ple(values,previous,cache,device):
                if isinstance(model.embed_tokens,CPUEmbedding):
                    out=model(inputs_embeds=embeddings(values),ple_input_ids=token_ids,
                              cache=cache,use_cache=True)
                else:
                    out=model(input_ids=token_ids,cache=cache,use_cache=True)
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
            with mtp_pair_gemm(pair_gemm and paired), mtp_pair_fused(graph_variant=="fused" and paired), scope:
                return timing.call("target_pair" if len(values)==2 else "target_single",target_impl,values)
        def advance(wide, values, readout=False):
            nonlocal draft_steps
            if draft_compiled and len(values)==1:
                draft_steps+=1
                with compiler.step(draft_steps):
                    return timing.call("draft_proposal" if readout else "draft_advance",
                                       lambda: draft(wide,embeddings(values),draft_cache,readout=readout))
            return timing.call("draft_proposal" if readout else "draft_advance",
                               lambda: draft(wide,embeddings(values),draft_cache,readout=readout))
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
            with prefill_delta_context(model,runtime.prefill_deltanet,device), \
                    shared_quant_context(model,runtime.prefill_shared_quant,device):
                for start in range(0, len(history), chunk_size):
                    interrupt()
                    chunk = history[start:start+chunk_size]
                    t0 = clock()
                    out = target(chunk)
                    t1 = clock()
                    target_prefill += t1 - t0
                    wide = captured[0]
                    if last is None:
                        if len(chunk) > 1:
                            advance(wide[:, :-1], chunk[1:])
                    else:
                        advance(torch.cat((last, wide[:, :-1]), dim=1), chunk)
                    last = wide[:, -1:].clone()
                    draft_prefill += clock() - t1
            logits = runtime.lm_head(out.last_hidden_state[:, -1, :])[0]
            decode_started = clock()
            log_cache_storage("MTP target prefill", cache)
            log_cache_storage("MTP draft prefill", draft_cache)
            LOG.info("Qwen4 MTP prefill breakdown: target %.3fs; draft %.3fs", target_prefill, draft_prefill)
            LOG.info("Qwen4 MTP prefill: %d tokens in %.3fs (%.2f tokens/s)",
                     len(history), decode_started - started,
                     len(history) / max(decode_started - started, 1e-9))
            if graph_variant is not None:
                from .decode_compiler import DecodeCompiler
                from .speculative_cache import SpeculativePairCache
                from .static_qsa import promote_qsa_cache
                from .indexed_decode import install_static_attention,restore_static_attention
                candidate=DecodeCompiler(runtime,device,dynamic,pair_mode=True)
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
                        transaction=graph_stack.enter_context(SpeculativePairCache(cache,runtime.config))
                        if graph_variant in ("full","fused") and promote_qsa_cache(draft_cache,draft.config,capacity):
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
                                       recording_pair=pair_fla):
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
                    draft_hidden = advance(last, [pending], readout=True)
                    proposal = int(head(draft_hidden[:, -1, :]).argmax().item())
                    actual, accepted, out = verify_pair(
                        cache, target, pending, proposal,
                        lambda result, i: sample(head(result.last_hidden_state[:, i, :]),
                                                 history + generated),crop=crop,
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
                        advance(wide[:, :1], [actual])
                        last = wide[:, 1:2].clone()
                        pending = sample(head(out.last_hidden_state[:, 1, :]),
                                         history + generated)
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
                    if proposed_count % 16 == 0:
                        LOG.info("Qwen4 MTP: generated=%d accepted=%d/%d (%.1f%%), %.2f tokens/s",
                                 len(generated), accepted_count, proposed_count,
                                 100 * accepted_count / proposed_count,
                                 len(generated) / max(perf_counter() - decode_started, 1e-9))
        elapsed = clock() - decode_started
        timing.report()
        from .runtime import report_experts
        report_experts(runtime)
        report_experts(draft)
        log_cache_storage('MTP target final', cache)
        log_cache_storage('MTP draft final', draft_cache)
        LOG.info("Qwen4 MTP complete: %d tokens in %.3fs (%.2f tokens/s), accepted=%d/%d",
                 len(generated), elapsed, len(generated) / max(elapsed, 1e-9),
                 accepted_count, proposed_count)
        return generated
