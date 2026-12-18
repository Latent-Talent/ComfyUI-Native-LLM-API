"""Qwen4 text inference using the upstream PyTorch architecture with Comfy ops.

No Transformers from_pretrained, device_map, pipeline, remote code or second
inference service. ComfyUI owns the registered packed weights via ModelPatcher.
CPU embedding tables are intentionally outside the registered parameter set.
"""
import logging
import sys
import os
from collections import Counter, defaultdict
import math
from contextlib import ExitStack, contextmanager, nullcontext
from time import time as epoch_time
from .performance_clock import performance_seconds as perf_counter,audit_seconds
import re
import threading
import weakref
from types import SimpleNamespace

import torch
from torch import nn

from .expert_tiles import TILED_FORMAT
from .bundle import CONFIG_META, read_manifest, read_asset, expert_group_state_dict
from .streaming_compat import get_generation_reporter
from .memory import CPUEmbeddingTable, ShardedCPUEmbedding
from .residency import (select_mode, expert_chunk_size, slice_expert_state,
                        embedding_backing_bytes, attach_host_accounting,
                        cache_reservation, log_cache_storage, load_managed,
                        assert_execution_ready, managed_auxiliary,
                        adapt_text_direct_modules)

LOG = logging.getLogger("native_llm_api.qwen4.runtime")


def reference_classes():
    try:
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextModel, Qwen4MoeTextRotaryEmbedding, Qwen4MoeTextNGramEmbedding,
            Qwen4MoeTextExperts, _build_layer_multipliers)
        from transformers.cache_utils import DynamicCache
    except ImportError as exc:
        raise RuntimeError(
            "Qwen4 requires a Transformers build containing transformers.models.qwen4_moe "
            "and its QSA/PLE DynamicCache implementation. Install a compatible official "
            "Transformers release in the ComfyUI environment; no checkpoint reconversion is needed."
        ) from exc
    return SimpleNamespace(config=Qwen4MoeTextConfig, model=Qwen4MoeTextModel,
                           rotary=Qwen4MoeTextRotaryEmbedding, ngram=Qwen4MoeTextNGramEmbedding,
                           experts=Qwen4MoeTextExperts, multipliers=_build_layer_multipliers,
                           cache=DynamicCache)


class CPUEmbedding(nn.Module):
    """Adapter for reference embedding calls, with no registered large weights."""
    def __init__(self, table, dtype):
        super().__init__()
        self.table = table
        self.dtype = dtype
        self.num_embeddings = table.ends[-1] if isinstance(table, ShardedCPUEmbedding) else table.rows
        self.embedding_dim = table.width

    @property
    def weight(self):
        # Reference n-gram code only uses weight.device to select lookup device.
        # Expose an empty CPU sentinel rather than concatenating enormous shards.
        return torch.empty(0, device="cpu", dtype=self.dtype)

    def forward(self, ids):
        return self.table.lookup(ids, ids.device, self.dtype)


def ordered_shard_names(keys, base):
    found = []
    pattern = re.compile(re.escape(base) + r"\.shard_(\d+)\.weight$")
    for name in keys:
        match = pattern.fullmatch(name)
        if match:
            found.append((int(match.group(1)), name))
    found.sort()
    if not found or [i for i, _ in found] != list(range(len(found))):
        raise ValueError(f"Missing or noncontiguous n-gram shard IDs: {base}")
    return [name for _, name in found]


def routing_map(groups, experts):
    route = [None] * experts
    for group_idx, group in enumerate(groups):
        for local, original in enumerate(group["expert_indices"]):
            if type(original) is not int or not 0 <= original < experts or route[original] is not None:
                raise ValueError("Invalid or duplicate original expert ID")
            route[original] = (group_idx, local)
    if any(x is None for x in route):
        raise ValueError("Incomplete expert bank coverage")
    return route


class PackedBank(nn.Module):
    def __init__(self, banks, route):
        super().__init__()
        self.banks = nn.ModuleList(banks)
        self.route = route

    def expert_linear(self, x, expert):
        group, local = self.route[expert]
        return self.banks[group].expert_linear(x, local)

    def staged_project(self, inputs, experts):
        """Execute a projection with one native cast lease per active bank.

        Gate and down stages are separate so fallback transfer buffers cannot
        alias. Returned outputs retain assignment order, never weight views.
        """
        groups = defaultdict(list)
        for j, expert in enumerate(experts):
            group, local = self.route[expert]
            groups[group].append((j, local))
        outputs = [None] * len(experts)
        for group, assignments in groups.items():
            bank = self.banks[group]
            cast = getattr(bank, "_cast_bank", None)
            impl = getattr(bank, "_expert_linear_impl", None)
            if callable(cast) and callable(impl):
                with cast(inputs[assignments[0][0]]) as (weight, bias):
                    for j, local in assignments:
                        outputs[j] = impl(inputs[j], weight, bias, local)
            else:
                for j, local in assignments:
                    outputs[j] = bank.expert_linear(inputs[j], local)
        return outputs

    @contextmanager
    def resident_groups(self, x, experts):
        # Reuse ComfyUI's native cast context for active packed banks. Avoid
        # bank_resident in full-precision mode: it can expand an entire bank.
        with ExitStack() as stack:
            for group in sorted({self.route[e][0] for e in experts}):
                bank = self.banks[group]
                resident = getattr(bank, "bank_resident", None)
                # Dynamic casts may fall back to a shared transfer buffer.
                # Never keep multiple pageable banks leased across other casts.
                if (callable(resident) and getattr(bank, "_full_precision_mm", True) is False
                        and not hasattr(bank, "_v")
                        and bank.weight.device == x.device):
                    stack.enter_context(resident(x))
            yield


def report_experts(model):
    from .optimization_policy import tuning_policy
    suffix="_robust" if tuning_policy()=="robust" else ""
    counts = Counter()
    for module in model.modules():
        if isinstance(module, RoutedExperts):
            for kind in module._grouped_reported:
                counts["grouped_" + kind] += 1
            for kind in module._grouped_failed:
                counts["fallback_" + kind] += 1
            for kind in module._staged_reported:
                counts["staged_" + kind] += 1
            for kind in module._reference_reported:
                counts["reference_" + kind] += 1
    banks = Counter()
    for module in model.modules():
        if isinstance(module, PackedBank):
            for bank in module.banks:
                if getattr(bank, "_qwen4_dp4a_used", False):
                    banks["dp4a"] += 1
                if getattr(bank, "_qwen4_dp4a_failed", False):
                    banks["dp4a_fallback"] += 1
                if getattr(bank, "_qwen4_decode_tables", None):
                    banks["scale_lut"] += 1
            if getattr(module, "_qwen4_reduce_checked", False):
                banks["fused_reduce"] += 1
            decision = getattr(module, "_qwen4_fused_down_decision"+suffix, None)
            if decision is not None and decision[1] is not None:
                banks["fused_w3a8_down"] += 1
            gate = getattr(module, "_qwen4_fused_gate_decision"+suffix, None)
            if gate is not None and gate[1] is not None and gate[2]>=2:
                banks["fused_w3a8_gate"] += 1
            pair_down=getattr(module,"_qwen4_fused_down_decision"+suffix+"_pair",None)
            if pair_down is not None and pair_down[1] is not None:
                banks["fused_pair_down"]+=1
            pair_gate=getattr(module,"_qwen4_fused_gate_decision"+suffix+"_pair",None)
            if pair_gate is not None and pair_gate[1] is not None and pair_gate[2]>=2:
                banks["fused_pair_gate"]+=1
            if getattr(module, "_qwen4_reduce_failed", False):
                banks["reduce_fallback"] += 1
    LOG.info("Qwen4 optimized expert dispatch (layer counts): %s", dict(counts))
    LOG.info("Qwen4 expert kernel details (bank/projection counts): %s", dict(banks))


def report_quantization(model):
    modes = Counter()
    for module in model.modules():
        fmt = getattr(module, "quant_format", None)
        if fmt:
            weight = getattr(module, "weight", None)
            mode = "full_precision" if getattr(module, "_full_precision_mm", False) else "quantized_requested"
            layout = getattr(weight, "layout_cls", None)
            supports = getattr(layout, "supports_fast_matmul", None)
            if callable(supports):
                try:
                    if not supports():
                        mode += "/no_fast_matmul"
                except Exception:
                    pass
            modes[(str(fmt), mode)] += 1
    LOG.info("Qwen4 matmul configuration (not proof of kernel dispatch): %s", dict(modes))


@contextmanager
def profile_decode_step(model, device, phase="decode"):
    """Opt-in synchronous attribution, not throughput."""
    totals = defaultdict(float)
    counts = Counter()
    handles = []
    starts = {}
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    def register(module, label):
        def before(mod, args):
            sync()
            starts[id(mod)] = perf_counter()
        def after(mod, args, output):
            sync()
            totals[label] += perf_counter() - starts.pop(id(mod))
            counts[label] += 1
        handles.append(module.register_forward_pre_hook(before))
        handles.append(module.register_forward_hook(after))
    # These are non-overlapping major layer blocks. Do not profile their
    # children as well, which would double-count time.
    layer_start = {}
    if phase == "prefill":
        for i, layer in enumerate(model.transformer.layers):
            def start_layer(mod, args, index=i):
                sync()
                layer_start[index] = perf_counter()
            def end_layer(mod, args, output, index=i):
                sync()
                LOG.info("Qwen4 prefill profile layer %d/%d: %.2fms",
                         index+1, len(model.transformer.layers),
                         (perf_counter()-layer_start.pop(index))*1000)
            handles.append(layer.register_forward_pre_hook(start_layer))
            handles.append(layer.register_forward_hook(end_layer))
    for name, module in model.named_modules():
        if name == "lm_head":
            register(module, "lm_head")
        elif name == "transformer.embed_tokens":
            register(module, "token_embedding")
        elif name.startswith("transformer.layers.") and len(name.split(".")) == 4:
            kind = name.split(".")[-1]
            register(module, kind)
    sync()
    start = perf_counter()
    try:
        yield
    finally:
        sync()
        elapsed = perf_counter() - start
        for h in handles:
            h.remove()
        LOG.info("Qwen4 synchronous %s profile (instrumented; slower than normal): total=%.1fms", phase, elapsed * 1000)
        for label, seconds in sorted(totals.items(), key=lambda p: -p[1]):
            LOG.info("Qwen4 profile: %s %.1fms calls=%d", label, seconds * 1000, counts[label])
        LOG.info("Qwen4 profile: unattributed %.1fms", max(0, elapsed - sum(totals.values())) * 1000)


class RoutedExperts(nn.Module):
    """Reference expert routing math; only the selected matrices are executed."""
    def __init__(self, gate_up, down, act, num_experts):
        super().__init__()
        self.gate_up_proj = gate_up
        self.down_proj = down
        self.act_fn = act
        self.num_experts = num_experts
        self.execution = "auto"
        self._grouped_failed = set()
        self._grouped_reported = set()
        self._staged_reported = set()
        self._reference_reported = set()

    def staged(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states)
        if hidden_states.shape[0] == 1:
            assignments = sorted(enumerate(top_k_index[0].tolist()), key=lambda p: p[1])
            experts = [expert for _, expert in assignments]
            if any(not 0 <= e < self.num_experts for e in experts):
                raise RuntimeError("Unexpected routed expert")
            first = self.gate_up_proj.staged_project([hidden_states] * len(experts), experts)
            middle = []
            for y in first:
                gate, up = y.chunk(2, dim=-1)
                middle.append(self.act_fn(gate) * up)
            values = self.down_proj.staged_project(middle, experts)
            for (slot, _), y in zip(assignments, values):
                result.add_((y * top_k_weights[0, slot]).to(result.dtype))
            return result
        token_ids = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        token_ids = token_ids[:, None].expand_as(top_k_index).reshape(-1)
        experts = top_k_index.reshape(-1)
        weights = top_k_weights.reshape(-1)
        order = experts.argsort(stable=True)
        experts, token_ids, weights = experts[order], token_ids[order], weights[order]
        unique, counts = experts.unique_consecutive(return_counts=True)
        assignments = torch.stack((unique, counts), dim=1).tolist()
        active = [e for e, _ in assignments]
        if any(not 0 <= e < self.num_experts for e in active):
            raise RuntimeError("Unexpected routed expert")
        ranges = []
        start = 0
        for _, count in assignments:
            end = start + count
            ranges.append((start, end))
            start = end
        inputs = [hidden_states.index_select(0, token_ids[a:b]) for a, b in ranges]
        first = self.gate_up_proj.staged_project(inputs, active)
        middle = []
        for y in first:
            gate, up = y.chunk(2, dim=-1)
            middle.append(self.act_fn(gate) * up)
        values = self.down_proj.staged_project(middle, active)
        for (a, b), y in zip(ranges, values):
            result.index_add_(0, token_ids[a:b], (y * weights[a:b, None]).to(result.dtype))
        return result

    def forward(self, hidden_states, top_k_index, top_k_weights):
        from .grouped_experts import use_grouped_gemm
        kind = "gemm" if use_grouped_gemm(hidden_states.shape[0]) else "gemv"
        # Small page layouts would otherwise fault every page during decode,
        # even when only a few routed experts are needed.
        page_ok = kind == "gemm" or max(len(self.gate_up_proj.banks), len(self.down_proj.banks)) <= 4
        if self.execution == "auto" and hidden_states.is_cuda and page_ok and kind not in self._grouped_failed:
            from .grouped_experts import eligible, grouped_decode
            if eligible(self.gate_up_proj, hidden_states) and eligible(self.down_proj, hidden_states):
                try:
                    out = grouped_decode(self.gate_up_proj, self.down_proj, hidden_states,
                                         top_k_index, top_k_weights, self.act_fn)
                    self._grouped_reported.add(kind)
                    return out
                except Exception as exc:
                    # Triton compilation/resource errors are not necessarily
                    # RuntimeError subclasses. Do not mask a poisoned CUDA context.
                    from .kernel_errors import fatal_cuda_error
                    if fatal_cuda_error(exc) or torch.cuda.is_current_stream_capturing():
                        raise
                    self._grouped_failed.add(kind)
                    LOG.warning("Qwen4 grouped %s unavailable; using staged native experts: %s", kind, exc)
        if hidden_states.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Grouped Qwen4 experts became ineligible during graph capture")
        if self.execution != "reference":
            self._staged_reported.add(kind)
            return self.staged(hidden_states, top_k_index, top_k_weights)
        self._reference_reported.add(kind)
        return self.reference_forward(hidden_states, top_k_index, top_k_weights)

    def reference_forward(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states)
        if hidden_states.shape[0] == 1:
            # Decode: one D2H synchronization, no argsort/unique/index_select/
            # index_add CUDA kernels. Preserve the original sorted expert order
            # and per-contribution rounding, including duplicate assignments.
            assignments = sorted(enumerate(top_k_index[0].tolist()), key=lambda p: p[1])
            experts = [e for _, e in assignments]
            if any(not 0 <= e < self.num_experts for e in experts):
                raise RuntimeError("Unexpected routed expert")
            with self.gate_up_proj.resident_groups(hidden_states, experts), \
                 self.down_proj.resident_groups(hidden_states, experts):
                for slot, expert in assignments:
                    gate, up = self.gate_up_proj.expert_linear(hidden_states, expert).chunk(2, dim=-1)
                    x = self.down_proj.expert_linear(self.act_fn(gate) * up, expert)
                    result.add_((x * top_k_weights[0, slot]).to(result.dtype))
            return result
        # Sort assignments instead of allocating a [tokens, top_k, experts] mask.
        token_ids = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        token_ids = token_ids[:, None].expand_as(top_k_index).reshape(-1)
        experts = top_k_index.reshape(-1)
        weights = top_k_weights.reshape(-1)
        order = experts.argsort(stable=True)
        experts = experts[order]
        token_ids = token_ids[order]
        weights = weights[order]
        unique, counts = experts.unique_consecutive(return_counts=True)
        assignments = torch.stack((unique, counts), dim=1).tolist()
        active = [e for e, _ in assignments]
        if any(not 0 <= e < self.num_experts for e in active):
            raise RuntimeError("Unexpected routed expert")
        start = 0
        with self.gate_up_proj.resident_groups(hidden_states, active), \
             self.down_proj.resident_groups(hidden_states, active):
            for expert, count in assignments:
                end = start + count
                ids = token_ids[start:end]
                x = hidden_states.index_select(0, ids)
                gate, up = self.gate_up_proj.expert_linear(x, expert).chunk(2, dim=-1)
                x = self.down_proj.expert_linear(self.act_fn(gate) * up, expert)
                result.index_add_(0, ids, (x * weights[start:end, None]).to(result.dtype))
                start = end
        return result


class WeightReader:
    """Strictly load each source tensor once, never materialize a dense MoE bank."""
    def __init__(self, reader, manifest, ops, dtype, bank_chunk=0):
        self.reader, self.manifest, self.ops, self.dtype = reader, manifest, ops, dtype
        self.bank_chunk = int(bank_chunk)
        self.keys = set(reader.keys())
        self.used = set()

    def tensor(self, name, shape=None):
        if name not in self.keys:
            raise ValueError(f"Missing Qwen4 weight: {name}")
        value = self.reader.get_tensor(name)
        if shape is not None and tuple(value.shape) != tuple(shape):
            raise ValueError(f"Qwen4 shape mismatch: {name}: {tuple(value.shape)} != {tuple(shape)}")
        self.used.add(name)
        return value

    def embedding(self, name):
        entry = self.manifest.get("quantized", {}).get(name)
        if entry:
            self.used.update(entry["tensors"].values())
        else:
            self.used.add(name)
        return CPUEmbeddingTable.from_checkpoint(self.reader, self.manifest, name)

    def linear(self, name, old):
        weight_name = name + ".weight"
        entry = self.manifest.get("quantized", {}).get(weight_name)
        module = self.ops.Linear(old.in_features, old.out_features, bias=old.bias is not None, device="cpu")
        if entry:
            if tuple(entry["original_shape"]) != (old.out_features, old.in_features):
                raise ValueError(f"Quantized linear shape mismatch: {name}")
            state = expert_group_state_dict(self.reader, entry)
            self.used.update(entry["tensors"].values())
        else:
            state = {"weight": self.tensor(weight_name, (old.out_features, old.in_features))}
        if old.bias is not None:
            state["bias"] = self.tensor(name + ".bias", old.bias.shape)
        module.load_state_dict(state, strict=True)
        if module.weight is None:
            raise ValueError(f"Native linear failed to load: {name}")
        return module

    def bank(self, name, shape):
        e, n, k = shape
        records = self.manifest["expert_banks"]
        entry = records.get(name) or records.get(name + ".weight")
        banks = []
        route = [None] * e

        def append_pages(indices, state):
            count = len(indices)
            step = self.bank_chunk or count
            for first in range(0, count, step):
                last = min(first + step, count)
                page = slice_expert_state(state, count, first, last)
                module = self.ops.MoEExperts(last - first, k, n, bias=False, device="cpu")
                module.load_state_dict(page, strict=True)
                if module.weight is None:
                    raise ValueError(f"Native expert page failed to load: {name}")
                group = len(banks)
                banks.append(module)
                for local, original in enumerate(indices[first:last]):
                    route[original] = (group, local)

        if entry is None:
            key = name if name in self.keys else name + ".weight"
            append_pages(list(range(e)), {"weight": self.tensor(key, shape)})
        else:
            if tuple(entry["original_shape"]) != tuple(shape):
                raise ValueError(f"Expert bank shape mismatch: {name}")
            groups = entry["groups"]
            routing_map(groups, e)  # validate complete, unique source coverage
            for group in groups:
                state = expert_group_state_dict(self.reader, group)
                self.used.update(group["tensors"].values())
                append_pages(group["expert_indices"], state)
        return PackedBank(banks, route)

    def populate(self, module, prefix, refs):
        """Replace all heavyweight reference modules before loading parameters."""
        for child_name, child in list(module.named_children()):
            key = prefix + "." + child_name if prefix else child_name
            if isinstance(child, refs.experts):
                gate_up = self.bank(key + ".gate_up_proj", tuple(child.gate_up_proj.shape))
                down = self.bank(key + ".down_proj", tuple(child.down_proj.shape))
                setattr(module, child_name, RoutedExperts(gate_up, down, child.act_fn, child.num_experts))
            elif isinstance(child, nn.Linear):
                setattr(module, child_name, self.linear(key, child))
            elif isinstance(child, refs.ngram):
                base = key + ".ngram_embedding"
                names = ordered_shard_names(self.keys, base)
                shards = ShardedCPUEmbedding([self.embedding(n) for n in names])
                expected = child.ngram_embedding
                if shards.ends[-1] != expected.num_embeddings or shards.width != expected.embedding_dim:
                    raise ValueError(f"PLE table shape mismatch: {base}")
                child.ngram_embedding = CPUEmbedding(shards, self.dtype)
                # Reference-computed deterministic buffers may be absent from HF weights.
                for buf_name, val in {
                    "layer_multipliers": refs.multipliers(child.unigram_vocab_size, child.ngram_size,
                                                          child.ple_layer_index, child.seed),
                    "ngram_heads_vocab_sizes": torch.tensor(child.head_vocab_sizes, dtype=torch.long),
                    "ngram_heads_offsets": torch.tensor(child.head_offsets, dtype=torch.long)
                }.items():
                    full = key + "." + buf_name
                    if full in self.keys:
                        saved = self.tensor(full, val.shape)
                        if not torch.equal(saved, val):
                            raise ValueError(f"PLE hashing buffer mismatch: {full}")
                    setattr(child, buf_name, val)
            elif isinstance(child, refs.rotary):
                setattr(module, child_name, refs.rotary(child.config))
            elif isinstance(child, nn.Embedding):
                table = self.embedding(key + ".weight")
                if (table.rows, table.width) != (child.num_embeddings, child.embedding_dim):
                    raise ValueError(f"Embedding shape mismatch: {key}")
                setattr(module, child_name, CPUEmbedding(table, self.dtype))
            else:
                self.populate(child, key, refs)
        # Reference direct parameters (norms, routers, DeltaNet convolution etc).
        for name, param in list(module.named_parameters(recurse=False)):
            if param.device.type == "meta":
                value = self.tensor(prefix + "." + name, param.shape)
                if value.is_floating_point():
                    # Preserve recurrent coefficients in their original precision.
                    if name not in ("A_log", "dt_bias"):
                        value = value.to(self.dtype)
                setattr(module, name, nn.Parameter(value, requires_grad=False))
        for name, buf in list(module.named_buffers(recurse=False)):
            if buf.device.type == "meta":
                value = self.tensor(prefix + "." + name, buf.shape)
                setattr(module, name, value)


def nonempty_media_inputs(inputs):
    """Report connected media, ignoring empty/disconnected optional slots.

    Stock Generate Text passes empty lists; enhanced nodes may instead pass
    dicts containing named slots whose values are None. Neither should turn
    an otherwise text-only prompt into a multimodal request.
    """
    def present(value, depth=0):
        if value is None:
            return False
        if isinstance(value, torch.Tensor):
            return value.numel() > 0
        if isinstance(value, (dict, list, tuple)) and depth < 5:
            values = value.values() if isinstance(value, dict) else value
            return any(present(item, depth + 1) for item in values)
        if isinstance(value, (str, bytes)):
            return bool(value)
        # Unknown populated objects are real inputs, not ignored media.
        return True

    return [name for name in ("image", "images", "video", "videos", "audio", "audios")
            if present(inputs.get(name))]


class Qwen4Tokenizer:
    """Use embedded official compatibility tokenizer and template; no remote code."""
    def __init__(self, reader, manifest, config_json=None):
        self.media_config = config_json
        self.media_processor = None
        self.media_path = None
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerFast
        import json
        assets = manifest["assets"]
        root = "tokenizer-compat/" if "tokenizer-compat/tokenizer.json" in assets else ""
        def asset(name):
            return read_asset(reader, root + name, manifest).decode("utf-8")
        if root + "tokenizer.json" not in assets:
            raise RuntimeError("Qwen4 checkpoint is missing the embedded tokenizer-compat/tokenizer.json")
        cfg = json.loads(asset("tokenizer_config.json")) if root + "tokenizer_config.json" in assets else {}
        options = {k: cfg[k] for k in ("bos_token", "eos_token", "pad_token", "unk_token",
                                      "additional_special_tokens") if k in cfg}
        # Tokenizers JSON already contains the exact special token IDs.
        self.backend = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(asset("tokenizer.json")), **options)
        template = asset("chat_template.jinja") if root + "chat_template.jinja" in assets else cfg.get("chat_template")
        if not isinstance(template, str) or not template:
            raise RuntimeError("Missing Qwen4 compatibility chat template")
        self.backend.chat_template = template

    def tokenize_with_weights(self, text, return_word_ids=False, **kwargs):
        active_media = nonempty_media_inputs(kwargs)
        if any(name in ("audio", "audios") for name in active_media):
            raise NotImplementedError("Qwen4 does not support native audio input")
        if active_media:
            from .media import load_processor, prepare_media
            if self.media_config is None or not self.media_config.get("vision_config"):
                raise ValueError("Qwen4 checkpoint is missing vision configuration")
            if self.media_processor is None:
                self.media_processor = load_processor(self.media_path, self.backend)
            return prepare_media(self.media_processor, self.media_config, text, kwargs, return_word_ids)
        if kwargs.get("skip_template"):
            ids = self.backend.encode(text, add_special_tokens=False)
        else:
            messages = []
            if kwargs.get("system_prompt"):
                messages.append({"role": "system", "content": kwargs["system_prompt"]})
            messages.append({"role": "user", "content": text})
            rendered = self.backend.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=bool(kwargs.get("thinking")),
                reasoning_effort="high" if kwargs.get("thinking") else "off")
            ids = self.backend.encode(rendered, add_special_tokens=False)
        if not ids:
            raise ValueError("Qwen4 prompt tokenized to zero tokens")
        return {"qwen4": [[(i, 1.0, j) if return_word_ids else (i, 1.0) for j, i in enumerate(ids)]]}

    def decode(self, ids, skip_special_tokens=True):
        return self.backend.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def state_dict(self):
        return {}


def token_ids(tokens):
    if isinstance(tokens, dict):
        tokens = tokens["qwen4"]
    if tokens and isinstance(tokens[0], list):
        if len(tokens) != 1:
            raise ValueError("Qwen4 currently accepts one prompt at a time")
        tokens = tokens[0]
    return [int(t[0] if isinstance(t, tuple) else t) for t in tokens]


def sample_token(logits, history, generator, do_sample, temperature, top_k, top_p,
                 min_p, repetition_penalty, presence_penalty):
    scores = logits.float().clone()
    if history:
        ids = torch.tensor(sorted(set(history)), device=scores.device, dtype=torch.long)
        vals = scores[ids]
        if repetition_penalty > 0 and repetition_penalty != 1:
            vals = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
        scores[ids] = vals - presence_penalty
    if not do_sample:
        return int(scores.argmax().item())
    scores /= max(float(temperature), 1e-5)
    if top_k > 0 and top_k < scores.numel():
        cutoff = scores.topk(top_k).values[-1]
        scores.masked_fill_(scores < cutoff, -torch.inf)
    if min_p > 0:
        scores.masked_fill_(scores < scores.max() + math.log(min(min_p, 1.0)), -torch.inf)
    if top_p < 1.0:
        sorted_scores, indices = scores.sort(descending=True)
        probs = sorted_scores.softmax(-1)
        mask = probs.cumsum(-1) - probs > max(0.0, top_p)
        scores[indices[mask]] = -torch.inf
    return int(torch.multinomial(scores.softmax(-1), 1, generator=generator).item())


class Qwen4TextEncoder(nn.Module):
    """ComfyUI cond_stage_model backed by the upstream text architecture."""
    def __init__(self, model, head, refs, config, dtype, stop_ids, identity, mode="full", settings=None):
        super().__init__()
        self.transformer = model
        self.lm_head = head
        self.refs = refs
        self.config = config
        self.dtypes = {dtype}
        self.dtype = dtype
        self.stop_ids = set(stop_ids)
        self.identity = identity
        self.options = {}
        self.vision_source = None
        self.mtp_source = None
        self.vram_mode = mode
        settings = settings or {}
        self.cache_mode = settings.get("cache_mode", os.environ.get("QWEN4_CACHE_MODE", "resident")).lower()
        self.expert_page_size = expert_chunk_size(mode, settings.get("expert_page_size"))
        self.profile_decode = settings.get("profile_decode", os.environ.get("QWEN4_PROFILE_DECODE") == "1")
        self.prefill_chunk_size = int(settings.get("prefill_chunk_size", 256))
        self.mtp_override = settings.get("mtp_override", "node")
        self.expert_execution = settings.get("expert_execution", "auto")
        self.ple_convolution = settings.get("ple_convolution", "auto")
        self.qsa_attention = settings.get("qsa_attention", "eager")
        self.layer_prefetch = settings.get("layer_prefetch", False)
        self.hyper_fusion = settings.get("hyper_fusion", False)
        self.ple_batch_lookup = settings.get("ple_batch_lookup", True)
        self.profile_prefill = settings.get("profile_prefill", False)
        self.decode_engine = settings.get("decode_engine", "eager")
        self.decode_graph_group_size = settings.get("decode_graph_group_size", 1)
        self.decode_qsa_graph = settings.get("decode_qsa_graph", False)
        self.decode_qsa_precision = settings.get("decode_qsa_precision", "legacy")
        self.kernel_tuning = settings.get("kernel_tuning", "legacy")
        self.decode_shared_quant = settings.get("decode_shared_quant", "auto")
        self.decode_direct = settings.get("decode_direct", True)
        self.decode_fast_sampling = settings.get("decode_fast_sampling", False)
        self.decode_fast_ple = settings.get("decode_fast_ple", False)
        self.prefill_gemm = settings.get("prefill_gemm", "baseline")
        self.prefill_row_cache = settings.get("prefill_row_cache", "normal")
        self.prefill_pipeline = settings.get("prefill_pipeline", False)
        self.prefill_shared_quant = settings.get("prefill_shared_quant", False)
        self.prefill_deltanet = settings.get("prefill_deltanet", "reference")
        self.decode_deltanet = settings.get("decode_deltanet", "reference")
        self.host_embedding_mode = settings.get("host_embedding_mode", "auto")
        if self.ple_batch_lookup:
            from .host_ple import HostPLE
            self.host_ple = HostPLE(model)
        else:
            self.host_ple = None
        if self.hyper_fusion:
            from .hyper import install_hyper
            install_hyper(model)
        for module in model.modules():
            if isinstance(module, RoutedExperts):
                module.execution = self.expert_execution
        from .ple_conv import install_ple
        install_ple(model, self.ple_convolution)
        if self.qsa_attention == "sdpa":
            config._attn_implementation = "sdpa"
        elif self.qsa_attention == "sparse":
            from .qsa import install_sparse_attention
            install_sparse_attention(model)
        if self.layer_prefetch:
            from .prefetch import install_prefetch
            install_prefetch(model.layers)
        self.disable_offload = mode != "dynamic"
        self.host_embedding_bytes = embedding_backing_bytes(model)
        self.generation_lock = threading.RLock()

    def get_dynamic_vram__units(self):
        # Native patcher stages in execution order; keep the hot readout first.
        return [self.lm_head, *self.transformer.layers, self.transformer.hyper_connection_mixer], []

    def reset_clip_options(self):
        self.options = {}

    def set_clip_options(self, options):
        self.options.update(options)

    def memory_estimation_function(self, tokens, device=None, max_new_tokens=512, speculative=False):
        # The auxiliary weights are independently managed, not double-counted.
        # Reserve activation scratch and the requested cache capacity.
        from .media import MEDIA_KEY
        length = len(token_ids(tokens)) if isinstance(tokens, dict) and tokens.get("qwen4") else 0
        cache_bytes = cache_reservation(self.config, length + int(max_new_tokens),
                                        self.dtype, speculative=speculative)
        if isinstance(tokens, dict) and MEDIA_KEY in tokens:
            return (3 << 30) + cache_bytes + (1 << 30)
        return (3 << 30) + cache_bytes

    @contextmanager
    def cache_context(self, config, capacity, device, layers, cache=None):
        cache = self.refs.cache(config=config) if cache is None else cache
        mode = self.cache_mode
        if mode == "resident":
            yield cache
            return
        if mode == "preallocated":
            from .resident_cache import preallocated_cache
            with preallocated_cache(cache, config, capacity) as managed:
                yield managed
            return
        if mode != "paged":
            raise ValueError("Qwen4 cache mode must be resident, preallocated or paged")
        ref = self.options.get("qwen4_patcher")
        patcher = ref() if ref is not None else None
        if patcher is None or not patcher.is_dynamic() or device.type != "cuda":
            raise RuntimeError("Qwen4 paged cache requires dynamic CUDA residency; "
                               "select QWEN4_CACHE_MODE=resident for full/CPU mode")
        from .paged_cache import native_paged_cache
        with native_paged_cache(cache, layers, config, capacity, self.dtype, device) as managed:
            yield managed

    @contextmanager
    def prepare_ple(self, ids, previous, cache, device, prepared=None):
        if self.host_ple is None:
            yield {"host_ms": 0., "enqueue_ms": 0., "bytes": 0, "layers_used": 0,
                   "requested": 0, "unique": 0, "cache_hits": 0, "backing_reads": 0, "io": {}, "host_wait_ms": 0.}
        else:
            with self.host_ple.prepare(ids, previous, cache, device, prepared=prepared) as stats:
                yield stats

    @torch.no_grad()
    def extract_conditioning_layers(self, tokens, layers, device, patcher, pairs=None, lora_scale=0.):
        """Text-only, chunked native prefill; no LM head, decoding or MTP."""
        import comfy.model_management as mm
        from .h3_pk import capture_layers, collect_chunk, lora_hooks
        from .sparse_ple import sparse_ple_context
        from .host_memory import io_snapshot,io_delta
        from .memory import prefill_row_cache_mode
        from .grouped_experts import prefill_gemm_mode
        from .host_ple import PrefillPipeline
        from .prefill_quant import shared_quant_context
        from .prefill_delta import prefill_delta_context
        from .media import MEDIA_KEY
        if MEDIA_KEY in tokens:
            raise ValueError("Qwen4 H3 v5 conditioning is text-only")
        ids = token_ids(tokens)
        device = torch.device(device)
        if not ids or len(ids) > self.config.max_position_embeddings:
            raise ValueError("Invalid Qwen4 conditioning context length")
        assert_execution_ready(self, device, patcher.is_dynamic())
        model = self.transformer
        if any(i < 0 or i > len(model.layers) for i in layers):
            raise ValueError("Invalid Qwen4 hidden-layer selection")
        chunk = max(1, self.prefill_chunk_size)
        collected = {i: [] for i in layers}
        captures = {}
        started = perf_counter()
        # H3 is typically a short, latency-sensitive single prefill rather
        # than a long decode session over which cold tuning is amortized.
        short=len(ids)<=512
        gemm_policy="cached" if short and self.prefill_gemm=="tuned" else self.prefill_gemm
        LOG.info("Qwen4 H3 prefill policy: tokens=%d gemm=%s shared_quant=%s delta_validation=%s resident_weights=%.2f GiB",
                 len(ids),gemm_policy,"verified_only" if short else "full",
                 "full_geometry_plus_prefix" if short else "full",patcher.loaded_size()/(1<<30))
        # Start the random-access descriptor before the lookahead worker
        # copies its ContextVars. No change to ordinary generation or to the
        # native file descriptor used for sequential weight admission.
        sparse_path=getattr(self,"_qwen4_checkpoint_path",None) if getattr(model,"_qwen4_native_store",None) is not None else None
        sparse_identity=getattr(self,"_qwen4_checkpoint_stat",None)
        with sparse_ple_context(sparse_path,sparse_identity) as sparse_stats, \
                self.cache_context(self.config, len(ids), device, model.layers) as cache, \
                prefill_row_cache_mode(self.prefill_row_cache), prefill_gemm_mode(gemm_policy), \
                PrefillPipeline(self.host_ple, ids, chunk,
                                self.prefill_pipeline and device.type == "cuda") as pipeline, \
                shared_quant_context(model, self.prefill_shared_quant, device,validate_new=not short) as quant_stats, \
                prefill_delta_context(model, self.prefill_deltanet, device,conditioning=short) as delta_stats, \
                lora_hooks(model, pairs or {}, lora_scale,device=device,dtype=self.dtype) as lora_stats, \
                capture_layers(model, layers, self.config.hidden_size, self.config.hc_count, captures):
            for start in range(0, len(ids), chunk):
                mm.throw_exception_if_processing_interrupted()
                part = ids[start:start+chunk]
                prev_len = self.host_ple.context_len if self.host_ple is not None else 0
                prev = ids[max(0, start-prev_len):start]
                x = torch.tensor([part], dtype=torch.long, device=device)
                captures.clear()
                chunk_started=perf_counter()
                with self.prepare_ple(part, prev, cache, device, prepared=pipeline.take(start)) as ple_stats:
                    forward_io_before=io_snapshot()
                    forward_started=perf_counter()
                    gpu_start=gpu_end=None
                    if device.type=="cuda":
                        gpu_start=torch.cuda.Event(enable_timing=True)
                        gpu_end=torch.cuda.Event(enable_timing=True)
                        gpu_start.record(torch.cuda.current_stream(device))
                    embedding = model.embed_tokens
                    if isinstance(embedding, CPUEmbedding):
                        selected = embedding.table.lookup(torch.tensor([part], dtype=torch.long),
                                                          device, embedding.dtype)
                        out = model(inputs_embeds=selected, ple_input_ids=x, cache=cache, use_cache=True)
                    else:
                        out = model(input_ids=x, cache=cache, use_cache=True)
                    cache = out.cache
                    if gpu_end is not None:
                        gpu_end.record(torch.cuda.current_stream(device))
                forward_submit=perf_counter()-forward_started
                if set(captures) != set(layers):
                    raise RuntimeError("Native Qwen4 prefill did not capture all requested layers")
                copy_started=perf_counter()
                packed=collect_chunk(captures,layers)
                copy_wall=perf_counter()-copy_started
                gpu_ms=gpu_start.elapsed_time(gpu_end) if gpu_end is not None else 0.
                forward_io=io_delta(forward_io_before,io_snapshot())
                for index,i in enumerate(layers):
                    collected[i].append(packed[index])
                captures.clear()
                LOG.info("Qwen4 H3 chunk %d: tokens=%d total=%.3fs forward_submit=%.3fs forward_cuda=%.1fms capture_sync=%.3fs PLE_host=%.1fms PLE_wait=%.1fms PLE_upload=%.1fms PLE_hits=%d PLE_reads=%d PLE_io=%s forward_process_io=%s resident_weights=%.2f GiB",
                         start//chunk+1,len(part),perf_counter()-chunk_started,forward_submit,gpu_ms,copy_wall,
                         ple_stats["host_ms"],ple_stats["host_wait_ms"],ple_stats["enqueue_ms"],
                         ple_stats["cache_hits"],ple_stats["backing_reads"],ple_stats["io"],forward_io,patcher.loaded_size()/(1<<30))
        LOG.info("Qwen4 H3 prefill diagnostics: delta=%s shared_quant=%s lora=%s sparse_PLE=%s",
                 dict(delta_stats),dict(quant_stats),lora_stats or {},dict(sparse_stats))
        elapsed = perf_counter() - started
        LOG.info("Qwen4 H3 conditioning prefill: %d donor tokens in %.3fs (%.2f tokens/s)",
                 len(ids), elapsed, len(ids)/max(elapsed, 1e-9))
        return {i: torch.cat(parts, dim=1) for i, parts in collected.items()}

    def encode_token_weights(self, tokens):
        raise NotImplementedError("Unpatched Qwen4 cannot produce diffusion conditioning. Connect the output of Qwen4 H3 Patch CLIP (MiniMax H3) or Plato Key — Patch CLIP (Calibrator) (Krea2/MOSS) to CLIPTextEncode; use the matching calibrated key.")

    @contextmanager
    def generation_sparse_ple(self):
        """Request-local sparse file access for native mapped text embeddings.

        The entire generate call owns the descriptor, including vision
        encoding, speculative draft/target execution, ordinary decode and
        any MTP fallback. PrefillPipeline propagates the ContextVar to its
        CPU lookahead worker. No change to sampling or cache state.
        """
        from .sparse_ple import sparse_ple_context
        store=getattr(self.transformer,"_qwen4_native_store",None)
        path=getattr(self,"_qwen4_checkpoint_path",None) if store is not None else None
        identity=getattr(self,"_qwen4_checkpoint_stat",None)
        # Do not open a descriptor for fully resident tables. The enclosing
        # CLIP generation lease prevents native eviction during this request.
        if store is not None and store.committed==store.capacity:
            path=None
        if path is None:
            yield
            return
        with sparse_ple_context(path,identity,parallel_min_spans=4) as stats:
            try:
                yield
            finally:
                LOG.info("Qwen4 generation sparse_PLE: %s",dict(stats))

    @torch.no_grad()
    def generate(self, tokens, do_sample=True, max_length=256, temperature=1., top_k=50,
                 top_p=.95, min_p=0., repetition_penalty=1., seed=None,
                 presence_penalty=0., mtp=True):
        with self.generation_sparse_ple():
            return self._generate(tokens,do_sample,max_length,temperature,top_k,
                                  top_p,min_p,repetition_penalty,seed,presence_penalty,mtp)

    def _generate(self, tokens, do_sample=True, max_length=256, temperature=1., top_k=50,
                  top_p=.95, min_p=0., repetition_penalty=1., seed=None,
                  presence_penalty=0., mtp=True):
        import comfy.model_management as mm
        generation_started = perf_counter()
        token_reporter = get_generation_reporter()
        first_token = True

        def report_generated_tokens(ids):
            nonlocal first_token
            if first_token and ids:
                first_token = False
                LOG.info("Qwen4 latency: runtime_to_first_token=%.3fs",
                         perf_counter()-generation_started)
            token_reporter(ids)

        device = torch.device(self.options["execution_device"])
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        patcher_ref = self.options.get("qwen4_patcher")
        patcher = patcher_ref() if patcher_ref is not None else None
        if patcher is None:
            raise RuntimeError("Qwen4 requires its ComfyUI-managed CLIP patcher")
        dynamic = patcher.is_dynamic()
        assert_execution_ready(self, device, dynamic)
        report_quantization(self)
        LOG.info("Qwen4 execution: experts=%s PLE=%s QSA=%s prefetch=%s hyper_fusion=%s",
                 self.expert_execution, self.ple_convolution, self.qsa_attention,
                 self.layer_prefetch, self.hyper_fusion)
        ids = token_ids(tokens)
        state = self.options.get("model_state")
        # Fail closed on continuation: concatenating complete chat templates is incorrect.
        prior = []
        if state is not None and state.metadata:
            raise NotImplementedError("Qwen4 ModelState continuation is not implemented; use a complete prompt")
        history = prior + ids
        if len(history) + max_length > self.config.max_position_embeddings:
            raise ValueError("Requested context exceeds Qwen4 maximum position embeddings")
        cache = self.refs.cache(config=self.config)
        gen = torch.Generator(device=device)
        if seed is None:
            gen.seed()
        else:
            gen.manual_seed(int(seed))
        from .media import MEDIA_KEY
        media = tokens.get(MEDIA_KEY) if isinstance(tokens, dict) else None
        embeds = pos = delta = None
        def clock():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return perf_counter()
        started = clock()
        scratch = self.memory_estimation_function(tokens, device, max_length,
                                                   speculative=mtp not in (False, None, "off")
                                                   and self.mtp_source is not None)
        LOG.info("Qwen4 generation: prompt_tokens=%d max_new_tokens=%d media=%s device=%s residency=%s scratch=%.2f GiB cache=%s expert_page=%s prefill_chunk=%d mtp=%s profile=%s",
                 len(history), max_length, media is not None, device,
                 "dynamic" if dynamic else "full", scratch / (1 << 30),
                 self.cache_mode, self.expert_page_size or "whole", self.prefill_chunk_size,
                 mtp, self.profile_decode)
        # Encode media before admitting the draft. The vision patcher is no
        # longer active during speculative decoding and can be reclaimed by
        # native joint text/draft admission. On draft-admission failure reuse
        # these exact embeddings in ordinary prefill, never re-encode media.
        media_prefill=None
        if media is not None:
            if self.vision_source is None:
                raise ValueError("Qwen4 vision source unavailable")
            all_ids = torch.tensor([history], dtype=torch.long, device=device)
            embeds, pos, delta = self.vision_source.encode(
                self.transformer, all_ids, media, device, patcher, scratch)
            # Dynamic vision was jointly admitted with the text patcher.
            # Do not detach/restage the already managed model a second time.
            # Full mode retains the sequential vision offload policy.
            if not dynamic:
                load_managed([patcher], scratch)
            LOG.info("Qwen4 vision encoding: %.3fs",clock()-started)
            if dynamic:
                self.vision_source.release_for_decode(patcher,scratch,
                    mtp=mtp not in (False,None,"off") and self.mtp_source is not None)
            if (mtp not in (False,None,"off") and self.mtp_source is not None
                    and max_length>=2 and not (self.profile_decode or self.profile_prefill)):
                from .media import MediaMTPPrefill
                try:
                    media_prefill=MediaMTPPrefill(embeds,pos,delta,len(history))
                except ValueError as exc:
                    # Only the new draft position contract was rejected.
                    # No target cache has advanced and ordinary vision
                    # generation can still use the original encoder output.
                    LOG.warning("Qwen4 multimodal MTP unavailable (%s); ordinary decoding",exc)
                    mtp="off"
        if mtp not in (False, None, "off"):
            mode = "auto" if mtp is True else str(mtp)
            from .block_speculation import BLOCK_MODES
            if media_prefill is not None and mode in BLOCK_MODES:
                LOG.info("Qwen4 MTP: multimodal block verification unsupported; using pair PLE staging")
                mode="2_graph_ple_stage"
            if self.profile_decode or self.profile_prefill:
                LOG.info("Qwen4 MTP: disabled for single-token decode profiling")
            elif max_length < 2 or self.mtp_source is None:
                LOG.info("Qwen4 MTP: head unavailable or request too short; ordinary decoding")
            elif mode=="auto" and self.decode_engine=="graph":
                # Existing auto calibration measures eager, not compiled decode.
                # Until graph-aware speculation beats that baseline, do not
                # silently replace a faster ordinary graph with eager MTP.
                LOG.info("Qwen4 MTP auto: retaining ordinary graph decode; speculative graph speedup not validated")
            elif mode not in ("auto", "2", "2_fla", "2_gemm", "2_fla_gemm",
                              "2_graph_recurrent","2_graph_static","2_graph_indexed","2_graph_full","2_graph_fused",
                              "2_graph_prefill","2_graph_pair_kernel","2_graph_direct","2_graph_combined",
                              "2_graph_fused_direct","2_graph_reuse","2_graph_dense","2_graph_head","2_graph_next",
                              "2_graph_guarded","2_graph_guarded_next","2_graph_hotpath","2_graph_hotpath_next",
                              "2_graph_draft_full","2_graph_draft_deferred",
                              "2_graph_reuse_down","2_graph_tensorcore","2_graph_rollback","2_graph_ple_stage","2_graph_cycle_combined",
                              "2_graph_ple_deferred","2_graph_ple_deferred_hot","2_graph_ple_deferred_bundle",
                              "block4","block8","block16","block32","lookup16","lookup32"):
                LOG.info("Qwen4 MTP: unsupported mode %s; ordinary decoding",mode)
            else:
                from .mtp import run_mtp
                from .block_speculation import BLOCK_MODES
                if mode in BLOCK_MODES:
                    width=int(mode.removeprefix("block").removeprefix("lookup"))
                    linear=list(self.config.layer_types).count("linear_attention")
                    head=int(self.config.head_dim)
                    kv=int(self.config.num_key_value_heads)
                    kh=int(getattr(self.config,"linear_key_head_dim",head))
                    vh=int(getattr(self.config,"linear_value_head_dim",head))
                    nv=int(getattr(self.config,"linear_num_value_heads",kv))
                    extra=int(1.25*max(0,width-2)*linear*nv*kh*vh*4)
                    scratch+=extra
                    LOG.info("Qwen4 block history reserve: %.2f GiB width=%d",extra/(1<<30),width)
                with ExitStack() as auxiliary:
                    draft = None
                    try:
                        if not callable(getattr(cache, "activate_past_recording", None)):
                            raise RuntimeError("Transformers cache lacks speculative rollback")
                        candidate = self.mtp_source.build(device, dynamic=dynamic,
                                                          page_size=self.expert_page_size,
                                                          execution=self.expert_execution,
                                                          attention=self.qsa_attention,
                                                          layer_prefetch=self.layer_prefetch,
                                                          hyper_fusion=self.hyper_fusion)
                        draft = auxiliary.enter_context(managed_auxiliary(candidate, patcher, scratch,
                                                                           joint=True))
                    except (ImportError, RuntimeError, ValueError, KeyError, AttributeError) as exc:
                        LOG.warning("Qwen4 MTP unavailable (%s); ordinary decoding", exc)
                        auxiliary.close()
                        # Auxiliary admission may have evicted the text model.
                        load_managed([patcher], scratch)
                    if draft is not None:
                        LOG.info("Qwen4 MTP: enabled mode=%s",mode)
                        plain_greedy=(not do_sample and
                                      (repetition_penalty<=0 or repetition_penalty==1) and presence_penalty==0)
                        from .block_speculation import BLOCK_MODES
                        if mode in BLOCK_MODES and (not plain_greedy or device.type!="cuda" or self.cache_mode=="paged"):
                            LOG.warning("Qwen4 block speculation requires plain greedy CUDA and resident cache; using guarded pair MTP")
                            mode="2_graph_guarded_next"
                        fast_mtp_sampling=mode in ("2_graph_hotpath","2_graph_hotpath_next","2_graph_ple_deferred_hot",*BLOCK_MODES) and self.decode_fast_sampling and plain_greedy
                        LOG.info("Qwen4 MTP greedy fast sampling: %s",fast_mtp_sampling)
                        def sample(scores, seen):
                            if fast_mtp_sampling:
                                return int(scores.argmax().item())
                            return sample_token(scores, seen, gen, do_sample, temperature, top_k,
                                                top_p, min_p, repetition_penalty, presence_penalty)
                        generated = run_mtp(self, draft, history, max_length, device, sample,
                                            report_generated_tokens, mm.throw_exception_if_processing_interrupted,
                                            adaptive=mode == "auto",
                                            pair_fla=mode in ("2_fla","2_fla_gemm") or mode.startswith("2_graph_"),
                                            pair_gemm=mode in ("2_gemm","2_fla_gemm"),
                                            graph_variant=mode.removeprefix("2_graph_") if mode.startswith("2_graph_") else mode if mode in BLOCK_MODES else None,
                                            dynamic=dynamic,
                                            greedy_plain=(not do_sample and
                                                (repetition_penalty<=0 or repetition_penalty==1)
                                                and presence_penalty==0),media_prefill=media_prefill)
                        if state is not None:
                            state.metadata["qwen4_checkpoint"] = self.identity
                            state.metadata["qwen4_ids"] = history + generated
                        return generated
        from .decode_compiler import DecodeCompiler
        with self.cache_context(self.config, len(history) + max_length, device,
                                self.transformer.layers, cache=cache) as cache, \
                DecodeCompiler(self, device, dynamic) as compiler, ExitStack() as decode_optimizations:
            prefill_started = clock()
            # Keep prefill memory bounded; upstream cache maintains recurrent/PLE/QSA state.
            chunk_size = self.prefill_chunk_size
            from .memory import prefill_row_cache_mode
            from .grouped_experts import prefill_gemm_mode
            from .host_ple import PrefillPipeline
            from .prefill_quant import shared_quant_context
            from .prefill_delta import prefill_delta_context
            # Demand-driven mapped rows use the same locked, CPU-only
            # lookahead. Overlap their reads with the preceding GPU chunk.
            use_pipeline = (self.prefill_pipeline and device.type=="cuda"
                            and not self.profile_prefill)
            prefill_wait_ms=0.
            prefill_reads=prefill_hits=0
            LOG.info("Qwen4 prefill policy: gemm=%s row_cache=%s pipeline=%s",
                     self.prefill_gemm,self.prefill_row_cache,use_pipeline)
            with prefill_row_cache_mode(self.prefill_row_cache), prefill_gemm_mode(self.prefill_gemm), \
                    PrefillPipeline(self.host_ple,history,chunk_size,use_pipeline) as pipeline, \
                    shared_quant_context(self.transformer,self.prefill_shared_quant,device), \
                    prefill_delta_context(self.transformer,self.prefill_deltanet,device):
                for start in range(0, len(history), chunk_size):
                    mm.throw_exception_if_processing_interrupted()
                    ids_chunk = history[start:start+chunk_size]
                    context_len = self.host_ple.context_len if self.host_ple is not None else 0
                    previous = history[max(0,start-context_len):start]
                    x = torch.tensor([ids_chunk], dtype=torch.long, device=device)
                    chunk_start = clock()
                    LOG.info("Qwen4 prefill chunk %d/%d: %d tokens; resident weights %.2f GiB",
                             start // chunk_size + 1, math.ceil(len(history)/chunk_size),
                             len(ids_chunk), patcher.loaded_size() / (1 << 30))
                    prepared=pipeline.take(start)
                    with self.prepare_ple(ids_chunk, previous, cache, device, prepared=prepared) as stats, ExitStack() as diagnostics:
                        if self.profile_prefill and start == 0:
                            diagnostics.enter_context(profile_decode_step(self, device, phase="prefill"))
                        elif self.profile_prefill and start == chunk_size:
                            from .decode_trace import trace_decode_step
                            diagnostics.enter_context(trace_decode_step(device,phase="prefill"))
                        if embeds is None:
                            embedding=self.transformer.embed_tokens
                            if isinstance(embedding,CPUEmbedding):
                                # Prompt IDs are already on the host.
                                selected=embedding.table.lookup(
                                    torch.tensor([ids_chunk],dtype=torch.long,device="cpu"),
                                    device,embedding.dtype)
                                out=self.transformer(inputs_embeds=selected,ple_input_ids=x,
                                                     cache=cache,use_cache=True)
                            else:
                                out = self.transformer(input_ids=x, cache=cache, use_cache=True)
                        else:
                            out = self.transformer(inputs_embeds=embeds[:, start:start+chunk_size].to(device),
                                                   ple_input_ids=x, position_ids=pos[:, :, start:start+chunk_size],
                                                   cache=cache, use_cache=True)
                        cache = out.cache
                    LOG.info("Qwen4 prefill chunk complete: %.3fs; PLE host %.1fms enqueue %.1fms selected %.2f MiB layers=%d; resident weights %.2f GiB",
                             clock()-chunk_start, stats["host_ms"], stats["enqueue_ms"],
                             stats["bytes"]/(1<<20), stats["layers_used"], patcher.loaded_size()/(1<<30))
                    LOG.info("Qwen4 PLE lookup: backing=%s requested=%d unique=%d cache_hits=%d backing_reads=%d process_io_delta=%s host_wait=%.2fms",
                             self.host_embedding_mode, stats["requested"], stats["unique"],
                             stats["cache_hits"], stats["backing_reads"], stats["io"],stats["host_wait_ms"])
                    prefill_wait_ms+=stats["host_wait_ms"]
                    prefill_reads+=stats["backing_reads"]
                    prefill_hits+=stats["cache_hits"]
            LOG.info("Qwen4 prefill rows: hits=%d backing_reads=%d exposed_host_wait_ms=%.2f",
                     prefill_hits,prefill_reads,prefill_wait_ms)
            del embeds, pos, media_prefill
            logits = self.lm_head(out.last_hidden_state[:, -1, :])[0]
            decode_started = clock()
            prefill_seconds = decode_started - prefill_started
            report_experts(self)
            log_cache_storage("prefill", cache)
            LOG.info("Qwen4 prefill: %d tokens in %.3fs (%.2f tokens/s)",
                     len(history), prefill_seconds, len(history) / max(prefill_seconds, 1e-9))
            decode_optimizations.enter_context(prefill_delta_context(
                self.transformer,self.decode_deltanet,device,recurrent_step=True))
            compiler.prepare_qsa(cache,len(history)+max_length)
            from .decode_sampling import DecodeSampler
            sampler = DecodeSampler(logits, history, gen, do_sample, temperature, top_k,
                                    top_p, min_p, repetition_penalty, presence_penalty,
                                    fast=self.decode_fast_sampling)
            decode_ids = torch.empty((1,1), device=device, dtype=torch.long)
            decode_positions = torch.empty((3,1,1), device=device, dtype=torch.long)
            decode_delta = None if delta is None else delta.to(device)
            generated = []
            ple_decode_ms = 0.
            ple_decode_steps = 0
            ple_decode_hits = ple_decode_reads = 0
            from .benchmark_clocks import begin_window,end_window
            steady_started = None
            steady_tokens = 0
            # Automatically obtain one actual GPU activity trace after graph
            # warmup, once per runtime. The earlier phase intervals alone
            # cannot distinguish idle gaps from expensive kernels.
            auto_trace = (
                device.type=="cuda" and max_length>=128 and not self.profile_decode
                and not getattr(self,"_qwen4_auto_trace_done",False)
                and os.environ.get("QWEN4_AUTO_DECODE_TRACE","auto").lower()
                    not in ("0","off","false"))
            trace_token = 80 if auto_trace else min(64,max(1,max_length-1))
            # Exclude the trace and its synchronization from the steady-rate
            # window. A later ordinary request uses the usual 16-token cutoff.
            steady_cutoff = 96 if auto_trace else 16
            from .decode_timing import DecodeTiming
            timing = DecodeTiming(device,enabled=not self.profile_decode)
            for _ in range(max_length):
                meter = timing.begin(len(generated)+1)
                tracing = (self.profile_decode or auto_trace) and len(generated)+1==trace_token
                if tracing:
                    if auto_trace:
                        self._qwen4_auto_trace_done=True
                        LOG.info("Qwen4 automatic steady CUDA trace: token=%d; steady throughput excludes first %d tokens",
                                 trace_token,steady_cutoff)
                    from .decode_trace import trace_decode_step
                    trace = trace_decode_step(device,phase="steady_decode_full_token")
                    phase = torch.profiler.record_function
                else:
                    trace = nullcontext()
                    phase = lambda _name: nullcontext()
                with trace:
                    mm.throw_exception_if_processing_interrupted()
                    with phase("qwen4.sample"):
                        nxt = sampler.sample(logits)
                    if meter is not None:
                        meter.mark()
                    if nxt in self.stop_ids:
                        break
                    generated.append(nxt)
                    sampler.append(nxt)
                    report_generated_tokens(generated)
                    if len(generated) == steady_cutoff:
                        mark=begin_window("steady_decode",device)
                        steady_started = audit_seconds(mark) if mark is not None else perf_counter()
                        steady_epoch = mark["realtime_ns"]/1e9 if mark is not None else epoch_time()
                        steady_tokens = len(generated)
                    if len(generated) % 32 == 0:
                        elapsed = perf_counter() - decode_started
                        LOG.info("Qwen4 decode: %d tokens, %.2f tokens/s; PLE host %.2fms/forward hits=%d backing_reads=%d",
                                 len(generated), len(generated) / max(elapsed, 1e-9),
                                 ple_decode_ms/max(1,ple_decode_steps), ple_decode_hits, ple_decode_reads)
                    if len(generated) >= max_length:
                        break
                    decode_ids.fill_(nxt)
                    decode_positions.fill_(len(history) + len(generated) - 1)
                    if decode_delta is not None:
                        decode_positions.add_(decode_delta)
                    decode_position = decode_positions
                    # One diagnostic token only, outside the regular steady-state
                    # path. Never synchronize per layer unless explicitly requested.
                    context_len = self.host_ple.context_len if self.host_ple is not None else 0
                    context = (history[-context_len:] + generated[-context_len-1:-1])[-context_len:] if context_len else []
                    with phase("qwen4.forward_including_ple"), self.prepare_ple([nxt], context, cache, device) as stats, ExitStack() as diagnostics:
                        if self.profile_decode and len(generated) == 8 and not compiler.enabled and trace_token!=8:
                            diagnostics.enter_context(profile_decode_step(self, device))
                        # Token is already known on CPU; do not synchronize a
                        # GPU index back to the host for the CPU-resident table.
                        embedding = self.transformer.embed_tokens
                        input_embeds = (embedding.table.lookup(
                            torch.tensor([[nxt]],dtype=torch.long,device="cpu"),device,embedding.dtype)
                            if isinstance(embedding,CPUEmbedding) else None)
                        if meter is not None:
                            meter.mark()
                        with phase("qwen4.decoder"), compiler.step(len(generated)):
                            hidden = compiler.direct_forward(decode_ids, decode_position, cache, input_embeds)
                            if hidden is None:
                                with compiler.probe_direct(decode_ids, decode_position, cache, input_embeds):
                                    if input_embeds is None:
                                        out = self.transformer(input_ids=decode_ids,
                                                               position_ids=decode_position, cache=cache, use_cache=True)
                                    else:
                                        out = self.transformer(inputs_embeds=input_embeds,ple_input_ids=decode_ids,
                                                               position_ids=decode_position,cache=cache,use_cache=True)
                                cache = out.cache
                                hidden = out.last_hidden_state
                        if meter is not None:
                            meter.mark()
                        with phase("qwen4.lm_head"):
                            logits = self.lm_head(hidden[:, -1, :])[0]
                        if meter is not None:
                            meter.mark()
                            timing.finish(meter)
                    ple_decode_ms += stats["host_ms"]
                    ple_decode_steps += 1
                    ple_decode_hits += stats["cache_hits"]
                    ple_decode_reads += stats["backing_reads"]
            mark=end_window("steady_decode",len(generated)-steady_tokens) if steady_started is not None else None
            finished = audit_seconds(mark) if mark is not None else clock()
            finished_epoch = mark["realtime_ns"]/1e9 if mark is not None else epoch_time()
            timing.report()
            from .optimization_policy import tuning_policy, shared_decode_mode
            shared_groups = 0 if shared_decode_mode()=="native" else sum(
                sum(v is True and key[-1]==tuning_policy() and key[-2]==shared_decode_mode()
                    for key,v in getattr(mod,"_qwen4_shared_decode_checks",{}).items())
                for mod in self.transformer.modules())
            LOG.info("Qwen4 shared decode INT8: verified_groups=%d",shared_groups)
            report_experts(self)
            log_cache_storage("final", cache)
            elapsed = finished - decode_started
            if steady_started is not None and len(generated)>steady_tokens:
                LOG.info("Qwen4 steady window: start=%.6f end=%.6f",steady_epoch,finished_epoch)
                LOG.info("Qwen4 steady decode: %d tokens in %.3fs (%.2f tokens/s; excludes first %d tokens)",
                         len(generated)-steady_tokens,finished-steady_started,
                         (len(generated)-steady_tokens)/max(finished-steady_started,1e-9),
                         steady_tokens)
            LOG.info("Qwen4 decode complete: %d tokens in %.3fs (%.2f tokens/s); inference total %.3fs",
                     len(generated), elapsed, len(generated) / max(elapsed, 1e-9), finished - started)
            if state is not None:
                state.metadata["qwen4_checkpoint"] = self.identity
                state.metadata["qwen4_ids"] = history + generated
            return generated


# Compatibility alias for older imports; viewer sees the actual class name.
TextRuntime = Qwen4TextEncoder


def rebuild_text_patcher(path, arguments, disable_dynamic=False):
    return build_clip(path, arguments, force_full=disable_dynamic).patcher


def build_clip(path, arguments, force_full=False):
    build_started = perf_counter()
    import json
    import os
    import comfy.sd
    import comfy.ops
    import comfy.model_management as mm
    from .checkpoint_reader import checkpoint_reader
    refs = reference_classes()
    options = dict(arguments.get("model_options") or {})
    load_device = torch.device(options.get("load_device", mm.text_encoder_device()))
    offload_device = torch.device(options.get("offload_device", mm.text_encoder_offload_device()))
    dtype = torch.bfloat16
    ops = comfy.ops.mixed_precision_ops(compute_dtype=dtype)
    if not hasattr(ops, "MoEExperts"):
        raise RuntimeError("Installed ComfyUI lacks native mixed-precision MoEExperts support")
    from .loader_settings import resolve_settings
    requested = options.pop("qwen4_vram_mode", None)
    explicit = options.pop("qwen4_settings", None)
    if explicit is not None:
        requested = explicit["vram_mode"]
    forced = force_full or arguments.get("disable_dynamic")
    mode = select_mode(load_device, ops, "full" if forced else requested)
    settings = resolve_settings(explicit, mode, forced=forced)
    stock_profile=explicit is None and mode=="dynamic" and bool(settings)
    if stock_profile:
        LOG.info("Qwen4 stock CLIPLoader: fast_pair_ple profile; lazy mapped host PLE, preallocated cache, fused prefill, graph decode; automatic MTP selects 2_graph_ple_stage on supported CUDA allocators")
    page_size = expert_chunk_size(mode, settings.get("expert_page_size"))
    with checkpoint_reader(path,dynamic=mode=="dynamic") as reader:
        manifest = read_manifest(reader)
        if manifest["format"] not in ("qwen4-comfy-w3a8-v2", TILED_FORMAT):
            raise ValueError("Qwen4 native loading requires v2 or tiled v3 converted expert-bank layout")
        config_json = json.loads(reader.metadata()[CONFIG_META])
        config = refs.config.from_dict(config_json["text_config"])
        config._attn_implementation = "eager"
        tokenizer = Qwen4Tokenizer(reader, manifest, config_json)
        tokenizer.media_path = path
        # Instantiate only shape placeholders, never allocate full BF16 weights.
        with torch.device("meta"):
            model = refs.model(config)
            head_shape = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        weights = WeightReader(reader, manifest, ops, dtype, bank_chunk=page_size)
        prefix = next((p for p in ("model.language_model", "language_model")
                       if p + ".embed_tokens.weight" in weights.keys), None)
        if prefix is None:
            raise ValueError("Missing Qwen4 language-model prefix")
        weights.populate(model, prefix, refs)
        head_name = next((p for p in ("lm_head", "model.lm_head", prefix + ".lm_head")
                          if p + ".weight" in weights.keys), None)
        if head_name is None:
            raise ValueError("Separate Qwen4 output head not found; tied heads are not implemented")
        head = weights.linear(head_name, head_shape)
        remaining = [name for name in weights.keys - weights.used if name.startswith(prefix + ".")
                     and ".mtp." not in name]
        if remaining:
            raise ValueError(f"Unexpected unconsumed Qwen4 text tensors: {sorted(remaining)[:12]}")
        if any(t.device.type == "meta" for t in list(model.parameters()) + list(model.buffers())):
            raise RuntimeError("Qwen4 reference model contains uninitialized meta tensors")
        eos = config.eos_token_id
        stop_ids = [eos] if isinstance(eos, int) else list(eos or [])
        if "generation_config.json" in manifest["assets"]:
            gc = json.loads(read_asset(reader, "generation_config.json", manifest))
            e = gc.get("eos_token_id", [])
            stop_ids.extend([e] if isinstance(e, int) else e or [])
        st = os.stat(path)
        identity = f"{os.path.realpath(path)}:{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}"
        if mode == "dynamic":
            adapt_text_direct_modules(model)
        from .host_memory import configure_host_embeddings, request_native_host_ram
        plan = manifest.get("memory_plan", {})
        # Account for future native pin/weight backing, the largest auxiliary
        # model and other process/OS allocations, before copying host tables.
        reserve = (int(plan.get("text_weights_bytes", 16 << 30))
                   + max(int(plan.get("mtp_bytes", 0)), int(plan.get("vision_bytes", 0)))
                   + (6 << 30))
        host_requested=settings.get("host_embedding_mode","auto")
        native_store=None
        if mode=="dynamic" and host_requested!="mapped":
            from .native_host import create_native_store
            native_store=create_native_store(model)
        if native_store is not None:
            # Defer admission until the actual native patcher has reclaimed
            # GPU/host capacity. No all-or-nothing copy at checkpoint load.
            host_mode="native_mapped"
        else:
            if mode=="dynamic" and host_requested!="mapped":
                LOG.info("Qwen4 native PLE storage unavailable; using compatible legacy backing")
            host_mode = configure_host_embeddings(
                model, "mapped" if host_requested=="lazy" else host_requested, reserve,
                interrupt=mm.throw_exception_if_processing_interrupted, identity=identity,
                reclaim=request_native_host_ram)
        runtime = Qwen4TextEncoder(model.eval(), head, refs, config, dtype, stop_ids, identity,
                                   mode=mode, settings=settings).eval()
        runtime._qwen4_stock_profile=stock_profile
        from .sparse_ple import file_identity
        runtime._qwen4_checkpoint_path=os.path.realpath(path)
        runtime._qwen4_checkpoint_stat=file_identity(st)
        runtime.host_embedding_mode = host_mode
        runtime.host_embedding_requested = settings.get("host_embedding_mode", "auto")
        runtime.host_embedding_reserve = reserve
        if getattr(config, "num_mtp_layers", None) and any(k.startswith("mtp.") for k in weights.keys):
            from .mtp import MTPSource
            runtime.mtp_source = MTPSource(path, config, refs, dtype)
        if config_json.get("vision_config"):
            from .media import VisionSource
            runtime.vision_source = VisionSource(path, config_json, dtype)

    from .residency import prompt_lease,release_request_scratch
    class Qwen4CLIP(comfy.sd.CLIP):
        def clone(self, disable_dynamic=False):
            base = super().clone(disable_dynamic=disable_dynamic)
            result = Qwen4CLIP(no_init=True)
            result.__dict__.update(base.__dict__)
            # Core can rebuild a separate non-dynamic model for a delegated clone.
            result.cond_stage_model = result.patcher.model
            if hasattr(self, "_qwen4_execution_options"):
                result._qwen4_execution_options = dict(self._qwen4_execution_options)
            attach_host_accounting(result.patcher)
            if hasattr(self, "_qwen4_h3_adapter"):
                result._qwen4_h3_adapter = self._qwen4_h3_adapter
            if hasattr(self, "_qwen4_pk_adapter"):
                result._qwen4_pk_adapter = self._qwen4_pk_adapter
                result._pk_calibrator_patched = True
            return result

        def pk_source_info(self):
            """Public text-only feature protocol for PK calibrators."""
            runtime=self.cond_stage_model
            return {"contract":"qwen4_hc_mean_final_mixer_v1",
                    "num_layers":len(runtime.transformer.layers),
                    "hidden_size":runtime.config.hidden_size,
                    "checkpoint_path":getattr(runtime,"_qwen4_checkpoint_path",None),
                    "layer_norm":False}

        @contextmanager
        def pk_hidden_state_session(self, tokens):
            """Keep native CLIP admitted over many single-prompt extractions.

            Each call uses a fresh sequence cache. No H3 LoRA, projection,
            LM head, vision or MTP participates. Caller supplies raw IDs.
            """
            if getattr(self,"_qwen4_h3_adapter",None) is not None:
                raise ValueError("PK calibration requires the original unpatched Qwen4 CLIP")
            runtime=self.cond_stage_model
            from .loader_settings import scoped_execution_options
            store=getattr(runtime.transformer,"_qwen4_native_store",None)
            with runtime.generation_lock, prompt_lease(self.patcher), (store.use() if store is not None else nullcontext()), scoped_execution_options(
                    runtime,getattr(self,"_qwen4_execution_options",{}),dynamic=self.patcher.is_dynamic()):
                runtime.reset_clip_options()
                self._qwen4_max_length=0
                try:
                    self.load_model(tokens)
                    device=self.patcher.load_device
                    depth=len(runtime.transformer.layers)
                    def extract(prompt_tokens,layers):
                        if layers=="last":
                            layers=[depth]
                        elif isinstance(layers,int):
                            layers=[layers]
                        layers=[i if i>=0 else depth+1+i for i in layers]
                        if not layers or len(set(layers))!=len(layers) or any(i<0 or i>depth for i in layers):
                            raise ValueError("Invalid Qwen4 PK tap indices")
                        if len(token_ids(prompt_tokens))>len(token_ids(tokens)):
                            raise ValueError("PK prompt exceeds admitted session length")
                        states=runtime.extract_conditioning_layers(prompt_tokens,layers,device,self.patcher)
                        return torch.stack([states[i] for i in layers],dim=1)
                    with mm.cuda_device_context(device):
                        yield extract
                finally:
                    self.__dict__.pop("_qwen4_max_length",None)
                    runtime.reset_clip_options()

        def pk_hidden_states(self,tokens,layers="last"):
            with self.pk_hidden_state_session(tokens) as extract:
                return extract(tokens,layers)

        def with_h3_adapter(self, adapter):
            if getattr(self,"_qwen4_pk_adapter",None) is not None or getattr(self,"_qwen4_h3_adapter",None) is not None:
                raise ValueError("Attach exactly one diffusion conditioning adapter to an unpatched Qwen4 CLIP")
            result = self.clone()
            result._qwen4_h3_adapter = adapter
            return result

        def with_pk_conditioning_adapter(self, adapter):
            """Register a per-CLIP adapter, preserved by native clones.

            This is deliberately not stored on the shared cond_stage_model:
            unpatched API/generation clones must remain independent.
            """
            if getattr(self,"_qwen4_pk_adapter",None) is not None or getattr(self,"_qwen4_h3_adapter",None) is not None:
                raise ValueError("Attach exactly one diffusion conditioning adapter to an unpatched Qwen4 CLIP")
            if not callable(getattr(adapter,"tokenize",None)) or not callable(getattr(adapter,"encode",None)):
                raise TypeError("Invalid Qwen4 PK conditioning adapter")
            result=self.clone()
            result._qwen4_pk_adapter=adapter
            result._pk_calibrator_patched=True
            return result

        def pk_raw_tokenize(self,text,**kwargs):
            kwargs["skip_template"]=True
            return super().tokenize(text,**kwargs)

        def tokenize(self, text, return_word_ids=False, **kwargs):
            pk=getattr(self,"_qwen4_pk_adapter",None)
            if pk is not None:
                return pk.tokenize(self,text,return_word_ids=return_word_ids,**kwargs)
            if getattr(self, "_qwen4_h3_adapter", None) is None:
                return super().tokenize(text, return_word_ids=return_word_ids, **kwargs)
            from .h3_pk import tokenize
            # v5 is a text-only adapter. H3's own VAE handles reference images,
            # as in the published text-only workflow.
            return tokenize(text, self.tokenizer.backend)

        def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
            pk=getattr(self,"_qwen4_pk_adapter",None)
            if pk is not None:
                if self.patcher.forced_hooks is not None and self.use_clip_schedule:
                    raise NotImplementedError("Scheduled CLIP hooks are not supported by native Qwen4 PK conditioning")
                cond,pooled,extra=pk.encode(self,tokens)
                if return_dict:
                    result={"cond":cond,"pooled_output":pooled,**extra}
                    self.add_hooks_to_dict(result)
                    return result
                return (cond,pooled) if return_pooled else cond
            adapter = getattr(self, "_qwen4_h3_adapter", None)
            if adapter is None:
                return super().encode_from_tokens(tokens, return_pooled=return_pooled,
                                                  return_dict=return_dict)
            from .loader_settings import scoped_execution_options
            runtime = self.cond_stage_model
            store = getattr(runtime.transformer, "_qwen4_native_store", None)
            with runtime.generation_lock, prompt_lease(self.patcher), (store.use() if store is not None else nullcontext()), scoped_execution_options(
                    runtime, getattr(self, "_qwen4_execution_options", {}),
                    dynamic=self.patcher.is_dynamic()):
                runtime.reset_clip_options()
                self._qwen4_max_length = 0
                try:
                    self.load_model(tokens)
                    device = self.patcher.load_device
                    with mm.cuda_device_context(device):
                        cond, pooled, extra = adapter.conditioning(runtime, tokens, device, self.patcher)
                    if return_dict:
                        result = {"cond": cond, "pooled_output": pooled, **extra}
                        self.add_hooks_to_dict(result)
                        return result
                    return (cond, pooled) if return_pooled else cond
                finally:
                    self.__dict__.pop("_qwen4_max_length", None)
                    runtime.reset_clip_options()

        def encode_from_tokens_scheduled(self, tokens, *args, **kwargs):
            if (getattr(self,"_qwen4_h3_adapter",None) is not None or getattr(self,"_qwen4_pk_adapter",None) is not None) and self.patcher.forced_hooks is not None and self.use_clip_schedule:
                raise NotImplementedError("Scheduled CLIP hooks are not supported by Qwen4 PK conditioning")
            return super().encode_from_tokens_scheduled(tokens, *args, **kwargs)

        def generate(self, tokens, *args, **kwargs):
            if getattr(self, "_qwen4_h3_adapter", None) is not None or getattr(self,"_qwen4_pk_adapter",None) is not None:
                raise ValueError("Use the original unpatched Qwen4 CLIP for text generation")
            runtime = self.cond_stage_model
            # CLIP clones may share the same runtime/options; serialize generation.
            from .loader_settings import override_mtp, scoped_execution_options, stock_auto_mtp, stock_mtp_requested
            store=getattr(runtime.transformer,"_qwen4_native_store",None)
            with runtime.generation_lock, prompt_lease(self.patcher), (store.use() if store is not None else nullcontext()), scoped_execution_options(
                    runtime, getattr(self, "_qwen4_execution_options", {}),
                    dynamic=self.patcher.is_dynamic()):
                args, kwargs = override_mtp(args, kwargs, runtime.mtp_override)
                self._qwen4_max_length = kwargs.get("max_length", args[1] if len(args) > 1 else 256)
                requested=kwargs.get("mtp",args[9] if len(args)>9 else True)
                if getattr(runtime,"_qwen4_stock_profile",False) and stock_mtp_requested(requested):
                    from .media import MEDIA_KEY
                    dynamic=self.patcher.is_dynamic()
                    device_type=torch.device(self.patcher.load_device).type
                    allocator="unknown"
                    if dynamic and device_type=="cuda":
                        allocator=getattr(torch.cuda,"get_allocator_backend",lambda:"unknown")()
                    selected,reason=stock_auto_mtp(requested,dynamic=dynamic,
                        device_type=device_type,allocator=allocator,max_length=self._qwen4_max_length,
                        has_mtp=runtime.mtp_source is not None,
                        do_sample=kwargs.get("do_sample",args[0] if args else True),
                        repetition_penalty=kwargs.get("repetition_penalty",args[6] if len(args)>6 else 1.),
                        presence_penalty=kwargs.get("presence_penalty",args[8] if len(args)>8 else 0.),
                        media=isinstance(tokens,dict) and tokens.get(MEDIA_KEY) is not None,
                        profiling=runtime.profile_decode or runtime.profile_prefill)
                    if selected!="off":
                        try:
                            from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
                        except (ImportError,RuntimeError,OSError):
                            selected,reason="off","FLA recurrent kernel unavailable"
                    args,kwargs=override_mtp(args,kwargs,selected)
                    requested=selected
                    LOG.info("Qwen4 stock automatic MTP: %s (%s)",selected,reason)
                self._qwen4_speculative = requested not in (False, None, "off") and not runtime.profile_decode
                try:
                    return super().generate(tokens, *args, **kwargs)
                finally:
                    self.__dict__.pop("_qwen4_max_length", None)
                    self.__dict__.pop("_qwen4_speculative", None)
                    runtime.reset_clip_options()
                    # The runtime's cache and native compiler scopes have
                    # exited before this point. Do not evict text weights.
                    # Do not mask a generation failure with cleanup errors.
                    if sys.exc_info()[0] is None:
                        release_request_scratch(self.patcher.load_device,mm)
                    else:
                        try:
                            release_request_scratch(self.patcher.load_device,mm)
                        except Exception:
                            LOG.exception("Qwen4 request cleanup after failed generation")

        def load_model(self, tokens=None):
            tokens = {} if tokens is None else tokens
            runtime = self.cond_stage_model
            required = runtime.memory_estimation_function(
                tokens, self.patcher.load_device, getattr(self, "_qwen4_max_length", 512),
                speculative=getattr(self, "_qwen4_speculative", False) and runtime.mtp_source is not None)
            admission_started = perf_counter()
            load_managed([self.patcher], required)
            weights_admitted = perf_counter()
            # GPU admission may have released additional host backing after
            # construction. Retry auto-mode mapped tables here, including
            # reused CLIP instances, under the same generation lock.
            with runtime.generation_lock:
                store=getattr(runtime.transformer,"_qwen4_native_store",None)
                if store is not None:
                    # Existing native text pins already consume part of the
                    # future-weight reserve; do not reserve their bytes twice.
                    native_ram=getattr(type(self.patcher),"loaded_ram_size",None)
                    def reserve():
                        already=int(native_ram(self.patcher)) if callable(native_ram) else 0
                        return max(6<<30,runtime.host_embedding_reserve-max(0,already))
                    runtime.host_embedding_mode=store.prepare(
                        reserve,mm.throw_exception_if_processing_interrupted,
                        strict=runtime.host_embedding_requested=="ram",
                        lazy=runtime.host_embedding_requested=="lazy")
                elif (runtime.host_embedding_mode == "mapped"
                        and runtime.host_embedding_requested == "auto"):
                    runtime.host_embedding_mode = configure_host_embeddings(
                        runtime.transformer, "auto", runtime.host_embedding_reserve,
                        interrupt=mm.throw_exception_if_processing_interrupted,
                        identity=runtime.identity, reclaim=request_native_host_ram)
                    if runtime.host_embedding_mode == "ram":
                        LOG.info("Qwen4 mapped embeddings promoted to RAM after native admission")
            LOG.info("Qwen4 latency: weight_admission=%.3fs host_admission=%.3fs host_mode=%s",
                     weights_admitted-admission_started, perf_counter()-weights_admitted,
                     runtime.host_embedding_mode)
            runtime.set_clip_options({"qwen4_patcher": weakref.ref(self.patcher)})
            return self.patcher

    target = SimpleNamespace(params={}, clip=lambda **kwargs: runtime,
                             tokenizer=lambda **kwargs: tokenizer)
    options.update({"initial_device": torch.device("cpu"), "load_device": load_device,
                    "offload_device": offload_device, "dtype": dtype})
    clip = Qwen4CLIP(target=target, embedding_directory=arguments.get("embedding_directory"),
                    parameters=0, model_options=options, disable_dynamic=mode != "dynamic")
    if clip.patcher.is_dynamic() != (mode == "dynamic"):
        raise RuntimeError("Qwen4 selected residency mode differs from ComfyUI patcher; use full mode")
    attach_host_accounting(clip.patcher)
    # Required for native non-dynamic delegates and independently rebuilt clones.
    clip.patcher.cached_patcher_init = (rebuild_text_patcher, (path, dict(arguments)))
    LOG.info("Qwen4 text encoder: residency=%s expert_page_size=%s cache=%s mtp=%s prefill_chunk=%d profile=%s CPU embedding backing=%.2f GiB",
             mode, page_size or "whole bank", runtime.cache_mode, runtime.mtp_override,
             runtime.prefill_chunk_size, runtime.profile_decode, runtime.host_embedding_bytes / (1 << 30))
    LOG.info("Qwen4 latency: clip_construction=%.3fs",perf_counter()-build_started)
    return clip
