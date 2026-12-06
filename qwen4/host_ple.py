"""Batched host PLE lookup for ordinary, unpadded Qwen4 inference.

Token IDs originate on the host (tokenizer/sampler). Hash all PLE layers on
the host and copy their selected rows once per model forward, rather than
serializing every layer with GPU-to-host index reads. Keep the reference
cache update at the original point of execution. No speculative history is
inferred; MTP and other callers continue through the upstream forward.
"""
import logging
from contextlib import contextmanager
from time import perf_counter
from types import MethodType
import torch
import torch.nn.functional as F

LOG = logging.getLogger("native_llm_api.qwen4.host_ple")


def host_ngram_ids(shifted, multipliers, sizes, offsets, heads_per_ngram, length):
    blocks = []
    mixed = shifted[0] * multipliers[0]
    for n in range(2, len(shifted) + 1):
        mixed = torch.bitwise_xor(mixed, shifted[n-1] * multipliers[n-1])
        start = (n-2)*heads_per_ngram
        end = start+heads_per_ngram
        blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes[start:end]) + offsets[start:end])
    return torch.cat(blocks, dim=-1)[:, -length:]


def _prepared_forward(self, input_ids, cache, **kwargs):
    item = getattr(self, "_qwen4_prepared", None)
    if (item is None or cache is not item[0] or input_ids.shape != item[1]
            or input_ids.device != item[2].device or kwargs.get("seq_idx") is not None):
        return type(self).forward(self, input_ids, cache, **kwargs)
    # The caller only installs prepared values on ordinary, unpadded runtime
    # calls with known host IDs. Preserve reference EOS padding and cache writes.
    if cache is not None:
        cached_ctx = cache.get_conv_state(self.layer_idx, state_idx=2)
        if (cached_ctx is None) != item[3]:
            return type(self).forward(self, input_ids, cache, **kwargs)
        ids = input_ids.long()
        if cached_ctx is None and ids.shape[1] < self.context_len:
            ids = F.pad(ids, (self.context_len-ids.shape[1], 0), value=self.eos_token_id)
        cache.update_conv_state(ids, self.layer_idx, state_idx=2, conv_kernel_size=self.context_len)
    self._qwen4_prepared = None
    return item[2]


class HostPLE:
    def __init__(self, model):
        from .memory import CPUEmbeddingTable, ShardedCPUEmbedding
        self.entries = []
        for layer in model.layers:
            ple = getattr(layer, "ple", None)
            if ple is None:
                continue
            mod = ple.ple_embedding
            table = getattr(mod.ngram_embedding, "table", None)
            if not isinstance(table, (CPUEmbeddingTable, ShardedCPUEmbedding)):
                continue
            # Keep tiny hashing constants on the host, independently of AIMDO.
            constants = tuple(getattr(mod, n).detach().cpu().clone() for n in
                ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"))
            self.entries.append((mod, table, constants))
            mod.forward = MethodType(_prepared_forward, mod)
        self.context_len = max((m.context_len for m, _, _ in self.entries), default=0)

    @contextmanager
    def prepare(self, ids, previous, cache, device):
        timing = {"host_ms": 0., "enqueue_ms": 0., "bytes": 0, "layers_used": 0,
                  "requested": 0, "unique": 0, "cache_hits": 0, "backing_reads": 0, "io": {}}
        if not self.entries or not ids or torch.device(device).type not in ("cpu", "cuda"):
            yield timing
            return
        # All inputs are unpadded and host-owned. Never read a GPU cache to
        # reconstruct history. Cache initialized state is checked at consumption.
        from .host_memory import io_snapshot, io_delta
        before_io = io_snapshot() if len(ids) > 1 else {}
        started = perf_counter()
        rows = []
        shifted_cache = {}
        for m, table, (mult, sizes, offsets) in self.entries:
            key = (m.eos_token_id, m.context_len, m.ngram_size)
            if key not in shifted_cache:
                prev = list(previous[-m.context_len:]) if m.context_len else []
                prefix = [m.eos_token_id]*(m.context_len-len(prev)) + prev
                history = torch.tensor([prefix+list(ids)], dtype=torch.long)
                shifted_cache[key] = [m._shift_right_ignore_eos(history, shift)
                                      for shift in range(m.ngram_size)]
            indices = host_ngram_ids(shifted_cache[key], mult, sizes, offsets,
                                     m.heads_per_ngram, len(ids))
            rows.append(table.lookup(indices, "cpu", m.ngram_embedding.dtype).flatten(-2))
            for name,value in getattr(table,"last_lookup",{}).items():
                timing[name] += value
        # One contiguous H2D upload, no per-layer blocking index transfers.
        host = torch.cat([row.reshape(-1) for row in rows])
        timing["host_ms"] = (perf_counter()-started)*1000
        timing["io"] = io_delta(before_io,io_snapshot()) if before_io else {}
        timing["bytes"] = host.nbytes
        upload_started = perf_counter()
        if torch.device(device).type == "cuda":
            # pin_memory is bounded by this forward's selected rows, not table size.
            if not getattr(self, "_pin_failed", False):
                try:
                    host = host.pin_memory()
                except RuntimeError as exc:
                    from .kernel_errors import fatal_cuda_error
                    if fatal_cuda_error(exc):
                        raise
                    self._pin_failed = True
                    LOG.warning("Qwen4 selected-row pinned host buffer unavailable; using ordinary upload: %s", exc)
        packed = host.to(device=device, non_blocking=host.is_pinned())
        timing["enqueue_ms"] = (perf_counter()-upload_started)*1000
        parts = packed.split([x.numel() for x in rows])
        try:
            for (m,_,_), part, original in zip(self.entries, parts, rows):
                m._qwen4_prepared = (cache, (1,len(ids)), part.view(original.shape), not previous)
            yield timing
        finally:
            timing["layers_used"] = sum(getattr(m, "_qwen4_prepared", None) is None
                                        for m,_,_ in self.entries)
            for m,_,_ in self.entries:
                m._qwen4_prepared = None
