"""Batched host PLE lookup for ordinary, unpadded Qwen4 inference.

Token IDs originate on the host (tokenizer/sampler). Hash all PLE layers on
the host and copy their selected rows once per model forward, rather than
serializing every layer with GPU-to-host index reads. Keep the reference
cache update at the original point of execution. No speculative history is
inferred; MTP and other callers continue through the upstream forward.
"""
import logging
from contextlib import contextmanager
from contextvars import copy_context,ContextVar
from concurrent.futures import ThreadPoolExecutor
from .performance_clock import performance_seconds as perf_counter
from types import MethodType
import torch
import torch.nn.functional as F

LOG = logging.getLogger("native_llm_api.qwen4.host_ple")
_PAIR_PLE=ContextVar("qwen4_pair_ple",default=False)


@contextmanager
def pair_ple_mode(enabled):
    token=_PAIR_PLE.set(bool(enabled))
    try:
        yield
    finally:
        _PAIR_PLE.reset(token)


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
        # Two tiny, reusable single-token pinned buffers. CUDA events guard
        # CPU writes against outstanding H2D transfers; never wait for a slot.
        self._decode_slots = []
        self._decode_slot_spec = None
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

    @staticmethod
    def empty_timing():
        return {"host_ms": 0., "enqueue_ms": 0., "bytes": 0, "layers_used": 0,
                "requested": 0, "unique": 0, "cache_hits": 0, "backing_reads": 0, "io": {},
                "host_wait_ms": 0.}

    @torch.no_grad()
    def prepare_host(self, ids, previous):
        timing = self.empty_timing()
        # All inputs are unpadded and host-owned. Never read a GPU cache to
        # reconstruct history. Cache initialized state is checked at consumption.
        from .host_memory import io_snapshot, io_delta
        pair_fast=len(ids)==2 and _PAIR_PLE.get()
        before_io = io_snapshot() if len(ids) > 1 and not pair_fast else {}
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
            if hasattr(table,"lookup_with_stats"):
                selected, lookup_stats=table.lookup_with_stats(indices,"cpu",m.ngram_embedding.dtype)
            else:
                selected, lookup_stats=table.lookup(indices,"cpu",m.ngram_embedding.dtype),{}
            rows.append(selected.flatten(-2))
            for name,value in lookup_stats.items():
                timing[name] += value
        # One contiguous H2D upload, no per-layer blocking index transfers.
        from .optimization_policy import fast_ple
        host = (rows[0].reshape(-1) if len(ids)==1 and len(rows)==1 and fast_ple()
                else torch.cat([row.reshape(-1) for row in rows]))
        timing["host_ms"] = (perf_counter()-started)*1000
        timing["io"] = io_delta(before_io,io_snapshot()) if before_io else {}
        timing["bytes"] = host.nbytes
        return host, [r.shape for r in rows], timing

    def _decode_upload(self, host, device):
        """Reuse pinned row staging without introducing a host synchronization."""
        if getattr(self,"_pin_failed",False):
            return None
        device=torch.device(device)
        spec=(str(device),tuple(host.shape),host.dtype)
        from .kernel_errors import fatal_cuda_error
        try:
            if spec!=self._decode_slot_spec:
                self._decode_slots=[]
                self._decode_slot_spec=spec
            for slot,event in self._decode_slots:
                if event.query():
                    slot.copy_(host)
                    packed=slot.to(device=device,non_blocking=True)
                    event.record(torch.cuda.current_stream(device))
                    return packed
            if len(self._decode_slots)<2:
                slot=torch.empty(host.shape,dtype=host.dtype,device="cpu",pin_memory=True)
                slot.copy_(host)
                event=torch.cuda.Event()
                packed=slot.to(device=device,non_blocking=True)
                event.record(torch.cuda.current_stream(device))
                self._decode_slots.append((slot,event))
                return packed
            # Both buffers are still in flight: the normal ephemeral pinned
            # upload remains safe and avoids synchronizing or overwriting DMA.
            return None
        except RuntimeError as exc:
            if fatal_cuda_error(exc):
                raise
            self._decode_slots=[]
            self._pin_failed=True
            LOG.warning("Qwen4 persistent selected-row staging unavailable: %s",exc)
            return None

    @contextmanager
    def prepare(self, ids, previous, cache, device, prepared=None):
        if not self.entries or not ids or torch.device(device).type not in ("cpu", "cuda"):
            yield self.empty_timing()
            return
        if prepared is None:
            host, shapes, timing=self.prepare_host(ids,previous)
            timing["host_wait_ms"]=timing["host_ms"]
        else:
            host, shapes, timing=prepared
        upload_started = perf_counter()
        packed = None
        if torch.device(device).type == "cuda":
            if len(ids)==1 or (len(ids)==2 and _PAIR_PLE.get()):
                packed=self._decode_upload(host,device)
                if packed is not None and len(ids)==2:
                    self.pair_staged_uploads=getattr(self,"pair_staged_uploads",0)+1
            # Prefill and busy staging slots use the original bounded upload.
            if packed is None and not getattr(self, "_pin_failed", False):
                try:
                    host = host.pin_memory()
                except RuntimeError as exc:
                    from .kernel_errors import fatal_cuda_error
                    if fatal_cuda_error(exc):
                        raise
                    self._pin_failed = True
                    LOG.warning("Qwen4 selected-row pinned host buffer unavailable; using ordinary upload: %s", exc)
        if packed is None:
            packed = host.to(device=device, non_blocking=host.is_pinned())
        timing["enqueue_ms"] = (perf_counter()-upload_started)*1000
        from math import prod
        parts = packed.split([prod(shape) for shape in shapes])
        try:
            for (m,_,_), part, shape in zip(self.entries, parts, shapes):
                m._qwen4_prepared = (cache, (1,len(ids)), part.view(shape), not previous)
            yield timing
        finally:
            timing["layers_used"] = sum(getattr(m, "_qwen4_prepared", None) is None
                                        for m,_,_ in self.entries)
            for m,_,_ in self.entries:
                m._qwen4_prepared = None


class PrefillPipeline:
    """One CPU-only lookahead, bounded to one chunk; CUDA stays on caller.

    Never overlap model/cache mutation. The worker only reads immutable host
    tables and updates their lock-protected row cache. Join on exit.
    """
    def __init__(self, host, history, chunk_size, enabled):
        self.host=host
        self.history=history
        self.chunk_size=chunk_size
        self.enabled=bool(enabled and host is not None and host.entries)
        self.pool=None
        self.future=None
        self.start=None

    def __enter__(self):
        if self.enabled:
            self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="qwen4-ple")
            self._submit(0)
        return self

    def _submit(self,start):
        if start>=len(self.history):
            self.future=None
            return
        ids=self.history[start:start+self.chunk_size]
        previous=self.history[max(0,start-self.host.context_len):start]
        self.start=start
        # Propagate request-local row-cache benchmark policy into worker.
        ctx=copy_context()
        self.future=self.pool.submit(ctx.run,self.host.prepare_host,ids,previous)

    def take(self,start):
        if not self.enabled:
            return None
        if self.start!=start or self.future is None:
            raise RuntimeError("Qwen4 prefill lookahead lost chunk ordering")
        began=perf_counter()
        result=self.future.result()
        result[2]["host_wait_ms"]=(perf_counter()-began)*1000
        self._submit(start+self.chunk_size)
        return result

    def __exit__(self,*args):
        if self.pool is not None:
            self.pool.shutdown(wait=True,cancel_futures=True)
        return False
