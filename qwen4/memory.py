"""Qwen4 placement accounting and CPU embedding lookup building blocks.

No CUDA allocations are made by the planner. CPU table objects are deliberately
not nn.Modules/Parameters: generic model .to(cuda) must not relocate them.
The native runtime will supply the Qwen4-specific n-gram IDs.
"""
from collections import Counter, OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import math
import re
import threading

_ROW_CACHE_BYPASS = ContextVar("qwen4_row_cache_bypass", default=False)


@contextmanager
def prefill_row_cache_mode(mode):
    token = _ROW_CACHE_BYPASS.set(mode == "bypass")
    try:
        yield
    finally:
        _ROW_CACHE_BYPASS.reset(token)


def _float32_to_bfloat16(array):
    """Vectorized IEEE round-to-nearest-even on already gathered rows.

    Avoid CPU torch conversion's thread-pool launch for each small shard.
    Finite values, signed zero, subnormals and infinities match torch.
    Canonicalize NaNs, which are not expected in valid model weights.
    """
    import numpy as np
    import torch
    bits = array.view(np.uint32)
    rounded = ((bits + np.uint32(0x7fff) +
                ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    nan = ((bits & np.uint32(0x7fffffff)) > np.uint32(0x7f800000))
    rounded[nan] = np.uint16(0xffff)
    return torch.from_numpy(rounded).view(torch.bfloat16)


GIB = 1 << 30
LANGUAGE = r"(?:model\.language_model|language_model)"
PLE = re.compile(r"^" + LANGUAGE + r"\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$")
TOKEN = re.compile(r"^" + LANGUAGE + r"\.embed_tokens\.weight$")
HEAD = re.compile(r"^(?:model\.|model\.language_model\.|language_model\.)?lm_head\.weight$")


def component(name):
    if PLE.fullmatch(name):
        return "ple_cpu"
    if TOKEN.fullmatch(name):
        return "token_cpu"
    if any(p in {"visual", "vision", "vision_tower", "vision_model", "multi_modal_projector", "mm_projector"} for p in name.split(".")):
        return "vision_on_demand"
    if "mtp" in name.split("."):
        return "mtp_on_demand"
    if HEAD.fullmatch(name):
        return "output_head"
    if ".mlp.experts." in name:
        return "routed_experts"
    return "core"


def placement_report(sizes, budget_gib=18.0):
    """Budget is weight-only, not a prediction of peak CUDA memory."""
    if not math.isfinite(budget_gib) or budget_gib <= 0:
        raise ValueError("Weight budget must be positive and finite")
    sizes = dict(sizes)
    if any(type(v) is not int or v < 0 for v in sizes.values()):
        raise ValueError("Invalid component byte count")
    cpu = sizes.get("ple_cpu", 0) + sizes.get("token_cpu", 0)
    vision = sizes.get("vision_on_demand", 0)
    mtp = sizes.get("mtp_on_demand", 0)
    core = sum(sizes.values()) - cpu - vision - mtp
    budget = int(budget_gib * GIB)
    return {"components_bytes": sizes, "cpu_tables_bytes": cpu,
            "text_weights_bytes": core, "mtp_bytes": mtp, "vision_bytes": vision,
            "text_mtp_bytes": core + mtp, "weight_budget_bytes": budget,
            "text_excess_bytes": max(0, core - budget),
            "text_mtp_excess_bytes": max(0, core + mtp - budget)}


def format_placement(report):
    def gib(n):
        return f"{n / GIB:.2f} GiB"
    return ("planned CPU tables " + gib(report["cpu_tables_bytes"])
            + "; text GPU weights " + gib(report["text_weights_bytes"])
            + "; MTP +" + gib(report["mtp_bytes"])
            + "; vision on demand +" + gib(report["vision_bytes"])
            + "; weight budget " + gib(report["weight_budget_bytes"])
            + "; text+MTP excess " + gib(report["text_mtp_excess_bytes"])
            + " (weight-only; excludes caches, activations and allocator overhead)")


def exact_component_sizes(records, manifest, header):
    """Account for actual packed tensors and fallbacks, excluding bundle assets."""
    sizes = Counter()
    used = set()
    for _, _, name, _, _ in records:
        if name in manifest["expert_banks"]:
            keys = [key for g in manifest["expert_banks"][name]["groups"] for key in g["tensors"].values()]
        elif name in manifest["quantized"]:
            keys = list(manifest["quantized"][name]["tensors"].values())
        else:
            keys = [name]
        for key in keys:
            if key in used:
                raise ValueError(f"Duplicate weight accounting key: {key}")
            used.add(key)
            start, end = header[key]["data_offsets"]
            sizes[component(name)] += end - start
    return dict(sizes)


class CPUEmbeddingTable:
    """CPU/mmap-backed row lookup. Dequantize only selected rows, in chunks."""
    def __init__(self, weight, scale=None, chunk_rows=4096):
        import torch
        if weight.device.type != "cpu" or weight.ndim != 2 or min(weight.shape) <= 0:
            raise ValueError("Expected a nonempty CPU embedding matrix")
        if weight.dtype == torch.int8:
            if (scale is None or scale.device.type != "cpu" or not scale.is_floating_point()
                    or tuple(scale.shape) not in ((weight.shape[0],), (weight.shape[0], 1))):
                raise ValueError("INT8 embedding requires one CPU scale per row")
        elif not weight.is_floating_point() or scale is not None:
            raise ValueError("Expected original floating weights or rowwise INT8")
        if type(chunk_rows) is not int or chunk_rows <= 0:
            raise ValueError("chunk_rows must be positive")
        self.weight = weight.detach()
        self.scale = scale.detach().reshape(-1, 1) if scale is not None else None
        self.chunk_rows = chunk_rows
        self.rows, self.width = weight.shape

    @classmethod
    def from_checkpoint(cls, reader, manifest, name, chunk_rows=4096):
        entry = manifest.get("quantized", {}).get(name)
        if entry is None:
            return cls(reader.get_tensor(name), chunk_rows=chunk_rows)
        cfg = entry["config"]
        if (entry["mode"] != "embedding-int8" or cfg.get("format") != "int8_tensorwise"
                or cfg.get("convrot", False)):
            raise ValueError(f"Unsupported CPU embedding encoding: {name}")
        parts = entry["tensors"]
        table = cls(reader.get_tensor(parts["packed"]),
                    reader.get_tensor(parts["weight_scale"]), chunk_rows)
        if [table.rows, table.width] != entry["original_shape"]:
            raise ValueError("Embedding shape differs from manifest")
        return table

    def gather_sorted(self, indices, dtype):
        entry=getattr(self,"_native_host_entry",None)
        if entry is not None:
            return entry.gather(indices,dtype,self._gather_sorted_from)
        return self._gather_sorted_from(indices,dtype,self.weight,self.scale)

    def _gather_sorted_from(self, indices, dtype, weight, scale):
        """Gather only requested rows. NumPy avoids PyTorch's CPU thread pool
        for these small, random, memory-bound operations. BF16 source data is
        read as raw uint16, not converted or expanded in its entirety.
        """
        import numpy as np
        import torch
        indices = np.asarray(indices, dtype=np.int64)
        if not len(indices):
            return torch.empty((0, self.width), dtype=dtype)
        pieces = []
        for start in range(0, len(indices), self.chunk_rows):
            local = indices[start:start+self.chunk_rows]
            if weight.dtype == torch.int8 and scale.dtype in (
                    torch.float16, torch.bfloat16, torch.float32, torch.float64):
                rows = weight.numpy()[local].astype(np.float32)
                if scale.dtype == torch.bfloat16:
                    raw = scale.view(torch.uint16).numpy()[local]
                    scales = (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
                else:
                    scales = scale.numpy()[local].astype(np.float32, copy=False)
                values = rows * scales
                out = (_float32_to_bfloat16(values) if dtype == torch.bfloat16
                       else torch.from_numpy(values))
            elif scale is None and weight.dtype == torch.bfloat16:
                out = torch.from_numpy(weight.view(torch.uint16).numpy()[local]).view(torch.bfloat16)
            elif scale is None and weight.dtype in (torch.float16,torch.float32,torch.float64):
                out = torch.from_numpy(weight.numpy()[local])
            else:
                ix = torch.from_numpy(local)
                out = weight.index_select(0, ix)
                if scale is not None:
                    out = out.float() * scale.index_select(0, ix).float()
            pieces.append(out.to(dtype=dtype))
        return pieces[0] if len(pieces)==1 else torch.cat(pieces,dim=0)

    def lookup(self, ids, device=None, dtype=None):
        import numpy as np
        import torch
        target, dtype, flat = _lookup_args(ids, device, dtype or (
            torch.bfloat16 if self.scale is not None else self.weight.dtype), self.rows)
        unique, inverse = np.unique(flat, return_inverse=True)
        with torch.no_grad():
            rows = self.gather_sorted(unique, dtype)
            result = _take_rows(rows, inverse)
        return result.reshape(*ids.shape,self.width).to(target)


def _raw_array(tensor):
    """A zero-copy CPU view suitable for gathering BF16 without conversion."""
    import torch
    return (tensor.view(torch.uint16) if tensor.dtype == torch.bfloat16 else tensor).numpy()


def _take_rows(rows, indices):
    import torch
    try:
        result = torch.from_numpy(_raw_array(rows)[indices])
        return result.view(torch.bfloat16) if rows.dtype == torch.bfloat16 else result
    except TypeError:
        return rows.index_select(0,torch.from_numpy(indices))


def _lookup_args(ids, device, dtype, limit):
    import torch
    if ids.dtype not in (torch.int32,torch.int64):
        raise TypeError("Embedding IDs must be int32 or int64")
    if not dtype.is_floating_point:
        raise TypeError("Embedding output dtype must be floating point")
    flat = ids.detach().to(device="cpu",dtype=torch.long).reshape(-1).numpy()
    if flat.size and (flat.min()<0 or flat.max()>=limit):
        raise IndexError("Embedding ID out of range")
    return (ids.device if device is None else torch.device(device)),dtype,flat


class _RowCache:
    """Bounded per-table LRU for immutable decoded embedding rows."""
    def __init__(self,width,dtype,capacity=32768):
        import torch
        self.capacity = min(capacity,(32<<20)//(width*torch.empty((),dtype=dtype).element_size()))
        self.capacity = max(1,self.capacity)
        self.data = torch.empty((self.capacity,width),dtype=dtype)
        self.entries = OrderedDict()
        self.next_slot = 0

    def get(self,ids):
        hits,slots,misses = [],[],[]
        for i,row in enumerate(ids):
            row=int(row)
            slot=self.entries.get(row)
            if slot is None:
                misses.append(i)
            else:
                self.entries.move_to_end(row)
                hits.append(i)
                slots.append(slot)
        return hits,slots,misses

    def put(self,ids,rows):
        import numpy as np
        slots=[]
        for row in ids:
            if self.next_slot < self.capacity:
                slot=self.next_slot
                self.next_slot+=1
            else:
                _,slot=self.entries.popitem(last=False)
            self.entries[int(row)]=slot
            slots.append(slot)
        # If the request exceeds capacity, the last occurrence of each slot
        # wins in NumPy advanced assignment. Only retain the final capacity.
        _raw_array(self.data)[np.asarray(slots[-self.capacity:],dtype=np.int64)] = _raw_array(rows)[-self.capacity:]


class ShardedCPUEmbedding:
    """Ordered shards with sorted, deduplicated reads and a bounded row cache."""
    def __init__(self,tables,cache_rows=32768):
        self.tables=tuple(tables)
        if not self.tables:
            raise ValueError("At least one shard required")
        self.width=self.tables[0].width
        self.ends=[]
        for table in self.tables:
            if table.width!=self.width:
                raise ValueError("Embedding shard width mismatch")
            self.ends.append((self.ends[-1] if self.ends else 0)+table.rows)
        self.cache_rows=max(0,int(cache_rows))
        self._cache=None
        self.last_lookup={}
        self._lookup_lock=threading.RLock()

    def lookup_with_stats(self,ids,device=None,dtype=None):
        # Prefill lookahead may coexist with an eager reference fallback.
        with self._lookup_lock:
            rows=self.lookup(ids,device,dtype)
            return rows,dict(self.last_lookup)

    def _gather(self,ids,dtype):
        import numpy as np
        import torch
        result=torch.empty((len(ids),self.width),dtype=dtype)
        if not len(ids):
            return result
        # Sorted IDs let us group by shard with binary-search boundaries,
        # avoiding scans of all tokens for every shard.
        boundaries=np.searchsorted(ids,np.asarray(self.ends,dtype=np.int64))
        first=0
        for i,end in enumerate(boundaries):
            if end>first:
                base=self.ends[i-1] if i else 0
                rows=self.tables[i].gather_sorted(ids[first:end]-base,dtype)
                try:
                    _raw_array(result)[first:end]=_raw_array(rows)
                except TypeError:
                    result[first:end].copy_(rows)
            first=end
        return result

    def lookup(self,ids,device=None,dtype=None):
        with self._lookup_lock:
            return self._lookup(ids,device,dtype)

    def _lookup(self,ids,device=None,dtype=None):
        import numpy as np
        import torch
        target,dtype,flat=_lookup_args(ids,device,dtype or torch.bfloat16,self.ends[-1])
        unique,inverse=np.unique(flat,return_inverse=True)
        with torch.no_grad():
            cacheable=(not _ROW_CACHE_BYPASS.get() and self.cache_rows>0 and len(unique)>0 and
                       dtype in (torch.float16,torch.bfloat16,torch.float32,torch.float64))
            if cacheable:
                if self._cache is None or self._cache.data.dtype!=dtype:
                    self._cache=_RowCache(self.width,dtype,self.cache_rows)
                cache=self._cache
                hits,slots,misses=cache.get(unique)
                from .optimization_policy import fast_ple
                small_fast=fast_ple() and len(flat)<=64
                if small_fast and not misses:
                    # Map the original request directly into cache slots.
                    # NumPy advanced indexing returns an independent copy.
                    result=_take_rows(cache.data,np.asarray(slots,dtype=np.int64)[inverse])
                    self.last_lookup={"requested":len(flat),"unique":len(unique),
                                      "cache_hits":len(hits),"backing_reads":0}
                    return result.reshape(*ids.shape,self.width).to(target)
                if small_fast and not hits:
                    rows=self._gather(unique,dtype)
                    cache.put(unique,rows)
                    self.last_lookup={"requested":len(flat),"unique":len(unique),
                                      "cache_hits":0,"backing_reads":len(unique)}
                    return _take_rows(rows,inverse).reshape(*ids.shape,self.width).to(target)
                rows=torch.empty((len(unique),self.width),dtype=dtype)
                output=_raw_array(rows)
                if hits:
                    output[hits]=_raw_array(cache.data)[slots]
                if misses:
                    missing_ids=unique[misses]
                    missing_rows=self._gather(missing_ids,dtype)
                    output[misses]=_raw_array(missing_rows)
                    cache.put(missing_ids,missing_rows)
            else:
                rows=self._gather(unique,dtype)
                hits=[]
                misses=unique
            self.last_lookup={"requested":len(flat),"unique":len(unique),
                              "cache_hits":len(hits),"backing_reads":len(misses)}
            result=_take_rows(rows,inverse)
        return result.reshape(*ids.shape,self.width).to(target)
