"""Qwen4 placement accounting and CPU embedding lookup building blocks.

No CUDA allocations are made by the planner. CPU table objects are deliberately
not nn.Modules/Parameters: generic model .to(cuda) must not relocate them.
The native runtime will supply the Qwen4-specific n-gram IDs.
"""
from collections import Counter
from bisect import bisect_right
import math
import re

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

    def lookup(self, ids, device=None, dtype=None):
        import torch
        if ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("Embedding IDs must be int32 or int64")
        target = ids.device if device is None else torch.device(device)
        dtype = dtype or (torch.bfloat16 if self.scale is not None else self.weight.dtype)
        if not dtype.is_floating_point:
            raise TypeError("Embedding output dtype must be floating point")
        flat = ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        if flat.numel() and (int(flat.min()) < 0 or int(flat.max()) >= self.rows):
            raise IndexError("Embedding ID out of range")
        # Allocate only the final selected rows on the target, never the table.
        with torch.no_grad():
            result = torch.empty((flat.numel(), self.width), device=target, dtype=dtype)
            for start in range(0, flat.numel(), self.chunk_rows):
                local = flat[start:start + self.chunk_rows]
                rows = self.weight.index_select(0, local)
                if self.scale is not None:
                    rows = rows.float() * self.scale.index_select(0, local).float()
                result[start:start + local.numel()].copy_(rows.to(dtype=dtype))
            return result.reshape(*ids.shape, self.width)


class ShardedCPUEmbedding:
    """Contiguous shards in explicit architecture-defined order; no hashing here."""
    def __init__(self, tables):
        self.tables = tuple(tables)
        if not self.tables:
            raise ValueError("At least one shard required")
        self.width = self.tables[0].width
        self.ends = []
        for table in self.tables:
            if table.width != self.width:
                raise ValueError("Embedding shard width mismatch")
            self.ends.append((self.ends[-1] if self.ends else 0) + table.rows)

    def lookup(self, ids, device=None, dtype=None):
        import torch
        if ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("Embedding IDs must be int32 or int64")
        target = ids.device if device is None else torch.device(device)
        dtype = dtype or torch.bfloat16
        if not dtype.is_floating_point:
            raise TypeError("Embedding output dtype must be floating point")
        flat = ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        if flat.numel() and (int(flat.min()) < 0 or int(flat.max()) >= self.ends[-1]):
            raise IndexError("Sharded embedding ID out of range")
        with torch.no_grad():
            # Assemble selected rows on the host. Avoid one GPU transfer
            # and index-copy kernel per active shard (especially during decode).
            result = torch.empty((flat.numel(), self.width), dtype=dtype, device="cpu")
            if 0 < flat.numel() <= 32:
                # Tiny PLE lookups: avoid several PyTorch CPU sort/nonzero/
                # index-select launches per shard. Each row is read once.
                by_shard = {}
                for pos, index in enumerate(flat.tolist()):
                    shard = bisect_right(self.ends, index)
                    base = self.ends[shard-1] if shard else 0
                    by_shard.setdefault(shard, ([], []))
                    by_shard[shard][0].append(pos)
                    by_shard[shard][1].append(index-base)
                for shard, (positions, local_ids) in by_shard.items():
                    p = torch.tensor(positions,dtype=torch.long)
                    rows = self.tables[shard].lookup(torch.tensor(local_ids,dtype=torch.long),"cpu",dtype)
                    result.index_copy_(0,p,rows)
            elif flat.numel():
                shard_ids = torch.bucketize(flat, torch.tensor(self.ends[:-1]), right=True)
                for i in shard_ids.unique().tolist():
                    positions = (shard_ids == i).nonzero(as_tuple=True)[0]
                    base = self.ends[i - 1] if i else 0
                    table = self.tables[i]
                    for start in range(0, positions.numel(), table.chunk_rows):
                        p = positions[start:start + table.chunk_rows]
                        rows = table.lookup(flat.index_select(0, p) - base, "cpu", dtype)
                        result.index_copy_(0, p, rows)
            return result.reshape(*ids.shape, self.width).to(target)
