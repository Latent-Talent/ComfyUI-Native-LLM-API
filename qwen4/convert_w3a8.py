"""Offline Qwen4 HF -> consolidated Comfy Kitchen W3A8 checkpoint.

Run with the ComfyUI Python environment: python -m qwen4.convert_w3a8 SRC [DST].
This creates a checkpoint for the developing native loader, NOT a Transformers
quantization format. The original checkpoint is never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import time

from .checkpoint import probe
from .expert_tiles import LAYOUT, TILED_FORMAT, checked_tile, row_windows, tile_shape
from .bundle import PREFIX, asset_files, write_bundle, read_manifest, read_asset
from .resume import destination_lock, stage_path, save_journal, load_journal, fingerprint, sync_directory
from .memory import HEAD, component, placement_report, format_placement, exact_component_sizes

FORMAT = "qwen4-comfy-w3a8-v2"
MTP_CORE = re.compile(r"^(?:(?:model\.)?(?:language_model\.)?)mtp\.layers\.\d+\.")
CORE = re.compile(r"^(?:model\.language_model|language_model)\.layers\.\d+\.")
EXPERT = re.compile(r"^mlp\.experts\.(?:gate_up_proj|down_proj)(?:\.weight)?$")
LINEAR = re.compile(
    r"^(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj|qkv_proj)|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_qkvz|in_proj_z|out_proj)|"
    r"mlp\.(?:shared_expert|shared_experts|experts\.\d+)\.(?:gate_proj|up_proj|gate_up_proj|down_proj))\.weight$"
)
EMBED = re.compile(r"^(?:model\.language_model|language_model)\.(?:embed_tokens\.weight|layers\.\d+\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight)$")
FLOATS = {"BF16", "F16", "F32"}
DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2,
               "I32": 4, "U32": 4, "I64": 8, "U64": 8, "F16": 2,
               "BF16": 2, "F32": 4, "F64": 8, "F8_E4M3": 1, "F8_E5M2": 1}
MAX_HEADER = 64 * 1024 * 1024


def classify(name, shape, dtype, int8_embeddings=False, mtp_w4a8=False, int8_output_head=False):
    """Default-deny: only explicit main-language projections are quantized."""
    if dtype not in FLOATS:
        return "copy"
    if int8_embeddings and len(shape) == 2 and EMBED.fullmatch(name):
        return "embedding-int8"
    if (int8_output_head and HEAD.fullmatch(name) and len(shape) == 2
            and shape[0] >= 64 and shape[1] > 0 and shape[1] % 16 == 0):
        return "head-int8"
    m = CORE.match(name)
    mtp = MTP_CORE.match(name) if mtp_w4a8 else None
    if not m and not mtp:
        return "copy"
    rest = name[(m or mtp).end():]
    if (len(shape) == 3 and EXPERT.fullmatch(rest)
            and shape[0] > 0 and shape[-2] >= 64 and shape[-1] % 256 == 0
            and shape[-1] > 0):
        return "expert-w4a8" if mtp else "expert-w3a8"
    if (m and len(shape) == 2 and LINEAR.fullmatch(rest)
            and shape[0] >= 64 and shape[1] > 0 and shape[1] % 16 == 0):
        return "linear-int8"
    return "copy"


def read_header(path):
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated shard: {path}")
        size, = struct.unpack("<Q", prefix)
        if not 2 <= size <= MAX_HEADER or size + 8 > path.stat().st_size:
            raise ValueError(f"Invalid header size: {path}")
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    payload = path.stat().st_size - 8 - size
    cursor = 0
    for name, meta in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"]):
        shape, dtype = meta["shape"], meta["dtype"]
        start, end = meta["data_offsets"]
        if (not all(type(n) is int and n >= 0 for n in shape)
                or dtype not in DTYPE_BYTES or start != cursor
                or end - start != math.prod(shape) * DTYPE_BYTES[dtype]
                or end > payload):
            raise ValueError(f"Invalid tensor range/shape: {path}:{name}")
        cursor = end
    if cursor != payload:
        raise ValueError(f"Trailing or missing tensor bytes: {path}")
    return 8 + size, header


def source_plan(src, int8_embeddings=False, mtp_w4a8=False, int8_output_head=False):
    asset_files(src)
    config = json.loads((src / "config.json").read_text("utf-8"))
    if config.get("model_type") != "qwen4_moe":
        raise ValueError("Expected a Qwen4 MoE HF checkpoint")
    if config.get("quantization_config"):
        raise ValueError("Source is already quantized; use the original BF16 checkpoint")
    # Tied/unknown output heads are deliberately not converted separately.
    text_config = config.get("text_config", {})
    if int8_output_head and (text_config.get("tie_word_embeddings", config.get("tie_word_embeddings")) is not False
                             or config.get("tie_word_embeddings") is True):
        print("Keeping output head original: config does not explicitly establish untied weights", flush=True)
        int8_output_head = False
    index = json.loads((src / "model.safetensors.index.json").read_text("utf-8"))
    weight_map = index["weight_map"]
    if not weight_map:
        raise ValueError("Empty HF weight map")
    paths = []
    records = []
    seen = set()
    for filename in sorted(set(weight_map.values())):
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Unexpected shard name: {filename}")
        path = src / filename
        base, header = read_header(path)
        paths.append(str(path))
        for name, meta in header.items():
            if name.startswith(PREFIX):
                raise ValueError(f"Reserved bundle tensor name in source: {name}")
            if name in seen or weight_map.get(name) != filename:
                raise ValueError(f"Duplicate or inconsistent HF index tensor: {name}")
            seen.add(name)
            mode = classify(name, meta["shape"], meta["dtype"], int8_embeddings, mtp_w4a8, int8_output_head)
            records.append((path, base, name, meta, mode))
    if seen != set(weight_map):
        raise ValueError("HF index contains missing tensors")
    detected = probe(paths)
    if not detected or not detected.has_vision or not detected.has_mtp:
        raise ValueError("Expected complete Qwen4 checkpoint with vision AND MTP weights")
    if not any(r[-1] == "expert-w3a8" for r in records):
        raise ValueError("No supported stacked expert banks found; inspect source layout")
    return records


class StreamWriter:
    """Write one safetensors payload incrementally, then fill a padded header.

    Avoids holding the complete checkpoint in RAM or creating a second payload.
    The caller publishes the temporary directory only after verification.
    """
    def __init__(self, path, original_count, state=None):
        self.path = path
        self.reserve = max(1 << 20, original_count * 4096)
        self.reserve = (self.reserve + 7) // 8 * 8
        if self.reserve > MAX_HEADER:
            raise ValueError("Output header reservation exceeds limit")
        self.header = {"__metadata__": {"format": "pt", "qwen4_quantization": FORMAT}}
        self.offset = 0
        self.checksums = {}
        if state is None:
            self.f = path.open("xb+")
            self.f.truncate(8 + self.reserve)
        else:
            if state["reserve"] != self.reserve or type(state["offset"]) is not int or state["offset"] < 0:
                raise ValueError("Invalid resumed writer offset or header reservation")
            self.header = state["header"]
            self.offset = state["offset"]
            self.checksums = state["checksums"]
            self._validate_ranges()
            self.f = path.open("rb+")
            if path.stat().st_size < 8 + self.reserve + self.offset:
                self.f.close()
                raise ValueError("Partial payload shorter than committed journal")
            self.f.truncate(8 + self.reserve + self.offset)
        self.f.seek(8 + self.reserve + self.offset)

    def _validate_ranges(self):
        entries = {k: v for k, v in self.header.items() if k != "__metadata__"}
        if set(entries) != set(self.checksums):
            raise ValueError("Journal checksum coverage mismatch")
        cursor = 0
        for name, meta in sorted(entries.items(), key=lambda item: item[1]["data_offsets"]):
            start, end = meta["data_offsets"]
            if start != cursor or end - start != math.prod(meta["shape"]) * DTYPE_BYTES[meta["dtype"]]:
                raise ValueError(f"Invalid resumed tensor range: {name}")
            cursor = end
        if cursor != self.offset:
            raise ValueError("Journal payload offset mismatch")

    def _record(self, name, shape, dtype, nbytes):
        if name in self.header:
            raise ValueError(f"Output tensor name collision: {name}")
        if math.prod(shape) * DTYPE_BYTES[dtype] != nbytes:
            raise ValueError(f"Byte count mismatch for {name}")
        self.header[name] = {"dtype": dtype, "shape": list(shape),
                             "data_offsets": [self.offset, self.offset + nbytes]}
        self.offset += nbytes

    def bytes(self, name, data):
        self._record(name, [len(data)], "U8", len(data))
        self.f.write(data)
        self.checksums[name] = hashlib.sha256(data).hexdigest()

    def copy(self, path, base, name, meta, interrupt=None):
        start, end = meta["data_offsets"]
        self._record(name, meta["shape"], meta["dtype"], end - start)
        digest = hashlib.sha256()
        with path.open("rb") as source:
            source.seek(base + start)
            remaining = end - start
            while remaining:
                if interrupt:
                    interrupt()
                data = source.read(min(16 << 20, remaining))
                if not data:
                    raise IOError(f"Truncated source tensor: {name}")
                self.f.write(data)
                digest.update(data)
                remaining -= len(data)
        self.checksums[name] = digest.hexdigest()

    def tensor(self, name, tensor):
        self.tensor_chunks(name, [tensor], stacked=False)

    def tensor_chunks(self, name, chunks, stacked=True):
        """Write contiguous slices directly without creating a full stacked tensor."""
        import torch
        codes = {torch.uint8: "U8", torch.int8: "I8", torch.int16: "I16",
                 torch.int32: "I32", torch.int64: "I64", torch.float16: "F16",
                 torch.bfloat16: "BF16", torch.float32: "F32",
                 torch.float64: "F64", torch.float8_e4m3fn: "F8_E4M3",
                 torch.float8_e5m2: "F8_E5M2"}
        if not chunks:
            raise ValueError("Empty tensor chunks")
        first = chunks[0]
        shape = ([len(chunks)] + list(first.shape)) if stacked else list(first.shape)
        self._record(name, shape, codes[first.dtype], math.prod(shape) * first.element_size())
        digest = hashlib.sha256()
        for chunk in chunks:
            if chunk.shape != first.shape or chunk.dtype != first.dtype:
                raise ValueError(f"Inconsistent tensor chunks for {name}")
            t = chunk.detach().cpu().contiguous()
            raw = memoryview(t.reshape(-1).view(torch.uint8).numpy())
            self.f.write(raw)
            digest.update(raw)
        self.checksums[name] = digest.hexdigest()

    def verify_payload(self, interrupt=None):
        """Read back every stored byte before publication, bounded to 16 MiB."""
        self._validate_ranges()
        with self.path.open("rb") as f:
            for name, meta in self.header.items():
                if name == "__metadata__":
                    continue
                start, end = meta["data_offsets"]
                f.seek(8 + self.reserve + start)
                digest = hashlib.sha256()
                remaining = end - start
                while remaining:
                    if interrupt:
                        interrupt()
                    data = f.read(min(16 << 20, remaining))
                    if not data:
                        raise IOError(f"Truncated output tensor: {name}")
                    digest.update(data)
                    remaining -= len(data)
                if digest.hexdigest() != self.checksums[name]:
                    raise IOError(f"Output checksum mismatch: {name}; restart partial conversion")

    def finish(self):
        data = json.dumps(self.header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(data) > self.reserve:
            raise ValueError("Output header exceeded reserved space")
        self.f.seek(0)
        self.f.write(struct.pack("<Q", self.reserve))
        self.f.write(data)
        self.f.write(b" " * (self.reserve - len(data)))
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()

    def close(self):
        self.f.close()


def _grouped_quantize(w, bits, codebook=None):
    """Native Kitchen operation; input already resides on the compute device."""
    import torch
    from comfy_kitchen.tensor import AsymW4A8Int8Layout, QuantizedTensor
    wf = w.to(torch.bfloat16)
    q, p = AsymW4A8Int8Layout.quantize(
        wf, group_size=16, convrot_groupsize=256,
        scale_dtype=torch.float8_e4m3fn, codebook=True,
        stochastic_rounding=0, bits=bits, codebook_tensor=codebook)
    if p.codebook is None or p.codebook.shape != (2 ** bits,):
        raise ValueError("Invalid grouped codebook")
    if p.correction is not None:
        raise ValueError("Unexpected correction in symmetric grouped quantization")
    if codebook is not None and not torch.equal(p.codebook, codebook):
        raise ValueError("Comfy Kitchen did not honor the shared codebook")
    recovered = QuantizedTensor(q, "AsymW4A8Int8Layout", p).dequantize()
    return {"packed": q, "weight_s_rel": p.scale,
            "weight_s_channel": p.s_channel, "weight_codebook": p.codebook}, recovered


def _relative_errors(original, recovered, experts=1):
    """Per-expert FP32 norm on bounded batches; one device-to-host result."""
    import torch
    ref = original.float().reshape(experts, -1)
    diff = recovered.float().reshape(experts, -1) - ref
    errors = (torch.linalg.vector_norm(diff, dim=1) /
              torch.linalg.vector_norm(ref, dim=1).clamp_min(1e-30) * 100).tolist()
    if not all(math.isfinite(x) for x in errors):
        raise ValueError("Nonfinite reconstruction error")
    return errors


def quantize_matrix(w, device, bits=3, codebook=None):
    import torch
    with torch.no_grad():
        original = w.to(device)
        table = codebook.to(device) if codebook is not None else None
        parts, recovered = _grouped_quantize(original, bits, table)
        err = _relative_errors(original, recovered)[0]
        return {k: v.cpu() for k, v in parts.items()}, err


def batch_capacity(shape, free_bytes=None, max_experts=16):
    """Conservative working-set estimate; retry smaller batches on CUDA OOM."""
    e, n, k = shape
    if max_experts < 1:
        raise ValueError("max_experts must be positive")
    if free_bytes is None:
        return 1
    # Allow a large margin for backend temporaries and other CUDA allocations.
    working_budget = max(0, min(2 << 30, free_bytes // 4))
    return max(1, min(e, max_experts, working_budget // max(1, n * k * 64)))


def chunk_error_sums(w, recovered):
    """FP32 bounded chunk reductions, Python double accumulation by caller."""
    import torch
    diff = recovered.float() - w
    return torch.stack((diff.square().sum(), w.square().sum())).tolist()


def quantize_embeddings(reader, name, shape, device, interrupt=None):
    import torch
    n, k = shape
    packed = torch.empty((n, k), dtype=torch.int8, device="cpu")
    scales = torch.empty((n, 1), dtype=torch.float32, device="cpu")
    sums = []
    rows = max(1, min(65536, (8 << 20) // k))
    source = reader.get_slice(name)
    with torch.no_grad():
        for start in range(0, n, rows):
            if interrupt:
                interrupt()
            stop = min(n, start + rows)
            w = source[start:stop].to(device).float()
            s = (w.abs().amax(dim=1, keepdim=True) / 127).clamp_min(1e-30)
            v = (w / s).round().clamp(-127, 127).to(torch.int8)
            sums.append(chunk_error_sums(w, v.float() * s))
            packed[start:stop].copy_(v)
            scales[start:stop].copy_(s)
    se = math.fsum(pair[0] for pair in sums)
    sw = math.fsum(pair[1] for pair in sums)
    return {"packed": packed, "weight_scale": scales}, math.sqrt(se / max(sw, 1e-30)) * 100


def _int8_quantize(w):
    """Existing Comfy ConvRot rotation and per-row absmax on resident input."""
    import torch
    try:
        from comfy_kitchen.tensor.int8 import _build_hadamard, _rotate_weight
    except ImportError:
        from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight
    gs = next(g for g in (256, 64, 16) if w.shape[-1] % g == 0)
    wf = w.float()
    h = _build_hadamard(gs, device=wf.device, dtype=torch.float32)
    rotated = _rotate_weight(wf, h, gs)
    scale = (rotated.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-30)
    q = (rotated / scale).round().clamp(-127, 127).to(torch.int8)
    recovered = _rotate_weight(q.float() * scale, h, gs)
    return {"packed": q, "weight_scale": scale}, {
        "format": "int8_tensorwise", "convrot": True, "convrot_groupsize": gs}, recovered


def quantize_int8(w, device):
    import torch
    with torch.no_grad():
        original = w.to(device).float()
        parts, cfg, recovered = _int8_quantize(original)
        err = _relative_errors(original, recovered)[0]
        return {k: v.cpu() for k, v in parts.items()}, cfg, err


def grouped_config(bits):
    return {"format": "w3a8_int8" if bits == 3 else "asym_w4a8_int8",
            "group_size": 16, "convrot": True, "convrot_groupsize": 256}


def fallback_modes(mode, max_error):
    if mode == "expert-w3a8":
        return [("w3a8", max_error), ("w4a8", min(max_error, 10.0)),
                ("int8", min(max_error, 2.0))]
    if mode == "expert-w4a8":
        return [("w4a8", min(max_error, 10.0)), ("int8", min(max_error, 2.0))]
    raise ValueError(f"Unsupported expert mode: {mode}")


def native_bank_prefix(name, label=None):
    base = name[:-7] if name.endswith(".weight") else name
    return base if label is None else base + ".qwen4_groups." + label


def estimate_plan(records, weight_budget_gib=18.0):
    """Weight payload estimate excluding assets and headers, before fallbacks."""
    estimated = upper = 0
    counts = Counter()
    components = Counter()
    for _, _, name, meta, mode in records:
        a, b = meta["data_offsets"]
        original = b - a
        upper += original
        counts[mode] += 1
        s = meta["shape"]
        if mode.startswith("expert-"):
            e, n, k = s
            bits = 3 if mode == "expert-w3a8" else 4
            size = e * n * (k * bits // 8 + k // 16 + 4) + (2 ** bits) * 4
        elif mode in ("linear-int8", "embedding-int8", "head-int8"):
            n, k = s
            size = n * (k + 4)
        else:
            size = original
        estimated += size
        components[component(name)] += size
    return {"counts": dict(sorted(counts.items())), "estimated_bytes": estimated,
            "original_bytes": upper, "placement": placement_report(components, weight_budget_gib)}


def quantize_bank(reader, name, meta, mode, device, max_error, interrupt=None,
                  max_experts=16):
    """Quantize row-independent groups on the GPU, preserving per-expert fallback."""
    import torch
    e, n, k = meta["shape"]
    source = reader.get_slice(name)
    samples = sorted({i * (e - 1) // 7 for i in range(8)})
    tables = {}
    groups = {}
    free = torch.cuda.mem_get_info(device)[0] if str(device).startswith("cuda") else None
    batch = batch_capacity((e, n, k), free, max_experts)
    started = time.perf_counter()

    def codebook(bits):
        if bits not in tables:
            if interrupt:
                interrupt()
            sample = torch.cat([source[i:i + 1, :min(n, 64), :][0] for i in samples]).to(device)
            baseline = _grouped_quantize(sample, bits)[0]["weight_codebook"]
            def spread(validation):
                return torch.cat([source[i:i+1, lo:lo+size, :][0]
                                  for i in samples for lo,size in row_windows(n, validation)]).to(device)
            balanced = _grouped_quantize(spread(False), bits)[0]["weight_codebook"]
            probe_rows = spread(True)
            def score(table):
                recovered = _grouped_quantize(probe_rows, bits, table)[1]
                errors = _relative_errors(probe_rows, recovered, len(samples)*2)
                return sum(errors)/len(errors)
            old, new = score(baseline), score(balanced)
            tables[bits] = balanced if new < old else baseline
            print(f"  W{bits} probe error: first rows {old:.4f}%, spread {new:.4f}%", flush=True)
        return tables[bits]

    def run_batch(start, stop):
        # Read and transfer this block once. Rejected experts stay on device.
        original = source[start:stop]
        resident = original.to(device)
        pending = list(range(stop - start))
        attempts = [{} for _ in pending]
        chosen = []
        for label, limit in fallback_modes(mode, max_error):
            if not pending:
                break
            if interrupt:
                interrupt()
            selected = resident if len(pending) == stop - start else resident.index_select(
                0, torch.tensor(pending, dtype=torch.long, device=device))
            flat = selected.reshape(-1, k)
            if label == "int8":
                parts, cfg, recovered = _int8_quantize(flat)
            else:
                bits = 3 if label == "w3a8" else 4
                parts, recovered = _grouped_quantize(flat, bits, codebook(bits))
                cfg = grouped_config(bits)
            errors = _relative_errors(flat, recovered, len(pending))
            accepted = []
            rejected = []
            for j, idx in enumerate(pending):
                err = errors[j]
                attempts[idx][label] = err
                if err <= limit:
                    accepted.append((j, idx, err))
                else:
                    rejected.append(idx)
            # Transfer only accepted packed components. A single contiguous
            # transfer per component when all pass, otherwise compact slices.
            if accepted:
                cpu = {}
                for suffix, tensor in parts.items():
                    if suffix == "weight_codebook":
                        cpu[suffix] = tensor.cpu()
                    else:
                        view = tensor.reshape(len(pending), n, *tensor.shape[1:])
                        if len(accepted) == len(pending):
                            cpu[suffix] = view.cpu()
                        else:
                            # float8 index_select is not supported on every build;
                            # use ordinary slices and concatenate on CPU instead.
                            cpu[suffix] = torch.cat([view[j:j + 1].cpu()
                                                     for j, _, _ in accepted])
                for row, (_, idx, err) in enumerate(accepted):
                    selected_parts = {suffix: value if suffix == "weight_codebook" else value[row]
                                      for suffix, value in cpu.items()}
                    chosen.append((idx, label, cfg, selected_parts, err, attempts[idx]))
            pending = rejected
            del parts, recovered, selected, flat
        for idx in pending:
            chosen.append((idx, "original", None, {"packed": original[idx].contiguous()},
                           0.0, attempts[idx]))
        return sorted(chosen, key=lambda item: item[0])

    first = 0
    with torch.no_grad():
        while first < e:
            if interrupt:
                interrupt()
            last = min(first + batch, e)
            failed = False
            try:
                results = run_batch(first, last)
            except torch.cuda.OutOfMemoryError:
                if batch <= 1 or not str(device).startswith("cuda"):
                    raise
                failed = True
            if failed:
                # The exception and its traceback have been released here.
                torch.cuda.empty_cache()
                batch = max(1, batch // 2)
                print(f"  {name}: CUDA OOM, retrying with {batch} experts/batch", flush=True)
                continue
            for idx, label, cfg, parts, err, attempts in results:
                group = groups.setdefault(label, {"indices": [], "parts": {}, "config": cfg,
                                                   "errors": [], "attempts": []})
                group["indices"].append(first + idx)
                group["errors"].append(err)
                group["attempts"].append(attempts)
                for suffix, tensor in parts.items():
                    if suffix == "weight_codebook":
                        existing = group["parts"].get(suffix)
                        if existing is not None and not torch.equal(existing, tensor):
                            raise RuntimeError("Nonuniform codebook in native expert bank")
                        group["parts"][suffix] = tensor
                    else:
                        group["parts"].setdefault(suffix, []).append(tensor)
            del results
            first = last
    elapsed = max(time.perf_counter() - started, 1e-9)
    print(f"  {name}: {e} experts in {elapsed:.2f}s ({e / elapsed:.1f} experts/s), batch={batch}", flush=True)
    return groups


def write_bank(writer, name, meta, groups, tiled=False):
    import torch
    result = []
    for label, group in groups.items():
        prefix = native_bank_prefix(name, label if len(groups) > 1 else None)
        indices = group["indices"]
        cfg = dict(group["config"], num_experts=len(indices)) if group["config"] else None
        tensors = {}
        bits = {"w3a8": 3, "w4a8": 4}.get(label) if tiled else None
        for suffix, values in group["parts"].items():
            if bits and suffix == "packed":
                for index, value in enumerate(values):
                    values[index] = checked_tile(value, bits)
            key = prefix + (".weight" if suffix == "packed" else "." + suffix)
            if suffix == "weight_codebook":
                writer.tensor(key, values)
            else:
                writer.tensor_chunks(key, values)
            tensors[suffix] = key
        if cfg is not None:
            key = prefix + ".comfy_quant"
            writer.bytes(key, json.dumps(cfg, separators=(",", ":")).encode("utf-8"))
            tensors["metadata"] = key
        result.append({"precision": label, "prefix": prefix, "expert_indices": indices,
                       "config": cfg, "tensors": tensors,
                       "relative_error_pct": group["errors"],
                       "attempted_error_pct": group["attempts"]})
        if bits:
            result[-1]["packed_layout"] = LAYOUT
        group["parts"].clear()
    return {"original_shape": meta["shape"], "original_dtype": meta["dtype"],
            "expert_axis": 0, "groups": result}


def validate_bank(record, header):
    e, n, k = record["original_shape"]
    indices = []
    for group in record["groups"]:
        ids = group["expert_indices"]
        indices.extend(ids)
        label = group["precision"]
        tensors = group["tensors"]
        count = len(ids)
        if not count or any(type(i) is not int for i in ids):
            raise ValueError("Invalid expert indices")
        bits = {"w3a8": 3, "w4a8": 4, "int8": 8, "original": None}[label]
        weight = header[tensors["packed"]]
        expected = [count, n, k if bits is None else k * bits // 8]
        if "packed_layout" in group:
            if group["packed_layout"] != LAYOUT or bits not in (3, 4):
                raise ValueError("Unknown tiled layout or precision")
            expected = tile_shape(count, n, k, bits)
            if weight["dtype"] not in ("U8", "I8"):
                raise ValueError("Expected byte-packed experts")
        if weight["shape"] != expected:
            raise ValueError(f"Invalid native bank weight shape: {weight['shape']} != {expected}")
        if bits is None:
            if weight["dtype"] != record["original_dtype"] or group["config"] is not None:
                raise ValueError("Original expert dtype/config changed")
            continue
        if group["config"]["num_experts"] != count:
            raise ValueError("Expert count metadata mismatch")
        if bits in (3, 4):
            if any(group["config"].get(key) != val for key,val in grouped_config(bits).items()):
                raise ValueError("Expert format or ConvRot configuration mismatch")
            if "packed_layout" in group and header[tensors["weight_s_rel"]]["dtype"] != "F8_E4M3":
                raise ValueError("Expected E4M3 relative scales")
            shapes = {"weight_s_rel": [count, n, k // 16],
                      "weight_s_channel": [count, n],
                      "weight_codebook": [2 ** bits]}
        else:
            shapes = {"weight_scale": [count, n, 1]}
        for suffix, shape in shapes.items():
            if header[tensors[suffix]]["shape"] != shape:
                raise ValueError(f"Invalid native expert component shape: {suffix}")
    if sorted(indices) != list(range(e)):
        raise ValueError("Expert coverage is incomplete or contains duplicates")


def quantize_head(reader, name, shape, device, interrupt=None):
    """Bounded GPU chunks; preallocate CPU output and reuse device-side norms."""
    import torch
    n, k = shape
    rows = max(1, min(8192, (8 << 20) // k))
    source = reader.get_slice(name)
    packed = torch.empty((n, k), dtype=torch.int8, device="cpu")
    scales = torch.empty((n, 1), dtype=torch.float32, device="cpu")
    sums = []
    with torch.no_grad():
        for start in range(0, n, rows):
            if interrupt:
                interrupt()
            stop = min(n, start + rows)
            w = source[start:stop].to(device).float()
            parts, cfg, recovered = _int8_quantize(w)
            sums.append(chunk_error_sums(w, recovered))
            packed[start:stop].copy_(parts["packed"])
            scales[start:stop].copy_(parts["weight_scale"])
    se = math.fsum(pair[0] for pair in sums)
    sw = math.fsum(pair[1] for pair in sums)
    return {"packed": packed, "weight_scale": scales}, cfg, math.sqrt(se / max(sw, 1e-30)) * 100


def quantize_record(reader, name, meta, mode, device, interrupt=None):
    shape = meta["shape"]
    if mode == "embedding-int8":
        parts, err = quantize_embeddings(reader, name, shape, device, interrupt)
        return parts, {"format": "int8_tensorwise"}, err
    if mode == "head-int8":
        return quantize_head(reader, name, shape, device, interrupt)
    if mode == "linear-int8":
        return quantize_int8(reader.get_tensor(name), device)
    raise ValueError(f"Unsupported non-bank mode: {mode}")


def write_quantized(writer, name, parts, cfg):
    import torch
    prefix = name[:-7] if name.endswith(".weight") else name
    names = {}
    for suffix, value in parts.items():
        key = name if suffix == "packed" else prefix + "." + suffix
        writer.tensor(key, value)
        names[suffix] = key
    key = prefix + ".comfy_quant"
    writer.tensor(key, torch.tensor(list(json.dumps(cfg).encode("utf-8")), dtype=torch.uint8))
    names["metadata"] = key
    return names


def batch_preflight(device):
    """Compare real backend batch output with single-expert output.

    Weight codebooks are fixed. If the installed quantizer's batch behavior
    differs, use the conservative single-expert path instead.
    """
    import torch
    rng = torch.Generator().manual_seed(42)
    weights = torch.randn((3, 64, 256), generator=rng, dtype=torch.bfloat16).to(device)
    with torch.no_grad():
        for bits in (3, 4):
            seed, _ = _grouped_quantize(weights[0], bits)
            table = seed["weight_codebook"]
            batched, reconstructed = _grouped_quantize(weights.reshape(-1, 256), bits, table)
            errors = _relative_errors(weights, reconstructed, 3)
            for i in range(3):
                single, deq = _grouped_quantize(weights[i], bits, table)
                for key in ("packed", "weight_s_rel", "weight_s_channel"):
                    a = batched[key][i * 64:(i + 1) * 64]
                    b = single[key]
                    # Exact bytes, including float8 scales.
                    if not torch.equal(a.contiguous().view(torch.uint8),
                                       b.contiguous().view(torch.uint8)):
                        raise ValueError(f"W{bits}A8 batched {key} differs from single expert")
                if abs(errors[i] - _relative_errors(weights[i], deq)[0]) > 0.001:
                    raise ValueError("Batched error metric differs")
        parts, _, reconstructed = _int8_quantize(weights.reshape(-1, 256))
        for i in range(3):
            single, _, _ = _int8_quantize(weights[i])
            for key in ("packed", "weight_scale"):
                if not torch.equal(parts[key][i * 64:(i + 1) * 64], single[key]):
                    raise ValueError(f"INT8 batched {key} differs from single expert")
    print("Batched expert backend compatibility preflight passed", flush=True)


def native_preflight(device, tiled=False):
    """Exercise the installed native MoE loader on small serialized test banks.

    This intentionally tests the installed version rather than relying on a
    presumed compatibility with a particular upstream commit.
    """
    import torch
    from safetensors import safe_open
    from comfy.ops import mixed_precision_ops
    from .bundle import expert_group_state_dict
    ops = mixed_precision_ops(compute_dtype=torch.bfloat16)
    if not hasattr(ops, "MoEExperts"):
        raise RuntimeError("This ComfyUI installation lacks native MoEExperts")
    rng = torch.Generator().manual_seed(13)
    samples = torch.randn((2, 64, 256), generator=rng, dtype=torch.bfloat16)
    meta = {"shape": [2, 64, 256], "dtype": "BF16"}
    for label, bits in (("w3a8", 3), ("w4a8", 4), ("int8", 8)):
        group = {"indices": [0, 1], "parts": {}, "config": None,
                 "errors": [], "attempts": []}
        shared = None
        for w in samples:
            if bits == 8:
                parts, cfg, err = quantize_int8(w, device)
            else:
                parts, err = quantize_matrix(w, device, bits=bits, codebook=shared)
                shared = parts["weight_codebook"]
                cfg = grouped_config(bits)
            group["config"] = cfg
            group["errors"].append(err)
            group["attempts"].append({label: err})
            for suffix, value in parts.items():
                if suffix == "weight_codebook":
                    group["parts"][suffix] = value
                else:
                    group["parts"].setdefault(suffix, []).append(value)
        with tempfile.TemporaryDirectory(prefix="qwen4-native-smoke-") as folder:
            path = Path(folder) / "bank.safetensors"
            writer = StreamWriter(path, 1)
            try:
                entry = write_bank(writer, "smoke", meta, {label: group}, tiled=tiled)
                validate_bank(entry, writer.header)
                writer.finish()
            finally:
                writer.close()
            with safe_open(str(path), framework="pt", device="cpu") as reader:
                state = expert_group_state_dict(reader, entry["groups"][0])
                bank = ops.MoEExperts(2, 256, 64, bias=False, device="cpu")
                bank.load_state_dict(state, strict=True)
                for i in range(2):
                    w = samples[i].to(device, torch.float32)
                    recovered = bank.expert_weight(i).to(device).dequantize().float()
                    err = ((recovered - w).norm() / w.norm().clamp_min(1e-30)).item() * 100
                    expected = group["errors"][i]
                    # Different accumulation/output dtypes may introduce small
                    # numerical differences, not a packing/layout mismatch.
                    if not math.isfinite(err) or abs(err - expected) > 0.25:
                        raise RuntimeError(
                            f"Native {label} MoE round-trip mismatch: "
                            f"expert {i}, expected {expected:.3f}%, got {err:.3f}%"
                        )
                del state, bank, recovered, w
        print(f"Native MoEExperts preflight passed: {label}", flush=True)


def convert(src, dst, records, device, max_error, progress=None, interrupt=None, require_native=False, restart_partial=False, max_experts=16, tiled=False):
    with destination_lock(dst):
        return _convert_locked(src, dst, records, device, max_error, progress, interrupt,
                               require_native, restart_partial, max_experts, tiled)


def _convert_locked(src, dst, records, device, max_error, progress, interrupt, require_native, restart_partial, max_experts, tiled=False):
    import torch
    from safetensors import safe_open
    started = time.perf_counter()
    if not 1 <= max_experts <= 64:
        raise ValueError("max_experts must be between 1 and 64")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this Python environment")
    if dst.suffix.lower() != ".safetensors":
        raise ValueError("Destination must be a .safetensors file")
    if dst.exists():
        raise FileExistsError(f"Destination already exists: {dst}")
    if interrupt:
        interrupt()
    if not dst.parent.is_dir():
        raise ValueError("Destination parent must exist")
    # Preflight without changing workflow-global RNG state.
    sample = torch.randn(64, 256, generator=torch.Generator().manual_seed(0), dtype=torch.bfloat16)
    for bits in (3, 4):
        sample_parts, _ = quantize_matrix(sample, device, bits=bits)
        quantize_matrix(sample, device, bits=bits, codebook=sample_parts["weight_codebook"])
    quantize_int8(sample, device)
    # Confirm batching is numerically compatible with the actual installed backend.
    if max_experts > 1 and device.startswith("cuda"):
        try:
            batch_preflight(device)
        except (RuntimeError, ValueError) as exc:
            print(f"Expert batching disabled: {exc}", flush=True)
            max_experts = 1
    if require_native:
        try:
            native_preflight(device, tiled=tiled)
        except Exception as exc:
            raise RuntimeError(f"Native ComfyUI MoE preflight failed; no output was written: {exc}") from exc
    plan = estimate_plan(records)
    print("Estimated placement: " + format_placement(plan["placement"]), flush=True)
    import comfy_kitchen
    try:
        kitchen_version = importlib.metadata.version("comfy-kitchen")
    except importlib.metadata.PackageNotFoundError:
        kitchen_version = str(getattr(comfy_kitchen, "__version__", "unknown"))
    output_format = TILED_FORMAT if tiled else FORMAT
    settings = {"format": output_format, "codebook_selection": "spread_probe_v1", "max_error": max_error, "device": device, "max_experts": max_experts,
                "torch": str(torch.__version__), "kitchen": kitchen_version,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None}
    assets_at_start = asset_files(src)
    identity = fingerprint(src, records, settings, assets_at_start)
    stage = stage_path(dst)
    if restart_partial and stage.exists():
        if stage.is_symlink() or not stage.is_dir():
            raise ValueError(f"Unexpected partial path: {stage}")
        shutil.rmtree(stage)
    if stage.is_symlink():
        raise ValueError(f"Unexpected partial symlink: {stage}")
    state = load_journal(stage, identity, len(records)) if stage.exists() else None
    already_written = state["offset"] if state else 0
    free = shutil.disk_usage(dst.parent).free
    if free < max(0, plan["estimated_bytes"] - already_written) + (256 << 20):
        raise OSError(f"Insufficient disk space for estimated output: {plan['estimated_bytes'] / 1e9:.2f} GB")
    print(f"Estimated payload {plan['estimated_bytes'] / 1e9:.2f} GB; original {plan['original_bytes'] / 1e9:.2f} GB; free {free / 1e9:.2f} GB", flush=True)
    if state is None:
        stage.mkdir(mode=0o700)
        sync_directory(stage.parent)
    temporary_file = stage / dst.name
    writer = None
    try:
        writer = StreamWriter(temporary_file, len(records), state)
        writer.header["__metadata__"]["qwen4_quantization"] = output_format
        manifest = state["manifest"] if state else {"format": output_format, "source": src.name, "device": device,
                    "quantized": {}, "expert_banks": {}, "fallback_bf16": {}, "copied_count": 0,
                    "estimated_payload_bytes": plan["estimated_bytes"], "conversion_settings": settings}
        completed = state["completed"] if state else 0
        if state is None:
            save_journal(stage, writer, manifest, 0, identity)
        else:
            print(f"Resuming after {completed}/{len(records)} tensors", flush=True)
        last = None
        timings = Counter()
        from contextlib import ExitStack
        with ExitStack() as stack:
            for i, (path, base, name, meta, mode) in enumerate(records[completed:], completed + 1):
                if interrupt:
                    interrupt()
                if progress:
                    progress(i - 1, len(records) + 1)
                if path != last:
                    stack.close()
                    reader = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
                    last = path
                    print(f"Shard {path.name}", flush=True)
                tick = time.perf_counter()
                if mode == "copy":
                    writer.copy(path, base, name, meta, interrupt)
                    manifest["copied_count"] += 1
                    timings[mode] += time.perf_counter() - tick
                    if i % 16 == 0 or i == len(records):
                        save_journal(stage, writer, manifest, i, identity)
                    continue
                if mode.startswith("expert-"):
                    groups = quantize_bank(reader, name, meta, mode, device, max_error, interrupt, max_experts)
                    entry = write_bank(writer, name, meta, groups, tiled=tiled)
                    validate_bank(entry, writer.header)
                    manifest["expert_banks"][name] = entry
                    summary = ", ".join(f"{g['precision']}={len(g['expert_indices'])}" for g in entry["groups"])
                    print(f"  {i}/{len(records)} {name}: {summary}", flush=True)
                    del groups
                    timings[mode] += time.perf_counter() - tick
                    save_journal(stage, writer, manifest, i, identity)
                    continue
                parts, cfg, err = quantize_record(reader, name, meta, mode, device, interrupt)
                # Error threshold is a reconstruction check, not a quality claim.
                threshold = 2.0 if mode == "embedding-int8" else min(max_error, 2.0)
                if not math.isfinite(err) or err > threshold:
                    writer.copy(path, base, name, meta, interrupt)
                    manifest["fallback_bf16"][name] = {"relative_error_pct": err if math.isfinite(err) else None}
                    manifest["copied_count"] += 1
                    print(f"  {i}/{len(records)} KEEP original {name}: error={err:.3f}%", flush=True)
                else:
                    names = write_quantized(writer, name, parts, cfg)
                    manifest["quantized"][name] = {
                        "original_shape": meta["shape"], "original_dtype": meta["dtype"],
                        "mode": mode, "expert_axis": 0 if mode == "expert-w3a8" else None,
                        "config": cfg, "tensors": names, "relative_error_pct": err}
                    print(f"  {i}/{len(records)} {mode} {name}: error={err:.3f}%", flush=True)
                del parts
                timings[mode] += time.perf_counter() - tick
                if mode == "embedding-int8" or i % 16 == 0 or i == len(records):
                    save_journal(stage, writer, manifest, i, identity)
        # Last committed state precedes bundling; interruption during final validation
        # redoes bundling only, never the completed quantization.
        save_journal(stage, writer, manifest, len(records), identity)
        if fingerprint(src, records, settings, asset_files(src)) != identity:
            raise RuntimeError("Source changed during conversion; refusing to publish")
        if not any(g["precision"] == "w3a8" for b in manifest["expert_banks"].values() for g in b["groups"]):
            raise RuntimeError("No routed experts passed W3A8 validation; refusing a mislabeled checkpoint")
        totals = Counter(g["precision"] for b in manifest["expert_banks"].values() for g in b["groups"] for _ in g["expert_indices"])
        manifest["expert_precision_counts"] = dict(totals)
        print(f"Expert matrices by precision: {dict(totals)}", flush=True)
        manifest["memory_plan"] = placement_report(exact_component_sizes(records, manifest, writer.header))
        print("Actual checkpoint placement estimate: " + format_placement(manifest["memory_plan"]), flush=True)
        assets = write_bundle(writer, src, manifest)
        writer.finish()
        if progress:
            progress(len(records), len(records) + 1)
        print("Verifying output payload checksums", flush=True)
        tick = time.perf_counter()
        writer.verify_payload(interrupt)
        timings["checksum_readback"] += time.perf_counter() - tick
        with safe_open(str(temporary_file), framework="pt", device="cpu") as check:
            if read_manifest(check) != manifest:
                raise RuntimeError("Embedded manifest failed validation")
            for relative, path in assets.items():
                if interrupt:
                    interrupt()
                if read_asset(check, relative, manifest) != path.read_bytes():
                    raise RuntimeError(f"Embedded asset differs: {relative}")
            if set(check.keys()) != set(writer.header) - {"__metadata__"}:
                raise RuntimeError("Output key validation failed")
            actual_keys = set(check.keys())
            for _, _, name, meta, _ in records:
                if name in manifest["expert_banks"]:
                    validate_bank(manifest["expert_banks"][name], writer.header)
                    continue
                if name not in actual_keys:
                    raise RuntimeError(f"Missing original tensor: {name}")
                if name not in manifest["quantized"]:
                    sl = check.get_slice(name)
                    if list(sl.get_shape()) != meta["shape"] or sl.get_dtype() != meta["dtype"]:
                        raise RuntimeError(f"Passthrough tensor changed shape/dtype: {name}")
        detected = probe([str(temporary_file)])
        if not detected or not detected.has_mtp or not detected.has_vision:
            raise RuntimeError("Converted checkpoint lost required architecture markers")
        if interrupt:
            interrupt()
        # Atomic no-overwrite publication, on the same filesystem.
        os.link(temporary_file, dst)
        sync_directory(dst.parent)
        shutil.rmtree(stage, ignore_errors=True)
        if progress:
            progress(len(records) + 1, len(records) + 1)
    except BaseException:
        if writer is not None:
            writer.close()
        print(f"Partial conversion retained at {stage}; queue again with unchanged settings to resume.", flush=True)
        raise
    elapsed = time.perf_counter() - started
    print("Conversion timings (this run, seconds): " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(timings.items())), flush=True)
    print(f"Complete: {dst}; elapsed {elapsed:.2f}s; output {dst.stat().st_size / 1e9:.2f} GB")
    print("Native Qwen4 inference and MTP runtime are still under development.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?")
    parser.add_argument("--dry-run", action="store_true", help="inspect headers only, write nothing")
    parser.add_argument("--strata-tiles", action="store_true", help="Experimental N16 K256 expert export")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--int8-embeddings", action="store_true",
                        help="opt-in rowwise INT8 PLE/token embeddings; requires future runtime support")
    parser.add_argument("--mtp-w4a8", action="store_true", help="opt-in W4A8 for MTP experts only")
    parser.add_argument("--int8-output-head", action="store_true", help="INT8 ConvRot for an explicitly untied output head")
    parser.add_argument("--max-experts", type=int, default=16, choices=range(1, 65), metavar="1..64", help="maximum experts per GPU batch; 1 disables batching")
    parser.add_argument("--restart-partial", action="store_true", help="discard any partial conversion for this destination")
    parser.add_argument("--require-native", action="store_true", help="exercise installed ComfyUI native MoE loader first (ComfyUI must be on PYTHONPATH)")
    parser.add_argument("--max-error", type=float, default=20.0,
                        help="maximum W3A8 reconstruction error; W4A8 and INT8 have tighter caps")
    args = parser.parse_args(argv)
    src = args.source.expanduser().resolve()
    dst = (args.destination or src.with_name(src.name + ("-W3A8-Tiles.safetensors" if args.strata_tiles else "-W3A8.safetensors"))).expanduser().resolve()
    if dst.suffix.lower() != ".safetensors" or src in dst.parents:
        parser.error("Destination must be a .safetensors file outside the source directory")
    if not math.isfinite(args.max_error) or args.max_error <= 0:
        parser.error("--max-error must be positive and finite")
    records = source_plan(src, args.int8_embeddings, args.mtp_w4a8, args.int8_output_head)
    counts = Counter(r[-1] for r in records)
    sizes = Counter()
    for _, _, _, meta, mode in records:
        start, end = meta["data_offsets"]
        sizes[mode] += end - start
    for mode, count in sorted(counts.items()):
        print(f"{mode:16s} {count:5d} tensors {sizes[mode] / 1e9:8.2f} GB input")
    estimate = estimate_plan(records)
    print(f"Estimated weight payload: {estimate['estimated_bytes'] / 1e9:.2f} GB (fallbacks may increase it)")
    print("Estimated placement: " + format_placement(estimate["placement"]))
    print(f"Destination: {dst}")
    if not args.dry_run:
        convert(src, dst, records, args.device, args.max_error, require_native=args.require_native, restart_partial=args.restart_partial, max_experts=args.max_experts, tiled=args.strata_tiles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
