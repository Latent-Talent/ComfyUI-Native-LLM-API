"""Offline Qwen4 HF -> consolidated Comfy Kitchen W3A8 checkpoint.

Run with the ComfyUI Python environment: python -m qwen4.convert_w3a8 SRC [DST].
This creates a checkpoint for the developing native loader, NOT a Transformers
quantization format. The original checkpoint is never modified.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile

from .checkpoint import probe
from .bundle import PREFIX, asset_files, write_bundle, read_manifest, read_asset

FORMAT = "qwen4-comfy-w3a8-v1"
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


def classify(name, shape, dtype, int8_embeddings=False):
    """Default-deny: only explicit main-language projections are quantized."""
    if dtype not in FLOATS:
        return "copy"
    if int8_embeddings and len(shape) == 2 and EMBED.fullmatch(name):
        return "embedding-int8"
    m = CORE.match(name)
    if not m:
        return "copy"
    rest = name[m.end():]
    if (len(shape) == 3 and EXPERT.fullmatch(rest)
            and shape[0] > 0 and shape[-2] >= 64 and shape[-1] % 256 == 0
            and shape[-1] > 0):
        return "expert-w3a8"
    if (len(shape) == 2 and LINEAR.fullmatch(rest)
            and shape[0] >= 64 and shape[1] > 0 and shape[1] % 256 == 0):
        return "linear-w3a8"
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


def source_plan(src, int8_embeddings=False):
    asset_files(src)
    config = json.loads((src / "config.json").read_text("utf-8"))
    if config.get("model_type") != "qwen4_moe":
        raise ValueError("Expected a Qwen4 MoE HF checkpoint")
    if config.get("quantization_config"):
        raise ValueError("Source is already quantized; use the original BF16 checkpoint")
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
            mode = classify(name, meta["shape"], meta["dtype"], int8_embeddings)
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
    def __init__(self, path, original_count):
        self.path = path
        self.reserve = max(1 << 20, original_count * 4096)
        self.reserve = (self.reserve + 7) // 8 * 8
        if self.reserve > MAX_HEADER:
            raise ValueError("Output header reservation exceeds limit")
        self.header = {"__metadata__": {"format": "pt", "qwen4_quantization": FORMAT}}
        self.offset = 0
        self.f = path.open("wb+")
        self.f.seek(8 + self.reserve)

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

    def copy(self, path, base, name, meta, interrupt=None):
        start, end = meta["data_offsets"]
        self._record(name, meta["shape"], meta["dtype"], end - start)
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
                remaining -= len(data)

    def tensor(self, name, tensor):
        import torch
        codes = {torch.uint8: "U8", torch.int8: "I8", torch.int16: "I16",
                 torch.int32: "I32", torch.int64: "I64", torch.float16: "F16",
                 torch.bfloat16: "BF16", torch.float32: "F32",
                 torch.float64: "F64", torch.float8_e4m3fn: "F8_E4M3",
                 torch.float8_e5m2: "F8_E5M2"}
        t = tensor.detach().cpu().contiguous()
        raw = t.reshape(-1).view(torch.uint8).numpy()
        self._record(name, t.shape, codes[t.dtype], raw.nbytes)
        self.f.write(memoryview(raw))

    def finish(self):
        data = json.dumps(self.header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(data) > self.reserve:
            raise ValueError("Output header exceeded reserved space")
        self.f.seek(0)
        self.f.write(struct.pack("<Q", self.reserve))
        self.f.write(data)
        self.f.write(b" " * (self.reserve - len(data)))
        self.f.flush()
        self.f.close()

    def close(self):
        self.f.close()


def quantize_matrix(w, device):
    """Use Comfy Kitchen's actual 3-bit codebook/ConvRot implementation."""
    import torch
    from comfy_kitchen.tensor import AsymW4A8Int8Layout, QuantizedTensor
    with torch.no_grad():
        wf = w.to(device, torch.bfloat16)
        q, p = AsymW4A8Int8Layout.quantize(
            wf, group_size=16, convrot_groupsize=256,
            scale_dtype=torch.float8_e4m3fn, codebook=True,
            stochastic_rounding=0, bits=3)
        reconstructed = QuantizedTensor(q, "AsymW4A8Int8Layout", p).dequantize()
        err = ((reconstructed.float() - wf.float()).norm()
               / wf.float().norm().clamp_min(1e-30)).item() * 100
        if not math.isfinite(err):
            raise ValueError("Nonfinite W3A8 reconstruction error")
        if p.codebook is None:
            raise ValueError("Comfy Kitchen did not return a W3A8 codebook")
        return {"packed": q.cpu(), "weight_s_rel": p.scale.cpu(),
                "weight_s_channel": p.s_channel.cpu(),
                "weight_codebook": p.codebook.cpu()}, err


def quantize_embeddings(reader, name, shape, device, interrupt=None):
    import torch
    q, scales = [], []
    se = sw = 0.0
    # PLE tables are already sharded. Never materialize an entire table on GPU.
    rows = max(1, min(32768, (4 << 20) // shape[1]))
    with torch.no_grad():
        for start in range(0, shape[0], rows):
            if interrupt:
                interrupt()
            w = reader.get_slice(name)[start:start + rows].to(device, torch.float32)
            s = (w.abs().amax(dim=1, keepdim=True) / 127).clamp_min(1e-30)
            v = (w / s).round().clamp(-127, 127).to(torch.int8)
            se += ((v.float() * s - w).square().sum(dtype=torch.float64)).item()
            sw += w.square().sum(dtype=torch.float64).item()
            q.append(v.cpu())
            scales.append(s.cpu())
    return {"packed": torch.cat(q), "weight_scale": torch.cat(scales)}, math.sqrt(se / max(sw, 1e-30)) * 100


def quantize_record(reader, name, meta, mode, device, interrupt=None):
    import torch
    shape = meta["shape"]
    if mode == "embedding-int8":
        parts, err = quantize_embeddings(reader, name, shape, device, interrupt)
        cfg = {"format": "int8_tensorwise"}
        return parts, cfg, err
    cfg = {"format": "w3a8_int8", "group_size": 16,
           "convrot": True, "convrot_groupsize": 256}
    if mode == "linear-w3a8":
        parts, err = quantize_matrix(reader.get_tensor(name), device)
        return parts, cfg, err
    # Quantize each [out, in] matrix independently. Preserve the leading expert
    # axis on every packed component, including codebooks and both scales.
    bank = {}
    worst = 0.0
    for i in range(shape[0]):
        if interrupt:
            interrupt()
        parts, err = quantize_matrix(reader.get_slice(name)[i:i + 1][0], device)
        worst = max(worst, err)
        for suffix, value in parts.items():
            bank.setdefault(suffix, []).append(value)
    return {k: torch.stack(v) for k, v in bank.items()}, cfg, worst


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


def convert(src, dst, records, device, max_error, progress=None, interrupt=None):
    import torch
    from safetensors import safe_open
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
    # Validate the backend before writing any model bytes.
    quantize_matrix(torch.randn(64, 256, dtype=torch.bfloat16), device)
    stage = Path(tempfile.mkdtemp(prefix=".qwen4-partial-", dir=dst.parent))
    temporary_file = stage / dst.name
    writer = None
    try:
        writer = StreamWriter(temporary_file, len(records))
        manifest = {"format": FORMAT, "source": src.name, "device": device,
                    "quantized": {}, "fallback_bf16": {}, "copied_count": 0}
        last = None
        from contextlib import ExitStack
        with ExitStack() as stack:
            for i, (path, base, name, meta, mode) in enumerate(records, 1):
                if interrupt:
                    interrupt()
                if progress:
                    progress(i - 1, len(records) + 1)
                if path != last:
                    stack.close()
                    reader = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
                    last = path
                    print(f"Shard {path.name}", flush=True)
                if mode == "copy":
                    writer.copy(path, base, name, meta, interrupt)
                    manifest["copied_count"] += 1
                    continue
                parts, cfg, err = quantize_record(reader, name, meta, mode, device, interrupt)
                # Error threshold is a reconstruction check, not a quality claim.
                threshold = 2.0 if mode == "embedding-int8" else max_error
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
        if not any(v["mode"] == "expert-w3a8" for v in manifest["quantized"].values()):
            raise RuntimeError("No expert banks passed conversion validation")
        assets = write_bundle(writer, src, manifest)
        writer.finish()
        if progress:
            progress(len(records), len(records) + 1)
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
            for _, _, name, meta, _ in records:
                if name not in check.keys():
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
        shutil.rmtree(stage, ignore_errors=True)
        if progress:
            progress(len(records) + 1, len(records) + 1)
    except BaseException:
        if writer is not None:
            writer.close()
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(f"Complete: {dst}")
    print("Native Qwen4 inference and MTP runtime are still under development.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?")
    parser.add_argument("--dry-run", action="store_true", help="inspect headers only, write nothing")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--int8-embeddings", action="store_true",
                        help="opt-in rowwise INT8 PLE/token embeddings; requires future runtime support")
    parser.add_argument("--max-error", type=float, default=20.0,
                        help="keep original matrix/bank if reconstruction error exceeds this percentage")
    args = parser.parse_args(argv)
    src = args.source.expanduser().resolve()
    dst = (args.destination or src.with_name(src.name + "-W3A8.safetensors")).expanduser().resolve()
    if dst.suffix.lower() != ".safetensors" or src in dst.parents:
        parser.error("Destination must be a .safetensors file outside the source directory")
    if not math.isfinite(args.max_error) or args.max_error <= 0:
        parser.error("--max-error must be positive and finite")
    records = source_plan(src, args.int8_embeddings)
    counts = Counter(r[-1] for r in records)
    sizes = Counter()
    for _, _, _, meta, mode in records:
        start, end = meta["data_offsets"]
        sizes[mode] += end - start
    for mode, count in sorted(counts.items()):
        print(f"{mode:16s} {count:5d} tensors {sizes[mode] / 1e9:8.2f} GB input")
    print(f"Destination: {dst}")
    if not args.dry_run:
        convert(src, dst, records, args.device, args.max_error)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
