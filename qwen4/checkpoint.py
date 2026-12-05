"""Qwen4 checkpoint identification without importing torch or loading model tensors.

Phase 1 only. Inspect the safetensors JSON header (or an explicit collection of
safetensors shards), validate architecture-specific tensor paths, and extract
configuration from a matching, local config.json when available.

Do not decide by filename, CLIPType, or model_config alone. In particular,
Qwen3.5/3.8 also has Gated DeltaNet and can share many tensor names; the
HyperConnection + MoE combination is deliberately required for Qwen4.

Reference: Qwen/Qwen4-35B-A3B model.safetensors.index.json, config.json and
huggingface/transformers qwen4_exp/modular_qwen4_exp.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import struct
from typing import Mapping, Sequence

_HEADER_LIMIT = 64 * 1024 * 1024
_CONFIG_LIMIT = 2 * 1024 * 1024
_LAYER = re.compile(r"(?:^|\.)(?:language_model\.)?layers\.(\d+)\.")
_NGRAM_SHARD = re.compile(r"\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$")
_SAFE_INT_FIELDS = (
    "hidden_size", "vocab_size", "num_hidden_layers", "num_experts",
    "num_experts_per_tok", "num_attention_heads", "num_key_value_heads",
    "hc_count", "hc_lowrank", "indexer_n_heads", "indexer_kv_heads",
    "indexer_budget", "indexer_compress_ratio", "ple_embed_dim",
    "ngram_size", "heads_per_ngram", "split_ngram_parts",
    "mtp_num_hidden_layers", "linear_num_key_heads", "linear_num_value_heads",
    "linear_key_head_dim", "linear_value_head_dim",
)
_PREFIXES = ("model.language_model.", "language_model.", "model.")


@dataclass(frozen=True)
class Qwen4Checkpoint:
    """Detection result; all sizes are metadata only, not allocated tensors."""

    architecture: str
    paths: tuple[str, ...]
    tensor_count: int
    evidence: tuple[str, ...]
    num_hidden_layers: int | None
    hidden_size: int | None
    vocab_size: int | None
    num_experts: int | None
    num_experts_per_tok: int | None
    hc_count: int | None
    ple_layer_ids: tuple[int, ...]
    has_vision: bool
    has_mtp: bool
    has_sparse_attention: bool
    config_source: str
    config: dict


def _identity(path):
    if not isinstance(path, (str, os.PathLike)):
        return None
    try:
        real = os.path.realpath(os.fspath(path))
        if not real.lower().endswith((".safetensors", ".sft")):
            return None
        st = os.stat(real)
        if not os.path.isfile(real) or st.st_size < 10:
            return None
        return (real, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    except (OSError, ValueError, TypeError):
        return None


@lru_cache(maxsize=48)
def _header(identity):
    """Read a bounded safetensors header; never touch the tensor byte ranges.

    Return only names and small shape tuples, not tokenizer JSON or other large
    metadata. Invalid/incomplete files are left to the original ComfyUI loader.
    """
    if identity is None:
        return None
    try:
        with open(identity[0], "rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                return None
            (size,) = struct.unpack("<Q", prefix)
            if not 2 <= size <= _HEADER_LIMIT or 8 + size > identity[3]:
                return None
            header_bytes = handle.read(size)
        if len(header_bytes) != size:
            return None
        header = json.loads(header_bytes)
        if not isinstance(header, dict):
            return None
        result = {}
        for name, value in header.items():
            if not isinstance(name, str) or name == "__metadata__":
                continue
            if not isinstance(value, dict):
                return None
            shape = value.get("shape")
            if (not isinstance(shape, list) or len(shape) > 8
                    or any(type(x) is not int or x < 0 for x in shape)):
                return None
            result[name] = tuple(shape)
        return result
    except (OSError, ValueError, UnicodeError, OverflowError, MemoryError):
        return None


def _core_name(name):
    for prefix in _PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _shape_of(items, *names):
    for name in names:
        shape = items.get(name)
        if shape is not None:
            return shape
    return None


def _embedded_config(path):
    try:
        identity = _identity(path)
        if identity is None:
            return None
        with open(path, "rb") as handle:
            size, = struct.unpack("<Q", handle.read(8))
            if not 2 <= size <= _HEADER_LIMIT or 8 + size > identity[3]:
                return None
            metadata = json.loads(handle.read(size)).get("__metadata__", {})
        value = metadata.get("qwen4_config_json")
        if isinstance(value, str) and len(value.encode("utf-8")) <= _CONFIG_LIMIT:
            return json.loads(value)
    except (OSError, ValueError, TypeError, AttributeError, struct.error):
        return None
    return None


def _read_config(paths):
    """Only accept sidecars explicitly identifying Qwen4 MoE.

    This is for configuration hints, NEVER for checkpoint classification.
    """
    parents = {str(Path(p).parent) for p in paths}
    if len(parents) != 1:
        return {}
    candidate = Path(next(iter(parents))) / "config.json"
    try:
        config = _embedded_config(paths[0]) if len(paths) == 1 else None
        if config is None:
            if candidate.stat().st_size > _CONFIG_LIMIT:
                return {}
            config = json.loads(candidate.read_text("utf-8"))
        if not isinstance(config, dict) or config.get("model_type") != "qwen4_moe":
            return {}
        data = config.get("text_config")
        if not isinstance(data, dict) or data.get("model_type") != "qwen4_moe_text":
            return {}
        safe = {}
        for key in _SAFE_INT_FIELDS:
            value = data.get(key)
            if type(value) is int and 0 <= value <= 10_000_000:
                safe[key] = value
        layers = data.get("layer_types")
        if (isinstance(layers, list) and len(layers) <= 256
                and all(layer in ("linear_attention", "full_attention", "indexed_attention") for layer in layers)):
            safe["layer_types"] = layers
        ple = data.get("ple_layer_ids")
        if isinstance(ple, list) and len(ple) <= 256 and all(type(i) is int and 0 < i <= 256 for i in ple):
            safe["ple_layer_ids"] = ple
        return safe
    except (OSError, UnicodeError, ValueError, TypeError, OverflowError):
        return {}


def probe(ckpt_paths: Sequence[str]) -> Qwen4Checkpoint | None:
    """Recognize complete-enough Qwen4 tensors in one or more safetensors files.

    If evidence is incomplete, return None; the original ComfyUI loader retains
    control. Multiple files are supported only when the caller supplies ALL
    paths (ComfyUI's stock single CLIPLoader supplies one).
    """
    if not isinstance(ckpt_paths, (list, tuple)) or not ckpt_paths or len(ckpt_paths) > 128:
        return None
    identities = tuple(_identity(path) for path in ckpt_paths)
    if any(i is None for i in identities):
        return None
    tensors = {}
    for identity in identities:
        header = _header(identity)
        if header is None:
            return None
        if tensors.keys() & header.keys():
            # Avoid silently resolving overlapping/inconsistent shards.
            return None
        tensors.update(header)
    if not tensors:
        return None
    cores = {_core_name(name): shape for name, shape in tensors.items()}
    names = tuple(cores)
    attn_hc = any(".attn_hyper_connection." in name for name in names)
    mlp_hc = any(".mlp_hyper_connection." in name for name in names)
    experts = any(".mlp.experts." in name for name in names)
    moe_gate = any(".mlp.gate." in name for name in names)
    deltanet = any(".linear_attn.A_log" in name for name in names)
    sparse = any(".self_attn.indexer." in name for name in names)
    ple = any(".ple.ple_embedding." in name for name in names)
    if not (attn_hc and mlp_hc and (experts or moe_gate) and (deltanet or sparse or ple)):
        return None

    # Report configuration from tensor metadata first. The optional sidecar
    # supplies the remaining hyperparameters. Never infer W3A8 packing from
    # compressed shapes or claim the quantized matmul path has been validated.
    paths = tuple(i[0] for i in identities)
    sidecar = _read_config(paths)
    embedding = _shape_of(cores, "embed_tokens.weight")
    hc_norm = next((shape for name, shape in cores.items()
                    if name.endswith(".attn_hyper_connection.hc_norm.weight") and len(shape) == 1), None)
    layers = {int(x.group(1)) for name in names for x in [_LAYER.search(name)] if x}
    ple_layers = sorted({int(x.group(1)) + 1 for name in names
                         for x in [_LAYER.search(name)]
                         if x and ".ple." in name})
    hidden = embedding[-1] if embedding and len(embedding) == 2 else None
    vocab = embedding[0] if embedding and len(embedding) == 2 else None
    if ((hidden is not None and sidecar.get("hidden_size", hidden) != hidden)
            or (vocab is not None and sidecar.get("vocab_size", vocab) != vocab)):
        # A sidecar from a different checkpoint must not influence inference
        # parameters, even when its family string is Qwen4.
        sidecar = {}
    if hidden is None and hc_norm and sidecar.get("hc_count"):
        if hc_norm[0] % sidecar["hc_count"] == 0:
            hidden = hc_norm[0] // sidecar["hc_count"]
    layer_count = sidecar.get("num_hidden_layers") or (max(layers) + 1 if layers else None)
    if layer_count is not None and layers and max(layers) >= layer_count:
        # Mismatched sidecar: trust observed weights and avoid mislabeled config.
        sidecar = {}
        layer_count = max(layers) + 1

    return Qwen4Checkpoint(
        architecture="qwen4_moe",
        paths=paths,
        tensor_count=len(tensors),
        evidence=tuple(x for x, yes in (
            ("attn_hyper_connection", attn_hc),
            ("mlp_hyper_connection", mlp_hc),
            ("experts", experts),
            ("moe_gate", moe_gate),
            ("linear_attention", deltanet),
            ("sparse_indexer", sparse),
            ("ple", ple),
        ) if yes),
        num_hidden_layers=layer_count,
        hidden_size=hidden if hidden is not None else sidecar.get("hidden_size"),
        vocab_size=vocab if vocab is not None else sidecar.get("vocab_size"),
        num_experts=sidecar.get("num_experts"),
        num_experts_per_tok=sidecar.get("num_experts_per_tok"),
        hc_count=sidecar.get("hc_count") or (
            hc_norm[0] // hidden if hc_norm and hidden and hc_norm[0] % hidden == 0 else None
        ),
        ple_layer_ids=tuple(ple_layers or sidecar.get("ple_layer_ids", [])),
        has_vision=any(name.startswith(("visual.", "vision.")) for name in names),
        has_mtp=any(name.startswith("mtp.") or ".mtp." in name for name in names),
        has_sparse_attention=sparse,
        config_source=("embedded" if len(paths) == 1 and _embedded_config(paths[0]) is not None else "sidecar") if sidecar else "tensor_shapes",
        config=sidecar,
    )



def main(argv=None):
    """Standalone metadata probe: does not import ComfyUI or load tensor bytes."""
    import argparse
    from dataclasses import asdict
    parser = argparse.ArgumentParser(description="Inspect Qwen4 safetensors header signatures")
    parser.add_argument("checkpoints", nargs="+", help="Single consolidated .safetensors or all shards")
    args = parser.parse_args(argv)
    result = probe(args.checkpoints)
    if result is None:
        print("Qwen4 signature NOT detected. Supply a complete checkpoint or all shards.")
        return 1
    print(json.dumps(asdict(result), indent=2))
    print("Detection only: native Qwen4 generation is not implemented yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
