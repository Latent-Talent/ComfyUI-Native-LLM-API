"""Self-contained Qwen4 checkpoint assets, stored as raw uint8 tensors.

The header metadata contains the small config for header-only detection.
The manifest and asset files live in the payload, not the header, so a large
tokenizer cannot exceed safetensors' header-size limit. No asset is executed.
"""
from pathlib import Path
from .expert_tiles import TILED_FORMAT, LAYOUT, unpack_bank
import json

PREFIX = "__qwen4_bundle__."
MANIFEST = PREFIX + "manifest.json"
CONFIG_META = "qwen4_config_json"
ASSET_SUFFIXES = {".json", ".jinja", ".txt", ".model", ".tiktoken", ".vocab", ".spm", ".bpe", ".yaml", ".yml", ".py", ".md"}
ASSET_NAMES = {"LICENSE", "NOTICE"}
MAX_ASSET = 128 * 1024 * 1024


def asset_files(src):
    src = Path(src)
    assets = {}
    for path in sorted(src.rglob("*")):
        relative = path.relative_to(src)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if (not path.is_file() or path.name == "model.safetensors.index.json"
                or (path.suffix.lower() not in ASSET_SUFFIXES and path.name not in ASSET_NAMES)):
            continue
        if path.stat().st_size > MAX_ASSET:
            raise ValueError(f"Asset exceeds supported size: {relative}")
        assets[relative.as_posix()] = path
    if "config.json" not in assets:
        raise ValueError("Missing model configuration")
    if not any(Path(k).name in {"tokenizer.json", "tokenizer.model", "vocab.json", "spiece.model", "tokenizer.tiktoken", "tiktoken.model"} for k in assets):
        raise ValueError("Missing supported tokenizer vocabulary/model assets")
    if not any(Path(k).name in {"processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json", "image_processor_config.json"} for k in assets):
        raise ValueError("Missing multimodal processor configuration")
    return assets


def write_bundle(writer, src, manifest):
    assets = asset_files(src)
    config = assets["config.json"].read_text("utf-8")
    if len(config.encode("utf-8")) > 2 * 1024 * 1024:
        raise ValueError("Model config exceeds header limit")
    writer.header["__metadata__"][CONFIG_META] = config
    writer.header["__metadata__"]["qwen4_bundle_version"] = "1"
    entries = {}
    for relative, path in assets.items():
        key = PREFIX + "asset/" + relative
        writer.bytes(key, path.read_bytes())
        entries[relative] = key
    manifest["assets"] = entries
    writer.bytes(MANIFEST, json.dumps(manifest, ensure_ascii=False, allow_nan=False,
                                      separators=(",", ":")).encode("utf-8"))
    return assets


def read_bytes(reader, name):
    tensor = reader.get_tensor(name)
    if str(tensor.dtype) != "torch.uint8" or tensor.ndim != 1:
        raise ValueError(f"Invalid bundle tensor: {name}")
    if tensor.numel() > MAX_ASSET:
        raise ValueError(f"Bundle tensor too large: {name}")
    return tensor.cpu().numpy().tobytes()


def read_manifest(reader):
    result = json.loads(read_bytes(reader, MANIFEST))
    if result.get("format") not in {TILED_FORMAT, "qwen4-comfy-w3a8-v1", "qwen4-comfy-w3a8-v2"}:
        raise ValueError("Unsupported Qwen4 manifest format")
    return result


def read_asset(reader, relative, manifest=None):
    manifest = read_manifest(reader) if manifest is None else manifest
    key = manifest["assets"][relative]
    if key != PREFIX + "asset/" + relative:
        raise ValueError("Invalid asset mapping")
    return read_bytes(reader, key)



def expert_group_state_dict(reader, group):
    """Return one native ComfyUI MoEExperts group; routing IDs use expert_indices."""
    mapping = {"packed": "weight", "metadata": "comfy_quant"}
    state = {mapping.get(suffix, suffix): reader.get_tensor(key)
            for suffix, key in group["tensors"].items()}
    if "packed_layout" in group:
        import torch
        if group["packed_layout"] != LAYOUT:
            raise ValueError("Unknown Qwen4 expert tile layout")
        bits = {"w3a8":3, "w4a8":4}[group["precision"]]
        state["weight"] = torch.from_numpy(unpack_bank(state["weight"].cpu().numpy(), bits))
    return state
