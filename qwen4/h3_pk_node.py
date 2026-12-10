"""Attach a published H3 key to a clone of the shared native Qwen4 CLIP."""
from pathlib import Path

import folder_paths

from .h3_pk import H3Adapter, load_key


def key_root():
    return Path(folder_paths.models_dir) / "clip_projections"


def available_keys():
    root = key_root()
    return sorted(str(p.relative_to(root)) for p in root.rglob("*.safetensors")
                  if p.name != "h3_qwen32b_token0_sink.safetensors")


class Qwen4H3PatchCLIP:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",),
            "key_file": (available_keys() or ["(no H3 keys found)"],),
            "strength": ("FLOAT", {"default": 1., "min": 0., "max": 2., "step": .05}),
            "text_lora_strength": ("FLOAT", {"default": 1., "min": 0., "max": 2., "step": .05}),
            "inject_token0_sink": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("clip",)
    FUNCTION = "patch"
    CATEGORY = "Native LLM API/Qwen4"

    def patch(self, clip, key_file, strength=1., text_lora_strength=1., inject_token0_sink=True):
        if not callable(getattr(clip, "with_h3_adapter", None)):
            raise ValueError("Load Qwen4 using the native Load CLIP or Qwen4 CLIP Loader first")
        root = key_root().resolve()
        path = (root / key_file).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Select a key from ComfyUI/models/clip_projections")
        return (clip.with_h3_adapter(H3Adapter(load_key(path), strength, text_lora_strength,
                                                inject_token0_sink)),)
