"""ComfyUI queue-driven offline converter; no model input is required."""
import gc
from pathlib import Path

from .convert_w3a8 import source_plan, convert, estimate_plan


def model_paths(models_dir, source_directory, output_filename):
    root = Path(models_dir) / "LLM"
    source = Path(source_directory).expanduser()
    if not source.is_absolute():
        source = root / source
    source = source.resolve()
    name = output_filename.strip() or source.name + "-W3A8.safetensors"
    if "/" in name or "\\" in name or name in {".", ".."}:
        raise ValueError("Output must be a filename, not a directory or path")
    if not name.lower().endswith(".safetensors"):
        name += ".safetensors"
    destination = (root / name).resolve()
    if destination.parent != root.resolve() or source in destination.parents:
        raise ValueError("Output must be in models/LLM and outside the source directory")
    return source, destination


class Qwen4W3A8Converter:
    """Standalone output node that releases resident model VRAM before conversion."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source_directory": ("STRING", {"default": "Qwen4-35B-A3B-Uncensored"}),
            "output_filename": ("STRING", {"default": "Qwen4-35B-A3B-Uncensored-W3A8.safetensors"}),
            "int8_embeddings": ("BOOLEAN", {"default": True}),
            "mtp_w4a8": ("BOOLEAN", {"default": False}),
            "max_error_pct": ("FLOAT", {"default": 20.0, "min": 0.1, "max": 100.0, "step": 0.5}),
            "dry_run": ("BOOLEAN", {"default": False}),
            "restart_partial": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("checkpoint_path",)
    FUNCTION = "run"
    CATEGORY = "Native LLM API/Qwen4"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # File-producing operation: never silently reuse a cached result.
        return float("nan")

    def run(self, source_directory, output_filename, int8_embeddings, max_error_pct, dry_run, mtp_w4a8=False, restart_partial=False):
        import folder_paths
        import comfy.model_management as mm
        from comfy.utils import ProgressBar
        from .. import shared_clip_cache
        import torch

        source, destination = model_paths(folder_paths.models_dir, source_directory, output_filename)
        records = source_plan(source, int8_embeddings, mtp_w4a8)
        if dry_run:
            estimate = estimate_plan(records)
            summary = ", ".join(f"{mode}: {count}" for mode, count in estimate["counts"].items())
            summary += f"; estimated payload {estimate['estimated_bytes'] / 1e9:.2f} GB (before fallbacks)"
            print(f"[Qwen4 converter] Dry run: {summary}; destination={destination}", flush=True)
            return {"ui": {"text": [f"Dry run: {summary}"]}, "result": (str(destination),)}
        if destination.exists():
            raise FileExistsError(f"Destination already exists: {destination}")
        if not torch.cuda.is_available():
            raise RuntimeError("Qwen4 W3A8 conversion node requires CUDA")
        mm.throw_exception_if_processing_interrupted()
        # The normal ComfyUI executor serializes queued prompts. Do not reset
        # the active executor or mutate its output cache while it is running.
        # Models with external references may still retain CPU allocations.
        print("[Qwen4 converter] Unloading models and clearing memory", flush=True)
        shared_clip_cache.clear()
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache(force=True)
        device = str(mm.get_torch_device())
        if not device.startswith("cuda"):
            raise RuntimeError(f"Expected a CUDA ComfyUI device, got {device}")
        free, total = torch.cuda.mem_get_info(device)
        print(f"[Qwen4 converter] CUDA free {free / 2**30:.2f} / {total / 2**30:.2f} GiB", flush=True)
        progress = ProgressBar(len(records) + 1)
        try:
            convert(source, destination, records, device, max_error_pct,
                    progress=progress.update_absolute,
                    interrupt=mm.throw_exception_if_processing_interrupted,
                    require_native=True, restart_partial=restart_partial)
        finally:
            gc.collect()
            mm.soft_empty_cache(force=True)
        return {"ui": {"text": [str(destination)]}, "result": (str(destination),)}
