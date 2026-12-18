"""ComfyUI queue-driven offline converter; no model input is required."""
import gc
from pathlib import Path

from .convert_w3a8 import source_plan, convert, estimate_plan
from .memory import format_placement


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
            "source_directory": ("STRING", {"default": "Qwen4-35B-A3B-Uncensored", "tooltip": "Original Hugging Face model folder containing config.json, the safetensors index, and all weight shards. Relative to ComfyUI/models/LLM, or an absolute path. Source files are never modified."}),
            "output_filename": ("STRING", {"default": "Qwen4-35B-A3B-Uncensored-W3A8.safetensors", "tooltip": "Name of the single self-contained checkpoint saved in ComfyUI/models/LLM. The .safetensors extension is added if omitted. Existing files are never overwritten."}),
            "int8_embeddings": ("BOOLEAN", {"default": True, "tooltip": "Quantize token embeddings and PLE n-gram tables to rowwise INT8 to reduce disk and memory usage. Disable to keep their original precision. Vision and MTP weights are not affected."}),
            "mtp_w4a8": ("BOOLEAN", {"default": True, "tooltip": "Quantize only MTP routed experts to W4A8 ConvRot, with INT8 or original-precision fallback. Saves resident memory when MTP is enabled. Off preserves all MTP weights exactly. Speculative decoding quality is not yet validated."}),
            "int8_output_head": ("BOOLEAN", {"default": True, "tooltip": "Quantize a separate untied language-model output head to INT8 ConvRot using bounded row chunks. Saves about half its weight memory. Tied or unknown heads remain original; reconstruction error above the INT8 cap retains original weights."}),
            "max_error_pct": ("FLOAT", {"default": 20.0, "min": 0.1, "max": 100.0, "step": 0.5, "tooltip": "Maximum relative L2 weight reconstruction error (%) for W3A8 experts. Experts above this limit fall back individually to W4A8 (at most 10%), INT8 (at most 2%), then original precision. Lower values may increase checkpoint size. This is not a measure of generation quality."}),
            "dry_run": ("BOOLEAN", {"default": False, "tooltip": "Inspect source headers and required assets and estimate output size. Does not unload models, quantize weights, write files, or discard partial conversions. The estimate excludes higher-precision fallbacks and some overhead."}),
            "max_experts_per_batch": ("INT", {"default": 16, "min": 1, "max": 64, "step": 1, "tooltip": "Upper limit for adaptive GPU expert batches. Actual batch size depends on free VRAM and expert dimensions. Automatically retries smaller batches on CUDA OOM. Set 1 for conservative single-expert conversion. Does not change the quantization recipe."}),
            "restart_partial": ("BOOLEAN", {"default": False, "tooltip": "Off automatically resumes an interrupted conversion using identical source, settings and compatible software. Turn on only to discard the existing unfinished conversion for this output filename and start over. Never deletes the original model or a completed checkpoint."}),
        }, "optional": {
            "strata_tiles": ("BOOLEAN", {"default": False, "tooltip": "Experimental W3/W4 N16 K256 tile storage. Updated native loader restores canonical bytes on CPU. No direct Strata CUDA support yet."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("checkpoint_path",)
    FUNCTION = "run"
    CATEGORY = "Native LLM API/Qwen4"
    OUTPUT_NODE = True
    DESCRIPTION = "Convert an original Qwen4 Hugging Face checkpoint into a single mixed-precision W3A8 safetensors file. Unloads ComfyUI models before conversion, supports automatic resume, and preserves vision and non-expert MTP weights by default."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # File-producing operation: never silently reuse a cached result.
        return float("nan")

    def run(self, source_directory, output_filename, int8_embeddings, max_error_pct, dry_run, mtp_w4a8=False, restart_partial=False, int8_output_head=False, max_experts_per_batch=16, strata_tiles=False):
        import folder_paths
        import comfy.model_management as mm
        from comfy.utils import ProgressBar
        from .. import shared_clip_cache
        import torch

        source, destination = model_paths(folder_paths.models_dir, source_directory, output_filename)
        if strata_tiles and (not output_filename.strip() or output_filename == "Qwen4-35B-A3B-Uncensored-W3A8.safetensors"):
            source, destination = model_paths(folder_paths.models_dir, source_directory, source.name + "-W3A8-Tiles.safetensors")
        records = source_plan(source, int8_embeddings, mtp_w4a8, int8_output_head)
        if dry_run:
            estimate = estimate_plan(records)
            summary = ("N16 K256 tiles; " if strata_tiles else "Native; ") + ", ".join(f"{mode}: {count}" for mode, count in estimate["counts"].items())
            summary += f"; estimated payload {estimate['estimated_bytes'] / 1e9:.2f} GB (before fallbacks)"
            placement = format_placement(estimate["placement"])
            print(f"[Qwen4 converter] Dry run: {summary}; destination={destination}", flush=True)
            print(f"[Qwen4 converter] {placement}", flush=True)
            return {"ui": {"text": [f"Dry run: {summary}", placement]}, "result": (str(destination),)}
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
                    require_native=True, restart_partial=restart_partial,
                    max_experts=max_experts_per_batch, tiled=strata_tiles)
        finally:
            gc.collect()
            mm.soft_empty_cache(force=True)
        return {"ui": {"text": [str(destination)]}, "result": (str(destination),)}
