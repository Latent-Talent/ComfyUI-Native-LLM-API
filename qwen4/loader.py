"""Qwen4 native CLIPLoader routing, phase 1.

This module is intentionally a safe placeholder until the PyTorch Qwen4
architecture, tokenizer, caches and generation loop are actually implemented.
It intercepts only positively identified Qwen4 checkpoints and reports the
recognized configuration. All other models continue into the original loader.

DO NOT return a fake CLIP object; Generate Text requires actual inference.
"""
import logging

from .checkpoint import probe

LOG = logging.getLogger("native_llm_api.qwen4")


class Qwen4ImplementationPending(RuntimeError):
    """Recognized checkpoint, but no native Qwen4 inference engine yet."""


def maybe_load(arguments):
    """Optional handler for SharedClipCache's existing comfy.sd.load_clip hook.

    Return None for non-Qwen4 models, allowing ComfyUI's regular loader to run.
    Called only on cache misses or unsupported cache-key configurations.
    """
    detected = probe(arguments.get("ckpt_paths"))
    if detected is None:
        return None

    LOG.info(
        "Qwen4 checkpoint detected: layers=%s hidden=%s vocab=%s experts=%s "
        "hyper_streams=%s ple_layers=%s sparse=%s vision=%s mtp=%s",
        detected.num_hidden_layers, detected.hidden_size, detected.vocab_size,
        detected.num_experts, detected.hc_count, detected.ple_layer_ids,
        detected.has_sparse_attention, detected.has_vision, detected.has_mtp,
    )
    # Phase 2 will construct a standard comfy.sd.CLIP with real Qwen4
    # PyTorch modules, a tokenizer, and ModelPatcher-managed parameters.
    raise Qwen4ImplementationPending(
        "Qwen4 checkpoint recognized"
        f" ({detected.num_hidden_layers or '?'} layers,"
        f" hidden {detected.hidden_size or '?'},"
        f" {detected.num_experts or '?'} experts). "
        "Native Qwen4 inference is not implemented yet on the qwen4-dev branch. "
        "The loader hook is working; do not use Generate Text with Qwen4 until "
        "the Qwen4 PyTorch model, tokenizer, and cache are implemented."
    )
