"""Qwen4 dispatch through the shared native ComfyUI CLIP loader hook."""
import logging

from .checkpoint import probe

LOG = logging.getLogger("native_llm_api.qwen4")


class Qwen4ImplementationPending(RuntimeError):
    """A recognized Qwen4 checkpoint is not in the supported converted format."""


def maybe_load(arguments):
    paths = arguments.get("ckpt_paths")
    detected = probe(paths)
    if detected is None:
        return None
    LOG.info("Qwen4 checkpoint detected: layers=%s hidden=%s experts=%s",
             detected.num_hidden_layers, detected.hidden_size, detected.num_experts)
    if len(paths) != 1 or detected.config_source != "embedded":
        raise Qwen4ImplementationPending(
            "Qwen4 checkpoint recognized; native text loading requires a single v2 "
            "checkpoint with embedded configuration produced by Qwen4 W3A8 Converter."
        )
    from .runtime import build_clip
    return build_clip(paths[0], arguments)
