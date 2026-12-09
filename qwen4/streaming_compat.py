"""Compatibility bridge for Qwen4 token progress reporting across ComfyUI releases.

Recent ComfyUI exposes comfy.text_encoders.token_stream.report_generated_tokens.
Older builds may have no token callback API at all. Missing OPTIONAL progress
hooks must never break generation. When unavailable, text is still returned by
clip.generate() to the calling Generate Text node, but live token previews are
not emitted by ComfyUI. API requests have a separate direct token sink.

Do not install or monkeypatch a substitute module into comfy: that would
masquerade as an upstream API and could affect unrelated nodes.
"""
import importlib
import logging
from functools import lru_cache

LOG = logging.getLogger("native_llm_api.qwen4")


def _no_progress_callback(_token_ids):
    return None


@lru_cache(maxsize=1)
def get_token_reporter():
    """Prefer native ComfyUI token streaming, with a safe old-build fallback."""
    for module_name in (
        "comfy.text_encoders.token_stream",
        "comfy.text_encoders.llama",
    ):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            # Missing optional stream API is expected in some ComfyUI builds.
            # Never mask missing torch, Comfy Kitchen, or other real deps.
            if error.name not in (
                "comfy", "comfy.text_encoders",
                "comfy.text_encoders.token_stream",
                "comfy.text_encoders.llama",
            ):
                raise
            continue
        reporter = getattr(module, "report_generated_tokens", None)
        if callable(reporter):
            return reporter
    LOG.warning(
        "Qwen4: installed ComfyUI has no token-stream progress callback. "
        "Text-only generation will work; incremental text preview is disabled. "
        "Update ComfyUI for native token streaming."
    )
    return _no_progress_callback


def get_generation_reporter():
    """Compose native previews with the request-local API token sink.

    Resolve the sink per generation, never cache a request callback. Both
    ordinary decoding and speculative verification call this on accepted
    CPU token IDs outside CUDA graph capture.
    """
    native = get_token_reporter()
    # Standalone qwen4 imports are used by reference tests and conversion tools.
    # In ComfyUI, use the same package instance as the API worker.
    if "." not in __package__:
        return native
    from ..streaming import current_token_sink
    sink = current_token_sink()
    if sink is None:
        return native

    def report(token_ids):
        sink(token_ids)
        native(token_ids)

    return report
