"""Opt-in ComfyUI native resident-layer pinning.

This is a scoped resident-bank optimization, not cross-layer lookahead.
The native pin API owns its transfer buffers and pins. Never keep a lease
on a miss or leave stale _prefetch markers after a failed forward.
"""
import logging
import torch

LOG = logging.getLogger("native_llm_api.qwen4.prefetch")


def install_prefetch(layers):
    try:
        import comfy.model_prefetch as prefetch
        import comfy.model_management as mm
    except ImportError:
        LOG.warning("Qwen4 native prefetch API unavailable")
        return
    if not all(callable(getattr(prefetch, k, None))
               for k in ("pin_modules", "cleanup_prefetched_modules")):
        LOG.warning("Qwen4 native prefetch API unavailable")
        return

    def cleanup(layer, modules, stream, device):
        if stream is not None:
            stream.wait_stream(mm.current_stream(device))
        prefetch.cleanup_prefetched_modules(layer, modules)

    def before(layer, args, kwargs):
        x = args[0] if args else kwargs.get("hidden_states")
        if not torch.is_tensor(x) or not x.is_cuda:
            return
        modules = [m for m in layer.modules() if getattr(m, "_v", None) is not None]
        # Fine-grained pages must not all be faulted during sparse decode.
        if not modules or len(modules) > 64:
            return
        if any(getattr(m, "_v_signature", None) is None or hasattr(m, "_prefetch")
               or getattr(m, "weight_function", ()) or getattr(m, "bias_function", ())
               for m in modules):
            return
        # Combined-linears require complete membership. Do not pin a partial group.
        members = set(modules)
        for m in modules:
            group = getattr(m, "_combined_linear", None)
            if group is not None and not set(group.linears).issubset(members):
                return
        stream = None
        try:
            stream, resident = prefetch.pin_modules(modules, x.device, dtype=None)
            if resident and all(getattr(m, "_prefetch", {}).get("resident", False) for m in modules):
                layer._qwen4_lease = (modules, stream, x.device)
                return
        except Exception:
            # Failure to pin must not leak the partially created native state.
            cleanup(layer, [m for m in modules if hasattr(m, "_prefetch")], stream, x.device)
            raise
        cleanup(layer, modules, stream, x.device)

    def after(layer, args, kwargs, output):
        lease = getattr(layer, "_qwen4_lease", None)
        if lease is not None:
            del layer._qwen4_lease
            cleanup(layer, *lease)

    for layer in layers:
        if getattr(layer, "_qwen4_prefetch_installed", False):
            continue
        layer.register_forward_pre_hook(before, with_kwargs=True)
        layer.register_forward_hook(after, with_kwargs=True, always_call=True)
        layer._qwen4_prefetch_installed = True
