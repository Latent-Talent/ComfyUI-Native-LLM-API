"""Workflow-local Qwen4 options, independent of process environment overrides."""


def validate_settings(vram_mode, cache_mode, expert_page_size, mtp_override, prefill_chunk_size, profile_decode):
    if vram_mode not in ("auto", "dynamic", "full"):
        raise ValueError("Invalid Qwen4 VRAM mode")
    if cache_mode not in ("resident", "paged"):
        raise ValueError("Invalid Qwen4 cache mode")
    if vram_mode == "full" and cache_mode == "paged":
        raise ValueError("Paged cache requires dynamic VRAM mode")
    if type(expert_page_size) is not int or not 1 <= expert_page_size <= 256:
        raise ValueError("Expert page size must be 1–256")
    if mtp_override not in ("node", "off", "2"):
        raise ValueError("Invalid MTP override")
    if type(prefill_chunk_size) is not int or not 1 <= prefill_chunk_size <= 1024:
        raise ValueError("Prefill chunk size must be 1–1024")
    if type(profile_decode) is not bool:
        raise ValueError("Profile decode must be boolean")
    return dict(vram_mode=vram_mode, cache_mode=cache_mode, expert_page_size=expert_page_size,
                mtp_override=mtp_override, prefill_chunk_size=prefill_chunk_size,
                profile_decode=profile_decode)


def resolve_settings(explicit, mode, forced=False):
    if explicit is None:
        return {}  # stock loader retains existing launch defaults
    result = validate_settings(**explicit)
    if result["cache_mode"] == "paged" and mode != "dynamic":
        if forced:
            # ComfyUI's non-dynamic delegate must remain executable.
            result["cache_mode"] = "resident"
        else:
            raise RuntimeError("Paged cache requested but native dynamic VRAM is unavailable")
    return result


def override_mtp(args, kwargs, mode):
    if mode == "node":
        return args, kwargs
    kwargs = dict(kwargs)
    if len(args) > 9:
        args = (*args[:9], mode, *args[10:])
        kwargs.pop("mtp", None)
    else:
        kwargs["mtp"] = mode
    return args, kwargs
