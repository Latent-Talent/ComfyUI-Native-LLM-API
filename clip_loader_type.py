"""Select the standard ComfyUI CLIPLoader type for the API.

'auto' prefers an already-shared native CLIP of the exact same model,
then uses a conservative filename-family default. Explicit type always wins.
"""

# ComfyUI nodes.CLIPLoader (not DualCLIPLoader) options.
CLIP_TYPES = (
    "stable_diffusion", "stable_cascade", "sd3", "stable_audio", "mochi",
    "ltxv", "pixart", "cosmos", "lumina2", "wan", "hidream", "chroma",
    "ace", "omnigen2", "qwen_image", "hunyuan_image", "flux2",
    "ovis", "longcat_image", "cogvideox", "lens", "pixeldit",
    "ideogram4", "boogu", "krea2", "joyimage", "mage",
    "minimax", "yue2", "flux3", "moss_image", "fibo2", "pan2",
)
OPTIONS = ("auto",) + CLIP_TYPES


def select_clip_type(model_name, configured="auto", existing=None):
    """Return ComfyUI CLIPLoader's type string.

    No silent fallback for an explicitly requested type. Existing cached
    types are trusted only when among the supported standard loader types.
    """
    if configured not in OPTIONS:
        raise ValueError("Unsupported ComfyUI CLIP loader type")
    if configured != "auto":
        return configured
    if existing in CLIP_TYPES:
        return existing

    # Qwen3.8-Flash-Next LLMs are commonly loaded as 'minimax' in ComfyUI.
    # This matches the stock loader selection shown for Qwen3.8 checkpoints.
    lower = model_name.casefold()
    if "qwen3.8" in lower or "qwen3_8" in lower or "qwen3-8" in lower or "qwen38" in lower:
        return "minimax"

    # Preserve legacy API behavior for other families until we can observe
    # a previously loaded matching CLIP or the user configures its type.
    return "stable_diffusion"
