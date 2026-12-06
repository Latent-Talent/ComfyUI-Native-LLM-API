"""Opt-in-at-extension-load shared CLIP weight reuse for stock ComfyUI loaders.

Both the Native LLM API graph and normal ComfyUI CLIPLoader call
comfy.sd.load_clip(). Intercept that function early in ComfyUI startup so
identical loads can reuse the same model and tokenizer, with independent CLIP
wrappers returned via clip.clone().

This does NOT create an additional model loader or bypass ModelPatcher:
ComfyUI's original loader still creates each cache miss and handles VRAM
management. Weak references track other live CLIP outputs. One clean CLIP wrapper is
retained for cross-workflow reuse because ComfyUI's classic execution cache
prunes previous workflow outputs before loading the next workflow. The
explicit API model-free operation or ComfyUI model unload releases this retained wrapper.
"""
import functools
import json
import struct
import inspect
import logging
import os
import threading
import weakref

LOG = logging.getLogger("native_llm_api.clip_reuse")

# ComfyUI's detect_te_model() recognizes Qwen3.5/3.8 27B from these
# actual tensor names/shapes. All CLIPType values enter the exact same
# qwen35_27b model/tokenizer branch for this architecture.
_QWEN35_27B = "__qwen35_27b_architecture__"


@functools.lru_cache(maxsize=32)
def _type_independent_architecture(file_identity):
    """Inspect only a bounded safetensors header; no weights are loaded.

    Return a canonical model family ONLY when ComfyUI's detected architecture
    is known to be independent of its CLIPType. On any ambiguity, keep strict
    type matching. The file identity includes modification time and size.
    """
    path = file_identity[0]
    if not path.lower().endswith((".safetensors", ".sft")):
        return None
    try:
        with open(path, "rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                return None
            (header_len,) = struct.unpack("<Q", prefix)
            if not 0 < header_len <= 64 * 1024 * 1024:
                return None
            header = json.loads(handle.read(header_len))
        a_log = header.get("model.language_model.layers.0.linear_attn.A_log")
        norm = header.get("model.language_model.layers.0.input_layernorm.weight")
        if (isinstance(a_log, dict) and isinstance(norm, dict)
                and norm.get("shape") == [5120]):
            return _QWEN35_27B
    except (OSError, ValueError, MemoryError, OverflowError, UnicodeDecodeError):
        return None
    return None


class SharedClipCache:
    """Weak, per-checkpoint CLIP cache shared by stock loader calls."""

    def __init__(self):
        self._lock = threading.RLock()
        self._clips = weakref.WeakValueDictionary()
        self._hot_key = None
        self._hot_clip = None
        self._installed_module = None
        self._wrapper = None
        self._original = None
        self._custom_loader = None  # optional checkpoint-specific dispatcher
        self._unload_module = None
        self._unload_wrapper = None
        self._loaded = 0
        self._reused = 0

    @staticmethod
    def _file_identity(filename):
        if not isinstance(filename, (str, os.PathLike)):
            return None
        try:
            path = os.path.realpath(os.fspath(filename))
            st = os.stat(path)
            if not os.path.isfile(path):
                return None
            return (path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        except (OSError, ValueError, TypeError):
            return None

    @staticmethod
    def _embedding_identity(directory):
        if directory is None:
            return ()
        if isinstance(directory, (str, os.PathLike)):
            directory = [directory]
        if not isinstance(directory, (tuple, list)):
            return None
        try:
            return tuple(os.path.realpath(os.fspath(p)) for p in directory)
        except (OSError, TypeError, ValueError):
            return None

    def _key(self, bound):
        values = bound.arguments
        paths = values.get("ckpt_paths")
        if not isinstance(paths, (tuple, list)) or not paths:
            return None
        file_ids = tuple(self._file_identity(p) for p in paths)
        if any(identity is None for identity in file_ids):
            return None

        embeddings = self._embedding_identity(values.get("embedding_directory"))
        if embeddings is None:
            return None

        # No cross-configuration sharing. The native CLIPLoader uses {} for
        # default device and {"load_device": cpu, "offload_device": cpu} for
        # explicit CPU loading. Arbitrary custom ops/patching must not share.
        options = values.get("model_options", {})
        if not isinstance(options, dict):
            return None
        if not options:
            device_key = ()
        elif (set(options) == {"load_device", "offload_device"}
              and all(str(options[key]) == "cpu" for key in options)):
            device_key = (("load_device", "cpu"), ("offload_device", "cpu"))
        else:
            return None

        clip_type = values.get("clip_type")
        try:
            hash(clip_type)
        except TypeError:
            return None
        # Qwen3.5/3.8 27B always takes the qwen35_27b implementation in
        # comfy.sd.load_text_encoder_state_dicts(), independent of CLIPType.
        # Normalizing only this proven family avoids duplicate VRAM allocations
        # when a workflow uses minimax and the API uses stable_diffusion.
        if len(file_ids) == 1:
            clip_type = _type_independent_architecture(file_ids[0]) or clip_type
        disable_dynamic = values.get("disable_dynamic", False)
        if type(disable_dynamic) is not bool or disable_dynamic:
            # Non-dynamic patcher creation may require freshly initialized
            # weights; never return an existing dynamic patcher's clone.
            return None
        return (file_ids, embeddings, clip_type, device_key, disable_dynamic)

    def load_configured_qwen4(self, checkpoint, embeddings, structural, factory):
        """One retained, unpatched CLIP wrapper per last-used configuration.

        Runtime-only options belong to the returned clone, never this base.
        Use the existing unload hook and retain at most one hot wrapper.
        """
        identity = self._file_identity(checkpoint)
        directory = self._embedding_identity(embeddings)
        if identity is None or directory is None:
            return factory()
        key = ((identity,), directory, "__qwen4_configured__", tuple(sorted(structural.items())), False)
        with self._lock:
            # Only the retained clean wrapper is eligible; live node outputs
            # may carry patches or custom options applied by consumers.
            cached = self._hot_clip if self._hot_key == key else None
            if cached is not None:
                clone = cached.clone()
                self._clips[key] = clone
                self._reused += 1
                LOG.info("Qwen4 reusing CLIP weights; execution options are workflow-local")
                return clone
            # Release only our previous strong cache reference before loading
            # a different structure. ComfyUI still owns any live old models.
            self._hot_clip = self._hot_key = None
            base = factory()
            if base is None:
                return None
            self._clips[key] = base
            self._hot_clip, self._hot_key = base.clone(), key
            self._loaded += 1
            return base

    def find_live_type_for(self, checkpoint, embedding_directory):
        """Find a stock CLIPLoader type already cached for this exact file."""
        checkpoint_id = self._file_identity(checkpoint)
        embedding_id = self._embedding_identity(embedding_directory)
        if checkpoint_id is None or embedding_id is None:
            return None
        with self._lock:
            entries = []
            if self._hot_clip is not None and self._hot_key is not None:
                entries.append((self._hot_key, self._hot_clip))
            entries.extend(self._clips.items())
            for key, clip in entries:
                if clip is None:
                    continue
                file_ids, embeddings, clip_type, device_key, disable_dynamic = key
                if (file_ids == (checkpoint_id,) and embeddings == embedding_id
                        and device_key == () and not disable_dynamic):
                    if clip_type == _QWEN35_27B:
                        # Both options build the same Qwen model, so the
                        # ordinary API auto fallback (minimax) is sufficient.
                        return "minimax"
                    return getattr(clip_type, "name", "").lower() or (
                        clip_type if isinstance(clip_type, str) else None)
        return None

    def register_custom_loader(self, loader):
        """Register an optional model-specific loader before new CLIP loads.

        The caller handles only positively identified checkpoints and returns
        None for all others. The shared cache remains the sole comfy.sd.load_clip
        hook so its install status and weight reuse are not disrupted.
        """
        if not callable(loader):
            raise TypeError("custom CLIP loader must be callable")
        with self._lock:
            if self._custom_loader is not None and self._custom_loader is not loader:
                raise RuntimeError("a custom CLIP loader is already registered")
            self._custom_loader = loader

    def install(self, sd_module):
        """Wrap the original ComfyUI load_clip API only once per installation."""
        with self._lock:
            if self._installed_module is sd_module and sd_module.load_clip is self._wrapper:
                return False

            if self._installed_module is not None:
                LOG.warning("Shared CLIP cache already installed on another module; leaving it intact")
                return False

            original = sd_module.load_clip
            signature = inspect.signature(original)

            @functools.wraps(original)
            def shared_load_clip(*args, **kwargs):
                bound = None
                try:
                    bound = signature.bind(*args, **kwargs)
                    bound.apply_defaults()
                    key = self._key(bound)
                except (TypeError, ValueError, OSError):
                    key = None

                def load_uncached():
                    if bound is not None and self._custom_loader is not None:
                        custom_result = self._custom_loader(bound.arguments)
                        if custom_result is not None:
                            return custom_result
                    return original(*args, **kwargs)

                if key is None:
                    return load_uncached()

                with self._lock:
                    cached = self._hot_clip if self._hot_key == key else self._clips.get(key)
                    if cached is not None:
                        # Clone isolates per-workflow tokenizer options, patcher
                        # patches and CLIP fields, but keeps the same underlying
                        # cond_stage_model and thus the same resident weights.
                        clone = cached.clone()
                        self._clips[key] = clone
                        # Keep only one clean wrapper alive between workflows.
                        # Without this the old UI/API node is pruned at prompt
                        # start, and the weak entry can disappear before reuse.
                        if self._hot_key != key:
                            self._hot_clip = clone.clone()
                            self._hot_key = key
                        self._reused += 1
                        LOG.info("Native LLM API: sharing existing ComfyUI CLIP weights")
                        return clone
                    clip = load_uncached()
                    try:
                        self._clips[key] = clip
                        self._hot_clip = clip.clone()
                        self._hot_key = key
                    except (TypeError, AttributeError):
                        # Custom output lacks weakref/clone; do not cache it.
                        self._clips.pop(key, None)
                        self._hot_clip = None
                        self._hot_key = None
                        return clip
                    self._loaded += 1
                    return clip

            self._installed_module = sd_module
            self._original = original
            self._wrapper = shared_load_clip
            sd_module.load_clip = shared_load_clip
            LOG.info("Native LLM API: shared CLIP weight reuse installed for standard ComfyUI loaders")
            return True

    def install_unload_hook(self, model_management_module):
        """Release retained CLIP weights when ComfyUI itself unloads models."""
        with self._lock:
            if (self._unload_module is model_management_module
                    and model_management_module.unload_all_models is self._unload_wrapper):
                return False
            if self._unload_module is not None:
                return False
            original = model_management_module.unload_all_models

            @functools.wraps(original)
            def unloading(*args, **kwargs):
                try:
                    return original(*args, **kwargs)
                finally:
                    self.clear()

            model_management_module.unload_all_models = unloading
            self._unload_module = model_management_module
            self._unload_wrapper = unloading
            return True

    def clear(self):
        """Release the retained wrapper without unloading another user's CLIP.

        ComfyUI keeps ownership of any CLIP it still has in node outputs or
        loaded ModelPatchers. Clearing only releases our cache references.
        """
        with self._lock:
            self._clips.clear()
            self._hot_clip = None
            self._hot_key = None

    def stats(self):
        """Only counts, no model names or private paths."""
        with self._lock:
            return {
                "installed": self._installed_module is not None
                             and self._installed_module.load_clip is self._wrapper,
                "cache_entries_alive": len(self._clips),
                "hot_clip_retained": self._hot_clip is not None,
                "unload_hook_installed": self._unload_module is not None
                                          and self._unload_module.unload_all_models is self._unload_wrapper,
                "loaded": self._loaded,
                "reused": self._reused,
            }


shared_clip_cache = SharedClipCache()


def register_custom_loader(loader):
    return shared_clip_cache.register_custom_loader(loader)


def install():
    import comfy.sd
    import comfy.model_management
    installed = shared_clip_cache.install(comfy.sd)
    shared_clip_cache.install_unload_hook(comfy.model_management)
    return installed


def stats():
    return shared_clip_cache.stats()


def find_live_type_for(checkpoint, embedding_directory):
    return shared_clip_cache.find_live_type_for(checkpoint, embedding_directory)


def clear():
    return shared_clip_cache.clear()
