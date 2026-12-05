"""Request-local bridge from Qwen4 DynamicCache to native writable AIMDO storage.

Only the large, fixed-capacity KV arrays and DeltaNet recurrent matrices are
paged. QSA compressed indices/tails, PLE convolution/token context, length
counters, and speculative rollback history keep the reference implementation.
The cache still exposes *logical* dynamic KV length; attention never sees the
unused capacity. No Transformers or ComfyUI class is globally modified.
"""
import logging
from contextlib import ExitStack, contextmanager

import torch
from torch import nn

LOG = logging.getLogger("native_llm_api.qwen4.paged_cache")


def cache_layout(config, capacity, dtype):
    capacity = int(capacity)
    if capacity <= 0:
        raise ValueError("Qwen4 cache capacity must be positive")
    layout = []
    for kind in config.layer_types:
        if kind == "indexed_attention":
            shape = (1, int(config.num_key_value_heads), capacity, int(config.head_dim))
            layout.append({"keys": (shape, dtype), "values": (shape, dtype)})
        elif kind == "linear_attention":
            shape = (1, int(config.linear_num_value_heads),
                     int(config.linear_key_head_dim), int(config.linear_value_head_dim))
            layout.append({"recurrent": (shape, torch.float32)})
        else:
            raise ValueError("Unsupported Qwen4 paged-cache layer: " + kind)
    return layout


def append_kv(layer, keys, values):
    """Append only the new rows into the currently leased backing."""
    backing = getattr(layer, "_qwen4_active_kv", None)
    if backing is None:
        raise RuntimeError("Qwen4 paged KV update outside its layer lease")
    k, v = backing
    start = layer.keys.shape[-2] if layer.is_initialized else 0
    end = start + keys.shape[-2]
    if (keys.ndim != 4 or values.shape != keys.shape
            or keys.shape[:2] != k.shape[:2] or keys.shape[-1] != k.shape[-1]
            or keys.dtype != k.dtype or values.dtype != v.dtype
            or keys.device != k.device or values.device != v.device
            or end > k.shape[-2]):
        raise RuntimeError("Qwen4 paged KV shape, dtype, device or capacity mismatch")
    k[..., start:end, :].copy_(keys)
    v[..., start:end, :].copy_(values)
    layer.device = keys.device
    layer.is_initialized = True
    layer.keys = k[..., :end, :]
    layer.values = v[..., :end, :]
    return layer.keys, layer.values


class PagedCacheSession:
    """Lease only one layer at a time; never retain a VBAR tensor after release.

    Backing is a provider of layer leases. A CPU provider can exercise the
    identical logical cache adapter in reference parity tests.
    """
    def __init__(self, cache, layers, backing, layout):
        if len(cache.layers) != len(layers) or len(layers) != len(layout):
            raise ValueError("Qwen4 cache/model layer count mismatch")
        self.cache, self.layers = cache, layers
        self.backing, self.layout = backing, layout
        self.handles, self.active, self.replaced = [], {}, []
        self.original_crop = None

    @contextmanager
    def lease(self, i):
        layer = self.cache.layers[i]
        with self.backing.lease(i) as storage:
            if "keys" in storage:
                k, v = storage["keys"], storage["values"]
                n = layer.keys.shape[-2] if layer.is_initialized else 0
                if layer.is_initialized:
                    layer.keys, layer.values = k[..., :n, :], v[..., :n, :]
                layer._qwen4_active_kv = (k, v)
            elif layer.is_recurrent_states_initialized[0]:
                layer.recurrent_states[0] = storage["recurrent"]
            try:
                yield
            finally:
                if "keys" in storage:
                    # Preserve length/shape only. No access to a leased address
                    # is permitted between decoder calls.
                    if layer.is_initialized:
                        n = layer.keys.shape[-2]
                        shape = (*k.shape[:-2], n, k.shape[-1])
                        layer.keys = torch.empty(shape, dtype=k.dtype, device="meta")
                        layer.values = torch.empty(shape, dtype=v.dtype, device="meta")
                    layer._qwen4_active_kv = None
                elif layer.is_recurrent_states_initialized[0]:
                    r = storage["recurrent"]
                    current = layer.recurrent_states[0]
                    if current.shape != r.shape or current.dtype != r.dtype or current.device != r.device:
                        raise RuntimeError("Qwen4 recurrent cache geometry differs from writable backing")
                    if current.data_ptr() != r.data_ptr():
                        r.copy_(current)
                    layer.recurrent_states[0] = torch.empty(r.shape, dtype=r.dtype, device="meta")

    def crop(self, tokens_to_remove):
        # Reference QSA crop only slices the logical KV shape, and restores
        # its own compressed tails. Recurrent crop may select a history tensor,
        # which must be written into the native recurrent matrix.
        for i, layer in enumerate(self.cache.layers):
            if "recurrent" in self.layout[i] and layer.is_recurrent_states_initialized[0]:
                with self.lease(i):
                    layer.crop(tokens_to_remove)
            else:
                layer.crop(tokens_to_remove)

    def __enter__(self):
        try:
            for i, (decoder, layer, fields) in enumerate(zip(self.layers, self.cache.layers, self.layout)):
                if "keys" in fields:
                    if not hasattr(layer, "compression_tails") or layer.is_initialized:
                        raise RuntimeError("Qwen4 paged cache requires fresh indexed DynamicCache layers")
                    if "update" in vars(layer):
                        raise RuntimeError("Qwen4 cache already has an instance update adapter")
                    # Instance-local replacement of the append operation, not
                    # the reference attention/compression/rollback mathematics.
                    layer.update = lambda k, v, *a, _layer=layer, **kw: append_kv(_layer, k, v)
                    self.replaced.append(layer)
                elif not hasattr(layer, "is_recurrent_states_initialized"):
                    raise RuntimeError("Qwen4 paged cache requires reference recurrent cache layers")

                def before(module, args, kwargs, idx=i):
                    if kwargs.get("cache") is not self.cache:
                        return
                    if idx in self.active:
                        raise RuntimeError("Nested Qwen4 cache layer lease")
                    ctx = self.lease(idx)
                    ctx.__enter__()
                    self.active[idx] = ctx

                def after(module, args, kwargs, output, idx=i):
                    ctx = self.active.pop(idx, None)
                    if ctx is not None:
                        ctx.__exit__(None, None, None)

                self.handles.append(decoder.register_forward_pre_hook(before, with_kwargs=True))
                self.handles.append(decoder.register_forward_hook(after, with_kwargs=True, always_call=True))
            if "crop" in vars(self.cache):
                raise RuntimeError("Qwen4 cache already has an instance crop adapter")
            self.cache.crop = self.crop
            self.original_crop = True
            return self.cache
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type, exc, tb):
        # Unhook even after interruption or failed forward.
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        try:
            for ctx in self.active.values():
                ctx.__exit__(exc_type, exc, tb)
        finally:
            self.active.clear()
            for layer in self.replaced:
                del layer.update
                if hasattr(layer, "_qwen4_active_kv"):
                    del layer._qwen4_active_kv
            self.replaced.clear()
            if self.original_crop:
                del self.cache.crop
                self.original_crop = None


class Qwen4WritableCache(nn.Module):
    comfy_writable = True

    def __init__(self, layout):
        super().__init__()
        from comfy.ops import WritableWeight
        self.layers = nn.ModuleList([
            # Prefix names: ModuleDict already has keys() and values() methods.
            nn.ModuleDict({"tensor_" + name: WritableWeight(shape, dtype)
                           for name, (shape, dtype) in fields.items()})
            for fields in layout
        ])

    def get_dynamic_vram__units(self):
        return self.layers, []


class NativeBacking:
    def __init__(self, model, patcher, device):
        self.model, self.patcher, self.device = model, patcher, device

    @contextmanager
    def lease(self, index):
        import comfy.model_management as mm
        import comfy.model_prefetch as prefetch
        layer = self.model.layers[index]
        modules = list(layer.values())
        if any(not hasattr(m, "_v") for m in modules):
            raise RuntimeError("Qwen4 writable cache is not staged in native AIMDO VBAR")
        stream = None
        try:
            # WritableWeight.access requires the native prefetch contract.
            stream, _ = prefetch.pin_modules(modules, self.device, dtype=None)
            with ExitStack() as stack:
                result = {name.removeprefix("tensor_"): stack.enter_context(module.access(self.device))[0]
                          for name, module in layer.items()}
                yield result
        finally:
            if stream is not None:
                stream.wait_stream(mm.current_stream(self.device))
            prefetch.cleanup_prefetched_modules(layer, modules)


@contextmanager
def native_paged_cache(cache, layers, config, capacity, dtype, device):
    """Use the same writable ModelState/ModelPatcher path as native Comfy LLMs."""
    import comfy.model_state
    from .residency import release_auxiliary
    layout = cache_layout(config, capacity, dtype)
    state = comfy.model_state.ModelState()
    try:
        model = state.load(Qwen4WritableCache(layout), device)
        patcher = state.patcher
        if patcher is None or not patcher.is_dynamic():
            raise RuntimeError("Qwen4 paged cache requires native dynamic writable ModelState")
        backing = NativeBacking(model, patcher, device)
        cache._qwen4_managed_backing = backing
        LOG.info("Qwen4 native writable cache: %.2f MiB capacity, %d tokens",
                 patcher.model_size() / (1 << 20), capacity)
        with PagedCacheSession(cache, layers, backing, layout) as adapted:
            yield adapted
    finally:
        if hasattr(cache, "_qwen4_managed_backing"):
            del cache._qwen4_managed_backing
        patcher = state.patcher
        if patcher is not None:
            # No persistent conversation state is promised. Discard dirty
            # request-local pages before eviction, rather than writing a
            # multi-GiB snapshot that nobody will reuse.
            try:
                state.release()
            finally:
                release_auxiliary(patcher)
