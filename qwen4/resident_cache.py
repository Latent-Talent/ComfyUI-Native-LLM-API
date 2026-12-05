"""Fixed-capacity resident K/V storage without changing reference cache semantics.

Unlike native writable AIMDO storage, this is ordinary GPU memory. It avoids
repeated torch.cat of the entire K/V history while preserving variable logical
length, QSA index history, and MTP suffix cropping.
"""
from contextlib import contextmanager
import torch


def append_resident(layer, capacity, keys, values):
    if keys.ndim != 4 or keys.shape != values.shape or keys.device != values.device:
        raise ValueError("Qwen4 resident KV geometry mismatch")
    backing = getattr(layer, "_qwen4_resident_kv", None)
    start = layer.keys.shape[-2] if layer.is_initialized else 0
    end = start + keys.shape[-2]
    if end > capacity:
        raise RuntimeError("Qwen4 resident KV capacity exceeded")
    if backing is None:
        if start:
            raise RuntimeError("Qwen4 preallocated cache requires fresh cache layers")
        shape = (*keys.shape[:-2], capacity, keys.shape[-1])
        backing = (torch.empty(shape, device=keys.device, dtype=keys.dtype),
                   torch.empty(shape, device=values.device, dtype=values.dtype))
        layer._qwen4_resident_kv = backing
    k,v = backing
    if (k.shape[:-2] != keys.shape[:-2] or k.shape[-1] != keys.shape[-1]
            or keys.dtype != k.dtype or values.dtype != v.dtype
            or keys.device != k.device or values.device != v.device):
        raise RuntimeError("Qwen4 resident KV layout changed within request")
    k[...,start:end,:].copy_(keys)
    v[...,start:end,:].copy_(values)
    layer.device, layer.dtype = keys.device, keys.dtype
    layer.is_initialized = True
    layer.keys, layer.values = k[...,:end,:], v[...,:end,:]
    return layer.keys,layer.values


@contextmanager
def preallocated_cache(cache,config,capacity):
    """Patch only fresh indexed cache instances, never a global cache class."""
    capacity = int(capacity)
    if capacity <= 0:
        raise ValueError("Qwen4 resident cache capacity must be positive")
    installed=[]
    try:
        if len(cache.layers) != len(config.layer_types):
            raise ValueError("Qwen4 resident cache layer count mismatch")
        for layer, kind in zip(cache.layers,config.layer_types):
            if kind != "indexed_attention":
                continue
            if layer.is_initialized or "update" in vars(layer):
                raise ValueError("Qwen4 preallocated cache must start empty")
            layer.update = lambda k,v,*a,_layer=layer,**kw: append_resident(_layer,capacity,k,v)
            installed.append(layer)
        yield cache
    finally:
        for layer in installed:
            del layer.update
            if hasattr(layer,"_qwen4_resident_kv"):
                del layer._qwen4_resident_kv
