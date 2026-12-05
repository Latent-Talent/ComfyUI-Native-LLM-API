"""Classify failures before falling back from optional GPU kernels."""
import torch


def fatal_cuda_error(exc):
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return any(x in msg for x in (
        "illegal memory access", "device-side assert", "unspecified launch failure",
        "misaligned address", "context is destroyed", "context has been destroyed",
        "cuda error: out of memory", "cuda error: launch timeout",
        "cuda error: illegal instruction"))
