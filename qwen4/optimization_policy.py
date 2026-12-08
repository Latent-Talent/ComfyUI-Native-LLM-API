"""Request-local experimental optimization controls.

Defaults preserve the existing inference path. Policy is part of timing
cache identities so an ablation never reuses another policy's decisions.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_TUNING=ContextVar("qwen4_tuning_policy",default="legacy")
_PLE=ContextVar("qwen4_fast_ple",default=False)
_SHARED=ContextVar("qwen4_shared_decode_mode",default="auto")


def tuning_policy():
    return _TUNING.get()


def fast_ple():
    return _PLE.get()


def shared_decode_mode():
    return _SHARED.get()


@contextmanager
def execution_policy(tuning="legacy",ple=False,shared="auto"):
    if tuning not in ("legacy","robust"):
        raise ValueError("Invalid kernel tuning policy")
    if shared not in ("auto","native","shared"):
        raise ValueError("Invalid shared decode mode")
    a=_TUNING.set(tuning)
    b=_PLE.set(bool(ple))
    c=_SHARED.set(shared)
    try:
        yield
    finally:
        _SHARED.reset(c)
        _PLE.reset(b)
        _TUNING.reset(a)
