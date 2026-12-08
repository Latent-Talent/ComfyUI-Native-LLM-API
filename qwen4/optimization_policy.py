"""Request-local experimental optimization controls.

Defaults preserve the existing inference path. Policy is part of timing
cache identities so an ablation never reuses another policy's decisions.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_TUNING=ContextVar("qwen4_tuning_policy",default="legacy")
_PLE=ContextVar("qwen4_fast_ple",default=False)


def tuning_policy():
    return _TUNING.get()


def fast_ple():
    return _PLE.get()


@contextmanager
def execution_policy(tuning="legacy",ple=False):
    if tuning not in ("legacy","robust"):
        raise ValueError("Invalid kernel tuning policy")
    a=_TUNING.set(tuning)
    b=_PLE.set(bool(ple))
    try:
        yield
    finally:
        _PLE.reset(b)
        _TUNING.reset(a)
