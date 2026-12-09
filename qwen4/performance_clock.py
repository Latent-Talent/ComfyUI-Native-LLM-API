"""Elapsed performance time, independent of wall-clock corrections.

WSL's adjusted monotonic clock has disagreed with Windows QPC, CUDA events
and CLOCK_MONOTONIC_RAW. Use raw elapsed time where supported. Never use
these timestamps for wall-clock dates, timeouts or telemetry correlation.
"""
import time

_RAW=getattr(time,"CLOCK_MONOTONIC_RAW",None)
if _RAW is not None:
    try:
        time.clock_gettime_ns(_RAW)
    except OSError:
        _RAW=None


def performance_ns():
    return time.clock_gettime_ns(_RAW) if _RAW is not None else time.perf_counter_ns()


def performance_seconds():
    return performance_ns()/1_000_000_000


def audit_seconds(mark):
    return mark["monotonic_raw_ns" if _RAW is not None else "perf_counter_ns"]/1_000_000_000
