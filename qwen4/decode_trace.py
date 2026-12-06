"""One-token CPU/CUDA activity trace; no per-layer synchronization.

Opt-in diagnostics only. Durations come from the profiler's timeline, not
summing nested CPU operator durations or treating CUDA API time as GPU time.
"""
from collections import Counter, defaultdict
from contextlib import contextmanager
import logging
import os

LOG = logging.getLogger("native_llm_api.qwen4.trace")


def interval_summary(intervals):
    spans = sorted((float(a), float(b)) for a,b in intervals if b > a)
    if not spans:
        return 0., 0., 0.
    start, end = spans[0]
    first = start
    busy = 0.
    for a,b in spans[1:]:
        if a <= end:
            end = max(end,b)
        else:
            busy += end-start
            start,end = a,b
    busy += end-start
    span = end-first
    return busy, span, max(0.,span-busy)


def summarize(events, device_index):
    """Profiler FunctionEvents use microsecond timestamps."""
    intervals = []
    gpu = defaultdict(lambda: [0,0.])
    api = Counter()
    api_us = Counter()
    host_phases = Counter()
    for event in events:
        name = event.name
        kind = getattr(event.device_type,"name",str(event.device_type)).upper()
        a,b = event.time_range.start,event.time_range.end
        us = max(0.,b-a)
        # CUPTI projects record_function/NVTX ranges onto the GPU timeline.
        # They are annotations, not device activities. Counting them inflates
        # busy time and double-counts all kernels inside the range.
        if kind.endswith("CUDA") and (name.startswith("qwen4.") or
                getattr(event,"is_user_annotation",False)):
            continue
        if kind.endswith("CUDA") and event.device_index == device_index:
            intervals.append((a,b))
            gpu[name][0] += 1
            gpu[name][1] += us
        elif name.startswith("qwen4."):
            host_phases[name] += us
        elif name.startswith(("cuda","cuLaunch","cuMemcpy","cuMem","cuStream","cuCtx","cuEvent")):
            api[name] += 1
            api_us[name] += us
    busy,span,gaps = interval_summary(intervals)
    return {"gpu_events":sum(v[0] for v in gpu.values()),
            "gpu_busy_ms":busy/1000,"gpu_span_ms":span/1000,"gpu_gaps_ms":gaps/1000,
            "gpu_top":sorted(gpu.items(),key=lambda p:-p[1][1])[:30],
            "api_top":sorted(api.items(),key=lambda p:-p[1])[:12],
            "api_us":api_us,
            "host_phases_ms":{name:us/1000 for name,us in host_phases.items()}}


@contextmanager
def trace_decode_step(device,phase="decode"):
    import torch
    if device.type != "cuda":
        yield
        return
    from .kernel_errors import fatal_cuda_error
    try:
        from torch.profiler import profile, ProfilerActivity
        if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            LOG.warning("Qwen4 CUDA activity trace unavailable (CUDA profiler support missing)")
            yield_without_profiler = True
        else:
            yield_without_profiler = False
            p = profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],
                        record_shapes=False,profile_memory=False,with_stack=False)
            p.start()
    except Exception as exc:
        if fatal_cuda_error(exc):
            raise
        LOG.warning("Qwen4 CUDA activity trace could not start: %s",exc)
        yield_without_profiler = True
    if yield_without_profiler:
        yield
        return
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        try:
            p.stop()
            if not failed:
                index = device.index if device.index is not None else torch.cuda.current_device()
                data = summarize(p.events(),index)
                LOG.info("Qwen4 CUDA trace: phase=%s GPU events=%d busy_union=%.2fms activity_span=%.2fms internal_gaps=%.2fms",
                         phase,data["gpu_events"],data["gpu_busy_ms"],data["gpu_span_ms"],data["gpu_gaps_ms"])
                if not data["gpu_events"]:
                    LOG.warning("Qwen4 trace contains no device activities; do not infer GPU utilization")
                for name,ms in data["host_phases_ms"].items():
                    LOG.info("Qwen4 CUDA trace host phase: %.3fms %s (inclusive CPU wall)",ms,name)
                target=os.environ.get("QWEN4_TRACE_FILE")
                if target and phase=="steady_decode_full_token":
                    p.export_chrome_trace(os.path.expanduser(target))
                    LOG.info("Qwen4 CUDA trace exported: %s",target)
                for name,(count,us) in data["gpu_top"]:
                    LOG.info("Qwen4 CUDA trace kernel: %.2fms calls=%d %s",us/1000,count,name)
                for name,count in data["api_top"]:
                    LOG.info("Qwen4 CUDA trace API: calls=%d summed_cpu=%.2fms %s",
                             count,data["api_us"][name]/1000,name)
        except Exception as exc:
            if not failed and fatal_cuda_error(exc):
                raise
            LOG.warning("Qwen4 CUDA activity trace could not finish: %s",exc)
