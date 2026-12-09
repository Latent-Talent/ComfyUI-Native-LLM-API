"""Bounded, automatic timing of the real steady decode path.

CUDA event intervals include any stream starvation or dependency wait. They
are not a sum of GPU kernel execution time. Host intervals include synchronous
sampling waits from the previous token. No per-token synchronization or full
profiler is required; events are read only after the normal request completion
synchronization. Keep a fixed-size sample rather than growing per-token state.
"""
import logging
import os
from .performance_clock import performance_seconds as perf_counter
import torch

LOG=logging.getLogger("native_llm_api.qwen4.decode_timing")
PHASES=("sampling","prepare","decoder","head")


class TokenTiming:
    def __init__(self,device):
        self.device=device
        self.events=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
        self.host=[]
        self.count=0
        self.mark()

    def mark(self):
        if self.count>=len(self.events):
            raise RuntimeError("Qwen4 decode timing phase overflow")
        self.host.append(perf_counter())
        self.events[self.count].record(torch.cuda.current_stream(self.device))
        self.count+=1

    def values(self):
        return (
            [(b-a)*1000 for a,b in zip(self.host,self.host[1:])],
            [a.elapsed_time(b) for a,b in zip(self.events,self.events[1:])]
        )


class DecodeTiming:
    def __init__(self,device,enabled=True):
        self.device=device
        self.enabled=(enabled and device.type=="cuda"
                      and os.environ.get("QWEN4_DECODE_TIMING","auto").lower()
                          not in ("0","off","false"))
        self.samples=[]

    def begin(self,index):
        if not self.enabled or not 64<=index<72:
            return None
        return TokenTiming(self.device)

    def finish(self,meter):
        if meter is not None and meter.count==5:
            self.samples.append(meter)

    def report(self):
        if not self.samples:
            return
        # The ordinary end-of-request clock already synchronized the device.
        values=[s.values() for s in self.samples]
        n=len(values)
        cpu={p:round(sum(v[0][i] for v in values)/n,3)
             for i,p in enumerate(PHASES)}
        stream={p:round(sum(v[1][i] for v in values)/n,3)
                for i,p in enumerate(PHASES)}
        LOG.info("Qwen4 steady token timing: samples=%d host_wall_ms=%s stream_interval_ms=%s "
                 "(stream intervals include waits/gaps; host sampling may wait for previous token)",
                 n,cpu,stream)
