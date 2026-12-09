"""Opt-in synchronized clock diagnostics; no CUDA import at module load.

Windows QPC is obtained from a persistent PowerShell process via WSL interop.
Each boundary is bracketed by QPC samples, not inferred from synchronized
guest/host wall clocks. CUDA events measure elapsed stream time, including
idle intervals; they are not a measure of GPU active kernel time.
"""
import contextvars
import contextlib
import logging
import math
import os
import select
import shutil
import subprocess
import time
from pathlib import Path

LOG=logging.getLogger("native_llm_api.qwen4.benchmark_clocks")
_ACTIVE=contextvars.ContextVar("qwen4_clock_audit",default=None)
NANOSECONDS=1_000_000_000
HOST_CLOCKS=("perf_counter_ns","monotonic_ns","monotonic_raw_ns","boottime_ns","realtime_ns")


def snapshot():
    result={"perf_counter_ns":time.perf_counter_ns(),
            "monotonic_ns":time.monotonic_ns(),
            "realtime_ns":time.time_ns(),
            "process_cpu_ns":time.process_time_ns()}
    for name,constant in (("monotonic_raw_ns","CLOCK_MONOTONIC_RAW"),
                          ("boottime_ns","CLOCK_BOOTTIME")):
        if hasattr(time,constant):
            try:
                result[name]=time.clock_gettime_ns(getattr(time,constant))
            except OSError:
                pass
    return result


def clock_metadata():
    result={}
    for name in ("perf_counter","monotonic","time","process_time"):
        info=time.get_clock_info(name)
        result[name]=dict(implementation=info.implementation,
                          resolution=info.resolution,monotonic=info.monotonic,
                          adjustable=info.adjustable)
    for name in ("CLOCK_MONOTONIC_RAW","CLOCK_BOOTTIME"):
        if hasattr(time,name):
            try:
                result[name]={"resolution":time.clock_getres(getattr(time,name))}
            except OSError:
                pass
    source=Path("/sys/devices/system/clocksource/clocksource0/current_clocksource")
    try:
        result["linux_clocksource"]=source.read_text().strip()
    except OSError:
        pass
    result["kernel_release"]=os.uname().release if hasattr(os,"uname") else None
    return result


class WindowsQPC:
    """Read host Stopwatch ticks over an optional WSL interop pipe.

    No external binaries beyond Windows PowerShell. A timeout or malformed
    response disables only this reference, never the generation benchmark.
    """
    def __init__(self):
        self.proc=None
        self.frequency=None
        self.error=None
        self.buffer=b""
        self.executable=shutil.which("powershell.exe")
        if self.executable is None:
            candidate=Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
            if candidate.is_file():
                self.executable=str(candidate)
        if self.executable is None or os.name!="posix":
            self.error="Windows PowerShell via WSL interop unavailable"
            return
        script=("[Console]::OutputEncoding=[System.Text.Encoding]::ASCII; "
                "while ($null -ne ($line=[Console]::ReadLine())) { "
                "[Console]::WriteLine(('{0},{1}' -f "
                "[System.Diagnostics.Stopwatch]::GetTimestamp(),"
                "[System.Diagnostics.Stopwatch]::Frequency)); "
                "[Console]::Out.Flush() }")
        try:
            self.proc=subprocess.Popen([self.executable,"-NoLogo","-NoProfile",
                "-NonInteractive","-Command",script],stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
            self.read(timeout=10)
        except (OSError,ValueError) as exc:
            self.error=str(exc)
            self.close()

    def read(self,timeout=2):
        if self.proc is None:
            return None
        try:
            self.proc.stdin.write(b"tick\n")
            self.proc.stdin.flush()
            fd=self.proc.stdout.fileno()
            # Limit total bytes and waits: a broken helper cannot hang a run.
            for _ in range(8):
                if b"\n" in self.buffer:
                    line,self.buffer=self.buffer.split(b"\n",1)
                    ticks,frequency=map(int,line.strip().split(b","))
                    if frequency<=0 or (self.frequency is not None and frequency!=self.frequency):
                        raise ValueError("Invalid or changed Windows QPC frequency")
                    self.frequency=frequency
                    return ticks
                ready,_,_=select.select([fd],[],[],timeout)
                if not ready:
                    raise TimeoutError("Windows QPC response timed out")
                chunk=os.read(fd,256)
                if not chunk:
                    raise OSError("Windows QPC helper exited")
                self.buffer+=chunk
            raise ValueError("Windows QPC response exceeded limit")
        except (OSError,ValueError) as exc:
            self.error=str(exc)
            self.close()
            return None

    def close(self):
        proc,self.proc=self.proc,None
        if proc is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            finally:
                proc.stdout.close()


def compare_boundaries(start,end,tokens=0,cuda_seconds=None,frequency=None):
    """Keep all raw clocks; do not automatically declare a faster clock true."""
    elapsed={}
    invalid=[]
    for key in (*HOST_CLOCKS,"process_cpu_ns"):
        if key in start["host"] and key in end["host"]:
            seconds=(end["host"][key]-start["host"][key])/NANOSECONDS
            if math.isfinite(seconds) and seconds>0:
                elapsed[key.removesuffix("_ns")]=seconds
            elif key!="process_cpu_ns":
                invalid.append(key)
    if cuda_seconds is not None:
        if math.isfinite(cuda_seconds) and cuda_seconds>0:
            elapsed["cuda_event"]=cuda_seconds
        else:
            invalid.append("cuda_event")
    bounds=None
    if frequency and all(x.get("qpc_before") is not None and x.get("qpc_after") is not None for x in (start,end)):
        a,b=start["qpc_before"],start["qpc_after"]
        c,d=end["qpc_before"],end["qpc_after"]
        if a<=b<=c<=d:
            bounds={"lower_seconds":(c-b)/frequency,"upper_seconds":(d-a)/frequency,
                    "start_bracket_seconds":(b-a)/frequency,"end_bracket_seconds":(d-c)/frequency}
            elapsed["windows_qpc_midpoint"]=((c+d)-(a+b))/(2*frequency)
        else:
            invalid.append("windows_qpc_order")
    # CPU process time is diagnostic, not elapsed wall time. perf_counter
    # and monotonic often alias one Linux clock, so agreement is not a vote.
    comparable={k:v for k,v in elapsed.items() if k not in ("process_cpu","windows_qpc_midpoint")}
    spread=(max(comparable.values())/min(comparable.values())-1) if len(comparable)>1 else None
    host_reference=comparable.get("monotonic_raw",comparable.get("perf_counter"))
    tolerance=max(.025,.02*host_reference) if host_reference is not None else .025
    disagree=bool(invalid) or (len(comparable)>1 and max(comparable.values())-min(comparable.values())>tolerance)
    outside_qpc=[]
    qpc_status="unavailable"
    if bounds:
        lo,hi=bounds["lower_seconds"],bounds["upper_seconds"]
        outside_qpc=[k for k,v in comparable.items() if k!="windows_qpc_midpoint"
                     and not lo-tolerance<=v<=hi+tolerance]
        disagree=disagree or bool(outside_qpc)
        qpc_status=("disagrees" if outside_qpc else
                    "wide_bracket" if hi-lo>2*tolerance else "consistent")
    result=dict(tokens=tokens,seconds=elapsed,relative_spread=spread,
                tolerance_seconds=tolerance,disagreement=disagree,
                invalid_clocks=invalid,windows_qpc_bounds=bounds,windows_qpc_status=qpc_status,
                outside_windows_qpc_bounds=outside_qpc,
                start=start,end=end)
    if tokens:
        result["tokens_per_second"]={k:tokens/v for k,v in elapsed.items() if k!="process_cpu" and v>0}
        if bounds and bounds["lower_seconds"]>0:
            result["windows_qpc_tps_bounds"]={"lower":tokens/bounds["upper_seconds"],
                                             "upper":tokens/bounds["lower_seconds"]}
    return result


class ClockAudit:
    def __init__(self,device,windows=None):
        self.device=device
        self.windows=windows
        self.pending={}
        self.windows_measured={}
        self.errors=[]

    def _boundary(self,cuda):
        event=None
        if cuda:
            import torch
            # All preceding device work is complete before the boundary.
            torch.cuda.synchronize(self.device)
        before=self.windows.read() if self.windows else None
        if cuda:
            event=torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(self.device))
            event.synchronize()
        stamp={"host":snapshot(),"qpc_before":before}
        stamp["qpc_after"]=self.windows.read() if self.windows else None
        return stamp,event

    def begin(self,name,cuda=True):
        if name in self.pending:
            raise RuntimeError("Duplicate clock audit window: "+name)
        self.pending[name]=self._boundary(cuda)
        return self.pending[name][0]["host"]

    def end(self,name,tokens=0):
        if name not in self.pending:
            return None
        start,first=self.pending.pop(name)
        end,last=self._boundary(first is not None)
        seconds=first.elapsed_time(last)/1000 if first is not None else None
        self.windows_measured[name]=compare_boundaries(start,end,tokens,seconds,
            self.windows.frequency if self.windows else None)
        return end["host"]

    def report(self):
        return dict(windows=self.windows_measured,unfinished_windows=sorted(self.pending),
                    windows_qpc_available=bool(self.windows and self.windows.frequency),
                    windows_qpc_error=self.windows.error if self.windows else None,
                    windows_qpc_frequency=self.windows.frequency if self.windows else None)


@contextlib.contextmanager
def clock_audit(audit):
    token=_ACTIVE.set(audit)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def begin_window(name,device):
    audit=_ACTIVE.get()
    if audit is None:
        return None
    return audit.begin(name,cuda=device.type=="cuda")


def end_window(name,tokens):
    audit=_ACTIVE.get()
    return audit.end(name,tokens) if audit is not None else None


def calibration_probes(device,windows=None):
    """Controlled sleep, CPU and CUDA workloads independent of the model.

    Windows QPC is especially useful if the guest sleep deadline itself
    is measured by a suspect clock. GPU event sleep includes idle time.
    """
    import torch
    result=[]
    for label,delay in (("sleep_250ms",.25),("sleep_2s",2.0),("sleep_8s",8.0)):
        audit=ClockAudit(device,windows)
        audit.begin(label,cuda=False)
        time.sleep(delay)
        audit.end(label)
        result.append({"case":label,"requested_sleep_seconds":delay,**audit.windows_measured[label]})
    audit=ClockAudit(device,windows)
    audit.begin("cpu_fixed_work",cuda=False)
    total=sum(i*i for i in range(4_000_000))
    audit.end("cpu_fixed_work")
    result.append({"case":"cpu_fixed_work","iterations":4_000_000,"checksum":total,
                   **audit.windows_measured["cpu_fixed_work"]})
    audit=ClockAudit(device,windows)
    audit.begin("cuda_idle_2s")
    time.sleep(2)
    audit.end("cuda_idle_2s")
    result.append({"case":"cuda_idle_2s","requested_sleep_seconds":2,
                   **audit.windows_measured["cuda_idle_2s"]})
    a=torch.ones((2048,2048),device=device,dtype=torch.float16)
    b=torch.empty_like(a)
    for _ in range(4):
        torch.mm(a,a,out=b)
    audit=ClockAudit(device,windows)
    audit.begin("cuda_fixed_work")
    for _ in range(256):
        torch.mm(a,a,out=b)
    audit.end("cuda_fixed_work")
    result.append({"case":"cuda_fixed_work","matmuls":256,
                   **audit.windows_measured["cuda_fixed_work"]})
    return result
