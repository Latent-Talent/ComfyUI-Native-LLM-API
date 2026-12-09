"""Best-effort external GPU telemetry. Never initializes CUDA in the sampler.

Sampling is performed by a parent-side thread, outside the isolated worker's
CUDA context. WSL may expose only a subset of NVML fields. Missing fields
remain null; multiple GPUs are preserved separately, not silently averaged.
"""
import csv
import math
import shutil
import subprocess
import threading
import time
from pathlib import Path
from statistics import median

FIELDS=("index","uuid","name","pstate","temperature.gpu","utilization.gpu",
        "utilization.memory","clocks.current.graphics","clocks.current.sm",
        "clocks.current.memory","power.draw","power.limit","memory.used","memory.total")
MINIMAL=("index","uuid","name","temperature.gpu","utilization.gpu","memory.used","memory.total")
NUMERIC=set(FIELDS)-{"uuid","name","pstate"}


def parse_rows(output,fields):
    rows=[]
    for values in csv.reader(output.splitlines(),skipinitialspace=True):
        if len(values)!=len(fields):
            continue
        row={}
        for key,value in zip(fields,values):
            value=value.strip()
            if key in NUMERIC:
                try:
                    v=float(value)
                    row[key]=v if math.isfinite(v) else None
                except ValueError:
                    row[key]=None
            else:
                row[key]=None if not value or value.startswith("[") or value=="N/A" else value
        rows.append(row)
    return rows


def summarize_samples(samples,begin,end):
    # Only samples whose complete query interval lies inside the timed run.
    # Short requests may have no qualifying sample.
    matching=[s for s in samples if s["started_epoch"]>=begin and s["ended_epoch"]<=end]
    groups={}
    for sample in matching:
        for gpu in sample["gpus"]:
            key=gpu.get("uuid") or str(gpu.get("index"))
            groups.setdefault(key,[]).append(gpu)
    devices={}
    for key,rows in groups.items():
        summary={"samples":len(rows),"name":rows[0].get("name"),"pstates":sorted(
            {r["pstate"] for r in rows if r.get("pstate") is not None})}
        for metric in sorted(NUMERIC-{"index"}):
            values=[r[metric] for r in rows if r.get(metric) is not None]
            if values:
                summary[metric]={"median":median(values),"min":min(values),"max":max(values)}
        devices[key]=summary
    return {"samples":len(matching),"devices":devices}


class GPUTelemetry:
    def __init__(self,interval=1.0,limit=10000):
        wsl=Path("/usr/lib/wsl/lib/nvidia-smi")
        self.executable=shutil.which("nvidia-smi") or (str(wsl) if wsl.is_file() else None)
        self.interval=interval
        self.limit=limit
        self.stop=threading.Event()
        self.samples=[]
        self.errors=[]
        self.fields=FIELDS
        self.thread=None

    def start(self):
        if not self.executable:
            self.errors.append("nvidia-smi not found")
            return
        self.thread=threading.Thread(target=self._run,name="qwen4-gpu-telemetry",daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.is_set() and len(self.samples)<self.limit:
            begin=time.time()
            try:
                output=subprocess.run([self.executable,"--query-gpu="+",".join(self.fields),
                     "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=5,check=True)
                rows=parse_rows(output.stdout,self.fields)
                if rows:
                    self.samples.append(dict(started_epoch=begin,ended_epoch=time.time(),gpus=rows))
                elif len(self.errors)<8:
                    self.errors.append("No parseable GPU rows")
            except (OSError,subprocess.SubprocessError) as exc:
                if len(self.errors)<8:
                    self.errors.append(str(exc))
                if self.fields!=MINIMAL:
                    self.fields=MINIMAL
                    continue
                break
            self.stop.wait(max(0,self.interval-(time.time()-begin)))

    def finish(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=6)
        return {"source":"nvidia-smi","interval_seconds":self.interval,
                "fields":list(self.fields),"errors":list(self.errors),
                "samples":list(self.samples)}
