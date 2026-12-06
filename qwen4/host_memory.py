"""Optional anonymous-RAM backing and Linux process I/O diagnostics.

Never pin/lock the entire embedding table. Sequential copies are bounded and
only attempted when the host can afford them alongside native weight backing.
The mmap path remains available on constrained machines.
"""
import logging
import threading
import weakref
from pathlib import Path
from time import perf_counter, sleep

LOG=logging.getLogger("native_llm_api.qwen4.host_memory")
GIB=1<<30
# Same order of magnitude as native ComfyUI's pin pressure hysteresis.
RAM_RECLAIM_MARGIN=512<<20
RAM_RECLAIM_ATTEMPTS=3
_RAM_BACKINGS = weakref.WeakValueDictionary()
_RAM_LOCK = threading.RLock()


class _RAMBacking:
    def __init__(self, tensors):
        self.tensors = tuple(tensors)


def _table_signature(t):
    return tuple(None if x is None else (tuple(x.shape), str(x.dtype))
                 for x in (t.weight,t.scale))


def available_bytes():
    try:
        import psutil
        available=int(psutil.virtual_memory().available)
    except (ImportError, OSError):
        try:
            available=int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                               if line.startswith("MemAvailable:")))*1024
        except (OSError,StopIteration,ValueError):
            return None
    # Respect cgroup v2 limits, where present. A conservative current-usage
    # bound intentionally does not assume reclaimable cgroup file cache.
    try:
        rel=next(line.split(":",2)[2] for line in Path("/proc/self/cgroup").read_text().splitlines()
                 if line.startswith("0::"))
        root=Path("/sys/fs/cgroup")
        group=root/rel.lstrip("/")
        for p in (group,*group.parents):
            if not p.is_relative_to(root):
                break
            limit=(p/"memory.max").read_text().strip()
            if limit!="max":
                used=int((p/"memory.current").read_text())
                available=min(available,max(0,int(limit)-used))
    except (OSError,StopIteration,ValueError):
        pass
    return available


def request_native_host_ram(required, available, interrupt=lambda:None):
    """Ask ComfyUI to meet an absolute available-RAM target.

    Use native inactive-output eviction and pin eviction before copying
    anonymous embeddings. Never count reported eviction bytes as available
    RAM: references, cgroup limits and delayed decommit can prevent release.
    Do not evict active node outputs or explicitly force active pins.
    """
    if available is None or available>=required:
        return available
    try:
        import comfy.memory_management as memory
        import comfy.model_management as mm
    except ImportError:
        return available
    release=getattr(memory,"extra_ram_release",None)
    free_pins=getattr(mm,"free_pins",None)
    if not callable(release) and not callable(free_pins):
        LOG.info("Qwen4 native RAM reclamation unavailable on installed ComfyUI")
        return available
    before=available
    cached=0
    pins=0
    target=int(required)+RAM_RECLAIM_MARGIN
    LOG.info("Qwen4 native RAM admission: target=%.2f GiB reclaim_goal=%.2f GiB available=%.2f GiB shortfall=%.2f GiB",
             required/GIB,target/GIB,before/GIB,(required-before)/GIB)
    for attempt in range(RAM_RECLAIM_ATTEMPTS):
        interrupt()
        if available is None or available>=required:
            break
        previous=available
        if callable(release):
            # extra_ram_release expects absolute free bytes, not a shortfall.
            cached+=release(target,free_active=False) or 0
            available=available_bytes()
        interrupt()
        freed=0
        if available is not None and available<required and callable(free_pins):
            shortfall=int(required-available)
            policy=getattr(mm,"should_free_pins_for_ram_pressure",None)
            if not getattr(getattr(mm,"args",None),"high_ram",False) and (
                    not callable(policy) or policy(shortfall)):
                freed=free_pins(target-available,evict_active=False) or 0
                pins+=freed
                available=available_bytes()
        if available is None or available>=required:
            break
        # Decommit accounting can lag the native release call. Recheck
        # before a second eviction request; never waive the safety reserve.
        if freed or available>previous:
            for _ in range(3):
                interrupt()
                sleep(.05)
                available=available_bytes()
                if available is None or available>=required:
                    break
        if available is None or available>=required:
            break
        if not freed and available<=previous:
            break
    LOG.info("Qwen4 native RAM admission result: cache_reported=%.2f GiB pins_reported=%.2f GiB available=%s target_met=%s",
             cached/GIB,pins/GIB,"unknown" if available is None else "%.2f GiB"%(available/GIB),
             available is not None and available>=required)
    return available


def embedding_tables(model):
    from .memory import CPUEmbeddingTable,ShardedCPUEmbedding
    seen=set()
    for module in model.modules():
        table=getattr(module,"table",None)
        for t in table.tables if isinstance(table,ShardedCPUEmbedding) else (table,):
            if isinstance(t,CPUEmbeddingTable) and id(t) not in seen:
                seen.add(id(t))
                yield t


def copy_to_ram(source,interrupt):
    import numpy as np
    import torch
    target=torch.empty_like(source,device="cpu",memory_format=torch.contiguous_format)
    a=source.view(torch.uint8).reshape(-1).numpy()
    b=target.view(torch.uint8).reshape(-1).numpy()
    for start in range(0,a.size,64<<20):
        interrupt()
        end=min(a.size,start+(64<<20))
        np.copyto(b[start:end],a[start:end])
    return target


def configure_host_embeddings(model,mode,reserve_bytes,interrupt=lambda:None,identity=None,reclaim=None):
    # Serialize copy/reuse so concurrent loaders cannot allocate duplicate RAM.
    with _RAM_LOCK:
        return _configure_host_embeddings(model,mode,reserve_bytes,interrupt,identity,reclaim)


def _configure_host_embeddings(model,mode,reserve_bytes,interrupt,identity,reclaim):
    if mode not in ("auto","mapped","ram"):
        raise ValueError("Invalid host embedding backing mode")
    tables=list(embedding_tables(model))
    total=sum(t.weight.nbytes+(0 if t.scale is None else t.scale.nbytes) for t in tables)
    if mode=="mapped" or not total:
        LOG.info("Qwen4 host embedding backing: mapped, %.2f GiB",total/GIB)
        return "mapped"
    key = (identity, tuple(_table_signature(t) for t in tables)) if identity is not None else None
    backing = _RAM_BACKINGS.get(key) if key is not None else None
    if backing is not None:
        for table,(weight,scale) in zip(tables,backing.tensors):
            table.weight,table.scale=weight,scale
        model._qwen4_ram_backing=backing
        LOG.info("Qwen4 reusing identical anonymous RAM embedding backing: %.2f GiB",total/GIB)
        return "ram"
    available=available_bytes()
    required=total+max(0,int(reserve_bytes))
    if available is not None and available<required and reclaim is not None:
        available=reclaim(required,available,interrupt)
    if available is None or available<required:
        msg=("Qwen4 anonymous RAM backing requires %.2f GiB available (tables %.2f + "
             "reserved %.2f); available %s" %
             (required/GIB,total/GIB,reserve_bytes/GIB,
              "unknown" if available is None else "%.2f GiB"%(available/GIB)))
        if mode=="ram":
            raise RuntimeError(msg+"; use mapped/auto or free host memory")
        LOG.info("%s; retaining mapped backing",msg)
        return "mapped"
    LOG.info("Qwen4 sequential host embedding copy: %.2f GiB, available %.2f GiB, reserve %.2f GiB",
             total/GIB,available/GIB,reserve_bytes/GIB)
    started=perf_counter()
    copied=[]
    done=0
    for table in tables:
        interrupt()
        available=available_bytes()
        remaining_required=total-done+max(0,int(reserve_bytes))
        if available is not None and available<remaining_required and reclaim is not None:
            available=reclaim(remaining_required,available,interrupt)
        if available is None or available<remaining_required:
            if mode=="ram":
                raise RuntimeError("Qwen4 host RAM budget changed during embedding copy")
            LOG.warning("Qwen4 host RAM budget changed; discarding temporary copy and retaining mapped tables")
            return "mapped"
        weight=copy_to_ram(table.weight,interrupt)
        scale=None if table.scale is None else copy_to_ram(table.scale,interrupt)
        copied.append((table,weight,scale))
        done+=weight.nbytes+(0 if scale is None else scale.nbytes)
    # Publish only a complete replacement. Source and converted bytes are identical.
    for table,weight,scale in copied:
        table.weight,table.scale=weight,scale
    if key is not None:
        backing=_RAMBacking((weight,scale) for _,weight,scale in copied)
        model._qwen4_ram_backing=backing
        _RAM_BACKINGS[key]=backing
    LOG.info("Qwen4 host embeddings copied to anonymous RAM: %.2f GiB in %.3fs",
             total/GIB,perf_counter()-started)
    return "ram"


def io_snapshot():
    out={}
    try:
        import resource
        r=resource.getrusage(resource.RUSAGE_SELF)
        out.update(major_faults=r.ru_majflt,minor_faults=r.ru_minflt)
    except (ImportError,OSError):
        pass
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                out["read_bytes"]=int(line.split()[1])
                break
    except (OSError,ValueError):
        pass
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                out["swap_bytes"]=int(line.split()[1])*1024
                break
    except (OSError,ValueError):
        pass
    return out


def io_delta(before,after):
    return {k:after[k]-v for k,v in before.items() if k in after}
