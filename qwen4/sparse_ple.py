"""Request-scoped positional reads for cold native checkpoint embedding rows.

Use an independent Linux file descriptor with POSIX_FADV_RANDOM, never alter
ComfyUI's mapping or its sequential weight-read descriptor. The file identity
is checked against the checkpoint that supplied the tensor byte offsets.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import os
import threading

LOG=logging.getLogger("native_llm_api.qwen4.sparse_ple")
_ACTIVE=ContextVar("qwen4_sparse_ple",default=None)
MAX_GAP=4096
MAX_SPAN=65536


def file_identity(st):
    return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns


def row_spans(indices,row_bytes, max_gap=MAX_GAP,max_span=MAX_SPAN):
    """Yield (first output index, end output index, start byte, end byte).
    Input IDs are sorted and deduplicated by the embedding table.
    """
    if not len(indices):
        return
    first=0
    start=int(indices[0])*row_bytes
    end=start+row_bytes
    for i in range(1,len(indices)):
        pos=int(indices[i])*row_bytes
        if pos<end:
            raise ValueError("Sparse PLE row IDs must be sorted and unique")
        if pos-end>max_gap or pos+row_bytes-start>max_span:
            yield first,i,start,end
            first,start=i,pos
        end=pos+row_bytes
    yield first,len(indices),start,end


class SparseRows:
    def __init__(self,fd,pool,parallel_min_spans=2):
        self.fd,self.pool=fd,pool
        self.parallel_min_spans=max(2,int(parallel_min_spans))
        self.stats=Counter()
        self._stats_lock=threading.Lock()

    def read(self,source,info,relative,indices):
        import numpy as np
        import torch
        if source.ndim!=2 or not source.is_contiguous():
            raise ValueError("Sparse PLE expects a contiguous 2D tensor")
        indices=np.asarray(indices,dtype=np.int64)
        if not len(indices):
            return torch.empty((0,source.shape[1]),dtype=source.dtype)
        if indices[0]<0 or indices[-1]>=source.shape[0]:
            raise IndexError("Sparse PLE row out of range")
        row_bytes=source.shape[1]*source.element_size()
        origin=info.offset+relative
        result=np.empty((len(indices),row_bytes),dtype=np.uint8)
        spans=list(row_spans(indices,row_bytes))
        def work(span):
            first,last,start,end=span
            size=end-start
            # pread is position-independent and does not mutate the native
            # mmap file handle. A short read is never accepted as a row.
            data=os.pread(self.fd,size,origin+start)
            if len(data)!=size:
                raise OSError("Short positional read of Qwen4 checkpoint")
            raw=np.frombuffer(data,dtype=np.uint8)
            if size==(last-first)*row_bytes:
                result[first:last]=raw.reshape(-1,row_bytes)
            else:
                offsets=indices[first:last]*row_bytes-start
                result[first:last]=raw[offsets[:,None]+np.arange(row_bytes)]
            return size
        parallel=len(spans)>=self.parallel_min_spans and self.pool is not None
        if parallel:
            # Bound per-call in-flight reads via the fixed worker count;
            # wait for all writes before exposing the tensor.
            n=sum(self.pool.map(work,spans))
        else:
            # Decode and speculative pairs commonly touch only a few rows.
            # Avoid submitting a thread-pool task for each tiny gather.
            n=sum(work(span) for span in spans)
        with self._stats_lock:
            self.stats["rows"]+=len(indices)
            self.stats["payload_bytes"]+=len(indices)*row_bytes
            self.stats["requested_bytes"]+=n
            self.stats["spans"]+=len(spans)
            self.stats["parallel_gathers" if parallel else "serial_gathers"]+=1
        return torch.from_numpy(result).view(source.dtype).reshape(len(indices),source.shape[1])


def current_sparse_rows():
    return _ACTIVE.get()


@contextmanager
def sparse_ple_context(path=None,identity=None,workers=8,parallel_min_spans=2):
    """No CUDA or persistent descriptors; safe for prefill and decode.

    If the platform lacks pread/random-access advice, leave native mmap
    behavior untouched. Fail closed if the checkpoint has been replaced.
    """
    stats=Counter()
    if path is None or identity is None or not all(hasattr(os,n) for n in
            ("pread","posix_fadvise","POSIX_FADV_RANDOM")):
        yield stats
        return
    try:
        fd=os.open(path,os.O_RDONLY|getattr(os,"O_CLOEXEC",0))
    except OSError as exc:
        LOG.warning("Qwen4 sparse PLE unavailable: %s",exc)
        yield stats
        return
    try:
        if file_identity(os.fstat(fd))!=tuple(identity):
            raise RuntimeError("Qwen4 checkpoint changed since loading; reload the model before sparse PLE")
        try:
            os.posix_fadvise(fd,0,0,os.POSIX_FADV_RANDOM)
        except OSError as exc:
            LOG.warning("Qwen4 sparse PLE random-access advice unavailable: %s",exc)
            yield stats
            return
        with ThreadPoolExecutor(max_workers=max(1,min(int(workers),8)),
                                thread_name_prefix="qwen4-ple-read") as pool:
            reader=SparseRows(fd,pool,parallel_min_spans=parallel_min_spans)
            reader.stats=stats
            token=_ACTIVE.set(reader)
            try:
                yield stats
            finally:
                _ACTIVE.reset(token)
    finally:
        os.close(fd)
