"""Reclaimable, CPU-only AIMDO embedding blocks.

The original native mmap tensors remain immutable sources. Each block owns an
unregistered HostBuffer and never exports a view to a caller. Lookups copy
selected rows while holding the store lock; native eviction cannot invalidate
a live view. The enclosing generation owns a residency lease. No mutation of
global ComfyUI pin stacks and no CUDA registration of the embedding tables.
"""
from contextlib import contextmanager
import logging
import os
import threading
from .performance_clock import performance_seconds as perf_counter

from .host_memory import GIB, available_bytes, embedding_tables, request_native_host_ram

LOG=logging.getLogger("native_llm_api.qwen4.native_host")
BLOCK_BYTES=256<<20


def admission_budget(capacity, committed, evicted, strict=False):
    """Native storage is an acceleration cache; mapped sources stay valid.

    Full RAM mode remains strict. Auto can avoid repeatedly copying blocks
    that another ComfyUI model just reclaimed. Explicit lazy/eager policies
    are useful for same-model versus alternating-workflow benchmarks.
    """
    if strict:
        return capacity
    policy=os.environ.get("QWEN4_PLE_ADMISSION","adaptive").strip().lower()
    if policy=="lazy" or (policy=="adaptive" and evicted):
        return committed
    return capacity


def file_slice(tensor):
    info=getattr(tensor.untyped_storage(),"_comfy_tensor_file_slice",None)
    if (info is None or info.file_ref is None or not tensor.is_contiguous()
            or tensor.device.type!="cpu"):
        return None
    offset=tensor.storage_offset()*tensor.element_size()
    if offset<0 or offset+tensor.nbytes>info.size:
        return None
    return info,offset


class _Block:
    def __init__(self,weight,scale,first,last,buffer_type,to_tensor):
        self.sources=(weight[first:last],None if scale is None else scale[first:last])
        self.first,self.last=first,last
        self.offsets=(0,(self.sources[0].nbytes+7)//8*8)
        self.size=(self.sources[0].nbytes if scale is None else
                   self.offsets[1]+self.sources[1].nbytes)
        self.buffer_type,self.to_tensor=buffer_type,to_tensor
        self.buffer=None
        self.views=None

    def populate(self):
        if self.buffer is not None:
            return
        buf=self.buffer_type(0,0,self.size)
        try:
            buf.extend(self.size,register=False)
            for source,offset in zip(self.sources,self.offsets):
                if source is None:
                    continue
                info,relative=file_slice(source)
                with info.lock:
                    buf.read_file_slice(info.file_ref,info.offset+relative,
                                        source.nbytes,offset=offset)
            raw=self.to_tensor(buf)
            views=tuple(None if source is None else
                        raw[offset:offset+source.nbytes].view(source.dtype).view(source.shape)
                        for source,offset in zip(self.sources,self.offsets))
        except BaseException:
            # Native HostBuffer's default destructor assumes registered
            # storage. Explicitly decommit unregistered memory first.
            if buf.size:
                buf.truncate(0,do_unregister=False)
            raise
        self.buffer,self.views=buf,views

    def release(self):
        if self.buffer is None:
            return 0
        # Readers are excluded by the store lock. No exported view survives.
        self.views=None
        self.buffer.truncate(0,do_unregister=False)
        self.buffer=None
        return self.size


class _Table:
    def __init__(self,table,lock,buffer_type,to_tensor,block_bytes):
        self.lock=lock
        per_row=table.weight.nbytes//table.rows
        if table.scale is not None:
            per_row+=table.scale.nbytes//table.rows
        step=max(1,block_bytes//per_row)
        self.blocks=[_Block(table.weight,table.scale,start,min(start+step,table.rows),
                            buffer_type,to_tensor) for start in range(0,table.rows,step)]
        self.ends=[b.last for b in self.blocks]

    @staticmethod
    def _read_block(block,indices,dtype,read):
        from .sparse_ple import current_sparse_rows
        import numpy as np
        # Resident anonymous buffers always take priority. Only cold native
        # file slices are eligible for sparse positional reads.
        if block.views is not None:
            return read(indices,dtype,*block.views)
        sparse=current_sparse_rows()
        if sparse is not None and len(indices):
            sources=block.sources
            slices=[None if s is None else file_slice(s) for s in sources]
            if all(s is None or sl is not None for s,sl in zip(sources,slices)):
                gathered=[None if s is None else sparse.read(s,*sl,indices)
                          for s,sl in zip(sources,slices)]
                # Preserve the existing exact INT8 scale/BF16 conversion.
                return read(np.arange(len(indices),dtype=np.int64),dtype,*gathered)
        return read(indices,dtype,*block.sources)

    def gather(self,indices,dtype,read):
        import numpy as np
        import torch
        with self.lock:
            if len(self.blocks)==1:
                return self._read_block(self.blocks[0],indices,dtype,read)
            if not len(indices):
                return read(indices,dtype,*self.blocks[0].sources)
            # Decode usually requests only one or two rows from each shard.
            # Walk only the blocks containing selected IDs, not every block
            # in the 20 GiB backing store. Indices are sorted by the caller.
            block_ids=np.searchsorted(self.ends,indices,side="right")
            cuts=np.flatnonzero(block_ids[1:]!=block_ids[:-1])+1
            pieces=[]
            first=0
            for end in (*cuts,len(indices)):
                block=self.blocks[int(block_ids[first])]
                pieces.append(self._read_block(block,indices[first:end]-block.first,dtype,read))
                first=end
            return pieces[0] if len(pieces)==1 else torch.cat(pieces,dim=0)


class NativeEmbeddingStore:
    def __init__(self,tables,buffer_type,to_tensor,block_bytes=BLOCK_BYTES):
        self.lock=threading.RLock()
        self.active=0
        self.committed=0
        self.evicted=False
        self.tables=[_Table(t,self.lock,buffer_type,to_tensor,block_bytes) for t in tables]
        self.blocks=[b for t in self.tables for b in t.blocks]
        self.capacity=sum(b.size for b in self.blocks)
        for table,entry in zip(tables,self.tables):
            table._native_host_entry=entry

    @contextmanager
    def use(self):
        with self.lock:
            self.active+=1
        try:
            yield
        finally:
            with self.lock:
                self.active-=1

    def release(self,requested):
        # Native reclaim may run on another thread while PLE prefetch reads.
        # Avoid blocking the memory manager on an active inference request.
        if requested<=0 or not self.lock.acquire(blocking=False):
            return 0
        try:
            if self.active:
                return 0
            freed=0
            for b in reversed(self.blocks):
                if freed>=requested:
                    break
                n=b.release()
                freed+=n
                self.committed-=n
            if freed:
                self.evicted=True
                LOG.info("Qwen4 native PLE eviction: released %.2f GiB; resident %.2f/%.2f GiB",
                         freed/GIB,self.committed/GIB,self.capacity/GIB)
            return freed
        finally:
            self.lock.release()

    def prepare(self,reserve,interrupt,strict=False,lazy=False):
        # No lookup thread may start while admission populates blocks.
        reserve_now=reserve if callable(reserve) else lambda:reserve
        with self.use(),self.lock:
            budget=self.committed if lazy and not strict else admission_budget(self.capacity,self.committed,self.evicted,strict)
            missing=max(0,budget-self.committed)
            if budget<self.capacity:
                LOG.info("Qwen4 native PLE demand-driven admission: resident %.2f/%.2f GiB; remaining rows use mapped backing",
                         self.committed/GIB,self.capacity/GIB)
            if missing:
                available=available_bytes()
                required=missing+max(0,int(reserve_now()))
                if available is not None and available<required:
                    request_native_host_ram(required,available,interrupt)
                started=perf_counter()
                before=self.committed
                for block in self.blocks:
                    if block.buffer is not None:
                        continue
                    if self.committed+block.size>budget:
                        break
                    interrupt()
                    available=available_bytes()
                    if available is None or available<block.size+max(0,int(reserve_now())):
                        break
                    try:
                        block.populate()
                    except (OSError,RuntimeError) as exc:
                        LOG.warning("Qwen4 native PLE block population stopped: %s",exc)
                        break
                    self.committed+=block.size
                LOG.info("Qwen4 native PLE admission: populated %.2f GiB in %.3fs; resident %.2f/%.2f GiB; reserve %.2f GiB",
                         (self.committed-before)/GIB,perf_counter()-started,
                         self.committed/GIB,self.capacity/GIB,reserve_now()/GIB)
            if self.committed==self.capacity:
                return "native"
            if strict:
                raise RuntimeError("Qwen4 RAM mode could not admit all native PLE blocks; use auto or free host RAM")
            return "native_partial" if self.committed else "native_mapped"

    def __del__(self):
        try:
            self.release(float("inf"))
        except Exception:
            LOG.exception("Qwen4 native PLE buffer cleanup failed")


def create_native_store(model):
    """Only use native file-backed, exact contiguous source tensors."""
    try:
        import inspect
        from comfy_aimdo.host_buffer import HostBuffer
        from comfy_aimdo.torch import hostbuf_to_tensor
        if ("register" not in inspect.signature(HostBuffer.extend).parameters
                or "do_unregister" not in inspect.signature(HostBuffer.truncate).parameters
                or not callable(getattr(HostBuffer,"read_file_slice",None))):
            return None
    except (ImportError,AttributeError,TypeError,ValueError):
        return None
    tables=list(embedding_tables(model))
    if not tables or any(file_slice(x) is None for t in tables
                         for x in (t.weight,t.scale) if x is not None):
        return None
    store=NativeEmbeddingStore(tables,HostBuffer,hostbuf_to_tensor)
    model._qwen4_native_store=store
    LOG.info("Qwen4 native PLE storage: %d unregistered blocks, %.2f GiB capacity",
             len(store.blocks),store.capacity/GIB)
    return store
