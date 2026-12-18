"""GPU-routed grouped W3A8/W4A8/INT8 prefill and decode on canonical Comfy Kitchen banks.

Uses Kitchen's native activation ConvRot/INT8 quantizer and canonical packed
weights. No checkpoint changes and no dense expert expansion. Only compatible
CUDA banks are eligible; reference native expert_linear remains
the fallback. A per-bank numerical check is performed before first use.
"""
import logging
import os
from functools import lru_cache
from contextvars import ContextVar
from contextlib import contextmanager
from statistics import median
from .optimization_policy import tuning_policy
import torch

LOG = logging.getLogger("native_llm_api.qwen4.grouped")
try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:
    triton = None

_PREFILL_TUNE = ContextVar("qwen4_prefill_tune", default="baseline")
_PAIR_GEMM = ContextVar("qwen4_mtp_pair_gemm",default=False)
_PAIR_FUSED = ContextVar("qwen4_mtp_pair_fused",default=False)
_PAIR_REUSE = ContextVar("qwen4_mtp_pair_reuse",default=False)
_PAIR_EXPERT = ContextVar("qwen4_pair_expert_mode",default="baseline")


@contextmanager
def pair_expert_mode(mode):
    if mode not in ("baseline","reuse_down","tensorcore"):
        raise ValueError("Unknown pair expert mode")
    token=_PAIR_EXPERT.set(mode)
    try:
        yield
    finally:
        _PAIR_EXPERT.reset(token)

_BLOCK_EXPERTS = ContextVar("qwen4_block_experts",default=False)


@contextmanager
def block_expert_mode(enabled):
    token=_BLOCK_EXPERTS.set(bool(enabled))
    try:
        yield
    finally:
        _BLOCK_EXPERTS.reset(token)


@contextmanager
def mtp_pair_reuse(enabled):
    token=_PAIR_REUSE.set(bool(enabled))
    try:
        yield
    finally:
        _PAIR_REUSE.reset(token)


def reuse_pair_gate(ids):
    return ids.shape[0]==2 and _PAIR_REUSE.get()



@contextmanager
def mtp_pair_fused(enabled):
    token=_PAIR_FUSED.set(bool(enabled))
    try:
        yield
    finally:
        _PAIR_FUSED.reset(token)


def fused_rows(rows):
    return rows==1 or (rows==2 and _PAIR_FUSED.get()) or (_BLOCK_EXPERTS.get() and 2<=rows<=8)


def use_grouped_gemm(rows):
    return rows>8 or (rows==2 and _PAIR_GEMM.get())


@contextmanager
def mtp_pair_gemm(enabled):
    token=_PAIR_GEMM.set(bool(enabled))
    try:
        yield
    finally:
        _PAIR_GEMM.reset(token)
_GEMM_TILES = {}
_BASE_TILE = (32,64)
_TILE_CANDIDATES = ((32,64),(64,64),(64,128),(128,64),(32,128))
_DECODE_TILES = {}
_DECODE_QUANTIZERS = {}
_FUSED_DOWN_TILES = {}
_FUSED_GATE_TILES = {}
_FUSED_GATE_CANDIDATES = ((4,32,4),(8,32,4),(4,64,4),(8,64,4))
_FUSED_DOWN_CANDIDATES = ((4, 32, 4), (4, 64, 4), (8, 32, 4))
# (output rows per CTA, packed groups of four inputs per CTA, warps).
# Preserve the existing verified launch as baseline.
_DECODE_BASE_TILE = (8,64,4)
_DECODE_TILE_CANDIDATES = (_DECODE_BASE_TILE, (4,64,4), (8,32,4),
                           (8,128,4), (16,32,4), (4,128,4))


@contextmanager
def prefill_gemm_mode(mode):
    if mode not in ("baseline", "tuned", "cached"):
        raise ValueError("Unknown prefill GEMM policy")
    token = _PREFILL_TUNE.set(mode)
    try:
        yield
    finally:
        _PREFILL_TUNE.reset(token)


def select_tile(timings, baseline=_BASE_TILE, threshold=.05):
    """Require a material improvement over the known-good baseline."""
    best=min(timings,key=timings.get)
    return best if timings[best] < timings[baseline]*(1-threshold) else baseline


def _event_kernel_ms(fn, device, repeats=16, rounds=5):
    """Repeated same-stream timings, with no transient CUDA graphs.

    Includes Python launch gaps. A median rejects transient scheduler
    stalls instead of letting one outlier pick a kernel for the process.
    """
    with torch.cuda.device(device):
        stream=torch.cuda.current_stream(device)
        for _ in range(3):
            fn()
        timings=[]
        for _ in range(rounds):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record(stream)
            for _ in range(repeats):
                fn()
            end.record(stream)
            end.synchronize()
            timings.append(start.elapsed_time(end)/repeats)
        return median(timings)


def _tune_gemm(launch, output, key):
    # This is deliberately outside decode/capture. Keep the bank lease and
    # real routing plan alive; compare every candidate to the same baseline.
    # No transformed weights, persistent large scratch or checkpoint changes.
    from .kernel_errors import fatal_cuda_error
    launch(_BASE_TILE)
    expected=output.clone()
    times={}
    for tile in _TILE_CANDIDATES:
        try:
            launch(tile)  # compile/warm before measurement
            torch.testing.assert_close(output,expected,rtol=0,atol=0)
            if tuning_policy()=="robust":
                times[tile]=_event_kernel_ms(lambda: launch(tile),output.device,repeats=5)
            else:
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(3):
                    launch(tile)
                end.record()
                end.synchronize()
                times[tile]=start.elapsed_time(end)/3
        except Exception as exc:
            if fatal_cuda_error(exc) or tile==_BASE_TILE:
                raise
            LOG.info("Qwen4 prefill tile %s rejected: %s",tile,str(exc).splitlines()[0])
    best=select_tile(times)
    if len(_GEMM_TILES)>=128:
        _GEMM_TILES.clear()
    _GEMM_TILES[key]=best
    LOG.info("Qwen4 prefill GEMM tuning: geometry=%s timings_ms=%s selected=%s",
             key,{str(k):round(v,3) for k,v in times.items()},best)
    return best


@lru_cache(maxsize=1)
def _kernel_timing_backend():
    # The PyTorch allocator is process-wide and cannot be switched here.
    # Unknown backends are treated conservatively, just like cudaMallocAsync.
    backend = getattr(torch.cuda, "get_allocator_backend", lambda: "unknown")()
    LOG.info("Qwen4 kernel autotuning: allocator=%s timing=%s", backend,
             "cuda_graph" if backend == "native" else "cuda_events_eager")
    return backend


def _graph_kernel_ms(fn, device, repeats=16):
    """Measure stateless GPU work using allocator-compatible timing.

    Native allocator timing removes Python dispatch gaps via graph replay.
    Other allocators use eager CUDA events (including launch gaps), avoiding
    graph-owned temporary allocations and their unsafe destruction.

    The caller owns a live native bank lease throughout this function. Never
    capture casts, native paging, a model forward, or recurrent cache writes.
    These are warm-cache microbenchmarks, not end-to-end throughput claims.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Cannot benchmark inside another CUDA graph")
    try:
        import comfy.model_prefetch as native
        if getattr(native,"malloc_graph_recording",lambda:False)():
            raise RuntimeError("Cannot benchmark inside native allocation recording")
    except ImportError:
        pass
    with torch.cuda.device(device):
        current=torch.cuda.current_stream(device)
        if _kernel_timing_backend() != "native":
            if tuning_policy()=="robust":
                return _event_kernel_ms(fn,device,repeats=repeats)
            # Stay on the caller's stream under its existing native bank
            # lease. Warm up before recording; no captured allocation can
            # escape or be freed after a temporary graph is destroyed.
            fn()
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record(current)
            for _ in range(3*repeats):
                fn()
            end.record(current)
            end.synchronize()
            return start.elapsed_time(end)/(3*repeats)
        stream=torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            fn()  # compile and warm on the actual capture stream
        current.wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream,capture_error_mode="thread_local"):
            for _ in range(repeats):
                fn()
        graph.replay()
        timings=[]
        for _ in range(5 if tuning_policy()=="robust" else 1):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record(current)
            for _ in range(3):
                graph.replay()
            end.record(current)
            end.synchronize()
            timings.append(start.elapsed_time(end)/(3*repeats))
        ms=median(timings)
        del graph  # graph must not outlive the native bank lease
        return ms


def _tune_decode(launch, output, key):
    """Tune only a complete resident bank, outside CUDA graph capture.

    All candidates must reproduce the existing DP4A output exactly. Time the
    real routed projection under its native bank lease; never retain a cast
    pointer or allocate transformed weights. A failed candidate is not retried
    for this geometry until process restart (or bounded cache eviction).
    """
    from .kernel_errors import fatal_cuda_error
    launch(_DECODE_BASE_TILE)
    expected = output.clone()
    times = {}
    for tile in _DECODE_TILE_CANDIDATES:
        try:
            launch(tile)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            times[tile] = _graph_kernel_ms(lambda: launch(tile),output.device)
        except Exception as exc:
            if fatal_cuda_error(exc):
                raise
            if tile == _DECODE_BASE_TILE:
                # A microbenchmark incompatibility is not a kernel failure.
                # Keep the verified DP4A baseline instead of selecting the
                # much slower scalar grouped fallback.
                _DECODE_TILES[key]=_DECODE_BASE_TILE
                LOG.info("Qwen4 DP4A graph tuning unavailable; retaining baseline: %s",
                         str(exc).splitlines()[0])
                return _DECODE_BASE_TILE
            LOG.info("Qwen4 decode tile %s rejected: %s", tile,
                     str(exc).splitlines()[0])
    best = select_tile(times, baseline=_DECODE_BASE_TILE)
    if len(_DECODE_TILES) >= 128:
        _DECODE_TILES.clear()
    _DECODE_TILES[key] = best
    LOG.info("Qwen4 decode DP4A graph tuning: geometry=%s warm_kernel_ms=%s selected=%s",
             key, {str(k): round(v, 4) for k,v in times.items()}, best)
    return best


def relative_scale_storage(scale):
    """Expose E4M3FN scale bytes without copying or widening the bank."""
    if scale.dtype == torch.float8_e4m3fn:
        return scale.view(torch.uint8), True
    if scale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported grouped relative scale dtype: {scale.dtype}")
    return scale, False


@lru_cache(maxsize=128)
def _host_decode_lut(codebook):
    """Exactly the INT8 grid used by Kitchen's packed MMA backend."""
    scales = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).float()
    levels = torch.tensor(codebook, dtype=torch.float32)
    return (scales[:, None] * levels[None, :]).round().clamp(-127, 127).to(torch.int8).contiguous()


def decode_lut(bank, codebook, device):
    # No references to VBAR storage survive the cast. A few KiB of immutable
    # derived data per bank, created once for a frozen checkpoint, is safe.
    key = str(device)
    cache = getattr(bank, "_qwen4_decode_tables", None)
    if cache is None:
        cache = bank._qwen4_decode_tables = {}
    original = getattr(getattr(getattr(bank, "weight", None), "_params", None), "codebook", None)
    source = original if original is not None and original.device.type != "meta" else codebook
    # A model/parameter replacement or in-place update invalidates this tiny
    # derived table. Do not hold the source tensor or a VBAR pointer alive.
    try:
        version = source._version
    except RuntimeError:  # inference tensors do not have version counters
        version = None
    fingerprint = (id(source), source.data_ptr(), version)
    saved = cache.get(key)
    if saved is None or saved[0] != fingerprint:
        if torch.device(device).type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Qwen4 codebook changed during graph capture")
        table = _host_decode_lut(tuple(source.detach().float().cpu().tolist())).to(device)
        cache[key] = (fingerprint, table)
    return cache[key][1]


if triton is not None:
    @triton.jit
    def _decode_e4m3fn(raw):
        # Avoid masked FP8 loads and target-specific FP8 casts. The sign,
        # exponent (bias 7) and mantissa reconstruct exact FP32 values.
        # E4M3FN uses exponent 15 for finite numbers except mantissa 7.
        raw = raw.to(tl.uint32)
        magnitude = raw & 127
        normal = ((magnitude << 20) + (120 << 23)).to(tl.float32, bitcast=True)
        subnormal = (magnitude & 7).to(tl.float32) * 0.001953125
        value = tl.where(magnitude < 8, subnormal, normal)
        value = tl.where(magnitude == 127, float("nan"), value)
        return tl.where((raw & 128) != 0, -value, value)

    @triton.jit
    def _load_relative_scale(ptr, mask, FP8: tl.constexpr):
        if FP8:
            return _decode_e4m3fn(tl.load(ptr, mask, other=0))
        else:
            return tl.load(ptr, mask, other=0.0).to(tl.float32)

    @triton.jit
    def _decode_e4m3fn_test_kernel(SRC, DST, N: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        value = _load_relative_scale(SRC + i, i < N, True)
        tl.store(DST + i, value, i < N)

    @triton.jit
    def _grid_value(SR, CB, CODE, MASK, BITS: tl.constexpr, FP8: tl.constexpr):
        if FP8:
            scale_byte = tl.load(SR, MASK, 0).to(tl.int32)
            return tl.load(CB + scale_byte * (1 << BITS) + CODE, MASK, 0).to(tl.int32)
        else:
            rel = tl.load(SR, MASK, 0.0).to(tl.float32)
            level = tl.load(CB + CODE).to(tl.float32)
            return tl.clamp(libdevice.rint(level * rel), -127., 127.).to(tl.int32)

    @triton.jit
    def _grouped_dp4a(X4, XS, W, SR, SC, LUT, ROUTE, IDS, OUT,
                      K: tl.constexpr, N: tl.constexpr, ROW_BYTES: tl.constexpr,
                      BITS: tl.constexpr, GROUP: tl.constexpr, TOPK: tl.constexpr,
                      FIRST: tl.constexpr, BN: tl.constexpr, BK4: tl.constexpr,
                      TILED: tl.constexpr = False):
        a = tl.program_id(0)
        rows = tl.program_id(1) * BN + tl.arange(0, BN)
        e = tl.load(IDS + a).to(tl.int32)
        group = tl.load(ROUTE + 2 * e)
        local = tl.load(ROUTE + 2 * e + 1)
        if group == GROUP:
            r = local * N + rows
            kr = tl.arange(0, BK4)
            acc = tl.full((BN, BK4), 0, tl.int32)
            src = a // TOPK if FIRST else a
            for step in range(tl.cdiv(K // 4, BK4)):
                c = step * BK4 + kr
                mask = (rows[:, None] < N) & (c[None, :] < K // 4)
                scale = tl.load(SR + r[:, None] * (K // 16) + c[None, :] // 4,
                                mask, 0).to(tl.int32) * (1 << BITS)
                # N16/K256: one row of a tile holds 64 low + 32 high
                # bytes (W3) or 128 interleaved nibble bytes (W4).
                if TILED:
                    tile = (r[:, None] // 16) * (K // 256) + c[None, :] // 64
                    base = (tile * 16 + r[:, None] % 16) * (BITS * 32)
                    col = c[None, :] % 64
                else:
                    base = r[:, None] * ROW_BYTES
                    col = c[None, :]
                if BITS == 3:
                    lo = tl.load(W + base + col, mask, 0).to(tl.int32)
                    hi = tl.load(W + base + (64 if TILED else K // 4) + col // 2,
                                 mask, 0).to(tl.int32)
                    hi = (hi >> ((c[None, :] % 2) * 4)) & 15
                    c0 = (lo & 3) | ((hi & 1) << 2)
                    c1 = ((lo >> 2) & 3) | ((hi & 2) << 1)
                    c2 = ((lo >> 4) & 3) | (hi & 4)
                    c3 = ((lo >> 6) & 3) | ((hi & 8) >> 1)
                else:
                    lo = tl.load(W + base + col * 2, mask, 0).to(tl.int32)
                    hi = tl.load(W + base + col * 2 + 1, mask, 0).to(tl.int32)
                    c0 = lo & 15
                    c1 = (lo >> 4) & 15
                    c2 = hi & 15
                    c3 = (hi >> 4) & 15
                w0 = tl.load(LUT + scale + c0, mask, 0).to(tl.int32) & 255
                w1 = tl.load(LUT + scale + c1, mask, 0).to(tl.int32) & 255
                w2 = tl.load(LUT + scale + c2, mask, 0).to(tl.int32) & 255
                w3 = tl.load(LUT + scale + c3, mask, 0).to(tl.int32) & 255
                wp = w0 | (w1 << 8) | (w2 << 16) | (w3 << 24)
                xp = tl.load(X4 + src * (K // 4) + c, c < K // 4, 0)
                acc = tl.inline_asm_elementwise(
                    "dp4a.s32.s32 $0, $1, $2, $3;",
                    constraints="=r,r,r,r", args=[wp, xp[None, :], acc],
                    dtype=tl.int32, is_pure=True, pack=1)
            total = tl.sum(acc, 1).to(tl.float32)
            channel = tl.load(SC + r, rows < N, 0.0).to(tl.float32)
            scale_x = tl.load(XS + src).to(tl.float32)
            tl.store(OUT + a * N + rows, total * scale_x * channel, rows < N)

    @triton.jit
    def _pair_down_reuse(X4, XS, W, SR, SC, LUT, ROUTE, IDS, OUT,
                         K:tl.constexpr,N:tl.constexpr,TOPK:tl.constexpr,
                         BN:tl.constexpr,BK4:tl.constexpr):
        # Token zero owns overlapping routes; unmatched routes run independently.
        a=tl.program_id(0)
        token=a//TOPK
        expert=tl.load(IDS+a).to(tl.int32)
        slots=tl.arange(0,16)
        opposite=tl.load(IDS+(1-token)*TOPK+slots,slots<TOPK,other=-1)
        match=tl.min(tl.where((slots<TOPK)&(opposite==expert),slots,TOPK),0)
        paired=(token==0)&(match<TOPK)
        if (token==0)|(match==TOPK):
            rows=tl.program_id(1)*BN+tl.arange(0,BN)
            local=tl.load(ROUTE+2*expert+1).to(tl.int32)
            r=local*N+rows
            kr=tl.arange(0,BK4)
            acc=tl.full((BN,BK4),0,tl.int32)
            other=tl.full((BN,BK4),0,tl.int32)
            for step in range(tl.cdiv(K//4,BK4)):
                c=step*BK4+kr
                mask=(rows[:,None]<N)&(c[None,:]<K//4)
                base=r[:,None]*(K*3//8)
                lo=tl.load(W+base+c[None,:],mask,0).to(tl.int32)
                hi=tl.load(W+base+K//4+c[None,:]//2,mask,0).to(tl.int32)
                hi=(hi>>((c[None,:]%2)*4))&15
                c0=(lo&3)|((hi&1)<<2)
                c1=((lo>>2)&3)|((hi&2)<<1)
                c2=((lo>>4)&3)|(hi&4)
                c3=((lo>>6)&3)|((hi&8)>>1)
                scale=tl.load(SR+r[:,None]*(K//16)+c[None,:]//4,mask,0).to(tl.int32)*8
                w0=tl.load(LUT+scale+c0,mask,0).to(tl.int32)&255
                w1=tl.load(LUT+scale+c1,mask,0).to(tl.int32)&255
                w2=tl.load(LUT+scale+c2,mask,0).to(tl.int32)&255
                w3=tl.load(LUT+scale+c3,mask,0).to(tl.int32)&255
                wp=w0|(w1<<8)|(w2<<16)|(w3<<24)
                xp=tl.load(X4+a*(K//4)+c,c<K//4,0)
                acc=tl.inline_asm_elementwise("dp4a.s32.s32 $0, $1, $2, $3;",
                    constraints="=r,r,r,r",args=[wp,xp[None,:],acc],
                    dtype=tl.int32,is_pure=True,pack=1)
                if paired:
                    xp2=tl.load(X4+(TOPK+match)*(K//4)+c,c<K//4,0)
                    other=tl.inline_asm_elementwise("dp4a.s32.s32 $0, $1, $2, $3;",
                        constraints="=r,r,r,r",args=[wp,xp2[None,:],other],
                        dtype=tl.int32,is_pure=True,pack=1)
            channel=tl.load(SC+r,rows<N,0.).to(tl.float32)
            total=tl.sum(acc,1).to(tl.float32)
            sx=tl.load(XS+a).to(tl.float32)
            tl.store(OUT+a*N+rows,total*sx*channel,rows<N)
            if paired:
                total2=tl.sum(other,1).to(tl.float32)
                sx2=tl.load(XS+TOPK+match).to(tl.float32)
                tl.store(OUT+(TOPK+match)*N+rows,total2*sx2*channel,rows<N)

    @triton.jit
    def _pair_expert_mma(X,XS,W,SR,SC,LUT,ROUTE,IDS,OUT,
                         K:tl.constexpr,N:tl.constexpr,TOPK:tl.constexpr,
                         FIRST:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
        # Fixed route grid; no global sort, searchsorted, or per-expert plan.
        # Two live rows share one unpacked INT8 weight tile; other MMA rows
        # are masked. Integer accumulators preserve the DP4A arithmetic.
        a=tl.program_id(0)
        token=a//TOPK
        expert=tl.load(IDS+a).to(tl.int32)
        slots=tl.arange(0,16)
        opposite=tl.load(IDS+(1-token)*TOPK+slots,slots<TOPK,other=-1)
        match=tl.min(tl.where((slots<TOPK)&(opposite==expert),slots,TOPK),0)
        paired=(token==0)&(match<TOPK)
        if (token==0)|(match==TOPK):
            m=tl.arange(0,16)
            live=(m==0)|((m==1)&paired)
            route_slot=tl.where(m==0,a,TOPK+match)
            src=route_slot//TOPK if FIRST else route_slot
            rows=tl.program_id(1)*BN+tl.arange(0,BN)
            local=tl.load(ROUTE+2*expert+1).to(tl.int32)
            r=local*N+rows
            kr=tl.arange(0,BK)
            acc=tl.full((16,BN),0,tl.int32)
            for step in range(tl.cdiv(K,BK)):
                c=step*BK+kr
                x=tl.load(X+src[:,None]*K+c[None,:],live[:,None]&(c[None,:]<K),0).to(tl.int8)
                mask=(rows[None,:]<N)&(c[:,None]<K)
                base=r[None,:]*(K*3//8)
                lo=tl.load(W+base+c[:,None]//4,mask,0).to(tl.int32)
                hi=tl.load(W+base+K//4+c[:,None]//8,mask,0).to(tl.int32)
                code=((lo>>(2*(c[:,None]%4)))&3)|(((hi>>(c[:,None]%8))&1)<<2)
                w=_grid_value(SR+r[None,:]*(K//16)+c[:,None]//16,LUT,code,mask,3,True).to(tl.int8)
                acc=tl.dot(x,w,acc)
            sc=tl.load(SC+r,rows<N,0.).to(tl.float32)
            sx=tl.load(XS+src,live,0.).to(tl.float32)
            y=acc.to(tl.float32)*sx[:,None]*sc[None,:]
            tl.store(OUT+route_slot[:,None]*N+rows[None,:],y,live[:,None]&(rows[None,:]<N))

    @triton.jit
    def _w3a8_down_reduce(X4, XS, W, SR, SC, LUT, ROUTE, IDS, SCORES,
                          ORDER, OUT, K: tl.constexpr, N: tl.constexpr,
                          TOPK: tl.constexpr, E: tl.constexpr,
                          BN: tl.constexpr, BK4: tl.constexpr):
        # A CTA owns output channels for one token, not an individual expert.
        # Parallelize the routed experts inside the CTA, then reduce in the
        # reference's stable ascending-expert order. No global expert-output
        # tensor or second reduction launch is needed.
        ei = tl.arange(0, E)
        rows = tl.program_id(0) * BN + tl.arange(0, BN)
        token = tl.program_id(1)
        slot = tl.load(ORDER + token * TOPK + ei, ei < TOPK, other=0).to(tl.int32) + token * TOPK
        expert = tl.load(IDS + slot, ei < TOPK, other=0).to(tl.int32)
        local = tl.load(ROUTE + 2 * expert + 1, ei < TOPK, other=0).to(tl.int32)
        r = local[:, None] * N + rows[None, :]
        kr = tl.arange(0, BK4)
        acc = tl.full((E, BN, BK4), 0, tl.int32)
        for step in range(tl.cdiv(K // 4, BK4)):
            c = step * BK4 + kr
            mask = ((ei[:, None, None] < TOPK)
                    & (rows[None, :, None] < N)
                    & (c[None, None, :] < K // 4))
            base = r[:, :, None] * (K * 3 // 8)
            lo = tl.load(W + base + c[None, None, :], mask, 0).to(tl.int32)
            hi = tl.load(W + base + K // 4 + c[None, None, :] // 2,
                         mask, 0).to(tl.int32)
            hi = (hi >> ((c[None, None, :] % 2) * 4)) & 15
            c0 = (lo & 3) | ((hi & 1) << 2)
            c1 = ((lo >> 2) & 3) | ((hi & 2) << 1)
            c2 = ((lo >> 4) & 3) | (hi & 4)
            c3 = ((lo >> 6) & 3) | ((hi & 8) >> 1)
            scale = tl.load(SR + r[:, :, None] * (K // 16)
                            + c[None, None, :] // 4, mask, 0).to(tl.int32) * 8
            w0 = tl.load(LUT + scale + c0, mask, 0).to(tl.int32) & 255
            w1 = tl.load(LUT + scale + c1, mask, 0).to(tl.int32) & 255
            w2 = tl.load(LUT + scale + c2, mask, 0).to(tl.int32) & 255
            w3 = tl.load(LUT + scale + c3, mask, 0).to(tl.int32) & 255
            wp = w0 | (w1 << 8) | (w2 << 16) | (w3 << 24)
            xp = tl.load(X4 + slot[:, None] * (K // 4) + c[None, :],
                         (ei[:, None] < TOPK) & (c[None, :] < K // 4), 0)
            acc = tl.inline_asm_elementwise(
                "dp4a.s32.s32 $0, $1, $2, $3;",
                constraints="=r,r,r,r", args=[wp, xp[:, None, :], acc],
                dtype=tl.int32, is_pure=True, pack=1)
        total = tl.sum(acc, 2).to(tl.float32)
        channel = tl.load(SC + r,
                          (ei[:, None] < TOPK) & (rows[None, :] < N), 0.).to(tl.float32)
        scale_x = tl.load(XS + slot, ei < TOPK, 0.).to(tl.float32)
        # Preserve the materialized projection's BF16/FP16 rounding, followed
        # by the reference weighted-contribution and accumulation rounding.
        projected = (total * scale_x[:, None] * channel).to(OUT.dtype.element_ty).to(tl.float32)
        score = tl.load(SCORES + slot, ei < TOPK, 0.).to(tl.float32)
        weighted = (projected * score[:, None]).to(OUT.dtype.element_ty).to(tl.float32)
        result = tl.full((BN,), 0., tl.float32)
        for j in tl.static_range(TOPK):
            value = tl.sum(tl.where(ei[:, None] == j, weighted, 0.), 0)
            result = (result + value).to(OUT.dtype.element_ty).to(tl.float32)
        tl.store(OUT + token * N + rows, result, rows < N)

    @triton.jit
    def _w3a8_gate_swiglu(X4, XS, W, SR, SC, LUT, ROUTE, IDS, OUT,
                           K: tl.constexpr, H: tl.constexpr,
                           BN: tl.constexpr, BK4: tl.constexpr, TOPK: tl.constexpr=0):
        # One CTA computes matching gate/up channels for a routed expert.
        # Keep both dot products and the intermediate activation in registers.
        # Packed weight layout and ConvRot activation quantization are unchanged.
        a = tl.program_id(0)
        token = a // TOPK if TOPK else 0
        rows = tl.program_id(1) * BN + tl.arange(0, BN)
        branch = tl.arange(0, 2)
        expert = tl.load(IDS + a).to(tl.int32)
        local = tl.load(ROUTE + 2 * expert + 1).to(tl.int32)
        r = local * (2 * H) + branch[:, None] * H + rows[None, :]
        kr = tl.arange(0, BK4)
        acc = tl.full((2, BN, BK4), 0, tl.int32)
        for step in range(tl.cdiv(K // 4, BK4)):
            c = step * BK4 + kr
            mask = ((rows[None, :, None] < H) & (c[None, None, :] < K // 4))
            base = r[:, :, None] * (K * 3 // 8)
            lo = tl.load(W + base + c[None, None, :], mask, 0).to(tl.int32)
            hi = tl.load(W + base + K // 4 + c[None, None, :] // 2,
                         mask, 0).to(tl.int32)
            hi = (hi >> ((c[None, None, :] % 2) * 4)) & 15
            c0 = (lo & 3) | ((hi & 1) << 2)
            c1 = ((lo >> 2) & 3) | ((hi & 2) << 1)
            c2 = ((lo >> 4) & 3) | (hi & 4)
            c3 = ((lo >> 6) & 3) | ((hi & 8) >> 1)
            scale = tl.load(SR + r[:, :, None] * (K // 16)
                            + c[None, None, :] // 4, mask, 0).to(tl.int32) * 8
            w0 = tl.load(LUT + scale + c0, mask, 0).to(tl.int32) & 255
            w1 = tl.load(LUT + scale + c1, mask, 0).to(tl.int32) & 255
            w2 = tl.load(LUT + scale + c2, mask, 0).to(tl.int32) & 255
            w3 = tl.load(LUT + scale + c3, mask, 0).to(tl.int32) & 255
            wp = w0 | (w1 << 8) | (w2 << 16) | (w3 << 24)
            xp = tl.load(X4 + token * (K // 4) + c, c < K // 4, 0)
            acc = tl.inline_asm_elementwise(
                "dp4a.s32.s32 $0, $1, $2, $3;",
                constraints="=r,r,r,r", args=[wp, xp[None, None, :], acc],
                dtype=tl.int32, is_pure=True, pack=1)
        total = tl.sum(acc, 2).to(tl.float32)
        channel = tl.load(SC + r, rows[None, :] < H, 0.).to(tl.float32)
        scale_x = tl.load(XS + token).to(tl.float32)
        projected = (total * scale_x * channel).to(OUT.dtype.element_ty).to(tl.float32)
        # Pick gate and up separately, matching the native projection layout.
        g = tl.sum(tl.where(branch[:, None] == 0, projected, 0.), 0)
        u = tl.sum(tl.where(branch[:, None] == 1, projected, 0.), 0)
        # Match PyTorch SiLU's output cast before the subsequent multiplication.
        silu = (g / (1. + libdevice.exp(-g))).to(OUT.dtype.element_ty).to(tl.float32)
        tl.store(OUT + a * H + rows, silu * u, rows < H)

    @triton.jit
    def _w3a8_gate_swiglu_reuse(X4, XS, W, SR, SC, LUT, ROUTE, IDS, OUT,
                           K: tl.constexpr, H: tl.constexpr,
                           BN: tl.constexpr, BK4: tl.constexpr, TOPK: tl.constexpr):
        # A token-zero route owns any matching token-one route.
        # Router top-k has unique expert IDs within each token. The second
        # CTA is skipped only for a match; both outputs retain original slots.
        a=tl.program_id(0)
        token=a//TOPK
        expert=tl.load(IDS+a).to(tl.int32)
        rids=tl.arange(0,16)
        opposite=tl.load(IDS+(1-token)*TOPK+rids,rids<TOPK,other=-1)
        match=tl.min(tl.where((rids<TOPK)&(opposite==expert),rids,TOPK),0)
        paired=(token==0)&(match<TOPK)
        if (token==0)|(match==TOPK):
            rows = tl.program_id(1) * BN + tl.arange(0, BN)
            branch = tl.arange(0, 2)
            local = tl.load(ROUTE + 2 * expert + 1).to(tl.int32)
            r = local * (2 * H) + branch[:, None] * H + rows[None, :]
            kr = tl.arange(0, BK4)
            acc = tl.full((2, BN, BK4), 0, tl.int32)
            acc_other = tl.full((2, BN, BK4), 0, tl.int32)
            for step in range(tl.cdiv(K // 4, BK4)):
                c = step * BK4 + kr
                mask = ((rows[None, :, None] < H) & (c[None, None, :] < K // 4))
                base = r[:, :, None] * (K * 3 // 8)
                lo = tl.load(W + base + c[None, None, :], mask, 0).to(tl.int32)
                hi = tl.load(W + base + K // 4 + c[None, None, :] // 2,
                             mask, 0).to(tl.int32)
                hi = (hi >> ((c[None, None, :] % 2) * 4)) & 15
                c0 = (lo & 3) | ((hi & 1) << 2)
                c1 = ((lo >> 2) & 3) | ((hi & 2) << 1)
                c2 = ((lo >> 4) & 3) | (hi & 4)
                c3 = ((lo >> 6) & 3) | ((hi & 8) >> 1)
                scale = tl.load(SR + r[:, :, None] * (K // 16)
                                + c[None, None, :] // 4, mask, 0).to(tl.int32) * 8
                w0 = tl.load(LUT + scale + c0, mask, 0).to(tl.int32) & 255
                w1 = tl.load(LUT + scale + c1, mask, 0).to(tl.int32) & 255
                w2 = tl.load(LUT + scale + c2, mask, 0).to(tl.int32) & 255
                w3 = tl.load(LUT + scale + c3, mask, 0).to(tl.int32) & 255
                wp = w0 | (w1 << 8) | (w2 << 16) | (w3 << 24)
                xp = tl.load(X4 + token * (K // 4) + c, c < K // 4, 0)
                acc = tl.inline_asm_elementwise(
                    "dp4a.s32.s32 $0, $1, $2, $3;",
                    constraints="=r,r,r,r", args=[wp, xp[None, None, :], acc],
                    dtype=tl.int32, is_pure=True, pack=1)
                if paired:
                    xp_other=tl.load(X4 + (K // 4) + c,c<K//4,0)
                    acc_other=tl.inline_asm_elementwise(
                        "dp4a.s32.s32 $0, $1, $2, $3;",
                        constraints="=r,r,r,r",args=[wp,xp_other[None,None,:],acc_other],
                        dtype=tl.int32,is_pure=True,pack=1)
            total = tl.sum(acc, 2).to(tl.float32)
            channel = tl.load(SC + r, rows[None, :] < H, 0.).to(tl.float32)
            scale_x = tl.load(XS + token).to(tl.float32)
            projected = (total * scale_x * channel).to(OUT.dtype.element_ty).to(tl.float32)
            # Pick gate and up separately, matching the native projection layout.
            g = tl.sum(tl.where(branch[:, None] == 0, projected, 0.), 0)
            u = tl.sum(tl.where(branch[:, None] == 1, projected, 0.), 0)
            # Match PyTorch SiLU's output cast before the subsequent multiplication.
            silu = (g / (1. + libdevice.exp(-g))).to(OUT.dtype.element_ty).to(tl.float32)
            tl.store(OUT + a * H + rows, silu * u, rows < H)
            if paired:
                total_other=tl.sum(acc_other,2).to(tl.float32)
                xs_other=tl.load(XS+1).to(tl.float32)
                projected_other=(total_other*xs_other*channel).to(OUT.dtype.element_ty).to(tl.float32)
                g_other=tl.sum(tl.where(branch[:,None]==0,projected_other,0.),0)
                u_other=tl.sum(tl.where(branch[:,None]==1,projected_other,0.),0)
                silu_other=(g_other/(1.+libdevice.exp(-g_other))).to(OUT.dtype.element_ty).to(tl.float32)
                tl.store(OUT+(TOPK+match)*H+rows,silu_other*u_other,rows<H)


    @triton.jit
    def _grouped_gemv(X, XS, W, SR, SC, CB, ROUTE, IDS, OUT,
                      K: tl.constexpr, N: tl.constexpr, ROW_BYTES: tl.constexpr,
                      GROUP_SIZE: tl.constexpr, BITS: tl.constexpr, REL_FP8: tl.constexpr,
                      GROUP: tl.constexpr, TOPK: tl.constexpr,
                      FIRST: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        a = tl.program_id(0)
        rows = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        e = tl.load(IDS + a).to(tl.int32)
        group = tl.load(ROUTE + 2 * e)
        local = tl.load(ROUTE + 2 * e + 1)
        if group == GROUP:
            kr = tl.arange(0, BLOCK_K)
            r = local * N + rows
            acc = tl.full((BLOCK_N, BLOCK_K), 0, tl.int32)
            src = a // TOPK if FIRST else a
            for start in range(tl.cdiv(K, BLOCK_K)):
                c = start * BLOCK_K + kr
                mask = (rows[:, None] < N) & (c[None, :] < K)
                base = r[:, None] * ROW_BYTES
                if BITS == 8:
                    qw = tl.load(W + base + c[None, :], mask, 0).to(tl.int32)
                else:
                    if BITS == 3:
                        lo = tl.load(W + base + c[None, :] // 4, mask, 0).to(tl.int32)
                        hi = tl.load(W + base + K // 4 + c[None, :] // 8, mask, 0).to(tl.int32)
                        code = ((lo >> (2 * (c[None, :] % 4))) & 3) | (((hi >> (c[None, :] % 8)) & 1) << 2)
                    else:
                        byte = tl.load(W + base + c[None, :] // 2, mask, 0).to(tl.int32)
                        code = (byte >> (4 * (c[None, :] % 2))) & 15
                    qw = _grid_value(
                        SR + r[:, None] * (K // GROUP_SIZE) + c[None, :] // GROUP_SIZE,
                        CB, code, mask, BITS, REL_FP8)
                qx = tl.load(X + src * K + c, c < K, 0).to(tl.int32)
                acc += qw * qx[None, :]
            total = tl.sum(acc, 1).to(tl.float32)
            channel = tl.load(SC + r, rows < N, 0).to(tl.float32)
            scale = tl.load(XS + src).to(tl.float32)
            tl.store(OUT + a * N + rows, total * scale * channel, rows < N)


if triton is not None:
    @triton.jit
    def _grouped_gemm(X, XS, W, SR, SC, CB, ROUTE, ORDER, OFFSETS,
                      TILE_OFFSETS, TILE_EXPERT, OUT,
                      K: tl.constexpr, N: tl.constexpr, ROW_BYTES: tl.constexpr,
                      GROUP_SIZE: tl.constexpr, BITS: tl.constexpr, REL_FP8: tl.constexpr,
                      GROUP: tl.constexpr, TOPK: tl.constexpr, FIRST: tl.constexpr,
                      E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        tile = tl.program_id(0)
        e = tl.load(TILE_EXPERT + tile).to(tl.int32)
        if e < E:
            group = tl.load(ROUTE + 2 * e)
            if group == GROUP:
                local = tl.load(ROUTE + 2 * e + 1)
                start = tl.load(OFFSETS + e)
                end = tl.load(OFFSETS + e + 1)
                tile_start = tl.load(TILE_OFFSETS + e)
                pos = start + (tile - tile_start) * BM + tl.arange(0, BM)
                valid = pos < end
                a = tl.load(ORDER + pos, valid, 0).to(tl.int32)
                src = a // TOPK if FIRST else a
                rows = tl.program_id(1) * BN + tl.arange(0, BN)
                r = local * N + rows
                kr = tl.arange(0, BK)
                acc = tl.full((BM, BN), 0, tl.int32)
                for step in range(tl.cdiv(K, BK)):
                    c = step * BK + kr
                    x = tl.load(X + src[:, None] * K + c[None, :],
                                valid[:, None] & (c[None, :] < K), 0).to(tl.int8)
                    mask = (rows[None, :] < N) & (c[:, None] < K)
                    base = r[None, :] * ROW_BYTES
                    if BITS == 8:
                        qw = tl.load(W + base + c[:, None], mask, 0).to(tl.int8)
                    else:
                        if BITS == 3:
                            lo = tl.load(W + base + c[:, None] // 4, mask, 0).to(tl.int32)
                            hi = tl.load(W + base + K // 4 + c[:, None] // 8, mask, 0).to(tl.int32)
                            code = ((lo >> (2 * (c[:, None] % 4))) & 3) | (((hi >> (c[:, None] % 8)) & 1) << 2)
                        else:
                            byte = tl.load(W + base + c[:, None] // 2, mask, 0).to(tl.int32)
                            code = (byte >> (4 * (c[:, None] % 2))) & 15
                        qw = _grid_value(
                            SR + r[None, :] * (K // GROUP_SIZE) + c[:, None] // GROUP_SIZE,
                            CB, code, mask, BITS, REL_FP8).to(tl.int8)
                    acc = tl.dot(x, qw, acc)
                sc = tl.load(SC + r, rows < N, 0).to(tl.float32)
                xs = tl.load(XS + src, valid, 0).to(tl.float32)
                y = acc.to(tl.float32) * xs[:, None] * sc[None, :]
                tl.store(OUT + a[:, None] * N + rows[None, :], y,
                         valid[:, None] & (rows[None, :] < N))


def make_plan(ids, expert_count, block=16):
    """Fixed-size GPU tile plan, no nonzero/bincount/D2H synchronization."""
    flat = ids.reshape(-1).contiguous()
    order = flat.argsort(stable=True).to(torch.int32)
    sorted_ids = flat.index_select(0, order.long())
    boundary = torch.arange(expert_count + 1, device=ids.device, dtype=ids.dtype)
    offsets = torch.searchsorted(sorted_ids, boundary, out_int32=True)
    counts = offsets[1:] - offsets[:-1]
    tiles = (counts + block - 1) // block
    ends = tiles.cumsum(0, dtype=torch.int32)
    starts = torch.cat((ends.new_zeros(1), ends))
    # Sum ceil(count/block) <= ceil(total/block)+expert_count.
    max_tiles = (flat.numel() + block - 1) // block + expert_count
    tile_expert = torch.searchsorted(ends, torch.arange(max_tiles, device=ids.device,
                                                       dtype=torch.int32), right=True, out_int32=True)
    return order, offsets, starts, tile_expert


def _geometry(weight, bank):
    p = getattr(weight, "_params", None)
    q = getattr(weight, "_qdata", None)
    if p is None or q is None or getattr(bank, "_full_precision_mm", True):
        return None
    fmt = getattr(bank, "quant_format", None)
    if fmt not in ("w3a8_int8", "asym_w4a8_int8", "w4a8_int8", "int8_tensorwise"):
        return None
    if (getattr(p, "mma_packed", False) or getattr(p, "transposed", False)
            or getattr(p, "tiled", False) or getattr(p, "correction", None) is not None):
        return None
    k, n = bank.in_features, bank.out_features
    if (q.ndim != 2 or q.shape[0] != bank.num_experts * n or not q.is_contiguous()
            or q.dtype != torch.int8 or k % 256 or getattr(p, "convrot_groupsize", None) != 256
            or getattr(bank, "bias", None) is not None):
        return None
    if fmt == "int8_tensorwise":
        scale = getattr(p, "scale", None)
        if (not getattr(p, "convrot", False) or q.shape[1] != k
                or scale is None or scale.numel() != q.shape[0] or not scale.is_contiguous()):
            return None
        # The unused SR/CB arguments in the BITS=8 specialization are
        # placeholders; only the per-output-channel INT8 scale is consumed.
        return k, n, 8, 16, scale, scale, scale
    bits = q.shape[1] * 8 // k
    cb, rel, channel = (getattr(p, "codebook", None), getattr(p, "scale", None),
                        getattr(p, "s_channel", None))
    if (bits not in (3, 4) or q.shape[1] * 8 != k * bits
            or getattr(p, "group_size", None) != 16
            or cb is None or cb.numel() != 2 ** bits or channel is None or rel is None
            or rel.shape != (q.shape[0], k // 16)
            or rel.dtype not in (torch.float8_e4m3fn, torch.float32, torch.float16, torch.bfloat16)
            or channel.numel() != q.shape[0]
            or any(not t.is_contiguous() for t in (cb, rel, channel))):
        return None
    return k, n, bits, 16, rel, channel, cb


def eligible(packed, x):
    return (triton is not None and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)
            and torch.version.hip is None and all(
                callable(getattr(b, "_cast_bank", None))
                and _geometry(getattr(b, "weight", None), b) is not None
                and not getattr(b, "_qwen4_grouped_failed", False)
                and not getattr(b, "weight_function", ())
                and not getattr(b, "bias_function", ())
                for b in packed.banks))


def _pair_projection_candidate(xq,xs,weight,bank,route,ids,output,group,first,
                               topk,k,n,rel,channel,lut,tile,baseline):
    mode=_PAIR_EXPERT.get()
    if (mode=="baseline" or (mode=="reuse_down" and first)
            or ids.shape[0]!=2 or not 1<=topk<=16 or group!=0
            or bank.num_experts!=route.shape[0] or not xq.is_contiguous()):
        return False
    key=(mode,first,tuple(xq.shape),tuple(ids.shape),str(xq.device),str(output.dtype),tile)
    checks=getattr(bank,"_qwen4_pair_projection_checks",None)
    if checks is None:
        checks=bank._qwen4_pair_projection_checks={}
    count=checks.get(key,0)
    capture=torch.cuda.is_current_stream_capturing()
    if count<0 or (capture and count<2):
        return False
    def candidate(dst):
        if mode=="reuse_down":
            bn,bk4,warps=tile
            _pair_down_reuse[(ids.numel(),triton.cdiv(n,bn))](
                xq.view(torch.int32),xs,weight._qdata,rel,channel,lut,route,ids,dst,
                K=k,N=n,TOPK=topk,BN=bn,BK4=bk4,num_warps=warps,enable_fp_fusion=False)
        else:
            _pair_expert_mma[(ids.numel(),triton.cdiv(n,32))](
                xq,xs,weight._qdata,rel,channel,lut,route,ids,dst,
                K=k,N=n,TOPK=topk,FIRST=first,BN=32,BK=64,num_warps=4,enable_fp_fusion=False)
    try:
        if count>=2:
            candidate(output)
            name="_qwen4_"+mode+"_dispatches"
            setattr(bank,name,getattr(bank,name,0)+1)
            return True
        baseline(tile)
        probe=torch.empty_like(output)
        candidate(probe)
        torch.testing.assert_close(probe,output,rtol=0,atol=0)
        checks[key]=count+1
        if count+1==2:
            LOG.info("Qwen4 pair expert verified: mode=%s first=%s K=%d N=%d",mode,first,k,n)
        return True
    except Exception as exc:
        from .kernel_errors import fatal_cuda_error
        if fatal_cuda_error(exc) or capture:
            raise
        checks[key]=-1
        LOG.info("Qwen4 pair expert rejected: mode=%s first=%s %s",mode,first,str(exc).splitlines()[0])
        return False


def _launch(xq, xs, weight, bank, route, ids, output, group, first, topk, plan=None, tune=False):
    k, n, bits, group_size, rel, channel, cb = _geometry(weight, bank)
    if bits != 8:
        rel, rel_fp8 = relative_scale_storage(rel)
    else:
        rel_fp8 = False
    if rel_fp8:
        cb = decode_lut(bank, cb, xq.device)
    if plan is not None:
        order, offsets, starts, tile_expert = plan
        def launch(tile):
            bn,bk=tile
            _grouped_gemm[(tile_expert.numel(), triton.cdiv(n,bn))](
                xq, xs, weight._qdata, rel, channel, cb,
                route, order, offsets, starts, tile_expert, output,
                K=k, N=n, ROW_BYTES=k * bits // 8, GROUP_SIZE=group_size,
                BITS=bits, REL_FP8=rel_fp8, GROUP=group, TOPK=topk, FIRST=first, E=route.shape[0],
                BM=16, BN=bn, BK=bk, num_warps=4)
        tile=_BASE_TILE
        # Multi-page banks only write part of output, so whole-output parity
        # and timing are restricted to whole banks. Bucket batch length to
        # amortize tuning across layers and requests.
        if (tune and _PREFILL_TUNE.get() in ("tuned", "cached") and bank.num_experts==route.shape[0]
                and ids.shape[0]>=64 and not torch.cuda.is_current_stream_capturing()):
            key=(str(xq.device),k,n,bits,rel_fp8,str(channel.dtype),str(output.dtype),
                 route.shape[0],topk,first,(ids.shape[0]-1).bit_length(),tuning_policy())
            tile=_GEMM_TILES.get(key)
            if tile is None:
                tile=(_tune_gemm(launch,output,key) if _PREFILL_TUNE.get()=="tuned"
                      else _BASE_TILE)
        launch(tile)
        return
    if rel_fp8 and xq.is_contiguous() and not getattr(bank, "_qwen4_dp4a_failed", False):
        try:
            def launch(tile):
                bn, bk4, warps = tile
                _grouped_dp4a[(ids.numel(), triton.cdiv(n, bn))](
                    xq.view(torch.int32), xs, weight._qdata, rel, channel, cb,
                    route, ids, output, K=k, N=n, ROW_BYTES=k * bits // 8,
                    BITS=bits, GROUP=group, TOPK=topk, FIRST=first, BN=bn,
                    BK4=bk4, num_warps=warps)
            tile = _DECODE_BASE_TILE
            # Multi-page banks only write a subset of output. Never tune
            # these or the synthetic single-expert correctness probe.
            if tune and bank.num_experts == route.shape[0]:
                key = (str(xq.device), k, n, bits, str(channel.dtype),
                       str(output.dtype), route.shape[0], topk, first,
                       ids.shape[0],tuning_policy())
                cached = _DECODE_TILES.get(key)
                if cached is not None:
                    tile = cached
                elif not torch.cuda.is_current_stream_capturing():
                    tile = _tune_decode(launch, output, key)
            if bits!=3 or not _pair_projection_candidate(xq,xs,weight,bank,route,ids,output,
                    group,first,topk,k,n,rel,channel,cb,tile,launch):
                launch(tile)
            bank._qwen4_dp4a_used = True
            return
        except Exception as exc:
            from .kernel_errors import fatal_cuda_error
            if fatal_cuda_error(exc) or torch.cuda.is_current_stream_capturing():
                raise
            bank._qwen4_dp4a_failed = True
            LOG.warning("Qwen4 packed DP4A unavailable; using scalar grouped GEMV: %s", exc)
    _grouped_gemv[(ids.numel(), triton.cdiv(n, 4))](
        xq, xs, weight._qdata, rel, channel, cb,
        route, ids, output, K=k, N=n, ROW_BYTES=k * bits // 8,
        GROUP_SIZE=group_size, BITS=bits, REL_FP8=rel_fp8, GROUP=group, TOPK=topk,
        FIRST=first, BLOCK_N=4, BLOCK_K=256, num_warps=4)


def quantize_decode_activation(x):
    """Use Kitchen's single-launch ConvRot+INT8 kernel when bit-identical.

    The old staged activation path allocates rotated/absmax scratch and
    launches two kernels per projection. Decode has 80 expert projections
    per token. The fused native quantizer can eliminate one launch each.
    Never retain input or output tensors across graph capture scopes.
    """
    from comfy_kitchen.backends import cuda as b
    staged=b.quantize_int8_convrot_staged
    fast=getattr(b,"quantize_int8_rowwise_convrot64",None)
    if (os.environ.get("QWEN4_FAST_DECODE_QUANT","auto").lower() in ("0","off","false")
            or fast is None or not x.is_cuda or x.ndim!=2 or not x.is_contiguous()
            or x.shape[0]>16 or x.shape[1]%256
            or x.dtype not in (torch.bfloat16,torch.float16)):
        return staged(x,256)
    key=(str(x.device),str(x.dtype),tuple(x.shape))
    decision=_DECODE_QUANTIZERS.get(key)
    if decision is False:
        return staged(x,256)
    capturing=torch.cuda.is_current_stream_capturing()
    if decision is True:
        try:
            return fast(x,256)
        except Exception as exc:
            from .kernel_errors import fatal_cuda_error
            if fatal_cuda_error(exc) or capturing:
                raise
            _DECODE_QUANTIZERS[key]=False
            LOG.warning("Qwen4 fused decode quantizer unavailable; retaining staged path: %s",exc)
            return staged(x,256)
    if capturing:
        return staged(x,256)
    expected=staged(x,256)
    try:
        actual=fast(x,256)
        torch.testing.assert_close(actual[0],expected[0],rtol=0,atol=0)
        torch.testing.assert_close(actual[1],expected[1],rtol=0,atol=0)
        # Require a second independent activation before selecting it.
        checks=1 if decision is None else decision+1
        _DECODE_QUANTIZERS[key]=True if checks>=2 else checks
        if checks>=2:
            LOG.info("Qwen4 decode ConvRot: single-launch quantizer verified %s",key)
        return expected
    except Exception as exc:
        from .kernel_errors import fatal_cuda_error
        if fatal_cuda_error(exc):
            raise
        _DECODE_QUANTIZERS[key]=False
        LOG.info("Qwen4 decode ConvRot: staged quantizer retained %s (%s)",
                 key,str(exc).splitlines()[0])
        return expected


def projection(packed, x, ids, first, plan=None):
    """Output one row per assignment, keeping expert IDs on the GPU."""
    from comfy_kitchen.backends.cuda import quantize_int8_convrot_staged
    topk = ids.shape[-1]
    ids = ids.contiguous()
    x = x.contiguous()
    xq, xs = (quantize_decode_activation(x) if plan is None
              else quantize_int8_convrot_staged(x, 256))
    key = str(x.device)
    routes = getattr(packed, "_qwen4_gpu_routes", None)
    if routes is None:
        routes = packed._qwen4_gpu_routes = {}
    if key not in routes:
        routes[key] = torch.tensor(packed.route, dtype=torch.int32, device=x.device)
    route = routes[key]
    n = packed.banks[0].out_features
    out = torch.empty((ids.numel(), n), device=x.device, dtype=x.dtype)
    for group, bank in enumerate(packed.banks):
        # Lease one bank at a time. A VBAR miss can use shared cast storage.
        with bank._cast_bank(x) as (w, b):
            if _geometry(w, bank) is None or b is not None:
                raise RuntimeError("Incompatible resident expert bank layout")
            check_key = "_qwen4_grouped_gemm_checked" if plan is not None else "_qwen4_grouped_checked"
            if not getattr(bank, check_key, False):
                if x.is_cuda and torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Unverified Qwen4 expert kernel during capture")
                # Compare the actual device kernels once per bank. Never enable
                # this path silently if the installed Kitchen layout changed.
                probe = x[:min(17 if plan is not None else 1, x.shape[0])].contiguous()
                pq, ps = quantize_int8_convrot_staged(probe, 256)
                proute = torch.tensor([[group, 0]], device=x.device, dtype=torch.int32)
                pids = torch.zeros((probe.shape[0], 1), device=x.device, dtype=torch.long)
                actual = torch.empty((probe.shape[0], n), dtype=x.dtype, device=x.device)
                pplan = make_plan(pids, 1) if plan is not None else None
                _launch(pq, ps, w, bank, proute, pids, actual, group, True, 1, pplan)
                expected = bank._expert_linear_impl(probe, w, b, 0)
                torch.testing.assert_close(actual, expected, rtol=0.035, atol=0.03)
                setattr(bank, check_key, True)
            _launch(xq, xs, w, bank, route, ids, out, group, first, topk, plan, tune=True)
    return out


if triton is not None:
    @triton.jit
    def _reduce_experts(V, S, ORDER, OUT, H: tl.constexpr, TOPK: tl.constexpr,
                        BLOCK: tl.constexpr):
        token = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        # Match reference ascending-expert accumulation, including the
        # original output dtype's rounding after every weighted addition.
        acc = tl.full((BLOCK,), 0, tl.float32)
        for j in tl.static_range(TOPK):
            slot = tl.load(ORDER + token * TOPK + j).to(tl.int32)
            value = tl.load(V + (token * TOPK + slot) * H + col,
                            col < H, 0.0).to(tl.float32)
            score = tl.load(S + token * TOPK + slot).to(tl.float32)
            weighted = (value * score).to(OUT.dtype.element_ty).to(tl.float32)
            acc = (acc + weighted).to(OUT.dtype.element_ty).to(tl.float32)
        tl.store(OUT + token * H + col, acc, col < H)


def reduce_experts(values, ids, scores, dtype, fused=True):
    order = ids.argsort(dim=-1, stable=True).contiguous()
    n, topk = ids.shape
    h = values.shape[-1]
    if (fused and triton is not None and values.is_cuda
            and values.dtype == dtype and dtype in (torch.bfloat16, torch.float16)
            and scores.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and 1 <= topk <= 16):
        output = torch.empty((n,h), device=values.device, dtype=dtype)
        _reduce_experts[(n,triton.cdiv(h,256))](
            values.contiguous(), scores.contiguous(), order, output,
            h, topk, 256, num_warps=4, enable_fp_fusion=False)
        return output
    values = (values.reshape(n,topk,h) * scores.unsqueeze(-1)).to(dtype)
    values = values.gather(1, order.unsqueeze(-1).expand_as(values))
    out = torch.zeros((n,h),device=values.device,dtype=dtype)
    for j in range(topk):
        out.add_(values[:,j])
    return out


def _project_reduce(down, middle, ids, scores, dtype, plan):
    values = projection(down, middle, ids, False, plan)
    # Match ascending expert accumulation (BF16 contribution rounding).
    fused = not getattr(down, "_qwen4_reduce_failed", False)
    try:
        out = reduce_experts(values, ids, scores, dtype, fused=fused)
        if fused and not getattr(down, "_qwen4_reduce_checked", False):
            expected = reduce_experts(values, ids, scores, dtype, fused=False)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            down._qwen4_reduce_checked = True
        return out
    except Exception as exc:
        from .kernel_errors import fatal_cuda_error
        if fatal_cuda_error(exc) or torch.cuda.is_current_stream_capturing():
            raise
        down._qwen4_reduce_failed = True
        LOG.warning("Qwen4 fused expert reduction unavailable; using native reduction: %s", exc)
        return reduce_experts(values, ids, scores, dtype, fused=False)


def _down_reduce_launch(down, middle, ids, scores, tile):
    """Single-token, whole-bank W3A8 path. All pointers remain under lease."""
    from comfy_kitchen.backends.cuda import quantize_int8_convrot_staged
    bank = down.banks[0]
    middle = middle.contiguous()
    ids = ids.contiguous()
    scores = scores.contiguous()
    order = ids.argsort(dim=-1, stable=True).contiguous()
    xq, xs = quantize_decode_activation(middle)
    routes = down._qwen4_gpu_routes
    route = routes[str(middle.device)]
    bn, bk4, warps = tile
    with bank._cast_bank(middle) as (weight, bias):
        geo = _geometry(weight, bank)
        if geo is None or bias is not None:
            raise RuntimeError("Fused W3A8 down bank is no longer compatible")
        k, n, bits, _, rel, channel, cb = geo
        rel, fp8 = relative_scale_storage(rel)
        if bits != 3 or not fp8:
            raise RuntimeError("Fused down requires packed W3A8 with FP8 relative scales")
        lut = decode_lut(bank, cb, middle.device)
        out = torch.empty((ids.shape[0], n), device=middle.device, dtype=middle.dtype)
        _w3a8_down_reduce[(triton.cdiv(n, bn),ids.shape[0])](
            xq.view(torch.int32), xs, weight._qdata, rel, channel, lut,
            route, ids, scores, order, out, K=k, N=n, TOPK=ids.shape[-1],
            E=triton.next_power_of_2(ids.shape[-1]), BN=bn, BK4=bk4,
            num_warps=warps, enable_fp_fusion=False)
    return out


def _fused_stage_graph_tuning(packed,x,ids,*,scores=None,activation=None):
    """Compare raw fused vs separate GPU stages under one native cast lease.

    Both alternatives consume identical prequantized activations and route
    indices. Common casts, ConvRot, and (for down) sorting are outside timing.
    No graph or derived weight survives lease release. Candidates are checked
    against the baseline before timing and independently on actual banks later.
    """
    from .kernel_errors import fatal_cuda_error
    bank=packed.banks[0]
    x=x.contiguous()
    ids=ids.contiguous()
    first=scores is None
    q,xs=quantize_decode_activation(x)
    route=packed._qwen4_gpu_routes[str(x.device)]
    topk=ids.shape[-1]
    if not first:
        scores=scores.contiguous()
        order=ids.argsort(dim=-1,stable=True).contiguous()
    with bank._cast_bank(x) as (weight,bias):
        geo=_geometry(weight,bank)
        if geo is None or bias is not None:
            raise RuntimeError("Incompatible native bank for graph tuning")
        k,n,bits,_,rel,channel,cb=geo
        rel,fp8=relative_scale_storage(rel)
        if bits!=3 or not fp8:
            raise RuntimeError("Graph tuning requires W3A8 FP8 scales")
        lut=decode_lut(bank,cb,x.device)
        values=torch.empty((ids.numel(),n),device=x.device,dtype=x.dtype)
        if first:
            h=n//2
            out=torch.empty((ids.numel(),h),device=x.device,dtype=x.dtype)
            options=_FUSED_GATE_CANDIDATES
        else:
            out=torch.empty((ids.shape[0],n),device=x.device,dtype=x.dtype)
            options=_FUSED_DOWN_CANDIDATES

        def separate():
            _launch(q,xs,weight,bank,route,ids,values,0,first,topk,tune=True)
            if first:
                g,u=values.chunk(2,dim=-1)
                return activation(g)*u
            if getattr(packed,"_qwen4_reduce_failed",False):
                return reduce_experts(values,ids,scores,x.dtype,fused=False)
            _reduce_experts[(ids.shape[0],triton.cdiv(n,256))](
                values,scores,order,out,n,topk,256,num_warps=4,enable_fp_fusion=False)
            return out

        def fused(tile):
            bn,bk4,warps=tile
            if first:
                gate_kernel=_w3a8_gate_swiglu_reuse if reuse_pair_gate(ids) else _w3a8_gate_swiglu
                gate_kernel[(ids.numel(),triton.cdiv(h,bn))](
                    q.view(torch.int32),xs,weight._qdata,rel,channel,lut,
                    route,ids,out,K=k,H=h,BN=bn,BK4=bk4,TOPK=topk,num_warps=warps,
                    enable_fp_fusion=False)
            else:
                _w3a8_down_reduce[(triton.cdiv(n,bn),ids.shape[0])](
                    q.view(torch.int32),xs,weight._qdata,rel,channel,lut,
                    route,ids,scores,order,out,K=k,N=n,TOPK=topk,
                    E=triton.next_power_of_2(topk),BN=bn,BK4=bk4,
                    num_warps=warps,enable_fp_fusion=False)
            return out

        expected=separate().clone()
        baseline=_graph_kernel_ms(separate,x.device)
        candidates={}
        for tile in options:
            try:
                torch.testing.assert_close(fused(tile),expected,rtol=0,atol=0)
                candidates[tile]=_graph_kernel_ms(lambda:fused(tile),x.device)
            except Exception as exc:
                if fatal_cuda_error(exc):
                    raise
                LOG.info("Qwen4 fused graph tile %s rejected: %s",
                         tile,str(exc).splitlines()[0])
        return baseline,candidates


def _try_fused_down(down, middle, ids, scores, dtype):
    """Opt in only after exact parity and a measured end-to-end stage win."""
    if (os.environ.get("QWEN4_FUSED_DOWN", "auto").lower() in ("0", "off", "false")
            or triton is None or not middle.is_cuda or len(down.banks) != 1
            or ids.ndim != 2 or not fused_rows(ids.shape[0])
            or not 1 <= ids.shape[-1] <= 16 or middle.shape[0] != ids.numel()
            or middle.dtype != dtype or dtype not in (torch.bfloat16, torch.float16)
            or scores.dtype not in (torch.float32, torch.bfloat16, torch.float16)):
        return None
    bank = down.banks[0]
    geometry = _geometry(getattr(bank, "weight", None), bank)
    if (geometry is None or geometry[2] != 3
            or geometry[4].dtype != torch.float8_e4m3fn
            or bank.num_experts != len(down.route)):
        return None
    k, n = geometry[:2]
    key = (str(middle.device), k, n, ids.shape[-1], str(dtype),
           str(scores.dtype), str(geometry[5].dtype), bank.num_experts,tuning_policy(),ids.shape[0])
    decision_attr="_qwen4_fused_down_decision"+("_robust" if tuning_policy()=="robust" else "")+("_pair" if ids.shape[0]==2 else "_block"+str(ids.shape[0]) if ids.shape[0]>2 else "")
    decision = getattr(down, decision_attr, None)
    capture = torch.cuda.is_current_stream_capturing()
    from .kernel_errors import fatal_cuda_error
    if decision is not None and decision[0] == key:
        if decision[1] is None:
            return None
        try:
            result=_down_reduce_launch(down, middle, ids, scores, decision[1])
            if ids.shape[0]==2:
                down._qwen4_pair_down_dispatches=getattr(down,"_qwen4_pair_down_dispatches",0)+1
            return result
        except Exception as exc:
            if fatal_cuda_error(exc) or capture:
                raise
            setattr(down,decision_attr,(key, None))
            LOG.warning("Qwen4 fused down unavailable; using separate projection/reduction: %s", exc)
            return None
    if capture:
        # Capture only paths that have been verified during ordinary decode.
        return None
    # Baseline initializes and checks the native grouped bank, routes and LUT.
    reference = _project_reduce(down, middle, ids, scores, dtype, None)
    tile = _FUSED_DOWN_TILES.get(key)
    if key in _FUSED_DOWN_TILES and tile is None:
        setattr(down,decision_attr,(key, None))
        return reference
    try:
        if tile is None:
            baseline_ms,candidates = _fused_stage_graph_tuning(
                down,middle,ids,scores=scores)
            if candidates:
                best = min(candidates, key=candidates.get)
                if candidates[best] < baseline_ms * .95:
                    tile = best
            if len(_FUSED_DOWN_TILES) >= 128:
                _FUSED_DOWN_TILES.clear()
            _FUSED_DOWN_TILES[key] = tile
            LOG.info("Qwen4 fused down graph tuning: geometry=%s separate_kernel_ms=%.4f fused_kernel_ms=%s selected=%s",
                     key, baseline_ms, {str(t): round(v, 4) for t,v in candidates.items()}, tile)
        if tile is not None:
            # Every individual bank must independently pass exact parity.
            actual = _down_reduce_launch(down, middle, ids, scores, tile)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        setattr(down,decision_attr,(key, tile))
        return reference
    except Exception as exc:
        if fatal_cuda_error(exc):
            raise
        setattr(down,decision_attr,(key, None))
        LOG.warning("Qwen4 fused down validation failed; retaining baseline: %s", exc)
        return reference


def _gate_swiglu_reference(gate, x, ids, activation, plan=None):
    gate_up = projection(gate, x, ids, True, plan)
    g, u = gate_up.chunk(2, dim=-1)
    return activation(g) * u


def _gate_swiglu_launch(gate, x, ids, tile):
    from comfy_kitchen.backends.cuda import quantize_int8_convrot_staged
    bank = gate.banks[0]
    x = x.contiguous()
    ids = ids.contiguous()
    xq, xs = quantize_decode_activation(x)
    route = gate._qwen4_gpu_routes[str(x.device)]
    bn, bk4, warps = tile
    with bank._cast_bank(x) as (weight, bias):
        geo = _geometry(weight, bank)
        if geo is None or bias is not None:
            raise RuntimeError("Fused W3A8 gate/up bank is incompatible")
        k, n, bits, _, rel, channel, cb = geo
        rel, fp8 = relative_scale_storage(rel)
        if bits != 3 or not fp8 or n % 2:
            raise RuntimeError("Fused gate/up requires packed W3A8 with FP8 relative scales")
        lut = decode_lut(bank, cb, x.device)
        h = n // 2
        out = torch.empty((ids.numel(), h), device=x.device, dtype=x.dtype)
        gate_kernel=_w3a8_gate_swiglu_reuse if reuse_pair_gate(ids) else _w3a8_gate_swiglu
        gate_kernel[(ids.numel(), triton.cdiv(h,bn))](
            xq.view(torch.int32), xs, weight._qdata, rel, channel, lut,
            route, ids, out, K=k, H=h, BN=bn, BK4=bk4, TOPK=ids.shape[-1], num_warps=warps,
            enable_fp_fusion=False)
    return out


def _is_silu(activation):
    return (activation is torch.nn.functional.silu
            or type(activation) is torch.nn.SiLU
            or (type(activation).__name__ == "SiLUActivation"
                and type(activation).__module__ == "transformers.activations"))


def _try_fused_gate(gate, x, ids, activation):
    """Fused gate/up+SiLU+multiply, with two independent real-token checks.

    Do not change the checkpoint, activation quantizer, or rounding contract.
    Benchmark complete stages, including native weight casting. Reject any
    candidate that changes the reference result on either warm-up token.
    """
    if (os.environ.get("QWEN4_FUSED_GATE", "auto").lower() in ("0","off","false")
            or triton is None or not x.is_cuda or len(gate.banks) != 1
            or not fused_rows(x.shape[0]) or ids.ndim != 2 or ids.shape[0] != x.shape[0]
            or not 1 <= ids.shape[-1] <= 16 or not _is_silu(activation)):
        return None
    bank = gate.banks[0]
    geometry = _geometry(getattr(bank,"weight",None),bank)
    if (geometry is None or geometry[2] != 3 or geometry[1] % 2
            or geometry[4].dtype != torch.float8_e4m3fn
            or bank.num_experts != len(gate.route)):
        return None
    key = (str(x.device),geometry[0],geometry[1],ids.shape[-1],
           str(x.dtype),str(geometry[5].dtype),bank.num_experts,tuning_policy(),ids.shape[0],reuse_pair_gate(ids))
    decision_attr="_qwen4_fused_gate_decision"+("_robust" if tuning_policy()=="robust" else "")+("_reuse" if reuse_pair_gate(ids) else "_pair" if ids.shape[0]==2 else "_block"+str(ids.shape[0]) if ids.shape[0]>2 else "")
    decision = getattr(gate,decision_attr,None)
    capture = torch.cuda.is_current_stream_capturing()
    from .kernel_errors import fatal_cuda_error
    if decision is not None and decision[0] == key:
        tile, checks = decision[1:]
        if tile is None:
            return None
        if checks >= 2:
            try:
                result=_gate_swiglu_launch(gate,x,ids,tile)
                if reuse_pair_gate(ids):
                    gate._qwen4_reuse_gate_dispatches=getattr(gate,"_qwen4_reuse_gate_dispatches",0)+1
                elif ids.shape[0]==2:
                    gate._qwen4_pair_gate_dispatches=getattr(gate,"_qwen4_pair_gate_dispatches",0)+1
                return result
            except Exception as exc:
                if fatal_cuda_error(exc) or capture:
                    raise
                setattr(gate,decision_attr,(key,None,0))
                LOG.warning("Qwen4 fused gate unavailable; using native projection: %s",exc)
                return None
        if capture:
            return None
        reference = _gate_swiglu_reference(gate,x,ids,activation)
        try:
            torch.testing.assert_close(_gate_swiglu_launch(gate,x,ids,tile),
                                       reference,rtol=0,atol=0)
            setattr(gate,decision_attr,(key,tile,checks+1))
        except Exception as exc:
            if fatal_cuda_error(exc):
                raise
            setattr(gate,decision_attr,(key,None,0))
            LOG.warning("Qwen4 fused gate second-token parity failed: %s",exc)
        return reference
    if capture:
        return None
    reference = _gate_swiglu_reference(gate,x,ids,activation)
    if key in _FUSED_GATE_TILES and _FUSED_GATE_TILES[key] is None:
        setattr(gate,decision_attr,(key,None,0))
        return reference
    tile = _FUSED_GATE_TILES.get(key)
    try:
        if tile is None:
            baseline_ms,candidates = _fused_stage_graph_tuning(
                gate,x,ids,activation=activation)
            if candidates:
                best = min(candidates,key=candidates.get)
                if candidates[best] < baseline_ms*.95:
                    tile=best
            if len(_FUSED_GATE_TILES)>=128:
                _FUSED_GATE_TILES.clear()
            _FUSED_GATE_TILES[key]=tile
            LOG.info("Qwen4 fused gate graph tuning: geometry=%s separate_kernel_ms=%.4f fused_kernel_ms=%s selected=%s",
                     key,baseline_ms,{str(t):round(v,4) for t,v in candidates.items()},tile)
        if tile is not None:
            torch.testing.assert_close(_gate_swiglu_launch(gate,x,ids,tile),
                                       reference,rtol=0,atol=0)
        setattr(gate,decision_attr,(key,tile,1 if tile is not None else 0))
    except Exception as exc:
        if fatal_cuda_error(exc):
            raise
        setattr(gate,decision_attr,(key,None,0))
        LOG.warning("Qwen4 fused gate validation failed: %s",exc)
    return reference


def grouped_decode(gate, down, x, ids, scores, activation):
    # Exact routing, native packed INT8 grid, no per-expert CPU transfer.
    plan = make_plan(ids, len(gate.route)) if use_grouped_gemm(x.shape[0]) else None
    experimental=_PAIR_EXPERT.get() if x.shape[0]==2 else "baseline"
    middle = _try_fused_gate(gate,x,ids,activation) if fused_rows(x.shape[0]) and plan is None and experimental!="tensorcore" else None
    if middle is None:
        middle = _gate_swiglu_reference(gate,x,ids,activation,plan)
    if fused_rows(x.shape[0]) and plan is None and experimental=="baseline":
        fused = _try_fused_down(down, middle, ids, scores, x.dtype)
        if fused is not None:
            return fused
    return _project_reduce(down, middle, ids, scores, x.dtype, plan)
