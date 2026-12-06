"""GPU-routed grouped W3A8/W4A8/INT8 prefill and decode on canonical Comfy Kitchen banks.

Uses Kitchen's native activation ConvRot/INT8 quantizer and canonical packed
weights. No checkpoint changes and no dense expert expansion. Only compatible
CUDA banks are eligible; reference native expert_linear remains
the fallback. A per-bank numerical check is performed before first use.
"""
import logging
import torch

LOG = logging.getLogger("native_llm_api.qwen4.grouped")
try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:
    triton = None

def relative_scale_storage(scale):
    """Expose E4M3FN scale bytes without copying or widening the bank."""
    if scale.dtype == torch.float8_e4m3fn:
        return scale.view(torch.uint8), True
    if scale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported grouped relative scale dtype: {scale.dtype}")
    return scale, False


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
                    rel = _load_relative_scale(
                        SR + r[:, None] * (K // GROUP_SIZE) + c[None, :] // GROUP_SIZE,
                        mask, REL_FP8)
                    level = tl.load(CB + code).to(tl.float32)
                    qw = tl.clamp(libdevice.rint(level * rel), -127., 127.).to(tl.int32)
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
                        rel = _load_relative_scale(
                            SR + r[None, :] * (K // GROUP_SIZE) + c[:, None] // GROUP_SIZE,
                            mask, REL_FP8)
                        level = tl.load(CB + code).to(tl.float32)
                        qw = tl.clamp(libdevice.rint(level * rel), -127., 127.).to(tl.int8)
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


def _launch(xq, xs, weight, bank, route, ids, output, group, first, topk, plan=None):
    k, n, bits, group_size, rel, channel, cb = _geometry(weight, bank)
    if bits != 8:
        rel, rel_fp8 = relative_scale_storage(rel)
    else:
        rel_fp8 = False
    if plan is not None:
        order, offsets, starts, tile_expert = plan
        _grouped_gemm[(tile_expert.numel(), triton.cdiv(n, 32))](
            xq, xs, weight._qdata, rel, channel, cb,
            route, order, offsets, starts, tile_expert, output,
            K=k, N=n, ROW_BYTES=k * bits // 8, GROUP_SIZE=group_size,
            BITS=bits, REL_FP8=rel_fp8, GROUP=group, TOPK=topk, FIRST=first, E=route.shape[0],
            BM=16, BN=32, BK=64, num_warps=4)
        return
    _grouped_gemv[(ids.numel(), triton.cdiv(n, 4))](
        xq, xs, weight._qdata, rel, channel, cb,
        route, ids, output, K=k, N=n, ROW_BYTES=k * bits // 8,
        GROUP_SIZE=group_size, BITS=bits, REL_FP8=rel_fp8, GROUP=group, TOPK=topk,
        FIRST=first, BLOCK_N=4, BLOCK_K=256, num_warps=4)


def projection(packed, x, ids, first, plan=None):
    """Output one row per assignment, keeping expert IDs on the GPU."""
    from comfy_kitchen.backends.cuda import quantize_int8_convrot_staged
    topk = ids.shape[-1]
    ids = ids.contiguous()
    x = x.contiguous()
    xq, xs = quantize_int8_convrot_staged(x, 256)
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
            _launch(xq, xs, w, bank, route, ids, out, group, first, topk, plan)
    return out


def grouped_decode(gate, down, x, ids, scores, activation):
    # Exact routing, native packed INT8 grid, no per-expert CPU transfer.
    plan = make_plan(ids, len(gate.route)) if x.shape[0] > 8 else None
    gate_up = projection(gate, x, ids, True, plan)
    g, u = gate_up.chunk(2, dim=-1)
    values = projection(down, activation(g) * u, ids, False, plan)
    # Match ascending expert accumulation (BF16 contribution rounding).
    order = ids.argsort(dim=-1, stable=True)
    values = values.reshape(*ids.shape, -1)
    values = (values * scores.unsqueeze(-1)).to(x.dtype)
    values = values.gather(1, order.unsqueeze(-1).expand_as(values))
    out = torch.zeros_like(x)
    for j in range(ids.shape[-1]):
        out.add_(values[:, j])
    return out
