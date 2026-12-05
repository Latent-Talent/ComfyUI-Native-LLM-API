"""GPU-routed grouped W3A8/W4A8 decode on canonical Comfy Kitchen banks.

Uses Kitchen's native activation ConvRot/INT8 quantizer and canonical packed
weights. No checkpoint changes and no dense expert expansion. Only compatible
small-batch CUDA banks are eligible; reference native expert_linear remains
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

if triton is not None:
    @triton.jit
    def _grouped_gemv(X, XS, W, SR, SC, CB, ROUTE, IDS, OUT,
                      K: tl.constexpr, N: tl.constexpr, ROW_BYTES: tl.constexpr,
                      GROUP_SIZE: tl.constexpr, BITS: tl.constexpr,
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
                if BITS == 3:
                    lo = tl.load(W + base + c[None, :] // 4, mask, 0).to(tl.int32)
                    hi = tl.load(W + base + K // 4 + c[None, :] // 8, mask, 0).to(tl.int32)
                    code = ((lo >> (2 * (c[None, :] % 4))) & 3) | (((hi >> (c[None, :] % 8)) & 1) << 2)
                else:
                    byte = tl.load(W + base + c[None, :] // 2, mask, 0).to(tl.int32)
                    code = (byte >> (4 * (c[None, :] % 2))) & 15
                rel = tl.load(SR + r[:, None] * (K // GROUP_SIZE) + c[None, :] // GROUP_SIZE,
                              mask, 0).to(tl.float32)
                level = tl.load(CB + code).to(tl.float32)
                qw = tl.clamp(libdevice.rint(level * rel), -127., 127.).to(tl.int32)
                qx = tl.load(X + src * K + c, c < K, 0).to(tl.int32)
                acc += qw * qx[None, :]
            total = tl.sum(acc, 1).to(tl.float32)
            channel = tl.load(SC + r, rows < N, 0).to(tl.float32)
            scale = tl.load(XS + src).to(tl.float32)
            tl.store(OUT + a * N + rows, total * scale * channel, rows < N)


def _geometry(weight, bank):
    p = getattr(weight, "_params", None)
    q = getattr(weight, "_qdata", None)
    if p is None or q is None or getattr(bank, "_full_precision_mm", True):
        return None
    if getattr(bank, "quant_format", None) not in ("w3a8_int8", "w4a8_int8"):
        return None
    if getattr(p, "mma_packed", False) or getattr(p, "transposed", False) or getattr(p, "correction", None) is not None:
        return None
    k, n = bank.in_features, bank.out_features
    if q.ndim != 2 or q.shape[0] != bank.num_experts * n or not q.is_contiguous():
        return None
    bits = q.shape[1] * 8 // k
    cb, rel, channel = p.codebook, p.scale, p.s_channel
    if (bits not in (3, 4) or q.shape[1] * 8 != k * bits
            or p.group_size != 16 or p.convrot_groupsize != 256 or k % 256
            or cb is None or cb.numel() != 2 ** bits or channel is None
            or rel.shape != (q.shape[0], k // p.group_size)
            or channel.numel() != q.shape[0]
            or any(not t.is_contiguous() for t in (cb, rel, channel))
            or getattr(bank, "bias", None) is not None):
        return None
    return k, n, bits, p


def eligible(packed, x):
    return (triton is not None and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)
            and torch.version.hip is None and all(
                callable(getattr(b, "_cast_bank", None))
                and _geometry(b.weight, b) is not None
                and not getattr(b, "_qwen4_grouped_failed", False)
                and not getattr(b, "weight_function", ())
                and not getattr(b, "bias_function", ())
                for b in packed.banks))


def _launch(xq, xs, weight, bank, route, ids, output, group, first, topk):
    k, n, bits, p = _geometry(weight, bank)
    _grouped_gemv[(ids.numel(), triton.cdiv(n, 4))](
        xq, xs, weight._qdata, p.scale, p.s_channel, p.codebook,
        route, ids, output, K=k, N=n, ROW_BYTES=k * bits // 8,
        GROUP_SIZE=p.group_size, BITS=bits, GROUP=group, TOPK=topk,
        FIRST=first, BLOCK_N=4, BLOCK_K=256, num_warps=4)


def projection(packed, x, ids, first):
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
            if not getattr(bank, "_qwen4_grouped_checked", False):
                # Compare the actual device kernels once per bank. Never enable
                # this path silently if the installed Kitchen layout changed.
                probe = x[:1].contiguous()
                pq, ps = quantize_int8_convrot_staged(probe, 256)
                proute = torch.tensor([[group, 0]], device=x.device, dtype=torch.int32)
                pids = torch.zeros((1, 1), device=x.device, dtype=torch.long)
                actual = torch.empty((1, n), dtype=x.dtype, device=x.device)
                _launch(pq, ps, w, bank, proute, pids, actual, group, True, 1)
                expected = bank._expert_linear_impl(probe, w, b, 0)
                torch.testing.assert_close(actual, expected, rtol=0.035, atol=0.03)
                bank._qwen4_grouped_checked = True
            _launch(xq, xs, w, bank, route, ids, out, group, first, topk)
    return out


def grouped_decode(gate, down, x, ids, scores, activation):
    # Exact routing, native packed INT8 grid, no per-expert CPU transfer.
    gate_up = projection(gate, x, ids, True)
    g, u = gate_up.chunk(2, dim=-1)
    values = projection(down, activation(g) * u, ids, False)
    # Match ascending expert accumulation (BF16 contribution rounding).
    order = ids.argsort(dim=-1, stable=True)
    values = values.reshape(*ids.shape, -1)
    values = (values * scores.unsqueeze(-1)).to(x.dtype)
    values = values.gather(1, order.unsqueeze(-1).expand_as(values))
    out = torch.zeros_like(x)
    for j in range(ids.shape[-1]):
        out.add_(values[:, j])
    return out
