"""Opt-in real-weight DP4A layout comparison. No model or runtime policy changes."""
from pathlib import Path
from statistics import median
import json
import uuid

from .expert_tiles import LAYOUT, pack_rows, tile_shape, unpack_bank


def select_banks(manifest):
    """Largest eligible group for each projection and precision."""
    selected = {}
    for name, bank in sorted(manifest["expert_banks"].items()):
        for group in bank["groups"]:
            bits = {"w3a8": 3, "w4a8": 4}.get(group["precision"])
            if not bits or not any(p in name for p in ("gate_up_proj", "down_proj")):
                continue
            first = "gate_up_proj" in name
            key = (bits, first)
            count = len(group["expert_indices"])
            if count >= 8 and (key not in selected or count > selected[key][0]):
                selected[key] = (count, name, bank, group, bits, first)
    if not all((3, first) in selected for first in (True, False)):
        raise ValueError("Need converted Qwen4 W3A8 gate/up and down groups with >=8 experts")
    return list(selected.values())


def load_bank(reader, item, device):
    import numpy as np
    import torch
    from .grouped_experts import _host_decode_lut

    count, name, bank, group, bits, first = item
    _, n, k = bank["original_shape"]
    tiled_shape = tile_shape(count, n, k, bits)
    cfg = group["config"]
    if (cfg["group_size"], cfg["convrot_groupsize"], cfg["convrot"]) != (16, 256, True):
        raise ValueError("Unsupported expert quantization")
    def tensor(key, shape):
        t = reader.get_tensor(group["tensors"][key])
        if list(t.shape) != shape or not t.is_contiguous():
            raise ValueError(f"Unexpected {name} {key} geometry")
        return t
    layout = group.get("packed_layout")
    if layout not in (None, LAYOUT):
        raise ValueError("Unknown packed layout")
    raw = tensor("packed", tiled_shape if layout else [count,n,k*bits//8])
    if raw.dtype not in (torch.int8, torch.uint8):
        raise ValueError("Expected packed bytes")
    raw = raw.view(torch.uint8)
    if layout:
        tiles = raw
        rows = torch.from_numpy(unpack_bank(tiles.numpy(), bits))
    else:
        rows = raw
        tiles = torch.from_numpy(np.stack([pack_rows(row.numpy(), bits) for row in rows]))
    rel = tensor("weight_s_rel", [count,n,k//16])
    if rel.dtype != torch.float8_e4m3fn:
        raise ValueError("DP4A benchmark requires E4M3FN relative scales")
    channel = tensor("weight_s_channel", [count,n])
    cb = tensor("weight_codebook", [1 << bits]).float()
    lut = _host_decode_lut(tuple(cb.tolist()))
    return tuple(t.to(device) for t in (rows,tiles,rel.view(torch.uint8),channel,lut))


def measure(item, weights, width, device, check):
    import torch
    from .grouped_experts import _grouped_dp4a
    count, name, bank, group, bits, first = item
    _, n, k = bank["original_shape"]
    rows, tiles, rel, channel, lut = weights
    topk = 8
    assignments = width * topk
    gen = torch.Generator().manual_seed(4090 + width)
    route = torch.zeros((count,2), dtype=torch.int32)
    route[:,1] = torch.arange(count)
    route = route.to(device)
    # Rotate routes across the whole bank to reduce hot-cache bias.
    steps = max(8, (count + assignments - 1)//assignments)
    routes = torch.randperm(count, generator=gen, dtype=torch.int32)
    routes = routes.repeat(1 + steps*assignments//count)[:steps*assignments]
    routes = routes.view(steps, assignments).to(device).unbind()
    xrows = width if first else assignments
    x = torch.randint(-127,128,(xrows,k),dtype=torch.int8,generator=gen).view(torch.int32).to(device)
    xs = (0.001 + torch.rand(xrows,generator=gen)*0.03).to(device)
    choices = [(t, bn, bk, warps) for t in (False, True)
               for bn,bk,warps in ((8,64,4),(16,64,4),(8,32,2))]
    outputs = [torch.empty((assignments,n), device=device, dtype=torch.float32) for _ in choices]

    def launch(i, ids):
        tiled,bn,bk,warps = choices[i]
        _grouped_dp4a[(assignments, n//bn)](
            x, xs, tiles if tiled else rows, rel, channel, lut, route, ids, outputs[i],
            K=k, N=n, ROW_BYTES=k*bits//8, BITS=bits, GROUP=0, TOPK=topk,
            FIRST=first, BN=bn, BK4=bk, TILED=tiled, num_warps=warps)

    # Exercise every local expert. Never time a mismatching variant.
    for ids in routes:
        check()
        for i in range(len(choices)):
            outputs[i].fill_(float("nan"))
            launch(i, ids)
        if not torch.isfinite(outputs[0]).all().item() or not outputs[0].any().item():
            raise RuntimeError("Invalid baseline projection")
        for i in range(1,len(choices)):
            if not torch.equal(outputs[0],outputs[i]):
                raise RuntimeError(f"Projection mismatch: {name}, width={width}, {choices[i]}")

    times = [[] for _ in choices]
    stream = torch.cuda.current_stream(device)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for event in events:
        event.record(stream)
    stream.synchronize()
    for rnd in range(6):
        for j in range(len(choices)):
            check()
            i = (rnd+j) % len(choices)
            events[0].record(stream)
            for ids in routes:
                launch(i, ids)
            events[1].record(stream)
            events[1].synchronize()
            times[i].append(1000*events[0].elapsed_time(events[1])/steps)
    results = [dict(tiled=t, bn=bn, bk4=bk, warps=w, median_us=median(samples),
                    round_us=samples, launches_per_round=steps) for (t,bn,bk,w),samples in zip(choices,times)]
    best = [min((v for v in results if v["tiled"] == t),key=lambda v:v["median_us"])
            for t in (False, True)]
    return dict(bank=name, bits=bits, width=width, experts=count, n=n, k=k,
                source_layout=group.get("packed_layout","canonical"), parity=True,
                variants=results, best_native=best[0], best_tiled=best[1],
                speedup=best[0]["median_us"]/best[1]["median_us"])


class Qwen4TileBenchmark:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        from .loader_node import model_names
        names = model_names(folder_paths)
        names.sort(key=lambda s: ("w3a8-tiles" not in s.lower(), "w3a8" not in s.lower()))
        return {"required":{"clip_name":(names,)}}

    CATEGORY = "Native LLM API/Qwen4"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report_path",)
    OUTPUT_NODE = True
    DESCRIPTION = "Compare real W3/W4 DP4A projections with rotating synthetic routes. No generation or model unload."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, clip_name):
        import torch
        import folder_paths
        import comfy.model_management as mm
        from comfy.utils import ProgressBar
        from safetensors import safe_open
        from .bundle import read_manifest
        from .loader_node import checkpoint_path
        from .grouped_experts import triton
        device = torch.device(mm.get_torch_device())
        if device.type != "cuda" or triton is None:
            raise RuntimeError("Requires CUDA and Triton")
        path = checkpoint_path(folder_paths,clip_name)
        out = Path(folder_paths.get_output_directory()) / "qwen4_benchmarks"
        out.mkdir(exist_ok=True,parents=True)
        dst = out / f"tiles-{uuid.uuid4().hex[:12]}.json"
        report = dict(status="running", checkpoint=Path(path).name, gpu=torch.cuda.get_device_name(device),
                      torch=str(torch.__version__), triton=triton.__version__, topk=8,
                      metric="median CUDA event us per DP4A projection, synthetic routes, includes eager launch gaps", cases=[])
        def save():
            dst.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        try:
            with torch.cuda.device(device), torch.no_grad(), safe_open(str(path),framework="pt",device="cpu") as reader:
                manifest = read_manifest(reader)
                report["format"] = manifest["format"]
                items = select_banks(manifest)
                progress = ProgressBar(len(items)*3)
                for item in items:
                    mm.throw_exception_if_processing_interrupted()
                    weights = load_bank(reader,item,device)
                    for width in (1,2,5):
                        report["active"] = [item[1],width]
                        save()
                        result = measure(item,weights,width,device,mm.throw_exception_if_processing_interrupted)
                        report["cases"].append(result)
                        progress.update(1)
                    del weights
            report.pop("active",None)
            report["status"] = "passed"
        except Exception as exc:
            report.update(status="failed",error=str(exc))
            raise
        finally:
            save()
            print(f"[Qwen4] Tile benchmark: {dst}", flush=True)
        lines = [f"{c['bank']} W{c['bits']} rows={c['width']} tiled {c['speedup']:.3f}x"
                 for c in report["cases"]]
        return {"ui":{"text":[str(dst),*lines]},"result":(str(dst),)}
