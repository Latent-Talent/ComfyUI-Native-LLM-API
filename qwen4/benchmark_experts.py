"""Benchmark real converted Qwen4 expert banks without loading the full model.

Run in the ComfyUI venv, from the extension directory:
    python -m qwen4.benchmark_experts /path/to/Qwen4.safetensors

This isolates GPU kernel/dispatch costs from PLE, attention, model loading
and AIMDO; the results are not end-to-end generation throughput.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--comfy-root",type=Path,default=Path.home()/"ComfyUI")
    parser.add_argument("--layer",type=int,default=0)
    parser.add_argument("--tokens",type=int,nargs="+",default=[1,2,128,512])
    parser.add_argument("--repeat",type=int,default=5)
    args = parser.parse_args()
    if args.repeat < 1 or any(n < 1 for n in args.tokens):
        parser.error("Token counts and repeat must be positive")
    sys.path.insert(0,str(args.comfy_root))
    # ComfyUI owns a separate CLI parser. Do not let it parse benchmark args.
    sys.argv[:] = sys.argv[:1]
    import torch
    import comfy.ops
    from safetensors import safe_open
    from transformers.activations import ACT2FN
    from .bundle import read_manifest, CONFIG_META
    from .runtime import WeightReader, RoutedExperts
    from .grouped_experts import grouped_decode, eligible
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    with safe_open(str(args.checkpoint),framework="pt",device="cpu") as reader:
        manifest = read_manifest(reader)
        cfg = json.loads(reader.metadata()[CONFIG_META])["text_config"]
        records = manifest["expert_banks"]
        base = next((n.removesuffix(".weight").removesuffix(".gate_up_proj") for n in records
                     if n.removesuffix(".weight").endswith(".gate_up_proj")
                     and f".layers.{args.layer}.mlp.experts." in n and not n.startswith("mtp.")),None)
        if base is None:
            raise ValueError(f"Expert bank for layer {args.layer} not found")
        ops = comfy.ops.mixed_precision_ops(compute_dtype=dtype)
        weights = WeightReader(reader,manifest,ops,dtype,bank_chunk=0)
        def load(name):
            rec = records.get(name) or records[name+".weight"]
            return weights.bank(name,tuple(rec["original_shape"]))
        gate = load(base+".gate_up_proj")
        down = load(base+".down_proj")
    # Only one layer of real packed weights, no large PLE tables.
    model = RoutedExperts(gate,down,ACT2FN[cfg.get("hidden_act","silu")],
                          int(cfg["num_experts"])).eval().to(device)
    k = gate.banks[0].in_features
    topk = int(cfg["num_experts_per_tok"])
    torch.manual_seed(42)
    print(json.dumps({"gpu":torch.cuda.get_device_name(device),"layer":args.layer,
                      "gate_in":k,"gate_out":gate.banks[0].out_features,
                      "down_in":down.banks[0].in_features,"down_out":down.banks[0].out_features,
                      "experts":model.num_experts,"topk":topk,
                      "formats":[b.quant_format for b in (*gate.banks,*down.banks)]}),flush=True)

    def timed(fn):
        # Wall timing includes Python overhead. CUDA event timing also includes
        # GPU idle gaps while the host enqueues operations on this stream.
        for _ in range(2):
            fn()
        torch.cuda.synchronize(device)
        begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        t0=perf_counter()
        begin.record()
        for _ in range(args.repeat):
            fn()
        end.record()
        end.synchronize()
        return {"wall_ms":(perf_counter()-t0)*1000/args.repeat,
                "cuda_stream_ms":begin.elapsed_time(end)/args.repeat}

    with torch.inference_mode(), comfy.ops.use_quantized_matmul(model,device):
        for n in args.tokens:
            x=torch.randn(n,k,device=device,dtype=dtype)
            router=torch.rand(n,model.num_experts,device=device)
            scores,ids=router.topk(topk,dim=-1)
            scores=(scores/scores.sum(dim=-1,keepdim=True)).to(dtype)
            staged=lambda: model.staged(x,ids,scores)
            grouped=lambda: grouped_decode(gate,down,x,ids,scores,model.act_fn)
            expected=staged()
            result={"tokens":n,"staged":timed(staged)}
            if eligible(gate,x) and eligible(down,x):
                try:
                    actual=grouped()
                    torch.testing.assert_close(actual,expected,rtol=.06,atol=.05)
                    result["grouped"]=timed(grouped)
                    result["speedup"]=result["staged"]["wall_ms"]/result["grouped"]["wall_ms"]
                    result["dp4a_banks"]=sum(bool(getattr(b,"_qwen4_dp4a_used",False))
                                             for b in (*gate.banks,*down.banks))
                except Exception as exc:
                    from .kernel_errors import fatal_cuda_error
                    if fatal_cuda_error(exc):
                        raise
                    result["grouped_error"]=str(exc)
            else:
                result["grouped_error"]="Incompatible installed bank layout or Triton"
            print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
