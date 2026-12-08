"""Isolated Qwen4 benchmark matrix. Parent is a ComfyUI output node.

Each allocator gets a fresh Python process and its own native ComfyUI runtime.
A fatal CUDA abort cannot kill the parent or erase completed measurements.
"""
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
import uuid

LOG = logging.getLogger("native_llm_api.qwen4.benchmark")
DEFAULT_PROMPT = ("Write a detailed technical explanation of how a computer "
                  "executes a program, from source code to CPU instructions. "
                  "Include concrete examples and continue with as much detail as possible.")

BASE = dict(vram_mode="dynamic", cache_mode="preallocated", expert_page_size=256,
            mtp_override="off", prefill_chunk_size=1024, profile_decode=False,
            expert_execution="auto", ple_convolution="auto", qsa_attention="sdpa",
            layer_prefetch=False, hyper_fusion=True, ple_batch_lookup=True,
            profile_prefill=False, host_embedding_mode="auto", decode_engine="graph",
            prefill_gemm="tuned", prefill_row_cache="normal", prefill_pipeline=True,
            prefill_shared_quant=True, prefill_deltanet="fla",
            decode_graph_group_size=4, decode_qsa_graph=True, decode_deltanet="fla")


def cases(suite):
    graph = ("graph", {})
    basic = [graph, ("allocations", dict(decode_engine="allocations", decode_qsa_graph=False)),
             ("eager", dict(decode_engine="eager", decode_qsa_graph=False))]
    if suite == "qsa_parity":
        return [("eager_reference", dict(decode_engine="eager", decode_qsa_graph=False)),
                ("graph_without_qsa", dict(decode_qsa_graph=False)),
                ("graph", {}),
                ("graph_small_groups", dict(decode_graph_group_size=1))]
    if suite == "graph_sweep":
        return [("graph" if size == 4 else f"graph_group_{size}",
                 dict(decode_graph_group_size=size)) for size in (1, 2, 3, 4)]
    if suite == "allocator":
        return basic
    return basic + [
        ("graph_small_groups", dict(decode_graph_group_size=1)),
        ("graph_without_qsa", dict(decode_qsa_graph=False)),
        ("graph_mtp_auto", dict(mtp_override="auto")),
        ("eager_paged", dict(decode_engine="eager", decode_qsa_graph=False, cache_mode="paged")),
        ("graph_prefill_baseline", dict(prefill_gemm="baseline", prefill_pipeline=False,
                                        prefill_shared_quant=False, prefill_deltanet="reference")),
    ]


def schedule(suite, repeats, seed):
    """Focused timing uses per-case warmups and shuffled measured rounds."""
    import random
    matrix = cases(suite)
    if suite == "graph_sweep":
        rng = random.Random(seed)
        order = matrix[:]
        rng.shuffle(order)
        for name, changes in order:
            yield name, changes, 0, "warmup"
        for repeat in range(1, repeats + 1):
            order = matrix[:]
            rng.shuffle(order)
            for name, changes in order:
                yield name, changes, repeat, "measured"
    else:
        for name, changes in matrix:
            for repeat in range(1, repeats + 1):
                yield name, changes, repeat, "diagnostic" if suite == "qsa_parity" else "measured"


def compare_logits(reference, candidate, expected_ids, actual_ids):
    """Only compare distributions conditioned on an identical generated prefix.

    Logit hook runs outside decode graphs. Never use diagnostic timings as
    throughput measurements. The eager reference still uses native weights.
    """
    import torch
    if not reference or not candidate:
        return {"status": "missing_logits"}
    steps = []
    for i, (a, b) in enumerate(zip(reference, candidate)):
        if i and (i > min(len(expected_ids), len(actual_ids))
                  or expected_ids[i-1] != actual_ids[i-1]):
            break
        if a.shape != b.shape or not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
            return {"status": "nonfinite_or_shape_mismatch", "step": i, "steps": steps}
        av, ai = torch.topk(a, 2)
        bv, bi = torch.topk(b, 2)
        diff = (a-b).abs()
        entry = dict(step=i, max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                     rmse=float(diff.square().mean().sqrt()),
                     reference_top_ids=ai.tolist(), candidate_top_ids=bi.tolist(),
                     reference_top_logits=av.tolist(), candidate_top_logits=bv.tolist(),
                     reference_margin=float(av[0]-av[1]),
                     candidate_margin=float(bv[0]-bv[1]),
                     same_argmax=int(a.argmax())==int(b.argmax()))
        steps.append(entry)
        if not entry["same_argmax"]:
            break
    return {"status": "ok", "common_prefix_steps": len(steps),
            "first_argmax_difference": next((x["step"] for x in steps if not x["same_argmax"]), None),
            "max_abs": max((x["max_abs"] for x in steps), default=None),
            "steps": steps}


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def revision(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def versions():
    result = {}
    for name in ("torch", "transformers", "comfy-kitchen", "comfy-aimdo", "triton", "fla-core"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def metrics(log):
    result = {}
    patterns = {
        "prefill_tokens_per_second": r"Qwen4 prefill: \d+ tokens in [\d.]+s \(([\d.]+) tokens/s\)",
        "steady_tokens_per_second": r"Qwen4 steady decode: \d+ tokens in [\d.]+s \(([\d.]+) tokens/s;",
        "decode_tokens_per_second": r"Qwen4 decode complete: \d+ tokens in [\d.]+s \(([\d.]+) tokens/s\)",
        "inference_seconds": r"inference total ([\d.]+)s",
    }
    for name, pattern in patterns.items():
        found = re.findall(pattern, log)
        if found:
            result[name] = float(found[-1])
    found = re.findall(r"PLE host ([\d.]+)ms/forward hits=(\d+) backing_reads=(\d+)", log)
    if found:
        latency, hits, reads = found[-1]
        hits, reads = int(hits), int(reads)
        result.update(ple_host_ms=float(latency), ple_hits=hits, ple_backing_reads=reads,
                      ple_hit_rate=hits / max(1, hits + reads))
    result["compiler_messages"] = [line for line in log.splitlines()
                                  if "compiler complete:" in line or "graph breaks:" in line
                                  or "kernel autotuning:" in line]
    return result


def summarize(workers):
    """Compare like-for-like settings and retain per-repeat data in the report."""
    from statistics import median
    groups = {}
    references = {}
    for entry in workers:
        for row in entry.get("result", {}).get("runs", []):
            if row.get("status") != "ok" or row.get("phase") in ("warmup", "diagnostic"):
                continue
            backend = entry["allocator"]
            key = (backend, row["context"], row["case"])
            groups.setdefault(key, []).append(row)
            if backend == "native" and row["case"] == "graph":
                references.setdefault(row["context"], row["token_ids"])
    summary = []
    for (backend, context, case), rows in groups.items():
        item = dict(allocator=backend, context=context, case=case,
                    completed_repeats=len(rows),
                    generated_tokens=[r["generated_tokens"] for r in rows])
        for metric in ("steady_tokens_per_second", "decode_tokens_per_second",
                       "prefill_tokens_per_second", "wall_tokens_per_second",
                       "wall_seconds", "ple_host_ms", "ple_hit_rate"):
            values = [r[metric] for r in rows if metric in r]
            if values:
                item["median_" + metric] = median(values)
        if context in references:
            item["matches_native_graph"] = [r["token_ids"] == references[context] for r in rows]
        summary.append(item)
    return summary


def summarize_parity(workers):
    rows = []
    for entry in workers:
        for row in entry.get("result", {}).get("runs", []):
            if row.get("phase") != "diagnostic" or row.get("status") != "ok":
                continue
            comparison = row.get("logit_comparison", {})
            difference = comparison.get("first_argmax_difference")
            steps = comparison.get("steps", [])
            rows.append(dict(allocator=entry["allocator"], context=row["context"],
                             case=row["case"], repeat=row["repeat"],
                             generated_tokens=row["generated_tokens"],
                             reference_case=row["reference_case"],
                             exact_match=row["exact_match_to_eager_reference"],
                             first_token_difference=row["first_token_difference"],
                             logit_status=comparison.get("status"),
                             common_prefix_steps=comparison.get("common_prefix_steps"),
                             max_abs_logit_difference=comparison.get("max_abs"),
                             first_argmax_difference=difference,
                             divergence=next((x for x in steps if x["step"]==difference),None)))
    return rows


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(self.format(record))


def worker(request_path, result_path):
    # No torch import before the allocator is selected in the parent environment.
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    root = Path(request["comfy_root"])
    repo = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(repo)]
    sys.argv = [str(root / "main.py"), "--disable-all-custom-nodes",
                "--cuda-malloc" if request["allocator"] == "cudaMallocAsync"
                else "--disable-cuda-malloc"]
    result = {"requested_allocator": request["allocator"], "runs": [], "status": "starting"}
    atomic_json(result_path, result)
    try:
        # ComfyUI's import initializes model management and AIMDO without starting
        # the web server. Use its real loader and generation interfaces below.
        # Avoid multi-gigabyte core dumps on a fatal CUDA abort.
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except (ImportError, OSError, ValueError):
            pass
        import main  # noqa: F401
        import torch
        from qwen4.runtime import build_clip
        from qwen4.loader_settings import validate_settings, split_execution_settings
        import comfy.model_management as mm
        import comfy.utils

        device = mm.text_encoder_device()
        if device.type != "cuda":
            raise RuntimeError("Benchmark requires a CUDA text encoder device")
        result.update(allocator=torch.cuda.get_allocator_backend(),
                      torch_cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
                      versions=versions(), status="loading")
        atomic_json(result_path, result)
        if result["allocator"] != request["allocator"]:
            raise RuntimeError("Requested allocator differs from actual allocator")
        structural, execution = split_execution_settings(validate_settings(**BASE))
        start = time.perf_counter()
        clip = build_clip(request["checkpoint"], {
            "ckpt_paths": [request["checkpoint"]],
            "embedding_directory": request["embeddings"],
            "model_options": {"qwen4_settings": structural}})
        result["clip_load_seconds"] = time.perf_counter() - start
        if not clip.patcher.is_dynamic():
            raise RuntimeError("Benchmark requires native dynamic VRAM")
        prompts = {"short": request["prompt"]}
        if request["suite"] in ("extended", "graph_sweep", "qsa_parity"):
            # Same deterministic context across cases and allocators.
            prompts["long"] = "\n".join(
                f"Reference paragraph {i}: CPU registers, memory, instructions and scheduling."
                for i in range(128)) + "\n" + request["prompt"]
        reference = {}
        reference_logits = {}
        focused = request["suite"] in ("qsa_parity", "graph_sweep")
        diagnostic = request["suite"] == "qsa_parity"
        if focused:
            # Avoid an automatic profiler trace contaminating measured rounds.
            os.environ["QWEN4_AUTO_DECODE_TRACE"] = "off"
        result["diagnostic_only"] = diagnostic
        result["effective_max_new_tokens"] = min(128, request["max_new_tokens"]) if diagnostic else request["max_new_tokens"]
        result["planned_runs"] = len(prompts) * len(list(schedule(request["suite"], request["repeats"], request["seed"])))
        logger = logging.getLogger()
        result["status"] = "running"
        atomic_json(result_path, result)
        for context, prompt in prompts.items():
            tokens = clip.tokenize(prompt, thinking=False)
            from qwen4.runtime import token_ids
            prompt_ids = token_ids(tokens)
            for name, changes, repeat, phase in schedule(request["suite"], request["repeats"], request["seed"]):
                settings = validate_settings(**{**BASE, **changes})
                _, execution = split_execution_settings(settings)
                clip._qwen4_execution_options = execution
                row = dict(case=name, context=context, repeat=repeat, phase=phase,
                           settings=settings, prompt_tokens=len(prompt_ids),
                           prompt_sha256=hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest(),
                           status="running")
                result["runs"].append(row)
                atomic_json(result_path, result)
                LOG.info("Qwen4 benchmark %s %s %s repeat=%d (%d/%d)", request["allocator"],
                         context, name, repeat, len(result["runs"]), result["planned_runs"])
                handler = Capture()
                logger.addHandler(handler)
                trace = []
                hook = None
                try:
                    if diagnostic:
                        def collect(_module, _args, output):
                            trace.append(output.detach().float().cpu().reshape(-1))
                        hook = clip.cond_stage_model.lm_head.register_forward_hook(collect)
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    free_before, total = torch.cuda.mem_get_info(device)
                    began = time.perf_counter()
                    ids = clip.generate(tokens, do_sample=False, seed=request["seed"],
                                        max_length=result["effective_max_new_tokens"], mtp=settings["mtp_override"])
                    torch.cuda.synchronize(device)
                    elapsed = time.perf_counter() - began
                    if hook is not None:
                        hook.remove()
                        hook = None
                    ids = [int(i) for i in ids]
                    free_after, _ = torch.cuda.mem_get_info(device)
                    if phase != "warmup" and context not in reference:
                        reference[context] = ids
                    expected = reference.get(context, ids)
                    first_diff = next((i for i, (a,b) in enumerate(zip(ids, expected)) if a != b),
                                      min(len(ids), len(expected)) if len(ids) != len(expected) else None)
                    row.update(status="ok", generated_tokens=len(ids), wall_seconds=elapsed,
                               wall_tokens_per_second=len(ids)/max(elapsed, 1e-9),
                               token_ids=ids, exact_match_to_first_graph=ids==expected,
                               first_token_difference=first_diff,
                               gpu_total_bytes=total, gpu_free_before_bytes=free_before,
                               gpu_free_after_bytes=free_after,
                               torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                               torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
                    if diagnostic:
                        if context not in reference_logits:
                            if name != "eager_reference":
                                raise RuntimeError("Missing eager logit reference")
                            reference_logits[context] = trace
                        row["reference_case"] = "eager_reference"
                        row["exact_match_to_eager_reference"] = ids == expected
                        row.pop("exact_match_to_first_graph", None)
                        row["logit_comparison"] = compare_logits(reference_logits[context], trace, expected, ids)
                    elif request["suite"] == "graph_sweep":
                        row["exact_match_to_first_measured_case"] = ids == expected
                        row.pop("exact_match_to_first_graph", None)
                except Exception:
                    row.update(status="error", error=traceback.format_exc())
                    result["status"] = "error"
                    raise
                finally:
                    if hook is not None:
                        hook.remove()
                    logger.removeHandler(handler)
                    row["log"] = "\n".join(handler.lines)
                    row.update(metrics(row["log"]))
                    atomic_json(result_path, result)
            reference_logits.pop(context, None)
        result["status"] = "completed"
        atomic_json(result_path, result)
    except BaseException:
        result.update(status="error", error=traceback.format_exc())
        atomic_json(result_path, result)
        raise


class Qwen4Benchmark:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        from .loader_node import model_names
        return {"required": {
            "clip_name": (model_names(folder_paths),),
            "suite": (["allocator", "extended", "qsa_parity", "graph_sweep"], {"default": "allocator"}),
            "allocators": (["both", "native", "cudaMallocAsync"], {"default": "both"}),
            "prompt": ("STRING", {"multiline": True, "default": DEFAULT_PROMPT}),
            "max_new_tokens": ("INT", {"default": 512, "min": 32, "max": 2048}),
            "repeats": ("INT", {"default": 2, "min": 1, "max": 5}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
            "timeout_minutes_per_allocator": ("INT", {"default": 60, "min": 5, "max": 240}),
        }}

    CATEGORY = "Native LLM API/Qwen4"
    FUNCTION = "benchmark"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("report_path", "report_json")
    OUTPUT_NODE = True
    DESCRIPTION = ("Loads Qwen4 in isolated native ComfyUI workers, compares allocator and "
                   "execution settings, and saves an incremental JSON report. Unloads resident "
                   "models before starting. Run this node by itself; do not queue other GPU work.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def benchmark(self, clip_name, suite, allocators, prompt, max_new_tokens, repeats,
                  seed, timeout_minutes_per_allocator):
        import gc
        import folder_paths
        import comfy.model_management as mm
        import comfy.utils
        import torch
        from .loader_node import checkpoint_path

        root = Path(folder_paths.__file__).resolve().parent
        repo = Path(__file__).resolve().parents[1]
        if not (root / "main.py").is_file():
            raise RuntimeError("Could not locate ComfyUI main.py")
        checkpoint = Path(checkpoint_path(folder_paths, clip_name)).resolve()
        st = checkpoint.stat()
        out = Path(folder_paths.get_output_directory()) / "qwen4_benchmarks" / uuid.uuid4().hex[:12]
        out.mkdir(parents=True, exist_ok=False)
        report_path = out / "report.json"
        choices = ["native", "cudaMallocAsync"] if allocators == "both" else [allocators]
        report = dict(schema_version=1, suite=suite, model=clip_name,
                      model_bytes=st.st_size, model_mtime_ns=st.st_mtime_ns,
                      comfy_revision=revision(root), native_llm_revision=revision(repo),
                      versions=versions(), max_new_tokens=max_new_tokens, repeats=repeats,
                      seed=seed, greedy=True, requested_allocators=choices,
                      parent_allocator=torch.cuda.get_allocator_backend(),
                      status="running", workers=[])
        atomic_json(report_path, report)
        LOG.info("Qwen4 benchmark report: %s", report_path)
        try:
            # Explicitly free resident model memory before starting another process.
            mm.unload_all_models()
            gc.collect()
            mm.soft_empty_cache()
            progress = comfy.utils.ProgressBar(len(choices))
            for index, backend in enumerate(choices):
                mm.throw_exception_if_processing_interrupted()
                request_path = out / (backend + ".request.json")
                result_path = out / (backend + ".json")
                log_path = out / (backend + ".log")
                request = dict(comfy_root=str(root), allocator=backend, checkpoint=str(checkpoint),
                               embeddings=folder_paths.get_folder_paths("embeddings"), suite=suite,
                               prompt=prompt, max_new_tokens=max_new_tokens, repeats=repeats, seed=seed)
                atomic_json(request_path, request)
                env = os.environ.copy()
                env["PYTORCH_ALLOC_CONF"] = "backend:" + backend
                env["PYTORCH_CUDA_ALLOC_CONF"] = "backend:" + backend
                env["PYTHONUNBUFFERED"] = "1"
                env["PYTHONFAULTHANDLER"] = "1"
                entry = dict(allocator=backend, status="running")
                report["workers"].append(entry)
                atomic_json(report_path, report)
                timed_out = False
                started = time.monotonic()
                seen_mtime = None
                seen_progress = None
                proc = None
                try:
                    with log_path.open("w", encoding="utf-8") as log:
                        proc = subprocess.Popen(
                            [sys.executable, str(Path(__file__).resolve()), "--worker",
                             str(request_path), str(result_path)], cwd=root, env=env,
                            stdout=log, stderr=subprocess.STDOUT)
                        while proc.poll() is None:
                            mm.throw_exception_if_processing_interrupted()
                            if result_path.exists():
                                stamp = result_path.stat().st_mtime_ns
                                if stamp != seen_mtime:
                                    seen_mtime = stamp
                                    current = json.loads(result_path.read_text(encoding="utf-8"))
                                    entry["result"] = current
                                    runs = current.get("runs", [])
                                    complete = sum(r["status"] in ("ok", "error") for r in runs)
                                    planned = current.get("planned_runs")
                                    state = (complete, planned, current.get("status"))
                                    if state != seen_progress:
                                        seen_progress = state
                                        LOG.info("Qwen4 benchmark allocator=%s completed=%d/%s stage=%s",
                                                 backend, complete, planned or "?", state[2])
                                    atomic_json(report_path, report)
                            if time.monotonic() - started > timeout_minutes_per_allocator * 60:
                                timed_out = True
                                break
                            time.sleep(0.25)
                finally:
                    if proc is not None and proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                    entry.update(return_code=proc.returncode if proc else None,
                                 worker_seconds=time.monotonic()-started,
                                 status="timeout" if timed_out else "ok" if proc and proc.returncode==0 else "failed")
                    if result_path.exists():
                        entry["result"] = json.loads(result_path.read_text(encoding="utf-8"))
                    if log_path.exists():
                        # Preserve crash diagnostics without reading an unbounded log.
                        with log_path.open("rb") as f:
                            f.seek(max(0, log_path.stat().st_size - 65536))
                            entry["log_tail"] = f.read().decode("utf-8", errors="replace")
                    report["summary"] = summarize(report["workers"])
                    if suite == "qsa_parity":
                        report["parity_summary"] = summarize_parity(report["workers"])
                    atomic_json(report_path, report)
                LOG.info("Qwen4 benchmark allocator=%s status=%s", backend, entry["status"])
                progress.update_absolute(index + 1)
            report["status"] = ("completed" if all(w["status"] == "ok" for w in report["workers"])
                                else "completed_with_errors")
        except BaseException:
            report.update(status="interrupted_or_error", error=traceback.format_exc())
            raise
        finally:
            atomic_json(report_path, report)
        return {"ui": {"text": [str(report_path)]},
                "result": (str(report_path), json.dumps(report, indent=2, ensure_ascii=False))}


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("Run from Qwen4 Benchmark node")
    worker(sys.argv[2], sys.argv[3])
