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


PRECISION_SUITES=("qsa_parity","qsa_precision","qsa_isolation","qsa_cache_validation")
GRAPH_MTP_SUITES=("mtp_graph_recurrent","mtp_graph_static","mtp_graph_indexed","mtp_graph_full","mtp_graph_fused")
MTP_NEXT_SUITES=("mtp_prefill","mtp_pair_kernel","mtp_direct","mtp_combined")
MTP_WEIGHT_SUITES=("mtp_weight_reuse","mtp_dense_pair","mtp_batch_head","mtp_next_combined")
MTP_DIAGNOSTIC_SUITES=("mtp_repro","mtp_tuning","mtp_capture_control","mtp_capture_guard","mtp_hotpath")
CLOCK_SUITES=("clock_graph","clock_mtp","clock_guarded")
BLOCK_SUITES=("speed_block4","speed_block8","speed_block16","speed_block32","speed_lookup16","speed_lookup32")
SPEED_SUITES=("speed_pair","speed_pair_async",*BLOCK_SUITES)
PAIR_FAST_SUITES=("fast_pair_control","fast_pair_span","fast_pair_draft","fast_pair_deferred","fast_pair_combined",
                  "fast_pair_reuse_down","fast_pair_tensorcore","fast_pair_rollback","fast_pair_ple","fast_pair_cycle")
PAIR_CONFIRM_SUITES=("confirm_pair_control","confirm_pair_ple","confirm_pair_deferred","confirm_pair_ple_span","confirm_pair_ple_deferred","confirm_pair_ple_deferred_span","confirm_pair_hot","confirm_pair_legacy")
PAIR_CONFIRM_LONG=("confirm_pair_control","confirm_pair_ple_deferred","confirm_pair_ple_deferred_span")
ENCODER_SPEED_SUITES=("encoder_control","encoder_mapped","encoder_lazy","encoder_bundle","encoder_bundle_lazy","encoder_bundle_mapped")
PERFORMANCE_SUITES=("graph_sweep","decode_optimization","qsa_speed","projection_ablation","mtp_baseline","context_scaling","mtp_pair_optimization",*GRAPH_MTP_SUITES,*MTP_NEXT_SUITES,*MTP_WEIGHT_SUITES,*MTP_DIAGNOSTIC_SUITES,*CLOCK_SUITES,*SPEED_SUITES,*PAIR_FAST_SUITES,*PAIR_CONFIRM_SUITES,*ENCODER_SPEED_SUITES)
AUTO_SUITES=ENCODER_SPEED_SUITES
LOADED_BENCHMARK_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
COLD_SUITES=("decode_optimization","projection_ablation","mtp_prefill")


def syntax_preflight(root):
    """Compile source without importing CUDA or writing bytecode files."""
    failures=[]
    sources=sorted(Path(root).rglob("*.py"))
    for path in sources:
        try:
            compile(path.read_bytes(),str(path),"exec")
        except (SyntaxError,ValueError,OSError) as exc:
            failures.append(str(exc))
    if failures:
        raise RuntimeError("Qwen4 source syntax preflight failed:\n"+"\n".join(failures))
    return len(sources)


def benchmark_plan(suite,allocators,max_new_tokens,repeats,timeout):
    """One-click current development matrix; old manual suites remain available.

    The async allocator already passed the full allocator matrix. Separate
    processes for each suite isolate failures and keep timing caches local.
    """
    if suite=="auto":
        return [dict(suite=name,allocator="native",max_new_tokens=256,
                     repeats=2,timeout_minutes=12)
                for name in AUTO_SUITES]
    backends=("native","cudaMallocAsync") if allocators=="both" else (allocators,)
    return [dict(suite=suite,allocator=backend,max_new_tokens=max_new_tokens,
                 repeats=repeats,timeout_minutes=timeout) for backend in backends]


def planned_runs(job,seed):
    contexts=3 if job["suite"] in ("context_scaling","mtp_next_combined","mtp_repro",*CLOCK_SUITES,*SPEED_SUITES,*PAIR_CONFIRM_LONG) else 2 if job["suite"] in ("extended",*PRECISION_SUITES,*PERFORMANCE_SUITES) else 1
    return contexts*len(list(schedule(job["suite"],job["repeats"],seed)))


def cases(suite):
    graph = ("graph", {})
    # The focused graph sweep provisionally favored group size 3.
    group=dict(decode_graph_group_size=3)
    if suite=="qsa_cache_validation":
        common=dict(decode_shared_quant="native",decode_direct=False,**group)
        return [("eager_reference",dict(decode_engine="eager",decode_qsa_graph=False,**common)),
                ("graph_without_qsa",dict(decode_qsa_graph=False,**common)),
                ("static_uncompiled",dict(decode_qsa_precision="static_uncompiled",**common))]
    if suite in ENCODER_SPEED_SUITES:
        common=dict(decode_fast_sampling=True,decode_fast_ple=True,
                    decode_graph_group_size=4,kernel_tuning="robust",
                    mtp_override="2_graph_ple_deferred")
        variants={
            "encoder_control":{},
            "encoder_mapped":{"host_embedding_mode":"mapped"},
            "encoder_lazy":{"host_embedding_mode":"lazy"},
            "encoder_bundle":{"mtp_override":"2_graph_ple_deferred_bundle"},
            "encoder_bundle_lazy":{"mtp_override":"2_graph_ple_deferred_bundle","host_embedding_mode":"lazy"},
            "encoder_bundle_mapped":{"mtp_override":"2_graph_ple_deferred_bundle","host_embedding_mode":"mapped"}}
        return [("pair" if suite=="encoder_control" else suite,{**common,**variants[suite]})]
    if suite in PAIR_CONFIRM_SUITES:
        common=dict(decode_fast_sampling=True,decode_fast_ple=True,
                    decode_graph_group_size=4,kernel_tuning="robust",
                    mtp_override="2_graph_guarded_next")
        variants={
            "confirm_pair_control":{},
            "confirm_pair_ple":{"mtp_override":"2_graph_ple_stage"},
            "confirm_pair_deferred":{"mtp_override":"2_graph_draft_deferred"},
            "confirm_pair_ple_span":{"mtp_override":"2_graph_ple_stage","decode_graph_group_size":16},
            "confirm_pair_ple_deferred":{"mtp_override":"2_graph_ple_deferred"},
            "confirm_pair_ple_deferred_span":{"mtp_override":"2_graph_ple_deferred","decode_graph_group_size":16},
            "confirm_pair_hot":{"mtp_override":"2_graph_ple_deferred_hot"},
            "confirm_pair_legacy":{"mtp_override":"2_graph_ple_deferred","kernel_tuning":"legacy"}}
        return [("pair" if suite=="confirm_pair_control" else suite,{**common,**variants[suite]})]
    if suite in PAIR_FAST_SUITES:
        fast=dict(decode_fast_sampling=True,decode_fast_ple=True,
                  decode_graph_group_size=4,kernel_tuning="robust",
                  mtp_override="2_graph_guarded_next")
        settings={
            "fast_pair_control":{},
            "fast_pair_span":{"decode_graph_group_size":16},
            "fast_pair_draft":{"mtp_override":"2_graph_draft_full"},
            "fast_pair_deferred":{"mtp_override":"2_graph_draft_deferred"},
            "fast_pair_combined":{"mtp_override":"2_graph_draft_deferred","decode_graph_group_size":16},
            "fast_pair_reuse_down":{"mtp_override":"2_graph_reuse_down"},
            "fast_pair_tensorcore":{"mtp_override":"2_graph_tensorcore"},
            "fast_pair_rollback":{"mtp_override":"2_graph_rollback"},
            "fast_pair_ple":{"mtp_override":"2_graph_ple_stage"},
            "fast_pair_cycle":{"mtp_override":"2_graph_cycle_combined"}}
        return [("pair" if suite=="fast_pair_control" else suite,{**fast,**settings[suite]})]
    if suite in SPEED_SUITES:
        fast=dict(decode_fast_sampling=True,decode_fast_ple=True,decode_graph_group_size=4)
        pair={**fast,"mtp_override":"2_graph_guarded_next"}
        if suite=="speed_pair":
            return [("pair",pair),
                    ("pair_robust",{**pair,"kernel_tuning":"robust"}),
                    ("pair_hot_robust",{**pair,"mtp_override":"2_graph_hotpath_next","kernel_tuning":"robust"})]
        if suite=="speed_pair_async":
            return [("pair",pair)]
        mode=suite.removeprefix("speed_")
        return [(mode,{**fast,"mtp_override":mode,"kernel_tuning":"robust"})]
    if suite in CLOCK_SUITES:
        fast=dict(decode_fast_sampling=True,decode_fast_ple=True,**group)
        if suite=="clock_graph":
            return [("graph",fast)]
        if suite=="clock_mtp":
            return [("mtp_next_large_graphs",{**fast,"mtp_override":"2_graph_next","decode_graph_group_size":4})]
        return [("mtp_guarded_next",{**fast,"mtp_override":"2_graph_guarded_next","decode_graph_group_size":4})]
    if suite in MTP_DIAGNOSTIC_SUITES:
        fast=dict(decode_fast_sampling=True,decode_fast_ple=True,**group)
        def mtp(mode,**extra):
            return {**fast,"mtp_override":mode,**extra}
        control=("mtp_fused_direct",mtp("2_graph_fused_direct"))
        guarded=("mtp_guarded",mtp("2_graph_guarded"))
        if suite=="mtp_repro":
            return [("graph",fast),control,
                    ("mtp_previous_combined",mtp("2_graph_combined",decode_graph_group_size=4)),
                    ("mtp_next_large_graphs",mtp("2_graph_next",decode_graph_group_size=4))]
        if suite=="mtp_tuning":
            return [("graph",fast),("graph_robust",{**fast,"kernel_tuning":"robust"}),
                    control,("mtp_robust",mtp("2_graph_fused_direct",kernel_tuning="robust"))]
        if suite=="mtp_capture_control":
            return [control]
        if suite=="mtp_capture_guard":
            return [guarded]
        return [guarded,("mtp_hotpath",mtp("2_graph_hotpath")),
                ("mtp_guarded_next",mtp("2_graph_guarded_next",decode_graph_group_size=4)),
                ("mtp_hotpath_next",mtp("2_graph_hotpath_next",decode_graph_group_size=4))]
    if suite in MTP_WEIGHT_SUITES:
        fast=dict(decode_fast_sampling=True,decode_fast_ple=True,**group)
        def mtp(mode,**extra):
            return {**fast,"mtp_override":mode,**extra}
        control=("mtp_fused_direct",mtp("2_graph_fused_direct"))
        if suite=="mtp_weight_reuse":
            return [control,("mtp_weight_reuse",mtp("2_graph_reuse"))]
        if suite=="mtp_dense_pair":
            return [control,("mtp_dense_pair",mtp("2_graph_dense"))]
        if suite=="mtp_batch_head":
            return [control,("mtp_batch_head",mtp("2_graph_head"))]
        return [("graph",fast),control,
                ("mtp_previous_combined",mtp("2_graph_combined",decode_graph_group_size=4)),
                ("mtp_next",mtp("2_graph_next")),
                ("mtp_next_large_graphs",mtp("2_graph_next",decode_graph_group_size=4))]
    if suite in MTP_NEXT_SUITES:
        fast=dict(decode_fast_sampling=True,decode_fast_ple=True,**group)
        def mtp(mode,**extra):
            return {**fast,"mtp_override":mode,**extra}
        if suite=="mtp_prefill":
            return [("graph",fast),
                    ("graph_512",{**fast,"prefill_chunk_size":512}),
                    ("mtp_previous",mtp("2_graph_full")),
                    ("mtp_prefill",mtp("2_graph_prefill"))]
        baseline=("mtp_prefill",mtp("2_graph_prefill"))
        if suite=="mtp_pair_kernel":
            return [baseline,("mtp_pair_kernel",mtp("2_graph_pair_kernel"))]
        if suite=="mtp_direct":
            return [baseline,("mtp_direct",mtp("2_graph_direct"))]
        return [("graph",fast),baseline,
                ("mtp_combined",mtp("2_graph_combined")),
                ("mtp_combined_large_graphs",mtp("2_graph_combined",decode_graph_group_size=4))]
    if suite in GRAPH_MTP_SUITES:
        fast=dict(decode_fast_sampling=True,decode_fast_ple=True,**group)
        mode="2_graph_"+suite.removeprefix("mtp_graph_")
        precision="static_upstream" if suite=="mtp_graph_static" else "legacy"
        matrix=[("graph",fast),("speculative_graph",dict(mtp_override=mode,decode_qsa_precision=precision,**fast))]
        if suite=="mtp_graph_recurrent":
            matrix.insert(1,("mtp_pair_fla",dict(mtp_override="2_fla",**fast)))
        return matrix
    if suite=="mtp_pair_optimization":
        fast=dict(decode_fast_sampling=True,decode_fast_ple=True,**group)
        return [("graph",fast),
                ("eager_reference",dict(decode_engine="eager",decode_qsa_graph=False,**fast)),
                ("mtp_legacy",dict(mtp_override="2",**fast)),
                ("mtp_pair_fla",dict(mtp_override="2_fla",**fast)),
                ("mtp_pair_gemm",dict(mtp_override="2_gemm",**fast)),
                ("mtp_pair_combined",dict(mtp_override="2_fla_gemm",**fast)),
                ("mtp_auto",dict(mtp_override="auto",**fast))]
    if suite=="mtp_baseline":
        fast=dict(decode_fast_sampling=True,decode_fast_ple=True,**group)
        return [("graph",fast),
                ("eager_reference",dict(decode_engine="eager",decode_qsa_graph=False,**fast)),
                ("mtp_forced",dict(mtp_override="2",**fast)),
                ("mtp_auto",dict(mtp_override="auto",**fast)),
                ("mtp_profile",dict(mtp_override="2",**fast))]
    if suite=="context_scaling":
        fast=dict(decode_fast_sampling=True,decode_fast_ple=True,**group)
        return [("graph",fast),("graph_without_qsa",dict(decode_qsa_graph=False,**fast))]
    if suite=="qsa_isolation":
        common=dict(decode_shared_quant="native",**group)
        return [("eager_reference",dict(decode_engine="eager",decode_qsa_graph=False,**common)),
                ("graph_without_qsa",dict(decode_qsa_graph=False,**common)),
                ("static_uncompiled",dict(decode_qsa_precision="static_uncompiled",**common)),
                ("static_graph_no_direct",dict(decode_qsa_precision="static_upstream",decode_direct=False,**common)),
                ("static_graph_direct",dict(decode_qsa_precision="static_upstream",**common)),
                ("graph",common)]
    if suite=="projection_ablation":
        fast=dict(decode_fast_sampling=True,decode_fast_ple=True,**group)
        return [("graph",dict(group)),
                ("native_projection",dict(decode_shared_quant="native",**group)),
                ("shared_projection",dict(decode_shared_quant="shared",**group)),
                ("fast_auto_projection",fast),
                ("fast_native_projection",dict(decode_shared_quant="native",**fast)),
                ("fast_shared_projection",dict(decode_shared_quant="shared",**fast))]
    if suite=="qsa_precision":
        return [("eager_reference", dict(decode_engine="eager",decode_qsa_graph=False,**group)),
                ("graph_without_qsa", dict(decode_qsa_graph=False,**group)),
                ("graph", dict(group)),
                ("qsa_compensated", dict(decode_qsa_precision="compensated",**group)),
                ("qsa_fp32", dict(decode_qsa_precision="fp32",**group)),
                ("qsa_static_sdpa", dict(decode_qsa_precision="static_sdpa",**group)),
                ("qsa_static_upstream", dict(decode_qsa_precision="static_upstream",**group))]
    if suite=="qsa_speed":
        return [("graph",dict(group)),
                ("qsa_compensated",dict(decode_qsa_precision="compensated",**group)),
                ("qsa_fp32",dict(decode_qsa_precision="fp32",**group)),
                ("qsa_static_sdpa",dict(decode_qsa_precision="static_sdpa",**group))]
    if suite=="decode_optimization":
        combined=dict(kernel_tuning="robust",decode_fast_sampling=True,decode_fast_ple=True,**group)
        return [("graph",dict(group)),
                ("robust_tuning",dict(kernel_tuning="robust",**group)),
                ("fast_sampling",dict(decode_fast_sampling=True,**group)),
                ("fast_ple",dict(decode_fast_ple=True,**group)),
                ("combined",combined),
                ("qsa_compensated",dict(decode_qsa_precision="compensated",**group)),
                ("combined_compensated",dict(decode_qsa_precision="compensated",**combined))]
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
    if suite in PERFORMANCE_SUITES:
        rng = random.Random(seed)
        order = matrix[:]
        rng.shuffle(order)
        for name, changes in order:
            yield name, changes, 0, "warmup"
        for repeat in range(1, repeats + 1):
            order = matrix[:]
            rng.shuffle(order)
            for name, changes in order:
                if suite in COLD_SUITES:
                    yield name, changes, repeat, "cold"
                yield name, changes, repeat, "measured"
    else:
        for name, changes in matrix:
            for repeat in range(1, repeats + 1):
                yield name, changes, repeat, "diagnostic" if suite in PRECISION_SUITES else "measured"


def compare_logits(reference, candidate, expected_ids, actual_ids, teacher_forced=False):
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
        if not entry["same_argmax"] and not teacher_forced:
            break
    return {"status": "ok", "teacher_forced":teacher_forced, "common_prefix_steps": len(steps),
            "first_argmax_difference": next((x["step"] for x in steps if not x["same_argmax"]), None),
            "max_abs": max((x["max_abs"] for x in steps), default=None),
            "steps": steps}


def reference_sampling_ids(ids, trace, limit, stop_ids):
    """Preserve the same cache capacity and terminal EOS in forced runs."""
    ids=list(ids)
    if len(ids)<limit:
        if len(trace)!=len(ids)+1:
            raise RuntimeError("Missing reference EOS logit for teacher forcing")
        eos=int(trace[-1].argmax())
        if eos not in stop_ids:
            raise RuntimeError("Reference ended without a known stop token")
        ids.append(eos)
    return ids


def varied_prefill_prompt(paragraphs, suffix, seed=42):
    """Deterministic varied synthetic text; no downloads or user data.

    Broad subject vocabulary and changing sentence structures reduce the
    repeated n-grams in the old CPU-register fixture. Report actual token
    counts and PLE misses instead of claiming zero reuse.
    """
    import random
    rng=random.Random(seed)
    subjects=(
        "urban transit dispatch","marine sediment surveys","ceramic kiln scheduling",
        "distributed database recovery","orchard irrigation","violin restoration",
        "aircraft maintenance","historical archive indexing","robotic warehouse picking",
        "alpine weather forecasting","network intrusion detection","optical microscopy",
        "semiconductor fabrication","river basin monitoring","language translation",
        "theatrical lighting","renewable energy storage","wildlife migration tracking",
        "clinical appointment scheduling","bridge vibration analysis","soil chemistry",
        "precision machining","food distribution","document accessibility",
        "satellite navigation","ocean acoustic mapping","financial reconciliation",
        "university course planning","railway signalling","museum conservation",
        "structural engineering","municipal waste collection","botanical taxonomy",
        "radio telescope calibration","industrial ventilation","video compression",
        "geothermal prospecting","library cataloguing","forest restoration","applied cryptography")
    methods=(
        "compare independent measurements","inspect the timestamped observations",
        "sample the residual errors","estimate the variance before aggregation",
        "review the original records","rank competing explanations",
        "check the instrument calibration","measure the end-to-end latency",
        "reconstruct the missing sequence","validate the boundary conditions",
        "separate systematic bias from noise","repeat the procedure under controlled conditions",
        "document the unexpected exceptions","track changes in resource utilization",
        "reconcile the recorded quantities","test an alternative operating procedure")
    constraints=(
        "unreliable clocks","limited storage","seasonal variation","intermittent connectivity",
        "unbalanced observations","contaminated samples","restricted access","sparse labels",
        "changing environmental conditions","ambiguous terminology","variable workloads",
        "maintenance windows","uneven measurement precision","outdated reference data",
        "unexpected demand","incomplete documentation")
    templates=(
        "Case {i}: During {subject}, the team must {method} because of {constraint}. Record {n} observations and explain the uncertainty.",
        "Report {i} examines {subject}. Investigators {method} while accounting for {constraint}; their preliminary sample contains {n} entries.",
        "For the {subject} project, {constraint} complicates interpretation. In trial {i}, {method} and compare the resulting {n} measurements.",
        "A review of {subject} describes {n} events in experiment {i}. To address {constraint}, first {method} before drawing conclusions.",
        "Field note {i} concerns {subject}: {method}, retaining {n} distinct observations. Discuss how {constraint} might alter the conclusion.")
    lines=[]
    for i in range(paragraphs):
        lines.append(rng.choice(templates).format(i=i+1,subject=rng.choice(subjects),
                     method=rng.choice(methods),constraint=rng.choice(constraints),
                     n=rng.randrange(17,99991)))
    return "\n".join(lines)+"\n"+suffix


def clear_decoded_rows(runtime):
    """Cold decoded row-cache only: leave native RAM/VRAM weights resident."""
    from qwen4.memory import ShardedCPUEmbedding
    tables={}
    for module in runtime.transformer.modules():
        table=getattr(module,"table",None)
        if isinstance(table,ShardedCPUEmbedding):
            tables[id(table)]=table
    for table in tables.values():
        with table._lookup_lock:
            table._cache=None
    return len(tables)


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
        "steady_tokens_per_second": r"Qwen4 (?:MTP )?steady decode: \d+ tokens in [\d.]+s \(([\d.]+) tokens/s;",
        "decode_tokens_per_second": r"Qwen4 decode complete: \d+ tokens in [\d.]+s \(([\d.]+) tokens/s\)",
        "inference_seconds": r"inference total ([\d.]+)s",
        "mtp_prefill_tokens_per_second": r"Qwen4 MTP prefill: \d+ tokens in [\d.]+s \(([\d.]+) tokens/s\)",
    }
    for name, pattern in patterns.items():
        found = re.findall(pattern, log)
        if found:
            result[name] = float(found[-1])
    steady_window=re.findall(r"Qwen4 steady window: start=([\d.]+) end=([\d.]+)",log)
    if steady_window:
        a,b=map(float,steady_window[-1])
        if b>a:
            result["steady_started_epoch"]=a
            result["steady_ended_epoch"]=b
    admission=re.findall(r"Qwen4 native PLE admission: populated ([\d.]+) GiB in ([\d.]+)s; resident ([\d.]+)/([\d.]+) GiB",log)
    if admission:
        result["ple_admission_seconds"]=sum(float(m[1]) for m in admission)
        result["ple_admitted_gib"]=sum(float(m[0]) for m in admission)
    prefill=re.findall(r"Qwen4 MTP prefill breakdown: target ([\d.]+)s; draft ([\d.]+)s",log)
    if prefill:
        target,draft=prefill[-1]
        result["mtp_target_prefill_seconds"]=float(target)
        result["mtp_draft_prefill_seconds"]=float(draft)
    rows=re.findall(r"Qwen4 prefill rows: hits=(\d+) backing_reads=(\d+) exposed_host_wait_ms=([\d.]+)",log)
    if rows:
        hits,misses,wait=rows[-1]
        hits,misses=int(hits),int(misses)
        result.update(prefill_ple_hits=hits,prefill_ple_backing_reads=misses,
                      prefill_ple_hit_rate=hits/max(1,hits+misses),
                      prefill_exposed_host_wait_ms=float(wait))
    if "mtp_prefill_tokens_per_second" in result:
        result["prompt_processing_tokens_per_second"]=result["mtp_prefill_tokens_per_second"]
    elif "prefill_tokens_per_second" in result:
        result["prompt_processing_tokens_per_second"]=result["prefill_tokens_per_second"]
    blocks=re.findall(r"Qwen4 block speculation: (\{[^\n]+\})",log)
    if blocks:
        import ast
        details=ast.literal_eval(blocks[-1])
        result["block_speculation"]=details
        result["block_emitted_per_cycle"]=sum(int(k)*v for k,v in details["emitted_per_cycle"].items())/max(1,details["cycles"])
        result["block_verified_width"]=sum(int(k)*v for k,v in details["widths"].items())/max(1,details["cycles"])
    mtp=re.findall(r"Qwen4 MTP complete: (\d+) tokens in ([\d.]+)s \(([\d.]+) tokens/s\), accepted=(\d+)/(\d+)",log)
    if mtp:
        count,seconds,rate,accepted,proposed=mtp[-1]
        result.update(mtp_active=True,mtp_generated_tokens=int(count),mtp_decode_seconds=float(seconds),
                      decode_tokens_per_second=float(rate),mtp_accepted=int(accepted),mtp_proposed=int(proposed),
                      mtp_acceptance_rate=int(accepted)/max(1,int(proposed)),
                      mtp_auto_disabled="switching to ordinary decode" in log)
    profile=re.findall(r"Qwen4 MTP phase (\w+): calls=(\d+) gpu_ms=([\d.]+) host_ms=([\d.]+)",log)
    if profile:
        result["mtp_phase_timing"]={name:dict(calls=int(n),gpu_ms=float(gpu),host_ms=float(host)) for name,n,gpu,host in profile}
    found = re.findall(r"PLE host ([\d.]+)ms/forward hits=(\d+) backing_reads=(\d+)", log)
    if found:
        latency, hits, reads = found[-1]
        hits, reads = int(hits), int(reads)
        result.update(ple_host_ms=float(latency), ple_hits=hits, ple_backing_reads=reads,
                      ple_hit_rate=hits / max(1, hits + reads))
    qsa=[]
    for line in log.splitlines():
        match=re.search(r"Qwen4 indexed QSA layer=(\d+) fast=([\d.]+)ms sdpa=([\d.]+)ms selected=(\w+)(?: precision=(\w+) max_abs=([\deE.+-]+) rmse=([\deE.+-]+))?",line)
        if match:
            layer,fast,sdpa,selected,precision,error,rmse=match.groups()
            qsa.append(dict(layer=int(layer),fast_ms=float(fast),sdpa_ms=float(sdpa),
                            selected=selected,precision=precision or "legacy",
                            max_abs=float(error) if error else None,
                            rmse=float(rmse) if rmse else None))
    if qsa:
        result["qsa_calibration"]=qsa
        result["qsa_indexed_layers"]=sum(x["selected"]=="indexed" for x in qsa)
    result["qsa_warnings"]=[line for line in log.splitlines() if "Qwen4 indexed QSA unavailable" in line]
    shared=re.findall(r"Qwen4 shared decode INT8: verified_groups=(\d+)",log)
    if shared:
        result["shared_decode_verified_groups"]=int(shared[-1])
    result["static_qsa_promoted"]=bool(re.search(r"Qwen4 static QSA: \d+ indexed layers",log))
    pair_stats=re.findall(r"Qwen4 decode DeltaNet: (\{[^\n]+\})",log)
    if pair_stats:
        import ast
        result["decode_delta_counts"]=ast.literal_eval(pair_stats[-1])
    if "Qwen4 MTP graph admitted:" in log:
        import ast
        bank_stats=re.findall(r"Qwen4 expert kernel details \(bank/projection counts\): (\{[^\n]+\})",log)
        if bank_stats:
            counts=ast.literal_eval(bank_stats[0])
            result["mtp_pair_fused_gate_banks"]=counts.get("fused_pair_gate",0)
            result["mtp_pair_fused_down_banks"]=counts.get("fused_pair_down",0)
        match=re.search(r"Qwen4 compiler complete: mode=\w+ steps=\d+ (\{.*?\}) skipped=",log)
        if match:
            stats=ast.literal_eval(match.group(1))
            result["mtp_graph_segments"]=stats
            result["mtp_graph_replays"]=sum(v.get("replays",0) for k,v in stats.items() if not k.startswith("mtp_draft"))
            result["mtp_draft_replays"]=sum(stats.get(k,{}).get("replays",0) for k in ("mtp_draft","mtp_draft_full","mtp_draft_double"))
            result["mtp_full_draft_replays"]=stats.get("mtp_draft_full",{}).get("replays",0)
            result["mtp_double_draft_replays"]=stats.get("mtp_draft_double",{}).get("replays",0)
            result["mtp_target_verified_segments"]=sum(v.get("verified",0) for k,v in stats.items() if not k.startswith("mtp_draft"))
            result["mtp_target_qsa_replays"]=sum(stats.get(k,{}).get("replays",0) for k in ("qsa","mixed_group"))
            result["mtp_draft_verified_segments"]=sum(v.get("verified",0) for k,v in stats.items() if k.startswith("mtp_draft"))
        direct=re.findall(r"direct_verified=(True|False) direct_tokens=(\d+) bypassed_wrappers=(\d+)",log)
        if direct:
            verified,tokens,bypassed=direct[-1]
            result.update(mtp_direct_verified=verified=="True",mtp_direct_pairs=int(tokens),mtp_bypassed_wrappers=int(bypassed))
    dispatch=re.findall(r"Qwen4 MTP request dispatch: (\{[^\n]+\})",log)
    if dispatch:
        import ast
        result["mtp_request_dispatch"]=ast.literal_eval(dispatch[-1])
    batch=re.findall(r"Qwen4 MTP batched head: enabled=(True|False) checks=(\d+) calls=(\d+) rejected=(True|False)",log)
    if batch:
        enabled,checks,calls,rejected=batch[-1]
        result.update(mtp_batch_head_enabled=enabled=="True",
                      mtp_batch_head_checks=int(checks),mtp_batch_head_calls=int(calls),
                      mtp_batch_head_rejected=rejected=="True")
    rollback=re.findall(r"Qwen4 batched rollback: enabled=(True|False) rejections=(\d+) groups=(\d+)",log)
    if rollback:
        enabled,count,groups=rollback[-1]
        result.update(mtp_batched_rollback_enabled=enabled=="True",
                      mtp_batched_rollback_count=int(count),mtp_batched_rollback_groups=int(groups))
    staged=re.findall(r"Qwen4 MTP pair PLE staging: uploads=(\d+)",log)
    if staged:
        result["mtp_pair_ple_uploads"]=int(staged[-1])
    result["pair_expert_rejections"]=[line for line in log.splitlines() if "Qwen4 pair expert rejected:" in line]
    deferred=re.findall(r"Qwen4 MTP deferred draft: enabled=(True|False) joined_steps=(\d+)",log)
    if deferred:
        result["mtp_deferred_draft_enabled"]=deferred[-1][0]=="True"
        result["mtp_deferred_joined_steps"]=int(deferred[-1][1])
    reuse=re.findall(r"Qwen4 MTP embedding reuse: (\d+) lookups avoided",log)
    if reuse:
        result["mtp_embedding_reuses"]=int(reuse[-1])
    greedy=re.findall(r"Qwen4 MTP greedy fast sampling: (True|False)",log)
    if greedy:
        result["mtp_fast_greedy"]=greedy[-1]=="True"
    transactions=re.findall(r"Qwen4 fixed speculative cache complete: pairs=(\d+) rejected=(\d+)",log)
    if transactions:
        result["mtp_fixed_transactions"]=dict(pairs=int(transactions[-1][0]),rejected=int(transactions[-1][1]))
    result["compiler_messages"] = [line for line in log.splitlines()
                                  if "compiler complete:" in line or "graph breaks:" in line
                                  or "kernel autotuning:" in line]
    return result


def reference_clock_rate(audit):
    """Raw monotonic is primary; CUDA and Windows QPC validate its interval.

    The adjusted WSL clocks remain in the audit but no longer invalidate
    the independently validated raw clock. Never select the fastest source.
    """
    if not audit:
        return None,"missing"
    seconds=audit.get("seconds",{})
    raw=seconds.get("monotonic_raw")
    cuda=seconds.get("cuda_event")
    if not raw or not cuda or raw<=0 or cuda<=0:
        return None,"missing_raw_or_cuda"
    tolerance=max(.025,.02*raw)
    if abs(raw-cuda)>tolerance:
        return None,"raw_cuda_disagreement"
    bounds=audit.get("windows_qpc_bounds")
    if bounds:
        lo,hi=bounds["lower_seconds"],bounds["upper_seconds"]
        if not lo-tolerance<=raw<=hi+tolerance:
            return None,"windows_disagreement"
        if hi-lo>2*tolerance:
            return audit["tokens"]/raw,"windows_wide_bracket"
        return audit["tokens"]/raw,"raw_cuda_windows"
    return audit["tokens"]/raw,"raw_cuda_only"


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
            suite=entry.get("suite","")
            key = (suite,backend, row["context"], row["case"], row.get("cache_condition","default"))
            groups.setdefault(key, []).append(row)
            if backend == "native" and row["case"] == "graph":
                references.setdefault((suite,row["context"]), row["token_ids"])
    summary = []
    speed_controls={}
    for (suite,backend,context,case,condition),rows in groups.items():
        if suite in ("speed_pair","speed_pair_async","fast_pair_control","confirm_pair_control","encoder_control") and case=="pair":
            speed_controls[(backend,context,rows[0].get("prompt_sha256"))]=rows
    for (suite,backend, context, case, cache_condition), rows in groups.items():
        item = dict(suite=suite,allocator=backend, context=context, case=case,cache_condition=cache_condition,
                    completed_repeats=len(rows),
                    generated_tokens=[r["generated_tokens"] for r in rows],
                    prompt_tokens=rows[0].get("prompt_tokens"))
        for metric in ("steady_tokens_per_second", "decode_tokens_per_second",
                       "prefill_tokens_per_second", "wall_tokens_per_second",
                       "wall_seconds", "ple_host_ms", "ple_hit_rate", "mtp_acceptance_rate",
                       "mtp_prefill_tokens_per_second", "mtp_decode_seconds",
                       "prompt_processing_tokens_per_second","mtp_target_prefill_seconds",
                       "mtp_draft_prefill_seconds","prefill_ple_hit_rate","prefill_ple_backing_reads",
                       "prefill_exposed_host_wait_ms","block_emitted_per_cycle","block_verified_width","verified_steady_tps",
                       "first_token_seconds","ple_native_committed_bytes","ple_admission_seconds"):
            values = [r[metric] for r in rows if metric in r]
            if values:
                item["median_" + metric] = median(values)
        if (suite,context) in references:
            item["matches_native_graph"] = [r["token_ids"] == references[suite,context] for r in rows]
        if suite in ("mtp_baseline","mtp_pair_optimization",*GRAPH_MTP_SUITES,*MTP_NEXT_SUITES,*MTP_WEIGHT_SUITES,*MTP_DIAGNOSTIC_SUITES):
            item["mtp_active_runs"]=sum(bool(r.get("mtp_active")) for r in rows)
            item["instrumented"]=case=="mtp_profile"
            item["graph_replay_runs"]=sum(r.get("mtp_graph_replays",0)>0 for r in rows)
            item["mtp_graph_replays"]=[r.get("mtp_graph_replays",0) for r in rows]
            item["mtp_draft_replays"]=[r.get("mtp_draft_replays",0) for r in rows]
            item["mtp_target_qsa_replays"]=[r.get("mtp_target_qsa_replays",0) for r in rows]
            item["mtp_target_verified_segments"]=[r.get("mtp_target_verified_segments",0) for r in rows]
            item["mtp_draft_verified_segments"]=[r.get("mtp_draft_verified_segments",0) for r in rows]
            item["mtp_fixed_transactions"]=[r.get("mtp_fixed_transactions") for r in rows]
            item["mtp_pair_fused_gate_banks"]=[r.get("mtp_pair_fused_gate_banks",0) for r in rows]
            item["mtp_pair_fused_down_banks"]=[r.get("mtp_pair_fused_down_banks",0) for r in rows]
            item["mtp_direct_pairs"]=[r.get("mtp_direct_pairs",0) for r in rows]
            item["mtp_single_pair_dispatches"]=[r.get("decode_delta_counts",{}).get("pair_single_kernel",0) for r in rows]
            item["mtp_single_pair_rejected"]=[r.get("decode_delta_counts",{}).get("pair_single_rejected",0) for r in rows]
            item["mtp_request_dispatch"]=[r.get("mtp_request_dispatch",{}) for r in rows]
            item["mtp_batch_head_calls"]=[r.get("mtp_batch_head_calls",0) for r in rows]
            item["mtp_batch_head_checks"]=[r.get("mtp_batch_head_checks",0) for r in rows]
            item["mtp_batch_head_rejected"]=[r.get("mtp_batch_head_rejected",False) for r in rows]
            item["mtp_embedding_reuses"]=[r.get("mtp_embedding_reuses",0) for r in rows]
            item["mtp_fast_greedy"]=[r.get("mtp_fast_greedy",False) for r in rows]
        baseline=groups.get((suite,backend,context,"graph",cache_condition))
        control_case=("mtp_guarded_next" if case=="mtp_hotpath_next" else "mtp_guarded") if suite=="mtp_hotpath" else "mtp_fused_direct" if suite in (*MTP_WEIGHT_SUITES,*MTP_DIAGNOSTIC_SUITES) else "mtp_prefill"
        control_suite="mtp_capture_control" if suite=="mtp_capture_guard" else suite
        mtp_baseline=groups.get((control_suite,backend,context,control_case,cache_condition))
        # Never compare separate workers if their actual prompts differ.
        if mtp_baseline and control_suite!=suite and rows[0].get("prompt_sha256")!=mtp_baseline[0].get("prompt_sha256"):
            mtp_baseline=None
        if mtp_baseline:
            item["mtp_control_case"]=control_case
            item["mtp_control_suite"]=control_suite
            item["matches_optimized_mtp_control"]=[r["token_ids"]==mtp_baseline[0]["token_ids"] for r in rows]
            item["first_difference_to_mtp_control"]=[next((i for i,(a,b) in enumerate(zip(r["token_ids"],mtp_baseline[0]["token_ids"])) if a!=b),min(len(r["token_ids"]),len(mtp_baseline[0]["token_ids"])) if len(r["token_ids"])!=len(mtp_baseline[0]["token_ids"]) else None) for r in rows]
            for metric in ("steady_tokens_per_second","decode_tokens_per_second","wall_tokens_per_second","prompt_processing_tokens_per_second"):
                values=[r[metric] for r in mtp_baseline if metric in r]
                key="median_"+metric
                if values and median(values)>0 and key in item:
                    item["speedup_vs_mtp_"+metric]=item[key]/median(values)
        eager=groups.get((suite,backend,context,"eager_reference",cache_condition))
        if eager:
            item["matches_eager_reference"]=[r["token_ids"]==eager[0]["token_ids"] for r in rows]
            item["first_difference_to_eager"]=[next((i for i,(a,b) in enumerate(zip(r["token_ids"],eager[0]["token_ids"])) if a!=b),
                min(len(r["token_ids"]),len(eager[0]["token_ids"])) if len(r["token_ids"])!=len(eager[0]["token_ids"]) else None) for r in rows]
        if baseline:
            item["matches_same_allocator_graph"]=[r["token_ids"]==baseline[0]["token_ids"] for r in rows]
            for metric in ("steady_tokens_per_second","decode_tokens_per_second","wall_tokens_per_second","prefill_tokens_per_second","prompt_processing_tokens_per_second"):
                values=[r[metric] for r in baseline if metric in r]
                key="median_"+metric
                if values and median(values)>0 and key in item:
                    item["speedup_"+metric]=item[key]/median(values)
        item["gpu_telemetry"]=[r.get("gpu_telemetry",{}) for r in rows]
        item["steady_gpu_telemetry"]=[r.get("steady_gpu_telemetry",{}) for r in rows]
        if suite in (*SPEED_SUITES,*PAIR_FAST_SUITES,*PAIR_CONFIRM_SUITES,*ENCODER_SPEED_SUITES):
            if suite in ENCODER_SPEED_SUITES:
                item["host_embedding_modes_actual"]=[r.get("host_embedding_mode_actual") for r in rows]
                item["pair_bundle_dispatches"]=[r.get("mtp_request_dispatch",{}).get("pair_bundle_dispatches",0) for r in rows]
            item["mtp_request_dispatch"]=[r.get("mtp_request_dispatch",{}) for r in rows]
            item["mtp_batched_rollback_count"]=[r.get("mtp_batched_rollback_count",0) for r in rows]
            item["mtp_batched_rollback_groups"]=[r.get("mtp_batched_rollback_groups",0) for r in rows]
            item["mtp_pair_ple_uploads"]=[r.get("mtp_pair_ple_uploads",0) for r in rows]
            item["pair_expert_rejection_counts"]=[len(r.get("pair_expert_rejections",[])) for r in rows]
            item["mtp_full_draft_replays"]=[r.get("mtp_full_draft_replays",0) for r in rows]
            item["mtp_double_draft_replays"]=[r.get("mtp_double_draft_replays",0) for r in rows]
            item["mtp_deferred_joined_steps"]=[r.get("mtp_deferred_joined_steps",0) for r in rows]
            item["mtp_embedding_reuses"]=[r.get("mtp_embedding_reuses",0) for r in rows]
            item["mtp_target_verified_segments"]=[r.get("mtp_target_verified_segments",0) for r in rows]
            item["mtp_graph_replays"]=[r.get("mtp_graph_replays",0) for r in rows]
            item["mtp_draft_replays"]=[r.get("mtp_draft_replays",0) for r in rows]
            item["mtp_fast_greedy"]=[r.get("mtp_fast_greedy",False) for r in rows]
            item["block_speculation"]=[r.get("block_speculation") for r in rows]
            item["reference_clock_status"]=[r.get("reference_clock_status") for r in rows]
            item["verified_steady_rates"]=[r.get("verified_steady_tps") for r in rows]
            control=speed_controls.get((backend,context,rows[0].get("prompt_sha256")))
            if control:
                item["matches_pair_control"]=[r["token_ids"]==control[0]["token_ids"] for r in rows]
                item["first_difference_to_pair_control"]=[next((i for i,(a,b) in enumerate(zip(r["token_ids"],control[0]["token_ids"])) if a!=b),min(len(r["token_ids"]),len(control[0]["token_ids"])) if len(r["token_ids"])!=len(control[0]["token_ids"]) else None) for r in rows]
                baseline=[r["verified_steady_tps"] for r in control if r.get("verified_steady_tps") is not None]
                item["pair_control_repeat_parity"]=all(r["token_ids"]==control[0]["token_ids"] for r in control)
                item["pair_control_rates"]=baseline
                item["repeat_token_parity"]=all(r["token_ids"]==rows[0]["token_ids"] for r in rows)
                for metric in ("decode_tokens_per_second","wall_tokens_per_second","prompt_processing_tokens_per_second"):
                    values=[r[metric] for r in control if metric in r]
                    if values and median(values)>0 and "median_"+metric in item:
                        item["speedup_vs_pair_"+metric]=item["median_"+metric]/median(values)
                if baseline and "median_verified_steady_tps" in item:
                    item["verified_speedup_vs_pair"]=item["median_verified_steady_tps"]/median(baseline)
                    # Ranking is descriptive, not a default-selection policy.
                    item["screen_pass"]=(all(item["matches_pair_control"]) and
                                         item["verified_speedup_vs_pair"]>=1.03 and
                                         len(item["verified_steady_rates"])==len(rows) and
                                         all(v is not None for v in item["verified_steady_rates"]))
                    if suite in (*PAIR_CONFIRM_SUITES,*ENCODER_SPEED_SUITES):
                        item["screen_pass"]=(item["screen_pass"] and len(rows)>=2 and len(baseline)>=2
                                             and len(baseline)==len(control) and item["pair_control_repeat_parity"])
                        item["repeat_speed_range_tps"]=[min(item["verified_steady_rates"]),max(item["verified_steady_rates"])] if all(v is not None for v in item["verified_steady_rates"]) else None
        if suite in (*CLOCK_SUITES,*SPEED_SUITES,*PAIR_FAST_SUITES,*PAIR_CONFIRM_SUITES,*ENCODER_SPEED_SUITES):
            audits=[r.get("clock_audit",{}).get("windows",{}).get("steady_decode") for r in rows]
            valid=[a for a in audits if a is not None]
            agreeing=[a for a in valid if not a["disagreement"]]
            item["clock_audit_runs"]=len(valid)
            item["clock_missing_runs"]=len(rows)-len(valid)
            item["clock_disagreement_runs"]=sum(a["disagreement"] for a in valid)
            item["clock_agreeing_runs"]=len(agreeing)
            item["clock_audits"]=audits
            item["clock_agreeing_median_tps"]={}
            item["all_clock_median_tps"]={}
            for candidates,key in ((valid,"all_clock_median_tps"),(agreeing,"clock_agreeing_median_tps")):
                for source in sorted({k for a in candidates for k in a.get("tokens_per_second",{})}):
                    item[key][source]=median(a["tokens_per_second"][source] for a in candidates
                                              if source in a.get("tokens_per_second",{}))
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
            rows.append(dict(suite=entry.get("suite",""),allocator=entry["allocator"], context=row["context"],
                             case=row["case"], repeat=row["repeat"],
                             generated_tokens=row["generated_tokens"],
                             reference_case=row["reference_case"],
                             exact_match=row["exact_match_to_eager_reference"],
                             first_token_difference=row["first_token_difference"],
                             logit_status=comparison.get("status"),
                             common_prefix_steps=comparison.get("common_prefix_steps"),
                             max_abs_logit_difference=comparison.get("max_abs"),
                             first_argmax_difference=difference,
                             teacher_forced=comparison.get("teacher_forced",False),
                             indexed_layers=row.get("qsa_indexed_layers",0),
                             qsa_warnings=row.get("qsa_warnings",[]),
                             cache_validation={k:v for k,v in row.get("cache_validation",{}).items() if k!="rows"},
                             divergence=next((x for x in steps if x["step"]==difference),None)))
    return rows


def benchmark_result_line(row):
    """Concise console summary; never label an unvalidated clock verified."""
    label=f"{row.get('case','?')} | {row.get('context','?')} | {row.get('phase','?')} #{row.get('repeat','?')}"
    if row.get("status")=="error":
        error=str(row.get("error","")).strip().splitlines()
        return f"{label} | FAILED: {error[-1] if error else 'unknown error'}"
    if row.get("status")!="ok":
        return None
    def rate(value):
        return f"{value:.2f} t/s" if isinstance(value,(int,float)) else "n/a"
    verified=row.get("verified_steady_tps")
    if verified is not None:
        steady=rate(verified)+" (verified)"
    else:
        steady=rate(row.get("steady_tokens_per_second"))
        if row.get("reference_clock_status"):
            steady+=" (unverified: "+row["reference_clock_status"]+")"
        else:
            steady+=" (unaudited)"
    prefill=row.get("prompt_processing_tokens_per_second",row.get("prefill_tokens_per_second"))
    acceptance=row.get("mtp_acceptance_rate")
    extra=f" | MTP acceptance={100*acceptance:.1f}%" if isinstance(acceptance,(int,float)) else ""
    if isinstance(row.get("first_token_seconds"),(int,float)):
        extra+=f" | first token={row['first_token_seconds']:.3f}s"
    return (f"{label} | steady={steady} | decode={rate(row.get('decode_tokens_per_second'))}"
            f" | prefill={rate(prefill)} | end-to-end={rate(row.get('wall_tokens_per_second'))}"
            f" | generated={row.get('generated_tokens','?')}{extra}")


def log_completed_benchmarks(runs,seen,stage,backend):
    # Results are append-only; a row can be observed by polling and again
    # during worker shutdown. Log each completed row exactly once.
    for index,row in enumerate(runs):
        if index in seen:
            continue
        line=benchmark_result_line(row)
        if line is not None:
            LOG.info("Qwen4 benchmark RESULT [%s/%s] %s",stage,backend,line)
            seen.add(index)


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
    windows=None
    audit_enabled=request["suite"] in (*CLOCK_SUITES,*SPEED_SUITES,*PAIR_FAST_SUITES,*PAIR_CONFIRM_SUITES,*ENCODER_SPEED_SUITES)
    calibrate=request["suite"] in CLOCK_SUITES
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
        from qwen4.performance_clock import performance_seconds,audit_seconds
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
        if audit_enabled:
            from qwen4.benchmark_clocks import WindowsQPC,ClockAudit,clock_audit,clock_metadata,calibration_probes
            windows=WindowsQPC()
            result["clock_metadata"]=clock_metadata()
            if calibrate:
                result["clock_calibration_before"]=calibration_probes(device,windows)
            result["windows_qpc_error"]=windows.error
            atomic_json(result_path,result)
        # Host residency is structural; choose it before constructing the CLIP.
        loader_settings=BASE if request["suite"] not in ENCODER_SPEED_SUITES else {**BASE,**cases(request["suite"])[0][1]}
        structural, execution = split_execution_settings(validate_settings(**loader_settings))
        start = performance_seconds()
        clip = build_clip(request["checkpoint"], {
            "ckpt_paths": [request["checkpoint"]],
            "embedding_directory": request["embeddings"],
            "model_options": {"qwen4_settings": structural}})
        result["clip_load_seconds"] = performance_seconds() - start
        result["host_embedding_mode_requested"]=structural["host_embedding_mode"]
        if not clip.patcher.is_dynamic():
            raise RuntimeError("Benchmark requires native dynamic VRAM")
        prompts = {"short": request["prompt"]}
        if request["suite"] in ENCODER_SPEED_SUITES:
            # Varied prompts instead of the repeated 2K paragraph workload.
            prompts={label:varied_prefill_prompt(n,request["prompt"],request["seed"])
                     for label,n in (("varied_2k",64),("varied_8k",256))}
        elif request["suite"]=="mtp_prefill":
            prompts={label:varied_prefill_prompt(n,request["prompt"],request["seed"])
                     for label,n in (("varied_short",64),("varied_long",256))}
        elif request["suite"]=="context_scaling":
            prompts={label:"\n".join(f"Reference paragraph {i}: CPU registers, memory, instructions and scheduling." for i in range(n))+"\n"+request["prompt"] for label,n in (("approx_2k",128),("approx_8k",512),("approx_16k",1024))}
        elif request["suite"] == "extended" or request["suite"] in (*PRECISION_SUITES,*PERFORMANCE_SUITES):
            # Same deterministic context across cases and allocators.
            prompts["long"] = "\n".join(
                f"Reference paragraph {i}: CPU registers, memory, instructions and scheduling."
                for i in range(128)) + "\n" + request["prompt"]
        if request["suite"] in ("mtp_next_combined","mtp_repro",*CLOCK_SUITES,*SPEED_SUITES,*PAIR_CONFIRM_LONG):
            prompts["varied_8k"]=varied_prefill_prompt(256,request["prompt"],request["seed"])
        reference = {}
        reference_logits = {}
        focused = request["suite"] in (*PRECISION_SUITES,*PERFORMANCE_SUITES)
        diagnostic = request["suite"] in PRECISION_SUITES
        teacher_force = request["suite"] in ("qsa_precision","qsa_isolation","qsa_cache_validation")
        cache_validation=request["suite"]=="qsa_cache_validation"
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
            cache_reference={}
            for name, changes, repeat, phase in schedule(request["suite"], request["repeats"], request["seed"]):
                settings = validate_settings(**{**BASE, **changes})
                _, execution = split_execution_settings(settings)
                clip._qwen4_execution_options = execution
                row = dict(case=name, context=context, repeat=repeat, phase=phase,
                           settings=settings, prompt_tokens=len(prompt_ids),
                           prompt_sha256=hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest(),
                           status="running")
                if request["suite"] in COLD_SUITES:
                    row["cache_condition"]="cold_rows" if phase=="cold" else "warm_rows"
                row["first_request_in_worker"]=not result["runs"]
                result["runs"].append(row)
                atomic_json(result_path, result)
                LOG.info("Qwen4 benchmark %s %s %s repeat=%d (%d/%d)", request["allocator"],
                         context, name, repeat, len(result["runs"]), result["planned_runs"])
                handler = Capture()
                logger.addHandler(handler)
                trace = []
                hook = None
                cache_probe=None
                audit=ClockAudit(device,windows) if audit_enabled else None
                try:
                    if cache_validation:
                        from qwen4.cache_validation import CacheProbe
                        cache_probe=CacheProbe(clip.cond_stage_model.transformer,len(prompt_ids),cache_reference,name=="eager_reference")
                        cache_probe.install()
                    os.environ["QWEN4_MTP_PHASE_TIMING"]="1" if name=="mtp_profile" or (request["suite"] in ("mtp_pair_optimization",*GRAPH_MTP_SUITES,*MTP_NEXT_SUITES,*MTP_WEIGHT_SUITES,*MTP_DIAGNOSTIC_SUITES) and phase=="warmup" and settings["mtp_override"].startswith("2")) else "0"
                    if phase=="cold":
                        row["cleared_row_tables"]=clear_decoded_rows(clip.cond_stage_model)
                    if diagnostic:
                        def collect(_module, _args, output):
                            trace.append(output.detach().float().cpu().reshape(-1))
                        hook = clip.cond_stage_model.lm_head.register_forward_hook(collect)
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    free_before, total = torch.cuda.mem_get_info(device)
                    began = performance_seconds()
                    row["started_epoch"]=time.time()
                    from contextlib import nullcontext
                    force = teacher_force and name!="eager_reference"
                    limit=result["effective_max_new_tokens"]
                    sample_context=nullcontext()
                    if force:
                        # In this isolated worker, drive every candidate with
                        # the exact reference prefix, even after argmax flips.
                        # Actual predicted IDs are read from the saved logits.
                        from unittest.mock import patch
                        from qwen4.decode_sampling import DecodeSampler
                        forced_ids=iter(reference_sampling_ids(reference[context],reference_logits[context],
                                                               limit,clip.cond_stage_model.stop_ids))
                        def force_next(_sampler,_logits):
                            return next(forced_ids)
                        sample_context=patch.object(DecodeSampler,"sample",force_next)
                    if audit is not None:
                        start_mark=audit.begin("full_request")
                        began=audit_seconds(start_mark)
                        row["started_epoch"]=start_mark["realtime_ns"]/1e9
                    audit_context=clock_audit(audit) if audit is not None else nullcontext()
                    reporter_context=nullcontext()
                    if request["suite"] in ENCODER_SPEED_SUITES:
                        import qwen4.runtime as qruntime
                        from unittest.mock import patch
                        original_reporter=qruntime.get_token_reporter()
                        def measured_reporter(values):
                            if values and "first_token_seconds" not in row:
                                row["first_token_seconds"]=performance_seconds()-began
                            return original_reporter(values)
                        reporter_context=patch.object(qruntime,"get_token_reporter",lambda:measured_reporter)
                    with sample_context,audit_context,reporter_context:
                        ids = clip.generate(tokens, do_sample=False, seed=request["seed"],
                                            max_length=limit, mtp=settings["mtp_override"])
                    if request["suite"] in ENCODER_SPEED_SUITES:
                        runtime=clip.cond_stage_model
                        row["host_embedding_mode_actual"]=runtime.host_embedding_mode
                        store=getattr(runtime.transformer,"_qwen4_native_store",None)
                        row["ple_native_committed_bytes"]=store.committed if store is not None else 0
                        row["ple_native_capacity_bytes"]=store.capacity if store is not None else 0
                    if audit is not None:
                        end_mark=audit.end("full_request",len(ids))
                        elapsed=audit_seconds(end_mark)-began
                        row["ended_epoch"]=end_mark["realtime_ns"]/1e9
                    else:
                        torch.cuda.synchronize(device)
                        elapsed = performance_seconds() - began
                        row["ended_epoch"]=time.time()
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
                    if cache_probe is not None:
                        row["cache_validation"]=cache_probe.report()
                    if diagnostic:
                        if context not in reference_logits:
                            if name != "eager_reference":
                                raise RuntimeError("Missing eager logit reference")
                            reference_logits[context] = trace
                        row["reference_case"] = "eager_reference"
                        row["exact_match_to_eager_reference"] = ids == expected
                        row.pop("exact_match_to_first_graph", None)
                        row["logit_comparison"] = compare_logits(reference_logits[context], trace, expected, ids,
                                                                  teacher_forced=force)
                        if force:
                            predicted=[int(t.argmax()) for t in trace]
                            row["predicted_token_ids"]=predicted
                            row["forced_reference_prefix"]=True
                            expected_predictions=[int(t.argmax()) for t in reference_logits[context]]
                            row["exact_match_to_eager_reference"]=predicted==expected_predictions
                            row["first_token_difference"]=next((i for i,(a,b) in enumerate(zip(expected_predictions,predicted)) if a!=b),
                                  min(len(expected_predictions),len(predicted)) if len(expected_predictions)!=len(predicted) else None)
                    elif request["suite"] in PERFORMANCE_SUITES:
                        row["exact_match_to_first_measured_case"] = ids == expected
                        row.pop("exact_match_to_first_graph", None)
                except Exception:
                    row.update(status="error", error=traceback.format_exc())
                    result["status"] = "error"
                    raise
                finally:
                    if "started_epoch" in row:
                        row.setdefault("ended_epoch",time.time())
                    if cache_probe is not None:
                        cache_probe.close()
                    if hook is not None:
                        hook.remove()
                    logger.removeHandler(handler)
                    row["log"] = "\n".join(handler.lines)
                    row.update(metrics(row["log"]))
                    if audit is not None:
                        row["clock_audit"]=audit.report()
                        steady=row["clock_audit"]["windows"].get("steady_decode")
                        row["steady_clock_disagreement"]=steady["disagreement"] if steady else None
                        row["steady_clock_rates"]=steady.get("tokens_per_second",{}) if steady else {}
                        rate,status=reference_clock_rate(steady)
                        row["reference_clock_status"]=status
                        if rate is not None:
                            row["verified_steady_tps"]=rate
                    atomic_json(result_path, result)
            reference_logits.pop(context, None)
        if audit_enabled:
            if calibrate:
                result["clock_calibration_after"]=calibration_probes(device,windows)
            result["windows_qpc_error"]=windows.error
        result["status"] = "completed"
        atomic_json(result_path, result)
    except BaseException:
        result.update(status="error", error=traceback.format_exc())
        atomic_json(result_path, result)
        raise
    finally:
        if windows is not None:
            windows.close()


class Qwen4Benchmark:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        from .loader_node import model_names
        return {"required": {
            "clip_name": (model_names(folder_paths),),
            "suite": (["auto", "allocator", "extended", "qsa_parity", "graph_sweep", "qsa_precision", "qsa_speed", "decode_optimization", "qsa_isolation", "projection_ablation", "qsa_cache_validation", "mtp_baseline", "context_scaling", "mtp_pair_optimization", *GRAPH_MTP_SUITES, *MTP_NEXT_SUITES, *MTP_WEIGHT_SUITES, *MTP_DIAGNOSTIC_SUITES, *CLOCK_SUITES, *SPEED_SUITES, *PAIR_FAST_SUITES, *PAIR_CONFIRM_SUITES, *ENCODER_SPEED_SUITES], {"default": "auto", "tooltip":"Auto runs the current development test plan with fixed settings. Other controls below apply to manual suites only, except the selected model and prompt."}),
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
    DESCRIPTION = ("Auto runs the complete current optimization test plan with no manual changes. "
                   "Each suite runs in an isolated native ComfyUI worker and saves one combined incremental JSON report. Unloads resident "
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

        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=LOADED_BENCHMARK_SHA256:
            raise RuntimeError("Qwen4 benchmark code changed on disk; fully restart ComfyUI before queueing")
        checked=syntax_preflight(Path(__file__).resolve().parent)
        LOG.info("Qwen4 benchmark syntax preflight: %d Python files compiled",checked)
        root = Path(folder_paths.__file__).resolve().parent
        repo = Path(__file__).resolve().parents[1]
        if not (root / "main.py").is_file():
            raise RuntimeError("Could not locate ComfyUI main.py")
        checkpoint = Path(checkpoint_path(folder_paths, clip_name)).resolve()
        st = checkpoint.stat()
        out = Path(folder_paths.get_output_directory()) / "qwen4_benchmarks" / uuid.uuid4().hex[:12]
        out.mkdir(parents=True, exist_ok=False)
        report_path = out / "report.json"
        # Auto uses fixed, reproducible settings even if an existing node
        # has saved manual values or a randomizing seed widget.
        if suite=="auto":
            seed=42
        plan=benchmark_plan(suite,allocators,max_new_tokens,repeats,timeout_minutes_per_allocator)
        for job in plan:
            job["planned_runs"]=planned_runs(job,seed)
        choices=list(dict.fromkeys(job["allocator"] for job in plan))
        total_runs=sum(job["planned_runs"] for job in plan)
        report = dict(schema_version=8, benchmark_source_sha256=LOADED_BENCHMARK_SHA256, suite=suite, model=clip_name,
                      model_bytes=st.st_size, model_mtime_ns=st.st_mtime_ns,
                      comfy_revision=revision(root), native_llm_revision=revision(repo),
                      versions=versions(), max_new_tokens=None if suite=="auto" else max_new_tokens,
                      repeats=None if suite=="auto" else repeats,
                      plan=plan,planned_runs=total_runs,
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
            progress = comfy.utils.ProgressBar(total_runs)
            finished_slots=0
            for index, job in enumerate(plan):
                mm.throw_exception_if_processing_interrupted()
                backend=job["allocator"]
                stage=job["suite"]
                prefix=f"{index+1:02d}_{stage}_{backend}"
                request_path = out / (prefix + ".request.json")
                result_path = out / (prefix + ".json")
                log_path = out / (prefix + ".log")
                request = dict(comfy_root=str(root), allocator=backend, checkpoint=str(checkpoint),
                               embeddings=folder_paths.get_folder_paths("embeddings"), suite=stage,
                               prompt=prompt,max_new_tokens=job["max_new_tokens"],repeats=job["repeats"],seed=seed)
                LOG.info("Qwen4 benchmark stage %d/%d: %s allocator=%s planned=%d",
                         index+1,len(plan),stage,backend,job["planned_runs"])
                atomic_json(request_path, request)
                env = os.environ.copy()
                env["PYTORCH_ALLOC_CONF"] = "backend:" + backend
                env["PYTORCH_CUDA_ALLOC_CONF"] = "backend:" + backend
                env["PYTHONUNBUFFERED"] = "1"
                env["PYTHONFAULTHANDLER"] = "1"
                entry = dict(suite=stage,allocator=backend, status="running",job=job,log_file=log_path.name)
                report["workers"].append(entry)
                atomic_json(report_path, report)
                timed_out = False
                started = time.monotonic()
                seen_mtime = None
                seen_progress = None
                logged_results=set()
                proc = None
                from .benchmark_telemetry import GPUTelemetry,summarize_samples
                telemetry=GPUTelemetry()
                telemetry.start()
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
                                    log_completed_benchmarks(runs,logged_results,stage,backend)
                                    complete = sum(r["status"] in ("ok", "error") for r in runs)
                                    planned = current.get("planned_runs")
                                    state = (complete, planned, current.get("status"))
                                    if state != seen_progress:
                                        seen_progress = state
                                        LOG.info("Qwen4 benchmark suite=%s allocator=%s completed=%d/%s stage=%s",
                                                 stage,backend, complete, planned or "?", state[2])
                                        progress.update_absolute(min(total_runs,finished_slots+complete))
                                    atomic_json(report_path, report)
                            if time.monotonic() - started > job["timeout_minutes"] * 60:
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
                    log_completed_benchmarks(entry.get("result",{}).get("runs",[]),logged_results,stage,backend)
                    telemetry_result=telemetry.finish()
                    entry["gpu_telemetry"]=telemetry_result
                    for row in entry.get("result",{}).get("runs",[]):
                        if "started_epoch" in row and "ended_epoch" in row:
                            row["gpu_telemetry"]=summarize_samples(telemetry_result["samples"],row["started_epoch"],row["ended_epoch"])
                        if "steady_started_epoch" in row and "steady_ended_epoch" in row:
                            row["steady_gpu_telemetry"]=summarize_samples(telemetry_result["samples"],row["steady_started_epoch"],row["steady_ended_epoch"])
                    if log_path.exists():
                        # Preserve crash diagnostics without reading an unbounded log.
                        with log_path.open("rb") as f:
                            f.seek(max(0, log_path.stat().st_size - 65536))
                            entry["log_tail"] = f.read().decode("utf-8", errors="replace")
                    report["summary"] = summarize(report["workers"])
                    report["startup_summary"]=[dict(suite=w["suite"],allocator=w["allocator"],
                        clip_load_seconds=w.get("result",{}).get("clip_load_seconds"),
                        **{k:r.get(k) for k in ("first_token_seconds","wall_seconds","ple_admission_seconds","ple_admitted_gib","host_embedding_mode_actual","ple_native_committed_bytes")})
                        for w in report["workers"] for r in w.get("result",{}).get("runs",[]) if r.get("first_request_in_worker") and r.get("status")=="ok"]
                    if stage in PRECISION_SUITES:
                        report["parity_summary"] = summarize_parity(report["workers"])
                    atomic_json(report_path, report)
                LOG.info("Qwen4 benchmark suite=%s allocator=%s status=%s",stage,backend,entry["status"])
                finished_slots+=job["planned_runs"]
                progress.update_absolute(finished_slots)
            report["completed_runs"]=sum(r.get("status")=="ok" for w in report["workers"] for r in w.get("result",{}).get("runs",[]))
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
