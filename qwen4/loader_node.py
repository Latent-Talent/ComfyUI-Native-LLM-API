"""Dedicated workflow-local Qwen4 CLIP loader and benchmark controls."""
from pathlib import Path

from .loader_settings import validate_settings, split_execution_settings

LLM_PREFIX = "[LLM] "


def model_names(folder_paths):
    # Preserve the normal CLIPLoader directory list (including extra paths).
    names = [name for name in folder_paths.get_filename_list("text_encoders")
             if name.lower().endswith((".safetensors", ".sft"))]
    # The Qwen4 converter writes to models/LLM, which stock ComfyUI may not register.
    root = Path(folder_paths.models_dir) / "LLM"
    if root.is_dir():
        for path in sorted(root.rglob("*.safetensors")):
            if path.is_file():
                names.append(LLM_PREFIX + path.relative_to(root).as_posix())
    return list(dict.fromkeys(names))


def checkpoint_path(folder_paths, name):
    if name.startswith(LLM_PREFIX):
        root = (Path(folder_paths.models_dir) / "LLM").resolve()
        path = (root / name[len(LLM_PREFIX):]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Invalid Qwen4 LLM checkpoint path")
        return str(path)
    return folder_paths.get_full_path_or_raise("text_encoders", name)


class Qwen4CLIPLoader:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {"required": {
            "clip_name": (model_names(folder_paths), {"tooltip": "Select a converted Qwen4 v2 checkpoint from the standard text_encoders folders or models/LLM."}),
            "vram_mode": (["auto", "dynamic", "full"], {"default": "auto", "tooltip": "Auto chooses native AIMDO when supported. Dynamic requires AIMDO. Full keeps all text weights resident for baseline comparison."}),
            "cache_mode": (["resident", "preallocated", "paged"], {"default": "preallocated", "tooltip": "Resident grows ordinary GPU KV storage. Preallocated reserves fixed-capacity GPU KV arrays to avoid repeated history copies. Paged uses experimental writable AIMDO storage and requires dynamic VRAM."}),
            "expert_page_size": ("INT", {"default": 256, "min": 1, "max": 256, "step": 1, "tooltip": "Maximum experts per pageable bank, including the MTP head. Ignored in full mode; 256 uses whole precision groups."}),
            "mtp_override": (["node", "off", "auto", "2", "2_fla", "2_gemm", "2_fla_gemm", "2_graph_recurrent", "2_graph_static", "2_graph_indexed", "2_graph_full", "2_graph_fused", "2_graph_prefill", "2_graph_pair_kernel", "2_graph_direct", "2_graph_combined", "2_graph_fused_direct", "2_graph_reuse", "2_graph_dense", "2_graph_head", "2_graph_next", "2_graph_guarded", "2_graph_guarded_next", "2_graph_hotpath", "2_graph_hotpath_next", "2_graph_draft_full", "2_graph_draft_deferred", "2_graph_reuse_down", "2_graph_tensorcore", "2_graph_rollback", "2_graph_ple_stage", "2_graph_cycle_combined", "2_graph_ple_deferred", "2_graph_ple_deferred_hot", "2_graph_ple_deferred_bundle", "block4", "block8", "block16", "block32", "lookup16", "lookup32"], {"default": "off", "tooltip": "Auto retains ordinary graph decode until speculation is validated faster. 2 forces legacy pair verification; 2_fla uses rollback-aware FLA recurrent pairs; 2_gemm uses grouped GEMM for two-token experts; 2_fla_gemm combines both. Graph modes compile recurrent groups, static SDPA target, indexed pair target, target plus draft, or both graphs plus fused two-token expert kernels respectively. Prefill uses tuned prompt processing; pair_kernel adds single-launch DeltaNet; direct bypasses verified pair wrappers; combined adds both and pair expert fusion. fused_direct uses the established FLA recurrence with fused experts and direct graphs; reuse shares overlapping gate/up expert weights; dense shares two-row INT8 projections; head batches the target head for plain greedy sampling; next combines all three. guarded modes delay capture until eight eager steps; hotpath also reuses CPU-backed token embeddings and accelerates plain greedy sampling. draft_full captures the draft projections, attention and mixer together; draft_deferred joins accepted-token repair and the next proposal as sequential steps. New pair modes independently test shared down weights, fixed-grid INT8 Tensor Core experts, batched rollback and pinned pair PLE staging; cycle_combined combines reuse_down, rollback and ple_stage. ple_deferred combines persistent pair PLE staging with deferred draft repair; ple_deferred_hot also reuses selected token embeddings and the plain-greedy fast sampler. ple_deferred_bundle tests one-launch sibling INT8 projections. Block modes verify up to 4/8/16/32 tokens with recursive MTP proposals; lookup modes use known history continuations with one-token MTP fallback. Block modes are plain-greedy only and use the rollback cache, not the pair graph. All forced modes are experimental. Profiling disables MTP."}),
            "prefill_chunk_size": ("INT", {"default": 1024, "min": 1, "max": 1024, "step": 1, "tooltip": "Maximum tokens per prompt prefill forward. Larger chunks may improve throughput but require more scratch VRAM."}),
            "profile_decode": ("BOOLEAN", {"default": False, "tooltip": "Profile a single ordinary decode step with synchronous layer timings. Disables MTP and should be off when measuring normal throughput."}),
        }, "optional": {
            "expert_execution": (["auto", "staged", "reference"], {"default": "auto", "tooltip": "Auto uses GPU-routed grouped packed GEMV/GEMM when compatible, with numerical self-check and native staged fallback. Staged leases each bank once per projection. Reference uses original per-expert calls."}),
            "ple_convolution": (["auto", "torch", "reference"], {"default": "auto", "tooltip": "Auto uses the fused dilated PLE kernel when available. Torch uses direct PyTorch convolution; reference retains upstream dispatch."}),
            "qsa_attention": (["eager", "sdpa", "sparse"], {"default": "sdpa", "tooltip": "SDPA uses PyTorch fused attention with the reference mask. Sparse gathers selected KV rows at long context during small-batch decoding, with reference fallback. Benchmark separately."}),
            "layer_prefetch": ("BOOLEAN", {"default": False, "tooltip": "Experimental native AIMDO resident-layer prefetch. Only leases fully resident VBAR groups; falls back to ordinary casts on misses. Benchmark separately."}),
            "hyper_fusion": ("BOOLEAN", {"default": True, "tooltip": "Experimental fused HyperConnection mixing and reinjection. Keeps ComfyUI projections and checks numerical parity before use."}),
            "ple_batch_lookup": ("BOOLEAN", {"default": True, "tooltip": "Batch selected PLE embedding rows on CPU, upload once per ordinary forward. Disable to compare upstream per-layer lookup."}),
            "profile_prefill": ("BOOLEAN", {"default": False, "tooltip": "Synchronize and profile the first prefill chunk. Use only for diagnosis, not throughput benchmarking."}),
            "prefill_shared_quant": ("BOOLEAN", {"default":True,"tooltip":"Experimental: share ConvRot INT8 activations across sibling projections, using native Kitchen CUTLASS GEMM and exact parity guards. Prefill only."}),
            "prefill_deltanet": (["reference","fla"], {"default":"fla","tooltip":"Optional Flash Linear Attention chunk kernels for ordinary prefill. Requires installed fla-core. Checks output and recurrent-state parity; falls back when unavailable."}),
            "prefill_gemm": (["baseline","tuned"], {"default":"tuned","tooltip":"Tuned tests alternative packed INT8 Tensor Core tiles on actual routed prompt data and keeps only parity-checked improvements. First run includes tuning cost."}),
            "prefill_row_cache": (["normal","bypass"], {"default":"normal","tooltip":"Bypass the decoded PLE row cache during prefill only to measure fresh-row lookup. All transformer layers still execute, even in normal mode."}),
            "prefill_pipeline": ("BOOLEAN", {"default":True,"tooltip":"Experimental one-chunk CPU PLE lookahead for RAM-backed tables; overlaps host preparation with GPU prefill. Disabled while profiling."}),
            "decode_engine": (["eager", "allocations", "graph"], {"default": "graph", "tooltip": "Experimental: allocations uses native AIMDO allocation recording for fixed decode segments; graph additionally captures and replays recurrent blocks and stateless MLP tails. Requires dynamic VRAM, preallocated cache, whole expert banks, hyper fusion and auto experts. No reload when changed."}),
            "decode_graph_group_size": ("INT", {"default":4,"min":1,"max":16,"step":1,"tooltip":"Maximum consecutive non-PLE layers in a native CUDA graph. With QSA graphs enabled, groups can include one indexed-attention layer. Native memory headroom may reduce the group size."}),
            "decode_deltanet": (["reference","fla"], {"default":"fla","tooltip":"Use validated Flash Linear Attention fused single-token DeltaNet recurrence. Falls back to reference when unavailable or numerical validation fails."}),
            "decode_qsa_graph": ("BOOLEAN", {"default":True,"tooltip":"Capture indexed-attention layers using fixed-capacity QSA storage and mixed-layer graphs. Direct indexed attention is selected only after parity and speed checks. Requires graph mode, preallocated cache and SDPA."}),
            "decode_qsa_precision": (["legacy","static_upstream","static_sdpa","static_uncompiled","compensated","fp32"], {"default":"legacy","tooltip":"Experimental QSA comparison. Legacy uses automatic BF16 indexed attention; static_upstream keeps upstream attention; static_sdpa uses the same static wrapper with SDPA; compensated uses two tensor-core products; fp32 uses IEEE FP32 probability/value multiplication. Explicit precision modes may be slower."}),
            "decode_shared_quant": (["auto","native","shared"], {"default":"auto","tooltip":"Native disables shared decode projections; shared requests shared activation quantization even when the timing gate rejects it, retaining exact parity checks; auto uses existing timing selection."}),
            "decode_direct": ("BOOLEAN", {"default":True,"tooltip":"Allow direct single-token decoder execution. Disable to isolate graph replay from the direct model forward path."}),
            "kernel_tuning": (["legacy","robust"], {"default":"legacy","tooltip":"Robust uses repeated median event measurements and separate tuning decisions. Does not create temporary graphs with the async allocator."}),
            "decode_fast_sampling": ("BOOLEAN", {"default":False,"tooltip":"Avoid unnecessary full-vocabulary copies in ordinary decoding. Greedy unpenalized BF16/FP16 logits use direct argmax."}),
            "decode_fast_ple": ("BOOLEAN", {"default":False,"tooltip":"Optimize small decoded CPU row lookups and single-table PLE packing without changing lookup IDs or cache contents."}),
            "host_embedding_mode": (["auto", "mapped", "ram", "lazy"], {"default": "auto", "tooltip": "Auto uses reclaimable native AIMDO host blocks when supported, with mapped fallback for uncommitted blocks. Mapped retains checkpoint-backed storage. Lazy keeps native host bookkeeping but skips eager population. RAM requires full host residency; embedding storage is not CUDA-pinned."}),
        }}

    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("clip",)
    FUNCTION = "load_clip"
    CATEGORY = "Native LLM API/Qwen4"
    DESCRIPTION = "Load a native converted Qwen4 checkpoint with explicit per-workflow VRAM, cache, expert page, MTP and profiling settings. No environment variables required."

    @classmethod
    def IS_CHANGED(cls, clip_name, **kwargs):
        import folder_paths
        p = Path(checkpoint_path(folder_paths, clip_name))
        st = p.stat()
        return (str(p), st.st_size, st.st_mtime_ns)

    def load_clip(self, clip_name, vram_mode, cache_mode, expert_page_size,
                  mtp_override, prefill_chunk_size, profile_decode, expert_execution="auto",
                  ple_convolution="auto", qsa_attention="sdpa", layer_prefetch=False, hyper_fusion=True,
                  ple_batch_lookup=True, profile_prefill=False, host_embedding_mode="auto", decode_engine="graph",
                  prefill_gemm="tuned", prefill_row_cache="normal", prefill_pipeline=True,
                  prefill_shared_quant=True, prefill_deltanet="fla", decode_graph_group_size=4, decode_qsa_graph=True, decode_deltanet="fla",
                  decode_qsa_precision="legacy", kernel_tuning="legacy",
                  decode_fast_sampling=False, decode_fast_ple=False,
                  decode_shared_quant="auto", decode_direct=True):
        import folder_paths
        from .loader import maybe_load
        settings = validate_settings(vram_mode, cache_mode, expert_page_size,
                                     mtp_override, prefill_chunk_size, profile_decode,
                                     expert_execution, ple_convolution, qsa_attention, layer_prefetch, hyper_fusion,
                                     ple_batch_lookup, profile_prefill, host_embedding_mode, decode_engine, prefill_gemm, prefill_row_cache, prefill_pipeline,
                                     prefill_shared_quant, prefill_deltanet, decode_graph_group_size, decode_qsa_graph, decode_deltanet,
                                     decode_qsa_precision,kernel_tuning,decode_fast_sampling,decode_fast_ple,
                                     decode_shared_quant,decode_direct)
        path = checkpoint_path(folder_paths, clip_name)
        if "." in __package__:
            from ..shared_clip_cache import shared_clip_cache
        else:
            from shared_clip_cache import shared_clip_cache
        structural, execution = split_execution_settings(settings)
        embeddings = folder_paths.get_folder_paths("embeddings")
        clip = shared_clip_cache.load_configured_qwen4(
            path, embeddings, structural,
            lambda: maybe_load({"ckpt_paths": [path],
                               "embedding_directory": embeddings,
                               "model_options": {"qwen4_settings": structural}}))
        if clip is None:
            raise ValueError("Qwen4 CLIP Loader requires a recognized converted Qwen4 checkpoint")
        if execution["cache_mode"] == "paged" and not clip.patcher.is_dynamic():
            raise RuntimeError("Paged cache requires native dynamic VRAM")
        clip._qwen4_execution_options = execution
        return (clip,)
