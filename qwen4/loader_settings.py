"""Workflow-local Qwen4 options, independent of process environment overrides."""


def validate_settings(vram_mode, cache_mode, expert_page_size, mtp_override, prefill_chunk_size, profile_decode,
                      expert_execution="auto", ple_convolution="auto", qsa_attention="eager", layer_prefetch=False, hyper_fusion=False,
                      ple_batch_lookup=True, profile_prefill=False, host_embedding_mode="auto", decode_engine="eager",
                      prefill_gemm="baseline", prefill_row_cache="normal", prefill_pipeline=False,
                      prefill_shared_quant=False, prefill_deltanet="reference", decode_graph_group_size=1, decode_qsa_graph=False, decode_deltanet="reference",
                      decode_qsa_precision="legacy", kernel_tuning="legacy",
                      decode_fast_sampling=False, decode_fast_ple=False,
                      decode_shared_quant="auto", decode_direct=True):
    if vram_mode not in ("auto", "dynamic", "full"):
        raise ValueError("Invalid Qwen4 VRAM mode")
    if cache_mode not in ("resident", "preallocated", "paged"):
        raise ValueError("Invalid Qwen4 cache mode")
    if vram_mode == "full" and cache_mode == "paged":
        raise ValueError("Paged cache requires dynamic VRAM mode")
    if type(expert_page_size) is not int or not 1 <= expert_page_size <= 256:
        raise ValueError("Expert page size must be 1–256")
    if mtp_override not in ("node", "off", "auto", "2", "2_fla", "2_gemm", "2_fla_gemm",
                            "2_graph_recurrent","2_graph_static","2_graph_indexed","2_graph_full","2_graph_fused",
                              "2_graph_prefill","2_graph_pair_kernel","2_graph_direct","2_graph_combined",
                              "2_graph_fused_direct","2_graph_reuse","2_graph_dense","2_graph_head","2_graph_next",
                              "2_graph_guarded","2_graph_guarded_next","2_graph_hotpath","2_graph_hotpath_next",
                              "2_graph_draft_full","2_graph_draft_deferred",
                              "2_graph_reuse_down","2_graph_tensorcore","2_graph_rollback","2_graph_ple_stage","2_graph_cycle_combined",
                              "2_graph_ple_deferred","2_graph_ple_deferred_hot","2_graph_ple_deferred_bundle",
                              "block4","block8","block16","block32","lookup16","lookup32"):
        raise ValueError("Invalid MTP override")
    if type(prefill_chunk_size) is not int or not 1 <= prefill_chunk_size <= 1024:
        raise ValueError("Prefill chunk size must be 1–1024")
    if type(profile_decode) is not bool:
        raise ValueError("Profile decode must be boolean")
    if expert_execution not in ("auto", "staged", "reference"):
        raise ValueError("Invalid expert execution mode")
    if ple_convolution not in ("auto", "torch", "reference"):
        raise ValueError("Invalid PLE convolution mode")
    if qsa_attention not in ("eager", "sdpa", "sparse"):
        raise ValueError("Invalid QSA attention mode")
    if type(layer_prefetch) is not bool or type(hyper_fusion) is not bool:
        raise ValueError("Layer prefetch and HyperConnection fusion must be boolean")
    if type(ple_batch_lookup) is not bool or type(profile_prefill) is not bool:
        raise ValueError("PLE batch lookup and prefill profiling must be boolean")
    if host_embedding_mode not in ("auto", "mapped", "ram", "lazy"):
        raise ValueError("Invalid host embedding backing mode")
    if decode_engine not in ("eager", "allocations", "graph"):
        raise ValueError("Invalid Qwen4 decode engine")
    if prefill_gemm not in ("baseline","tuned") or prefill_row_cache not in ("normal","bypass"):
        raise ValueError("Invalid Qwen4 prefill optimization mode")
    if type(prefill_pipeline) is not bool:
        raise ValueError("Prefill pipeline must be boolean")
    if type(prefill_shared_quant) is not bool or prefill_deltanet not in ("reference","fla"):
        raise ValueError("Invalid Qwen4 shared projection or DeltaNet prefill mode")
    if type(decode_graph_group_size) is not int or not 1<=decode_graph_group_size<=16:
        raise ValueError("Qwen4 decode graph group size must be 1–16")
    if decode_deltanet not in ("reference","fla"):
        raise ValueError("Invalid Qwen4 DeltaNet decode mode")
    if type(decode_qsa_graph) is not bool:
        raise ValueError("Qwen4 QSA graph mode must be boolean")
    if decode_qsa_precision not in ("legacy", "static_upstream", "static_sdpa", "static_uncompiled", "compensated", "fp32"):
        raise ValueError("Invalid Qwen4 QSA precision")
    if kernel_tuning not in ("legacy","robust"):
        raise ValueError("Invalid Qwen4 kernel tuning policy")
    if type(decode_fast_sampling) is not bool or type(decode_fast_ple) is not bool:
        raise ValueError("Qwen4 decode optimizations must be boolean")
    if decode_shared_quant not in ("auto","native","shared") or type(decode_direct) is not bool:
        raise ValueError("Invalid Qwen4 decode projection or direct mode")
    return dict(decode_shared_quant=decode_shared_quant,decode_direct=decode_direct,
                decode_qsa_precision=decode_qsa_precision,kernel_tuning=kernel_tuning,
                decode_fast_sampling=decode_fast_sampling,decode_fast_ple=decode_fast_ple,
                vram_mode=vram_mode, cache_mode=cache_mode, expert_page_size=expert_page_size,
                mtp_override=mtp_override, prefill_chunk_size=prefill_chunk_size,
                profile_decode=profile_decode, expert_execution=expert_execution,
                ple_convolution=ple_convolution, qsa_attention=qsa_attention,
                layer_prefetch=layer_prefetch, hyper_fusion=hyper_fusion,
                ple_batch_lookup=ple_batch_lookup, profile_prefill=profile_prefill,
                host_embedding_mode=host_embedding_mode, decode_engine=decode_engine,
                prefill_gemm=prefill_gemm, prefill_row_cache=prefill_row_cache,
                prefill_pipeline=prefill_pipeline, prefill_shared_quant=prefill_shared_quant,
                prefill_deltanet=prefill_deltanet, decode_graph_group_size=decode_graph_group_size, decode_qsa_graph=decode_qsa_graph, decode_deltanet=decode_deltanet)


STOCK_MTP_MODE="2_graph_ple_stage"
STOCK_LEGACY_ENV=("QWEN4_CACHE_MODE","QWEN4_EXPERT_PAGE_SIZE","QWEN4_PROFILE_DECODE")


def stock_performance_settings():
    """Native fast_pair_ple profile (109.54 verified steady t/s); MTP is request-controlled."""
    return validate_settings(vram_mode="auto",cache_mode="preallocated",
        expert_page_size=256,mtp_override="node",prefill_chunk_size=1024,
        profile_decode=False,expert_execution="auto",ple_convolution="auto",
        qsa_attention="sdpa",layer_prefetch=False,hyper_fusion=True,
        ple_batch_lookup=True,profile_prefill=False,host_embedding_mode="auto",
        decode_engine="graph",prefill_gemm="tuned",prefill_row_cache="normal",
        prefill_pipeline=True,prefill_shared_quant=True,prefill_deltanet="fla",
        decode_graph_group_size=4,decode_qsa_graph=True,decode_deltanet="fla",
        decode_qsa_precision="legacy",kernel_tuning="robust",
        decode_fast_sampling=True,decode_fast_ple=True,
        decode_shared_quant="auto",decode_direct=True)


def stock_mtp_requested(requested):
    """Stock Generate Text's two-token option is a policy, not a legacy engine.

    Explicit experimental modes on the separate Qwen4 loader are untouched.
    """
    return requested is True or requested in ("auto", "2", 2)


def stock_auto_mtp(requested, *, dynamic, device_type, allocator, max_length,
                   has_mtp, do_sample, repetition_penalty, presence_penalty,
                   media=False, profiling=False):
    """Select the record-setting pair path for native CUDA text generation.

    Target sampling remains authoritative for sampled/penalized requests;
    the greedy-only batched output-head shortcut stays disabled for them.
    Their acceptance and throughput are not established by the greedy test.
    """
    if not stock_mtp_requested(requested):
        return requested,"explicit request"
    if not dynamic or device_type!="cuda" or allocator not in ("native","cudaMallocAsync"):
        return "off","dynamic CUDA with supported allocator required"
    if not has_mtp or profiling:
        return "off","MTP head unavailable or profiling"
    if max_length<128:
        return "off","short generation; avoid graph setup overhead"
    sampled=do_sample or not (repetition_penalty<=0 or repetition_penalty==1) or presence_penalty!=0
    if media:
        return STOCK_MTP_MODE,"multimodal pair path with vision-conditioned draft prefill; GPU parity/throughput unvalidated"
    if allocator=="cudaMallocAsync":
        # Kernel tuning uses eager CUDA events rather than temporary timing
        # graphs on this allocator. The pair mode retains guarded capture.
        return STOCK_MTP_MODE,("cudaMallocAsync pair path with requested target sampling/penalties; sampled throughput unvalidated"
                              if sampled else "cudaMallocAsync pair path; native-allocator record not guaranteed")
    if sampled:
        return STOCK_MTP_MODE,"native pair path with requested target sampling/penalties; sampled throughput unvalidated"
    return STOCK_MTP_MODE,"record-setting native greedy profile"


def resolve_settings(explicit, mode, forced=False):
    if explicit is None:
        import os
        if mode=="dynamic" and not any(k in os.environ for k in STOCK_LEGACY_ENV):
            return stock_performance_settings()
        return {}
    result = validate_settings(**explicit)
    if result["cache_mode"] == "paged" and mode != "dynamic":
        if forced:
            # ComfyUI's non-dynamic delegate must remain executable.
            result["cache_mode"] = "resident"
        else:
            raise RuntimeError("Paged cache requested but native dynamic VRAM is unavailable")
    return result


def override_mtp(args, kwargs, mode):
    if mode == "node":
        return args, kwargs
    kwargs = dict(kwargs)
    if len(args) > 9:
        args = (*args[:9], mode, *args[10:])
        kwargs.pop("mtp", None)
    else:
        kwargs["mtp"] = mode
    return args, kwargs


# Only request-local flags that do not change weights, hooks, config, or model
# construction. Structural flags remain part of the loader identity.
_EXECUTION_DEFAULTS = dict(cache_mode="resident", mtp_override="node",
                           prefill_chunk_size=256, profile_decode=False,
                           profile_prefill=False, decode_engine="eager", prefill_gemm="baseline",
                           prefill_row_cache="normal", prefill_pipeline=False,
                           prefill_shared_quant=False, prefill_deltanet="reference", decode_graph_group_size=1, decode_qsa_graph=False, decode_deltanet="reference",
                           decode_qsa_precision="legacy",kernel_tuning="legacy",
                           decode_fast_sampling=False,decode_fast_ple=False,
                           decode_shared_quant="auto",decode_direct=True)


def split_execution_settings(settings):
    execution = {k: settings.get(k,v) for k,v in _EXECUTION_DEFAULTS.items()}
    structural = {**settings, **_EXECUTION_DEFAULTS}
    return structural, execution


from contextlib import contextmanager


@contextmanager
def scoped_execution_options(runtime, options, dynamic):
    unknown = set(options) - set(_EXECUTION_DEFAULTS)
    if unknown:
        raise ValueError("Unsupported Qwen4 execution override: " + str(unknown))
    saved = {k: getattr(runtime,k) for k in options}
    try:
        for k,v in options.items():
            # ComfyUI can delegate a dynamic CLIP clone to full residency.
            # Such a delegate must use ordinary resident cache storage.
            if k == "cache_mode" and v == "paged" and not dynamic:
                v = "resident"
            setattr(runtime,k,v)
        from .optimization_policy import execution_policy
        with execution_policy(getattr(runtime,"kernel_tuning","legacy"),
                              getattr(runtime,"decode_fast_ple",False),
                              getattr(runtime,"decode_shared_quant","auto")):
            yield
    finally:
        for k,v in saved.items():
            setattr(runtime,k,v)
