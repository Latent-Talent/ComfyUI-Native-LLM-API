"""Native ComfyUI memory policy for Qwen4. No global patches to ComfyUI.

AIMDO pages cast-aware immutable weights. Small reference parameters that
are read directly (including convolution kernels) remain device-resident.
CPU embedding tables and mutable Transformers cache state are deliberately
not disguised as pageable immutable weights.
"""
import gc
import json
import logging
import os
import weakref
from contextlib import contextmanager

import torch
from torch import nn

LOG = logging.getLogger("native_llm_api.qwen4.residency")
GIB = 1 << 30


def choose_mode(device, requested, aimdo, core_is_dynamic, bank_castable):
    requested = str(requested).lower()
    if requested not in ("auto", "dynamic", "full"):
        raise ValueError("QWEN4_VRAM_MODE must be auto, dynamic or full")
    if requested == "full":
        return "full"
    available = device.type == "cuda" and aimdo and core_is_dynamic and bank_castable
    if available:
        return "dynamic"
    if requested == "dynamic":
        raise RuntimeError("Qwen4 dynamic VRAM requires CUDA, active AIMDO and a ComfyUI "
                           "dynamic patcher with cast-aware MoEExperts; update ComfyUI "
                           "or select QWEN4_VRAM_MODE=full")
    return "full"


def select_mode(device, ops, requested=None):
    import comfy.memory_management as memory
    import comfy.model_patcher as mp
    import comfy.ops
    core = getattr(mp, "CoreModelPatcher", mp.ModelPatcher)
    dynamic = getattr(mp, "ModelPatcherDynamic", None)
    core_is_dynamic = isinstance(dynamic, type) and issubclass(core, dynamic)
    bank = getattr(ops, "MoEExperts", None)
    bank_castable = (bank is not None and hasattr(bank, "comfy_cast_weights")
                     and callable(getattr(bank, "_cast_bank", None))
                     and callable(getattr(bank, "expert_linear", None))
                     and hasattr(comfy.ops, "CastBiasWeightContext"))
    wanted = requested or os.environ.get("QWEN4_VRAM_MODE", "auto")
    aimdo = bool(getattr(memory, "aimdo_enabled", False))
    mode = choose_mode(device, wanted, aimdo, core_is_dynamic, bank_castable)
    if str(wanted).lower() == "auto" and mode == "full":
        LOG.info("Qwen4 dynamic auto-selection unavailable: device=%s aimdo=%s core_dynamic=%s bank_castable=%s",
                 device, aimdo, core_is_dynamic, bank_castable)
    return mode


def expert_chunk_size(mode, requested=None):
    if mode != "dynamic":
        return 0
    count = int(os.environ.get("QWEN4_EXPERT_PAGE_SIZE", "16") if requested is None else requested)
    if not 1 <= count <= 256:
        raise ValueError("QWEN4_EXPERT_PAGE_SIZE must be between 1 and 256")
    return count


def slice_expert_state(state, count, first, last):
    """Zero-copy expert-axis slicing of the v2 canonical checkpoint format."""
    if not 0 <= first < last <= count:
        raise ValueError("Invalid expert page")
    if first == 0 and last == count:
        return dict(state)
    result = {}
    for name, value in state.items():
        if name == "comfy_quant":
            cfg = json.loads(value.cpu().numpy().tobytes())
            if cfg.get("num_experts") != count:
                raise ValueError("Qwen4 expert metadata count mismatch")
            cfg["num_experts"] = last - first
            result[name] = torch.tensor(list(json.dumps(cfg, separators=(",", ":")).encode()),
                                        dtype=torch.uint8)
        elif name == "weight_codebook":
            result[name] = value
        elif name in ("weight", "weight_scale", "weight_s_rel", "weight_s_channel", "bias"):
            if not value.ndim or value.shape[0] != count:
                raise ValueError("Qwen4 expert-axis mismatch: " + name)
            result[name] = value[first:last]
        else:
            raise ValueError("Unsupported Qwen4 expert page component: " + name)
    return result


def embedding_backing_bytes(model):
    """Logical CPU/mmap tensor storage, not a claim of physical resident RSS."""
    from .memory import CPUEmbeddingTable, ShardedCPUEmbedding
    seen = set()
    total = 0
    for module in model.modules():
        table = getattr(module, "table", None)
        tables = table.tables if isinstance(table, ShardedCPUEmbedding) else (table,)
        for item in tables:
            if not isinstance(item, CPUEmbeddingTable):
                continue
            for tensor in (item.weight, item.scale):
                if tensor is None:
                    continue
                # A safetensors view may share a larger file mapping. Count
                # only the table's logical tensor bytes, not the entire mmap.
                key = (tensor.data_ptr(), tensor.nbytes)
                if key not in seen:
                    seen.add(key)
                    total += tensor.nbytes
    return total


def _accounting_on_clone(old, new):
    attach_host_accounting(new)


def attach_host_accounting(patcher):
    """Expose backing-table bytes to consumers of loaded_ram_size.

    Do not inflate model_size/loaded_size: those drive real VRAM scheduling.
    No reference cycle and no mutation of a ComfyUI class or global function.
    """
    ref = weakref.ref(patcher)
    native = getattr(type(patcher), "loaded_ram_size", None)
    native_unload = getattr(type(patcher), "partially_unload_ram", None)

    def get_store(p):
        return getattr(getattr(p.model,"transformer",None),"_qwen4_native_store",None)

    def loaded_ram_size():
        p = ref()
        if p is None:
            return 0
        base = native(p) if callable(native) else 0
        store=get_store(p)
        # Only committed unregistered host storage is reported for native
        # tables. Logical mmap size is not a claim of resident RAM.
        return base + (store.committed if store is not None
                       else int(getattr(p.model, "host_embedding_bytes", 0)))

    def partially_unload_ram(requested,*args,**kwargs):
        p=ref()
        if p is None:
            return 0
        freed=native_unload(p,requested,*args,**kwargs) if callable(native_unload) else 0
        store=get_store(p)
        subsets=kwargs.get("subsets",args[0] if args else None)
        # Treat PLE as regular host weights, not CUDA registrations or fast
        # transfer buffers. Respect the native caller's eviction tier.
        if store is not None and (subsets is None or "weights" in subsets):
            freed+=store.release(requested-freed)
        return freed

    patcher.loaded_ram_size = loaded_ram_size
    if get_store(patcher) is not None and callable(native_unload):
        patcher.partially_unload_ram=partially_unload_ram
    if hasattr(patcher, "set_attachments"):
        patcher.set_attachments("qwen4_host_backing_bytes",
                                int(getattr(patcher.model, "host_embedding_bytes", 0)))
    # Native patcher clones may be made by device selectors independently of
    # CLIP.clone. Reinstall the per-instance accounting on those clones too.
    if hasattr(patcher, "add_callback_with_key") and hasattr(patcher, "remove_callbacks_with_key"):
        from comfy.model_patcher import CallbacksMP
        if hasattr(CallbacksMP, "ON_CLONE"):
            patcher.remove_callbacks_with_key(CallbacksMP.ON_CLONE, "qwen4_host_accounting")
            patcher.add_callback_with_key(CallbacksMP.ON_CLONE, "qwen4_host_accounting",
                                         _accounting_on_clone)


def cache_reservation(config, length, dtype, speculative=False):
    """Conservative KV, compressed index, recurrent, PLE and rollback budget.

    This is a reservation for the memory manager, not a hard allocation.
    The reference cache grows on the execution device during each request.
    """
    length = max(1, int(length))
    item = torch.empty((), dtype=dtype).element_size()
    layer_types = list(config.layer_types)
    indexed = layer_types.count("indexed_attention")
    linear = layer_types.count("linear_attention")
    h = int(config.hidden_size)
    kv_heads = int(config.num_key_value_heads)
    head = int(config.head_dim)
    kv = indexed * length * 2 * kv_heads * head * item
    ratio = max(1, int(getattr(config, "indexer_compress_ratio", 1) or 1))
    index_dim = int(getattr(config, "indexer_head_dim", head) or head)
    # Include keys and the raw partial group (key + cos/sin).
    index = indexed * (((length + ratio - 1) // ratio + 1) * index_dim
                       + ratio * (index_dim + 2 * head)) * item
    kh = int(getattr(config, "linear_key_head_dim", head))
    vh = int(getattr(config, "linear_value_head_dim", head))
    nk = int(getattr(config, "linear_num_key_heads", kv_heads))
    nv = int(getattr(config, "linear_num_value_heads", kv_heads))
    kernel = int(getattr(config, "linear_conv_kernel_dim", 4))
    recurrent = linear * nv * kh * vh * 4
    conv = linear * (2 * nk * kh + nv * vh) * kernel * item
    ple = len(getattr(config, "ple_layer_ids", None) or [])
    ngram = int(getattr(config, "ngram_size", 3))
    dilation = max(0, int(getattr(config, "ple_conv_kernel_size", 4)) - 1) * ngram
    conv += ple * (int(getattr(config, "hc_count", 1)) * h * dilation * item + ngram * 8)
    if speculative:
        # Recurrent snapshots plus one draft attention layer.
        recurrent *= 3
        kv += length * 2 * kv_heads * head * item
        index += ((length + ratio - 1) // ratio + ratio * 3) * index_dim * item
    return int(1.25 * (kv + index + recurrent + conv))


def cache_storage_bytes(cache):
    """Deduplicate actual tensor storage, including QSA and rollback state."""
    seen = set()
    totals = {}
    def visit(value):
        if torch.is_tensor(value):
            if value.is_meta:
                return
            storage = value.untyped_storage()
            key = (str(value.device), storage.data_ptr(), storage.nbytes())
            if key not in seen:
                seen.add(key)
                device = str(value.device)
                totals[device] = totals.get(device, 0) + storage.nbytes()
        elif isinstance(value, dict):
            for v in value.values():
                visit(v)
        elif isinstance(value, (tuple, list)):
            for v in value:
                visit(v)
    for layer in getattr(cache, "layers", ()):
        visit(vars(layer))
    return totals


def log_cache_storage(label, cache):
    sizes = cache_storage_bytes(cache)
    LOG.info("Qwen4 %s ordinary cache storage (MiB): %s", label,
             {k: round(v / (1 << 20), 2) for k, v in sizes.items()})
    backing = getattr(cache, "_qwen4_managed_backing", None)
    if backing is not None:
        LOG.info("Qwen4 %s writable cache: %.2f/%.2f MiB resident/capacity",
                 label, backing.patcher.loaded_size() / (1 << 20),
                 backing.patcher.model_size() / (1 << 20))


def assert_execution_ready(model, device, dynamic):
    """A pageable weight can stay on CPU; direct-read state may not."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    bad = []
    for name, module in model.named_modules():
        castable = dynamic and bool(getattr(module, "comfy_cast_weights", False))
        for key, tensor in module.named_parameters(recurse=False):
            if castable and key in ("weight", "bias"):
                continue
            if tensor.device != device:
                bad.append(name + "." + key)
        for key, tensor in module.named_buffers(recurse=False):
            if tensor.device != device:
                bad.append(name + "." + key)
    if bad:
        raise RuntimeError("Qwen4 direct-access tensors not resident on execution device: "
                           + ", ".join(bad[:8]) + "; use QWEN4_VRAM_MODE=full or update ComfyUI")


def prompt_pin_state(patcher):
    """Both native ComfyUI prompt-ownership APIs; unknown is protected."""
    state=getattr(patcher.model,"dynamic_pins",{}).get(patcher.load_device)
    if not isinstance(state,dict):
        return None
    if "prompt_refs" in state:
        return bool(state["prompt_refs"])
    if "current_prompt" in state:
        return bool(state["current_prompt"])
    return None


@contextmanager
def prompt_lease(patcher):
    """Balance our own prompt reference without clearing ComfyUI's lease."""
    if not patcher.is_dynamic():
        yield
        return
    acquire=getattr(patcher,"acquire_prompt_ref",None)
    release=getattr(patcher,"release_prompt_ref",None)
    legacy=getattr(patcher,"set_in_use_by_current_prompt",None)
    if callable(acquire) and callable(release):
        acquire()
        try:
            yield
        finally:
            release()
    elif callable(legacy):
        before=prompt_pin_state(patcher)
        legacy(True)
        try:
            yield
        finally:
            legacy(bool(before))
    else:
        yield


def reclaim_native_headroom(mm,device,target,protected=(),*,stage="admission",before=None):
    """Bounded reclamation using ComfyUI's own eviction and allocator APIs.

    Do not disturb current-prompt models, requested clones/dependencies, or
    unknown ownership. Try allocator cleanup even when no model is eligible.
    Never assume reported bytes were actually released.
    """
    if before is None:
        before=int(mm.get_free_memory(device))
    if before>=target or getattr(mm,"DISABLE_SMART_MEMORY",False):
        return before,0
    if not callable(getattr(mm,"free_memory",None)):
        return before,0
    # A previous graph/cache may have left unreachable Python cycles or a
    # large unused async allocator pool. This runs only under memory pressure
    # outside graph capture, not per token.
    cleanup=getattr(mm,"soft_empty_cache",None)
    if callable(cleanup):
        gc.collect()
        cleanup()
        available=int(mm.get_free_memory(device))
    else:
        available=before
    keep=[]
    candidates=[]
    inventory=[]
    for entry in list(getattr(mm,"current_loaded_models",())):
        p=entry.model
        if p is None or p.load_device!=device:
            keep.append(entry)
            continue
        requested=any(p is want or p.model is want.model or p.is_clone(want) for want in protected)
        current=prompt_pin_state(p) if p.is_dynamic() else None
        # Legacy ordinary patchers have no prompt-ref API. Only reclaim
        # those already marked unused by the native manager.
        unused=(current is False) if p.is_dynamic() else getattr(entry,"currently_used",None) is False
        loaded=int(p.loaded_size())
        eligible=not requested and unused and loaded>0
        inventory.append((type(p.model).__name__,round(loaded/GIB,3),
                          "requested" if requested else "inactive" if eligible else
                          "prompt" if current else "protected"))
        if eligible:
            candidates.append(entry)
        else:
            keep.append(entry)
    if available<target and candidates:
        mm.free_memory(target,device,keep_loaded=keep,for_dynamic=False)
    # A second read is essential; allocator/VBAR accounting can lag.
    after=int(mm.get_free_memory(device))
    LOG.info("Qwen4 VRAM lifecycle: stage=%s target=%.2f GiB available %.2f -> %.2f GiB inactive_candidates=%d models=%s",
             stage,target/GIB,before/GIB,after/GIB,len(candidates),inventory)
    return after,len(candidates)


def release_request_scratch(device,mm,*,stage="request_end"):
    """After generation/graph/cache scopes exit, trim unused allocator RAM.

    Native VBAR weight residency stays intact. Do not clear active models.
    The raw/allocator split helps distinguish a real residency deficit from
    async allocator reservations.
    """
    if torch.device(device).type!="cuda" or not torch.cuda.is_available():
        return
    if not callable(getattr(mm,"soft_empty_cache",None)):
        return
    with torch.cuda.device(device):
        before=int(mm.get_free_memory(device))
        raw,total=torch.cuda.mem_get_info(device)
        # Only pay for synchronization and cache trimming under pressure
        # or when a substantial unused allocator pool remains.
        if raw<4*GIB or before-raw>=512*(1<<20):
            gc.collect()
            mm.soft_empty_cache()
        after=int(mm.get_free_memory(device))
        raw_after,_=torch.cuda.mem_get_info(device)
        LOG.info("Qwen4 VRAM lifecycle: stage=%s available %.2f -> %.2f GiB raw %.2f -> %.2f GiB total=%.2f GiB",
                 stage,before/GIB,after/GIB,raw/GIB,raw_after/GIB,total/GIB)


def request_native_vram(patchers, scratch, mm):
    """Bounded eager reclamation of other inactive dynamic model residency.

    Native all-dynamic loading intentionally defers VBAR eviction. Qwen4
    benefits from admitting its complete working set when it fits, because
    repeated weight faults interrupt autoregressive decoding. Keep requested
    models, their dependencies, and current-prompt models protected. Do not
    force full load, clear all models, or bypass native model management.
    """
    if getattr(mm,"DISABLE_SMART_MEMORY",False):
        return
    if not all(callable(getattr(mm,n,None)) for n in
               ("get_free_memory","get_total_memory","free_memory")):
        return
    requested=list(patchers)
    for p in patchers:
        dependencies=getattr(p,"model_patches_models",None)
        if callable(dependencies):
            requested.extend(dependencies())
    requested=list({id(p.model):p for p in requested}.values())
    devices={p.load_device for p in requested}
    for device in devices:
        if torch.device(device).type!="cuda":
            continue
        group=[p for p in requested if p.load_device==device]
        if not all(p.is_dynamic() for p in group):
            continue
        reserved=getattr(mm,"extra_reserved_memory",lambda:0)()
        headroom=max(0,int(scratch))+max(0,int(reserved))
        # Do not chase impossible full residency on smaller devices.
        size=sum(int(p.model_size()) for p in group)
        remaining=sum(max(0,int(p.model_size())-int(p.loaded_size())) for p in group)
        total=int(mm.get_total_memory(device))
        target=min(total,headroom+remaining if size+headroom<=total else headroom)
        before=int(mm.get_free_memory(device))
        if before>=target:
            continue
        after,eligible=reclaim_native_headroom(mm,device,target,requested,
                                                stage="model_admission",before=before)
        LOG.info("Qwen4 native VRAM admission: target=%.2f GiB available %.2f -> %.2f GiB inactive_candidates=%d target_met=%s",
                 target/GIB,before/GIB,after/GIB,eligible,after>=target)

def load_managed(patchers, scratch):
    import comfy.model_management as mm
    patchers = list(patchers)
    if not patchers:
        return
    modes = {p.is_dynamic() for p in patchers}
    if len(modes) != 1:
        raise RuntimeError("Qwen4 joint load requires consistent patcher residency modes")
    dynamic = modes.pop()
    if dynamic:
        request_native_vram(patchers,scratch,mm)
    mm.load_models_gpu(patchers, memory_required=int(scratch), force_full_load=not dynamic)
    for p in patchers:
        assert_execution_ready(p.model, torch.device(p.load_device), dynamic)


def prepare_auxiliary(model, text_patcher):
    import comfy.model_management as mm
    import comfy.model_patcher as mp
    mm.archive_model_dtypes(model)
    cls = mp.CoreModelPatcher if text_patcher.is_dynamic() else mp.ModelPatcher
    patcher = cls(model, text_patcher.load_device, text_patcher.offload_device)
    if patcher.is_dynamic() != text_patcher.is_dynamic():
        raise RuntimeError("Qwen4 auxiliary patcher mode differs from text patcher")
    return patcher


def release_auxiliary(patcher):
    import comfy.model_management as mm
    # The caller must exit its prompt lease first. Keep every unrelated loaded model. This uses ComfyUI's normal eviction
    # path rather than moving raw tensors out from under a VBAR.
    keep = [lm for lm in mm.current_loaded_models if lm.model is not patcher]
    mm.free_memory(1e30, patcher.load_device, keep_loaded=keep)
    mm.soft_empty_cache()


@contextmanager
def managed_auxiliary(model, text_patcher, scratch, joint=False):
    patcher = prepare_auxiliary(model, text_patcher)
    try:
        with prompt_lease(patcher):
            load_managed([text_patcher, patcher] if joint else [patcher], scratch)
            yield model
    finally:
        release_auxiliary(patcher)


def castable_vision_linears(model, dtype):
    """Use native dense linear casts in vision; leave direct-read ops resident."""
    import comfy.ops
    for parent in list(model.modules()):
        for name, old in list(parent.named_children()):
            if type(old) is nn.Linear:
                new = comfy.ops.manual_cast.Linear(old.in_features, old.out_features,
                                                   bias=old.bias is not None,
                                                   device="meta", dtype=dtype)
                new.weight = old.weight
                if old.bias is not None:
                    new.bias = old.bias
                setattr(parent, name, new)


def adapt_text_direct_modules(model):
    """Cast reference norms and routers without changing their arithmetic.

    Convolution weights and DeltaNet A_log/dt_bias are read directly by the
    reference fused functions, so they must remain force-resident.
    """
    import comfy.ops
    from transformers.activations import ACT2FN
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRMSNorm, Qwen4MoeTextRMSNormGated, Qwen4MoeTextTopKRouter)
    base = comfy.ops.CastWeightBiasOp

    @contextmanager
    def weight_for(module, x):
        if module.weight.device == x.device and not getattr(module, "weight_function", ()):
            yield module.weight
        else:
            with comfy.ops.CastBiasWeightContext(
                module, input=None, dtype=module.weight.dtype, device=x.device,
                bias_dtype=x.dtype, offloadable=True) as (weight, _):
                yield weight

    class ManagedRMSNorm(Qwen4MoeTextRMSNorm, base):
        def forward(self, x):
            with weight_for(self, x) as w:
                from .decode_norm import managed_rms
                return managed_rms(self,x,w,
                    lambda:(self._norm(x.float()) * (1.0 + w.float())).type_as(x))

    class ManagedGatedRMSNorm(Qwen4MoeTextRMSNormGated, base):
        def forward(self, hidden_states, gate):
            # Keep the upstream accelerated implementation when force-resident.
            if self.weight.device == hidden_states.device and not getattr(self, "weight_function", ()):
                return super().forward(hidden_states, gate)
            dtype = hidden_states.dtype
            x = hidden_states.float()
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
            with weight_for(self, hidden_states) as w:
                x = w * x.to(dtype)
                x = x * ACT2FN[self.activation](gate.float())
                return x.to(dtype)

    class ManagedRouter(Qwen4MoeTextTopKRouter, base):
        def forward(self, hidden_states):
            x = hidden_states.reshape(-1, self.hidden_dim)
            with weight_for(self, x) as w:
                logits = torch.nn.functional.linear(x, w)
            probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
            values, indices = torch.topk(probs, self.top_k, dim=-1)
            if self.norm_topk_prob:
                values /= values.sum(dim=-1, keepdim=True)
            return logits, values.to(logits.dtype), indices

    # Reuse the exact loaded parameter; the adapters add no weights or copies.
    for parent in list(model.modules()):
        for name, old in list(parent.named_children()):
            cls = {Qwen4MoeTextRMSNorm: ManagedRMSNorm,
                   Qwen4MoeTextRMSNormGated: ManagedGatedRMSNorm,
                   Qwen4MoeTextTopKRouter: ManagedRouter}.get(type(old))
            if cls is None:
                continue
            new = cls.__new__(cls)
            nn.Module.__init__(new)
            for key in ("eps", "group_size", "variance_epsilon", "activation",
                        "top_k", "num_experts", "norm_topk_prob", "hidden_dim"):
                if hasattr(old, key):
                    setattr(new, key, getattr(old, key))
            new.weight = old.weight
            new.bias = None
            new.train(old.training)
            setattr(parent, name, new)
