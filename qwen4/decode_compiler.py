"""Request-scoped native Comfy allocation/CUDA graph execution for Qwen4.

Capture fixed-shape recurrent decoder layers and stateless MLP tails, not
the growing QSA history or host embedding lookups. Native Comfy owns the
allocation recorder, VBAR leases, signatures, capture stream and graph
replay. The graph is never retained across requests or patcher changes.

Only persistent caller-owned input/output buffers and initialized recurrent
cache tensors cross graph boundaries. First capture is checked against
ordinary execution on the same input and, for recurrent layers, same state.
"""
import inspect
import logging
import os
import threading
from collections import Counter
from contextlib import contextmanager
from types import MethodType
import torch

LOG = logging.getLogger("native_llm_api.qwen4.compiler")


def recurrent_tensors(cache, index, device):
    if cache is None or cache.is_recording_past(index):
        return ()
    layer = cache.layers[index]
    tensors = (cache.get_conv_state(index, state_idx=0),
               cache.get_recurrent_state(index, state_idx=0),
               getattr(layer, "cumulative_length_linear", None))
    if not all(torch.is_tensor(t) and t.device == device for t in tensors):
        return ()
    return (*tensors,*getattr(layer,"_qwen4_pair_buffers",()))


def tensor_identity(tensors):
    return tuple((t.data_ptr(), tuple(t.shape), t.dtype, t.device) for t in tensors)


def state_copies(tensors):
    return tuple(t.clone() for t in tensors)


def restore_state(tensors, values):
    for t, v in zip(tensors, values):
        t.copy_(v)


def check_outputs(actual, expected, actual_states, expected_states):
    torch.testing.assert_close(actual, expected, rtol=.01, atol=.003)
    for a, b in zip(actual_states, expected_states):
        if a.is_floating_point():
            torch.testing.assert_close(a,b,rtol=.01,atol=.003)
        else:
            torch.testing.assert_close(a,b,rtol=0,atol=0)


class _AllocationContext:
    """Kitchen's native pause is not nesting-aware. Keep it paused outside
    our recorded segments, including during eager parity checks and QSA."""
    def __init__(self, compiler, prior):
        self.compiler=compiler
        self.prior=prior
        self.thread=threading.get_ident()
        self.depth=0

    def __enter__(self):
        if threading.get_ident()!=self.thread:
            return self.prior.__enter__()
        self.depth+=1
        if self.depth==1:
            self.compiler._recorder.pause()
        return self

    def __exit__(self,*args):
        if threading.get_ident()!=self.thread:
            return self.prior.__exit__(*args)
        self.depth-=1
        if self.depth==0 and args[0] is None:
            if self.compiler.recording_segment:
                self.compiler._recorder.resume()
            else:
                self.compiler._recorder.pause()
        return False


def recurrent_groups(layers, limit):
    """Partition only contiguous recurrent, non-PLE layers.

    Attention and PLE are hard boundaries. Never pad a group with a layer
    whose forward reads dynamic token positions or host-prepared rows.
    """
    groups={}
    current=[]
    def flush():
        if len(current)>1:
            groups[current[0]]=tuple(current)
        current.clear()
    for i,layer in enumerate(layers):
        if layer.layer_type!="linear_attention" or getattr(layer,"ple",None) is not None:
            flush()
            continue
        current.append(i)
        if len(current)>=limit:
            flush()
    flush()
    return groups


def mixed_groups(layers, limit, multi_qsa=False):
    """Partition contiguous static-cache decoder units.

    PLE remains a hard boundary. Larger spans can contain multiple indexed
    layers only when requested; try_mixed verifies each one's static cache and
    includes every state tensor in the existing capture/replay parity guard.
    """
    groups={}
    current=[]
    has_qsa=False
    def flush():
        nonlocal has_qsa
        if len(current)>1:
            groups[current[0]]=tuple(current)
        current.clear()
        has_qsa=False
    for i,layer in enumerate(layers):
        kind=layer.layer_type
        if getattr(layer,"ple",None) is not None or kind not in (
                "linear_attention","indexed_attention"):
            flush()
            continue
        if kind=="indexed_attention" and has_qsa and not multi_qsa:
            flush()
        current.append(i)
        has_qsa=has_qsa or kind=="indexed_attention"
        if len(current)>=limit:
            flush()
    flush()
    return groups


def decode_span(configured):
    """Expand the maximum-span setting, not explicit small-group choices."""
    if configured < 4:
        return configured
    try:
        return max(configured,min(16,int(os.environ.get("QWEN4_DECODE_GRAPH_SPAN","8"))))
    except ValueError:
        return configured


def admitted_group_size(requested, available_bytes):
    """Conservative per-request headroom heuristic, not a VRAM guarantee.

    Native VBAR still controls actual pinning/eviction. Do not reserve
    or consume spare VRAM just to make the usage meter read higher.
    """
    extra_per_layer=512<<20
    return max(1,min(requested,1+max(0,int(available_bytes))//extra_per_layer))


class Segment:
    def __init__(self, layer, x, kind, tensors, roots=None, inputs=(),output_like=None):
        # The proxy owns only compiler metadata. Use the real decoder unit as
        # the queue root; its _v_block describes all managed weight addresses.
        self.proxy = torch.nn.Module()
        self.proxy._v_block = layer._v_block
        self.layer = layer
        self.roots = tuple(roots) if roots is not None else (layer,)
        self.block_ids = tuple(root._v_block for root in self.roots)
        self.kind = kind
        self.x = torch.empty_like(x)
        self.y = torch.empty_like(x if output_like is None else output_like)
        self.state_id = tensor_identity(tensors)
        self.inputs = tuple(torch.empty_like(t) for t in inputs)
        self.input_specs = tuple((tuple(t.shape),t.dtype,t.device) for t in inputs)
        self.disabled = False
        self.verified = False
        self.validation_passes = 0
        self.calls = 0
        self.replays = 0
        self.captures = 0
        self.queue = None


class DecodeCompiler:
    def __init__(self, runtime, device, dynamic, pair_mode=False):
        self.pair_mode=pair_mode
        self.warmup_steps=2
        self.runtime = runtime
        self.device = device
        self.mode = runtime.decode_engine
        configured = getattr(runtime,"decode_graph_group_size",1)
        self.group_size = decode_span(configured) if self.mode=="graph" else 1
        self.direct_calls = 0
        self.direct_skipped = 0
        self.direct_probed = False
        self.direct_verified = False
        self.direct_enabled = getattr(runtime,"decode_direct",True) and os.environ.get("QWEN4_DIRECT_DECODE","auto").lower() not in ("0","off","false")
        self.qsa_enabled = False
        self.attention_originals=[]
        self.attention_selector=None
        self.groups = {}
        self.mixed = {}
        self.completed = {}
        self.forward_methods = {}
        self.module_walks = {}
        self.admission_logged = False
        self.enabled = False
        self.active = False
        self.inside = False
        self.recording_segment = False
        self.segments = {}
        self.skips = Counter()
        self.originals = []
        self.steps = 0
        self.owned = False
        self.native = None
        self._recorder = None
        if self.mode == "eager":
            return
        if not dynamic or device.type != "cuda":
            LOG.info("Qwen4 compiler: native dynamic CUDA residency required; using eager")
            return
        if runtime.cache_mode != "preallocated" or not runtime.hyper_fusion or runtime.layer_prefetch:
            LOG.info("Qwen4 compiler: requires preallocated cache, hyper_fusion=true, layer_prefetch=false; using eager")
            return
        if runtime.expert_execution != "auto" or runtime.expert_page_size != 256:
            LOG.info("Qwen4 compiler: requires auto grouped experts and whole expert banks; using eager")
            return
        try:
            import comfy.model_prefetch as native
            import comfy.model_management as mm
        except ImportError:
            LOG.info("Qwen4 compiler: native model compiler unavailable; using eager")
            return
        required = ("malloc_graph_enabled","malloc_graph_begin","malloc_graph_end",
                    "cleanup_malloc_graph","prefetch_queue_pop","cleanup_prefetched_modules",
                    "MALLOC_GRAPHS","GRAPH_WARMED_MODULES")
        if (not all(hasattr(native,name) for name in required)
                or not native.malloc_graph_enabled(device)
                or not getattr(mm,"NUM_STREAMS",0)
                or not mm.device_supports_non_blocking(device)
                or (self.mode == "graph" and getattr(getattr(mm,"args",None),"disable_cuda_graphs",False))
                or threading.get_ident() in native.MALLOC_GRAPHS):
            LOG.info("Qwen4 compiler: native APIs disabled, busy or incompatible; using eager")
            return
        try:
            signature=inspect.signature(native.prefetch_queue_pop)
            if not {"core","enable_graph","malloc_scope"}.issubset(signature.parameters):
                LOG.info("Qwen4 compiler: incompatible native prefetch signature; using eager")
                return
            from comfy_kitchen.allocation import allocation_context, set_allocation_context
        except (ImportError,ValueError,TypeError):
            LOG.info("Qwen4 compiler: native Kitchen allocation context unavailable; using eager")
            return
        self.get_allocation_context=allocation_context
        self.set_allocation_context=set_allocation_context
        self.native = native
        self.mm = mm
        self.enabled = True

    def __enter__(self):
        if not self.enabled:
            return self
        layers=self.runtime.transformer.layers
        self.groups=recurrent_groups(layers,self.group_size)
        self.forward_methods={i:layer.forward for i,layer in enumerate(layers)}
        for index, layer in enumerate(layers):
            original = self.forward_methods[index]
            # Preserve instance-local hyper fusion and remove only our wrapper.
            old = vars(layer).get("forward")
            had = "forward" in vars(layer)
            self.originals.append((layer,had,old))
            layer._qwen4_decode_compiler = self
            def wrapped(mod, hidden_states, *args, _original=original, _index=index, **kwargs):
                if self.active and not self.inside and _index in self.completed:
                    # The leader already ran this layer with the same input
                    # chain/cache. Never silently skip an unexpected call.
                    result,cache=self.completed.pop(_index)
                    if hidden_states is not result or kwargs.get("cache") is not cache:
                        raise RuntimeError("Qwen4 grouped decode layer order changed")
                    return hidden_states
                if (self.active and not self.inside and self.qsa_enabled
                        and _index in getattr(self,"mixed",{}) and not args
                        and kwargs.get("conv_mask") is None):
                    result=self.try_mixed(self.mixed[_index],hidden_states,kwargs)
                    if result is not None:
                        return result
                if (self.active and not self.inside and mod.layer_type == "linear_attention"
                        and getattr(mod,"ple",None) is None
                        and kwargs.get("conv_mask") is None
                        and not kwargs.get("output_attentions",False)):
                    cache=kwargs.get("cache")
                    group=self.groups.get(_index)
                    if group is not None and not args:
                        result=self.try_group(group,hidden_states,kwargs)
                        if result is not None:
                            return result
                    states=recurrent_tensors(cache,_index,self.device)
                    if states:
                        return self.run(mod, hidden_states, "recurrent",
                            lambda x:_original(x,*args,**kwargs), states)
                if (self.active and not self.inside and self.qsa_enabled
                        and mod.layer_type=="indexed_attention" and getattr(mod,"ple",None) is None
                        and not args and kwargs.get("conv_mask") is None):
                    result=self.try_qsa(mod,_index,hidden_states,kwargs,_original)
                    if result is not None:
                        return result
                return _original(hidden_states,*args,**kwargs)
            layer.forward = MethodType(wrapped,layer)
        LOG.info("Qwen4 compiler: %s, recurrent group limit=%d groups=%s",
                 self.mode,self.group_size,list(self.groups.values()))
        return self

    def reclaim_graph_headroom(self,target,stage):
        from .residency import reclaim_native_headroom
        options=getattr(self.runtime,"options",{})
        ref=options.get("qwen4_patcher")
        patcher=ref() if ref is not None else None
        return reclaim_native_headroom(self.mm,self.device,target,
                                       [patcher] if patcher is not None else [],
                                       stage=stage)[0]

    def prepare_qsa(self,cache,capacity,precision=None):
        if (not self.enabled or self.mode!="graph"
                or not getattr(self.runtime,"decode_qsa_graph",False)
                or self.runtime.qsa_attention!="sdpa"):
            return
        # Native static QSA reuses preallocated KV. Reclaim before promotion,
        # while no graph has captured pointers to these cache tensors.
        wanted=max(768<<20,(self.group_size-1)*(512<<20)+(256<<20))
        available=self.reclaim_graph_headroom(wanted,"before_static_qsa")
        if available<(768<<20):
            LOG.info("Qwen4 static QSA skipped: insufficient available VRAM")
            return
        from .static_qsa import promote_qsa_cache
        promoted=bool(promote_qsa_cache(cache,self.runtime.config,capacity))
        mode=precision if precision is not None else getattr(self.runtime,"decode_qsa_precision","legacy")
        self.qsa_enabled=promoted and mode!="static_uncompiled"
        if promoted and mode=="static_uncompiled":
            # Keep upstream static cache and attention, but no QSA graph or
            # direct decoder. Recurrent graph groups remain available.
            LOG.info("Qwen4 static QSA diagnostic: upstream attention, no QSA capture/direct decode")
            return
        if not self.qsa_enabled:
            LOG.info("Qwen4 static QSA unavailable for current cache layout")
        else:
            self.plan_groups(self.group_size)
            from .indexed_decode import install_static_attention
            LOG.info("Qwen4 static QSA attention mode: %s",mode)
            self.attention_originals,self.attention_selector=install_static_attention(
                self.runtime.transformer.layers,mode=mode,pair_mode=self.pair_mode)

    def plan_groups(self,limit):
        layers=self.runtime.transformer.layers
        self.groups=recurrent_groups(layers,limit)
        self.mixed={}
        if self.qsa_enabled:
            plan=mixed_groups(layers,limit,multi_qsa=limit>4)
            self.mixed={i:ids for i,ids in plan.items()
                        if any(layers[j].layer_type=="indexed_attention" for j in ids)}
            # Use the same partition for recurrent groups; never overlap a
            # mixed group with an independent group even if capture fails.
            self.groups={i:ids for i,ids in plan.items() if i not in self.mixed}
            LOG.info("Qwen4 compiler mixed groups: %s recurrent-only=%s",
                     list(self.mixed.values()),list(self.groups.values()))

    def _direct_eligible(self, ids, positions, cache):
        model=self.runtime.transformer
        cfg=model.config
        return (self.direct_enabled and self.enabled and self.qsa_enabled
                and not model.training and ids.ndim==2 and ids.shape[0]==1
                and ids.shape[1] in ((1,2) if self.pair_mode else (1,))
                and positions.shape==(3,1,ids.shape[1])
                and cache is not None and not model._forward_hooks and not model._forward_pre_hooks
                and not model._backward_hooks and not any(getattr(cfg,k,False) for k in
                    ("output_attentions","output_hidden_states","output_router_logits"))
                and not any(layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks
                            for layer in model.layers)
                and type(model).__name__=="Qwen4MoeTextModel"
                and type(model).__module__=="transformers.models.qwen4_moe.modeling_qwen4_moe")

    def _direct_inputs(self, ids, positions, cache, embeddings=None):
        model=self.runtime.transformer
        cfg=model.config
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            create_compression_mask, create_recurrent_attention_mask)
        x=model.embed_tokens(ids) if embeddings is None else embeddings
        mask_args=dict(config=cfg,inputs_embeds=x,attention_mask=None,cache=cache)
        counts=create_compression_mask(**mask_args)
        conv=create_recurrent_attention_mask(**mask_args)
        ple_ids=ids if cfg.ple_layer_ids or embeddings is not None else None
        if cfg.ple_layer_ids and conv is not None:
            eos=cfg.eos_token_id[0] if isinstance(cfg.eos_token_id,list) else cfg.eos_token_id
            ple_ids=torch.where(conv.bool(),ids,eos)
        rope=model.rotary_emb(x,positions)
        hidden=x.repeat(1,1,cfg.hc_count)
        return hidden,dict(position_embeddings=rope,attention_mask=counts,
                           conv_mask=conv,cache=cache,ple_input_ids=ple_ids)

    @contextmanager
    def probe_direct(self, ids, positions, cache, embeddings=None):
        """Compare input preparation and layer ordering on a reference token.

        No second decoder execution or cache rollback: this hook observes the
        ordinary warm-up forward, before the optimized scheduler is enabled.
        The existing segment guard separately checks graph output/cache parity.
        """
        if self.direct_probed or self.active or not self._direct_eligible(ids,positions,cache):
            yield
            return
        self.direct_probed=True
        from .kernel_errors import fatal_cuda_error
        try:
            hidden,options=self._direct_inputs(ids,positions,cache,embeddings)
        except Exception as exc:
            if fatal_cuda_error(exc):
                raise
            LOG.warning("Qwen4 direct decode input preparation unavailable: %s",exc)
            yield
            return
        model=self.runtime.transformer
        seen=[]
        first_options={}
        ok=[True]
        def equal(actual,expected):
            if torch.is_tensor(expected):
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            elif isinstance(expected,(list,tuple)):
                assert isinstance(actual,(list,tuple)) and len(actual)==len(expected)
                for a,b in zip(actual,expected):
                    equal(a,b)
            else:
                assert actual is expected
        def observe(mod,args,kwargs,index):
            try:
                seen.append(index)
                if index==0:
                    equal(args[0] if args else kwargs.get("hidden_states"),hidden)
                    for key,value in options.items():
                        equal(kwargs.get(key),value)
                        first_options[key]=kwargs.get(key)
                else:
                    # All layers must receive the same model-level inputs.
                    # Identity suffices after exact first-layer comparison.
                    for key,value in first_options.items():
                        assert kwargs.get(key) is value
                extra=set(kwargs)-set(options)-{"hidden_states"}
                # Transformers may propagate explicit disabled output flags.
                assert all(k in ("output_attentions","output_hidden_states","output_router_logits")
                           and kwargs[k] in (None,False) for k in extra)
            except Exception as exc:
                if fatal_cuda_error(exc):
                    raise
                ok[0]=False
        hooks=[]
        try:
            for index,layer in enumerate(model.layers[:model.config.num_hidden_layers]):
                hooks.append(layer.register_forward_pre_hook(
                    lambda mod,args,kwargs,i=index: observe(mod,args,kwargs,i),
                    with_kwargs=True))
            yield
            self.direct_verified=bool(ok[0] and seen==list(range(model.config.num_hidden_layers)))
            LOG.info("Qwen4 direct decode input/ordering parity: %s",
                     "passed" if self.direct_verified else "failed; reference forward retained")
        finally:
            for hook in hooks:
                hook.remove()

    def direct_forward(self, ids, positions, cache, embeddings=None):
        """Single-token executor using native decoder units directly.

        Return None only before any state mutation. Prefill, MTP, hooks,
        unsupported model contracts and noncompiled execution stay on the
        reference path. Once started, never retry a partially executed token.
        """
        if not self.active or not self.direct_verified or not self._direct_eligible(ids,positions,cache):
            return None
        model=self.runtime.transformer
        cfg=model.config
        hidden,options=self._direct_inputs(ids,positions,cache,embeddings)
        # Call the leader once. Its native graph already executed every root
        # in the span; consume the completion markers without invoking the
        # remaining Python wrappers. Fall back to ordinary layer calls when
        # the compiler declines a span due to residency or dynamic state.
        layers=model.layers
        index=0
        while index<cfg.num_hidden_layers:
            hidden=layers[index](hidden,**options)
            index+=1
            while index in self.completed:
                result,owner=self.completed.pop(index)
                if hidden is not result or cache is not owner:
                    raise RuntimeError("Qwen4 direct graph layer order changed")
                self.direct_skipped+=1
                index+=1
        self.direct_calls+=1
        return model.hyper_connection_mixer(hidden)

    def try_qsa(self,layer,index,x,kwargs,original):
        from .static_qsa import static_qsa_tensors
        cfg=self.runtime.transformer.config
        if any(kwargs.get(k,False) or getattr(cfg,k,False)
               for k in ("output_attentions","output_hidden_states","output_router_logits")):
            return None
        if layer.training or layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks:
            return None
        cache=kwargs.get("cache")
        if cache is None or cache.is_recording_past(index):
            return None
        states=static_qsa_tensors(cache.layers[index])
        rope=kwargs.get("position_embeddings")
        mask=kwargs.get("attention_mask")
        if (not states or not isinstance(rope,(tuple,list)) or len(rope)!=2
                or not torch.is_tensor(mask) or mask.ndim!=2
                or mask.shape[-1]!=cache.layers[index].max_cache_len+1
                or not all(torch.is_tensor(t) and t.device==x.device for t in (*rope,mask))):
            return None
        if not self._eligible(layer,x):
            return None
        def core(value,cos,sin,counts):
            options={**kwargs,"position_embeddings":(cos,sin),"attention_mask":counts}
            return original(value,**options)
        return self.run(layer,x,"qsa",core,states,already_eligible=True,inputs=(*rope,mask))

    def try_mixed(self,indices,x,kwargs):
        from .static_qsa import static_qsa_tensors
        cfg=self.runtime.transformer.config
        if any(kwargs.get(k,False) or getattr(cfg,k,False)
               for k in ("output_attentions","output_hidden_states","output_router_logits")):
            return None
        if kwargs.get("conv_mask") is not None:
            return None
        layers=tuple(self.runtime.transformer.layers[i] for i in indices)
        if any(layer.training or getattr(layer,"ple",None) is not None
               or layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks
               for layer in layers):
            return None
        cache=kwargs.get("cache")
        rope=kwargs.get("position_embeddings")
        mask=kwargs.get("attention_mask")
        if (cache is None or not isinstance(rope,(tuple,list)) or len(rope)!=2
                or not torch.is_tensor(mask) or mask.ndim!=2
                or not all(torch.is_tensor(t) and t.device==x.device for t in (*rope,mask))):
            return None
        states=[]
        for index,layer in zip(indices,layers):
            if cache.is_recording_past(index):
                return None
            if layer.layer_type=="indexed_attention":
                item=cache.layers[index]
                tensors=static_qsa_tensors(item)
                if not tensors or mask.shape[-1]!=item.max_cache_len+1:
                    return None
            elif layer.layer_type=="linear_attention":
                tensors=recurrent_tensors(cache,index,self.device)
            else:
                return None
            if not tensors or not all(t.device==x.device for t in tensors):
                return None
            states.extend(tensors)
        seg=self.segments.get((id(layers[0]),"mixed_group"))
        if seg is not None and seg.disabled:
            return None
        if not all(self._eligible(layer,x) for layer in layers):
            return None
        def core(value,cos,sin,counts):
            options={**kwargs,"position_embeddings":(cos,sin),"attention_mask":counts}
            for index in indices:
                value=self.forward_methods[index](value,**options)
            return value
        result=self.run(layers[0],x,"mixed_group",core,tuple(states),roots=layers,
                        already_eligible=True,inputs=(*rope,mask))
        for index in indices[1:]:
            self.completed[index]=(result,cache)
        return result

    def try_group(self, indices, x, kwargs):
        # Output-recording hooks require every individual layer result.
        # Only ordinary inference with no such observers can be grouped.
        cfg=self.runtime.transformer.config
        for key in ("output_attentions","output_hidden_states","output_router_logits"):
            if kwargs.get(key,False) or getattr(cfg,key,False):
                return None
        layers=tuple(self.runtime.transformer.layers[i] for i in indices)
        if any(layer.training or layer._forward_hooks or layer._forward_pre_hooks
               or layer._backward_hooks for layer in layers):
            return None
        if not all(self._eligible(layer,x) for layer in layers):
            return None
        states=[]
        cache=kwargs.get("cache")
        for index in indices:
            tensors=recurrent_tensors(cache,index,self.device)
            if not tensors:
                return None
            states.extend(tensors)
        seg=self.segments.get((id(layers[0]),"recurrent_group"))
        if seg is not None and seg.disabled:
            return None
        def core(value):
            for index in indices:
                value=self.forward_methods[index](value,**kwargs)
            return value
        result=self.run(layers[0],x,"recurrent_group",core,tuple(states),roots=layers,
                        already_eligible=True)
        for index in indices[1:]:
            self.completed[index]=(result,cache)
        return result

    def _eligible(self, layer, x):
        shapes=((1,1),(1,2)) if self.pair_mode else ((1,1),)
        if not self.active or self.inside or not x.is_cuda or tuple(x.shape[:2]) not in shapes:
            return False
        def skip(reason):
            self.skips[reason]+=1
            return False
        if getattr(layer,"_v_block",None) is None:
            return skip("no_vbar_block")
        # Never capture a routing path that might synchronize IDs to the CPU.
        routed = getattr(getattr(layer,"mlp",None),"experts",None)
        if (routed is None or "gemv" not in getattr(routed,"_grouped_reported",())
                or "gemv" in getattr(routed,"_grouped_failed",())):
            return skip("expert_fallback")
        for bank in (*routed.gate_up_proj.banks,*routed.down_proj.banks):
            if not getattr(bank,"_qwen4_grouped_checked",False):
                return skip("expert_not_warmed")
        # Model structure is fixed for this locked generation request;
        # residency and patch guards are still checked on every invocation.
        all_modules=self.module_walks.get(id(layer))
        if all_modules is None:
            all_modules=self.module_walks[id(layer)]=tuple(layer.modules())
        mods = [m for m in all_modules if getattr(m,"_v",None) is not None]
        if not mods or len(mods)>64:
            return skip("vbar_module_count")
        # Patched/runtime-transformed weights, partial combined groups, or an
        # existing lease cannot be assumed capture-safe.
        members=set(mods)
        for m in mods:
            if (getattr(m,"_v_signature",None) is None
                    or hasattr(m,"_prefetch") or getattr(m,"weight_function",())
                    or getattr(m,"bias_function",())
                    or getattr(m,"weight_lowvram_function",None) is not None
                    or getattr(m,"bias_lowvram_function",None) is not None):
                return skip("nonresident_or_transformed_weight")
            group=getattr(m,"_combined_linear",None)
            if group is not None and not set(group.linears).issubset(members):
                return skip("partial_combined_linear")
        return True

    def auxiliary_roots_eligible(self,roots,owner):
        """Verify the complete auxiliary graph lease, including direct reads.

        Do not capture a module with managed weights outside these native
        roots, or partially capture a combined linear group.
        """
        if not roots or any(getattr(r,"_v_block",None) is None for r in roots):
            return False
        members={m for root in roots for m in root.modules()}
        for m in owner.modules():
            if getattr(m,"_v",None) is not None:
                if (m not in members or getattr(m,"_v_signature",None) is None
                        or hasattr(m,"_prefetch") or getattr(m,"weight_function",())
                        or getattr(m,"bias_function",())
                        or getattr(m,"weight_lowvram_function",None) is not None
                        or getattr(m,"bias_lowvram_function",None) is not None):
                    return False
                group=getattr(m,"_combined_linear",None)
                if group is not None and not set(group.linears).issubset(members):
                    return False
            else:
                for tensor in (*m.parameters(recurse=False),*m.buffers(recurse=False)):
                    if tensor.device!=self.device:
                        return False
        return True

    def _drain(self, seg):
        # Native queue shape is [consumed, next, ...]. A failed native pin
        # keeps the partially populated module list in its head.
        queue=seg.queue
        if queue is not None and queue:
            head=queue[0]
            if isinstance(head,tuple) and len(head)==2 and isinstance(head[1],tuple):
                stream, (owner, mods)=head
                if stream is not None:
                    stream.wait_stream(self.mm.current_stream(self.device))
                self.native.cleanup_prefetched_modules(owner,mods or [])
            elif hasattr(seg.proxy,"_v_blocks_faulted"):
                self.native.cleanup_prefetched_modules(seg.proxy,[])
        seg.queue=None

    def _discard(self, seg):
        graph=getattr(seg.proxy,"_comfy_graph",None)
        if graph is not None:
            self.mm.synchronize()
            # Match native destruction (some allocator versions warn on
            # uncaptured frees; the native helper owns this cleanup).
            drop=getattr(self.native,"_drop_graph",None)
            if drop is not None:
                drop(seg.proxy)
            else:
                graph["graph"].reset()
                del seg.proxy._comfy_graph
        self.native.GRAPH_WARMED_MODULES.discard(seg.proxy)
        seg.disabled=True

    def run(self, layer, x, kind, fn, states=(), roots=None, already_eligible=False, inputs=(),output_like=None):
        if not already_eligible and not self._eligible(layer,x):
            return fn(x,*inputs)
        key=(id(layer),kind)
        seg=self.segments.get(key)
        if seg is None:
            # Recorder is paused between segments; these buffers must outlive
            # every recorded allocation scope and every replay.
            seg=self.segments[key]=Segment(layer,x,kind,states,roots,inputs,output_like)
        roots=tuple(roots) if roots is not None else (layer,)
        if (seg.disabled or seg.state_id!=tensor_identity(states)
                or seg.x.shape!=x.shape or seg.x.dtype!=x.dtype
                or seg.y.shape!=(x if output_like is None else output_like).shape
                or seg.y.dtype!=(x if output_like is None else output_like).dtype
                or seg.roots!=roots
                or seg.block_ids!=tuple(root._v_block for root in roots)
                or seg.input_specs!=tuple((tuple(t.shape),t.dtype,t.device) for t in inputs)):
            return fn(x,*inputs)
        seg.x.copy_(x)
        for target,value in zip(seg.inputs,inputs):
            target.copy_(value)
        old_graph=getattr(seg.proxy,"_comfy_graph",None)
        # Verify capture and its first replay on a different token. A
        # successful capture alone does not prove that changing inputs work.
        check = self.mode=="graph" and seg.validation_passes<2
        before = state_copies(states) if check else ()
        def core():
            # No output or intermediate allocated inside the recorded scope
            # escapes into the next segment.
            self.inside=True
            try:
                seg.y.copy_(fn(seg.x,*seg.inputs))
            finally:
                self.inside=False
        # Same native queue contract used by ComfyUI's llama encoder.
        # Request-local queues are drained immediately, so a QSA or PLE
        # forward never inherits a stale lease from the preceding segment.
        # Native prefetch accepts a list of roots and validates every VBAR
        # block signature before replay. Use the exact same ordered roots
        # for the lifetime of the segment.
        seg.queue=[None,list(roots) if len(roots)>1 else layer,None]
        self.recording_segment=True
        self._recorder.resume()
        try:
            self.native.prefetch_queue_pop(seg.queue,self.device,seg.proxy,
                dtype=None,core=core,enable_graph=self.mode=="graph",malloc_scope="block")
            self.native.prefetch_queue_pop(seg.queue,self.device,None,malloc_scope="block")
            seg.queue=None
        except BaseException:
            # On compiler/capture failure the recorder may be poisoned;
            # let request cleanup abort it without masking the original error.
            raise
        else:
            self._recorder.pause()
        finally:
            self.recording_segment=False
        seg.calls+=1
        new_graph=getattr(seg.proxy,"_comfy_graph",None)
        if new_graph is not None and new_graph is old_graph:
            seg.replays+=1
        elif new_graph is not None:
            seg.captures+=1
            if old_graph is not None:
                seg.verified=False
                seg.validation_passes=0
        if check and new_graph is not None:
            # First actual capture/replay: independently verify the output and
            # recurrent state. Leave the eager result/state in place on either
            # outcome, never advance the recurrent cache twice.
            actual=seg.y.clone()
            after=state_copies(states)
            restore_state(states,before)
            self.inside=True
            try:
                expected=fn(x,*inputs)
            finally:
                self.inside=False
            try:
                check_outputs(actual,expected,after,states)
                seg.validation_passes+=1
                seg.verified=seg.validation_passes>=2
            except AssertionError as exc:
                self._discard(seg)
                LOG.warning("Qwen4 compiler parity failed for %s; using eager: %s",kind,exc)
            seg.y.copy_(expected)
        return seg.y

    def tail(self, layer, x, fn):
        if self.inside or not self.active:
            return fn(x)
        return self.run(layer,x,"mlp_tail",fn)

    @contextmanager
    def step(self, number):
        # First two ordinary decode steps warm optional kernels and their
        # numerical guards. Prefill, sampling and CPU embedding work remain
        # outside the compiled scopes.
        if not self.enabled or number<=self.warmup_steps:
            yield
            return
        if not self.admission_logged:
            self.admission_logged=True
            # Query once, outside capture, after prefill and ordinary warmup.
            # Native free memory includes reclaimable allocator cache.
            available=self.reclaim_graph_headroom(max(0,self.group_size-1)*(512<<20),"before_graph_capture")
            raw_free,total=torch.cuda.mem_get_info(self.device)
            limit=admitted_group_size(self.group_size,available)
            if limit!=self.group_size:
                self.plan_groups(limit)
            LOG.info("Qwen4 compiler VRAM: total=%.2f GiB raw_free=%.2f GiB native_available=%.2f GiB torch_allocated=%.2f GiB torch_reserved=%.2f GiB group_limit=%d (requested=%d)",
                     total/(1<<30),raw_free/(1<<30),available/(1<<30),
                     torch.cuda.memory_allocated(self.device)/(1<<30),
                     torch.cuda.memory_reserved(self.device)/(1<<30),limit,self.group_size)
        prior = self.get_allocation_context()
        # begin() may initialize a native recording; mark ownership first so
        # cleanup still runs if native initialization raises halfway through.
        self.owned=True
        self.native.malloc_graph_begin(self.device)
        self._recorder=self.native.MALLOC_GRAPHS.get(threading.get_ident())
        if self._recorder is None:
            self.enabled=False
            self.set_allocation_context(prior)
            yield
            return
        self._recorder.pause()
        guard=_AllocationContext(self,self.get_allocation_context())
        self.set_allocation_context(guard)
        self.active=True
        self.completed.clear()
        try:
            yield
            if self.completed:
                raise RuntimeError("Qwen4 grouped decode did not consume all layer outputs")
        except BaseException:
            # Do not retry a partially executed token: recurrent caches may
            # already have changed. __exit__ performs native abort/cleanup.
            raise
        else:
            self._recorder.resume()
            self.native.malloc_graph_end()
            self.steps+=1
        finally:
            self.active=False
            if self.get_allocation_context() is guard:
                self.set_allocation_context(prior)

    def __exit__(self, exc_type, exc, tb):
        self.active=False
        error=None
        try:
            if self.owned:
                # Complete previously submitted work before unpinning or
                # destroying graph-owned storage, including failure paths.
                try:
                    self.mm.synchronize()
                except Exception as e:
                    error=error or e
                # Native cleanup aborts/destroys the allocation recorder
                # first, then releases any pending prefetch lease.
                try:
                    self.native.cleanup_malloc_graph()
                except Exception as e:
                    error=error or e
                for seg in self.segments.values():
                    try:
                        self._drain(seg)
                    except Exception as e:
                        error=error or e
                    finally:
                        # Some native versions only register a subset of
                        # proxies with the recorder. Explicitly destroy any
                        # surviving request-owned graph before releasing it.
                        try:
                            if getattr(seg.proxy,"_comfy_graph",None) is not None:
                                self._discard(seg)
                        except Exception as e:
                            error=error or e
                        self.native.GRAPH_WARMED_MODULES.discard(seg.proxy)
                counts={}
                for kind in ("recurrent","recurrent_group","qsa","mixed_group","mlp_tail","mtp_draft","mtp_draft_full","mtp_draft_double"):
                    items=[s for s in self.segments.values() if s.kind==kind]
                    counts[kind]={"segments":len(items),"verified":sum(s.verified for s in items),
                                  "captures":sum(s.captures for s in items),
                                  "replays":sum(s.replays for s in items),
                                  "disabled":sum(s.disabled for s in items),
                                  "layers":sum(len(s.roots) for s in items)}
                LOG.info("Qwen4 compiler complete: mode=%s steps=%d %s skipped=%s direct_verified=%s direct_tokens=%d bypassed_wrappers=%d",
                         self.mode,self.steps,counts,dict(self.skips),self.direct_verified,self.direct_calls,self.direct_skipped)
        finally:
            if getattr(self,"attention_originals",None):
                from .indexed_decode import restore_static_attention
                restore_static_attention(self.attention_originals)
                self.attention_originals.clear()
            for layer,had,old in reversed(self.originals):
                if had:
                    layer.forward=old
                else:
                    del layer.forward
                del layer._qwen4_decode_compiler
            self.originals.clear()
            self.completed.clear()
            self.forward_methods.clear()
            self.module_walks.clear()
            self.groups.clear()
            if hasattr(self,"mixed"):
                self.mixed.clear()
            self.segments.clear()
            self._recorder=None
        if error is not None and exc_type is None:
            raise error
        if exc_type is not None and self.owned:
            interrupted=getattr(self.mm,"InterruptProcessingException",None)
            if isinstance(interrupted,type) and issubclass(exc_type,interrupted):
                LOG.info("Qwen4 compiled decode interrupted; native cleanup complete")
            else:
                LOG.warning("Qwen4 compiled decode aborted; use decode_engine=eager if compiler compatibility failed")
        return False
