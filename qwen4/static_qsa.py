"""Switch ordinary QSA history to the pinned upstream static cache after prefill.

Prefill remains dynamic. Reuse the already reserved K/V backing, zero the
unused suffix, and allocate fixed compressed-history and tail tensors. The
request owns these buffers; no prefix reuse, no global cache modifications.
The upstream static compression mask maps valid ranks into physical K/V
indices, including the negative unused-capacity prefix.
"""
import logging
import torch

LOG=logging.getLogger("native_llm_api.qwen4.static_qsa")


def static_qsa_tensors(layer):
    if not getattr(layer,"_qwen4_static_qsa",False):
        return ()
    return (layer.keys,layer.values,layer.cumulative_length,
            *[layer.compressed_states[k] for k in sorted(layer.compressed_states)],
            *[layer.compression_tails[k] for k in sorted(layer.compression_tails)],
            *getattr(layer,"_qwen4_pair_buffers",()))


def promote_qsa_cache(cache,config,capacity):
    from transformers.cache_utils import DynamicCompressedLayer,StaticCompressedLayer
    capacity=int(capacity)
    group=int(config.indexer_compress_ratio)
    if capacity<=0 or group<=0:
        raise ValueError("Invalid static QSA capacity")
    selected=[]
    for index,kind in enumerate(config.layer_types):
        if kind!="indexed_attention":
            continue
        old=cache.layers[index]
        if (type(old) is not DynamicCompressedLayer or not old.is_initialized
                or getattr(old,"record_past",False)):
            return 0
        backing=getattr(old,"_qwen4_resident_kv",None)
        n=old.keys.shape[-2]
        if (backing is None or n<=0 or n>=capacity or
                any(t.shape[-2]!=capacity for t in backing)
                or old.keys.shape[0]!=1
                or set(old.compressed_states)!={"indexer"}
                or set(old.compression_tails)!={"indexer"}):
            return 0
        selected.append((index,old,backing,n))
    # Validate geometry before changing cache.layers. All indexed layers
    # must share the same logical length and capacity.
    if not selected or len({n for _,_,_,n in selected})!=1:
        return 0
    replacements=[]
    for index,old,(k,v),n in selected:
        new=StaticCompressedLayer(max_cache_len=capacity)
        new.device,new.dtype=k.device,k.dtype
        new.batch_size,new.num_heads=k.shape[:2]
        new.k_head_dim,new.v_head_dim=k.shape[-1],v.shape[-1]
        # The resident cache already owns full-capacity storage. Its valid
        # prefix is intact. Clear unfilled rows so masked attention cannot
        # encounter uninitialized NaNs in the padded suffix.
        k[...,n:,:].zero_()
        v[...,n:,:].zero_()
        new.keys,new.values=k,v
        new.cumulative_length=torch.tensor(n,dtype=torch.long,device=k.device)
        new.is_initialized=True
        for name,compressed in old.compressed_states.items():
            cap=(capacity+group-1)//group
            if compressed.shape[1]>cap:
                return 0
            data=compressed.new_zeros((compressed.shape[0],cap,*compressed.shape[2:]))
            data[:,:compressed.shape[1]].copy_(compressed)
            new.compressed_states[name]=data
        new.compression_tails={name:tail.clone() for name,tail in old.compression_tails.items()}
        new._qwen4_static_qsa=True
        replacements.append((index,new))
    for index,new in replacements:
        cache.layers[index]=new
    LOG.info("Qwen4 static QSA: %d indexed layers, capacity=%d, prefix=%d",
             len(replacements),capacity,selected[0][3])
    return len(replacements)
