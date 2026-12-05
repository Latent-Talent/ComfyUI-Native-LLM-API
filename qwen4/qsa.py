"""Opt-in long-context QSA gather path, retaining the upstream indexer/cache.

For short contexts or larger prefill chunks, keep the upstream eager path.
For small decode batches at long contexts, attend only to selected KV rows
rather than constructing a full-length dense attention matrix.
"""
from types import MethodType
import logging
import torch
import torch.nn.functional as F

LOG = logging.getLogger("native_llm_api.qwen4.qsa")


def selected_attention(q, k, v, indices, scale):
    # QSA selects a shared set of token indices for all query heads.
    if q.shape[0] != 1 or indices.ndim != 3 or indices.shape[0] != 1:
        raise ValueError("Qwen4 sparse attention expects batch one")
    if q.shape[2] != indices.shape[1] or k.shape != v.shape:
        raise ValueError("Qwen4 sparse attention geometry mismatch")
    t = k.shape[-2]
    s = indices.shape[-1]
    # Reference scatter mask counts duplicates only once. Sort and mask repeats
    # before gathering. Preserve physical token order for stable reductions.
    ids = indices[0].long().sort(dim=-1).values
    valid = (ids >= 0) & (ids < t)
    valid[:,1:] &= ids[:,1:] != ids[:,:-1]
    # An all-invalid row requires the original attention backend's semantics.
    if not bool(valid.any(-1).all()):
        return None
    flat = ids.clamp(0,t-1).reshape(-1)
    kvh, d = k.shape[1], k.shape[-1]
    n = q.shape[2]
    sk = k[0].index_select(1,flat).reshape(kvh,n,s,d).transpose(0,1).contiguous()
    sv = v[0].index_select(1,flat).reshape(kvh,n,s,d).transpose(0,1).contiguous()
    sq = q[0].transpose(0,1).unsqueeze(2).contiguous()
    out = F.scaled_dot_product_attention(sq,sk,sv,attn_mask=valid[:,None,None,:],
                                         dropout_p=0.,is_causal=False,scale=scale,
                                         enable_gqa=q.shape[1]!=kvh)
    return out.squeeze(2).unsqueeze(0).contiguous()


def _sparse_forward(self, hidden_states, position_embeddings, attention_mask=None,
                    cache=None, **kwargs):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_rotary_pos_emb, eager_attention_forward, build_attention_mask_from_topk)
    if (cache is None or hidden_states.shape[0] != 1 or hidden_states.shape[1] > 8
            or not hidden_states.is_cuda or self.training
            or cache.get_seq_length(self.layer_idx) < 2 * self.indexer.token_budget
            or kwargs.get("output_attentions", False)):
        return type(self).forward(self, hidden_states, position_embeddings=position_embeddings,
                                  attention_mask=attention_mask,cache=cache,**kwargs)
    # Same projections, rotary, indexer and cache updates as pinned upstream.
    shape = hidden_states.shape[:-1]
    hs = (*shape,-1,self.head_dim)
    query, gate = self.q_proj(hidden_states).view(*shape,-1,self.head_dim*2).chunk(2,dim=-1)
    gate = gate.reshape(*shape,-1)
    query = self.q_norm(query.view(hs)).transpose(1,2)
    key = self.k_norm(self.k_proj(hidden_states).view(hs)).transpose(1,2)
    value = self.v_proj(hidden_states).view(hs).transpose(1,2)
    query,key = apply_rotary_pos_emb(query,key,*position_embeddings)
    key,value = cache.update(key,value,self.layer_idx,kwargs=kwargs)
    indices = self.indexer(hidden_states=hidden_states,position_embeddings=position_embeddings,
                           attention_mask=attention_mask,cache=cache,**kwargs)
    out = None
    try:
        out = selected_attention(query,key,value,indices,self.scaling)
    except (RuntimeError,ValueError,TypeError,NotImplementedError) as exc:
        if isinstance(exc,torch.OutOfMemoryError):
            raise
        if not getattr(self,"_qwen4_sparse_warned",False):
            LOG.warning("Qwen4 sparse gather unavailable; using reference attention: %s",exc)
            self._qwen4_sparse_warned = True
    weights = None
    if out is None:
        mask = build_attention_mask_from_topk(self.config,topk_indices=indices,
                                              query_states=query,kv_length=key.shape[-2])
        out,weights = eager_attention_forward(self,query,key,value,mask,
                                               scaling=self.scaling,dropout=0.,**kwargs)
    elif not getattr(self,"_qwen4_sparse_used",False):
        self._qwen4_sparse_used = True
        LOG.info("Qwen4 sparse QSA active: %d selected slots / %d KV tokens",indices.shape[-1],key.shape[-2])
    out = out.reshape(*shape,-1).contiguous() * torch.sigmoid(gate)
    return self.o_proj(out),weights


def install_sparse_attention(model):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextAttention
    for module in model.modules():
        if type(module) is Qwen4MoeTextAttention:
            module.forward = MethodType(_sparse_forward,module)
