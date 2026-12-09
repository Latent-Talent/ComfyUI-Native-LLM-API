"""Request-scoped two-token transaction with stable graph-visible addresses.

Only one outstanding proposal is supported. Linear convolution and recurrent
state retain the exact first-token boundary in persistent buffers. Static
QSA retains the compression tail at that boundary; stale KV and compressed
suffixes are masked and overwritten, as in upstream StaticCompressedLayer.
Dynamic QSA continues using upstream recording/crop. No global class patch.
"""
import logging
from types import MethodType
import torch

LOG=logging.getLogger("native_llm_api.qwen4.speculative_cache")


def conv_midpoint(previous,values,kernel):
    if values.shape[-1]!=2 or previous.shape[-1]!=kernel:
        raise RuntimeError("Unexpected speculative convolution shape")
    return torch.cat((previous,values[...,:1]),dim=-1)[...,-kernel:]


def compression_midpoint(mask,groups,tail,group_size):
    # Same accepted-boundary reconstruction as upstream StaticCompressedLayer.crop(-1).
    counts=mask[:,-3:]
    boundary=counts[:,-2]
    raw=torch.cat((groups,tail[:,None]),dim=1)
    index=boundary//group_size-counts[:,0]//group_size
    batch=torch.arange(raw.shape[0],device=raw.device)
    middle=raw[batch,index]
    slots=torch.arange(group_size-middle.shape[1],group_size,device=middle.device)
    return middle.masked_fill((slots>=(boundary%group_size)[:,None])[...,None],0)


class SpeculativePairCache:
    def __init__(self,cache,config,batched_rollback=False):
        self.cache=cache
        self.config=config
        self.originals=[]
        self.linear=[]
        self.static=[]
        self.dynamic=[]
        self.pending=False
        self.pairs=self.rejected=0
        self.batched_rollback=bool(batched_rollback)
        self.rollback_batches=[]
        self.counter_batches=[]
        self.batched_rejections=0

    def patch(self,layer,name,value):
        self.originals.append((layer,name,name in vars(layer),vars(layer).get(name)))
        setattr(layer,name,value)

    def __enter__(self):
        # Validate all layouts before installing the transaction.
        if len(self.cache.layers)!=len(self.config.layer_types):
            raise RuntimeError("Speculative cache layer count mismatch")
        for i,(kind,layer) in enumerate(zip(self.config.layer_types,self.cache.layers)):
            if getattr(layer,"record_past",False):
                raise RuntimeError("Speculative cache already recording")
            if kind=="linear_attention":
                state=self.cache.get_recurrent_state(i,state_idx=0)
                if not torch.is_tensor(state) or not torch.is_tensor(layer.cumulative_length_linear):
                    raise RuntimeError("Speculative linear state not initialized")
                conv={}
                for j in range(layer.number_of_states):
                    if layer.is_conv_states_initialized[j]:
                        value=self.cache.get_conv_state(i,state_idx=j)
                        if not torch.is_tensor(value) or value.shape[-1]!=layer.conv_kernel_size[j]:
                            raise RuntimeError("Speculative convolution state not fixed-size")
                        conv[j]=torch.empty_like(value)
                if 0 not in conv:
                    raise RuntimeError("Missing speculative convolution state")
                if any(layer.is_recurrent_states_initialized[j] for j in range(1,layer.number_of_states)):
                    raise RuntimeError("Unsupported additional speculative recurrent state")
                self.linear.append((layer,state,torch.empty_like(state),conv))
            elif kind=="indexed_attention":
                if getattr(layer,"_qwen4_static_qsa",False):
                    if set(layer.compression_tails)!={"indexer"}:
                        raise RuntimeError("Unsupported speculative compression stream")
                    self.static.append((layer,torch.empty_like(layer.compression_tails["indexer"])))
                elif callable(getattr(layer,"activate_past_recording",None)) and callable(getattr(layer,"crop",None)):
                    self.dynamic.append(layer)
                else:
                    raise RuntimeError("Unsupported speculative indexed cache")
            else:
                raise RuntimeError("Unsupported speculative layer type")
        try:
            for layer,state,mid,conv in self.linear:
                self.patch(layer,"_qwen4_pair_recurrent",mid)
                # Include extra convolution states in the graph parity check.
                # State zero and its counter are already checked by the compiler.
                self.patch(layer,"_qwen4_pair_buffers",(mid,*conv.values(),
                           *(layer.conv_states[j] for j in conv if j!=0)))
                original=layer.update_conv_state
                def update(mod,values,state_idx=0,conv_kernel_size=None,_original=original,_conv=conv,**kwargs):
                    if values.shape[-1]!=2 or state_idx not in _conv:
                        raise RuntimeError("Unsupported speculative convolution update")
                    _conv[state_idx].copy_(conv_midpoint(mod.conv_states[state_idx],values,mod.conv_kernel_size[state_idx]))
                    return _original(values,state_idx=state_idx,conv_kernel_size=conv_kernel_size,**kwargs)
                self.patch(layer,"update_conv_state",MethodType(update,layer))
            for layer,mid in self.static:
                self.patch(layer,"_qwen4_pair_buffers",(mid,))
                original=layer.update_compressed_states
                def update(mod,states,attention_mask,query_length,group_size=1,name="indexer",
                           tail=None,groups=None,_original=original,_mid=mid,**kwargs):
                    if query_length!=2 or name!="indexer" or tail is None or groups is None:
                        raise RuntimeError("Unsupported speculative compression update")
                    _mid.copy_(compression_midpoint(attention_mask,groups,tail,group_size))
                    return _original(states,attention_mask,query_length,group_size=group_size,
                                     name=name,tail=tail,groups=groups,**kwargs)
                self.patch(layer,"update_compressed_states",MethodType(update,layer))
        except BaseException:
            self.__exit__(None,None,None)
            raise
        if self.batched_rollback and not self.dynamic:
            copies={}
            counters={}
            def add_copy(dst,src):
                key=(dst.device,dst.dtype)
                copies.setdefault(key,([],[]))
                copies[key][0].append(dst)
                copies[key][1].append(src)
            def add_counter(t):
                counters.setdefault((t.device,t.dtype),[]).append(t)
            for layer,state,mid,conv in self.linear:
                add_copy(state,mid)
                for j,value in conv.items():
                    add_copy(layer.conv_states[j],value)
                add_counter(layer.cumulative_length_linear)
            for layer,mid in self.static:
                add_copy(layer.compression_tails["indexer"],mid)
                add_counter(layer.cumulative_length)
            if (callable(getattr(torch,"_foreach_copy_",None))
                    and all(t.is_contiguous() for dst,src in copies.values() for t in (*dst,*src))):
                self.rollback_batches=list(copies.values())
                self.counter_batches=list(counters.values())
        LOG.info("Qwen4 fixed speculative cache: linear=%d static_qsa=%d dynamic_qsa=%d",
                 len(self.linear),len(self.static),len(self.dynamic))
        return self

    def begin(self):
        if self.pending:
            raise RuntimeError("Uncommitted speculative pair")
        self.pending=True
        for layer in self.dynamic:
            layer.activate_past_recording(recurrent_states_to_keep=1)

    def finish(self,crop):
        if not self.pending or crop not in (0,-1):
            raise RuntimeError("Invalid speculative cache transaction")
        for layer in self.dynamic:
            layer.crop(crop)
        if crop==-1 and self.rollback_batches:
            # Foreach groups preserve per-tensor dtype and exact copies.
            # Do not retry after a partially completed rollback.
            for dst,src in self.rollback_batches:
                torch._foreach_copy_(dst,src)
            for counters in self.counter_batches:
                torch._foreach_sub_(counters,1)
            self.batched_rejections+=1
            self.rejected+=1
        elif crop==-1:
            for layer,state,mid,conv in self.linear:
                state.copy_(mid)
                for j,value in conv.items():
                    layer.conv_states[j].copy_(value)
                layer.cumulative_length_linear.sub_(1)
            for layer,mid in self.static:
                layer.compression_tails["indexer"].copy_(mid)
                layer.cumulative_length.sub_(1)
            self.rejected+=1
        self.pairs+=1
        self.pending=False

    def __exit__(self,*exc):
        for layer,name,had,old in reversed(self.originals):
            if had:
                setattr(layer,name,old)
            else:
                delattr(layer,name)
        self.originals.clear()
        LOG.info("Qwen4 batched rollback: enabled=%s rejections=%d groups=%d",self.batched_rollback,self.batched_rejections,len(self.rollback_batches))
        LOG.info("Qwen4 fixed speculative cache complete: pairs=%d rejected=%d",self.pairs,self.rejected)
        return False
