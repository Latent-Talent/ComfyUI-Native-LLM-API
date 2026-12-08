"""Benchmark-only hooks: compare logical QSA state on a teacher-forced prefix.

Never install on a captured QSA graph. Store CPU snapshots for only the first
eight decoded inputs per indexed layer. Compare candidates against the same
eager prefix; report physical mask geometry separately from logical state.
"""
import torch


def tensor_error(a,b):
    if a.shape!=b.shape:
        return dict(reference_shape=list(a.shape),candidate_shape=list(b.shape),shape_match=False)
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        return dict(shape_match=True,exact=bool(torch.equal(a,b)),nonfinite=True)
    delta=(a.float()-b.float()).abs()
    return dict(shape_match=True,exact=bool(torch.equal(a,b)),
                max_abs=float(delta.max()) if delta.numel() else 0.,
                rmse=float(delta.square().mean().sqrt()) if delta.numel() else 0.)


def logical_indices(ids,length):
    flat=ids.detach().cpu().reshape(-1).long()
    return torch.unique(flat[(flat>=0)&(flat<length)],sorted=True)


class CacheProbe:
    def __init__(self,model,prefix,reference,record,steps=8):
        self.model=model
        self.prefix=prefix
        self.reference=reference
        self.record=record
        self.steps=steps
        self.handles=[]
        self.pending={}
        self.rows=[]
        self.ratio=int(model.config.indexer_compress_ratio)

    def install(self):
        for index,layer in enumerate(self.model.layers):
            if layer.layer_type!="indexed_attention":
                continue
            attn=layer.self_attn
            def indexer_hook(module,args,kwargs,output,i=index):
                cache=kwargs.get("cache")
                if cache is None or not torch.is_tensor(output):
                    return
                state=cache.layers[i]
                n=int(state.get_seq_length())
                step=n-self.prefix
                if not 1<=step<=self.steps:
                    return
                mask=kwargs.get("attention_mask")
                snap={"keys":state.keys[...,:n,:].detach().cpu().clone(),
                      "values":state.values[...,:n,:].detach().cpu().clone(),
                      "compressed":state.compressed_states["indexer"][:,:n//self.ratio].detach().cpu().clone(),
                      "tail":state.compression_tails["indexer"].detach().cpu().clone(),
                      "indices":logical_indices(output,n)}
                hidden=kwargs.get("hidden_states")
                if torch.is_tensor(hidden):
                    snap["indexer_input"]=hidden.detach().cpu().clone()
                meta=dict(layer=i,step=step,length=n,static=bool(getattr(state,"_qwen4_static_qsa",False)),
                          physical_kv_length=state.keys.shape[-2],compressed_shape=list(state.compressed_states["indexer"].shape),
                          selected_unique=int(snap["indices"].numel()),
                          raw_index_shape=list(output.shape))
                if torch.is_tensor(mask):
                    m=mask.detach().cpu()
                    meta["mask_shape"]=list(m.shape)
                    meta["mask_min"]=float(m.min()) if m.numel() else None
                    meta["mask_max"]=float(m.max()) if m.numel() else None
                    meta["mask_tail"]=m.reshape(-1)[-16:].tolist()
                self.pending[i]=(snap,meta)
            def attention_hook(module,args,kwargs,output,i=index):
                item=self.pending.pop(i,None)
                if item is None:
                    return
                snap,meta=item
                value=output[0] if isinstance(output,(tuple,list)) else output
                if torch.is_tensor(value):
                    snap["attention_output"]=value.detach().cpu().clone()
                key=(i,meta["step"])
                if self.record:
                    self.reference[key]=snap
                else:
                    ref=self.reference.get(key)
                    if ref is None:
                        meta["missing_reference"]=True
                    else:
                        meta["tensors"]={k:tensor_error(ref[k],v) for k,v in snap.items()
                                         if k!="indices" and k in ref}
                        a,b=ref["indices"],snap["indices"]
                        overlap=int(torch.isin(a,b).sum())
                        meta["index_set"]=dict(exact=bool(torch.equal(a,b)),reference_count=a.numel(),
                                               candidate_count=b.numel(),intersection=overlap,
                                               missing=a.numel()-overlap,extra=b.numel()-overlap)
                self.rows.append(meta)
            self.handles.append(attn.indexer.register_forward_hook(indexer_hook,with_kwargs=True))
            self.handles.append(attn.register_forward_hook(attention_hook,with_kwargs=True))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.pending.clear()

    def report(self):
        first={}
        for row in sorted(self.rows,key=lambda r:(r["step"],r["layer"])):
            for name,check in row.get("tensors",{}).items():
                if not check.get("exact",False) or check.get("nonfinite",False):
                    first.setdefault(name,dict(layer=row["layer"],step=row["step"],**check))
            if not row.get("index_set",{}).get("exact",True):
                first.setdefault("indices",dict(layer=row["layer"],step=row["step"],**row["index_set"]))
        expected=len(self.reference)
        missing=sum(bool(row.get("missing_reference")) for row in self.rows)
        status=("missing_observations" if not self.rows else
                "incomplete" if not self.record and (missing or len(self.rows)!=expected) else "ok")
        return dict(mode="reference" if self.record else "comparison",steps=self.steps,
                    status=status,observations=len(self.rows),reference_observations=expected,
                    missing_reference=missing,first_differences=first,rows=self.rows)
