"""Persistent ordinary-decode sampling, preserving reference filtering rules."""
import math
import torch


class DecodeSampler:
    def __init__(self, logits, history, generator, do_sample, temperature, top_k,
                 top_p, min_p, repetition_penalty, presence_penalty, fast=False):
        self.fast=bool(fast)
        self.generator=generator
        self.do_sample=do_sample
        self.temperature=temperature
        self.top_k=top_k
        self.top_p=top_p
        self.min_p=min_p
        self.repetition_penalty=repetition_penalty
        self.presence_penalty=presence_penalty
        self.seen=None
        if ((repetition_penalty>0 and repetition_penalty!=1)
                or presence_penalty!=0):
            self.seen=torch.zeros(logits.numel(),device=logits.device,dtype=torch.bool)
            if history:
                self.seen.index_fill_(0,torch.tensor(sorted(set(history)),device=logits.device,dtype=torch.long),True)

    def sample(self, logits):
        if self.fast and not self.do_sample and self.seen is None and logits.dtype in (
                torch.bfloat16,torch.float16,torch.float32):
            return int(logits.argmax().item())
        # copy=True preserves the non-mutating contract even for FP32 inputs.
        scores=logits.to(dtype=torch.float32,copy=True) if self.fast else logits.float().clone()
        if self.seen is not None:
            vals=scores
            p=self.repetition_penalty
            if p>0 and p!=1:
                vals=torch.where(vals<0,vals*p,vals/p)
            scores=torch.where(self.seen,vals-self.presence_penalty,scores)
        if not self.do_sample:
            return int(scores.argmax().item())
        scores/=max(float(self.temperature),1e-5)
        if 0<self.top_k<scores.numel():
            cutoff=scores.topk(self.top_k).values[-1]
            scores.masked_fill_(scores<cutoff,-torch.inf)
        if self.min_p>0:
            scores.masked_fill_(scores<scores.max()+math.log(min(self.min_p,1.0)),-torch.inf)
        if self.top_p<1.0:
            sorted_scores,indices=scores.sort(descending=True)
            probs=sorted_scores.softmax(-1)
            mask=probs.cumsum(-1)-probs>max(0.,self.top_p)
            # Fixed-size scatter instead of boolean advanced indexing/nonzero,
            # which forces device synchronization for its dynamic output shape.
            sorted_scores.masked_fill_(mask,-torch.inf)
            scores.scatter_(0,indices,sorted_scores)
        return int(torch.multinomial(scores.softmax(-1),1,generator=self.generator).item())

    def append(self,token):
        if self.seen is not None:
            self.seen[token]=True
