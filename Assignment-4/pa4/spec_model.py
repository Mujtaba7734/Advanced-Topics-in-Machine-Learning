"""Exact cached speculative sampling for causal HF models with shared token IDs."""
from __future__ import annotations

import time
import torch


def _device(model):return next(model.parameters()).device


def _sync(device):
    if device.type=="cuda":torch.cuda.synchronize(device)


def _distribution(logits):
    return logits.float().softmax(-1)


def _sample(prob,generator):
    return int(torch.multinomial(prob,1,generator=generator).item())


def _forward(model,tokens,cache):
    device=_device(model)
    inputs=torch.tensor([tokens],device=device,dtype=torch.long)
    length=cache.get_seq_length()
    positions=torch.arange(length,length+len(tokens),device=device)
    with torch.inference_mode():
        out=model(input_ids=inputs,past_key_values=cache,use_cache=True,
                  cache_position=positions,position_ids=positions[None,:])
    return out.logits[0]


def _new_cache(model):
    from transformers import DynamicCache
    return DynamicCache(config=model.config)


def generate(target,draft,prompt_ids,gamma,max_new,seed,eos_id=None,cache_factory=None):
    """One target forward verifies each proposed block; rejected caches are cropped.

    Sampling is temperature 1 and top-p 1. Returns output IDs and four-part
    round timing. The two models must share tokenizer IDs and prompt formatting.
    """
    if gamma not in (2,4):raise ValueError("PA4 proposal lengths are 2 and 4")
    if not prompt_ids:raise ValueError("Empty prompt")
    device=_device(target)
    if _device(draft)!=device:raise ValueError("Target and draft must share a device")
    generator=torch.Generator(device=device).manual_seed(seed)
    make_cache=cache_factory or _new_cache
    tc,dc=make_cache(target),make_cache(draft)
    start=time.perf_counter()
    target_next=_forward(target,prompt_ids,tc)[-1]
    draft_next=_forward(draft,prompt_ids,dc)[-1]
    _sync(device)
    prefill=time.perf_counter()-start
    output=[];rounds=[]
    while len(output)<max_new:
        prefix_length=tc.get_seq_length()
        if dc.get_seq_length()!=prefix_length:
            raise AssertionError("Draft and target cache lengths diverged")
        proposal=[];q_saved=[];draft_seconds=verify_seconds=sample_seconds=cache_seconds=0.
        for _ in range(min(gamma,max_new-len(output))):
            start=time.perf_counter()
            q=_distribution(draft_next)
            token=_sample(q,generator)
            proposal.append(token);q_saved.append(q)
            _sync(device);sample_seconds+=time.perf_counter()-start
            start=time.perf_counter()
            draft_next=_forward(draft,[token],dc)[-1]
            _sync(device);draft_seconds+=time.perf_counter()-start
            if token==eos_id:break
        start=time.perf_counter()
        verify_logits=_forward(target,proposal,tc)
        _sync(device);verify_seconds=time.perf_counter()-start
        accepted=0;emitted=[];rejected=False;bonus=False
        for j,token in enumerate(proposal):
            start=time.perf_counter()
            p=_distribution(target_next if j==0 else verify_logits[j-1])
            q=q_saved[j]
            acceptance=torch.minimum(torch.ones_like(p[token]),p[token]/q[token])
            if torch.rand((),device=device,generator=generator)<acceptance:
                emitted.append(token);accepted+=1
                _sync(device);sample_seconds+=time.perf_counter()-start
                if token==eos_id:break
            else:
                residual=(p-q).clamp_min(0)
                if residual.sum()<=0:raise FloatingPointError("Rejected proposal has zero residual")
                replacement=_sample(residual/residual.sum(),generator)
                emitted.append(replacement);rejected=True
                _sync(device);sample_seconds+=time.perf_counter()-start
                start=time.perf_counter()
                tc.crop(prefix_length+accepted)
                dc.crop(prefix_length+accepted)
                target_next=_forward(target,[replacement],tc)[-1]
                draft_next=_forward(draft,[replacement],dc)[-1]
                _sync(device);cache_seconds+=time.perf_counter()-start
                break
        if not rejected and accepted==len(proposal):
            target_next=verify_logits[-1]
            if (not emitted or emitted[-1]!=eos_id) and len(output)+len(emitted)<max_new:
                start=time.perf_counter()
                token=_sample(_distribution(target_next),generator)
                emitted.append(token);bonus=True
                _sync(device);sample_seconds+=time.perf_counter()-start
                start=time.perf_counter()
                target_next=_forward(target,[token],tc)[-1]
                draft_next=_forward(draft,[token],dc)[-1]
                _sync(device);cache_seconds+=time.perf_counter()-start
        output.extend(emitted)
        rounds.append({"proposed":len(proposal),"accepted":accepted,"emitted":len(emitted),
                       "rejected":rejected,"bonus":bonus,"draft_seconds":draft_seconds,
                       "verify_seconds":verify_seconds,"sampling_seconds":sample_seconds,
                       "cache_seconds":cache_seconds,
                       "target_cache_length":tc.get_seq_length(),
                       "draft_cache_length":dc.get_seq_length()})
        if tc.get_seq_length()!=dc.get_seq_length():
            raise AssertionError("Cache lengths differ after round")
        if eos_id is not None and eos_id in emitted:break
    return {"tokens":output[:max_new],"rounds":rounds,"prefill_seconds":prefill,
            "eos":eos_id is not None and eos_id in output,
            "truncated":len(output)>=max_new and (eos_id is None or eos_id not in output)}
