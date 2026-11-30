"""MQAR architecture, fixed grid, query-only loss, and resumable training.

The synthetic generator is exclusively for local correctness checks. Official
training must load the staff generator and frozen streams from the course assets.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

SEEDS = (6304, 6305, 6306)
EVAL_UPDATES = (500, 1000, 1500, 2000, 3000, 4500)


def grid() -> list[tuple[str, int, str]]:
    configs = []
    for k in (4,8,16): configs.append(("dense",k,"mixed"))
    configs.append(("dense",16,"near"))
    for k in (4,8,16): configs.append(("window",k,"near"))
    configs.append(("window",16,"mixed"))
    for k in (4,8,16): configs.append(("linear",k,"mixed"))
    for k in (4,16): configs.append(("dilated",k,"mixed"))
    configs.append(("intervention",16,"mixed"))
    assert len(configs) == 14
    return configs


def run_ids() -> list[str]:
    return [f"mqar_{method}_k{k}_{regime}_seed{seed}"
            for method,k,regime in grid() for seed in SEEDS]


def synthetic_example(k: int, regime: str, seed: int) -> dict:
    """Deterministic fixture, not a replacement for the supplied generator."""
    rng = random.Random(seed)
    keys = rng.sample(range(64,128),k)
    values = rng.sample(range(128,192),k)
    ids = [rng.randrange(2,64) for _ in range(256)]
    for i,(key,value) in enumerate(zip(keys,values)):
        ids[2*i:2*i+2] = [key,value]
    used = set(range(2*k))
    queries=[]
    for i in rng.sample(range(k),k):
        source=2*i
        if regime=="near":
            pool=[p for p in range(2*k,256) if 0<p-source<64 and p not in used]
        elif regime=="far":
            pool=[p for p in range(2*k,256) if 128<=p-source<=250 and p not in used]
        else:
            pool=[p for p in range(2*k,256) if p not in used]
        if not pool: raise ValueError("No valid disjoint query slot")
        position=rng.choice(pool)
        used.add(position)
        ids[position]=keys[i]
        queries.append({"source":source,"query":position,"answer":values[i],
                        "distance":position-source})
    return {"input_ids":ids,"queries":queries,"k":k,"regime":regime,"fixture":True}


def validate_example(item: dict) -> None:
    ids, q = item["input_ids"], item["queries"]
    k=item["k"]
    assert len(ids)==256 and len(q)==k and len({x["query"] for x in q})==k
    assert len(set(ids[0:2*k:2]))==k and len(set(ids[1:2*k:2]))==k
    assert all(64<=ids[x["source"]]<128 and 128<=x["answer"]<192
               and ids[x["source"]+1]==x["answer"] and ids[x["query"]]==ids[x["source"]]
               and x["distance"]==x["query"]-x["source"] for x in q)
    if item["regime"]=="near": assert all(x["distance"]<64 for x in q)
    if item["regime"]=="far": assert all(128<=x["distance"]<=250 for x in q)


def batch(items: list[dict], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    ids=torch.tensor([x["input_ids"] for x in items],device=device,dtype=torch.long)
    labels=torch.full_like(ids,-100)
    for b,item in enumerate(items):
        validate_example(item)
        for q in item["queries"]: labels[b,q["query"]]=q["answer"]
    assert (labels!=-100).sum().item()==sum(x["k"] for x in items)
    return ids,labels


class Attention(nn.Module):
    def __init__(self, method: str):
        super().__init__()
        self.method=method
        self.qkv=nn.Linear(128,384)
        self.out=nn.Linear(128,128)

    def forward(self,x):
        b,t,_=x.shape
        q,k,v=self.qkv(x).chunk(3,-1)
        q,k,v=(z.view(b,t,4,32).transpose(1,2) for z in (q,k,v))
        if self.method=="linear":
            q,k=F.elu(q)+1,F.elu(k)+1
            state=(k.unsqueeze(-1)*v.unsqueeze(-2)).cumsum(dim=2)
            norm=k.cumsum(dim=2)
            out=(q.unsqueeze(-2)@state).squeeze(-2)/(q*norm).sum(-1,keepdim=True).clamp_min(1e-6)
        else:
            positions=torch.arange(t,device=x.device)
            delta=positions[:,None]-positions[None,:]
            causal=delta>=0
            if self.method=="window":
                mask=causal & (delta<64)
            elif self.method=="dilated":
                local=causal & (delta<64)
                sparse=causal & (delta<=252) & ((delta%4)==0)
                mask=torch.stack([local,local,sparse,sparse],dim=0)
            elif self.method=="intervention":
                # Two local and two global heads, unchanged trainable parameter count.
                local=causal & (delta<64)
                mask=torch.stack([local,local,causal,causal],dim=0)
            else:
                mask=causal
            scores=(q@k.transpose(-1,-2))/math.sqrt(32)
            out=scores.masked_fill(~mask,-torch.inf).softmax(-1)@v
        return self.out(out.transpose(1,2).contiguous().view(b,t,128))


class Block(nn.Module):
    def __init__(self,method):
        super().__init__()
        self.norm1=nn.LayerNorm(128)
        self.attn=Attention(method)
        self.norm2=nn.LayerNorm(128)
        self.ff=nn.Sequential(nn.Linear(128,512),nn.GELU(),nn.Linear(512,128))
    def forward(self,x):
        x=x+self.attn(self.norm1(x))
        return x+self.ff(self.norm2(x))


class Model(nn.Module):
    def __init__(self,method):
        super().__init__()
        self.embed=nn.Embedding(256,128)
        self.blocks=nn.Sequential(Block(method),Block(method))
        self.norm=nn.LayerNorm(128)
        self.head=nn.Linear(128,256,bias=False)
        pos=torch.arange(256)[:,None]
        freq=torch.exp(torch.arange(0,128,2)*(-math.log(10000)/128))
        pe=torch.zeros(256,128)
        pe[:,0::2]=torch.sin(pos*freq)
        pe[:,1::2]=torch.cos(pos*freq)
        self.register_buffer("position",pe,persistent=False)
    def forward(self,ids):
        return self.head(self.norm(self.blocks(self.embed(ids)+self.position[:ids.shape[1]])))


def query_loss(logits,labels):
    return F.cross_entropy(logits.reshape(-1,256),labels.reshape(-1),ignore_index=-100)


def schedule(step:int,total:int=4500):
    return 8e-4*(step/200 if step<=200 else 1-.85*(step-200)/(total-200))
