"""Exact, stateless speculative sampler and joint-distribution toy test."""
from __future__ import annotations

import itertools
import math
import numpy as np


def one_round(prefix:list[int],target,draft,gamma:int,rng:np.random.Generator,
              max_new:int,eos:int|None=None,wrong_residual:bool=False):
    if gamma<1: raise ValueError(gamma)
    proposals=[]; q_probs=[]
    for _ in range(min(gamma,max_new)):
        q=np.asarray(draft(prefix+proposals),dtype=np.float64)
        q=q/q.sum()
        proposed=int(rng.choice(len(q),p=q))
        proposals.append(proposed); q_probs.append(q)
        if proposed==eos: break
    emitted=[]; accepted=0
    for j,proposed in enumerate(proposals):
        p=np.asarray(target(prefix+proposals[:j]),dtype=np.float64)
        p=p/p.sum()
        q=q_probs[j]
        if rng.random()<min(1.,p[proposed]/q[proposed]):
            emitted.append(proposed); accepted+=1
            if proposed==eos: break
        else:
            residual=p if wrong_residual else np.maximum(p-q,0.)
            residual=residual/residual.sum()
            emitted.append(int(rng.choice(len(p),p=residual)))
            break
    if accepted==len(proposals) and len(emitted)<max_new and (not emitted or emitted[-1]!=eos):
        p=np.asarray(target(prefix+proposals),dtype=np.float64)
        emitted.append(int(rng.choice(len(p),p=p/p.sum())))
    return emitted,{"proposed":len(proposals),"accepted":accepted,
                    "bonus":accepted==len(proposals) and len(emitted)>len(proposals)}


def generate(target,draft,gamma:int,length:int,rng,eos=None,wrong_residual=False):
    output=[]; stats=[]
    while len(output)<length:
        tokens,stat=one_round(output,target,draft,gamma,rng,length-len(output),eos,wrong_residual)
        if not tokens: raise RuntimeError("Empty speculative round")
        output.extend(tokens);stats.append(stat)
        if eos is not None and eos in tokens: break
    return output[:length],stats


def markov_test(trials:int=100_000,seed:int=6304):
    from scipy.stats import chi2
    target=np.array([[.50,.30,.20],[.20,.50,.30],[.30,.20,.50]])
    draft=np.array([[.15,.70,.15],[.60,.15,.25],[.25,.60,.15]])
    def distribution(matrix):
        return lambda prefix: matrix[prefix[-1] if prefix else 0]
    expected={seq: trials*math.prod(target[(seq[i-1] if i else 0),seq[i]] for i in range(3))
              for seq in itertools.product(range(3),repeat=3)}
    assert min(expected.values())>=10
    results={}
    for wrong in (False,True):
        rng=np.random.default_rng(seed)
        observed=dict.fromkeys(expected,0)
        for _ in range(trials):
            sequence,_=generate(distribution(target),distribution(draft),4,3,rng,
                                wrong_residual=wrong)
            observed[tuple(sequence)]+=1
        statistic=sum((observed[s]-n)**2/n for s,n in expected.items())
        results["negative_control" if wrong else "exact"]={"chi2":statistic,
            "p":float(chi2.sf(statistic,len(expected)-1)),"observed":observed}
    return {"expected":expected,"results":results,
            "passed":results["exact"]["p"]>=.01 and results["negative_control"]["p"]<.01}
