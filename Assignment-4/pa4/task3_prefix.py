"""Common-prefix banks and full-vocabulary agreement metrics."""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict

import torch

from .core import atomic_json,mark_complete,validate_manifest
from .spec_model import generate as speculative_generate
from .hf_generate import seeded_generate
from .task3 import _read,_prompt_ids


def _positions(length,prompt_id,bank):
    rng=random.Random(f"PA4-banks-v1:6304:{prompt_id}:{bank}")
    positions=[]
    for lo,hi,n in ((1,16,8),(17,32,8),(33,64,16),(65,192,16)):
        candidates=list(range(lo,min(hi,length)+1))
        positions.extend(sorted(rng.sample(candidates,min(n,len(candidates)))))
    return positions


def _bank_rows(prompt,bank,tokens,producer):
    return [{"prompt_id":prompt["id"],"prompt":prompt["text"],"kind":prompt["kind"],
             "bank":bank,"position":position,"response_prefix_token_ids":tokens[:position-1],
             "producer":producer} for position in _positions(len(tokens),prompt["id"],bank)]


def build_bank(ctx,target,draft,tokenizer,prompts,bank,producer):
    for i,prompt in enumerate(prompts):
        run_id=f"{bank}_{prompt['id']}"
        marker=ctx.output/"evidence/task3_bank"/f"{run_id}.json"
        if validate_manifest(marker,ctx.output):continue
        seed=6304+10007*i
        cap=192 if prompt["kind"]=="math" else 32
        ids=_prompt_ids(tokenizer,prompt["text"])
        if bank=="exact_spec_original_gamma4":
            result=speculative_generate(target,draft,ids,4,cap,seed,tokenizer.eos_token_id)
            tokens=result["tokens"]
        else:
            tensor=torch.tensor([ids],device="cuda:0")
            with torch.inference_mode():
                tokens=seeded_generate(draft,seed,tensor,max_new_tokens=cap,do_sample=True,temperature=1.,
                    top_p=1.,top_k=0,pad_token_id=tokenizer.eos_token_id)[0,len(ids):].tolist()
        rows=_bank_rows(prompt,bank,tokens,producer)
        path=ctx.output/"task3"/"banks"/f"{run_id}.json"
        atomic_json(path,rows)
        mark_complete(ctx.output,"task3_bank",run_id,[path],{"bank":bank,"producer":producer})
        if (i+1)%20==0:print(f"Task3 bank {bank} {i+1}/{len(prompts)}",flush=True)


def all_bank_rows(ctx):
    fixed_path=ctx.assets/"data/prefix_banks/prefix_banks_locked.jsonl.gz"
    if not fixed_path.is_file():
        raise FileNotFoundError(f"Run prepare on a CUDA GPU to create fixed prefix banks: {fixed_path}")
    rows=_read(fixed_path)
    short_kind={x["id"]:x["split"] for x in _read(ctx.assets/"data/short_form/short_test.jsonl")}
    for row in rows:
        row["kind"]="math" if row.get("domain")=="math" else short_kind.get(row["prompt_id"],"short")
    for marker in (ctx.output/"evidence/task3_bank").glob("*.json"):
        if not validate_manifest(marker,ctx.output):continue
        info=json.loads(marker.read_text(encoding="utf-8"))
        path=ctx.output/next(iter(info["files"]))
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    return rows


@torch.inference_mode()
def compare_group(target,draft,tokenizer,rows):
    ordered=sorted(rows,key=lambda x:x["position"])
    longest=ordered[-1]["response_prefix_token_ids"]
    for row in ordered:
        prefix=row["response_prefix_token_ids"]
        if longest[:len(prefix)]!=prefix:
            raise ValueError("Bank group contains non-shared prefixes")
    prompt=_prompt_ids(tokenizer,ordered[0]["prompt"])
    ids=torch.tensor([prompt+longest],device="cuda:0")
    p_logits=target(input_ids=ids,use_cache=False).logits.float()[0]
    q_logits=draft(input_ids=ids,use_cache=False).logits.float()[0]
    output=[]
    for row in ordered:
        at=len(prompt)+len(row["response_prefix_token_ids"])-1
        p=p_logits[at].softmax(-1)
        q=q_logits[at].softmax(-1)
        logp=p_logits[at].log_softmax(-1)
        logq=q_logits[at].log_softmax(-1)
        tv=(p-q).abs().sum().item()/2
        output.append({"prompt_id":row["prompt_id"],"bank":row["bank"],
            "position":row["position"],"kind":row.get("kind",row.get("domain")),
            "forward_kl":(p*(logp-logq)).sum().item(),
            "reverse_kl":(q*(logq-logp)).sum().item(),
            "tv":tv,"expected_acceptance":1-tv,
            "greedy_agreement":int(p.argmax()==q.argmax()),
            "position_bin":("1-16" if row["position"]<=16 else
                            "17-32" if row["position"]<=32 else
                            "33-64" if row["position"]<=64 else "65-192")})
    return output


def evaluate_alignment(ctx,target,draft,tokenizer,draft_name):
    groups=defaultdict(list)
    for row in all_bank_rows(ctx):
        groups[(row["bank"],row["prompt_id"])].append(row)
    for i,((bank,prompt_id),rows) in enumerate(sorted(groups.items())):
        run_id=f"{draft_name}_{bank}_{prompt_id}"
        marker=ctx.output/"evidence/task3_alignment"/f"{run_id}.json"
        if validate_manifest(marker,ctx.output):continue
        result=compare_group(target,draft,tokenizer,rows)
        path=ctx.output/"task3"/"alignment"/f"{run_id}.json"
        atomic_json(path,result)
        mark_complete(ctx.output,"task3_alignment",run_id,[path],
                      {"draft":draft_name,"bank":bank,"positions":len(result)})
        if (i+1)%30==0:print(f"Task3 alignment {draft_name} {i+1}/{len(groups)} groups",flush=True)
