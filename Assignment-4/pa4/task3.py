"""Task 3 forward-KL LoRA distillation on fixed prompt quotas."""
from __future__ import annotations

import gc
import gzip
import json
import random
import time
from pathlib import Path

import torch

from .core import atomic_json,disk_preflight,mark_complete,validate_manifest,latest_progress,save_progress
from .hf_generate import seeded_generate
from .training import atomic_torch_save,rng_state,set_rng_state

TARGET="Qwen/Qwen2.5-1.5B-Instruct"
DRAFT="Qwen/Qwen2.5-0.5B-Instruct"
METHODS=("offpolicy","onpolicy")
SEEDS=(6304,6305)


def run_ids():return [f"distill_{method}_seed{seed}" for method in METHODS for seed in SEEDS]


def _read(path):
    opener=gzip.open if str(path).endswith(".gz") else open
    with opener(path,"rt",encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _prompts(assets):
    math_rows=_read(assets/"data/public_locked/gsm8k_train_locked.jsonl.gz")
    short_rows=_read(assets/"data/short_form/short_train.jsonl")
    if len(math_rows)!=500 or len(short_rows)!=300:raise ValueError("Task 3 train IDs incomplete")
    return {"math":[{"id":f"GSM8K-{x['order']:04d}","text":x["example"]["question"]} for x in math_rows],
            "short":[{"id":x["id"],"text":x["input"]} for x in short_rows]}


def _revision(assets,name):
    path=assets/"data/local_source_revisions.json"
    if not path.is_file():raise FileNotFoundError(f"Run prepare; missing {path}")
    return json.loads(path.read_text())["revisions"][name]


def _models(assets):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import LoraConfig,get_peft_model
    revision_t=_revision(assets,"model_target")
    revision_d=_revision(assets,"model_draft")
    tokenizer=AutoTokenizer.from_pretrained(TARGET,revision=revision_t)
    draft_tokenizer=AutoTokenizer.from_pretrained(DRAFT,revision=revision_d)
    for prompt in ("Example 123","Hello there","A complicated example with π"):
        if tokenizer.encode(prompt)!=draft_tokenizer.encode(prompt):
            raise RuntimeError("Target and draft token IDs differ")
    target=AutoModelForCausalLM.from_pretrained(TARGET,revision=revision_t,
        torch_dtype=torch.float16,attn_implementation="sdpa",low_cpu_mem_usage=True).to("cuda:0").eval()
    for parameter in target.parameters():parameter.requires_grad_(False)
    student=AutoModelForCausalLM.from_pretrained(DRAFT,revision=revision_d,
        torch_dtype=torch.float16,attn_implementation="sdpa",low_cpu_mem_usage=True).to("cuda:0")
    adapter=LoraConfig(r=8,lora_alpha=16,lora_dropout=0,
        target_modules=["q_proj","k_proj","v_proj","o_proj"],task_type="CAUSAL_LM")
    student=get_peft_model(student,adapter)
    for parameter in student.parameters():
        if parameter.requires_grad:parameter.data=parameter.data.float()
    return target,student,tokenizer,{"target":revision_t,"draft":revision_d}


def _prompt_ids(tokenizer,text):
    return tokenizer.apply_chat_template([{"role":"user","content":text}],
        tokenize=True,add_generation_prompt=True)


@torch.inference_mode()
def _rollout(model,tokenizer,text,cap,seed):
    ids=_prompt_ids(tokenizer,text)
    tensor=torch.tensor([ids],device="cuda:0")
    output=seeded_generate(model,seed,tensor,max_new_tokens=cap,do_sample=True,temperature=1.,top_p=1.,
                           top_k=0,pad_token_id=tokenizer.eos_token_id)
    response=output[0,len(ids):].tolist()
    terminated="eos" if response and response[-1]==tokenizer.eos_token_id else "cap"
    return response,terminated


def _schedule(prompts,seed):
    rng=random.Random(seed)
    lists={key:list(value) for key,value in prompts.items()}
    for values in lists.values():rng.shuffle(values)
    return lists


def _next_prompt(lists,counters,category):
    values=lists[category]
    item=values[counters[category]%len(values)]
    counters[category]+=1
    return item


def _teacher_pool(target,tokenizer,prompts,seed,output):
    pool_id=f"teacher_seed{seed}"
    path=latest_progress(output,"task3_pool",pool_id)
    if path is not None:
        rows=json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows,list) or len(rows)>800:raise ValueError("Malformed frozen teacher pool")
    else:rows=[]
    index=0
    for category,values in prompts.items():
        for i,item in enumerate(values):
            if index<len(rows):
                if rows[index]["source_id"]!=item["id"]:raise ValueError("Frozen pool order changed")
                index+=1;continue
            response,termination=_rollout(target,tokenizer,item["text"],
                192 if category=="math" else 32,seed+100_003*len(rows))
            rows.append({"source_id":item["id"],"category":category,"prompt":item["text"],
                         "rollout_seed":seed+100_003*len(rows),"response_token_ids":response,
                         "termination":termination,"teacher_scored_tokens":len(response)})
            index+=1
            path=save_progress(output,"task3_pool",pool_id,len(rows),
                               lambda target:atomic_json(target,rows))
            if len(rows)%40==0:print(f"teacher pool {len(rows)}/800",flush=True)
    if len(rows)!=800:raise AssertionError("Teacher pool incomplete")
    return rows,path


def _kl_sum(target,student,prompt_ids,response,start,end):
    """Score response positions [start,end); keep no token-level vocab archive."""
    prefix=prompt_ids+response[:end]
    device=next(student.parameters()).device
    ids=torch.tensor([prefix],device=device)
    lo=len(prompt_ids)+start-1;hi=len(prompt_ids)+end-1
    with torch.no_grad():
        teacher_logits=target(input_ids=ids,use_cache=False).logits[:,lo:hi].float()
        teacher_logp=teacher_logits.log_softmax(-1)
        teacher_p=teacher_logp.exp()
    with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=="cuda"):
        student_logits=student(input_ids=ids,use_cache=False).logits[:,lo:hi].float()
        student_logp=student_logits.log_softmax(-1)
        loss=(teacher_p*(teacher_logp-student_logp)).sum()
    return loss


def _save(path,student,optimizer,scaler,state):
    from peft import get_peft_model_state_dict
    atomic_torch_save(path,{"adapter":get_peft_model_state_dict(student),
        "optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),
        "rng":rng_state(),"state":state})


def _restore(path,student,optimizer,scaler):
    from peft import set_peft_model_state_dict
    data=torch.load(path,map_location="cpu",weights_only=False)
    set_peft_model_state_dict(student,data["adapter"])
    optimizer.load_state_dict(data["optimizer"])
    scaler.load_state_dict(data["scaler"])
    set_rng_state(data["rng"])
    return data["state"]


def _one(ctx,method,seed):
    run_id=f"distill_{method}_seed{seed}"
    manifest=ctx.output/"evidence/task3_distill"/f"{run_id}.json"
    if validate_manifest(manifest,ctx.output):
        print(f"Restored completed {run_id}",flush=True);return
    random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    started=time.time()
    prompts=_prompts(ctx.assets)
    target,student,tokenizer,revisions=_models(ctx.assets)
    order=_schedule(prompts,seed)
    optimizer=torch.optim.AdamW((p for p in student.parameters() if p.requires_grad),lr=3e-4,weight_decay=.01)
    scaler=torch.amp.GradScaler("cuda")
    run_dir=ctx.output/"task3"/run_id
    run_dir.mkdir(parents=True,exist_ok=True)
    checkpoint=latest_progress(ctx.output,"task3_distill",run_id)
    pool,pool_path=_teacher_pool(target,tokenizer,prompts,seed,ctx.output) if method=="offpolicy" else (None,None)
    state={"scored":{"math":0,"short":0},"counters":{"math":0,"short":0},
           "updates":0,"presentation":0,"pool_index":0,"history":[],"rollouts":[],"active":None}
    if checkpoint is not None:
        state=_restore(checkpoint,student,optimizer,scaler)
        print(f"Restored {run_id} update={state['updates']} scored={state['scored']}",flush=True)
    quotas={"math":30000,"short":10000}
    optimizer.zero_grad(set_to_none=True)
    pending=0;pending_loss=0.
    while any(state["scored"][key]<quota for key,quota in quotas.items()) or state.get("active") is not None:
        if state.get("active") is None:
            deficits={key:(quota-state["scored"][key])/quota for key,quota in quotas.items()}
            category=max(deficits,key=lambda key:(deficits[key],key))
            if category=="math" and state["scored"]["math"]>=quotas["math"]:category="short"
            if category=="short" and state["scored"]["short"]>=quotas["short"]:category="math"
            item=_next_prompt(order,state["counters"],category)
            rollout_seed=seed+state["presentation"]*100_003
            if method=="offpolicy":
                candidates=[x for x in pool if x["category"]==category and x["source_id"]==item["id"]]
                if len(candidates)!=1:raise AssertionError("Frozen teacher pool prompt mismatch")
                response=candidates[0]["response_token_ids"]
                termination=candidates[0]["termination"]
            else:
                response,termination=_rollout(student,tokenizer,item["text"],
                    192 if category=="math" else 32,rollout_seed)
            remaining=quotas[category]-state["scored"][category]
            was_truncated=len(response)>remaining
            response=response[:remaining]
            if was_truncated:termination="quota"
            if not response:
                state["presentation"]+=1
                if state["presentation"]>100000:raise RuntimeError("Too many zero-token rollouts")
                continue
            state["active"]={"item":item,"category":category,"response":response,
                             "termination":termination,"position":0,"rollout_seed":rollout_seed}
        active=state["active"]
        item=active["item"];category=active["category"];response=active["response"]
        prompt_ids=_prompt_ids(tokenizer,item["text"])
        position=active["position"]
        while position<len(response):
            take=min(len(response)-position,256-pending)
            with torch.enable_grad():
                loss=_kl_sum(target,student,prompt_ids,response,position,position+take)
                scaler.scale(loss/256).backward()
            pending+=take;position+=take;state["scored"][category]+=take
            active["position"]=position
            pending_loss+=float(loss.detach())
            finished=all(state["scored"][key]==quota for key,quota in quotas.items())
            if pending==256 or finished:
                scaler.unscale_(optimizer)
                if pending<256:
                    for param in student.parameters():
                        if param.grad is not None:param.grad.mul_(256/pending)
                torch.nn.utils.clip_grad_norm_((p for p in student.parameters() if p.requires_grad),1.)
                old_scale=scaler.get_scale()
                scaler.step(optimizer);scaler.update()
                skipped=scaler.get_scale()<old_scale
                optimizer.zero_grad(set_to_none=True)
                state["updates"]+=1
                state["history"].append({"update":state["updates"],"tokens":sum(state["scored"].values()),
                    "loss_sum":pending_loss,"skipped":skipped,"lr":optimizer.param_groups[0]["lr"]})
                pending=0;pending_loss=0.
                refresh_rollout=method=="onpolicy" and position<len(response)
                if refresh_rollout:
                    # The updated student must generate the next presentation.
                    response=response[:position]
                    active["response"]=response
                    active["termination"]="update_boundary"
                checkpoint=save_progress(ctx.output,"task3_distill",run_id,state["updates"],
                    lambda path:_save(path,student,optimizer,scaler,state))
                count=sum(state["scored"].values())
                rate=count/max(time.time()-started,1e-9)
                print(f"{run_id} GPU0 update={state['updates']} scored={count}/40000 loss={state['history'][-1]['loss_sum']:.4f} checkpoint={checkpoint} elapsed={time.time()-started:.1f}s tok/s={rate:.2f} ETA={(40000-count)/max(rate,1e-9):.1f}s",flush=True)
                if refresh_rollout:break
        state["rollouts"].append({"source_id":item["id"],"category":category,
            "rollout_seed":active["rollout_seed"],"response_token_ids":response,
            "termination":active["termination"],"teacher_scored_tokens":len(response)})
        state["presentation"]+=1
        state["active"]=None
        # The last update checkpoint can hold active.position == len(response).
        # On restore, the outer loop finalizes that presentation without scoring twice.
    if state["scored"]!=quotas:raise AssertionError("Distillation token quotas differ")
    summary=run_dir/"summary.json"
    atomic_json(summary,{"method":method,"seed":seed,"scored":state["scored"],
        "updates":state["updates"],"history":state["history"],
        "rollouts":state["rollouts"],"seconds":time.time()-started,
        "revisions":revisions,"trainable_parameters":sum(p.numel() for p in student.parameters() if p.requires_grad),
        "total_student_parameters":sum(p.numel() for p in student.parameters())})
    files=[checkpoint,summary]
    if method=="offpolicy":files.append(pool_path)
    mark_complete(ctx.output,"task3_distill",run_id,files,
                  {"method":method,"seed":seed,"scored":state["scored"]})
    del target,student;gc.collect();torch.cuda.empty_cache()


def run(ctx):
    if ctx.assets is None:raise FileNotFoundError("Attach official atml-pa4-datasets and run prepare")
    if ctx.gpus<1:raise RuntimeError("Task 3 distillation requires CUDA")
    jobs=([x for x in ctx.run_ids if x in run_ids()] if ctx.stage=="all" and ctx.run_ids is not None
          else ctx.run_ids) if ctx.run_ids is not None else run_ids()
    if not jobs:return
    if set(jobs)-set(run_ids()) or len(jobs)!=len(set(jobs)):
        raise ValueError(f"Invalid Task 3 RUN_IDS; valid {run_ids()}")
    disk_preflight(ctx.output,18*2**30,"task3_distill")
    for job in jobs:
        method,seed=job.split("_seed")
        _one(ctx,method.replace("distill_",""),int(seed))
