"""Qwen base compression conditions and fixed-window quality scoring.

Packed byte counts are estimates; numerical execution reconstructs FP16 dense
weights. No sparse or low-bit inference acceleration is claimed.
"""
from __future__ import annotations

import gc
import gzip
import json
import math
import re
import time
from pathlib import Path

import torch

from .compression import eligible,prune_rows,quantize_groupwise,awq_scale,model_packed_bytes
from .core import atomic_json,disk_preflight,mark_complete,validate_manifest
from .training import atomic_torch_save

MODEL_ID="Qwen/Qwen2.5-1.5B"
CONDITIONS=["baseline"]+[f"p1_mag_{int(s*100)}" for s in (.25,.5,.75)] + [f"p2_wanda_{int(s*100)}" for s in (.25,.5,.75)] + ["p3_adaptive_50","p3_adaptive_75"] + [f"q1_int{b}" for b in (8,4,3)] + [f"q2_awq_int{b}" for b in (8,4,3)] + ["q3_mixed_int4budget","q3_mixed_int3budget","p2_wanda_2of4"]


def records(path):
    path=Path(path)
    if not path.is_file():raise FileNotFoundError(f"Run STAGE='prepare'; missing {path}")
    with gzip.open(path,"rt",encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def source_revision(assets):
    path=assets/"data"/"local_source_revisions.json"
    if not path.is_file():raise FileNotFoundError(f"Run STAGE='prepare'; missing source revision lock {path}")
    return json.loads(path.read_text(encoding="utf-8"))["revisions"]["model_base"]


def load_model(assets,device):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    revision=source_revision(assets)
    tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=revision,use_fast=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL_ID,revision=revision,
        torch_dtype=torch.float16,attn_implementation="sdpa",low_cpu_mem_usage=True).to(device).eval()
    return model,tokenizer,revision


@torch.inference_mode()
def calibration(model,assets,device,max_rows=128,samples_per_row=4):
    rows=records(assets/"data/public_locked/c4_calibration_locked.jsonl.gz")
    if len(rows)!=128:raise ValueError("Need exactly 128 C4 calibration windows")
    sums={};counts={};samples={};hooks=[]
    def hook(name):
        def record(module,args):
            x=args[0].detach().float().reshape(-1,args[0].shape[-1])
            sums[name]=sums.get(name,torch.zeros(x.shape[-1]))+x.square().sum(0).cpu()
            counts[name]=counts.get(name,0)+x.shape[0]
            samples.setdefault(name,[]).append(x[:samples_per_row].cpu().half())
        return record
    for name,module in eligible(model):hooks.append(module.register_forward_pre_hook(hook(name)))
    start=time.perf_counter()
    try:
        for i,row in enumerate(rows[:max_rows]):
            ids=torch.tensor([row["token_ids"]],device=device)
            model(input_ids=ids,use_cache=False)
            if (i+1)%16==0:print(f"Task 1 calibration {i+1}/{max_rows}",flush=True)
    finally:
        for handle in hooks:handle.remove()
    return {"norm":{n:(sums[n]/counts[n]).sqrt() for n in sums},
            "samples":{n:torch.cat(v,0) for n,v in samples.items()},
            "seconds":time.perf_counter()-start,
            "source_rows":[r["source_row"] for r in rows]}


def _sensitivity(model,cal,kind):
    values={}
    with torch.no_grad():
        for name,module in eligible(model):
            x=cal["samples"][name].float().to(module.weight.device)
            w=module.weight.detach().float()
            if kind=="prune":
                proposed,_=prune_rows(w,.5,cal["norm"][name].to(w.device))
            else:
                proposed,_=awq_scale(w,x,4)
            error=((x@(w-proposed.float()).T).square().mean()).item()
            values[name]=max(error,1e-12)
    return values


def _adaptive_sparsity(model,sensitivity,target):
    names=[name for name,_ in eligible(model)]
    counts={name:module.weight.numel() for name,module in eligible(model)}
    log={name:math.log(sensitivity[name]) for name in names}
    mean=sum(log[name]*counts[name] for name in names)/sum(counts.values())
    # Bisection on a Lagrange offset enforces the global eligible-weight budget.
    left,right=-2.,2.
    for _ in range(60):
        shift=(left+right)/2
        rates={n:min(.85,max(.10,shift-.08*(log[n]-mean))) for n in names}
        achieved=sum(rates[n]*counts[n] for n in names)/sum(counts.values())
        if achieved<target:left=shift
        else:right=shift
    rates={n:min(.85,max(.10,right-.08*(log[n]-mean))) for n in names}
    return rates


def _mixed_bits(model,sensitivity,budget):
    modules=dict(eligible(model))
    names=list(modules)
    options=(2,3,4,8)
    def size(name,bits):
        w=modules[name].weight
        groups=math.ceil(w.shape[1]/128)
        return w.shape[0]*groups*(math.ceil(128*bits/8)+4)+w.shape[1]*2
    assigned={name:2 for name in names}
    # Greedy marginal sensitivity per added byte; deterministic name tie-break.
    used=sum(size(n,2) for n in names)
    uncompressed=model_packed_bytes(model,{n:0 for n in names})
    target=budget-uncompressed
    if used>target:raise ValueError("Even all-INT2 exceeds matched packed budget")
    while True:
        candidates=[]
        for name in names:
            i=options.index(assigned[name])
            if i==len(options)-1:continue
            next_bits=options[i+1]
            extra=size(name,next_bits)-size(name,assigned[name])
            if used+extra<=target:
                utility=sensitivity[name]*(1/assigned[name]**2-1/next_bits**2)/extra
                candidates.append((utility,name,next_bits,extra))
        if not candidates:break
        _,name,bits,extra=max(candidates)
        assigned[name]=bits;used+=extra
    return assigned


def apply_condition(model,condition,cal):
    modules=dict(eligible(model))
    packed={};details={"condition":condition,"projection":{}}
    sensitivity=None
    if condition.startswith("p3"):
        sensitivity=_sensitivity(model,cal,"prune")
        target=.5 if condition.endswith("50") else .75
        allocations=_adaptive_sparsity(model,sensitivity,target)
        details["sensitivity"]=sensitivity;details["allocation"]=allocations
    elif condition.startswith("q3"):
        sensitivity=_sensitivity(model,cal,"quant")
        budget_bits=4 if "int4" in condition else 3
        base_bytes={name:quantize_groupwise(module.weight,budget_bits)[1]["packed_bytes"]+module.weight.shape[1]*2
                    for name,module in modules.items()}
        budget=model_packed_bytes(model,base_bytes)
        allocations=_mixed_bits(model,sensitivity,budget)
        details.update(sensitivity=sensitivity,allocation=allocations,budget_bytes=budget)
    else:allocations={}
    with torch.no_grad():
        for name,module in modules.items():
            w=module.weight.data
            record={}
            calibration_inputs=cal["samples"][name].float().to(w.device)
            if condition=="baseline":
                compressed=w
                packed[name]=w.numel()*2
            elif condition.startswith(("p1","p2","p3")):
                rate=allocations.get(name,int(condition.rsplit("_",1)[-1])/100 if condition[-2:].isdigit() else .5)
                norm=None if condition.startswith("p1") else cal["norm"][name].to(w.device)
                compressed,mask=prune_rows(w,rate,norm,condition.endswith("2of4"))
                zeros=w.numel()-mask.sum().item()
                packed[name]=math.ceil((w.numel()+16*(w.numel()-zeros))/8)
                scores=w.abs().float()*(norm.float()[None,:] if norm is not None else 1)
                histogram_values=scores.log1p()
                histogram_max=max(histogram_values.max().item(),1e-9)
                record={"zeros":zeros,"eligible_weights":w.numel(),"rate":zeros/w.numel(),
                        "representation":"mask_1bit_plus_fp16_nonzeros_estimate",
                        "score_log1p_histogram_32":torch.histc(histogram_values,bins=32,min=0,max=histogram_max).tolist(),
                        "score_log1p_histogram_max":histogram_max}
            else:
                bits=allocations.get(name,int(condition.split("int")[-1]) if "int" in condition and condition.split("int")[-1].isdigit() else 4)
                if condition.startswith("q1"):
                    compressed,record=quantize_groupwise(w,bits)
                else:
                    compressed,record=awq_scale(w,cal["samples"][name].to(w.device),bits)
                packed[name]=record["packed_bytes"]
                record["representation"]="packed_estimate_dense_fp16_execution"
            record["calibration_output_mse"]=((calibration_inputs@(w.float()-compressed.float()).T)
                .square().mean().item())
            module.weight.data.copy_(compressed.to(w.dtype))
            details["projection"][name]=record
    details["packed_model_bytes"]=model_packed_bytes(model,packed)
    if condition.startswith(("p1","p2","p3")):
        zeros=sum(x["zeros"] for x in details["projection"].values())
        weights=sum(x["eligible_weights"] for x in details["projection"].values())
        details.update(eligible_weights=weights,eligible_zeros=zeros,
                       achieved_eligible_sparsity=zeros/weights)
        target=(.5 if condition.endswith("2of4") else
                int(condition.rsplit("_",1)[-1])/100)
        details["target_eligible_sparsity"]=target
        if abs(zeros-round(weights*target))>sum(module.weight.shape[0] for module in modules.values()):
            raise AssertionError("Pruning budget exceeds per-row integer rounding tolerance")
    if condition.startswith("q3") and details["packed_model_bytes"]>details["budget_bytes"]:
        raise AssertionError("Mixed allocation exceeded matched Q2 budget")
    return details


@torch.inference_mode()
def evaluate_windows(model,rows,device,label):
    pooled_nll=0.;pooled_tokens=0;per_window=[]
    for i,row in enumerate(rows):
        ids=torch.tensor([row["token_ids"]],device=device)
        logits=model(input_ids=ids,use_cache=False).logits
        lo,hi=row["score_target_offsets"]
        target=ids[:,lo:hi]
        pred=logits[:,lo-1:hi-1].float().log_softmax(-1)
        nll=-pred.gather(-1,target[...,None]).sum().item()
        count=target.numel()
        if count!=row["scored_tokens"]:raise ValueError(f"Scored-token mismatch in {label} window {i}")
        pooled_nll+=nll;pooled_tokens+=count
        per_window.append({"source_row":row.get("source_row"),"token_offset":row.get("token_offset"),
                           "nll":nll,"tokens":count})
        if (i+1)%25==0:print(f"{label} {i+1}/{len(rows)} windows, {pooled_tokens} tokens",flush=True)
    if pooled_tokens!=50000:raise ValueError(f"{label}: expected 50000 scored tokens, got {pooled_tokens}")
    return {"nll":pooled_nll,"tokens":pooled_tokens,"mean_nll":pooled_nll/pooled_tokens,
            "perplexity":math.exp(pooled_nll/pooled_tokens),"windows":per_window}


@torch.inference_mode()
def evaluate_hellaswag(model,tokenizer,rows,device):
    def preprocess(value):
        value=value.strip().replace(" [title]", ". ")
        return re.sub(r"\[.*?\]", "", value).replace("  "," ")
    results=[]
    for i,row in enumerate(rows):
        ex=row["example"]
        context=ex.get("ctx_a","")+" "+ex.get("ctx_b","").capitalize()
        prompt=preprocess(ex.get("activity_label","")+": "+context)
        prompt_ids=tokenizer.encode(prompt,add_special_tokens=False)
        scores=[]
        endings=[preprocess(ending) for ending in ex["endings"]]
        for ending in endings:
            continuation=" "+ending
            ending_ids=tokenizer.encode(continuation,add_special_tokens=False)
            ids=torch.tensor([prompt_ids+ending_ids],device=device)
            logits=model(input_ids=ids,use_cache=False).logits.float().log_softmax(-1)
            start=len(prompt_ids)
            score=logits[0,start-1:-1].gather(-1,ids[0,start:,None]).sum().item()
            scores.append(score)
        label=int(ex["label"])
        normalized=[score/max(len(ending),1) for score,ending in zip(scores,endings)]
        results.append({"order":row["order"],"source_row_index":row["source_row_index"],
                        "label":label,"scores":scores,"acc":int(max(range(4),key=lambda j:scores[j])==label),
                        "acc_norm":int(max(range(4),key=lambda j:normalized[j])==label)})
        if (i+1)%100==0:print(f"HellaSwag {i+1}/{len(rows)} examples",flush=True)
    return {"examples":results,"accuracy":sum(x["acc"] for x in results)/len(results),
            "accuracy_norm":sum(x["acc_norm"] for x in results)/len(results),
            "count":len(results),"task_version":"lm-evaluation-harness hellaswag 1.0",
            "prompt_format":"preprocess(activity_label + ': ' + ctx_a + ' ' + capitalize(ctx_b)); continuation=' ' + preprocess(ending); acc_norm divides by ending character length"}


@torch.inference_mode()
def resource_timing(model,assets,device,repetitions=5):
    rows=records(assets/"data/public_locked/c4_calibration_locked.jsonl.gz")
    if len(rows)<4:raise ValueError("Timing prompts require four calibration windows")
    results={"representation":"dense_fp16_execution","repetitions":repetitions,
             "warmups":repetitions}
    torch.cuda.reset_peak_memory_stats()
    for length,prompt in ((512,rows[0]["token_ids"]),(2048,sum((r["token_ids"] for r in rows[:4]),[]))):
        ids=torch.tensor([prompt[:length]],device=device)
        if ids.shape[1]!=length:raise ValueError("Timing prompt length changed")
        for _ in range(repetitions):model(input_ids=ids,use_cache=True)
        torch.cuda.synchronize()
        times=[]
        for rep in range(repetitions):
            start=time.perf_counter()
            model(input_ids=ids,use_cache=True)
            torch.cuda.synchronize()
            times.append((time.perf_counter()-start)*1000)
            print(f"prefill {length} {rep+1}/{repetitions}",flush=True)
        results[f"prefill_{length}_ms"]=times
    ids=torch.tensor([rows[0]["token_ids"]],device=device)
    def decode():
        output=model(input_ids=ids,use_cache=True)
        cache=output.past_key_values
        token=output.logits[:,-1].argmax(-1,keepdim=True)
        for _ in range(64):
            output=model(input_ids=token,past_key_values=cache,use_cache=True)
            cache=output.past_key_values
            token=output.logits[:,-1].argmax(-1,keepdim=True)
    for _ in range(repetitions):decode()
    torch.cuda.synchronize()
    times=[]
    for rep in range(repetitions):
        start=time.perf_counter();decode();torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
        print(f"decode 64 tokens {rep+1}/{repetitions}",flush=True)
    results["decode_64_ms"]=times
    results["peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
    return results


@torch.inference_mode()
def batch_probe(model,assets,device,tolerance=5e-3):
    rows=records(assets/"data/public_locked/c4_calibration_locked.jsonl.gz")[:32]
    if len(rows)!=32:raise ValueError("Batch probe needs 32 fixed calibration windows")
    ids=torch.tensor([r["token_ids"] for r in rows],device=device)
    def scored(raw,targets):
        totals=torch.zeros(raw.shape[0],device=device,dtype=torch.float64)
        for start in range(0,targets.shape[1],16):
            chunk=raw[:,start:start+16,:].float()
            expected=targets[:,start:start+16]
            totals+=(chunk.logsumexp(-1)-chunk.gather(-1,expected[...,None]).squeeze(-1)).sum(-1).double()
        return totals.tolist()
    singles=[]
    start=time.perf_counter()
    for row in ids:
        logits=model(input_ids=row[None,:],use_cache=False).logits
        singles.extend(scored(logits[:,:-1],row[None,1:]))
    torch.cuda.synchronize()
    single_seconds=time.perf_counter()-start
    result={"examples":32,"scored_tokens":32*511,"batch1_seconds":single_seconds,
            "tolerance_mean_nll":tolerance}
    try:
        start=time.perf_counter()
        logits=model(input_ids=ids,use_cache=False).logits
        batched=scored(logits[:,:-1],ids[:,1:])
        torch.cuda.synchronize()
        result["batch32_seconds"]=time.perf_counter()-start
        result["max_mean_nll_difference"]=max(abs(a-b)/511 for a,b in zip(singles,batched))
        result["batch32_status"]="pass" if result["max_mean_nll_difference"]<=tolerance else "numerical_mismatch"
        if result["batch32_status"]!="pass":raise AssertionError("Batch32 changed per-example mean NLL beyond tolerance")
    except torch.cuda.OutOfMemoryError:
        result["batch32_status"]="OOM"
        torch.cuda.empty_cache()
    return result


def run(ctx):
    if ctx.assets is None:raise FileNotFoundError("Attach official atml-pa4-datasets and run prepare")
    if ctx.gpus<1:raise RuntimeError("Task 1 Qwen FP16 evaluation requires a CUDA GPU")
    jobs=([x for x in ctx.run_ids if x in CONDITIONS] if ctx.stage=="all" and ctx.run_ids is not None
          else ctx.run_ids) if ctx.run_ids is not None else CONDITIONS
    if not jobs:return
    if len(jobs)!=len(set(jobs)) or set(jobs)-set(CONDITIONS):
        raise ValueError(f"Invalid Task 1 RUN_IDS; valid: {CONDITIONS}")
    if "baseline" not in jobs:jobs=["baseline"]+jobs
    disk_preflight(ctx.output,10*2**30,"task1_compress")
    assets=ctx.assets;device="cuda:0"
    datasets={name:records(assets/f"data/public_locked/{filename}") for name,filename in
       (("wikitext","wikitext2_test_windows_locked.jsonl.gz"),
        ("c4","c4_validation_windows_locked.jsonl.gz"),
        ("hellaswag","hellaswag_val_locked.jsonl.gz"))}
    for condition in jobs:
        manifest=ctx.output/"evidence"/"task1_compress"/f"{condition}.json"
        if validate_manifest(manifest,ctx.output):
            print(f"Task 1 restored {condition}",flush=True);continue
        started=time.time()
        model,tokenizer,revision=load_model(assets,device)
        cal_path=ctx.output/"task1"/"calibration.pt"
        if cal_path.is_file():
            try:cal=torch.load(cal_path,map_location="cpu",weights_only=False)
            except Exception:
                cal_path.unlink(missing_ok=True)
                cal=calibration(model,assets,device)
                atomic_torch_save(cal_path,cal)
        else:
            cal=calibration(model,assets,device)
            cal_path.parent.mkdir(parents=True,exist_ok=True)
            atomic_torch_save(cal_path,cal)
        details=apply_condition(model,condition,cal)
        quality={name:evaluate_windows(model,datasets[name],device,name)
                 for name in ("wikitext","c4")}
        full_hella=(condition=="baseline" or condition in ("p1_mag_50","p2_wanda_50","p3_adaptive_50",
          "q1_int4","q1_int3","q2_awq_int4","q2_awq_int3","q3_mixed_int4budget","q3_mixed_int3budget"))
        quality["hellaswag"]=evaluate_hellaswag(model,tokenizer,
            datasets["hellaswag"] if full_hella else datasets["hellaswag"][:512],device)
        resources=resource_timing(model,assets,device)
        if condition=="baseline":resources["batch_probe"]=batch_probe(model,assets,device)
        path=ctx.output/"task1"/f"{condition}.json"
        atomic_json(path,{"condition":condition,"revision":revision,"details":details,
                          "quality":quality,"resources":resources,"seconds":time.time()-started,
                          "calibration_seconds":cal["seconds"]})
        mark_complete(ctx.output,"task1_compress",condition,[path,cal_path],
                      {"model":MODEL_ID,"revision":revision,"dense_fp16_execution":True})
        del model;gc.collect();torch.cuda.empty_cache()
