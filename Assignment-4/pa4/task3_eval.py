"""Merged-draft exact speculative and standalone held-out evaluations."""
from __future__ import annotations

import gc
import gzip
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

import torch

from .core import atomic_json,disk_preflight,mark_complete,validate_manifest,latest_progress
from .spec_model import generate as speculative_generate,_forward as cached_forward
from .hf_generate import seeded_generate
from .task3 import TARGET,DRAFT,_revision,_read,_prompt_ids

DRAFTS=("original","offpolicy_seed6304","offpolicy_seed6305",
        "onpolicy_seed6304","onpolicy_seed6305")


def _heldout(assets):
    math_rows=_read(assets/"data/public_locked/gsm8k_test_locked.jsonl.gz")
    short_rows=_read(assets/"data/short_form/short_test.jsonl")
    if len(math_rows)!=60 or len(short_rows)!=60:raise ValueError("Expected 120 fixed held-out prompts")
    rows=[{"id":f"GSM8K-{x['order']:04d}","text":x["example"]["question"],
           "gold":x["example"].get("answer","").split("####")[-1].strip(),"kind":"math"}
          for x in math_rows]
    rows.extend({"id":x["id"],"text":x["input"],"gold":x["answer"],
                 "kind":x["split"]} for x in short_rows)
    return rows


def _load_base(model_id,revision):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(model_id,revision=revision,
        torch_dtype=torch.float16,attn_implementation="sdpa",low_cpu_mem_usage=True).to("cuda:0").eval()


def _load_draft(ctx,name):
    if name=="original":return _load_base(DRAFT,_revision(ctx.assets,"model_draft")),None
    from peft import LoraConfig,get_peft_model,set_peft_model_state_dict
    merge_dir=ctx.output/"task3"/"merged"/name
    manifest=ctx.output/"evidence/task3_merge"/f"{name}.json"
    if validate_manifest(manifest,ctx.output):
        return _load_base(str(merge_dir),None),merge_dir
    source=latest_progress(ctx.output,"task3_distill","distill_"+name)
    if source is None:raise FileNotFoundError(f"Missing trained adapter for {name}; run STAGE='task3_distill', RUN_IDS=['distill_{name}']")
    disk_preflight(ctx.output,3*2**30,f"merge {name}")
    base=_load_base(DRAFT,_revision(ctx.assets,"model_draft"))
    config=LoraConfig(r=8,lora_alpha=16,lora_dropout=0,
        target_modules=["q_proj","k_proj","v_proj","o_proj"],task_type="CAUSAL_LM")
    wrapped=get_peft_model(base,config)
    adapter=torch.load(source,map_location="cpu",weights_only=False)["adapter"]
    set_peft_model_state_dict(wrapped,adapter)
    probe=torch.tensor([[151643,8948,198]],device="cuda:0")
    with torch.inference_mode():before=wrapped(input_ids=probe).logits.float()
    merged=wrapped.merge_and_unload().eval()
    with torch.inference_mode():after=merged(input_ids=probe).logits.float()
    error=(before-after).abs().max().item()
    if error>0.1:raise AssertionError(f"Merged logits differ by {error}; refusing evaluation")
    temp=merge_dir.with_name(name+".tmp")
    if not temp.resolve().is_relative_to(ctx.output.resolve()):
        raise ValueError("Unsafe temporary merge path")
    if temp.exists():shutil.rmtree(temp)
    temp.parent.mkdir(parents=True,exist_ok=True)
    merged.save_pretrained(temp,safe_serialization=True)
    files=list(temp.rglob("*"))
    if not any(x.name.endswith(".safetensors") for x in files):
        raise OSError("Merged checkpoint has no safetensors weights")
    if merge_dir.exists():
        if not merge_dir.resolve().is_relative_to(ctx.output.resolve()):
            raise ValueError("Unsafe merge replacement path")
        shutil.rmtree(merge_dir)
    os.replace(temp,merge_dir)
    report=merge_dir/"merge_validation.json"
    atomic_json(report,{"max_abs_logit_error":error,"source_adapter":str(source),
                        "draft_revision":_revision(ctx.assets,"model_draft")})
    mark_complete(ctx.output,"task3_merge",name,[x for x in merge_dir.rglob("*") if x.is_file()],
                  {"max_abs_logit_error":error})
    return merged,merge_dir


@torch.inference_mode()
def _target_only(model,prompt,max_new,seed,eos):
    from transformers import DynamicCache
    cache=DynamicCache(config=model.config)
    gen=torch.Generator(device="cuda:0").manual_seed(seed)
    started=time.perf_counter()
    logits=cached_forward(model,prompt,cache)[-1]
    torch.cuda.synchronize();prefill=time.perf_counter()-started
    output=[];started=time.perf_counter()
    while len(output)<max_new:
        token=int(torch.multinomial(logits.float().softmax(-1),1,generator=gen))
        output.append(token)
        if token==eos or len(output)>=max_new:break
        logits=cached_forward(model,[token],cache)[-1]
    torch.cuda.synchronize()
    return {"tokens":output,"prefill_seconds":prefill,"decode_seconds":time.perf_counter()-started,
            "eos":bool(output and output[-1]==eos)}


def _speed(ctx,target,draft,tokenizer,name,rows):
    for gamma in (2,4):
        for rep in (0,1):
            for i,row in enumerate(rows):
                run_id=f"{name}_g{gamma}_{row['id']}_r{rep}"
                manifest=ctx.output/"evidence/task3_speed"/f"{run_id}.json"
                if validate_manifest(manifest,ctx.output):continue
                prompt=_prompt_ids(tokenizer,row["text"])
                seed=6304+10007*i+rep
                torch.cuda.reset_peak_memory_stats()
                started=time.perf_counter()
                spec=speculative_generate(target,draft,prompt,gamma,64,seed,tokenizer.eos_token_id)
                torch.cuda.synchronize();spec_seconds=time.perf_counter()-started
                spec_peak=torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                adjacent=_target_only(target,prompt,64,seed,tokenizer.eos_token_id)
                target_peak=torch.cuda.max_memory_allocated()
                proposals=sum(x["proposed"] for x in spec["rounds"])
                accepted=sum(x["accepted"] for x in spec["rounds"])
                target_calls=sum(1+int(x["rejected"])+int(x["bonus"]) for x in spec["rounds"])
                target_step=adjacent["decode_seconds"]/max(len(adjacent["tokens"])-1,1)
                draft_step=sum(x["draft_seconds"] for x in spec["rounds"])/max(proposals,1)
                verification_step=sum(x["verify_seconds"] for x in spec["rounds"])/max(len(spec["rounds"]),1)
                c=draft_step/max(target_step,1e-9)
                v_gamma=verification_step/max(target_step,1e-9)
                alpha=accepted/max(proposals,1)
                projected=(1+sum(alpha**j for j in range(1,gamma+1)))/(gamma*c+v_gamma)
                threshold=None
                if gamma*c+v_gamma<1+gamma:
                    lo,hi=0.,1.
                    for _ in range(50):
                        mid=(lo+hi)/2
                        if 1+sum(mid**j for j in range(1,gamma+1))>gamma*c+v_gamma:hi=mid
                        else:lo=mid
                    threshold=hi
                components=sum(sum(x[key] for key in ("draft_seconds","verify_seconds",
                    "sampling_seconds","cache_seconds")) for x in spec["rounds"])
                result={"draft":name,"prompt_id":row["id"],"kind":row["kind"],
                    "gamma":gamma,"repetition":rep,"seed":seed,"speculative":spec,
                    "target_only":adjacent,"speculative_seconds":spec_seconds,
                    "target_only_seconds":adjacent["prefill_seconds"]+adjacent["decode_seconds"],
                    "accepted":accepted,"proposed":proposals,"acceptance":accepted/max(proposals,1),
                    "target_verifications":len(spec["rounds"]),"target_forward_calls":target_calls,
                    "target_passes_per_output_token":target_calls/max(len(spec["tokens"]),1),
                    "draft_forward_calls":proposals+sum(int(x["rejected"] or x["bonus"]) for x in spec["rounds"]),
                    "cost_ratio_c":c,"verification_ratio_vgamma":v_gamma,
                    "projected_speedup":projected,
                    "measured_speedup":(adjacent["prefill_seconds"]+adjacent["decode_seconds"])/max(spec_seconds,1e-9),
                    "break_even_acceptance":threshold,
                    "host_overhead_seconds":max(0.,spec_seconds-spec["prefill_seconds"]-components),
                    "speculative_peak_allocated_bytes":spec_peak,
                    "target_peak_allocated_bytes":target_peak}
                path=ctx.output/"task3"/"speed"/f"{run_id}.json"
                atomic_json(path,result)
                mark_complete(ctx.output,"task3_speed",run_id,[path],{"draft":name,"gamma":gamma})
                print(f"Task3 speed {name} gamma={gamma} rep={rep+1}/2 prompt={i+1}/120 accepted={accepted}/{proposals} elapsed={spec_seconds:.1f}s",flush=True)


def _fixed64_no_eos(ctx,target,draft,tokenizer,name,rows):
    """Diagnose length bias using the first 24 fixed math prompts and exactly 64 tokens."""
    selected=[row for row in rows if row["kind"]=="math"][:24]
    if len(selected)!=24:raise ValueError("Expected 24 fixed held-out math prompts")
    for i,row in enumerate(selected):
        run_id=f"{name}_{row['id']}"
        marker=ctx.output/"evidence/task3_fixed64"/f"{run_id}.json"
        if validate_manifest(marker,ctx.output):continue
        prompt=_prompt_ids(tokenizer,row["text"])
        seed=918273+i
        start=time.perf_counter()
        spec=speculative_generate(target,draft,prompt,4,64,seed,-1)
        torch.cuda.synchronize();spec_seconds=time.perf_counter()-start
        reference=_target_only(target,prompt,64,seed,-1)
        torch.cuda.synchronize()
        if len(spec["tokens"])!=64 or len(reference["tokens"])!=64:
            raise AssertionError("No-EOS diagnostic changed its exact 64-token cap")
        result={"draft":name,"prompt_id":row["id"],"gamma":4,"seed":seed,
                "eos_disabled":True,"tokens":64,"speculative_seconds":spec_seconds,
                "target_only_seconds":reference["prefill_seconds"]+reference["decode_seconds"],
                "speedup":(reference["prefill_seconds"]+reference["decode_seconds"])/max(spec_seconds,1e-9),
                "accepted":sum(x["accepted"] for x in spec["rounds"]),
                "proposed":sum(x["proposed"] for x in spec["rounds"]),
                "speculative_token_ids":spec["tokens"],"target_only_token_ids":reference["tokens"]}
        path=ctx.output/"task3/fixed64"/f"{run_id}.json"
        atomic_json(path,result)
        mark_complete(ctx.output,"task3_fixed64",run_id,[path],
                      {"draft":name,"prompt_id":row["id"],"tokens":64})
        print(f"Task3 fixed64 no-EOS {name} {i+1}/24 speedup={result['speedup']:.3f}",flush=True)


def _standalone(ctx,draft,tokenizer,name,rows):
    for i,row in enumerate(rows):
        run_id=f"{name}_{row['id']}"
        manifest=ctx.output/"evidence/task3_standalone"/f"{run_id}.json"
        if validate_manifest(manifest,ctx.output):continue
        prompt=_prompt_ids(tokenizer,row["text"])
        cap=512 if row["kind"]=="math" else 32
        seed=6304+10007*i
        inputs=torch.tensor([prompt],device="cuda:0")
        started=time.perf_counter()
        with torch.inference_mode():
            output=seeded_generate(draft,seed,inputs,max_new_tokens=cap,do_sample=True,temperature=1.,top_p=1.,
                top_k=0,pad_token_id=tokenizer.eos_token_id)[0,len(prompt):].tolist()
        torch.cuda.synchronize()
        text=tokenizer.decode(output,skip_special_tokens=True)
        matches=re.findall(r"(?<!\d)-?\d+(?:[.,]\d+)?(?!\d)",text)
        extracted=matches[-1].replace(",","") if matches else None
        correct=(extracted==str(row["gold"]).replace(",","")) if row["kind"]=="math" else (text.strip()==str(row["gold"]).strip())
        result={"draft":name,"prompt_id":row["id"],"kind":row["kind"],
            "gold":row["gold"],"text":text,"tokens":output,"extracted":extracted,
            "correct":correct,"format_compliant":text.strip()==str(row["gold"]).strip() if row["kind"]!="math" else None,
            "truncated":len(output)>=cap and (not output or output[-1]!=tokenizer.eos_token_id),
            "seconds":time.perf_counter()-started}
        path=ctx.output/"task3"/"standalone"/f"{run_id}.json"
        atomic_json(path,result)
        mark_complete(ctx.output,"task3_standalone",run_id,[path],{"draft":name})
        if (i+1)%20==0:print(f"Task3 standalone {name} {i+1}/120",flush=True)


def run(ctx):
    if ctx.assets is None:raise FileNotFoundError("Attach official atml-pa4-datasets and run prepare")
    if ctx.gpus<1:raise RuntimeError("Task 3 evaluation requires CUDA")
    jobs=([x for x in ctx.run_ids if x in DRAFTS] if ctx.stage=="all" and ctx.run_ids is not None
          else ctx.run_ids) if ctx.run_ids is not None else list(DRAFTS)
    if not jobs:return
    if set(jobs)-set(DRAFTS) or len(jobs)!=len(set(jobs)):
        raise ValueError(f"Invalid Task 3 evaluation RUN_IDS; valid {DRAFTS}")
    disk_preflight(ctx.output,16*2**30,"task3_evaluate")
    fixed_bank=ctx.assets/"data/prefix_banks/prefix_banks_locked.jsonl.gz"
    if not fixed_bank.is_file():
        raise FileNotFoundError(f"Run prepare on CUDA before Task 3 evaluation; missing {fixed_bank}")
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(TARGET,revision=_revision(ctx.assets,"model_target"))
    target=_load_base(TARGET,_revision(ctx.assets,"model_target"))
    rows=_heldout(ctx.assets)
    from .task3_prefix import build_bank,evaluate_alignment
    original,_=_load_draft(ctx,"original")
    build_bank(ctx,target,original,tokenizer,rows,"exact_spec_original_gamma4","original_gamma4")
    del original;gc.collect();torch.cuda.empty_cache()
    for name in jobs:
        draft,_=_load_draft(ctx,name)
        if name!="original":
            build_bank(ctx,target,draft,tokenizer,rows,"own_"+name,name)
        _speed(ctx,target,draft,tokenizer,name,rows)
        _fixed64_no_eos(ctx,target,draft,tokenizer,name,rows)
        _standalone(ctx,draft,tokenizer,name,rows)
        del draft;gc.collect();torch.cuda.empty_cache()
    for name in jobs:
        draft,_=_load_draft(ctx,name)
        evaluate_alignment(ctx,target,draft,tokenizer,name)
        del draft;gc.collect();torch.cuda.empty_cache()
    del target;gc.collect();torch.cuda.empty_cache()
