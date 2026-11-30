"""Official MQAR stream training, checkpoint evaluation, and two-GPU queue."""
from __future__ import annotations

import gzip
import importlib.util
import json
import multiprocessing as mp
import os
import random
import time
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import torch

from .core import atomic_json,mark_complete,validate_manifest,disk_preflight,latest_progress,save_progress
from .mqar import Model,Attention,EVAL_UPDATES,grid,run_ids,query_loss,schedule
from .training import save_checkpoint,restore_checkpoint


def record_intervention(ctx,choice,prediction,development_evidence):
    if not any((choice,prediction,development_evidence)):return
    if not all((choice,prediction,development_evidence)):
        raise ValueError("Set all three INTERVENTION_CHOICE, INTERVENTION_PREDICTION, and INTERVENTION_EVIDENCE in the first cell")
    if choice!="two_local_two_global":
        raise ValueError("Supported intervention choice: two_local_two_global")
    path=ctx.output/"intervention_decision.json"
    if path.is_file():
        prior=json.loads(path.read_text(encoding="utf-8"))
        if any(prior[key]!=value for key,value in (("choice",choice),("prediction",prediction),
                                                    ("development_evidence",development_evidence))):
            raise ValueError("A prior intervention decision already exists and cannot be changed after recording")
        return
    if list((ctx.output/"evidence/task2b_final").glob("*.json")):
        raise ValueError("Final-test results already exist; refusing a post-hoc intervention decision")
    development=list((ctx.output/"evidence/task2b_train").glob("*.json"))
    if not any(validate_manifest(x,ctx.output) for x in development):
        raise ValueError("Record the intervention after at least one validated development curve")
    atomic_json(path,{"choice":choice,"prediction":prediction,
                      "development_evidence":development_evidence,
                      "recorded_utc":datetime.now(timezone.utc).isoformat()})
    mark_complete(ctx.output,"task2b_decision","intervention_pretest",[path],
                  {"recorded_before_final_test":True})


def _staff_generator(assets:Path):
    path=assets/"scripts"/"mqar_generator.py"
    if not path.is_file():raise FileNotFoundError(f"Missing official generator: {path}")
    spec=importlib.util.spec_from_file_location("staff_mqar_generator",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def _tensor_batch(items,device):
    for item in items:
        if len(item["tokens"])!=256 or len(item["query_positions"])!=item["K"]:
            raise ValueError(f"Invalid staff MQAR record {item.get('id')}")
        if any(item["tokens"][p]!=item["tokens"][s]
               or item["tokens"][s+1]!=a or p-s!=d
               for p,s,a,d in zip(item["query_positions"],item["source_positions"],
                                  item["answer_ids"],item["distances"])):
            raise ValueError(f"Broken query/source invariant {item.get('id')}")
    ids=torch.tensor([x["tokens"] for x in items],device=device,dtype=torch.long)
    labels=torch.full_like(ids,-100)
    for b,item in enumerate(items):
        for position,answer in zip(item["query_positions"],item["answer_ids"]):
            labels[b,position]=answer
    if (labels!=-100).sum().item()!=sum(x["K"] for x in items):
        raise AssertionError("Query-only supervision count changed")
    return ids,labels


def _test_rows(assets,k,split="test"):
    if split not in ("test","development"):raise ValueError(split)
    path=assets/"data"/"mqar"/f"mqar_{split}.jsonl.gz"
    if not path.is_file():raise FileNotFoundError(f"Missing official frozen {split} stream: {path}")
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        rows=[json.loads(line) for line in stream if line.strip()]
    selected=[x for x in rows if x["K"]==k]
    counts={regime:sum(x["regime"]==regime for x in selected)
            for regime in ("near","far","mixed")}
    expected=1024 if split=="test" else 256
    if counts!={"near":expected,"far":expected,"mixed":expected}:
        raise ValueError(f"Official {split} counts differ from expected: {counts}")
    return selected


@torch.no_grad()
def evaluate(model,rows,device):
    model.eval();totals={}
    for start in range(0,len(rows),32):
        chunk=rows[start:start+32]
        ids,labels=_tensor_batch(chunk,device)
        pred=model(ids).argmax(-1)
        for b,item in enumerate(chunk):
            key=item["regime"]
            bucket=totals.setdefault(key,{"correct":0,"total":0,"distance_bins":{}})
            for pos,answer,distance in zip(item["query_positions"],item["answer_ids"],item["distances"]):
                good=int(pred[b,pos].item()==answer)
                bin_name=next(f"[{lo},{hi})" for lo,hi in ((0,32),(32,64),(64,128),(128,256)) if lo<=distance<hi)
                bucket["correct"]+=good;bucket["total"]+=1
                db=bucket["distance_bins"].setdefault(bin_name,{"correct":0,"total":0})
                db["correct"]+=good;db["total"]+=1
    for bucket in totals.values():bucket["accuracy"]=bucket["correct"]/bucket["total"]
    model.train()
    return totals


def _parse(run_id):
    for method,k,regime in grid():
        for seed in (6304,6305,6306):
            if run_id==f"mqar_{method}_k{k}_{regime}_seed{seed}":
                return method,k,regime,seed
    raise ValueError(f"Unknown MQAR run ID {run_id}")


def _load_history(checkpoint):
    if checkpoint is None or not checkpoint.is_file():
        return {"train": [], "eval": {}}
    return torch.load(checkpoint,map_location="cpu",weights_only=False).get("extra") or {"train": [], "eval": {}}


def _one(assets,output,run_id,gpu):
    method,k,regime,seed=_parse(run_id)
    if method=="intervention":
        decision=output/"intervention_decision.json"
        if not decision.is_file():
            raise RuntimeError("Task 2B intervention requires output/intervention_decision.json with choice='two_local_two_global', development_evidence, and prediction recorded before final evaluation")
        obj=json.loads(decision.read_text(encoding="utf-8"))
        if obj.get("choice")!="two_local_two_global" or not obj.get("development_evidence") or not obj.get("prediction"):
            raise ValueError(f"Incomplete intervention decision: {decision}")
    run_dir=output/"mqar"/run_id
    run_dir.mkdir(parents=True,exist_ok=True)
    manifest=output/"evidence"/"task2b_train"/f"{run_id}.json"
    if validate_manifest(manifest,output):
        print(f"[GPU {gpu}] restored completed {run_id}",flush=True);return
    lock=run_dir/"claim.lock"
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,f"pid={os.getpid()}\n".encode());os.close(fd)
    try:
        torch.cuda.set_device(gpu)
        device=f"cuda:{gpu}"
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        generator=_staff_generator(assets)
        for check_regime in ("near","far","mixed"):
            for check_k in (4,8,16):
                generator.validate(generator.make_example("train",check_k,check_regime,0))
        development_rows=_test_rows(assets,k,"development")
        model=Model(method).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=.01)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:schedule(max(step,1))/8e-4)
        ckpt=latest_progress(output,"task2b_train",run_id)
        if ckpt is not None:
            step,position,_=restore_checkpoint(ckpt,model,optimizer,scheduler)
            print(f"[GPU {gpu}] restored {run_id} step {step}",flush=True)
        else:step,position=0,0
        history_path=run_dir/"history.json"
        history=_load_history(ckpt)
        started=time.time()
        for update in range(step+1,4501):
            batch=[generator.make_example("train",k,regime,seed*1_000_000+position+i) for i in range(32)]
            ids,labels=_tensor_batch(batch,device)
            optimizer.zero_grad(set_to_none=True)
            loss=query_loss(model(ids),labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();scheduler.step()
            position+=32
            history["train"].append({"update":update,"loss":float(loss.item()),"lr":optimizer.param_groups[0]["lr"]})
            if update in EVAL_UPDATES:
                history["eval"][str(update)]=evaluate(model,development_rows,device)
            if update%100==0 or update in EVAL_UPDATES:
                ckpt=save_progress(output,"task2b_train",run_id,update,
                    lambda path:save_checkpoint(path,model,optimizer,scheduler,None,update,position,extra=history))
                atomic_json(history_path,history)
                rate=update/max(time.time()-started,1e-9)
                print(f"[GPU {gpu}] {run_id} update={update}/4500 loss={loss.item():.4f} checkpoint={ckpt} elapsed={time.time()-started:.1f}s rate={rate:.2f}/s ETA={(4500-update)/max(rate,1e-9):.1f}s",flush=True)
        if set(map(int,history["eval"]))!=set(EVAL_UPDATES):
            raise AssertionError("Missing prescribed evaluation checkpoint")
        mark_complete(output,"task2b_train",run_id,[ckpt,history_path],
                      {"seed":seed,"k":k,"regime":regime,"method":method,"updates":4500,
                       "checkpoint_split":"development",
                       "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)})
    finally:
        lock.unlink(missing_ok=True)


def _worker(assets,output,queue,gpu):
    for run_id in queue:_one(Path(assets),Path(output),run_id,gpu)


def run(ctx):
    if ctx.assets is None:raise FileNotFoundError("Attach atml-pa4-datasets repository as Kaggle input")
    if ctx.gpus<1:raise RuntimeError("MQAR training requires at least one CUDA GPU")
    jobs=([x for x in ctx.run_ids if x in run_ids()] if ctx.stage=="all" and ctx.run_ids is not None
          else ctx.run_ids) if ctx.run_ids is not None else run_ids()
    decision=ctx.output/"intervention_decision.json"
    if ctx.run_ids is None and not decision.is_file():
        pending=[x for x in jobs if "_intervention_" in x]
        jobs=[x for x in jobs if x not in pending]
        print(f"PENDING human decision: {pending}. Record {decision} and rerun STAGE='task2b_train', RUN_IDS={pending!r}",flush=True)
    if not jobs:return
    invalid=sorted(set(jobs)-set(run_ids()))
    if invalid:raise ValueError(f"Invalid run IDs: {invalid}")
    if len(jobs)!=len(set(jobs)):raise ValueError("Duplicate RUN_IDS")
    # Each worker has a disjoint queue; no two workers claim the same run.
    workers=min(ctx.gpus,2)
    disk_preflight(ctx.output,workers*2*2**30+len(jobs)*20*2**20,"task2b_train")
    queues=[jobs[i::workers] for i in range(workers)]
    if workers==1:
        _worker(str(ctx.assets),str(ctx.output),queues[0],0)
    else:
        context=mp.get_context("spawn")
        processes=[context.Process(target=_worker,args=(str(ctx.assets),str(ctx.output),queues[i],i)) for i in range(workers)]
        for process in processes:process.start()
        for process in processes:process.join()
        if any(p.exitcode for p in processes):raise RuntimeError(f"MQAR workers failed: {[p.exitcode for p in processes]}")
    _inference_sweep(ctx)
    if decision.is_file():
        _final_evaluate(ctx)
    else:
        print("PENDING final MQAR test evaluation until intervention decision and prediction are recorded",flush=True)


def _final_evaluate(ctx):
    decision=json.loads((ctx.output/"intervention_decision.json").read_text(encoding="utf-8"))
    if not all(decision.get(x) for x in ("choice","prediction","development_evidence")):
        raise ValueError("Intervention decision is incomplete")
    for run_id in run_ids():
        train_marker=ctx.output/"evidence/task2b_train"/f"{run_id}.json"
        if not validate_manifest(train_marker,ctx.output):continue
        final_marker=ctx.output/"evidence/task2b_final"/f"{run_id}.json"
        if validate_manifest(final_marker,ctx.output):continue
        method,k,regime,seed=_parse(run_id)
        checkpoint=latest_progress(ctx.output,"task2b_train",run_id)
        if checkpoint is None:raise FileNotFoundError(f"Missing trained checkpoint for {run_id}")
        device="cuda:0"
        torch.cuda.set_device(0)
        model=Model(method).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=.01)
        restore_checkpoint(checkpoint,model,optimizer)
        rows=_test_rows(ctx.assets,k,"test")
        result=evaluate(model,rows,device)
        if method=="dense":
            for block in model.blocks:block.attn.method="window"
            result["dense_test_time_window_mask"]=evaluate(model,rows,device)
            for block in model.blocks:block.attn.method="dense"
        path=ctx.output/"mqar"/run_id/"final_test.json"
        atomic_json(path,{"run_id":run_id,"split":"test","decision":decision,
                          "metrics":result,"seed":seed})
        mark_complete(ctx.output,"task2b_final",run_id,[path],{"split":"test"})
        print(f"MQAR final test {run_id} complete",flush=True)
        del model;torch.cuda.empty_cache()


def _inference_sweep(ctx):
    marker=ctx.output/"evidence/task2b_inference"/"operators.json"
    if validate_manifest(marker,ctx.output):return
    import math
    rows=[];batch=32;heads=4;dim=32
    methods=("dense","window","linear","dilated") + (("intervention",) if (ctx.output/"intervention_decision.json").is_file() else ())
    for method in methods:
        operator=Attention(method).to("cuda:0").eval()
        for length in (256,1024,4096,8192):
            local_pairs=sum(min(i+1,64) for i in range(length))
            sparse_pairs=sum(min(i//4+1,64) for i in range(length))
            pairs={"dense":heads*length*(length+1)//2,
                   "window":heads*local_pairs,
                   "linear":None,
                   "dilated":2*local_pairs+2*sparse_pairs,
                   "intervention":2*local_pairs+2*length*(length+1)//2}[method]
            record={"method":method,"length":length,"batch":batch,"heads":heads,
                    "head_dim":dim,"theoretical_pairs_per_sequence":pairs,
                    "persistent_linear_state_bytes_per_layer":heads*(dim*dim+dim)*2 if method=="linear" else None,
                    "implementation":"dense score/mask" if method!="linear" else "materialized prefix state tensor"}
            estimated=(batch*heads*length*dim*dim*4 if method=="linear" else
                       batch*heads*length*length*4)
            free,_=torch.cuda.mem_get_info(0)
            record["estimated_largest_intermediate_bytes"]=estimated
            if estimated>free*.7:
                record["status"]="predicted_oom"
                rows.append(record)
                print(f"MQAR inference {method} T={length} predicted OOM: {estimated/2**30:.1f} GiB largest intermediate",flush=True)
                continue
            try:
                x=torch.randn(batch,length,128,device="cuda:0")
                torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode():
                    for _ in range(3):operator(x)
                    torch.cuda.synchronize()
                    timings=[]
                    for _ in range(5):
                        start=time.perf_counter();operator(x);torch.cuda.synchronize()
                        timings.append((time.perf_counter()-start)*1000)
                record["forward_ms"]=timings
                record["peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
                del x
            except (RuntimeError,torch.cuda.OutOfMemoryError) as exc:
                record["status"]="OOM" if "out of memory" in str(exc).lower() else "unsupported"
                record["error"]=str(exc)[:500]
                torch.cuda.empty_cache()
            rows.append(record)
            print(f"MQAR inference {method} T={length} {record.get('status','complete')}",flush=True)
        del operator;torch.cuda.empty_cache()
    path=ctx.output/"mqar"/"inference_sweep.json"
    atomic_json(path,rows)
    mark_complete(ctx.output,"task2b_inference","operators",[path],{"batch":batch})
