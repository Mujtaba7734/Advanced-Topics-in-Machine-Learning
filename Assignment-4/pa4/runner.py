"""Notebook entry points. Unsupported data-dependent paths fail explicitly."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .core import Context,atomic_json,collect,disk_preflight,mark_complete,require_assets


def patch_prefix_generator(prepared:Path) -> bool:
    """Adapt the official writable setup copy to Transformers 4.57 generation API.

    The course script passes `generator=` to `model.generate`, which 4.57 rejects.
    Keep its per-prompt seed and all sampling parameters unchanged.
    """
    path=prepared/"scripts"/"setup_data.py"
    source=path.read_text(encoding="utf-8")
    old_seed="gen=torch.Generator(device='cuda').manual_seed(6304+10007*j+(0 if which=='teacher' else 123))"
    new_seed="torch.manual_seed(6304+10007*j+(0 if which=='teacher' else 123))"
    old_argument="generator=gen,pad_token_id=tok.eos_token_id"
    new_argument="pad_token_id=tok.eos_token_id"
    if new_seed in source and old_argument not in source:
        return False
    if source.count(old_seed)!=1 or source.count(old_argument)!=1:
        raise RuntimeError("Unexpected official prefix-bank generator code; inspect setup_data.py before patching")
    amended=source.replace(old_seed,new_seed).replace(old_argument,new_argument)
    temporary=path.with_name("setup_data.py.pa4.tmp")
    temporary.write_text(amended,encoding="utf-8")
    os.replace(temporary,path)
    print("Applied Transformers 4.57 generator compatibility patch to writable prepared_assets only",flush=True)
    return True


def preflight(ctx:Context):
    print(f"preflight: GPU count={ctx.gpus}, assets={ctx.assets}, output={ctx.output}",flush=True)
    if ctx.stage in ("task1_compress","task2b_train","task2c_cache","task3_distill","task3_evaluate","all"):
        if ctx.assets is None:
            print("PENDING: attach atml-pa4-datasets (scripts/setup_data.py, manifests, streams, JSONL, prefix banks, environment lock)",flush=True)
    if ctx.stage in ("task1_compress","task2b_train","task2a_attention","task2c_cache","task3_distill","task3_evaluate","all") and ctx.gpus==0:
        print("PENDING: GPU accelerator for selected experiment",flush=True)
    if ctx.run_ids:
        from .mqar import run_ids
        from .task1 import CONDITIONS
        from .task3 import run_ids as distill_run_ids
        from .task3_eval import DRAFTS
        from .task2c import POLICIES
        known=set(run_ids())|set(CONDITIONS)|set(distill_run_ids())|set(POLICIES)|set(DRAFTS)
        invalid=sorted(set(ctx.run_ids)-known)
        if invalid:raise ValueError(f"Unknown RUN_IDS: {invalid}; valid IDs: {sorted(known)}")


def prepare(ctx:Context):
    assets=require_assets(ctx,"prepare")
    if not (assets/"scripts"/"check_setup.py").is_file():
        raise FileNotFoundError(f"Incomplete course repository: {assets}")
    prepared=ctx.output/"prepared_assets"
    if not prepared.is_dir():
        disk_preflight(ctx.output,3*2**30,"prepare")
        shutil.copytree(assets,prepared,ignore=shutil.ignore_patterns(".git","__pycache__"))
    ctx.assets=prepared
    print(f"Preparing public data in writable {prepared}",flush=True)
    subprocess.run([sys.executable,"-m","pip","install","-r",str(prepared/"requirements-public.txt")],
                   check=True)
    subprocess.run([sys.executable,"-m","pip","install","-r",str(ctx.code/"requirements.txt")],
                   check=True)
    subprocess.run([sys.executable,"-u",str(prepared/"scripts"/"setup_data.py"),"--public"],
                   cwd=prepared,check=True)
    subprocess.run([sys.executable,"-u",str(prepared/"scripts"/"check_setup.py")],
                   cwd=prepared,check=True)
    if ctx.gpus:
        patch_prefix_generator(prepared)
        subprocess.run([sys.executable,"-u",str(prepared/"scripts"/"setup_data.py"),"--prefix-banks"],
                       cwd=prepared,check=True)
    files=[p for p in prepared.rglob("*") if p.is_file()]
    mark_complete(ctx.output,"prepare","official_data",files,
                  {"source":"https://github.com/AbDu11aHHH/atml-pa4-datasets",
                   "prefix_banks":(prepared/"data/prefix_banks/prefix_banks_locked.jsonl.gz").is_file()})


def smoke(ctx:Context):
    print("Running local unit tests and a small synthetic speculative sample",flush=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s",str(ctx.code/"tests"),"-v"],
                   cwd=ctx.code,check=True)
    from .speculative import markov_test
    result=markov_test(2000)
    if not result["passed"]:raise AssertionError("Small toy sampler check failed")
    path=ctx.output/"runs"/"smoke.json"
    atomic_json(path,{"synthetic_fixture":True,"toy_p":{k:v["p"] for k,v in result["results"].items()},
                      "unit_tests":"passed"})
    mark_complete(ctx.output,"smoke","synthetic_smoke",[path],{"synthetic_fixture":True})


def task2a_attention(ctx:Context):
    if ctx.gpus<1:raise RuntimeError("Task 2A needs a CUDA GPU for prescribed timing")
    from .attention import benchmark,numerical_check
    print("Task 2A: numerical check and 6 lengths x 2 dtypes x 3 operators",flush=True)
    disk_preflight(ctx.output,100*2**20,"task2a_attention")
    checks=numerical_check("cuda")
    rows=benchmark("cuda")
    path=ctx.output/"runs"/"task2a_attention.json"
    atomic_json(path,{"checks":checks,"benchmarks":rows})
    mark_complete(ctx.output,"task2a_attention","operator_grid",[path],
                  {"conditions":len(rows)})


def task2b_train(ctx:Context):
    from .mqar_train import run
    return run(ctx)


def task1_compress(ctx:Context):
    from .task1 import run
    return run(ctx)


def task2c_cache(ctx:Context):
    from .task2c import run
    return run(ctx)


def task3_distill(ctx:Context):
    from .task3 import run
    return run(ctx)


def task3_evaluate(ctx:Context):
    from .task3_eval import run
    return run(ctx)


def unsupported(ctx:Context,stage:str):
    require_assets(ctx,stage)
    raise NotImplementedError(f"{stage} has mathematical components but no validated end-to-end course-asset integration. See AUDIT.md. Do not treat this stage as complete.")


ENTRY={"prepare":prepare,"smoke":smoke,"task2a_attention":task2a_attention,
       "task2b_train":task2b_train,"task1_compress":task1_compress,
       "task2c_cache":task2c_cache,"task3_distill":task3_distill,
       "task3_evaluate":task3_evaluate}


def run_stage(ctx:Context,stage:str):
    started=time.time()
    print(f"[{stage}] starting {time.strftime('%Y-%m-%d %H:%M:%S')} planned={ctx.run_ids or 'all applicable'}",flush=True)
    try:
        if stage=="collect":
            result=collect(ctx.output)
            from .aggregate import aggregate
            aggregate(ctx.output)
            print(f"Collected {result['validated_runs']} validated runs",flush=True)
            return result
        return ENTRY.get(stage,lambda c:unsupported(c,stage))(ctx)
    finally:
        print(f"[{stage}] elapsed={time.time()-started:.1f}s",flush=True)
