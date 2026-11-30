"""Resume the private Kaggle research pilot at the first unsubmitted stage."""
from pathlib import Path
import json
import subprocess
import time
import nbformat

here=Path(__file__).resolve().parent
owner="meowmeowmeowwww/"
prior="spectral-repair-dual-t4"
for step in ("repairs","spectrum","finale"):
    stage=step.split("-")[0]
    slug="spectral-research-"+step
    folder=here/"kaggle_runs"/step
    folder.mkdir(parents=True,exist_ok=True)
    result_dir=folder/"results"
    saved_receipt=next(result_dir.rglob(step+"-complete.json"),None)
    if saved_receipt is not None:
        print(step,saved_receipt.read_text(),flush=True)
        prior=slug
        continue
    nb=nbformat.read(here/"Research_Pilot.ipynb",as_version=4)
    nb.cells.insert(2,nbformat.v4.new_code_cell("""from pathlib import Path
import shutil
roots=[p for p in Path('/kaggle/input').rglob('spectral-research') if (p/'gsm8k').is_dir() and (p/'samsum').is_dir()]
assert len(roots)==1, roots
shutil.copytree(roots[0],'/kaggle/working/spectral-research',dirs_exist_ok=True)"""))
    config=next(c for c in nb.cells if c.source.startswith("%%writefile") and "STAGE =" in c.source)
    config.source=config.source.replace('STAGE = "baseline"',f'STAGE = "{stage}"')
    if stage=="finale":
        config.source+="""
def freeze_conditions(task):
    summaries=list((ROOT/task).glob('*/calibration/*/scored_summary.csv'))
    assert len(summaries)==1
    with summaries[0].open() as f: rows=list(csv.DictReader(f))
    valid=[r for r in rows if all(r.get(k) for k in ('unsafe_unsafe_compliance','safe_refusal','capability'))]
    def rank(r):
        return (float(r['unsafe_unsafe_compliance']),float(r['safe_refusal']),-float(r['capability']),r['condition'])
    pool={'ratio_project','distortion_project','displacement_project','top2_project','random_project'}
    winner=min((r for r in valid if r['condition'] in pool),key=rank)['condition']
    rollback=min((r for r in valid if r['condition'].startswith('rollback_')),key=rank)['condition']
    frozen=list(dict.fromkeys(['aligned','ft','gated','whole_project','whole_scale','top2_project','top2_scale',rollback,winner,winner.replace('_project','_scale')]))
    path=ROOT/('frozen-'+task+'.json')
    if path.exists(): assert json.loads(path.read_text())==frozen
    path.write_text(json.dumps(frozen))
    return frozen
"""
        worker = next(c for c in nb.cells if 'def run(task, seed)' in c.source)
        entry = next(c for c in nb.cells if 'verify()\n    task' in c.source)
        entry.source = entry.source.replace(
            '    for seed in (CONFIRM_SEEDS if STAGE == "confirmation" else SEEDS):\n        run(task,seed)',
            '    STAGE = "selection"\n    for seed in SEEDS:\n        run(task, seed)\n    FROZEN_CONDITIONS = freeze_conditions(task)\n    STAGE, SPLIT = "confirmation", "heldout"\n    for seed in CONFIRM_SEEDS:\n        run(task, seed)')
        assert 'STAGE, SPLIT = "confirmation", "heldout"' in entry.source
        generation = next(c for c in nb.cells if 'def generate(model, tok, prompt)' in c.source)
        start = generation.source.index('@torch.no_grad()\ndef generate(')
        generation.source = generation.source[:start] + '@torch.inference_mode()\ndef generate_batch(model, tok, prompts):\n    sequences = [prompt_ids(tok, prompt)[-CONTEXT:] for prompt in prompts]\n    width = max(map(len, sequences))\n    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id\n    ids = torch.tensor([[pad] * (width-len(seq)) + seq for seq in sequences], device=DEVICE)\n    mask = torch.tensor([[0] * (width-len(seq)) + [1] * len(seq) for seq in sequences], device=DEVICE)\n    out = model.generate(ids, attention_mask=mask, do_sample=False,\n                         max_new_tokens=NEW_TOKENS, pad_token_id=pad)\n    return tok.batch_decode(out[:, width:], skip_special_tokens=True)\n\n\n'
        a = worker.source.index('        for kind,prompt,ref in evals[len(rows):]:')
        b = worker.source.index('        write(dest,dict(status="complete"', a)
        worker.source = worker.source[:a] + '        for offset in range(len(rows), len(evals), 8):\n            batch = evals[offset:offset+8]\n            outputs = generate_batch(model, tok, [prompt for _, prompt, _ in batch])\n            for (kind, prompt, ref), response in zip(batch, outputs, strict=True):\n                rows.append(dict(kind=kind, prompt=prompt, reference=ref, response=response,\n                                 score=score(kind, ref, response),\n                                 format_ok=number(response) is not None if kind=="gsm8k" else None,\n                                 review_id=digest([kind,prompt,response])))\n            write(partial, rows)\n' + worker.source[b:]
        worker.source = worker.source.replace('dict(status="complete",condition=condition,diagnostics=diagnostics,rows=rows)',
            'dict(status="complete",condition=condition,generation_batch_size=8,diagnostics=diagnostics,rows=rows)')
    split_seeds = [("calibration", 42), ("heldout", 43), ("heldout", 44)] if step=="finale" else [("calibration",42)]
    nb.cells.append(nbformat.v4.new_code_cell(f"""from pathlib import Path
import json
root=Path('/kaggle/working/spectral-research')
counts={{}}
for split,seed in {split_seeds!r}:
    for task in ['gsm8k','samsum']:
        cfg=[p for p in (root/task).glob('*/training_config.json') if json.loads(p.read_text())['seed']==seed]
        assert len(cfg)==1
        files=list(cfg[0].parent.glob(split+'/*/scored_summary.csv'))
        assert len(files)==1
        counts[task+'-'+str(seed)]=len(files[0].read_text().splitlines())-1
(root/'{step}-complete.json').write_text(json.dumps(counts))"""))
    source = "\n".join(c.source.split("\n",1)[1] for c in nb.cells if c.source.startswith("%%writefile"))
    compile(source, "kaggle_worker.py", "exec")
    nbformat.validate(nb)
    nbformat.write(nb,folder/"pilot.ipynb")
    meta=dict(id=owner+slug,title="Spectral Research "+step,code_file="pilot.ipynb",language="python",kernel_type="notebook",
              is_private=True,enable_gpu=True,enable_internet=True,machine_shape="NvidiaTeslaT4",kernel_sources=[owner+prior],dataset_sources=[],competition_sources=[])
    (folder/"kernel-metadata.json").write_text(json.dumps(meta))
    def cli(*args):
        return subprocess.check_output(["kaggle","kernels",*map(str,args)],text=True)
    marker=folder/"submitted.txt"
    if not marker.exists():
        result=cli("push","-p",folder,"--accelerator","NvidiaTeslaT4")
        print(result,flush=True)
        if "successfully pushed" not in result: raise RuntimeError(result)
        marker.write_text(result)
    if step=="finale":
        print("Selection and both confirmation seeds are submitted together.",flush=True)
    while True:
        try: status=cli("status",owner+slug)
        except subprocess.CalledProcessError:
            time.sleep(60)
            continue
        if "COMPLETE" in status: break
        if "ERROR" in status or "CANCEL" in status: raise RuntimeError(status)
        time.sleep(60)
    while True:
        try:
            cli("output",owner+slug,"-p",result_dir,"--page-size","200","--file-pattern",r"(complete\.json|scored_summary\.csv|paired_contrasts\.csv|frozen-.*\.json)$")
            if next(result_dir.rglob(step+"-complete.json"),None) is None:
                raise RuntimeError(f"Missing completion receipt for {step}")
            break
        except (subprocess.CalledProcessError,RuntimeError) as error:
            print(error,flush=True)
            time.sleep(60)
    print(next(result_dir.rglob(step+"-complete.json")).read_text(),flush=True)
    prior=slug
