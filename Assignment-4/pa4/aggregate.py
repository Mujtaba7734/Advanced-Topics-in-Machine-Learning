"""Machine-readable paired summaries and bootstrap intervals from saved evidence."""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

from .core import atomic_json


def _load(path):return json.loads(path.read_text(encoding="utf-8"))


def _mean(values):return sum(values)/len(values) if values else None


def _ci(values):
    values=sorted(values)
    return [values[int(.025*(len(values)-1))],values[int(.975*(len(values)-1))]]


def paired_interval(a,b,metric="mean",resamples=2000,seed=6304):
    """Equal-length paired scalar lists or (NLL,tokens) window lists."""
    if len(a)!=len(b) or not a:raise ValueError("Paired bootstrap inputs must align")
    rng=random.Random(seed)
    results=[]
    for _ in range(resamples):
        indices=[rng.randrange(len(a)) for _ in a]
        if metric=="ppl":
            x=math.exp(sum(a[i][0] for i in indices)/sum(a[i][1] for i in indices))
            y=math.exp(sum(b[i][0] for i in indices)/sum(b[i][1] for i in indices))
        else:
            x=_mean([a[i] for i in indices]);y=_mean([b[i] for i in indices])
        results.append(x-y)
    return {"difference_mean":_mean(results),"ci95":_ci(results),
            "resamples":resamples,"pairs":len(a)}


def _task1(root):
    files={p.stem:row for p in (root/"task1").glob("*.json")
           if isinstance((row:=_load(p)),dict) and row.get("condition")==p.stem
           and "quality" in row}
    summary={key:{"wikitext_ppl":value["quality"]["wikitext"]["perplexity"],
                  "c4_ppl":value["quality"]["c4"]["perplexity"],
                  "hellaswag_acc":value["quality"]["hellaswag"]["accuracy"],
                  "hellaswag_acc_norm":value["quality"]["hellaswag"]["accuracy_norm"],
                  "hellaswag_count":value["quality"]["hellaswag"]["count"],
                  "packed_bytes":value["details"]["packed_model_bytes"]}
             for key,value in files.items()}
    pairs=(("p3_adaptive_50","p2_wanda_50"),("p3_adaptive_75","p2_wanda_75"),
           ("q3_mixed_int4budget","q2_awq_int4"),
           ("q3_mixed_int3budget","q2_awq_int3"))
    intervals={}
    for left,right in pairs:
        if left not in files or right not in files:continue
        x,y=files[left]["quality"],files[right]["quality"]
        record={}
        for corpus in ("wikitext","c4"):
            a=x[corpus]["windows"];b=y[corpus]["windows"]
            if [(w["source_row"],w["token_offset"]) for w in a] != [(w["source_row"],w["token_offset"]) for w in b]:
                raise ValueError(f"Unpaired Task 1 windows: {left} vs {right}")
            record[corpus]=paired_interval([(w["nll"],w["tokens"]) for w in a],
                                           [(w["nll"],w["tokens"]) for w in b],"ppl")
        a=x["hellaswag"]["examples"];b=y["hellaswag"]["examples"]
        if [w["source_row_index"] for w in a]!=[w["source_row_index"] for w in b]:
            raise ValueError(f"Unpaired HellaSwag examples: {left} vs {right}")
        for metric in ("acc","acc_norm"):
            record["hellaswag_"+metric]=paired_interval([w[metric] for w in a],[w[metric] for w in b])
        intervals[f"{left}_minus_{right}"]=record
    return {"conditions":summary,"paired_intervals":intervals}


def _mqar(root):
    rows={p.parent.name:_load(p) for p in (root/"mqar").glob("*/final_test.json")}
    return {"final_runs":len(rows),"results":{name:data["metrics"] for name,data in rows.items()}}


def _kv(root):
    by_policy=defaultdict(list)
    by_prompt=defaultdict(dict)
    for path in (root/"task2c").glob("*.json"):
        row=_load(path)
        if not isinstance(row,dict) or not {"policy","id","correct"} <= row.keys():
            continue
        by_policy[row["policy"]].append(row)
        by_prompt[row["id"]][row["policy"]]=row
    summary={policy:{"prompts":len(rows),"accuracy":_mean([int(x["correct"]) for x in rows]),
                     "mean_packed_bytes":_mean([x["packed_bytes"] for x in rows]),
                     "mean_decode_seconds":_mean([x["decode_seconds"] for x in rows])}
             for policy,rows in by_policy.items()}
    intervals={}
    for policy in by_policy:
        if policy=="fp16_full":continue
        paired=[(rows[policy],rows["fp16_full"]) for rows in by_prompt.values()
                if policy in rows and "fp16_full" in rows]
        if paired:
            intervals[f"{policy}_minus_fp16_full"]=paired_interval(
                [int(a["correct"]) for a,_ in paired],[int(b["correct"]) for _,b in paired])
    return {"policies":summary,"paired_accuracy_intervals":intervals}


def _task3(root):
    speed=[_load(p) for p in (root/"task3/speed").glob("*.json")]
    by_group=defaultdict(list)
    for row in speed:by_group[(row["draft"],row["gamma"])].append(row)
    summary={f"{name}_gamma{gamma}":{"repetitions":len(rows),
        "mean_measured_speedup":_mean([r["measured_speedup"] for r in rows]),
        "mean_acceptance":_mean([r["acceptance"] for r in rows]),
        "mean_target_passes_per_token":_mean([r["target_passes_per_output_token"] for r in rows])}
        for (name,gamma),rows in by_group.items()}
    paired={}
    base={(r["prompt_id"],r["repetition"],r["gamma"]):r for r in speed if r["draft"]=="original"}
    for (name,gamma),rows in by_group.items():
        if name=="original":continue
        matches=[(r,base[(r["prompt_id"],r["repetition"],gamma)]) for r in rows
                 if (r["prompt_id"],r["repetition"],gamma) in base]
        if matches:
            by_prompt=defaultdict(list)
            for current,baseline in matches:
                by_prompt[current["prompt_id"]].append((current,baseline))
            for field in ("measured_speedup","acceptance"):
                paired[f"{name}_gamma{gamma}_{field}"]=paired_interval(
                    [_mean([r[field] for r,_ in by_prompt[prompt]]) for prompt in sorted(by_prompt)],
                    [_mean([b[field] for _,b in by_prompt[prompt]]) for prompt in sorted(by_prompt)])
    align=defaultdict(list)
    from .task3_eval import DRAFTS
    for path in (root/"task3/alignment").glob("*.json"):
        draft=next((name for name in DRAFTS if path.stem.startswith(name+"_")),"unknown")
        for row in _load(path):
            key=(draft,row["bank"],row["kind"],row["position_bin"])
            align[key].append(row)
    alignment={"|".join(map(str,key)):{"positions":len(rows),
        **{metric:_mean([r[metric] for r in rows]) for metric in
           ("forward_kl","reverse_kl","tv","expected_acceptance","greedy_agreement")}}
           for key,rows in align.items()}
    return {"speed":summary,"paired_intervals":paired,"alignment":alignment}


def aggregate(output):
    root=Path(output)
    signatures={_load(p).get("source_signature") for p in (root/"evidence").glob("*/*.json")
                if p.is_file() and p.parent.name not in ("smoke","prepare")
                and not p.parent.name.startswith("partial_")}
    signatures.discard(None)
    if len(signatures)>1:
        raise ValueError(f"Refusing to aggregate mixed code/data revisions: {sorted(signatures)}")
    result={"task1":_task1(root),"task2b":_mqar(root),
            "task2c":_kv(root),"task3":_task3(root)}
    atomic_json(root/"aggregate.json",result)
    from .visuals import render
    render(root,result)
    return result
