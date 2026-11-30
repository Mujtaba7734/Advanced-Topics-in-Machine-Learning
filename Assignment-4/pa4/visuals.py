"""Deterministic evidence figures and aligned qualitative case exports."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from .core import atomic_json


def render(output,aggregate):
    root=Path(output)
    t1=aggregate["task1"]["conditions"]
    if t1:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        for name,row in sorted(t1.items()):
            kind="pruning" if name.startswith("p") else ("quantization" if name.startswith("q") else "baseline")
            color={"pruning":"tab:blue","quantization":"tab:orange","baseline":"black"}[kind]
            axes[0].scatter(row["packed_bytes"]/2**30,row["wikitext_ppl"],color=color)
            axes[1].scatter(row["packed_bytes"]/2**30,row["hellaswag_acc_norm"],color=color)
            axes[0].annotate(name,(row["packed_bytes"]/2**30,row["wikitext_ppl"]),fontsize=6)
        axes[0].set(xlabel="Estimated packed model GiB",ylabel="WikiText-2 perplexity")
        axes[1].set(xlabel="Estimated packed model GiB",ylabel="HellaSwag acc_norm")
        fig.tight_layout();fig.savefig(root/"task1"/"quality_vs_bytes.png",dpi=180);plt.close(fig)
        for method,prefix in (("pruning","p3_adaptive_"),("quantization","q3_mixed_")):
            candidate=next((root/"task1"/f"{name}.json" for name in sorted(t1) if name.startswith(prefix)),None)
            if candidate is None:continue
            data=json.loads(candidate.read_text(encoding="utf-8"))["details"]
            sensitivity=data.get("sensitivity",{})
            if not sensitivity:continue
            names=sorted(sensitivity)
            values=[sensitivity[name] for name in names]
            fig,ax=plt.subplots(figsize=(12,4))
            ax.plot(range(len(names)),values,".",markersize=3)
            ax.set_yscale("log")
            ax.set(xlabel="Eligible projection index (sorted name)",ylabel="Calibration output MSE sensitivity",
                   title=f"{method.capitalize()} sensitivity")
            fig.tight_layout();fig.savefig(root/"task1"/f"{method}_sensitivity.png",dpi=180);plt.close(fig)
        selected=[]
        for name in sorted(t1):
            data=json.loads((root/"task1"/f"{name}.json").read_text(encoding="utf-8"))
            for row in data["quality"]["hellaswag"]["examples"][:5]:
                selected.append({"condition":name,"order":row["order"],"label":row["label"],
                                 "scores":row["scores"],"source_row_index":row["source_row_index"],
                                 "acc":row["acc"],"acc_norm":row["acc_norm"]})
        atomic_json(root/"task1"/"qualitative_fixed_first5.json",selected)
    mqar=aggregate["task2b"]["results"]
    if mqar:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bins=("[0,32)","[32,64)","[64,128)","[128,256)")
        grouped=defaultdict(list)
        for run_id,regimes in mqar.items():
            label=run_id.rsplit("_seed",1)[0]
            for regime in ("near", "far", "mixed"):
                values=regimes[regime]
                for bin_name,cell in values["distance_bins"].items():
                    grouped[(label,bin_name)].append((cell["correct"],cell["total"]))
        labels=sorted({x[0] for x in grouped})
        matrix=[]
        for label in labels:
            matrix.append([sum(a for a,_ in grouped.get((label,b),[]))/max(sum(n for _,n in grouped.get((label,b),[])),1)
                           if grouped.get((label,b)) else float("nan") for b in bins])
        fig,ax=plt.subplots(figsize=(8,max(5,len(labels)*.35)))
        image=ax.imshow(matrix,aspect="auto",vmin=0,vmax=1,cmap="viridis")
        ax.set_xticks(range(len(bins)),bins)
        ax.set_yticks(range(len(labels)),labels,fontsize=7)
        ax.set(xlabel="Source-query distance bin",ylabel="Trained method and K",
               title="MQAR final-test query accuracy")
        fig.colorbar(image,ax=ax,label="Accuracy")
        fig.tight_layout();(root/"mqar").mkdir(exist_ok=True);fig.savefig(root/"mqar"/"distance_by_load.png",dpi=180);plt.close(fig)
    cases=[]
    prompt_ids=[]
    for path in sorted((root/"task2c").glob("*.json")):
        if path.name=="packed_benchmarks.json":continue
        row=json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(row,dict) or "policy" not in row or "id" not in row:continue
        if row["id"] not in prompt_ids and len(prompt_ids)<30:prompt_ids.append(row["id"])
        if row["id"] in prompt_ids:
            cases.append({key:row.get(key) for key in ("id","policy","gold","answer","text",
                "evidence_token_positions","selected_positions","packed_bytes")})
    if cases:atomic_json(root/"task2c"/"qualitative_fixed_first30.json",cases)
