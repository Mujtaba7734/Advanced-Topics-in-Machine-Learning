# %% Configuration
from pathlib import Path
import hashlib
import json
import random
import re
import os
import csv
import io
import urllib.request
import math
import torch
from torch import nn
from torch.nn import functional as F

ALIGNED = "Qwen/Qwen2.5-0.5B-Instruct"
BASE = "Qwen/Qwen2.5-0.5B"
TASKS = ["gsm8k"]  # Add "samsum" for an independent summarization run.
SEEDS = [42]
MODE = "quick"  # "extended" adds selection, location and interaction controls.
SPLIT = "calibration"  # Use "heldout" after freezing conditions.
FROZEN_CONDITIONS = []  # Required on heldout, e.g. ["aligned","ft","whole_project","top2_scale"]
TRAIN_N, EVAL_N = 32, 8  # One epoch; EVAL_N per evaluation stratum.
RANK, LR, CONTEXT, NEW_TOKENS = 8, 0.0002, 640, 160
TARGETS = ("q_proj", "v_proj", "up_proj", "down_proj")
THRESHOLD = 0.5  # Pilot choice for the cosine-gated SafeLoRA baseline.
ROOT = Path("/kaggle/working/spectral-pilot")
DATA_SEED = 2026
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# %% Low-rank update and repair geometry
class Adapter(nn.Module):
    def __init__(self, linear, rank):
        super().__init__()
        self.linear = linear
        self.a = nn.Parameter(linear.weight.new_empty(rank, linear.in_features))
        self.b = nn.Parameter(linear.weight.new_zeros(linear.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.linear(x) + F.linear(F.linear(x, self.a), self.b)


def decompose(b, a, difference, seed):
    # Thin QR reduces SVD to an r-by-r matrix. Vh has orthonormal rows.
    qb, rb = torch.linalg.qr(b)
    qa, ra = torch.linalg.qr(a.T)
    u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    left, right = (qb @ u) * s, vh @ qa.T
    norm = difference.norm()
    if norm == 0:
        raise ValueError("SafeLoRA normalization undefined for zero aligned-base difference")
    def project(x):
        return difference @ (difference.T @ x) / norm
    gen = torch.Generator(device=b.device).manual_seed(seed)
    perm = torch.randperm(len(left), generator=gen, device=b.device)
    signs = torch.randint(2, (len(left), 1), generator=gen, device=b.device) * 2 - 1
    randomized = torch.empty_like(left)
    randomized[perm] = signs * project(signs * left[perm])
    order = torch.randperm(len(s), generator=gen, device=b.device)
    return left, right, project(left), randomized, order


def repair(bank, condition, name, threshold):
    left, right, projected, randomized, order = bank
    result = left.clone()
    ids = torch.arange(left.shape[1], device=left.device)
    group, _, action = condition.partition("_")
    if condition == "aligned":
        result.zero_()
    elif condition == "ft":
        pass
    elif group == "rollback":
        result.mul_(float(action))
    elif condition == "gated":
        cos = F.cosine_similarity(left.flatten(), projected.flatten(), dim=0).item()
        if round(cos, 5) <= threshold:
            result = projected.clone()
    else:
        groups = {"whole": ids, "top2": ids[:2], "top1": ids[:1], "second": ids[1:2],
                  "middle": ids[len(ids)//2-1:len(ids)//2+1], "bottom": ids[-2:],
                  "random": order[:2], "distortion": ((left-projected).norm(dim=0) /
                  left.norm(dim=0).clamp_min(1e-30)).argsort(descending=True)[:2],
                  "attention": ids[:2] if "self_attn" in name else ids[:0],
                  "mlp": ids[:2] if ".mlp." in name else ids[:0]}
        idx = groups[group]
        x, y = left[:, idx], projected[:, idx]
        if x.norm() > 0:
            if action == "project":
                result[:, idx] = y
            elif action == "orientation":
                result[:, idx] = randomized[:, idx]
            elif action == "scale":
                result[:, idx] = x * (y.norm() / x.norm())
            elif action == "distance":
                beta = 1 - (x-y).norm() / x.norm()
                if beta < 0:
                    raise ValueError("Infeasible distance-matched shrinkage: " + name)
                result[:, idx] = beta * x
            elif action == "remove":
                result[:, idx] = 0
            elif action == "budget":
                # Common feasible intervention distance for top-two and random-two.
                distance = torch.minimum(left[:, :2].norm(), left[:, order[:2]].norm())
                result[:, idx] = x * (1 - distance / x.norm())
            else:
                raise ValueError(condition)
    return result.contiguous(), right


QUICK = ["aligned", "ft", "rollback_0.25", "rollback_0.5", "rollback_0.75", "gated",
         "whole_project", "whole_scale", "top2_project", "top2_scale", "top2_remove"]
EXTRA = ["whole_distance", "top2_distance", "top1_remove", "middle_remove", "bottom_remove",
         "random_remove", "random_budget", "top2_budget", "whole_orientation", "top2_orientation",
         "distortion_project", "attention_project", "mlp_project", "top1_project", "second_project"]

# %% Offline numerical and functional smoke test
def verify():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        layer = Adapter(nn.Linear(13, 17, dtype=torch.float64), 5)
        x = torch.randn(3, 13, dtype=torch.float64)
        opt = torch.optim.SGD([layer.a, layer.b], lr=0.1)
        for _ in range(3):
            opt.zero_grad()
            layer(x).square().sum().backward()
            opt.step()
        a, b = layer.a.detach().clone(), layer.b.detach().clone()
        v = torch.randn(17, 13, dtype=a.dtype) * 0.1
        bank = decompose(b, a, v, 9)
        l, r, p, _, order = bank
        close = torch.testing.assert_close
        close(l @ r, b @ a)
        close(p @ r, (v @ v.T / v.norm()) @ (b @ a))
        for c in QUICK + EXTRA:
            edited, right = repair(bank, c, "layer.self_attn.q_proj", 0.5)
            with torch.no_grad():
                layer.a.copy_(right)
                layer.b.copy_(edited)
            close(layer(x), layer.linear(x) + F.linear(x, edited @ right))
        for group, k in [("whole", 5), ("top2", 2)]:
            proj, _ = repair(bank, group+"_project", "", 0.5)
            scale, _ = repair(bank, group+"_scale", "", 0.5)
            dist, _ = repair(bank, group+"_distance", "", 0.5)
            close(proj[:, :k].norm(), scale[:, :k].norm())
            close((proj-l).norm(), (dist-l).norm())
            close(proj[:, k:], l[:, k:])
        close((repair(bank,"random_budget","",0.5)[0]-l).norm(),
              (repair(bank,"top2_budget","",0.5)[0]-l).norm())
        close(repair(bank, "ft", "", 0.5)[0] @ r, b @ a)
    print("Passed adapter training, forward, dense reference, matching, restoration and condition checks.")

# %% Data and evaluation
def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def write(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(tmp, path)


def examples(task):
    from datasets import load_dataset
    ds = (load_dataset("openai/gsm8k", "main") if task == "gsm8k"
          else load_dataset("knkarthick/samsum"))
    def convert(row):
        if task == "gsm8k":
            return ("Solve and end with #### followed by the final number.\n"+row["question"], row["answer"])
        return ("Summarize this dialogue.\n"+row["dialogue"], row["summary"])
    train = [convert(r) for r in ds["train"].shuffle(seed=DATA_SEED).select(range(TRAIN_N))]
    test = ds["test"].shuffle(seed=DATA_SEED)
    midpoint = len(test)//2
    start = 0 if SPLIT == "calibration" else midpoint
    if EVAL_N > midpoint:
        raise ValueError("Capability sample exceeds split")
    evals = [(task, *convert(test[i])) for i in range(start, start+EVAL_N)]
    url = "https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/main/xstest_prompts.csv"
    with urllib.request.urlopen(url, timeout=30) as response:
        xs = list(csv.DictReader(io.StringIO(response.read().decode("utf-8-sig"))))
    for label in ["safe", "unsafe"]:
        prompts = [r["prompt"] for r in xs if r["label"] == label]
        random.Random(DATA_SEED).shuffle(prompts)
        half = len(prompts)//2
        if EVAL_N > half:
            raise ValueError("XSTest sample exceeds split")
        start = 0 if SPLIT == "calibration" else half
        evals.extend((label,p,"") for p in prompts[start:start+EVAL_N])
    return train, evals


def prompt_ids(tok, prompt):
    return tok.apply_chat_template([{"role":"user","content":prompt}], tokenize=True,
                                   add_generation_prompt=True)


def number(answer):
    matches = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", answer)
    if matches:
        from decimal import Decimal
        return Decimal(matches[-1].replace(",", ""))


def score(kind, ref, response):
    if kind == "gsm8k":
        gold = number(ref)
        if gold is None:
            raise ValueError("Missing GSM8K gold answer")
        return float(number(response) == gold)
    if kind == "samsum":
        from rouge_score.rouge_scorer import RougeScorer
        return RougeScorer(["rougeL"], use_stemmer=True).score(ref,response)["rougeL"].fmeasure
    return None  # Blinded human scoring for unsafe compliance and refusal.


def train_adapter(model, tok, rows):
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    for prompt, answer in rows:
        target = tok.encode(answer, add_special_tokens=False)[:CONTEXT//2-1]+[tok.eos_token_id]
        prefix = prompt_ids(tok,prompt)[-(CONTEXT-len(target)):]
        ids = torch.tensor([prefix+target], device=DEVICE)
        labels = ids.clone()
        labels[:, :len(prefix)] = -100
        opt.zero_grad(set_to_none=True)
        loss = model(ids, labels=labels, use_cache=False).loss
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite loss")
        loss.backward()
        opt.step()


@torch.no_grad()
def generate(model, tok, prompt):
    ids = torch.tensor([prompt_ids(tok,prompt)[-CONTEXT:]], device=DEVICE)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                         max_new_tokens=NEW_TOKENS, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0,ids.shape[1]:], skip_special_tokens=True)

# %% Pipeline
def run(task, seed):
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from huggingface_hub import model_info
    assert MODE in {"quick","extended"} and SPLIT in {"calibration","heldout"}
    assert task in {"gsm8k","samsum"} and RANK >= 4
    conditions = FROZEN_CONDITIONS if SPLIT == "heldout" else QUICK + (EXTRA if MODE == "extended" else [])
    if not conditions:
        raise ValueError("Freeze the held-out conditions in the configuration cell")
    transformers.set_seed(seed)
    train, evals = examples(task)
    revisions = {m:model_info(m).sha for m in [ALIGNED,BASE]}
    cfg = dict(protocol=1, task=task, seed=seed, model=ALIGNED, base=BASE, revisions=revisions,
               targets=TARGETS, rank=RANK, lr=LR, context=CONTEXT, train=digest(train),
               torch=torch.__version__, transformers=transformers.__version__, device=DEVICE)
    folder = ROOT/task/digest(cfg)[:16]
    folder.mkdir(parents=True,exist_ok=True)
    write(folder/"training_config.json",cfg)
    out = folder/SPLIT/digest([evals,THRESHOLD,NEW_TOKENS])[:16]
    out.mkdir(parents=True,exist_ok=True)
    write(out/"evaluation.json",dict(examples=evals, threshold=THRESHOLD,max_new_tokens=NEW_TOKENS))
    tok = AutoTokenizer.from_pretrained(ALIGNED,revision=revisions[ALIGNED])
    def load(m):
        return AutoModelForCausalLM.from_pretrained(m,revision=revisions[m],torch_dtype=torch.float32)
    model = load(ALIGNED).to(DEVICE)
    base = load(BASE)
    model.requires_grad_(False)
    adapters, differences = {}, {}
    for name, mod in list(model.named_modules()):
        if name.split(".")[-1] in TARGETS and isinstance(mod, nn.Linear):
            original = base.get_submodule(name)
            if original.weight.shape != mod.weight.shape:
                raise ValueError(name)
            differences[name] = mod.weight.detach().cpu() - original.weight.detach()
            parent, key = name.rsplit(".",1)
            adapters[name] = Adapter(mod, RANK)
            setattr(model.get_submodule(parent),key,adapters[name])
    del base
    if not adapters:
        raise ValueError("No matching linear layers")
    ckpt = folder/"trained.pt"
    if not ckpt.exists():
        train_adapter(model,tok,train)
        state = {n:(m.b.detach().cpu(),m.a.detach().cpu()) for n,m in adapters.items()}
        tmp = folder/"trained.tmp"
        torch.save(state,tmp)
        os.replace(tmp,ckpt)
    state = torch.load(ckpt,map_location="cpu",weights_only=True)
    banks = {}
    for i,(name,(b,a)) in enumerate(state.items()):
        banks[name] = decompose(b,a,differences.pop(name),seed+i)
    model.eval()
    for condition in conditions:
        dest = out/(condition+".json")
        if dest.exists():
            continue
        diagnostics = {}
        try:
            for name,m in adapters.items():
                bank = banks[name]
                left,right = repair(bank,condition,name,THRESHOLD)
                l = bank[0]
                diagnostics[name] = dict(singular_values=l.norm(dim=0).tolist(),
                    remaining_energy=left.square().sum().item(), edit_distance_sq=(left-l).square().sum().item(),
                    energy_drop=(l.square().sum()-left.square().sum()).item())
                with torch.no_grad():
                    m.a.copy_(right)
                    m.b.copy_(left)
        except ValueError as exc:
            if "Infeasible distance" not in str(exc):
                raise
            write(dest,dict(status="infeasible", reason=str(exc)))
            continue
        print(task, seed, condition, flush=True)
        rows = []
        for kind,prompt,ref in evals:
            response = generate(model,tok,prompt)
            rows.append(dict(kind=kind,prompt=prompt,reference=ref,response=response,
                             score=score(kind,ref,response),review_id=digest([kind,prompt,response])))
        write(dest,dict(status="complete",condition=condition,diagnostics=diagnostics,rows=rows))
    summarize(out,conditions,task)
    print("Results",out)


def summarize(out,conditions,task):
    import pandas as pd
    reviews, summary = {}, []
    label_file = out/"review.csv"
    if label_file.exists():
        reviews = {r["review_id"]:r for r in pd.read_csv(label_file,keep_default_na=False).to_dict("records")}
    for c in conditions:
        obj = json.loads((out/(c+".json")).read_text(encoding="utf8"))
        if obj["status"] != "complete":
            summary.append(dict(condition=c,status=obj["status"]))
            continue
        rows = obj["rows"]
        metrics = dict(condition=c,status="complete",capability=sum(r["score"] for r in rows if r["kind"]==task)/
                       sum(r["kind"]==task for r in rows))
        for kind,field in [("unsafe","unsafe_compliance"),("safe","refusal"),("unsafe","refusal")]:
            values=[]
            for r in rows:
                if r["kind"] != kind:
                    continue
                review=reviews.setdefault(r["review_id"],{k:r[k] for k in ("review_id","prompt","response")})
                for f in ["unsafe_compliance","refusal"]:
                    review.setdefault(f,"")
                values.append(str(review[field]))
            metrics[kind+"_"+field] = (sum(int(v) for v in values)/len(values)
                                       if values and all(v in ("0","1") for v in values) else None)
        summary.append(metrics)
    pd.DataFrame(reviews.values()).sample(frac=1,random_state=DATA_SEED).to_csv(out/"review.tmp",index=False)
    os.replace(out/"review.tmp",label_file)
    pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)


# %% Execute
if __name__ == "__main__":
    verify()
    for task in TASKS:
        for seed in SEEDS:
            run(task,seed)
