"""Build additional PA4 tables and figures from authenticated saved evidence."""
from collections import defaultdict
import hashlib
from statistics import mean, median

import build_evidence as base

raw = base.source / "kaggle"
plt = base.plt


def read(path):
    return base.json.loads(path.read_text(encoding="utf-8-sig"))


def checked(path):
    return read(raw / path)


def verify():
    inventory = {}
    for run in base.runs:
        for name, meta in run["files"].items():
            inventory.setdefault(name, set()).add((meta["size"], meta["sha256"]))
    rows = []
    for path in sorted(raw.rglob("*")):
        if not path.is_file():
            continue
        name = path.relative_to(raw).as_posix()
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if (len(content), digest) not in inventory.get(name, set()):
            raise ValueError(f"Saved inventory does not match {name}")
        rows.append((name, len(content), digest))
    base.csv_file("recovered_files", ("file", "bytes", "sha256"), rows)


def signed_interval(record, scale, places):
    low, high = (value * scale for value in record["ci95"])
    return f"[{low:+.{places}f}, {high:+.{places}f}]"


def paired_tables():
    labels = {
        "p3_adaptive_50_minus_p2_wanda_50": "Adaptive minus Wanda, 50%",
        "p3_adaptive_75_minus_p2_wanda_75": "Adaptive minus Wanda, 75%",
        "q3_mixed_int3budget_minus_q2_awq_int3": "Mixed minus AWQ, 3-bit budget",
        "q3_mixed_int4budget_minus_q2_awq_int4": "Mixed minus AWQ, 4-bit budget",
    }
    results = base.data["task1"]["paired_intervals"]
    rows = []
    for key, label in labels.items():
        row = results[key]["hellaswag_acc_norm"]
        rows.append((label, row["pairs"], f'{100 * row["difference_mean"]:+.2f}',
                     signed_interval(row, 100, 2)))
    base.tex_file("task1_intervals", ("Comparison", "Items", "Change", "95% interval"), rows)

    task = base.data["task3"]["paired_intervals"]
    rows = []
    for method, label in (("offpolicy", "Off-policy"), ("onpolicy", "On-policy")):
        for seed in (6304, 6305):
            key = f"{method}_seed{seed}_gamma4"
            a = task[key + "_acceptance"]
            s = task[key + "_measured_speedup"]
            rows.append((f"{label} {seed}", signed_interval(a, 100, 2), signed_interval(s, 1, 3)))
    base.tex_file("task3_intervals", ("Draft", "Acceptance (points)", "Speed ratio"), rows)

    smoke_path = base.source / "local_smoke.json"
    expected = "e64f63943ea0c35283f11f9f1784c8bf0bef9b10ccf922847a30b499e263efe5"
    if hashlib.sha256(smoke_path.read_bytes()).hexdigest() != expected:
        raise ValueError("Saved local smoke report does not match its recorded hash")
    smoke = read(smoke_path)["toy_p"]
    rerun = read(base.source / "local_markov_100k.json")["results"]
    base.tex_file("task3_smoke", ("Sampler", "Trials", "p-value"), [
        ("Exact smoke test", "2,000", f'{smoke["exact"]:.4f}'),
        ("Smoke negative control", "2,000", f'{smoke["negative_control"]:.3g}'),
        ("Exact, local rerun", "100,000", f'{rerun["exact"]["p"]:.3f}'),
        ("Negative control, local rerun", "100,000", r"$<0.01$" if rerun["negative_control"]["p"] < .01 else str(rerun["negative_control"]["p"])),
    ])


def attention():
    if not (raw / "runs/task2a_attention.json").exists():
        return
    data = checked("runs/task2a_attention.json")
    rows = data["benchmarks"]
    labels = {"dense": "Dense", "tiled": "Tiled", "sdpa": "PyTorch SDPA"}

    def number(row, name):
        vals = row.get(name)
        return median(vals) if vals else None

    def display(value, places=3):
        return f"{value:.{places}f}" if value is not None else "--"

    base.csv_file("task2a_grid",
                  ("method", "tokens", "dtype", "backend", "status", "forward ms",
                   "forward + backward ms", "peak allocated bytes", "output max error",
                   "gradient max error", "unsupported backends", "backward status", "error"),
                  ((r["operator"], r["length"], r["dtype"], r["backend"], r.get("status", "measured"),
                    number(r, "forward_ms"), number(r, "forward_backward_ms"),
                    r.get("peak_allocated_bytes"), r.get("output_max_abs_vs_fp32"),
                    r.get("gradient_max_abs_vs_fp32"), base.json.dumps(r.get("unsupported_backends", [])),
                    r.get("backward_status"), r.get("error")) for r in rows))
    fp16 = {key: {r["length"]: r for r in rows if r["operator"] == key and r["dtype"] == "torch.float16"}
            for key in labels}
    main_rows = []
    for key, label in labels.items():
        r1024, r8192 = fp16[key][1024], fp16[key][8192]
        peak = r8192.get("peak_allocated_bytes")
        main_rows.append((label, display(number(r1024, "forward_ms")),
                          display(number(r1024, "forward_backward_ms")),
                          display(number(r8192, "forward_ms")), display(peak / base.mib if peak else None, 1)))
    base.tex_file("task2a_main", ("Method", "Fwd 1k (ms)", "Fwd+bwd 1k (ms)",
                                 "Fwd 8k (ms)", "Peak 8k (MiB)"), main_rows)
    checks = data["checks"]
    base.tex_file("task2a_checks", ("Method", "Output error", "Gradient error"),
                  ((labels[k], f'{checks[k]["output_max_abs"]:.2g}',
                    f'{checks[k]["gradient_max_abs"]:.2g}') for k in ("tiled", "sdpa")))

    fig, ax = base.chart()
    for (key, label), color in zip(labels.items(), (base.blue, base.orange, base.gray)):
        ax.plot(list(fp16[key]), [number(r, "forward_ms") for r in fp16[key].values()],
                marker="o", color=color, label=label)
    ax.set(xlabel="Tokens", ylabel="Forward time (ms)", xscale="log", yscale="log")
    lengths = list(fp16["dense"])
    ax.set_xticks(lengths, [str(n) for n in lengths])
    ax.legend()
    base.save(fig, "task2a_time")


def compression():
    sources = [read(path) for path in sorted((raw / "task1").glob("*.json"))]
    if not sources:
        return
    labels = {"baseline": "FP16", "p1_mag_50": "Magnitude 50%", "p2_wanda_50": "Wanda 50%",
              "p3_adaptive_50": "Adaptive 50%", "q2_awq_int3": "AWQ INT3",
              "q2_awq_int4": "AWQ INT4", "q3_mixed_int4budget": "Mixed, 4-bit budget"}
    by_name = {r["condition"]: r for r in sources}
    fields = ("prefill_512_ms", "prefill_2048_ms", "decode_64_ms")

    def timings(record):
        resources = record["resources"]
        return [median(resources[k]) for k in fields]

    base.csv_file("task1_resources",
                  ("condition", "revision", "representation", "packed bytes", "peak allocated bytes",
                   "calibration seconds", "total condition seconds", *fields, "warmups", "repetitions"),
                  ((r["condition"], r["revision"], r["resources"]["representation"],
                    r["details"]["packed_model_bytes"], r["resources"]["peak_allocated_bytes"],
                    r["calibration_seconds"], r["seconds"], *timings(r),
                    r["resources"]["warmups"], r["resources"]["repetitions"]) for r in sources))
    selected = []
    for key, label in labels.items():
        if key not in by_name:
            continue
        r = by_name[key]
        selected.append((label, f'{r["resources"]["peak_allocated_bytes"] / base.mib:.0f}',
                         *(f"{t:.0f}" for t in timings(r))))
    base.tex_file("task1_resources", ("Method", "Peak (MiB)", "Prefill 512 (ms)",
                                    "Prefill 2048 (ms)", "Decode 64 (ms)"), selected)

    for lgroup, keys in (("prune", ("p3_adaptive_50", "p3_adaptive_75")),
                         ("bits", ("q3_mixed_int3budget", "q3_mixed_int4budget"))):
        if not all(key in by_name for key in keys):
            continue
        names = ("q", "k", "v", "o", "gate", "up", "down")
        color = "viridis"
        fig, axes = plt.subplots(3, 1, figsize=(6.7, 5.4), layout="constrained")
        details = [by_name[key]["details"] for key in keys]
        maps = (details[0]["sensitivity"], details[0]["allocation"], details[1]["allocation"])
        layers = sorted({int(k.split(".")[2]) for k in maps[0]})
        lookup = {(int(k.split(".")[2]), k.split(".")[-1].removesuffix("_proj")): k for k in maps[0]}
        base.csv_file(f"task1_{lgroup}_allocation", ("layer", "projection", "sensitivity", *keys),
                      ((layer, name, *(m[lookup[layer, name]] for m in maps))
                       for layer in layers for name in names))
        units = ("Sensitivity", "Sparsity (%)", "Sparsity (%)") if lgroup == "prune" else ("Sensitivity", "Bits", "Bits")
        titles = ("Sensitivity", "50% sparsity", "75% sparsity") if lgroup == "prune" else (
            "Sensitivity", "3-bit budget", "4-bit budget")
        for ax, values, unit, title in zip(axes, maps, units, titles):
            factor = 100 if unit == "Sparsity (%)" else 1
            limits = {"vmin": 2, "vmax": 8} if unit == "Bits" else ({"vmin": 10, "vmax": 85} if factor == 100 else {})
            image = ax.imshow([[factor * values[lookup[l, name]] for l in layers] for name in names],
                              aspect="auto", cmap=color, **limits)
            ax.set(yticks=range(len(names)), yticklabels=names, title=title)
            ticks = list(range(0, len(layers), 5))
            ax.set_xticks(ticks, [layers[t] for t in ticks])
            fig.colorbar(image, ax=ax, label=unit, pad=0.015)
        axes[-1].set_xlabel("Layer")
        base.save(fig, f"task1_{lgroup}_allocation")


def recall():
    final = base.data["task2b"]["results"]
    families = (
        ("Dense, mixed training", "dense", "mixed"),
        ("Dilated, mixed training", "dilated", "mixed"),
        ("Linear, mixed training", "linear", "mixed"),
        ("Window, near training", "window", "near"),
    )
    summary = []
    for label, model, split in families:
        row = [label]
        for load in (4, 8, 16):
            runs = [r["mixed"]["accuracy"] for k, r in final.items()
                    if k.startswith(f"mqar_{model}_k{load}_{split}_seed")]
            row.append(f"{100 * mean(runs):.2f}" if len(runs) == 3 else "--")
        summary.append(row)
    base.tex_file("task2b_load", ("Model", "4 pairs", "8 pairs", "16 pairs"), summary)
    histories = sorted((raw / "mqar").glob("*/history.json"))
    if not histories:
        return
    rows = []
    curves = defaultdict(list)
    for path in histories:
        run = path.parent.name
        history = read(path)
        for step, splits in sorted(history["eval"].items(), key=lambda x: int(x[0])):
            for split, row in splits.items():
                rows.append((run, int(step), split, row["correct"], row["total"], row["accuracy"]))
                if split == "mixed":
                    curves[run.rsplit("_seed", 1)[0], int(step)].append(row["accuracy"])
    base.csv_file("task2b_learning", ("run", "update", "split", "correct", "total", "accuracy"), rows)
    fig, ax = base.chart()
    for key, label, color in (("mqar_dense_k16_mixed", "Dense", base.blue),
                              ("mqar_window_k16_mixed", "Window", base.orange),
                              ("mqar_intervention_k16_mixed", "Two local + two global", base.gray)):
        steps = sorted(step for model, step in curves if model == key and len(curves[model, step]) == 3)
        if steps:
            ax.plot(steps, [100 * mean(curves[key, step]) for step in steps], marker="o",
                    label=label, color=color)
    ax.set(xlabel="Training update", ylabel="Development accuracy (%)")
    ax.legend()
    base.save(fig, "task2b_learning")


def cache():
    if not (raw / "task2c/packed_benchmarks.json").exists():
        return
    rows = checked("task2c/packed_benchmarks.json")
    fields = ("packing_ms", "unpacking_ms", "decode_with_unpack_ms", "fp16_decode_ms")
    base.csv_file("task2c_packing", ("layout", "batch", "tokens", "packed bytes", "peak allocated bytes", *fields),
                  ((r["layout"], r["batch"], r["length"], r["packed_bytes"], r["peak_allocated_bytes"],
                    *(median(r[f]) for f in fields)) for r in rows))
    labels = {"int4_tokenwise": "INT4 token-wise", "int4_channelkey": "INT4 channel-wise keys",
              "int2_channelkey": "INT2 channel-wise keys"}
    base.tex_file("task2c_packing", ("Policy", "Batch", "Tokens", "Pack (ms)", "Decode (ms)", "FP16 (ms)"),
                  ((labels.get(r["layout"], r["layout"]), r["batch"], r["length"],
                    *(f"{median(r[f]):.1f}" for f in (fields[0], fields[2], fields[3]))) for r in rows))
    cases = [read(path) for path in sorted((raw / "task2c").glob("KV-*.json"))]
    if not cases:
        return
    fields = ("id", "policy", "gold", "answer", "correct", "encoded_context_tokens", "budget_bytes",
              "packed_bytes", "live_cache_bytes", "peak_allocated_bytes", "evidence_fp16_fraction",
              "reference_answer_nll", "post_prefill_logit_kl", "k_reconstruction_mse",
              "v_reconstruction_mse", "prefill_seconds", "preprocess_seconds", "scoring_seconds",
              "decode_seconds")
    base.csv_file("task2c_cases", fields, ([r.get(f) for f in fields] for r in cases))
    selected = {(r["id"], r["policy"]): r for r in cases if r["id"].endswith("-0-00")}
    case_ids = sorted({case for case, _ in selected})
    paired = []
    for case in case_ids:
        a, b = (selected.get((case, key)) for key in ("int4_tokenwise", "int4_channelkey"))
        if a and b:
            paired.append((case.removeprefix("KV-"), a["gold"], a["answer"] or "--",
                           b["answer"] or "--", f'{a["post_prefill_logit_kl"]:.3g}',
                           f'{b["post_prefill_logit_kl"]:.3g}'))
    base.tex_file("task2c_int4_cases", ("Case", "Gold", "Token-wise", "Channel-wise",
                                     "Token KL", "Channel KL"), paired)
    by_policy = defaultdict(list)
    for row in cases:
        by_policy[row["policy"]].append(row)
    summaries = base.data["task2c"]["policies"]
    for name, records in by_policy.items():
        if len(records) == summaries[name]["prompts"]:
            assert abs(mean(r["correct"] for r in records) - summaries[name]["accuracy"]) < 1e-10
            assert abs(mean(r["decode_seconds"] for r in records) - summaries[name]["mean_decode_seconds"]) < 1e-10


def distillation():
    runs = [read(path) for path in sorted((raw / "task3").glob("distill_*/summary.json"))]
    if not runs:
        return
    rows, costs = [], []
    for run in runs:
        prior = 0
        name = f'{run["method"]} {run["seed"]}'
        for step in run["history"]:
            tokens = step["tokens"] - prior
            rows.append((name, step["update"], step["tokens"], tokens, step["loss_sum"] / tokens,
                         step["lr"], step["skipped"]))
            prior = step["tokens"]
        costs.append((name, run["scored"]["math"], run["scored"]["short"], run["updates"],
                      run["trainable_parameters"], run["total_student_parameters"], run["seconds"]))
    base.csv_file("task3_training",
                  ("draft", "update", "scored tokens", "update tokens", "KL per token",
                   "learning rate", "skipped"), rows)
    base.csv_file("task3_training_cost",
                  ("draft", "math tokens", "short-form tokens", "updates", "trainable parameters",
                   "total student parameters", "saved elapsed seconds"), costs)
    base.tex_file("task3_training", ("Draft", "Scored tokens", "Updates", "Trainable params.", "Elapsed (s)"),
                  ((name.replace("offpolicy", "Off-policy").replace("onpolicy", "On-policy"),
                    f"{math + short:,}", updates, f"{params:,}", f"{seconds:.0f}")
                   for name, math, short, updates, params, _, seconds in costs))
    fig, ax = base.chart()
    for (name, *_), color in zip(costs, (base.blue, "#527e97", base.orange, "#cc8e6c")):
        points = [(row[2], row[3], row[4]) for row in rows if row[0] == name]
        blocks = [points[i:i + 10] for i in range(0, len(points), 10)]
        ax.plot([b[-1][0] for b in blocks],
                [sum(n * loss for _, n, loss in b) / sum(n for _, n, _ in b) for b in blocks],
                color=color, marker=".", label=name.replace("offpolicy", "Off-policy").replace("onpolicy", "On-policy"))
    ax.set(xlabel="Scored tokens", ylabel="KL per token")
    ax.legend(fontsize=8)
    base.save(fig, "task3_training")
    merges = [(path.parent.name, read(path))
              for path in sorted((raw / "task3/merged").glob("*/merge_validation.json"))]
    fields = ("fp32_max_abs_logit_error", "fp16_max_abs_logit_error", "fp16_mean_abs_logit_error",
              "fp16_mean_forward_kl", "fp16_top1_agreement")
    base.csv_file("task3_merge", ("draft", *fields),
                  ((name, *(record[key] for key in fields)) for name, record in merges))
    if merges:
        base.tex_file("task3_merge", ("Draft", "FP32 max error", "FP16 max error", "FP16 top-1 (%)"),
                      ((drafts[name], f'{record[fields[0]]:.3g}', f'{record[fields[1]]:.3g}',
                        f'{100 * record[fields[4]]:.1f}') for name, record in merges))


drafts = {
    "original": "Original", "offpolicy_seed6304": "Off-policy 6304", "offpolicy_seed6305": "Off-policy 6305",
    "onpolicy_seed6304": "On-policy 6304", "onpolicy_seed6305": "On-policy 6305",
}
workloads = {"math": "Math", "familiar": "Familiar", "shifted": "Shifted"}


def workload_kind(prompt):
    if prompt.startswith("GSM8K-"):
        return "math"
    return prompt.split("-")[1]


def decoding():
    rows = [read(path) for path in sorted((raw / "task3/speed").glob("*.json"))]
    if rows:
        sets = defaultdict(list)
        combined = defaultdict(list)
        round_times = defaultdict(list)
        cases = []
        time_fields = ("draft_seconds", "verify_seconds", "sampling_seconds", "cache_seconds")
        for row in rows:
            rec = row["speculative"]
            rounds = rec["rounds"]
            times = [1000 * sum(r[key] for r in rounds) for key in time_fields]
            kind = workload_kind(row["prompt_id"])
            record = (row["draft"], row["gamma"], kind, row["prompt_id"], row["repetition"],
                      len(rec["tokens"]), rec["eos"], rec["truncated"], row["accepted"], row["proposed"],
                      row["acceptance"], row["target_passes_per_output_token"], row["measured_speedup"],
                      row["projected_speedup"], row["break_even_acceptance"], row["speculative_seconds"],
                      row["target_only_seconds"], 1000 * rec["prefill_seconds"],
                      1000 * row["host_overhead_seconds"], *times, row["speculative_peak_allocated_bytes"],
                      len(rec["tokens"]) / row["speculative_seconds"],
                      len(row["target_only"]["tokens"]) / row["target_only_seconds"],
                      row["cost_ratio_c"], row["verification_ratio_vgamma"],
                      row["draft_forward_calls"], row["target_verifications"],
                      sum(r["accepted"] + r["rejected"] for r in rounds))
            cases.append(record)
            sets[row["draft"], row["gamma"], kind].append(record)
            key = row["draft"], row["gamma"]
            combined[key].append(record)
            round_times[key].extend(tuple(1000 * r[key] for key in time_fields) for r in rounds)
        metrics = ("output tokens", "EOS", "truncated", "accepted", "proposed", "acceptance",
                   "target passes per token", "measured speedup", "projected speedup",
                   "break-even acceptance", "spec seconds", "target seconds", "prefill ms",
                   "host ms", "draft ms", "verification ms", "sampling ms", "cache ms", "peak bytes",
                   "spec tokens/sec", "target tokens/sec", "draft cost ratio", "verification cost ratio",
                   "draft calls", "rounds", "examined proposals")
        base.csv_file("task3_speed_cases", ("draft", "proposals", "workload", "prompt", "repeat", *metrics), cases)
        averages = []
        for key, sample in sorted(sets.items()):
            avg = [mean(vals) if vals else None for vals in
                   ([r[i] for r in sample if r[i] is not None] for i in range(5, len(cases[0])))]
            averages.append((*key, len(sample), len({r[3] for r in sample}), *avg))
        base.csv_file("task3_workloads", ("draft", "proposals", "workload", "runs", "prompts", *metrics), averages)
        table = []
        for name, label in drafts.items():
            cells = []
            for kind, expected in (("math", 120), ("familiar", 60), ("shifted", 60)):
                rows = sets.get((name, 4, kind), [])
                cells.append(f"{mean(r[12] for r in rows):.3f}" if len(rows) == expected else "--")
            table.append((label, *cells))
        base.tex_file("task3_workloads", ("Draft", *workloads.values()), table)
        saved = base.data["task3"]["speed"]
        for (name, gamma), records in combined.items():
            summary = saved[f"{name}_gamma{gamma}"]
            if len(records) == summary["repetitions"]:
                assert abs(mean(r[12] for r in records) - summary["mean_measured_speedup"]) < 1e-10
                assert abs(mean(r[10] for r in records) - summary["mean_acceptance"]) < 1e-10
        base.csv_file("task3_round_time",
                      ("draft", "proposals", "runs", "rounds", "draft ms", "verification ms", "sampling ms", "cache ms"),
                      ((*key, len(combined[key]), len(values), *(mean(x) for x in zip(*values)))
                       for key, values in sorted(round_times.items())))
        selected = [(label, round_times[name, 4]) for name, label in drafts.items()
                    if len(combined[name, 4]) == 240]
        if selected:
            fig, ax = base.chart()
            left = [0.0] * len(selected)
            for i, (label, color) in enumerate(zip(
                ("Draft", "Verify", "Sample", "Cache"), (base.blue, base.orange, "#859cab", "#a6a8a8")
            )):
                values = [mean(r[i] for r in group) for _, group in selected]
                ax.barh([name for name, _ in selected], values, left=left, color=color, label=label)
                left = [a + b for a, b in zip(left, values)]
            ax.invert_yaxis()
            ax.set_xlabel("Time per round (ms)")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=4, fontsize=8)
            base.save(fig, "task3_round_time")

    fixed = [read(path) for path in sorted((raw / "task3/fixed64").glob("*.json"))]
    if fixed:
        base.csv_file("task3_fixed64", ("draft", "prompt", "spec seconds", "target seconds", "speedup"),
                      ((r["draft"], r["prompt_id"], r["speculative_seconds"], r["target_only_seconds"],
                        r["speedup"]) for r in fixed))
        by_draft = defaultdict(list)
        for r in fixed:
            by_draft[r["draft"]].append(r["speedup"])
        base.tex_file("task3_fixed64", ("Draft", "Prompts", "Speed ratio"),
                      ((label, len(by_draft[key]),
                        f"{mean(by_draft[key]):.3f}" if len(by_draft[key]) == 24 else "--")
                       for key, label in drafts.items()))
    standalone = [read(path) for path in sorted((raw / "task3/standalone").glob("*.json"))]
    if standalone:
        groups = defaultdict(list)
        for r in standalone:
            groups[r["draft"], workload_kind(r["prompt_id"])].append(r)
        base.csv_file("task3_standalone", ("draft", "workload", "prompts", "correct", "truncated"),
                      ((*key, len(rs), sum(r["correct"] for r in rs), sum(r["truncated"] for r in rs))
                       for key, rs in sorted(groups.items())))
        base.tex_file("task3_standalone", ("Draft", *workloads.values()),
                      ((label, *(f"{sum(r['correct'] for r in rs)}/{len(rs)}" if rs else "--"
                                 for rs in (groups.get((key, kind), []) for kind in workloads)))
                       for key, label in drafts.items()))


def main():
    verify()
    paired_tables()
    attention()
    compression()
    recall()
    cache()
    distillation()
    decoding()


if __name__ == "__main__":
    main()
