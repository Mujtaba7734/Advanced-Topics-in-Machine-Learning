"""Rebuild report evidence from the unchanged saved PA4 exports."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent / "evidence"
source, tables, figures = (root / name for name in ("source", "tables", "figures"))
for folder in (tables, figures):
    folder.mkdir(exist_ok=True)
data = json.loads((source / "aggregate.json").read_text(encoding="utf-8-sig"))
runs = json.loads((source / "collection.json").read_text(encoding="utf-8-sig"))["runs"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
blue, orange, gray = "#215d82", "#ac5629", "#57636c"
mib = 2**20


def csv_file(name, headers, rows):
    with (tables / (name + ".csv")).open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(headers)
        writer.writerows(rows)


def tex_file(name, headers, rows):
    def line(row):
        return " & ".join(str(v).replace("_", r"\_").replace("%", r"\%") for v in row) + r" \\"
    columns = "l" + "r" * (len(headers) - 1)
    contents = [r"\begin{tabular}{" + columns + "}", r"\toprule", line(headers), r"\midrule",
                *(line(row) for row in rows), r"\bottomrule", r"\end{tabular}"]
    (tables / (name + ".tex")).write_text("\n".join(contents) + "\n", encoding="utf-8")


def save(fig, name):
    fig.savefig(figures / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(figures / (name + ".png"), bbox_inches="tight", dpi=180)
    plt.close(fig)


def chart():
    return plt.subplots(figsize=(6.3, 2.7), layout="constrained")


def intervals(name, rows):
    csv_file(name, ("comparison", "metric", "bootstrap_mean", "ci_low", "ci_high", "pairs", "resamples"),
             ((key, metric, row["difference_mean"], *row["ci95"], row["pairs"], row["resamples"])
              for key, metric, row in rows))


def compression():
    task = data["task1"]
    cond = task["conditions"]
    names = {"baseline": "FP16", "p2_wanda_2of4": "Wanda 2:4"}
    for p, label, levels in (("p1_mag", "Magnitude", (25, 50, 75)),
                              ("p2_wanda", "Wanda", (25, 50, 75)),
                              ("p3_adaptive", "Adaptive", (50, 75))):
        names.update({f"{p}_{s}": f"{label} {s}%" for s in levels})
    for b in (3, 4, 8):
        names[f"q1_int{b}"] = f"INT{b}"
        names[f"q2_awq_int{b}"] = f"AWQ INT{b}"
        if b != 8:
            names[f"q3_mixed_int{b}budget"] = f"Mixed, {b}-bit budget"
    csv_file("task1_all", ("run", *cond["baseline"]), ((k, *(row[field] for field in cond["baseline"]))
                                                        for k, row in cond.items()))
    headers = ("Method", "MiB", "WikiText PPL", "C4 PPL", "HellaSwag (%)", "Items")

    def display(key):
        row = cond[key]
        return (names[key], f'{row["packed_bytes"] / mib:.2f}', f'{row["wikitext_ppl"]:.4g}',
                f'{row["c4_ppl"]:.4g}', f'{100 * row["hellaswag_acc_norm"]:.2f}', row["hellaswag_count"])

    main_keys = ("baseline", "p1_mag_50", "p2_wanda_50", "p3_adaptive_50", "q2_awq_int3",
                 "q3_mixed_int3budget", "q2_awq_int4", "q3_mixed_int4budget")
    tex_file("task1_main", headers, map(display, main_keys))
    tex_file("task1_all", headers, map(display, cond))
    intervals("task1_paired", ((k, metric, row) for k, metrics in task["paired_intervals"].items()
                              for metric, row in metrics.items()))
    fig, ax = chart()
    for label, keys, color, marker in (("Pruning", [k for k in cond if k.startswith("p")], blue, "o"),
                                       ("Quantization", [k for k in cond if k.startswith("q")], orange, "s"),
                                       ("FP16", ["baseline"], gray, "D")):
        ax.scatter([cond[k]["packed_bytes"] / mib for k in keys],
                   [cond[k]["wikitext_ppl"] for k in keys], label=label, c=color, marker=marker)
    ax.set(xlabel="Packed size (MiB)", ylabel="WikiText-2 perplexity", yscale="log")
    ax.legend()
    save(fig, "task1_size")
    fig, ax = chart()
    for index, (key, rows) in enumerate(task["paired_intervals"].items()):
        a, b = key.split("_minus_")
        row = rows["hellaswag_acc_norm"]
        low, high = [100 * v for v in row["ci95"]]
        value = 100 * (cond[a]["hellaswag_acc_norm"] - cond[b]["hellaswag_acc_norm"])
        label = f'{names[a]} vs. {names[b]} ({row["pairs"]})'
        ax.hlines(label, low, high, color=blue)
        ax.scatter(value, label, color=blue)
    ax.axvline(0, color=gray, linestyle="--")
    ax.invert_yaxis()
    ax.set_xlabel("Change in HellaSwag accuracy (points)")
    save(fig, "task1_paired")


def mqar():
    task = data["task2b"]
    splits = ("near", "mixed", "far")
    rows, distance = [], []
    for run, result in task["results"].items():
        variants = [("trained", result)]
        if "dense_test_time_window_mask" in result:
            variants.append(("test window", result["dense_test_time_window_mask"]))
        for mode, metrics in variants:
            for split in splits:
                row = metrics[split]
                rows.append((run, mode, split, row["correct"], row["total"], row["accuracy"]))
                distance.extend((run, mode, split, key, part["correct"], part["total"])
                                for key, part in row["distance_bins"].items())
    csv_file("task2b_recall", ("run", "mask", "split", "correct", "total", "accuracy"), rows)
    csv_file("task2b_distance", ("run", "mask", "split", "distance", "correct", "total"), distance)
    groups = (("Dense, near training", "dense_k16_near", "trained"),
              ("Same dense + test window", "dense_k16_near", "test window"),
              ("Window, near training", "window_k16_near", "trained"),
              ("Dense, mixed training", "dense_k16_mixed", "trained"),
              ("Window, mixed training", "window_k16_mixed", "trained"),
              ("Intervention, mixed training", "intervention_k16_mixed", "trained"))
    results = []
    for name, prefix, mode in groups:
        scores = [[100 * value for run, mask, split, _, _, value in rows
                   if run.startswith("mqar_" + prefix + "_") and mask == mode and split == target]
                  for target in splits]
        assert all(len(seed_scores) == 3 for seed_scores in scores)
        results.append((name, scores))
    tex_file("task2b_main", ("Model", "Near (%)", "Mixed (%)", "Far (%)"),
             ((name, *(f"{mean(values):.2f}" for values in scores)) for name, scores in results))
    fig, ax = chart()
    for index, (name, scores) in enumerate(results[:3]):
        x = [i + (index - 1) * 0.23 for i in range(3)]
        ax.bar(x, [mean(values) for values in scores], width=0.21, label=name,
               color=(blue, orange, gray)[index])
        for position, values in zip(x, scores):
            ax.scatter([position] * len(values), values, s=9, c="#20252a", zorder=3)
    ax.set_xticks(range(3), ["Near", "Mixed", "Far"])
    ax.set(ylabel="Accuracy", ylim=(0, 108))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.20), ncol=3, fontsize=7)
    save(fig, "task2b_mask")

    fig, ax = chart()
    bins = ("[0,32)", "[32,64)", "[64,128)", "[128,256)")
    for name, prefix, mode in groups[:3]:
        values = [mean(100 * n / total for run, mask, split, key, n, total in distance
                       if run.startswith("mqar_" + prefix + "_") and mask == mode
                       and split == "mixed" and key == d) for d in bins]
        ax.plot(bins, values, marker="o", label=name)
    ax.set(xlabel="Distance to evidence (tokens)", ylabel="Accuracy")
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(fontsize=8)
    save(fig, "task2b_distance")


def cache():
    task = data["task2c"]
    policies = task["policies"]
    labels = {"fp16_full": "Full FP16", "sink_recent": "Sink + recent",
              "question_aware": "Question-aware", "int4_tokenwise": "INT4 token-wise",
              "int4_channelkey": "INT4 channel-wise keys", "hybrid_int2": "FP16 + INT2"}
    csv_file("task2c_policies", ("policy", *policies["fp16_full"]),
             ((k, *(row[field] for field in policies["fp16_full"])) for k, row in policies.items()))
    intervals("task2c_paired", ((k, "accuracy", row) for k, row in task["paired_accuracy_intervals"].items()))
    result = []
    for key, label in labels.items():
        row = policies[key]
        count = round(row["accuracy"] * row["prompts"])
        assert abs(count / row["prompts"] - row["accuracy"]) < 1e-10
        result.append((label, f'{count}/{row["prompts"]}', f'{row["mean_packed_bytes"] / mib:.2f}',
                       f'{row["mean_decode_seconds"] * 1000:.0f}'))
    tex_file("task2c_main", ("Cache policy", "Correct", "MiB", "Decode (ms)"), result)
    fig, ax = chart()
    ax.barh(list(labels.values()), [100 * policies[k]["accuracy"] for k in labels], color=blue)
    ax.invert_yaxis()
    ax.set(xlabel="Retrieval accuracy", xlim=(0, 104))
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    save(fig, "task2c_accuracy")


def speculation():
    task = data["task3"]
    speed = task["speed"]
    labels = {"original": "Original", "offpolicy_seed6304": "Off-policy 6304",
              "offpolicy_seed6305": "Off-policy 6305", "onpolicy_seed6304": "On-policy 6304",
              "onpolicy_seed6305": "On-policy 6305"}
    csv_file("task3_speed", ("run", *speed["original_gamma2"]),
             ((key, *(row[field] for field in speed["original_gamma2"])) for key, row in speed.items()))
    intervals("task3_paired", ((k, "see comparison", row) for k, row in task["paired_intervals"].items()))
    metrics = ("expected_acceptance", "forward_kl", "reverse_kl", "greedy_agreement", "positions", "tv")
    csv_file("task3_prefixes", ("draft", "prefix bank", "workload", "position range", *metrics),
             ((*k.split("|"), *(v[field] for field in metrics)) for k, v in task["alignment"].items()))
    headers = ("Draft", "Proposals", "Accepted (%)", "Target passes/token", "Speedup")
    result = []
    for gamma in (2, 4):
        for k, label in labels.items():
            row = speed[f"{k}_gamma{gamma}"]
            result.append((label, gamma, f'{100 * row["mean_acceptance"]:.1f}',
                           f'{row["mean_target_passes_per_token"]:.3f}', f'{row["mean_measured_speedup"]:.3f}'))
    tex_file("task3_main", headers, result[5:])
    tex_file("task3_all", headers, result)
    fig, ax = chart()
    for gamma, marker, color in ((2, "o", blue), (4, "s", orange)):
        ax.plot(list(labels.values()), [speed[f"{k}_gamma{gamma}"]["mean_measured_speedup"] for k in labels],
                linestyle="none", marker=marker, label=f"{gamma} proposals", color=color)
    ax.axhline(1, linestyle="--", color=gray, label="Target-only")
    ax.set_ylabel("Speedup vs. target-only")
    ax.tick_params(axis="x", labelrotation=18)
    ax.legend(fontsize=8)
    save(fig, "task3_speed")
    fig, ax = chart()
    buckets = ("1-16", "17-32", "33-64", "65-192")
    for key, label in labels.items():
        scores = [task["alignment"][f"{key}|teacher|math|{position}"] for position in buckets]
        ax.plot(buckets, [100 * row["expected_acceptance"] for row in scores], marker="o", label=label)
    ax.set(xlabel="Token position", ylabel="Expected acceptance")
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(fontsize=8)
    save(fig, "task3_alignment")


def main():
    compression()
    mqar()
    cache()
    speculation()
    csv_file("saved_output_inventory", ("stage", "run", "Kaggle output path", "bytes", "sha256"),
             ((run["stage"], run["run_id"], path, meta["size"], meta["sha256"])
              for run in runs for path, meta in run["files"].items()))
    (source / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in (source / "aggregate.json", source / "collection.json")), encoding="ascii")


if __name__ == "__main__":
    main()

