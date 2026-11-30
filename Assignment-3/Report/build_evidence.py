"""Render PA3 numerical evidence from the immutable results branch exports."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHODS = {
    "baseline": "Base", "full_mid": "Full FT (625)", "full_final": "Full FT",
    "l2sp_final": "Full FT + L2-SP", "lora4_final": "LoRA-4",
    "lora16_final": "LoRA-16", "oplora16_final": "OPLoRA-16",
    "full": "Full FT", "l2sp": "Full FT + L2-SP", "lora4": "LoRA-4",
    "lora16": "LoRA-16", "oplora16": "OPLoRA-16",
    "first": "FirstAns", "sc": "Self-consistency", "certainty_max": "Certainty max",
    "certainty_rwc": "Certainty RWC", "logp_max": "Logp max", "logp_rwc": "Logp RWC",
    "shortest_max": "Shortest", "vision_max": "Vision max", "vision_rwc": "Vision RWC",
    "visconf_max": "VisConf max", "visconf_rwc": "VisConf RWC",
    "token_fusion_max": "Token fusion max", "token_fusion_rwc": "Token fusion RWC",
}
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8A5E00", "#567B91"]
STYLES = ["-", "--", "-.", ":", "--", "-."]
CONDITIONS = {"correct": "Correct", "complementary": "Swap", "mismatched": "Mismatch",
              "no_image": "No image"}
GIB = 1024**3
MIB = 1024**2


def number(value, places=2):
    return "NA" if pd.isna(value) else f"{value:.{places}f}"


def percent(value):
    return number(100 * value)


def signed(value):
    return f"{value:+.2f}"


def write_table(directory, name, headers, rows):
    rows = list(rows)
    assert all(len(row) == len(headers) for row in rows), name
    with (directory / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([headers, *rows])
    escaping = str.maketrans({"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#"})
    def row_text(row):
        return " & ".join(str(cell).translate(escaping) for cell in row) + r" \\"
    lines = [r"\begin{tabular}{" + "l" + "r" * (len(headers) - 1) + "}",
             r"\toprule", row_text(headers), r"\midrule"]
    lines.extend(row_text(row) for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (directory / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def save(fig, directory, name):
    fig.savefig(directory / (name + ".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def task1(source, figures, tables):
    summary = source / "summary"
    benchmark = pd.read_csv(summary / "benchmarks_wide.csv")
    benchmarks = ["gsm8k_cot", "hellaswag", "boolq", "arc_easy"]
    assert len(benchmark) == 7 and benchmark.condition.is_unique
    base = benchmark.loc[benchmark.condition == "baseline"].iloc[0]
    for key in benchmarks:
        assert np.allclose(100 * (benchmark[key + "_score"] - base[key + "_score"]),
                           benchmark[key + "_change_pp"])
    write_table(tables, "task1_benchmarks",
                ["Condition", "GSM8K", "HellaSwag", "BoolQ", "ARC-Easy"],
                [[METHODS[row["condition"]], *[
                    f'{percent(row[k + "_score"])} ({signed(row[k + "_change_pp"])})'
                    for k in benchmarks]] for row in benchmark.to_dict("records")])
    shutil.copyfile(summary / "benchmarks.csv", tables / "task1_benchmark_details.csv")

    logs = pd.read_csv(summary / "training_compact.csv")
    by_method = {k: v.sort_values("update") for k, v in logs.groupby("method")}
    assert set(by_method) == {"full", "l2sp", "lora4", "lora16", "oplora16"}
    for k, frame in by_method.items():
        expected = np.r_[1:313, 938:1251] if k == "full" else np.arange(1, 1251)
        assert np.array_equal(frame["update"], expected), k
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 2.1), layout="constrained")
    for i, k in enumerate(["full", "l2sp", "lora4", "lora16", "oplora16"]):
        d = by_method[k].set_index("update").reindex(range(1, 1251))
        smoothed = d.sft_loss.groupby(d.sft_loss.isna().cumsum()).transform(
            lambda s: s.rolling(50, min_periods=1).mean())
        axes[0].plot(d.index, smoothed.where(d.sft_loss.notna()),
                     label=METHODS[k], color=COLORS[i], linestyle=STYLES[i])
    axes[0].axvspan(313, 937, alpha=0.09, color=COLORS[0])
    axes[0].set(xlabel="Optimizer update", ylabel="Smoothed SFT loss")
    axes[0].axvline(625, color="0.6", linewidth=0.7)
    axes[0].legend(ncol=2, fontsize=6)
    l2 = by_method["l2sp"]
    axes[1].plot(l2["update"], l2.penalty, color=COLORS[1])
    axes[1].set(xlabel="Optimizer update", ylabel="L2-SP penalty (weighted)")
    save(fig, figures, "task1_training")

    resources = pd.read_csv(summary / "resources.csv")
    for column in ["gpu0_peak_allocated_bytes", "gpu1_peak_allocated_bytes"]:
        resources[column] = resources.method.map(logs.groupby("method")[column].max())
    write_table(tables, "task1_resources",
                ["Method", "Trainable (M)", "Train (min)", "GPU 0 (GiB)",
                 "GPU 1 (GiB)", "Checkpoint (MiB)"],
                [[METHODS[r.method], number(r.trainable_parameters / 1e6, 3),
                  number(r.training_seconds / 60, 1), number(r.peak_gpu_bytes / GIB),
                  number(r.gpu1_peak_allocated_bytes / GIB) if r.gpu1_peak_allocated_bytes else "--",
                  number(r.checkpoint_bytes / MIB, 1)] for r in resources.itertuples()])
    resources.to_csv(tables / "task1_resource_details.csv", index=False)
    write_table(tables, "task1_regularization",
                ["Method", "Final SFT", "Final penalty", "Final L2 displacement"],
                [[METHODS[k], number(d.sft_loss.iloc[-1], 5), number(d.penalty.iloc[-1], 5),
                  number(d.displacement.iloc[-1], 4)]
                 for k in ["full", "l2sp"] for d in [by_method[k]]])
    gsm = pd.read_csv(summary / "gsm8k_generation.csv")
    assert (gsm.evaluated == 1319).all()
    assert np.allclose(gsm.exact_matches / gsm.evaluated, benchmark.gsm8k_cot_score)
    write_table(tables, "task1_gsm8k_generation",
                ["Condition", "Exact matches", "No extraction", "Flagged truncation"],
                [[METHODS[r.condition], r.exact_matches, r.unextracted, r.truncation_lower_bound]
                 for r in gsm.itertuples()])

    weights = pd.read_csv(source / "diagnostics" / "weight_space.csv")
    activations = pd.read_csv(source / "diagnostics" / "activation_ratios.csv")
    probes = activations.groupby(["condition", "layer", "group"]).ratio
    assert len(weights) == 18 and (probes.size() == 32).all()
    diag = weights.merge(probes.mean().unstack().reset_index(), on=["condition", "layer"],
                         validate="one_to_one")
    write_table(tables, "task1_diagnostics",
                ["Condition", "Layer", "Interference", "Rel. update", "GSM8K R", "HellaSwag R"],
                [[METHODS[r.condition], r.layer, f"{r.rho:.3g}", f"{r.eta:.4f}",
                  f"{r.gsm8k:.4f}", f"{r.hellaswag:.4f}"] for r in diag.itertuples()])
    for name in ["annotation_template.csv", "all_168_responses.csv"]:
        shutil.copyfile(source / "qualitative" / name, tables / ("task1_" + name))
    assert len(pd.read_csv(tables / "task1_annotation_template.csv")) == 42


def task2(source, figures, tables):
    metrics = json.loads((source / "metrics.json").read_text())
    f = ("accuracy", "pair_accuracy", "identical_answer_rate", "empty_answer_rate",
         "reference_nll", "seconds_per_answer")
    for suite, names in [("ground_test", ["presence", "counting"]),
                         ("natural_test", ["yes/no", "number", "other"])]:
        d = metrics[suite]
        assert set(d["correct"]["by_type"]) == set(names)
        write_table(tables, "task2_" + suite,
                    ["Image", "Score", *[n.capitalize() for n in names], "Pair",
                     "Identical", "Empty", "Ref. NLL", "ms/answer"],
                    [[label, percent(d[k]["accuracy"]["mean"]),
                      *[percent(d[k]["by_type"][n]["accuracy"]["mean"]) for n in names],
                      *[percent(d[k][n]["mean"]) for n in f[1:4]],
                      number(d[k]["reference_nll"]["mean"], 3),
                      number(1000*d[k]["seconds_per_answer"]["mean"], 1)]
                     for k, label in CONDITIONS.items()])
        write_table(tables, "task2_" + suite + "_paired",
                    ["Metric", "Advantage", "95% low", "95% high"],
                    [[name, *[number(val*scale, 3) for val in
                              [d["correct_image_advantages"][key]["mean"],
                               *d["correct_image_advantages"][key]["ci95"]]]]
                     for key, name, scale in
                     [("accuracy", "Score (pp)", 100), ("pair_accuracy", "Pair score (pp)", 100),
                      ("reference_nll", "Reference NLL", 1),
                      ("seconds_per_answer", "Generation time (ms)", 1000)]])
        write_table(tables, "task2_" + suite + "_partner",
                    ["Image", "Partner-follow (%)"],
                    [[label, percent(d["partner_follow_rate"][k])] for k, label in CONDITIONS.items()])
        raw = json.loads((source / (suite + "-qualitative.json")).read_text())
        pd.DataFrame(raw).sort_values(["pair_id", "image_id", "condition"]).to_csv(
            tables / ("task2_" + suite + "_examples.csv"), index=False)
    for name in ["metrics.json", "timing.json", "memory.json"]:
        shutil.copyfile(source / name, tables / ("task2_" + name))
    shutil.copyfile(source / "learning_curves.png", figures / "task2_learning_curves.png")
    timing = json.loads((source / "timing.json").read_text())
    memory = json.loads((source / "memory.json").read_text())
    write_table(tables, "task2_resources", ["Phase", "Seconds", "Alloc. GiB", "Reserved GiB"],
                [[label, number(seconds, 1), number(memory[key]["peak_allocated_bytes"] / GIB),
                  number(memory[key]["peak_reserved_bytes"] / GIB)]
                 for label, key, seconds in
                 [("Feature caching", "features", timing["features"]["seconds"]),
                  ("Main training", "training", timing["training_seconds"]),
                  ("Final evaluation", "final_evaluation", timing["final_evaluation_session_seconds"])]])
    params = json.loads((source / "trainable_parameters.json").read_text())
    write_table(tables, "task2_parameters", ["Stage", "Connector", "LoRA", "Total"],
                [[k, f'{v["connector"]:,}', f'{v["lora"]:,}', f'{sum(v.values()):,}']
                 for k, v in params.items()])
    smoke = json.loads((source / "stage_smoke.json").read_text())
    write_table(tables, "task2_stage_smoke",
                ["Stage", "Seconds/update", "Alloc. GiB", "Reserved GiB"],
                [[r["stage"], number(r["seconds_per_update"], 3),
                  number(r["peak_allocated_bytes"] / GIB),
                  number(r["peak_reserved_bytes"] / GIB)] for r in smoke])


def task3(source, figures, tables):
    datasets = {"math": "MATH", "mathvista": "MathVista"}
    methods = ["sc", "certainty_rwc", "certainty_max", "logp_max", "logp_rwc", "visconf_rwc"]
    fig, axes = plt.subplots(2, 2, figsize=(5.7, 3.95), layout="constrained")
    for col, (key, name) in enumerate(datasets.items()):
        directory = source / "exports" / key
        d = pd.read_csv(directory / "summary.csv")
        assert set(d.N) == {1, 2, 4, 8, 16, 32}
        assert np.allclose(d.oracle - d.correct, d.selection_miss)
        assert np.allclose(d.oracle + d.sampling_miss, 1)
        sc = d[d.method == "sc"].sort_values("N")
        for ax, x, xlabel in [(axes[0, col], "N", "Candidate budget"),
                               (axes[1, col], "tokens", "Mean output tokens consumed")]:
            ax.plot(sc[x], 100 * sc.oracle, color="black", linestyle=":", label="Oracle")
            for i, method in enumerate(methods):
                a = d[d.method == method].sort_values("N")
                if not a.empty:
                    ax.plot(a[x], 100 * a.correct, label=METHODS[method], marker=".",
                            color=COLORS[i], linestyle=STYLES[i])
            ax.axhline(100*d[d.method == "first"].correct.iloc[0], color="0.55",
                       linewidth=0.8, linestyle="--", label="FirstAns")
            ax.set(xscale="log", xlabel=xlabel, ylabel="Accuracy / coverage (%)")
            if x == "N":
                ax.set_xticks(sc.N, labels=sc.N)
                ax.set_title(name)
        ci = pd.read_csv(directory / "paired_intervals.csv")
        data = d.merge(ci[["N", "method", "low", "high"]], on=["method", "N"], how="left")
        at32 = data[data.N == 32]
        write_table(tables, "task3_" + key + "_n32",
                    ["Selector", "Accuracy", "Delta vs SC [95% CI]", "Tokens", "Sample miss", "Select miss"],
                    [[METHODS[r.method], percent(r.correct),
                      ("--" if pd.isna(r.low) else
                       f"{signed(100*(r.correct-sc.correct.iloc[-1]))} "
                       f"[{signed(100*r.low)}, {signed(100*r.high)}]"),
                      number(r.tokens, 0), percent(r.sampling_miss), percent(r.selection_miss)]
                     for r in at32.itertuples()])
        for filename in ["summary.csv", "paired_intervals.csv", "policies.json", "signal_summary.csv",
                         "stopping_histogram.csv", "similar_cost_comparison.csv",
                         "retrospective_pool_fraction.csv"]:
            shutil.copyfile(directory / filename, tables / f"task3_{key}_{filename}")
        signal = pd.read_csv(directory / "signal_summary.csv")
        write_table(tables, "task3_" + key + "_signals",
                    ["Signal", "Bottom (%)", "Top (%)", "Delta (pp)", "Corr. correct", "Corr. length"],
                    [[r.score.replace("_", " "), percent(r.bottom_accuracy), percent(r.top_accuracy),
                      signed(100*r.quartile_difference), number(r.correctness_correlation, 3),
                      number(r.length_correlation, 3)] for r in signal.itertuples()])
        policies = json.loads((directory / "policies.json").read_text())["selected"]
        adaptive = pd.read_csv(directory / "adaptive_summary.csv").merge(
            pd.read_csv(directory / "similar_cost_comparison.csv"), on="family", validate="one_to_one")
        hist = pd.read_csv(directory / "stopping_histogram.csv").pivot(index="family", columns="N", values="count")
        assert (hist.sum(axis=1) == 8000).all()
        write_table(tables, "task3_" + key + "_adaptive",
                    ["Policy", "Tau", "Gamma", "Eval acc.", "Tokens", "Mean N",
                     "SC N", "SC acc.", "SC tokens"],
                    [[r.family, policies[r.family]["tau"], policies[r.family]["gamma"],
                      percent(r.correct), number(r.tokens, 0), number(r.N),
                      int(r.fixed_N), percent(r.fixed_accuracy), number(r.fixed_tokens, 0)]
                     for r in adaptive.itertuples()])
        write_table(tables, "task3_" + key + "_stops",
                    ["Policy", "N=4", "N=8", "N=16", "N=32", "Wrong early (%)", "Fixed-32 recovery (%)"],
                    [[r.family, *[int(hist.loc[r.family, n]) if n in hist else 0 for n in (4, 8, 16, 32)],
                      percent(r.incorrect_early), percent(r.recoverable_fixed32)]
                     for r in adaptive.itertuples()])
        for n in ["failure_decomposition", "stopping_distribution", "signal_quartiles"]:
            shutil.copyfile(directory / (n + ".png"), figures / f"task3_{key}_{n}.png")
    handles, labels = axes[1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=6)
    save(fig, figures, "task3_accuracy_cost")

    mathvista = source / "exports" / "mathvista"
    for name in ["fusion_ablation", "token_trajectories"]:
        shutil.copyfile(mathvista / (name + ".png"), figures / ("task3_mathvista_" + name + ".png"))
    shutil.copyfile(mathvista / "token_associations_summary.csv", tables / "task3_mathvista_token_associations.csv")

    live = source / "exports" / "live"
    d = pd.read_csv(live / "summary.csv").set_index("strategy").loc[["single", "parallel", "refinement"]]
    per = pd.read_csv(live / "per_question.csv")
    assert per.sample_id.nunique() == 50 and len(per) == 150 and per.calls.sum() == 300
    write_table(tables, "task3_live",
                ["Strategy", "Accuracy", "Input tok.", "Output tok.", "Seconds",
                 "Extract (%)", "Trunc. (%)"],
                [[r.Index.capitalize(), percent(r.correct), number(r.input_tokens, 0),
                  number(r.output_tokens, 0), number(r.elapsed_s, 1),
                  percent(r.extraction_success), percent(r.truncation_rate)] for r in d.itertuples()])
    transitions = pd.read_csv(live / "revision_transitions.csv")
    counts = {(r.initial_correct, r.correct): r.questions for r in transitions.itertuples()}
    assert sum(counts.values()) == 50
    write_table(tables, "task3_revision", ["Initial", "Final wrong", "Final correct"],
                [[label, counts.get((i, 0), 0), counts.get((i, 1), 0)]
                 for i, label in enumerate(["Wrong", "Correct"])])
    for name in ["summary.csv", "paired_intervals.csv", "per_question.csv"]:
        shutil.copyfile(live / name, tables / ("task3_live_" + name))
    for key in datasets:
        directory = source / "exports" / key
        shutil.copyfile(directory / "cases_compact.json", tables / f"task3_{key}_cases.json")
    shutil.copyfile(live / "examples_compact.json", tables / "task3_live_examples.json")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("source", type=Path, help="Staged results organized into task1, task2 and task3")
    args.add_argument("report", type=Path, help="Root for the standalone evidence folder")
    options = args.parse_args()
    figures = options.report / "figures"
    tables = options.report / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
    task1(options.source / "task1", figures, tables)
    task2(options.source / "task2", figures, tables)
    task3(options.source / "task3", figures, tables)
    if (options.report / "figure_data").is_dir():
        from build_report_figures import render

        render(options.report)


if __name__ == "__main__":
    main()
