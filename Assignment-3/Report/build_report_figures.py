"""Refresh the report figures from saved, machine-readable experiment results.

The optional ``--prepare-from`` step extracts compact plot data from the source
commit's Task 1/2 logs and MathVista examples. Normal runs use only the compact
data under ``evidence/figure_data`` and the existing evidence tables.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


BLUE = "#1769AA"
ORANGE = "#D96B27"
GREEN = "#25856A"
PURPLE = "#7A5CA7"
GRAY = "#666666"
GRID = "#D9DEE4"
METHODS = [
    ("full", "Full FT", BLUE, "-"),
    ("l2sp", "L2-SP", ORANGE, "-"),
    ("lora4", "LoRA-4", GREEN, "--"),
    ("lora16", "LoRA-16", PURPLE, "-"),
    ("oplora16", "OPLoRA-16", GRAY, "--"),
]
STAGES = (2250, 3750, 4500)


def prepare(source: Path, report: Path) -> None:
    """Extract only the values required by the report plots from saved logs."""
    data = report / "figure_data"
    data.mkdir(parents=True, exist_ok=True)

    task1 = pd.read_csv(source / "task1_training_log.csv")
    assert set(task1.method) == {method for method, *_ in METHODS}
    task1[["method", "update", "sft_loss", "penalty"]].to_csv(
        data / "task1_training_curve.csv", index=False
    )

    task2 = pd.DataFrame(json.loads((source / "task2_training_logs.json").read_text()))
    assert task2["update"].tolist() == list(range(1, 4501))
    task2[["update", "stage", "loss"]].to_csv(
        data / "task2_training_curve.csv", index=False
    )
    development = []
    for path in sorted(source.glob("task2_dev-*.json")):
        row = json.loads(path.read_text())
        ground, natural = row["suites"]["ground_dev"], row["suites"]["natural_dev"]
        development.append(
            {
                "update": row["update"],
                "caption_loss": row["caption_loss"],
                "coco_answer_loss": ground["mean_nll"]["correct"],
                "vqav2_answer_loss": natural["mean_nll"]["correct"],
                "coco_swap_penalty": ground["swap_penalty"],
                "vqav2_swap_penalty": natural["swap_penalty"],
            }
        )
    dev = pd.DataFrame(development).sort_values("update")
    assert dev["update"].tolist() == [0, 500, 1000, 1500, 2000, 2250, 2500,
                                       3000, 3500, 3750, 4000, 4500]
    dev.to_csv(data / "task2_development_curve.csv", index=False)

    examples = json.loads((source / "task3_mathvista_examples.json").read_text())
    question = next(x for x in examples if str(x["sample_id"]) == "425")
    candidate = next(x for x in question["candidates"] if x["rollout_id"] == 0)
    assert len(candidate["c"]) == len(candidate["v"])
    pd.DataFrame(
        {
            "token_index": np.arange(len(candidate["c"])),
            "confidence": candidate["c"],
            "image_attention": candidate["v"],
        }
    ).to_csv(data / "task3_mathvista_425_response_0.csv", index=False)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )


def finish_axis(ax, *, y_zero: bool = False) -> None:
    ax.grid(True, color=GRID, linewidth=0.65, alpha=0.85)
    ax.set_axisbelow(True)
    if y_zero:
        ax.axhline(0, color="#222222", linewidth=1.15, zorder=2)


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.08)
    if path.suffix == ".pdf":
        fig.savefig(path.with_suffix(".png"), dpi=240, bbox_inches="tight",
                    pad_inches=0.08)
    plt.close(fig)


def plot_task1(report: Path) -> None:
    d = pd.read_csv(report / "figure_data" / "task1_training_curve.csv")
    assert len(d) == 5625
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.85),
                             gridspec_kw={"width_ratios": [1.6, 1]}, layout="constrained")
    for method, label, color, style in METHODS:
        rows = d[d.method == method].sort_values("update").set_index("update")
        frame = rows.reindex(range(1, 1251))
        # The missing Full FT interval is a true gap, not interpolated.
        smooth = frame.sft_loss.groupby(frame.sft_loss.isna().cumsum()).transform(
            lambda values: values.rolling(50, min_periods=1).mean()
        )
        axes[0].plot(frame.index, smooth.where(frame.sft_loss.notna()),
                     label=label, color=color, linestyle=style, linewidth=1.65)
    axes[0].axvspan(313, 937, facecolor="#B7C3D1", alpha=0.28, zorder=0)
    axes[0].axvline(625, color="#444444", linestyle=":", linewidth=1.2)
    axes[0].set(xlabel="Update", ylabel="Training loss", xlim=(0, 1250))
    l2sp = d[d.method == "l2sp"].sort_values("update")
    axes[1].plot(l2sp["update"], l2sp.penalty, color=ORANGE, linewidth=1.8)
    axes[1].axvline(625, color="#444444", linestyle=":", linewidth=1.2)
    axes[1].set(xlabel="Update", ylabel="Weighted L2-SP penalty", xlim=(0, 1250))
    for ax in axes:
        finish_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3,
               frameon=False, columnspacing=1.0, handlelength=2.5)
    save(fig, report / "figures" / "task1_training.pdf")


def plot_task2(report: Path) -> None:
    train = pd.read_csv(report / "figure_data" / "task2_training_curve.csv")
    dev = pd.read_csv(report / "figure_data" / "task2_development_curve.csv")
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.5), layout="constrained")
    ax = axes[0, 0]
    for stage, group in train.groupby("stage", sort=True):
        group = group.sort_values("update")
        ax.plot(group["update"], group.loss.rolling(50, min_periods=1).mean(),
                color=BLUE, linewidth=1.5)
    ax.set(title="Training loss", ylabel="Loss")
    axes[0, 1].plot(dev["update"], dev.caption_loss, color=BLUE, marker="o",
                    markersize=3.4, linewidth=1.6)
    axes[0, 1].set(title="Caption loss", ylabel="Loss")
    for ax, suffix in [(axes[1, 0], "answer_loss"),
                       (axes[1, 1], "swap_penalty")]:
        ax.plot(dev["update"], dev[f"coco_{suffix}"], label="COCO", color=BLUE,
                marker="o", markersize=3.4, linewidth=1.6)
        ax.plot(dev["update"], dev[f"vqav2_{suffix}"], label="VQAv2", color=ORANGE,
                marker="s", markersize=3.1, linewidth=1.6)
        ax.set(ylabel="Reference NLL" if suffix == "answer_loss" else "NLL difference")
    axes[1, 0].set_title("Answer loss")
    axes[1, 1].set_title("Swap penalty")
    for ax in axes.flat:
        for update in STAGES:
            ax.axvline(update, color="#777777", linestyle=":", linewidth=0.9)
        ax.set_xlim(-50, 4575)
        ax.set_xlabel("Update")
        finish_axis(ax)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2,
               frameon=False, handlelength=2.6)
    save(fig, report / "figures" / "task2_learning_curves.png")


def summaries(report: Path, dataset: str) -> pd.DataFrame:
    d = pd.read_csv(report / "tables" / f"task3_{dataset}_summary.csv")
    assert set(d.N) == {1, 2, 4, 8, 16, 32}
    return d


def plot_accuracy_cost(report: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.2), layout="constrained")
    for col, (dataset, name, weighted) in enumerate(
        [("math", "MATH", "certainty_rwc"),
         ("mathvista", "MathVista", "visconf_rwc")]
    ):
        d = summaries(report, dataset)
        sc = d[d.method == "sc"].sort_values("N")
        chosen = d[d.method == weighted].sort_values("N")
        first = d[d.method == "first"].iloc[0]
        assert np.allclose(sc.tokens.to_numpy(), chosen.tokens.to_numpy())
        for row, (x, x_label) in enumerate([("N", "Attempts"),
                                             ("tokens", "Generated tokens")]):
            ax = axes[row, col]
            ax.plot(sc[x], 100 * sc.oracle, color="#222222", linestyle=":",
                    linewidth=1.7, label="Oracle")
            ax.axhline(100 * first.correct, color=GRAY, linestyle="--",
                       linewidth=1.4, label="FirstAns")
            ax.plot(sc[x], 100 * sc.correct, color=BLUE, marker="o", markersize=3.5,
                    linewidth=1.8, label="Voting")
            ax.plot(chosen[x], 100 * chosen.correct, color=ORANGE, marker="s",
                    markersize=3.2, linewidth=1.8,
                    label="Certainty vote" if dataset == "math" else "VisConf vote")
            ax.set_xscale("log")
            ax.set_xlabel(x_label)
            ax.set_ylabel("Accuracy / coverage (%)")
            if row == 0:
                ax.set_title(name)
                ax.set_xticks(sc.N, labels=[str(n) for n in sc.N])
            finish_axis(ax)
    legend = [Line2D([0], [0], color="#222222", linestyle=":", linewidth=1.7,
                     label="Oracle"),
              Line2D([0], [0], color=GRAY, linestyle="--", linewidth=1.4,
                     label="FirstAns"),
              Line2D([0], [0], color=BLUE, marker="o", linewidth=1.8,
                     label="Voting"),
              Line2D([0], [0], color=ORANGE, marker="s", linewidth=1.8,
                     label="Weighted vote")]
    fig.legend(handles=legend, loc="outside lower center", ncol=4, frameon=False)
    save(fig, report / "figures" / "task3_accuracy_cost.pdf")


def plot_failures(report: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.8), layout="constrained")
    for ax, (dataset, title) in zip(axes, [("math", "MATH"),
                                           ("mathvista", "MathVista")]):
        sc = summaries(report, dataset)
        sc = sc[sc.method == "sc"].sort_values("N")
        ax.plot(sc.N, sc.sampling_miss, color=BLUE, marker="o", markersize=3.3,
                linewidth=1.8, label="No correct answer available")
        ax.plot(sc.N, sc.selection_miss, color=ORANGE, marker="s", markersize=3.2,
                linewidth=1.8, label="Correct answer available but missed")
        ax.set(title=title, xlabel="Attempts", ylabel="Fraction")
        ax.set_xscale("log")
        ax.set_xticks(sc.N, labels=[str(n) for n in sc.N])
        finish_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2,
               frameon=False, handlelength=2.4)
    save(fig, report / "figures" / "task3_failure_comparison.png")


def plot_signals(report: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 3.0), layout="constrained")
    short = {"certainty": "Cert.", "length": "Length", "logp": "Logp",
             "shortest": "Shortest", "token_fusion": "Fusion",
             "visconf": "VisConf", "vision": "Vision"}
    for ax, (dataset, title) in zip(axes, [("math", "MATH"),
                                           ("mathvista", "MathVista")]):
        d = pd.read_csv(report / "tables" / f"task3_{dataset}_signal_summary.csv")
        ax.bar([short[x] for x in d.score], d.quartile_difference,
               color=BLUE, width=0.68)
        ax.set(title=title, ylabel="Top quarter minus bottom quarter")
        ax.tick_params(axis="x", labelrotation=45)
        finish_axis(ax, y_zero=True)
    save(fig, report / "figures" / "task3_signal_comparison.png")


def plot_fusion(report: Path) -> None:
    d = summaries(report, "mathvista")
    fig, ax = plt.subplots(figsize=(6.0, 3.0), layout="constrained")
    for method, label, color, style, marker in [
        ("visconf_max", "Averages / select", BLUE, "-", "o"),
        ("visconf_rwc", "Averages / vote", BLUE, "--", "s"),
        ("token_fusion_max", "Tokenwise / select", ORANGE, "-", "o"),
        ("token_fusion_rwc", "Tokenwise / vote", ORANGE, "--", "s"),
    ]:
        rows = d[d.method == method].sort_values("N")
        ax.plot(rows.N, rows.correct, label=label, color=color, linestyle=style,
                marker=marker, markersize=3.6, linewidth=1.8)
    ax.set(xlabel="Attempts", ylabel="Accuracy (fraction)", xticks=[1, 2, 4, 8, 16, 32])
    finish_axis(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center",
               ncol=2, frameon=False, handlelength=2.5)
    save(fig, report / "figures" / "task3_mathvista_fusion_ablation.png")


def plot_token_trace(report: Path) -> None:
    d = pd.read_csv(report / "figure_data" / "task3_mathvista_425_response_0.csv")
    assert d.token_index.tolist() == list(range(len(d))) and len(d) == 259
    fig, ax = plt.subplots(figsize=(6.0, 2.85), layout="constrained")
    ax.plot(d.token_index, d.confidence, color=BLUE, linewidth=1.45,
            label="Confidence")
    ax.plot(d.token_index, d.image_attention, color=ORANGE, linewidth=1.6,
            label="Image attention")
    ax.set(xlabel="Generated token", ylabel="Score (0--1)", ylim=(-0.04, 1.04),
           title="MathVista question 425, response 0")
    finish_axis(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center",
               ncol=2, frameon=False)
    save(fig, report / "figures" / "task3_mathvista_token_trace_425_0.png")


def render(report: Path) -> None:
    (report / "figures").mkdir(parents=True, exist_ok=True)
    setup_style()
    plot_task1(report)
    plot_task2(report)
    plot_accuracy_cost(report)
    plot_failures(report)
    plot_signals(report)
    plot_fusion(report)
    plot_token_trace(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path,
                        default=Path(__file__).parent / "evidence")
    parser.add_argument("--prepare-from", type=Path,
                        help="Directory with downloaded raw source logs and examples")
    args = parser.parse_args()
    if args.prepare_from:
        prepare(args.prepare_from, args.report)
    render(args.report)


if __name__ == "__main__":
    main()
