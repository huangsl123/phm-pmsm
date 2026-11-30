#!/usr/bin/env python3
"""Create compact, data-locked Fig. 1 evaluation-panel candidates."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

RUN = ROOT / "result_upgrade" / "crossvit_locked_final_20260828"
OUT = (
    ROOT
    / "PHM_会议论文_中英文与图"
    / "revision_20260830_v18_language_consistency"
    / "figures"
)

COLORS = {
    "navy": "#173B57",
    "blue": "#2D78A6",
    "orange": "#E68A3F",
    "grid": "#D9E2E8",
    "text": "#172B3A",
}


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.labelsize": 12,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 10.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_all(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=100, facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", facecolor="white")
    plt.close(fig)


def metric_option() -> None:
    with (RUN / "aggregated_results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    labels = ["1.0→3.0 kW", "1.0→1.5 kW", "1.5→3.0 kW"]
    bs = np.array([float(row["balance_score_mean"]) for row in rows])
    bs_sd = np.array([float(row["balance_score_sd"]) for row in rows])
    wda = np.array([float(row["worst_domain_accuracy_mean"]) for row in rows])
    wda_sd = np.array([float(row["worst_domain_accuracy_sd"]) for row in rows])
    y = np.arange(len(rows))[::-1]

    fig, ax = plt.subplots(figsize=(2.2, 2.45), dpi=100)
    fig.subplots_adjust(left=0.40, right=0.97, bottom=0.24, top=0.79)
    ax.errorbar(
        bs,
        y + 0.11,
        xerr=bs_sd,
        fmt="o",
        ms=5.2,
        color=COLORS["blue"],
        ecolor=COLORS["blue"],
        elinewidth=1.2,
        capsize=2.5,
        label="BS",
        zorder=3,
    )
    ax.errorbar(
        wda,
        y - 0.11,
        xerr=wda_sd,
        fmt="s",
        ms=5.0,
        color=COLORS["orange"],
        ecolor=COLORS["orange"],
        elinewidth=1.2,
        capsize=2.5,
        label="WDA",
        zorder=3,
    )
    ax.set_yticks(y, labels)
    ax.set_xlim(77.5, 92.5)
    ax.set_xticks([80, 85, 90])
    ax.set_xlabel("Score (%)", labelpad=3)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", colors=COLORS["text"])
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=0.9,
        borderaxespad=0,
    )
    save_all(fig, "fig1_eval_option_A_bs_wda_220px")


def metric_option_large() -> None:
    with (RUN / "aggregated_results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    labels = ["1.0→3.0 kW", "1.0→1.5 kW", "1.5→3.0 kW"]
    bs = np.array([float(row["balance_score_mean"]) for row in rows])
    bs_sd = np.array([float(row["balance_score_sd"]) for row in rows])
    wda = np.array([float(row["worst_domain_accuracy_mean"]) for row in rows])
    wda_sd = np.array([float(row["worst_domain_accuracy_sd"]) for row in rows])
    y = np.arange(len(rows))[::-1]

    fig, ax = plt.subplots(figsize=(10.5, 7.0), dpi=100)
    fig.subplots_adjust(left=0.24, right=0.96, bottom=0.20, top=0.82)
    ax.errorbar(
        bs, y + 0.13, xerr=bs_sd, fmt="o", ms=12, color=COLORS["blue"],
        ecolor=COLORS["blue"], elinewidth=3.0, capsize=7, capthick=2.4,
        label="BS", zorder=3,
    )
    ax.errorbar(
        wda, y - 0.13, xerr=wda_sd, fmt="s", ms=11, color=COLORS["orange"],
        ecolor=COLORS["orange"], elinewidth=3.0, capsize=7, capthick=2.4,
        label="WDA", zorder=3,
    )
    ax.set_yticks(y, labels, fontsize=24)
    ax.set_xlim(77.5, 92.5)
    ax.set_xticks([80, 85, 90])
    ax.tick_params(axis="x", labelsize=23, width=1.6, length=7)
    ax.tick_params(axis="y", length=0, pad=12)
    ax.set_xlabel("Score (%)", fontsize=32, labelpad=12)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=1.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_linewidth(1.7)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False,
        fontsize=25, markerscale=1.2, handletextpad=0.5, columnspacing=1.4,
        borderaxespad=0,
    )
    save_all(fig, "fig1_eval_option_A_bs_wda_large")


def pooled_class_confusion() -> tuple[np.ndarray, np.ndarray]:
    """Return exact pooled counts from the locked GPU evaluation records.

    The final run saved the two per-seed test matrices as PNG records but did
    not serialize their integer cells. Each row contains exactly 103 target
    samples. These integer cells transcribe those archived GPU matrices and
    are validated below against both their row totals and logged accuracies.
    This avoids the one-sample CPU/bfloat16 prediction difference.
    """
    seed42 = np.zeros((15, 15), dtype=np.int64)
    seed42[0, 0] = 103
    seed42[1, [1, 2, 4]] = [83, 4, 16]
    seed42[2, [1, 2, 4]] = [7, 93, 3]
    seed42[3, [3, 5]] = [80, 23]
    seed42[4, [3, 4]] = [19, 84]
    seed42[5, [5, 6]] = [55, 48]
    seed42[6, 6] = 103
    seed42[7, [1, 2, 7]] = [29, 5, 69]
    seed42[8, [8, 11]] = [99, 4]
    seed42[9, 9] = 103
    seed42[10, [10, 14]] = [92, 11]
    seed42[11, 11] = 103
    seed42[12, 12] = 103
    seed42[13, [11, 13]] = [3, 100]
    seed42[14, 14] = 103

    seed123 = np.zeros((15, 15), dtype=np.int64)
    seed123[0, 0] = 103
    seed123[1, [1, 2, 4, 7]] = [90, 3, 9, 1]
    seed123[2, [1, 2]] = [5, 98]
    seed123[3, [3, 4, 5]] = [89, 8, 6]
    seed123[4, [3, 4]] = [7, 96]
    seed123[5, [5, 6]] = [65, 38]
    seed123[6, [5, 6]] = [1, 102]
    seed123[7, [1, 7]] = [1, 102]
    seed123[8, [8, 11]] = [101, 2]
    seed123[9, [8, 9, 10, 14]] = [16, 52, 8, 27]
    seed123[10, [10, 14]] = [101, 2]
    seed123[11, [11, 13]] = [87, 16]
    seed123[12, 12] = 103
    seed123[13, [11, 13]] = [4, 99]
    seed123[14, 14] = 103

    if not np.all(seed42.sum(axis=1) == 103) or not np.all(seed123.sum(axis=1) == 103):
        raise ValueError("locked confusion transcription has an invalid row total")
    with (RUN / "all_runs.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    logged = {
        int(row["seed"]): float(row["target_accuracy"])
        for row in rows
        if row["direction"] == "1.0kW_to_3.0kW" and row["method"] == "distill"
    }
    for seed, counts in ((42, seed42), (123, seed123)):
        reconstructed = 100.0 * np.trace(counts) / counts.sum()
        if not np.isclose(reconstructed, logged[seed], atol=1e-12):
            raise ValueError(f"seed {seed} matrix does not reproduce the locked target accuracy")
    counts = seed42 + seed123
    matrix = 100.0 * counts / counts.sum(axis=1, keepdims=True)
    return matrix, counts


def confusion_option(class_matrix: np.ndarray) -> None:
    # H, IC-high (6/5/4), IC-low (3/2/1/0.5), IT-high, IT-low.
    class_to_group = np.array([0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4])
    matrix = np.zeros((5, 5), dtype=np.float64)
    group_sizes = np.bincount(class_to_group)
    for true_class in range(15):
        for pred_class in range(15):
            matrix[class_to_group[true_class], class_to_group[pred_class]] += class_matrix[
                true_class, pred_class
            ] / group_sizes[class_to_group[true_class]]
    labels = ["H", "IC-H", "IC-L", "IT-H", "IT-L"]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "fig1_eval_option_B_group_confusion_220px.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["true/predicted", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *[f"{value:.6f}" for value in row]])
    cmap = LinearSegmentedColormap.from_list(
        "paper_blue", ["#F6FAFC", "#C8E0EC", "#66A9C9", "#174F73"]
    )

    fig, ax = plt.subplots(figsize=(2.2, 2.55), dpi=100)
    fig.subplots_adjust(left=0.25, right=0.91, bottom=0.20, top=0.91)
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100, aspect="equal")
    ax.set_xticks(range(5), labels, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(5), labels)
    ax.set_xlabel("Predicted", labelpad=2)
    ax.set_ylabel("True", labelpad=2)
    ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", length=0, pad=2)
    for row in range(5):
        for col in range(5):
            value = matrix[row, col]
            text = f"{value:.0f}" if value >= 0.5 else ""
            ax.text(
                col,
                row,
                text,
                ha="center",
                va="center",
                fontsize=9.5,
                color="white" if value >= 55 else COLORS["text"],
            )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.055, pad=0.035, ticks=[0, 50, 100])
    colorbar.ax.tick_params(labelsize=9, length=2, pad=1)
    colorbar.set_label("%", fontsize=11, labelpad=-2)
    colorbar.outline.set_linewidth(0.6)
    save_all(fig, "fig1_eval_option_B_group_confusion_220px")


def full_confusion_option(matrix: np.ndarray, counts: np.ndarray) -> None:
    labels = ["H"] + [f"IC-{value}" for value in (6, 5, 4, 3, 2, 1, 0.5)] + [
        f"IT-{value}" for value in (6, 5, 4, 3, 2, 1, 0.5)
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "fig1_eval_option_C_full_15class_confusion.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["true/predicted", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *[f"{value:.6f}" for value in row]])
    with (OUT / "fig1_eval_option_C_full_15class_confusion_counts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["true/predicted", *labels])
        for label, row in zip(labels, counts):
            writer.writerow([label, *row.tolist()])

    cmap = LinearSegmentedColormap.from_list(
        "paper_blue_full", ["#F7FAFC", "#D9E9F0", "#8FC3D8", "#347FA6", "#123F5B"]
    )
    fig, ax = plt.subplots(figsize=(15.0, 13.5), dpi=100)
    fig.subplots_adjust(left=0.11, right=0.91, bottom=0.15, top=0.97)
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100, aspect="equal")
    ax.set_xticks(range(15), labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(15), labels)
    ax.set_xlabel("Predicted class", fontsize=14, labelpad=10)
    ax.set_ylabel("True class", fontsize=14, labelpad=10)
    ax.tick_params(axis="both", which="major", labelsize=12, length=0, pad=6)
    ax.set_xticks(np.arange(-0.5, 15, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 15, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    for row in range(15):
        for col in range(15):
            value = matrix[row, col]
            ax.text(
                col,
                row,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=12,
                color="white" if value >= 52 else COLORS["text"],
            )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.025, ticks=[0, 20, 40, 60, 80, 100])
    colorbar.ax.tick_params(labelsize=12, length=3, pad=4)
    colorbar.set_label("Row-normalized (%)", fontsize=13, labelpad=10)
    colorbar.outline.set_linewidth(0.7)
    save_all(fig, "fig1_eval_option_C_full_15class_confusion")


def full_confusion_large_variant(
    matrix: np.ndarray,
    stem: str,
    figsize: tuple[float, float],
    tick_size: float,
    axis_size: float,
    cell_size: float,
) -> None:
    labels = ["H"] + [f"IC-{value}" for value in (6, 5, 4, 3, 2, 1, 0.5)] + [
        f"IT-{value}" for value in (6, 5, 4, 3, 2, 1, 0.5)
    ]
    cmap = LinearSegmentedColormap.from_list(
        f"paper_blue_{stem}", ["#F7FAFC", "#D9E9F0", "#8FC3D8", "#347FA6", "#123F5B"]
    )
    fig, ax = plt.subplots(figsize=figsize, dpi=100)
    fig.subplots_adjust(left=0.13, right=0.90, bottom=0.19, top=0.97)
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=100, aspect="equal")
    ax.set_xticks(range(15), labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(15), labels)
    ax.set_xlabel("Predicted class", fontsize=axis_size, labelpad=24)
    ax.set_ylabel("True class", fontsize=axis_size, labelpad=28)
    ax.tick_params(axis="both", which="major", labelsize=tick_size, length=0, pad=10)
    ax.set_xticks(np.arange(-0.5, 15, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 15, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    for row in range(15):
        for col in range(15):
            value = matrix[row, col]
            ax.text(
                col, row, f"{value:.1f}", ha="center", va="center",
                fontsize=cell_size,
                color="white" if value >= 52 else COLORS["text"],
            )
    colorbar = fig.colorbar(
        image, ax=ax, fraction=0.035, pad=0.03, ticks=[0, 20, 40, 60, 80, 100]
    )
    colorbar.ax.tick_params(labelsize=tick_size, length=5, width=1.2, pad=7)
    colorbar.set_label("Row-normalized (%)", fontsize=max(30, axis_size * 0.75), labelpad=18)
    colorbar.outline.set_linewidth(1.0)
    save_all(fig, stem)


def main() -> None:
    configure()
    metric_option()
    metric_option_large()
    class_matrix, class_counts = pooled_class_confusion()
    confusion_option(class_matrix)
    full_confusion_option(class_matrix, class_counts)
    full_confusion_large_variant(
        class_matrix, "fig1_eval_option_C1_15class_large", (18.0, 16.5), 18, 42, 14
    )
    full_confusion_large_variant(
        class_matrix, "fig1_eval_option_C2_15class_xlarge", (22.0, 19.5), 22, 48, 16
    )
    full_confusion_large_variant(
        class_matrix, "fig1_eval_option_C3_15class_max", (26.0, 22.5), 26, 54, 18
    )


if __name__ == "__main__":
    main()
