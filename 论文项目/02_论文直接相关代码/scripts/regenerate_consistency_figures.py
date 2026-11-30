#!/usr/bin/env python3
"""Regenerate result figures with terminology and direction labels used in the revised paper."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np


ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "result_upgrade").is_dir() and (parent / "datasets").is_dir()
)
OUT = (
    ROOT
    / "00_论文项目_整理版_20260831"
    / "01_最终论文"
    / "英文论文_v18_最终修订"
    / "figures"
)
FULL = ROOT / "result_upgrade" / "paper_revision_crossvit_full_tokenresidual_20260827" / "aggregated_results.csv"
SEMI = ROOT / "result_upgrade" / "paper_revision_crossvit_semisupervised_20260827" / "aggregated_results.csv"
FINAL = ROOT / "result_upgrade" / "crossvit_locked_final_20260828" / "aggregated_results.csv"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(row: dict[str, str], key: str) -> float:
    return float(row[key])


def save(fig: plt.Figure, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    full = read_rows(FULL)
    semi = read_rows(SEMI)
    final = read_rows(FINAL)

    methods = [
        "source_only",
        "fine_tune",
        "freeze_input",
        "dann",
        "mmd",
        "pseudo",
        "lwf",
        "distill",
        "ewc",
        "replay",
    ]
    labels = [
        "Source-only",
        "Fine-tune",
        "Freeze",
        "DANN",
        "MMD",
        "Pseudo-label",
        "LwF",
        "Distill",
        "EWC",
        "Replay",
    ]
    direction_ids = ["1.0kW_to_3.0kW", "1.0kW_to_1.5kW", "1.5kW_to_3.0kW"]
    direction_labels = ["1.0→3.0 kW", "1.0→1.5 kW", "1.5→3.0 kW"]
    x = np.arange(len(methods))
    width = 0.36

    primary = {row["method"]: row for row in full if row["direction"] == direction_ids[0]}
    fig, ax = plt.subplots(figsize=(12, 4.8))
    series = (
        (-width / 2, "source_accuracy", "Source domain", "#3568a8"),
        (width / 2, "target_accuracy", "Target domain", "#e1812c"),
    )
    for offset, key, name, color in series:
        values = [number(primary[method], f"{key}_mean") for method in methods]
        errors = [number(primary[method], f"{key}_sd") for method in methods]
        ax.bar(x + offset, values, width, yerr=errors, label=name, color=color, capsize=2)
    ax.axhline(100 / 15, color="gray", linestyle="--", linewidth=1, label="Chance (6.67%)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3)
    save(fig, "fig_crossvit_primary_ablation")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, direction_id, direction_label in zip(axes, direction_ids, direction_labels):
        selected = {row["method"]: row for row in full if row["direction"] == direction_id}
        metric_series = (
            (-width / 2, "balance_score", "Balance Score (BS)", "#4c956c"),
            (width / 2, "worst_domain_accuracy", "Worst-Domain Accuracy (WDA)", "#b56576"),
        )
        for offset, key, name, color in metric_series:
            values = [number(selected[method], f"{key}_mean") for method in methods]
            errors = [number(selected[method], f"{key}_sd") for method in methods]
            ax.bar(x + offset, values, width, yerr=errors, label=name, color=color, capsize=1.5)
        ax.set_title(direction_label)
        ax.set_xticks(x, labels, rotation=55, ha="right")
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_ylim(0, 100)
    axes[2].legend(fontsize=8)
    save(fig, "fig_crossvit_all_directions")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for method, label, marker, color in (
        ("labeled_only", "Labeled only", "o", "#3568a8"),
        ("fixmatch", "FixMatch", "s", "#e1812c"),
    ):
        selected = [row for row in semi if row["method"] == method]
        fractions = [100 * number(row, "fraction") for row in selected]
        for ax, metric, title in zip(
            axes,
            ("balance_score", "worst_domain_accuracy"),
            ("Balance Score (BS)", "Worst-Domain Accuracy (WDA)"),
        ):
            ax.errorbar(
                fractions,
                [number(row, f"{metric}_mean") for row in selected],
                yerr=[number(row, f"{metric}_sd") for row in selected],
                marker=marker,
                linewidth=1.8,
                capsize=3,
                label=label,
                color=color,
            )
            ax.set_title(title)
            ax.set_xlabel("Available target training labels (%)")
            ax.grid(alpha=0.25)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_ylim(35, 85)
    axes[1].legend()
    save(fig, "fig_crossvit_semisupervised")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    final_x = np.arange(3)
    final_width = 0.36
    for offset, key, name, color in series:
        values = [number(row, f"{key}_mean") for row in final]
        errors = [number(row, f"{key}_sd") for row in final]
        ax.bar(final_x + offset, values, final_width, yerr=errors, capsize=4, label=name, color=color)
        for xpos, value, error in zip(final_x + offset, values, errors):
            ax.text(
                xpos,
                value + error + 0.6,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.axhline(80, color="#b22222", linestyle="--", linewidth=1.3, label="80% threshold")
    ax.set_ylim(70, 100)
    ax.set_ylabel("Final test accuracy (%)")
    ax.set_xticks(final_x, direction_labels)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3)
    save(fig, "crossvit_tuned_final_dual_domain")

    print("Updated four figures in", OUT)


if __name__ == "__main__":
    main()
