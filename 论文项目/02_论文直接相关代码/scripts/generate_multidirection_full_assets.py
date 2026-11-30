#!/usr/bin/env python3
"""Generate publication assets for the full multi-direction ablation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "result_upgrade" / "paper_revision_multidirection_full_20260827"
METHODS = (
    "source_only", "fine_tune", "freeze_input", "dann", "mmd", "pseudo",
    "lwf", "distill", "ewc", "replay",
)
LABELS = ("Source only", "Fine-tune", "Freeze", "DANN", "MMD", "Pseudo", "LwF", "Distill", "EWC", "Replay")


def main() -> None:
    with (RUN / "summary.json").open() as stream:
        summary = json.load(stream)

    with (RUN / "aggregated_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "direction", "method", "source_mean", "source_sample_std", "target_mean",
            "target_sample_std", "balance_score_mean", "balance_score_sample_std",
            "worst_domain_accuracy_mean", "worst_domain_accuracy_sample_std",
        ])
        for direction, content in summary["directions"].items():
            for method in METHODS:
                item = content["aggregated"][method]
                writer.writerow([
                    direction, method,
                    item["source_accuracy_mean"], item["source_accuracy_sample_std"],
                    item["target_accuracy_mean"], item["target_accuracy_sample_std"],
                    item["balance_score_mean"], item["balance_score_sample_std"],
                    item["worst_domain_accuracy_mean"], item["worst_domain_accuracy_sample_std"],
                ])

    directions = list(summary["directions"])
    titles = ["1.0 to 1.5 kW", "1.5 to 3.0 kW"]
    fig, axes = plt.subplots(2, 1, figsize=(14.5, 8.8), sharex=True)
    x = np.arange(len(METHODS))
    width = 0.36
    for axis, direction, title in zip(axes, directions, titles):
        aggregated = summary["directions"][direction]["aggregated"]
        bs = np.asarray([aggregated[m]["balance_score_mean"] for m in METHODS])
        bs_sd = np.asarray([aggregated[m]["balance_score_sample_std"] for m in METHODS])
        wda = np.asarray([aggregated[m]["worst_domain_accuracy_mean"] for m in METHODS])
        wda_sd = np.asarray([aggregated[m]["worst_domain_accuracy_sample_std"] for m in METHODS])
        axis.bar(x - width / 2, bs, width, yerr=bs_sd, capsize=3, color="#3b82b8", label="Balance Score")
        axis.bar(x + width / 2, wda, width, yerr=wda_sd, capsize=3, color="#e58b42", label="Worst-domain Accuracy")
        axis.axhline(100 / 15, color="#666666", linestyle=":", linewidth=1.2, label="15-class chance")
        axis.set_ylim(0, 105)
        axis.set_ylabel("Score (%)")
        axis.set_title(title, fontsize=13, fontweight="bold")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(ncol=3, loc="upper left", fontsize=9)
    axes[-1].set_xticks(x, LABELS, rotation=22, ha="right")
    fig.suptitle("Full Multi-Method Ablation in Additional Transfer Directions", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    output = RUN / "visualizations" / "publication_multidirection_full_metrics"
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
