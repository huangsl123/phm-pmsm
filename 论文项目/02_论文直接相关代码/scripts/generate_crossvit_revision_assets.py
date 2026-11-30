#!/usr/bin/env python3
"""Generate publication figures and auditable tables for corrected CrossViT runs."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from models.crossvit_corrected import CorrectedCrossViT
from paper_revision_crossvit_full import SHORT_NAMES, evaluate, load_power

FULL = ROOT / "result_upgrade/paper_revision_crossvit_full_tokenresidual_20260827"
SEMI = ROOT / "result_upgrade/paper_revision_crossvit_semisupervised_20260827"
REV = ROOT / "PHM_会议论文_中英文与图/revision_20260827_v6_crossvit_corrected"
FIG = REV / "figures"
RES = REV / "results"


def rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def f(row, key):
    return float(row[key])


def save(fig, stem):
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(FIG / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    full = rows(FULL / "aggregated_results.csv")
    semi = rows(SEMI / "aggregated_results.csv")
    methods = ["source_only", "fine_tune", "freeze_input", "dann", "mmd",
               "pseudo", "lwf", "distill", "ewc", "replay"]
    labels = ["Source only", "Fine-tune", "Freeze", "DANN", "MMD", "Pseudo",
              "LwF", "Distill", "EWC", "Replay"]
    primary = {r["method"]: r for r in full if r["direction"] == "1.0kW_to_3.0kW"}
    x = np.arange(len(methods)); width = .36
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for offset, key, name, color in ((-width/2, "source_accuracy", "Source", "#3568a8"),
                                      (width/2, "target_accuracy", "Target", "#e1812c")):
        vals = [f(primary[m], key + "_mean") for m in methods]
        errs = [f(primary[m], key + "_sd") for m in methods]
        ax.bar(x + offset, vals, width, yerr=errs, label=name, color=color, capsize=2)
    ax.axhline(100/15, color="gray", ls="--", lw=1, label="Chance (6.67%)")
    ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(0, 100)
    ax.set_xticks(x, labels, rotation=25, ha="right"); ax.grid(axis="y", alpha=.25); ax.legend(ncol=3)
    save(fig, "fig_crossvit_primary_ablation")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    directions = ["1.0kW_to_3.0kW", "1.0kW_to_1.5kW", "1.5kW_to_3.0kW"]
    titles = ["1.0→3.0 kW", "1.0→1.5 kW", "1.5→3.0 kW"]
    for ax, direction, title in zip(axes, directions, titles):
        selected = {r["method"]: r for r in full if r["direction"] == direction}
        for offset, key, name, color in ((-width/2, "balance_score", "Balance Score", "#4c956c"),
                                          (width/2, "worst_domain_accuracy", "WDA", "#b56576")):
            vals = [f(selected[m], key + "_mean") for m in methods]
            errs = [f(selected[m], key + "_sd") for m in methods]
            ax.bar(x + offset, vals, width, yerr=errs, label=name, color=color, capsize=1.5)
        ax.set_title(title); ax.set_xticks(x, labels, rotation=55, ha="right"); ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Score (%)"); axes[0].set_ylim(0, 100); axes[2].legend(fontsize=8)
    save(fig, "fig_crossvit_all_directions")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for method, label, marker, color in (("labeled_only", "Labeled only", "o", "#3568a8"),
                                          ("fixmatch", "FixMatch", "s", "#e1812c")):
        selected = [r for r in semi if r["method"] == method]
        fr = [100*f(r, "fraction") for r in selected]
        for ax, metric, title in zip(axes, ("balance_score", "worst_domain_accuracy"),
                                     ("Balance Score", "Worst-domain Accuracy")):
            ax.errorbar(fr, [f(r, metric + "_mean") for r in selected],
                        yerr=[f(r, metric + "_sd") for r in selected], marker=marker,
                        lw=1.8, capsize=3, label=label, color=color)
            ax.set_title(title); ax.set_xlabel("Exposed target labels (%)"); ax.grid(alpha=.25)
    axes[0].set_ylabel("Score (%)"); axes[0].set_ylim(35, 85); axes[1].legend()
    save(fig, "fig_crossvit_semisupervised")

    # Re-evaluate the two fixed distillation checkpoints and pool predictions.
    source = load_power(FULL, "1.0kW", 256); target = load_power(FULL, "3.0kW", 256)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=.05)
    pooled = {"source": ([], []), "target": ([], [])}
    for seed in (42, 123):
        check = torch.load(FULL / "models" / f"1.0kW_to_3.0kW_distill_seed{seed}.pth",
                           map_location="cpu", weights_only=False)
        model = CorrectedCrossViT(**check["model_config"]).to(device)
        model.load_state_dict(check["model_state"])
        for domain, data in (("source", source), ("target", target)):
            result = evaluate(model, data, "test", device, criterion)
            pooled[domain][0].extend(result["labels"]); pooled[domain][1].extend(result["predictions"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    for ax, domain, title in zip(axes, ("source", "target"), ("Source: 1.0 kW", "Target: 3.0 kW")):
        cm = confusion_matrix(*pooled[domain], labels=range(15), normalize="true") * 100
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(15):
            for j in range(15):
                if cm[i, j] >= 8:
                    ax.text(j, i, f"{cm[i,j]:.0f}", ha="center", va="center",
                            fontsize=5.8, color="white" if cm[i,j] > 52 else "black")
        ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_xticks(range(15), SHORT_NAMES, rotation=55, ha="right", fontsize=7)
        ax.set_yticks(range(15), SHORT_NAMES, fontsize=7)
    # Reserve a dedicated right margin for the shared colorbar.  Letting
    # Matplotlib infer its position from both axes can place the label over
    # the target confusion matrix after tight-layout/bbox cropping.
    fig.subplots_adjust(left=.065, right=.89, bottom=.16, top=.91, wspace=.24)
    cbar_ax = fig.add_axes([.915, .205, .016, .61])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Row-normalized (%)", labelpad=8)
    save(fig, "fig_crossvit_distill_confusion")

    # Copy machine-readable summaries with unambiguous names.
    mapping = {
        FULL / "aggregated_results.csv": RES / "crossvit_full_aggregated_results.csv",
        FULL / "all_runs.csv": RES / "crossvit_full_all_runs.csv",
        FULL / "protocol.json": RES / "crossvit_full_protocol.json",
        FULL / "summary.json": RES / "crossvit_full_summary.json",
        SEMI / "aggregated_results.csv": RES / "crossvit_semi_aggregated_results.csv",
        SEMI / "all_runs.csv": RES / "crossvit_semi_all_runs.csv",
        SEMI / "summary.json": RES / "crossvit_semi_summary.json",
    }
    for source_path, target_path in mapping.items(): shutil.copy2(source_path, target_path)
    inventory = []
    for group, base in (("full", FULL), ("semi", SEMI)):
        for model_path in sorted((base / "models").glob("*.pth")):
            inventory.append({"group": group, "file": model_path.name,
                              "bytes": model_path.stat().st_size,
                              "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                              "absolute_path": str(model_path)})
    for model_path in sorted((FULL / "source_models").glob("*.pth")):
        inventory.append({"group": "source_teacher", "file": model_path.name,
                          "bytes": model_path.stat().st_size,
                          "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                          "absolute_path": str(model_path)})
    with (RES / "crossvit_model_inventory.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(inventory[0]))
        writer.writeheader(); writer.writerows(inventory)
    print(f"ASSETS_OK figures=4x(pdf+png) pooled_models=2 summaries=7 inventory={len(inventory)}")


if __name__ == "__main__":
    main()
