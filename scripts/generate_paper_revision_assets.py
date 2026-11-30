#!/usr/bin/env python3
"""Generate readable, evidence-backed figures for the 2026 paper revision."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "PHM_会议论文_中英文与图" / "revision_20260827" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def workflow() -> None:
    fig, ax = plt.subplots(figsize=(15.5, 4.5))
    ax.set_xlim(0, 15.5); ax.set_ylim(0, 4.5); ax.axis("off")
    boxes = [
        (0.25, "Original TDMS\nthree-phase\ncurrent"),
        (3.30, "Record-wise\n70/20/10 split\nbefore windowing"),
        (6.35, "Dimensionless\ncurrent features\n(time + frequency)"),
        (9.40, "Shared classifier\nsource-domain\npre-training"),
        (12.45, "Target adaptation\nwith explicit\nretention loss"),
    ]
    colors = ["#DCEAF7", "#E6F2E6", "#FFF0D6", "#E8E2F4", "#F9DFDF"]
    for (x, label), color in zip(boxes, colors):
        patch = FancyBboxPatch((x, 1.25), 2.55, 1.65, boxstyle="round,pad=0.08",
                               linewidth=1.8, edgecolor="#333333", facecolor=color)
        ax.add_patch(patch)
        ax.text(x + 1.275, 2.075, label, ha="center", va="center", fontsize=11.5, weight="bold")
    for index in range(len(boxes) - 1):
        x1 = boxes[index][0] + 2.60; x2 = boxes[index + 1][0] - 0.05
        ax.add_patch(FancyArrowPatch((x1, 2.075), (x2, 2.075), arrowstyle="-|>",
                                     mutation_scale=18, linewidth=1.8, color="#333333"))
    ax.text(12.5, 0.55, "Validation: maximize min(source, target)\nTest: one evaluation after locking",
            ha="center", va="center", fontsize=11.5, color="#7A1F1F")
    ax.text(7.75, 3.90, "Leakage-resistant anti-forgetting transfer workflow",
            ha="center", va="center", fontsize=16, weight="bold")
    save(fig, "fig_revision_workflow")


def load_ablation() -> list[dict]:
    v6 = json.load(open(ROOT / "result_upgrade/exp3_v6_unsupervised_20260817_180019/summary.json"))
    v7 = json.load(open(ROOT / "result_upgrade/exp3_v7_supervised_20260817_181816/summary.json"))
    baselines = json.load(open(ROOT / "result_upgrade/paper_revision_baselines_20260827/summary.json"))
    rows = []
    for method, label in (("fine_tune", "Fine-tune"), ("freeze_input", "Freeze")):
        item = baselines[method]
        rows.append({"label": label, "source": item["source_mean"], "source_std": item["source_sample_std"],
                     "target": item["target_mean"], "target_std": item["target_sample_std"]})
    for method, label in (("dann", "DANN"), ("mmd", "MMD"), ("pseudo", "Pseudo")):
        selected = [row for row in v6["prelocked_tests"] if row["method"] == method]
        source = np.asarray([row["results"]["source"]["accuracy"] for row in selected])
        target = np.asarray([row["results"]["target"]["accuracy"] for row in selected])
        rows.append({"label": label, "source": source.mean(), "source_std": source.std(ddof=1),
                     "target": target.mean(), "target_std": target.std(ddof=1)})
    for method, label in (("lwf", "LwF"), ("distill", "Distill"), ("ewc", "EWC"), ("replay", "Replay")):
        selected = [row for row in v7["tests"] if row["method"] == method]
        source = np.asarray([row["source_accuracy"] for row in selected])
        target = np.asarray([row["target_accuracy"] for row in selected])
        rows.append({"label": label, "source": source.mean(), "source_std": source.std(ddof=1),
                     "target": target.mean(), "target_std": target.std(ddof=1)})
    return rows


def ablation_bars() -> None:
    rows = load_ablation(); x = np.arange(len(rows)); width = 0.38
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.bar(x - width / 2, [r["source"] for r in rows], width,
           yerr=[r["source_std"] for r in rows], capsize=3, label="Source test", color="#4C78A8")
    ax.bar(x + width / 2, [r["target"] for r in rows], width,
           yerr=[r["target_std"] for r in rows], capsize=3, label="Target test", color="#F58518")
    ax.axhline(100 / 15, color="#555555", linestyle="--", linewidth=1.4, label="Chance (15 classes)")
    ax.set_xticks(x, [r["label"] for r in rows], rotation=25, ha="right", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=13); ax.set_ylim(0, 100)
    ax.tick_params(axis="y", labelsize=11); ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=11, loc="upper center")
    ax.set_title("Primary 1.0 kW to 3.0 kW ablation (mean and sample SD, two seeds)", fontsize=15)
    fig.tight_layout(); save(fig, "fig_revision_ablation")


def multidirection_bars() -> None:
    data = json.load(open(ROOT / "result_upgrade/paper_revision_multidirection_20260827/summary.json"))
    labels = ["1.0→1.5", "1.5→3.0"]
    directions = [data["directions"]["1.0kW_to_1.5kW"], data["directions"]["1.5kW_to_3.0kW"]]
    x = np.arange(2); width = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.bar(x - width, [d["source_only"]["target_mean"] for d in directions], width,
           yerr=[d["source_only"]["target_sample_std"] for d in directions], capsize=4,
           label="Source-only on target", color="#BAB0AC")
    ax.bar(x, [d["replay"]["source_mean"] for d in directions], width,
           yerr=[d["replay"]["source_sample_std"] for d in directions], capsize=4,
           label="Replay: source", color="#4C78A8")
    ax.bar(x + width, [d["replay"]["target_mean"] for d in directions], width,
           yerr=[d["replay"]["target_sample_std"] for d in directions], capsize=4,
           label="Replay: target", color="#F58518")
    ax.set_xticks(x, labels, fontsize=13); ax.set_ylim(0, 100)
    ax.set_ylabel("Test accuracy (%)", fontsize=13); ax.tick_params(axis="y", labelsize=11)
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=11, ncol=3, loc="upper center")
    ax.set_title("Locked replay configuration in additional capacity directions", fontsize=15)
    fig.tight_layout(); save(fig, "fig_revision_multidirection")


def pooled_confusion() -> None:
    data = json.load(open(ROOT / "result_upgrade/exp3_v7_supervised_20260817_181816/summary.json"))
    rows = [row for row in data["tests"] if row["method"] == "replay"]
    short = ["H"] + [f"IC-{v}" for v in (6, 5, 4, 3, 2, 1, .5)] + [f"IT-{v}" for v in (6, 5, 4, 3, 2, 1, .5)]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.7))
    for ax, domain in zip(axes, ("source", "target")):
        labels = sum((row["results"][domain]["labels"] for row in rows), [])
        predictions = sum((row["results"][domain]["predictions"] for row in rows), [])
        matrix = confusion_matrix(labels, predictions, labels=np.arange(15)).astype(float)
        matrix = 100 * matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
        for i in range(15):
            for j in range(15):
                if matrix[i, j] >= 2:
                    ax.text(j, i, f"{matrix[i,j]:.0f}", ha="center", va="center", fontsize=7.5,
                            color="white" if matrix[i, j] >= 55 else "black")
        ax.set_xticks(range(15), short, rotation=55, ha="right", fontsize=9)
        ax.set_yticks(range(15), short, fontsize=9)
        ax.set_xlabel("Predicted class", fontsize=12); ax.set_ylabel("True class", fontsize=12)
        ax.set_title(f"{domain.title()} domain", fontsize=14)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=9)
    fig.suptitle("Replay test confusion matrices pooled across two fixed seeds (%)", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, "fig_revision_confusion")


if __name__ == "__main__":
    workflow(); ablation_bars(); multidirection_bars(); pooled_confusion()
