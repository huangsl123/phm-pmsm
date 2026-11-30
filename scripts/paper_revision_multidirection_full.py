#!/usr/bin/env python3
"""Full two-direction ablation requested for the conditional paper revision.

Runs the ten main paper candidates on 1.0->1.5 kW and 1.5->3.0 kW
with seeds 42 and 123.  All hyperparameters are copied from the primary
1.0->3.0 kW protocol; there is no direction-specific test tuning.
"""

from __future__ import annotations

import copy
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path[:0] = [str(SCRIPT_DIR), str(PROJECT_ROOT)]

from _project_paths import RESULTS_DIR
from balance_metrics import balance_score, worst_domain_accuracy
from exp3_v5_single_model_transfer import (
    atomic_json,
    evaluate,
    plot_confusion,
    plot_curves,
    standardize,
)
from exp3_v6_unsupervised_da import (
    V6Model,
    adapt_unlabeled,
    offline_history,
    seed_all,
    xy_loader,
)
from exp3_v7_supervised_strategies import adapt, empirical_fisher


RUN_DIR = RESULTS_DIR / "paper_revision_multidirection_full_20260827"
REFERENCE_CACHE = RESULTS_DIR / "exp3_v7_supervised_20260817_181816" / "feature_cache"
OLD_DIRECTION_CACHE = RESULTS_DIR / "paper_revision_multidirection_20260827" / "feature_cache"
SEEDS = (42, 123)
DIRECTIONS = (("1.0kW", "1.5kW"), ("1.5kW", "3.0kW"))
METHODS = (
    "source_only", "fine_tune", "freeze_input", "dann", "mmd", "pseudo",
    "lwf", "distill", "ewc", "replay",
)
CONFIGS = {
    "source_only": {"method": "source_only"},
    "fine_tune": {"method": "lwf", "alpha": 0.0, "temperature": 2.0},
    "freeze_input": {"method": "lwf", "alpha": 0.0, "temperature": 2.0},
    "dann": {"method": "dann", "parameter": 0.1},
    "mmd": {"method": "mmd", "parameter": 0.5},
    "pseudo": {"method": "pseudo", "parameter": 0.8},
    "lwf": {"method": "lwf", "alpha": 0.5, "temperature": 2.0},
    "distill": {"method": "distill", "weight": 0.2, "temperature": 2.0},
    "ewc": {"method": "ewc", "lambda": 10000.0},
    "replay": {"method": "replay", "weight": 1.0},
}


def load_power(power: str) -> dict:
    """Load only previously frozen corrected feature caches."""
    candidates = (
        RUN_DIR / "feature_cache" / f"{power}_w8192_n256.npz",
        REFERENCE_CACHE / f"{power}_w8192_n256.npz",
        OLD_DIRECTION_CACHE / f"{power}_w8192_n256.npz",
    )
    source = next((path for path in candidates if path.exists()), None)
    if source is None:
        raise FileNotFoundError(f"missing frozen feature cache for {power}: {candidates}")
    target = RUN_DIR / "feature_cache" / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(source.read_bytes())
    loaded = np.load(target, allow_pickle=False)
    return {key: loaded[key] for key in loaded.files}


def state(model: nn.Module) -> dict:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def pretrain_source(source: dict, target: dict, seed: int, device) -> tuple[nn.Module, dict]:
    """Source-only pretraining; target curves are diagnostic and never select."""
    seed_all(seed)
    model = V6Model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    train = xy_loader(source["X_train"], source["y_train"])
    history = {
        domain: {f"{split}_{metric}": [] for split in ("train", "val") for metric in ("loss", "accuracy")}
        for domain in ("source", "target")
    }
    best_score, best_state, stale = -1.0, None, 0
    for _ in range(60):
        model.train()
        for xb, yb in train:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        current_source_val = None
        for domain, data in (("source", source), ("target", target)):
            for split in ("train", "val"):
                result = evaluate(model, data[f"X_{split}"], data[f"y_{split}"], device, criterion)
                history[domain][f"{split}_loss"].append(result["loss"])
                history[domain][f"{split}_accuracy"].append(result["accuracy"])
                if domain == "source" and split == "val":
                    current_source_val = result["accuracy"]
        if current_source_val > best_score:
            best_score, best_state, stale = current_source_val, state(model), 0
        else:
            stale += 1
        if stale >= 15:
            break
    model.load_state_dict(best_state)
    return model, history


def evaluate_pair(model, source: dict, target: dict, device) -> dict:
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    return {
        domain: evaluate(model, data["X_test"], data["y_test"], device, criterion)
        for domain, data in (("source", source), ("target", target))
    }


def save_run(
    direction: str,
    method: str,
    seed: int,
    model: nn.Module,
    config: dict,
    mean: np.ndarray,
    scale: np.ndarray,
    validation: dict | None,
    test: dict,
    history: dict,
    selection_rule: str,
    target_labels_used_for_training: bool,
) -> dict:
    stem = f"{direction}_{method}_seed{seed}"
    checkpoint = RUN_DIR / "models" / f"{stem}.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": state(model),
        "direction": direction,
        "method": method,
        "seed": seed,
        "config": config,
        "mean": mean,
        "scale": scale,
        "selection_rule": selection_rule,
        "target_labels_used_for_training": target_labels_used_for_training,
        "single_shared_model": True,
    }, checkpoint)
    source_accuracy = test["source"]["accuracy"]
    target_accuracy = test["target"]["accuracy"]
    row = {
        "direction": direction,
        "method": method,
        "seed": seed,
        "config": config,
        "source_accuracy": source_accuracy,
        "target_accuracy": target_accuracy,
        "balance_score": balance_score(source_accuracy, target_accuracy),
        "worst_domain_accuracy": worst_domain_accuracy(source_accuracy, target_accuracy),
        "source_validation_accuracy": None if validation is None else validation["source"]["accuracy"],
        "target_validation_accuracy": None if validation is None else validation["target"]["accuracy"],
        "selection_rule": selection_rule,
        "target_labels_used_for_training": target_labels_used_for_training,
        "checkpoint": str(checkpoint),
    }
    atomic_json(RUN_DIR / "json" / f"{stem}.json", row)
    plot_curves(history, RUN_DIR / "visualizations" / "training_curves" / f"{stem}.png", stem)
    plot_confusion(test, RUN_DIR / "visualizations" / "test_confusion" / f"{stem}.png", stem, "test")
    return row


def aggregate(rows: list[dict]) -> dict:
    result = {}
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        item = {}
        for key in ("source_accuracy", "target_accuracy", "balance_score", "worst_domain_accuracy"):
            values = [row[key] for row in selected]
            item[f"{key}_mean"] = statistics.mean(values)
            item[f"{key}_sample_std"] = statistics.stdev(values)
        item["runs"] = selected
        result[method] = item
    return result


def plot_direction_summary(direction: str, aggregated: dict) -> None:
    labels = [m.replace("_input", "") for m in METHODS]
    x = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    source = [aggregated[m]["source_accuracy_mean"] for m in METHODS]
    target = [aggregated[m]["target_accuracy_mean"] for m in METHODS]
    source_std = [aggregated[m]["source_accuracy_sample_std"] for m in METHODS]
    target_std = [aggregated[m]["target_accuracy_sample_std"] for m in METHODS]
    balance = [aggregated[m]["balance_score_mean"] for m in METHODS]
    worst = [aggregated[m]["worst_domain_accuracy_mean"] for m in METHODS]
    balance_std = [aggregated[m]["balance_score_sample_std"] for m in METHODS]
    worst_std = [aggregated[m]["worst_domain_accuracy_sample_std"] for m in METHODS]
    axes[0].bar(x - width / 2, source, width, yerr=source_std, capsize=3, label="Source test")
    axes[0].bar(x + width / 2, target, width, yerr=target_std, capsize=3, label="Target test")
    axes[1].bar(x - width / 2, balance, width, yerr=balance_std, capsize=3, label="Balance Score")
    axes[1].bar(x + width / 2, worst, width, yerr=worst_std, capsize=3, label="Worst-domain Accuracy")
    for axis in axes:
        axis.set_ylim(0, 105)
        axis.axhline(100 / 15, color="gray", linestyle=":", linewidth=1)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(ncol=2)
        axis.set_ylabel("Accuracy / score (%)")
    axes[0].set_title(f"Full multi-method ablation: {direction.replace('_', ' ')}")
    axes[1].set_xticks(x, labels, rotation=25, ha="right")
    fig.tight_layout()
    path = RUN_DIR / "visualizations" / f"{direction}_full_ablation.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = {
        "protocol": {
            "directions": [f"{s}_to_{t}" for s, t in DIRECTIONS],
            "methods": list(METHODS),
            "seeds": list(SEEDS),
            "window_stride": "8192/512; maximum 256 windows per class",
            "classes": 15,
            "configs": CONFIGS,
            "selection": (
                "source-only: source validation; supervised: source+target validation WDA; "
                "unsupervised: parameters and final epoch prelocked without target labels; tests after lock"
            ),
            "device": str(device),
        },
        "directions": {},
    }
    atomic_json(RUN_DIR / "protocol.json", summary["protocol"])

    all_rows = []
    for source_power, target_power in DIRECTIONS:
        direction = f"{source_power}_to_{target_power}"
        print(f"=== {direction} ===", flush=True)
        raw_source, raw_target = load_power(source_power), load_power(target_power)
        source, target, mean, scale = standardize(raw_source, raw_target)
        direction_rows = []

        for seed in SEEDS:
            print(f"--- seed {seed}: source pretraining ---", flush=True)
            base, source_history = pretrain_source(source, target, seed, device)
            source_test = evaluate_pair(base, source, target, device)
            direction_rows.append(save_run(
                direction, "source_only", seed, base, CONFIGS["source_only"], mean, scale,
                None, source_test, source_history, "source validation only", False,
            ))
            fisher = empirical_fisher(base, source, device)

            for method in METHODS[1:]:
                print(f"{direction} {method} seed={seed}", flush=True)
                seed_all(seed)
                model = copy.deepcopy(base)
                teacher = copy.deepcopy(base).eval()
                for parameter in teacher.parameters():
                    parameter.requires_grad = False

                if method in ("dann", "mmd", "pseudo"):
                    config = CONFIGS[method]
                    snapshots, _ = adapt_unlabeled(
                        model, source, target["X_train"], config["method"],
                        config["parameter"], device, epochs=60,
                    )
                    history, validation = offline_history(model, snapshots, source, target, device)
                    test = evaluate_pair(model, source, target, device)
                    selection = "prelocked parameter and final epoch; target labels excluded"
                    uses_target_labels = False
                else:
                    config = CONFIGS[method]
                    if method == "freeze_input":
                        for module in (model.encoder[0], model.encoder[1]):
                            for parameter in module.parameters():
                                parameter.requires_grad = False
                    history, validation, _ = adapt(
                        model, teacher, source, target, config,
                        fisher if method == "ewc" else None, device,
                    )
                    test = evaluate_pair(model, source, target, device)
                    selection = "maximum validation WDA; validation mean tie-break"
                    uses_target_labels = True
                direction_rows.append(save_run(
                    direction, method, seed, model, config, mean, scale, validation,
                    test, history, selection, uses_target_labels,
                ))
                atomic_json(RUN_DIR / "partial_summary.json", {"completed_runs": all_rows + direction_rows})

        aggregated = aggregate(direction_rows)
        summary["directions"][direction] = {"runs": direction_rows, "aggregated": aggregated}
        all_rows.extend(direction_rows)
        plot_direction_summary(direction, aggregated)
        atomic_json(RUN_DIR / "summary.json", summary)

    with (RUN_DIR / "all_runs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "direction", "method", "seed", "source_accuracy", "target_accuracy",
            "balance_score", "worst_domain_accuracy", "source_validation_accuracy",
            "target_validation_accuracy", "target_labels_used_for_training", "checkpoint",
        ])
        writer.writeheader()
        for row in all_rows:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
