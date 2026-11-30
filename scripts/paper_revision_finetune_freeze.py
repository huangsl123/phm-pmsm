#!/usr/bin/env python3
"""Locked fine-tuning and early-layer-freezing baselines for paper revision."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path[:0] = [str(SCRIPT_DIR), str(PROJECT_ROOT)]

from _project_paths import RESULTS_DIR
from exp3_v5_single_model_transfer import TransferMLP, atomic_json, evaluate, plot_confusion, plot_curves, standardize
from exp3_v7_supervised_strategies import adapt, seed_all, source_pretrain


def load_reference(power: str) -> dict:
    path = RESULTS_DIR / "exp3_v7_supervised_20260817_181816" / "feature_cache" / f"{power}_w8192_n256.npz"
    loaded = np.load(path, allow_pickle=False)
    return {key: loaded[key] for key in loaded.files}


def main() -> None:
    run_dir = RESULTS_DIR / "paper_revision_baselines_20260827"
    run_dir.mkdir(parents=True, exist_ok=True)
    source, target, mean, scale = standardize(load_reference("1.0kW"), load_reference("3.0kW"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    rows = []
    for method in ("fine_tune", "freeze_input"):
        for seed in (42, 123):
            print(f"{method} seed={seed}", flush=True)
            seed_all(seed)
            teacher = source_pretrain(source, seed, device)
            frozen_teacher = copy.deepcopy(teacher).eval()
            for parameter in frozen_teacher.parameters():
                parameter.requires_grad = False
            model = copy.deepcopy(teacher)
            if method == "freeze_input":
                for module in (model.network[0], model.network[1]):
                    for parameter in module.parameters():
                        parameter.requires_grad = False
            history, validation, key = adapt(
                model,
                frozen_teacher,
                source,
                target,
                {"method": "lwf", "alpha": 0.0, "temperature": 2.0},
                fisher=None,
                device=device,
            )
            result = {
                domain: evaluate(model, data["X_test"], data["y_test"], device, criterion)
                for domain, data in (("source", source), ("target", target))
            }
            checkpoint = run_dir / "models" / f"{method}_seed{seed}.pth"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "method": method,
                "seed": seed,
                "mean": mean,
                "scale": scale,
                "selection": "maximum validation worst-domain accuracy, then validation mean",
            }, checkpoint)
            row = {
                "method": method,
                "seed": seed,
                "source_accuracy": result["source"]["accuracy"],
                "target_accuracy": result["target"]["accuracy"],
                "source_validation_accuracy": validation["source"]["accuracy"],
                "target_validation_accuracy": validation["target"]["accuracy"],
                "validation_worst_domain": key[0],
                "checkpoint": str(checkpoint),
            }
            rows.append(row)
            atomic_json(run_dir / "json" / f"{method}_seed{seed}.json", row)
            plot_curves(history, run_dir / "visualizations" / f"{method}_seed{seed}_curves.png", f"{method}, seed {seed}")
            plot_confusion(result, run_dir / "visualizations" / f"{method}_seed{seed}_confusion.png", f"{method}, seed {seed}", "test")

    summary = {"protocol": "1.0kW to 3.0kW; dual-validation checkpointing; test only after lock", "runs": rows}
    for method in ("fine_tune", "freeze_input"):
        selected = [row for row in rows if row["method"] == method]
        source_values = np.asarray([row["source_accuracy"] for row in selected])
        target_values = np.asarray([row["target_accuracy"] for row in selected])
        summary[method] = {
            "source_mean": float(source_values.mean()),
            "source_sample_std": float(source_values.std(ddof=1)),
            "target_mean": float(target_values.mean()),
            "target_sample_std": float(target_values.std(ddof=1)),
            "worst_domain_mean": float(np.minimum(source_values, target_values).mean()),
        }
    atomic_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
