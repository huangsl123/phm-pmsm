#!/usr/bin/env python3
"""Locked multi-direction checks for the conditionally accepted paper revision.

The replay configuration is fixed from the original 1.0 kW -> 3.0 kW V7
validation study.  No direction-specific hyperparameter search is performed.
"""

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

from _project_paths import DATASETS_DIR, RESULTS_DIR
from data.transfer_features import load_transfer_features
from exp3_v5_single_model_transfer import (
    TransferMLP,
    atomic_json,
    evaluate,
    plot_confusion,
    plot_curves,
    standardize,
)
from exp3_v7_supervised_strategies import adapt, seed_all, source_pretrain


SEEDS = (42, 123)
DIRECTIONS = (("1.0kW", "1.5kW"), ("1.5kW", "3.0kW"))
LOCKED_REPLAY = {"method": "replay", "weight": 1.0}
REFERENCE_CACHE = RESULTS_DIR / "exp3_v7_supervised_20260817_181816" / "feature_cache"


def load_power(power: str, run_dir: Path) -> dict:
    target = run_dir / "feature_cache" / f"{power}_w8192_n256.npz"
    reference = REFERENCE_CACHE / target.name
    if target.exists():
        source = target
    elif reference.exists():
        source = reference
    else:
        data = load_transfer_features(DATASETS_DIR / f"dataset2_{power}.csv", 8192, 256)
        arrays = {key: value for key, value in data.items() if isinstance(value, np.ndarray)}
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **arrays)
        source = target
    loaded = np.load(source, allow_pickle=False)
    return {key: loaded[key] for key in loaded.files}


def aggregate(rows: list[dict], prefix: str) -> dict:
    selected = [row for row in rows if row["stage"] == prefix]
    source = np.asarray([row["source_accuracy"] for row in selected], dtype=float)
    target = np.asarray([row["target_accuracy"] for row in selected], dtype=float)
    return {
        "source_mean": float(source.mean()),
        "source_sample_std": float(source.std(ddof=1)),
        "target_mean": float(target.mean()),
        "target_sample_std": float(target.std(ddof=1)),
        "worst_domain_mean": float(np.minimum(source, target).mean()),
    }


def main() -> None:
    run_dir = RESULTS_DIR / "paper_revision_multidirection_20260827"
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    summary = {
        "protocol": (
            "Replay weight 1.0 locked from 1.0kW->3.0kW V7 validation; "
            "no direction-specific tuning; source/target test blocks used only after adaptation"
        ),
        "seeds": list(SEEDS),
        "directions": {},
    }

    for source_power, target_power in DIRECTIONS:
        direction = f"{source_power}_to_{target_power}"
        raw_source = load_power(source_power, run_dir)
        raw_target = load_power(target_power, run_dir)
        source, target, mean, scale = standardize(raw_source, raw_target)
        rows: list[dict] = []

        for seed in SEEDS:
            print(f"{direction} seed={seed}", flush=True)
            seed_all(seed)
            teacher = source_pretrain(source, seed, device)
            baseline_source = evaluate(
                teacher, source["X_test"], source["y_test"], device, criterion
            )
            baseline_target = evaluate(
                teacher, target["X_test"], target["y_test"], device, criterion
            )
            rows.append({
                "stage": "source_only",
                "seed": seed,
                "source_accuracy": baseline_source["accuracy"],
                "target_accuracy": baseline_target["accuracy"],
            })

            frozen_teacher = copy.deepcopy(teacher).eval()
            for parameter in frozen_teacher.parameters():
                parameter.requires_grad = False
            model = copy.deepcopy(teacher)
            history, validation, key = adapt(
                model,
                frozen_teacher,
                source,
                target,
                LOCKED_REPLAY,
                fisher=None,
                device=device,
            )
            test = {
                "source": evaluate(
                    model, source["X_test"], source["y_test"], device, criterion
                ),
                "target": evaluate(
                    model, target["X_test"], target["y_test"], device, criterion
                ),
            }
            checkpoint = run_dir / "models" / f"{direction}_replay_seed{seed}.pth"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "source_power": source_power,
                "target_power": target_power,
                "seed": seed,
                "config": LOCKED_REPLAY,
                "mean": mean,
                "scale": scale,
            }, checkpoint)
            plot_curves(
                history,
                run_dir / "visualizations" / f"{direction}_replay_seed{seed}_curves.png",
                f"{source_power} to {target_power}: replay, seed {seed}",
            )
            plot_confusion(
                test,
                run_dir / "visualizations" / f"{direction}_replay_seed{seed}_confusion.png",
                f"{source_power} to {target_power}: replay, seed {seed}",
                "test",
            )
            rows.append({
                "stage": "replay",
                "seed": seed,
                "source_accuracy": test["source"]["accuracy"],
                "target_accuracy": test["target"]["accuracy"],
                "source_validation_accuracy": validation["source"]["accuracy"],
                "target_validation_accuracy": validation["target"]["accuracy"],
                "validation_worst_domain": key[0],
                "checkpoint": str(checkpoint),
            })
            atomic_json(run_dir / "json" / f"{direction}_seed{seed}.json", rows[-2:])

        summary["directions"][direction] = {
            "source_power": source_power,
            "target_power": target_power,
            "locked_config": LOCKED_REPLAY,
            "source_only": aggregate(rows, "source_only"),
            "replay": aggregate(rows, "replay"),
            "runs": rows,
        }
        atomic_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
