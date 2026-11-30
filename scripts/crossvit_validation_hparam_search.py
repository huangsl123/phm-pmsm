#!/usr/bin/env python3
"""Validation-only expanded search for corrected CrossViT Distill/Replay.

The transfer strategies, label space, split, and model family are unchanged.
Search varies only normalization, capacity, learning rate, retention weight and
distillation temperature. Test partitions are never evaluated by this script.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from _project_paths import RESULTS_DIR
from paper_revision_crossvit_full import (
    CONFIGS, adapt, atomic_json, balance_score, evaluate, load_power,
    model_factory, plot_curves, seed_all, source_pretrain, state,
    worst_domain_accuracy,
)

DIRECTIONS = ("1.0kW_to_3.0kW", "1.0kW_to_1.5kW", "1.5kW_to_3.0kW")


def candidates():
    values = []
    for lr in (1e-4, 3e-4):
        for weight in (.5, 1., 2., 4.):
            values.append({"method": "replay", "lr": lr, "weight": weight})
        for weight in (.1, .3, 1.):
            for temperature in (2., 4.):
                values.append({"method": "distill", "lr": lr, "weight": weight,
                               "temperature": temperature})
    return values


def tag(cfg):
    bits = [cfg["method"], f"lr{cfg['lr']:.0e}", f"w{cfg['weight']:g}"]
    if "temperature" in cfg: bits.append(f"t{cfg['temperature']:g}")
    return "_".join(bits).replace("-", "m")


def source_checkpoint(run, power, seed):
    # Reuse the completed architecture screen for the first source model.
    if power == "1.0kW" and seed == 42:
        existing = run / "source_screen/fixedrms_dim192_depth3_drop010_lr3e4_1.0kW_seed42.pth"
        if existing.exists(): return existing
    return run / "source_models" / f"fixedrms_dim192_depth3_{power}_seed{seed}.pth"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path,
                        default=RESULTS_DIR / "crossvit_hparam_search_20260828")
    parser.add_argument("--directions", nargs="+", default=list(DIRECTIONS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=10)
    args_cli = parser.parse_args(); run = args_cli.run_dir.resolve(); run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    powers = sorted({part for direction in args_cli.directions for part in direction.split("_to_")})
    data = {power: load_power(run, power, 512, normalization="power_train_rms") for power in powers}
    base_args = SimpleNamespace(
        dim=192, heads=6, depth=3, dropout=.10, batch=48,
        pretrain_lr=3e-4, pretrain_epochs=90, pretrain_patience=20,
        adapt_lr=1e-4, adapt_epochs=args_cli.epochs, adapt_patience=args_cli.patience,
    )
    protocol = {
        "selection": "maximum source-target validation WDA; test never evaluated",
        "architecture": {"dim": 192, "heads": 6, "depth": 3, "dropout": .10},
        "data": {"max_windows_per_class": 512, "normalization": "power_train_rms",
                 "split": "70/20/10 before windowing with 8192-point guards"},
        "search_seed": args_cli.seed, "candidates": candidates(),
        "directions": args_cli.directions,
    }
    atomic_json(run / "search_protocol.json", protocol)
    rows = []
    for direction in args_cli.directions:
        source_power, target_power = direction.split("_to_")
        checkpoint = source_checkpoint(run, source_power, args_cli.seed)
        base, history = source_pretrain(data[source_power], args_cli.seed, device, base_args, checkpoint)
        print(f"SOURCE_LOCK {source_power} seed={args_cli.seed} best_val={max(history['source_val_accuracy']):.2f}", flush=True)
        for cfg in candidates():
            stem = f"{direction}_{tag(cfg)}_seed{args_cli.seed}"
            result_path = run / "search_json" / f"{stem}.json"
            if result_path.exists():
                rows.append(json.loads(result_path.read_text(encoding="utf-8")))
                print(f"SKIP {stem}", flush=True); continue
            seed_all(args_cli.seed)
            teacher = copy.deepcopy(base).eval()
            for parameter in teacher.parameters(): parameter.requires_grad = False
            model = copy.deepcopy(base)
            CONFIGS[cfg["method"]]["weight"] = cfg["weight"]
            if cfg["method"] == "distill": CONFIGS["distill"]["temperature"] = cfg["temperature"]
            trial_args = copy.copy(base_args); trial_args.adapt_lr = cfg["lr"]
            print(f"SEARCH {stem}", flush=True)
            trial_history = adapt(model, teacher, data[source_power], data[target_power],
                                  cfg["method"], device, trial_args)
            criterion = nn.CrossEntropyLoss(label_smoothing=.05)
            source_val = evaluate(model, data[source_power], "val", device, criterion)
            target_val = evaluate(model, data[target_power], "val", device, criterion)
            source_accuracy, target_accuracy = source_val["accuracy"], target_val["accuracy"]
            model_path = run / "search_models" / f"{stem}.pth"; model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state": state(model), "config": cfg, "direction": direction,
                        "seed": args_cli.seed, "validation_only": True}, model_path)
            row = {"direction": direction, "seed": args_cli.seed, **cfg,
                   "source_val_accuracy": source_accuracy, "target_val_accuracy": target_accuracy,
                   "balance_score": balance_score(source_accuracy, target_accuracy),
                   "worst_domain_accuracy": worst_domain_accuracy(source_accuracy, target_accuracy),
                   "checkpoint": str(model_path),
                   "checkpoint_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest()}
            atomic_json(result_path, row); rows.append(row)
            plot_curves(trial_history, run / "search_curves" / f"{stem}.png", stem)
            atomic_json(run / "search_partial.json", {"completed": len(rows), "rows": rows})
            print(f"VALIDATION {stem} S={source_accuracy:.2f} T={target_accuracy:.2f} WDA={row['worst_domain_accuracy']:.2f}", flush=True)
            if device.type == "cuda": torch.cuda.empty_cache()
    winners = {}
    for direction in args_cli.directions:
        selected = [row for row in rows if row["direction"] == direction]
        winners[direction] = max(selected, key=lambda row: (row["worst_domain_accuracy"], row["balance_score"]))
    atomic_json(run / "validation_winners.json", winners)
    atomic_json(run / "search_summary.json", {"protocol": protocol, "rows": rows, "winners": winners})
    print("SEARCH_COMPLETE", json.dumps(winners, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
