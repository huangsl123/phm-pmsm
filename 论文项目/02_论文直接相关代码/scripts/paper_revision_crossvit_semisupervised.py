#!/usr/bin/env python3
"""CrossViT semi-supervised 1.0-to-3.0 kW ablation on corrected data."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from itertools import cycle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from _project_paths import RESULTS_DIR
from balance_metrics import balance_score, worst_domain_accuracy
from paper_revision_crossvit_full import (
    CorrectedCrossViT, atomic_json, autocast, evaluate, load_power, loader, move,
    plot_confusions, plot_curves, record_history, seed_all, state, train_step,
)


FRACTIONS = (.05, .10, .20, .30, .40)
SEEDS = (42, 123)


def subset(data, indices):
    return {f"X_train_{view}": data[f"X_train_{view}"][indices] for view in ("time", "spec")} | {
        "y_train": data["y_train"][indices],
        "X_val_time": data["X_val_time"], "X_val_spec": data["X_val_spec"],
        "y_val": data["y_val"], "X_test_time": data["X_test_time"],
        "X_test_spec": data["X_test_spec"], "y_test": data["y_test"],
    }


def stratified_indices(labels, fraction, seed):
    rng = np.random.default_rng(seed); labeled, unlabeled = [], []
    for class_id in range(15):
        indices = np.flatnonzero(labels == class_id); rng.shuffle(indices)
        count = max(1, round(len(indices) * fraction))
        labeled.extend(indices[:count]); unlabeled.extend(indices[count:])
    return np.asarray(sorted(labeled)), np.asarray(sorted(unlabeled))


def augment(time_x, spec_x, strong=False):
    time_sigma, spec_sigma = (0.04, 0.025) if strong else (0.01, 0.008)
    time_x = time_x + torch.randn_like(time_x) * time_sigma
    spec_x = spec_x + torch.randn_like(spec_x) * spec_sigma
    if strong:
        time_x = time_x * (torch.rand_like(time_x[..., :1]) >= .05)
        spec_x = spec_x * (torch.rand_like(spec_x[:, :, :1, :]) >= .05)
    return time_x, spec_x


@torch.no_grad()
def update_ema(teacher, student, decay=.995):
    for target, source in zip(teacher.parameters(), student.parameters()):
        target.mul_(decay).add_(source, alpha=1 - decay)
    for target, source in zip(teacher.buffers(), student.buffers()):
        target.copy_(source)


def adapt(model, source, target, fraction, method, seed, device, args):
    labeled_indices, unlabeled_indices = stratified_indices(target["y_train"], fraction, seed)
    labeled = subset(target, labeled_indices); unlabeled = subset(target, unlabeled_indices)
    source_batches = loader(source, "train", args.batch, True)
    labeled_batches = loader(labeled, "train", args.batch, True)
    unlabeled_batches = loader(unlabeled, "train", args.batch, True, labels=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=.05)
    ema = copy.deepcopy(model).eval()
    for parameter in ema.parameters(): parameter.requires_grad = False
    history = {domain: {f"{split}_{metric}": [] for split in ("train", "val")
                        for metric in ("loss", "accuracy")}
               for domain in ("source", "target")}
    best_key, best_state, stale = (-1., -1.), None, 0
    pseudo_history = []
    for epoch in range(args.epochs + 1):
        coverages = []
        if epoch:
            model.train()
            if method == "fixmatch":
                iterator = zip(cycle(source_batches), cycle(labeled_batches), unlabeled_batches)
            else:
                iterator = ((source_batch, labeled_batch, None)
                            for source_batch, labeled_batch in zip(source_batches, cycle(labeled_batches)))
            for source_batch, labeled_batch, unlabeled_batch in iterator:
                sx, ss, sy = move(source_batch, device)
                lx, ls, ly = move(labeled_batch, device)
                optimizer.zero_grad(set_to_none=True)
                with autocast(device):
                    loss = criterion(model(sx, ss), sy.long()) + criterion(model(lx, ls), ly.long())
                    coverage = 0.
                    if unlabeled_batch is not None:
                        ux, us = move(unlabeled_batch, device)
                        weak_time, weak_spec = augment(ux, us, False)
                        with torch.no_grad():
                            confidence, pseudo = F.softmax(ema(weak_time, weak_spec), dim=1).max(1)
                            mask = confidence >= .95
                        coverage = float(mask.float().mean())
                        if mask.any():
                            strong_time, strong_spec = augment(ux[mask], us[mask], True)
                            ramp = min(1., epoch / 10.)
                            loss = loss + ramp * F.cross_entropy(model(strong_time, strong_spec), pseudo[mask])
                train_step(loss, optimizer, scaler, model); update_ema(ema, model)
                coverages.append(coverage)
            scheduler.step()
        current = record_history(history, model, source, target, device, criterion)
        source_val = current["source"]["val"]["accuracy"]
        target_val = current["target"]["val"]["accuracy"]
        key = (min(source_val, target_val), (source_val + target_val) / 2)
        if key > best_key: best_key, best_state, stale = key, state(model), 0
        else: stale += 1
        pseudo_history.append({"epoch": epoch, "coverage": float(np.mean(coverages)) if coverages else 0.})
        print(f"  {method} f={fraction:.2f} seed={seed} epoch={epoch} S={source_val:.2f} T={target_val:.2f}", flush=True)
        if epoch and stale >= args.patience: break
    model.load_state_dict(best_state)
    return history, pseudo_history, len(labeled_indices)


def aggregate(rows):
    output = []
    for fraction in FRACTIONS:
        for method in ("labeled_only", "fixmatch"):
            selected = [row for row in rows if row["fraction"] == fraction and row["method"] == method]
            item = {"fraction": fraction, "method": method, "n": len(selected)}
            for field in ("source_accuracy", "target_accuracy", "balance_score", "worst_domain_accuracy"):
                values = np.asarray([row[field] for row in selected])
                item[f"{field}_mean"] = float(values.mean())
                item[f"{field}_sd"] = float(values.std(ddof=1))
            output.append(item)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path,
                        default=RESULTS_DIR / "paper_revision_crossvit_semisupervised_20260827")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args(); run = args.run_dir.resolve(); run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = load_power(run, "1.0kW", 256); target = load_power(run, "3.0kW", 256)
    full_run = RESULTS_DIR / "paper_revision_crossvit_full_tokenresidual_20260827"
    rows = []
    for fraction in FRACTIONS:
        for method in ("labeled_only", "fixmatch"):
            for seed in args.seeds:
                stem = f"f{int(fraction*100):02d}_{method}_seed{seed}"
                json_path = run / "json" / f"{stem}.json"
                if json_path.exists(): rows.append(json.loads(json_path.read_text())); continue
                checkpoint = torch.load(full_run / "source_models" / f"1.0kW_seed{seed}.pth",
                                        map_location="cpu", weights_only=False)
                model = CorrectedCrossViT(dim=96, heads=4, depth=2, dropout=.15).to(device)
                model.load_state_dict(checkpoint["model_state"]); seed_all(seed)
                history, pseudo_history, exposed = adapt(
                    model, source, target, fraction, method, seed, device, args)
                criterion = nn.CrossEntropyLoss(label_smoothing=.05)
                tests = {domain: evaluate(model, data, "test", device, criterion)
                         for domain, data in (("source", source), ("target", target))}
                source_accuracy = tests["source"]["accuracy"]; target_accuracy = tests["target"]["accuracy"]
                model_path = run / "models" / f"{stem}.pth"; model_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model_state": state(model), "fraction": fraction, "method": method,
                            "seed": seed, "threshold": .95 if method == "fixmatch" else None,
                            "target_labels_exposed": exposed, "architecture": "CorrectedCrossViT"}, model_path)
                row = {"fraction": fraction, "method": method, "seed": seed,
                       "target_labels_exposed": exposed, "source_accuracy": source_accuracy,
                       "target_accuracy": target_accuracy,
                       "balance_score": balance_score(source_accuracy, target_accuracy),
                       "worst_domain_accuracy": worst_domain_accuracy(source_accuracy, target_accuracy),
                       "checkpoint": str(model_path),
                       "checkpoint_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                       "pseudo_history": pseudo_history}
                atomic_json(json_path, row); rows.append(row)
                plot_curves(history, run / "visualizations/training_curves" / f"{stem}.png", stem)
                plot_confusions(tests, run / "visualizations/test_confusion" / f"{stem}.png", stem)
                atomic_json(run / "partial_summary.json", {"completed": len(rows), "runs": rows})
                print(f"TEST {stem} S={source_accuracy:.2f} T={target_accuracy:.2f}", flush=True)
    aggregated = aggregate(rows)
    for name, values in (("all_runs.csv", rows), ("aggregated_results.csv", aggregated)):
        with (run / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    atomic_json(run / "summary.json", {"protocol": {
        "architecture": "CorrectedCrossViT", "direction": "1.0kW_to_3.0kW",
        "fractions": FRACTIONS, "methods": ["labeled_only", "fixmatch"],
        "fixmatch_threshold": .95, "target_validation_selection": "WDA",
    }, "runs": rows, "aggregated": aggregated})
    print(f"COMPLETE runs={len(rows)}", flush=True)


if __name__ == "__main__": main()
