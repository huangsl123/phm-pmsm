#!/usr/bin/env python3
"""Corrected-data CrossViT full multi-direction transfer ablation.

Default scope: three directions x ten methods x seeds 42/123. Data are loaded
from the format-v2 TDMS-derived recording indexes; legacy point CSV samples are
never model inputs. Every run saves one shared model, per-epoch dual-domain
curves, a two-domain test confusion matrix, and machine-readable metrics.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import statistics
import sys
from itertools import cycle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal as scipy_signal
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path[:0] = [str(PROJECT_ROOT), str(SCRIPT_DIR)]

from data.data_processor_v2 import CLASS_NAMES, _choose_starts, _split_regions
from models.crossvit_corrected import CorrectedCrossViT
from balance_metrics import balance_score, worst_domain_accuracy
from _project_paths import DATASETS_DIR, RESULTS_DIR


SHORT_NAMES = ["H"] + [f"IC-{x}" for x in (6, 5, 4, 3, 2, 1, .5)] + [
    f"IT-{x}" for x in (6, 5, 4, 3, 2, 1, .5)
]
DEFAULT_DIRECTIONS = ("1.0kW_to_3.0kW", "1.0kW_to_1.5kW", "1.5kW_to_3.0kW")
DEFAULT_METHODS = (
    "source_only", "fine_tune", "freeze_input", "dann", "mmd", "pseudo",
    "lwf", "distill", "ewc", "replay",
)
CONFIGS = {
    "source_only": {},
    "fine_tune": {},
    "freeze_input": {},
    "dann": {"weight": 0.1},
    "mmd": {"weight": 0.5},
    "pseudo": {"threshold": 0.8},
    "lwf": {"alpha": 0.5, "temperature": 2.0},
    "distill": {"weight": 0.2, "temperature": 2.0},
    "ewc": {"lambda": 10000.0},
    "replay": {"weight": 1.0, "ratio": "1:1"},
}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def state(model: nn.Module) -> dict:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


class DualViewDataset(Dataset):
    def __init__(self, time, spec, labels=None):
        self.time = torch.from_numpy(time)
        self.spec = torch.from_numpy(spec)
        self.labels = None if labels is None else torch.from_numpy(labels)

    def __len__(self):
        return len(self.time)

    def __getitem__(self, index):
        if self.labels is None:
            return self.time[index], self.spec[index]
        return self.time[index], self.spec[index], self.labels[index]


def loader(data: dict, split: str, batch: int, shuffle: bool, labels: bool = True):
    dataset = DualViewDataset(
        data[f"X_{split}_time"], data[f"X_{split}_spec"],
        data[f"y_{split}"] if labels else None,
    )
    return DataLoader(
        dataset, batch_size=batch, shuffle=shuffle, num_workers=0,
        pin_memory=torch.cuda.is_available(), drop_last=shuffle and len(dataset) >= batch,
    )


def corrected_views(
    raw_window: np.ndarray, rms_reference: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Preserve cross-phase imbalance while removing window-wide scale.

    Each phase is centered to suppress DC, but all three phases share one RMS
    divisor. The log-power STFT likewise uses a joint three-phase percentile
    range. This avoids erasing relative phase amplitude, which is diagnostic
    for stator winding faults.
    """
    window = np.asarray(raw_window, dtype=np.float32)
    centered = window - window.mean(axis=0, keepdims=True)
    rms = (float(np.sqrt(np.mean(centered.astype(np.float64) ** 2)))
           if rms_reference is None else float(rms_reference))
    normalized = centered / max(rms, 1e-8)
    spectra = []
    for channel in range(3):
        _, _, zxx = scipy_signal.stft(
            normalized[:, channel], window="hann", nperseg=256,
            noverlap=192, nfft=256, boundary=None, padded=False,
        )
        spectra.append(10.0 * np.log10(np.maximum(np.abs(zxx) ** 2, 1e-12)))
    spectrum = np.stack(spectra)
    low, high = np.percentile(spectrum, (1.0, 99.0))
    spectrum = np.clip((spectrum - low) / max(high - low, 1e-8), 0.0, 1.0)
    return normalized.astype(np.float32), spectrum.astype(np.float32)


def load_power(
    run: Path, power: str, max_windows: int, normalization: str = "window_rms",
) -> dict:
    if normalization not in {"window_rms", "power_train_rms"}:
        raise ValueError(f"unsupported normalization: {normalization}")
    cache_tag = "global_rms" if normalization == "window_rms" else "power_train_rms"
    cache = RESULTS_DIR / "crossvit_raw_view_cache_20260827" / f"{power}_w8192_n{max_windows}_{cache_tag}_native_stft_v2.npz"
    if not cache.exists():
        print(f"BUILD_CACHE {power}", flush=True)
        # Read the canonical manifest directly. This deliberately bypasses any
        # user-edited recording-index CSV while still loading the NPY signals
        # rebuilt from original TDMS with anti-aliased resampling.
        manifest_path = DATASETS_DIR / "processed_v2" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = sorted(
            (record for record in manifest["records"]
             if record["power_kW"] == power and record["include_in_dataset"]),
            key=lambda record: record["class_id"],
        )
        if [record["class_id"] for record in records] != list(range(15)):
            raise ValueError(f"manifest does not provide canonical 15 classes for {power}")
        rms_reference = None
        if normalization == "power_train_rms":
            sums, squares, count = np.zeros(3), np.zeros(3), 0
            for record in records:
                raw = np.load(DATASETS_DIR / "processed_v2" / record["processed_file"], mmap_mode="r")
                begin, end = _split_regions(len(raw), 8192)["train"]
                sampled = np.asarray(raw[begin:end:32], dtype=np.float64)
                sums += sampled.sum(axis=0); squares += np.square(sampled).sum(axis=0)
                count += len(sampled)
            means = sums / count
            rms_reference = float(np.sqrt(np.sum(squares - 2 * means * sums + count * means**2) /
                                          (count * 3)))
            if not np.isfinite(rms_reference) or rms_reference <= 0:
                raise ValueError(f"invalid power training RMS for {power}: {rms_reference}")
        per_split_limit = {
            "train": round(max_windows * .70), "val": round(max_windows * .10),
            "test": max_windows - round(max_windows * .70) - round(max_windows * .10),
        }
        collected = {split: {"time": [], "spec": [], "label": []}
                     for split in per_split_limit}
        for record in records:
            raw = np.load(DATASETS_DIR / "processed_v2" / record["processed_file"], mmap_mode="r")
            for split, (begin, end) in _split_regions(len(raw), 8192).items():
                starts = _choose_starts(end - begin, 8192, 512, per_split_limit[split])
                for local_start in starts:
                    start = begin + int(local_start)
                    window, spec = corrected_views(raw[start:start + 8192], rms_reference)
                    collected[split]["time"].append(window.astype(np.float16))
                    collected[split]["spec"].append(spec.astype(np.float16))
                    collected[split]["label"].append(record["class_id"])
        arrays = {}
        for split in ("train", "val", "test"):
            arrays[f"X_{split}_time"] = np.stack(collected[split]["time"])
            arrays[f"X_{split}_spec"] = np.stack(collected[split]["spec"])
            arrays[f"y_{split}"] = np.asarray(collected[split]["label"], dtype=np.int64)
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, cache)
    loaded = np.load(cache, allow_pickle=False)
    result = {key: loaded[key] for key in loaded.files}
    for split in ("train", "val", "test"):
        if result[f"X_{split}_time"].shape[1:] != (8192, 3):
            raise ValueError(f"invalid time shape for {power}/{split}")
        if result[f"X_{split}_spec"].shape[1:] != (3, 129, 125):
            raise ValueError(f"invalid STFT shape for {power}/{split}")
        if sorted(np.unique(result[f"y_{split}"]).tolist()) != list(range(15)):
            raise ValueError(f"invalid labels for {power}/{split}")
    return result


def move(batch, device):
    return tuple(value.to(device, dtype=torch.float32 if value.ndim > 1 else None, non_blocking=True)
                 for value in batch)


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def evaluate(model, data: dict, split: str, device, criterion, batch=128, limit=None):
    model.eval()
    total_loss = correct = total = 0
    labels, predictions = [], []
    with torch.no_grad():
        for time_x, spec_x, y in loader(data, split, batch, False):
            time_x, spec_x, y = move((time_x, spec_x, y), device)
            with autocast(device):
                logits = model(time_x, spec_x)
                loss = criterion(logits, y.long())
            pred = logits.argmax(1)
            total_loss += float(loss) * len(y)
            correct += int((pred == y).sum())
            total += len(y)
            labels.extend(y.long().cpu().tolist())
            predictions.extend(pred.cpu().tolist())
            if limit and total >= limit:
                break
    return {
        "loss": total_loss / max(total, 1), "accuracy": 100.0 * correct / max(total, 1),
        "labels": labels[:limit], "predictions": predictions[:limit], "n": min(total, limit or total),
    }


def empty_history():
    return {domain: {f"{split}_{metric}": [] for split in ("train", "val")
                     for metric in ("loss", "accuracy")}
            for domain in ("source", "target")}


def record_history(history, model, source, target, device, criterion):
    current = {}
    for domain, data in (("source", source), ("target", target)):
        current[domain] = {}
        for split, limit in (("train", 768), ("val", None)):
            result = evaluate(model, data, split, device, criterion, limit=limit)
            current[domain][split] = result
            for metric in ("loss", "accuracy"):
                history[domain][f"{split}_{metric}"].append(result[metric])
    return current


def train_step(loss, optimizer, scaler, model):
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    scaler.step(optimizer)
    scaler.update()


def model_factory(args):
    return CorrectedCrossViT(dim=args.dim, heads=args.heads, depth=args.depth, dropout=args.dropout)


def source_pretrain(source, seed, device, args, checkpoint: Path):
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = model_factory(args).to(device)
        model.load_state_dict(payload["model_state"])
        return model, payload["history"]
    seed_all(seed)
    model = model_factory(args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    train = loader(source, "train", args.batch, True)
    history = {"source_val_loss": [], "source_val_accuracy": []}
    best = (-1.0, None)
    stale = 0
    for epoch in range(args.pretrain_epochs):
        model.train()
        for time_x, spec_x, y in train:
            time_x, spec_x, y = move((time_x, spec_x, y), device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):
                loss = criterion(model(time_x, spec_x), y.long())
            train_step(loss, optimizer, scaler, model)
        val = evaluate(model, source, "val", device, criterion)
        history["source_val_loss"].append(val["loss"])
        history["source_val_accuracy"].append(val["accuracy"])
        print(f"  PRETRAIN seed={seed} epoch={epoch+1} val={val['accuracy']:.2f}", flush=True)
        if val["accuracy"] > best[0]:
            best = (val["accuracy"], state(model)); stale = 0
        else:
            stale += 1
        if stale >= args.pretrain_patience:
            break
    model.load_state_dict(best[1])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best[1], "history": history, "seed": seed,
                "architecture": vars(args)}, checkpoint)
    return model, history


def kd_loss(student, teacher, temperature):
    return F.kl_div(F.log_softmax(student / temperature, dim=1),
                    F.softmax(teacher / temperature, dim=1),
                    reduction="batchmean") * temperature ** 2


def rbf_mmd(source, target):
    joined = torch.cat((source, target), dim=0)
    distance = torch.cdist(joined.float(), joined.float()).square()
    bandwidth = distance.detach().median().clamp_min(1e-6)
    kernels = sum(torch.exp(-distance / (bandwidth * scale)) for scale in (.25, .5, 1., 2., 4.))
    n = len(source)
    return kernels[:n, :n].mean() + kernels[n:, n:].mean() - 2 * kernels[:n, n:].mean()


class ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coefficient):
        ctx.coefficient = coefficient
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.coefficient * gradient, None


def empirical_fisher(model, source, device, args, cache: Path):
    if cache.exists():
        return torch.load(cache, map_location=device, weights_only=False)
    fisher = {name: torch.zeros_like(parameter, device=device)
              for name, parameter in model.named_parameters()}
    criterion = nn.CrossEntropyLoss()
    model.eval()
    seen = 0
    for time_x, spec_x, y in loader(source, "train", 1, False):
        time_x, spec_x, y = move((time_x, spec_x, y), device)
        model.zero_grad(set_to_none=True)
        with autocast(device):
            loss = criterion(model(time_x, spec_x), y.long())
        loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                fisher[name] += parameter.grad.detach().square()
        seen += 1
        if args.fisher_samples and seen >= args.fisher_samples:
            break
    for name in fisher:
        fisher[name] /= seen
    cpu_fisher = {name: value.cpu() for name, value in fisher.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cpu_fisher, cache)
    return {name: value.to(device) for name, value in cpu_fisher.items()}


def adapt(model, teacher, source, target, method, device, args, fisher=None):
    if method == "freeze_input":
        model.freeze_input_embeddings()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    discriminator = None
    if method == "dann":
        discriminator = nn.Sequential(
            nn.Linear(model.feature_dim, 128), nn.GELU(), nn.Linear(128, 2),
        ).to(device)
        trainable += list(discriminator.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.adapt_lr, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.adapt_epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    source_train = loader(source, "train", args.batch, True)
    target_labeled = method not in {"dann", "mmd", "pseudo"}
    target_train = loader(target, "train", args.batch, True, labels=target_labeled)
    means = {name: parameter.detach().clone() for name, parameter in teacher.named_parameters()}
    history = empty_history()
    best_key, best_state, stale = (-1.0, -1.0), None, 0
    epochs = 0 if method == "source_only" else args.adapt_epochs
    for epoch in range(epochs + 1):
        if epoch:
            model.train()
            pairs = zip(cycle(source_train), target_train)
            for source_batch, target_batch in pairs:
                sx, ss, sy = move(source_batch, device)
                if target_labeled:
                    tx, ts, ty = move(target_batch, device)
                else:
                    tx, ts = move(target_batch, device)
                optimizer.zero_grad(set_to_none=True)
                with autocast(device):
                    if method in {"fine_tune", "freeze_input"}:
                        loss = criterion(model(tx, ts), ty.long())
                    elif method == "lwf":
                        student = model(tx, ts)
                        with torch.no_grad(): teacher_logits = teacher(tx, ts)
                        cfg = CONFIGS[method]
                        loss = ((1 - cfg["alpha"]) * criterion(student, ty.long()) +
                                cfg["alpha"] * kd_loss(student, teacher_logits, cfg["temperature"]))
                    elif method == "distill":
                        with torch.no_grad(): teacher_logits = teacher(sx, ss)
                        cfg = CONFIGS[method]
                        loss = (criterion(model(tx, ts), ty.long()) + cfg["weight"] *
                                kd_loss(model(sx, ss), teacher_logits, cfg["temperature"]))
                    elif method == "ewc":
                        penalty = sum((fisher[name] * (parameter - means[name]).square()).sum()
                                      for name, parameter in model.named_parameters()) / 2
                        loss = criterion(model(tx, ts), ty.long()) + CONFIGS[method]["lambda"] * penalty
                    elif method == "replay":
                        loss = (criterion(model(tx, ts), ty.long()) + CONFIGS[method]["weight"] *
                                criterion(model(sx, ss), sy.long()))
                    else:
                        source_logits, source_features = model(sx, ss, True)
                        target_logits, target_features = model(tx, ts, True)
                        loss = criterion(source_logits, sy.long())
                        if method == "dann":
                            progress = (epoch - 1) / max(args.adapt_epochs - 1, 1)
                            coefficient = CONFIGS[method]["weight"] * (
                                2 / (1 + math.exp(-10 * progress)) - 1)
                            features = ReverseGradient.apply(
                                torch.cat((source_features, target_features)), coefficient)
                            domain_y = torch.cat((torch.zeros(len(sx)), torch.ones(len(tx)))).long().to(device)
                            loss = loss + F.cross_entropy(discriminator(features), domain_y)
                        elif method == "mmd":
                            loss = loss + CONFIGS[method]["weight"] * rbf_mmd(source_features, target_features)
                        elif method == "pseudo":
                            confidence, pseudo = F.softmax(target_logits.detach(), dim=1).max(1)
                            mask = confidence >= CONFIGS[method]["threshold"]
                            if mask.any():
                                loss = loss + F.cross_entropy(target_logits[mask], pseudo[mask])
                train_step(loss, optimizer, scaler, model)
            scheduler.step()
        current = record_history(history, model, source, target, device, criterion)
        source_val = current["source"]["val"]["accuracy"]
        target_val = current["target"]["val"]["accuracy"]
        print(f"    {method} epoch={epoch} source_val={source_val:.2f} target_val={target_val:.2f}", flush=True)
        if method in {"dann", "mmd", "pseudo"}:
            # Strict unsupervised protocol: target labels are diagnostic only;
            # fixed final epoch is returned, never selected by target accuracy.
            best_state = state(model)
        else:
            key = (min(source_val, target_val), (source_val + target_val) / 2)
            if key > best_key:
                best_key, best_state, stale = key, state(model), 0
            else:
                stale += 1
            if epoch and stale >= args.adapt_patience:
                break
    model.load_state_dict(best_state)
    return history


def plot_curves(history, path: Path, title: str):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for column, domain in enumerate(("source", "target")):
        for split, style in (("train", "-"), ("val", "--")):
            axes[0, column].plot(history[domain][f"{split}_loss"], style, label=split)
            axes[1, column].plot(history[domain][f"{split}_accuracy"], style, label=split)
        axes[0, column].set_title(f"{domain.title()} loss")
        axes[1, column].set_title(f"{domain.title()} accuracy")
        axes[0, column].set_ylabel("Cross-entropy")
        axes[1, column].set_ylabel("Accuracy (%)")
        axes[1, column].set_xlabel("Adaptation epoch")
        axes[1, column].set_ylim(0, 102)
        for row in range(2):
            axes[row, column].grid(alpha=0.25); axes[row, column].legend()
    fig.suptitle(title); fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)


def plot_confusions(results, path: Path, title: str):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))
    for axis, domain in zip(axes, ("source", "target")):
        item = results[domain]
        matrix = confusion_matrix(item["labels"], item["predictions"], labels=range(15), normalize="true") * 100
        image = axis.imshow(matrix, vmin=0, vmax=100, cmap="Blues")
        for row in range(15):
            for column in range(15):
                if matrix[row, column] >= 1:
                    axis.text(column, row, f"{matrix[row,column]:.0f}", ha="center", va="center",
                              fontsize=6.5, color="white" if matrix[row, column] > 55 else "black")
        axis.set_xticks(range(15), SHORT_NAMES, rotation=55, ha="right", fontsize=8)
        axis.set_yticks(range(15), SHORT_NAMES, fontsize=8)
        axis.set(xlabel="Predicted class", ylabel="True class", title=f"{domain.title()} test")
        fig.colorbar(image, ax=axis, fraction=.046, pad=.04)
    fig.suptitle(title); fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)


def aggregate(rows):
    output = []
    for direction in dict.fromkeys(row["direction"] for row in rows):
        for method in DEFAULT_METHODS:
            selected = [row for row in rows if row["direction"] == direction and row["method"] == method]
            if not selected:
                continue
            item = {"direction": direction, "method": method, "n": len(selected)}
            for field in ("source_accuracy", "target_accuracy", "balance_score", "worst_domain_accuracy"):
                values = [row[field] for row in selected]
                item[f"{field}_mean"] = statistics.mean(values)
                item[f"{field}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
            output.append(item)
    return output


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def parse_direction(text):
    source, target = text.split("_to_")
    return source, target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path,
                        default=RESULTS_DIR / "paper_revision_crossvit_full_tokenresidual_20260827")
    parser.add_argument("--directions", nargs="+", default=list(DEFAULT_DIRECTIONS))
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123])
    parser.add_argument("--max-windows", type=int, default=256)
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--pretrain-epochs", type=int, default=40)
    parser.add_argument("--pretrain-patience", type=int, default=10)
    parser.add_argument("--adapt-epochs", type=int, default=45)
    parser.add_argument("--adapt-patience", type=int, default=12)
    parser.add_argument("--pretrain-lr", type=float, default=4e-4)
    parser.add_argument("--adapt-lr", type=float, default=2e-4)
    parser.add_argument("--fisher-samples", type=int, default=0,
                        help="0 uses every source training example")
    args = parser.parse_args()
    run = args.run_dir.resolve(); run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    powers = sorted({power for direction in args.directions for power in parse_direction(direction)})
    data = {power: load_power(run, power, args.max_windows) for power in powers}
    protocol = {
        "architecture": "corrected token-level dual-view CrossViT with global patch residuals",
        "cross_attention": "time CLS attends all spectral patches and spectral CLS attends all time patches before pooling",
        "input": "8192x3 current with shared three-phase RMS normalization plus jointly scaled native 3x129x125 STFT from TDMS-derived format-v2 arrays",
        "classes": CLASS_NAMES, "directions": args.directions, "methods": args.methods,
        "seeds": args.seeds, "configs": CONFIGS, "device": str(device), "arguments": vars(args),
        "supervised_selection": "maximum validation WDA, validation mean tie-break; test after lock",
        "unsupervised_selection": "fixed parameters and final epoch; target labels excluded from training/selection",
    }
    protocol["arguments"]["run_dir"] = str(protocol["arguments"]["run_dir"])
    atomic_json(run / "protocol.json", protocol)
    rows = []
    for direction in args.directions:
        source_power, target_power = parse_direction(direction)
        source, target = data[source_power], data[target_power]
        for seed in args.seeds:
            base_path = run / "source_models" / f"{source_power}_seed{seed}.pth"
            print(f"SOURCE {source_power} seed={seed}", flush=True)
            base, _ = source_pretrain(source, seed, device, args, base_path)
            fisher = None
            if "ewc" in args.methods:
                fisher = empirical_fisher(
                    base, source, device, args,
                    run / "fisher" / f"{source_power}_seed{seed}.pth",
                )
            for method in args.methods:
                stem = f"{direction}_{method}_seed{seed}"
                json_path = run / "json" / f"{stem}.json"
                if json_path.exists():
                    saved = json.loads(json_path.read_text(encoding="utf-8")); rows.append(saved)
                    print(f"SKIP {stem}", flush=True); continue
                print(f"RUN {stem}", flush=True)
                teacher = copy.deepcopy(base).eval()
                for parameter in teacher.parameters(): parameter.requires_grad = False
                model = copy.deepcopy(base)
                history = adapt(model, teacher, source, target, method, device, args, fisher)
                criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
                tests = {domain: evaluate(model, dataset, "test", device, criterion)
                         for domain, dataset in (("source", source), ("target", target))}
                source_accuracy = tests["source"]["accuracy"]
                target_accuracy = tests["target"]["accuracy"]
                checkpoint = run / "models" / f"{stem}.pth"; checkpoint.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "model_state": state(model), "architecture": "CorrectedCrossViT",
                    "model_config": {"dim": args.dim, "heads": args.heads, "depth": args.depth,
                                     "dropout": args.dropout},
                    "direction": direction, "method": method, "method_config": CONFIGS[method],
                    "seed": seed, "single_shared_model": True,
                    "target_labels_used_for_training": method not in {"source_only", "dann", "mmd", "pseudo"},
                }
                torch.save(payload, checkpoint)
                digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                row = {
                    "direction": direction, "source_power": source_power, "target_power": target_power,
                    "method": method, "seed": seed, "source_accuracy": source_accuracy,
                    "target_accuracy": target_accuracy,
                    "balance_score": balance_score(source_accuracy, target_accuracy),
                    "worst_domain_accuracy": worst_domain_accuracy(source_accuracy, target_accuracy),
                    "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
                    "target_labels_used_for_training": payload["target_labels_used_for_training"],
                }
                atomic_json(json_path, row); rows.append(row)
                plot_curves(history, run / "visualizations" / "training_curves" / f"{stem}.png", stem)
                plot_confusions(tests, run / "visualizations" / "test_confusion" / f"{stem}.png", stem)
                atomic_json(run / "partial_summary.json", {"completed": len(rows), "runs": rows})
                print(f"  TEST source={source_accuracy:.2f} target={target_accuracy:.2f} "
                      f"BS={row['balance_score']:.2f} WDA={row['worst_domain_accuracy']:.2f}", flush=True)
                if device.type == "cuda": torch.cuda.empty_cache()
    aggregated = aggregate(rows)
    write_csv(run / "all_runs.csv", rows)
    write_csv(run / "aggregated_results.csv", aggregated)
    atomic_json(run / "summary.json", {"protocol": protocol, "runs": rows, "aggregated": aggregated})
    print(f"COMPLETE runs={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
