#!/usr/bin/env python3
"""Recover and plot exact pooled confusion matrices from locked GPU PNG records."""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "result_upgrade").is_dir() and (parent / "datasets").is_dir()
)
RUN = ROOT / "result_upgrade" / "crossvit_locked_final_20260828"
PLOTS = RUN / "visualizations" / "test_confusion"
OUT = (
    ROOT
    / "00_论文项目_整理版_20260831"
    / "01_最终论文"
    / "英文论文_v18_最终修订"
    / "figures"
)
LABELS = ["H"] + [f"IC-{x}" for x in (6, 5, 4, 3, 2, 1, 0.5)] + [
    f"IT-{x}" for x in (6, 5, 4, 3, 2, 1, 0.5)
]
DIRECTIONS = [
    ("1.0kW_to_3.0kW", "distill", "1.0→3.0 kW", "Distill"),
    ("1.0kW_to_1.5kW", "replay", "1.0→1.5 kW", "Replay"),
    ("1.5kW_to_3.0kW", "replay", "1.5→3.0 kW", "Replay"),
]
# Pixel bounds of the two imshow axes in every archived 3013 x 1331 record.
BOUNDS = {"source": (128, 1213, 118, 1206), "target": (1734, 2822, 118, 1206)}


def solve_row(rgb: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Find the minimum-color-error integer row constrained to sum to 103."""
    costs = ((rgb[:, None, :] - colors[None, :, :]) ** 2).sum(axis=2)
    infinity = 1e30
    dp = np.full((16, 104), infinity)
    previous = np.full((16, 104), -1, dtype=np.int64)
    dp[0, 0] = 0.0
    for column in range(15):
        for subtotal in range(104):
            if dp[column, subtotal] >= infinity:
                continue
            counts = np.arange(104 - subtotal)
            candidates = dp[column, subtotal] + costs[column, counts]
            destinations = subtotal + counts
            better = candidates < dp[column + 1, destinations]
            dp[column + 1, destinations[better]] = candidates[better]
            previous[column + 1, destinations[better]] = counts[better]
    result = np.zeros(15, dtype=np.int64)
    subtotal = 103
    for column in range(15, 0, -1):
        result[column - 1] = previous[column, subtotal]
        subtotal -= result[column - 1]
    if subtotal != 0:
        raise ValueError("failed to recover a 103-sample confusion row")
    return result


def recover_matrix(path: Path, domain: str, colors: np.ndarray) -> np.ndarray:
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    if image.shape != (1331, 3013, 3):
        raise ValueError(f"unexpected locked PNG dimensions: {path} {image.shape}")
    left, right, top, bottom = BOUNDS[domain]
    matrix = np.zeros((15, 15), dtype=np.int64)
    for row in range(15):
        samples = []
        for column in range(15):
            x = round(left + (column + 0.23) * (right - left) / 15)
            y = round(top + (row + 0.23) * (bottom - top) / 15)
            samples.append(image[y, x])
        matrix[row] = solve_row(np.asarray(samples), colors)
    if not np.all(matrix.sum(axis=1) == 103):
        raise ValueError(f"invalid recovered row total: {path} {domain}")
    return matrix


def load_locked() -> dict[tuple[str, str], np.ndarray]:
    with (RUN / "all_runs.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    logged = {
        (row["direction"], row["method"], int(row["seed"])): row for row in rows
    }
    cmap = plt.get_cmap("Blues")
    colors = np.asarray([np.asarray(cmap(count / 103))[:3] * 255 for count in range(104)])
    pooled: dict[tuple[str, str], np.ndarray] = {}
    for direction, method, _, _ in DIRECTIONS:
        for domain in ("source", "target"):
            matrices = []
            for seed in (42, 123):
                path = PLOTS / f"{direction}_{method}_seed{seed}.png"
                matrix = recover_matrix(path, domain, colors)
                reconstructed = 100.0 * np.trace(matrix) / matrix.sum()
                expected = float(logged[(direction, method, seed)][f"{domain}_accuracy"])
                if not np.isclose(reconstructed, expected, atol=1e-12):
                    raise ValueError(
                        f"{path.name}/{domain}: {reconstructed} does not match {expected}"
                    )
                matrices.append(matrix)
            pooled[(direction, domain)] = matrices[0] + matrices[1]
    return pooled


def write_data(pooled: dict[tuple[str, str], np.ndarray]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "fig_crossvit_all_directions_confusion_data.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["direction", "method", "domain", "true_class", "predicted_class", "count", "row_percent"]
        )
        methods = {direction: method for direction, method, _, _ in DIRECTIONS}
        for (direction, domain), counts in pooled.items():
            percentages = 100.0 * counts / counts.sum(axis=1, keepdims=True)
            for row, true_label in enumerate(LABELS):
                for column, predicted_label in enumerate(LABELS):
                    writer.writerow(
                        [
                            direction,
                            methods[direction],
                            domain,
                            true_label,
                            predicted_label,
                            int(counts[row, column]),
                            f"{percentages[row, column]:.6f}",
                        ]
                    )


def plot_all(pooled: dict[tuple[str, str], np.ndarray]) -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    # The paper places this figure at full text width.  A 13-inch source width
    # keeps axis titles and class tick labels close to 8 pt after LaTeX scaling;
    # the former 18-inch canvas made them unnecessarily small in the final PDF.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    fig.subplots_adjust(left=0.052, right=0.92, bottom=0.075, top=0.95, wspace=0.20, hspace=0.36)
    panel = 0
    image = None
    for row, domain in enumerate(("source", "target")):
        for column, (direction, _, display, method_display) in enumerate(DIRECTIONS):
            panel += 1
            axis = axes[row, column]
            counts = pooled[(direction, domain)]
            matrix = 100.0 * counts / counts.sum(axis=1, keepdims=True)
            image = axis.imshow(matrix, vmin=0, vmax=100, cmap="Blues", aspect="equal")
            axis.set_title(
                f"({chr(96 + panel)}) {display}, {method_display} - {domain.title()}",
                fontsize=17,
                fontweight="bold",
                pad=9,
            )
            axis.set_xticks(range(15), LABELS, rotation=48, ha="right", rotation_mode="anchor")
            axis.set_yticks(range(15), LABELS)
            axis.tick_params(axis="both", labelsize=14.5, length=0, pad=4)
            # Shared-by-position labels avoid repeating six large labels and
            # keep the two panel rows separated at the final paper scale.
            if row == 1:
                axis.set_xlabel("Predicted class", fontsize=16, labelpad=7)
            if column == 0:
                axis.set_ylabel("True class", fontsize=16, labelpad=7)
            axis.set_xticks(np.arange(-0.5, 15, 1), minor=True)
            axis.set_yticks(np.arange(-0.5, 15, 1), minor=True)
            axis.grid(which="minor", color="white", linewidth=0.8)
            axis.tick_params(which="minor", bottom=False, left=False)
            for true_index in range(15):
                for pred_index in range(15):
                    value = matrix[true_index, pred_index]
                    if value < 0.5:
                        continue
                    axis.text(
                        pred_index,
                        true_index,
                        f"{value:.1f}",
                        ha="center",
                        va="center",
                        fontsize=10,
                        color="white" if value >= 52 else "#172B3A",
                    )
    colorbar_axis = fig.add_axes([0.94, 0.17, 0.015, 0.66])
    colorbar = fig.colorbar(image, cax=colorbar_axis, ticks=[0, 20, 40, 60, 80, 100])
    colorbar.ax.tick_params(labelsize=14)
    colorbar.set_label("Row-normalized (%)", fontsize=16, labelpad=12)
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "fig_crossvit_all_directions_confusion"
    save_kwargs = {"facecolor": "white", "bbox_inches": "tight", "pad_inches": 0.03}
    fig.savefig(stem.with_suffix(".pdf"), **save_kwargs)
    fig.savefig(stem.with_suffix(".svg"), **save_kwargs)
    fig.savefig(stem.with_suffix(".png"), dpi=180, **save_kwargs)
    plt.close(fig)


def main() -> None:
    pooled = load_locked()
    write_data(pooled)
    plot_all(pooled)
    for direction, method, _, _ in DIRECTIONS:
        for domain in ("source", "target"):
            counts = pooled[(direction, domain)]
            accuracy = 100.0 * np.trace(counts) / counts.sum()
            print(direction, method, domain, f"n={counts.sum()} accuracy={accuracy:.12f}")


if __name__ == "__main__":
    main()
