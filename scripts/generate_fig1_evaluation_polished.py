from pathlib import Path
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "result_upgrade" / "crossvit_locked_final_20260828" / "aggregated_results.csv"
OUT_DIR = (
    ROOT
    / "PHM_会议论文_中英文与图"
    / "revision_20260828_v14_reviewer_consistency"
    / "figures"
)
OUT_STEM = OUT_DIR / "fig1_evaluation_polished_latest"


ORDER = ["1.0kW_to_3.0kW", "1.0kW_to_1.5kW", "1.5kW_to_3.0kW"]
DIRECTION_LABELS = ["1.0 to 3.0 kW", "1.0 to 1.5 kW", "1.5 to 3.0 kW"]

NAVY = "#16324F"
MUTED = "#6B7785"
TRACK = "#DCE3EA"
PANEL = "#F7F9FC"
SOURCE = "#3F73B8"
TARGET = "#E88A32"
BS = "#2F9461"
WDA = "#B84E62"


def load_rows():
    with CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = {row["direction"]: row for row in csv.DictReader(handle)}
    return [rows[key] for key in ORDER]


def value(row, key):
    return float(row[key])


def map_value(number, x0=0.185, x1=0.635, low=75.0, high=100.0):
    return x0 + (number - low) / (high - low) * (x1 - x0)


def draw_metric(ax, y, short_label, mean, sd, color):
    x0, x1 = 0.185, 0.635
    ax.text(0.095, y, short_label, fontsize=7.6, fontweight="bold", color=color, va="center")
    ax.plot([x0, x1], [y, y], color=TRACK, lw=2.0, solid_capstyle="round", zorder=1)
    endpoint = map_value(mean)
    ax.plot([x0, endpoint], [y, y], color=color, lw=3.1, solid_capstyle="round", zorder=2)
    ax.scatter([endpoint], [y], s=25, color=color, edgecolor="white", linewidth=0.7, zorder=3)
    ax.text(
        0.685,
        y,
        f"{mean:.1f} ± {sd:.1f}",
        fontsize=7.35,
        fontweight="semibold",
        color="#263746",
        ha="left",
        va="center",
    )


def draw_panel(ax, y0, height, title, left_name, right_name, left_color, right_color, rows, keys):
    card = FancyBboxPatch(
        (0.045, y0),
        0.91,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        linewidth=0.85,
        edgecolor="#D6DEE7",
        facecolor=PANEL,
    )
    ax.add_patch(card)

    top = y0 + height
    ax.text(0.075, top - 0.052, title, fontsize=9.6, fontweight="bold", color=NAVY, va="center")
    ax.scatter([0.605], [top - 0.052], s=20, color=left_color, edgecolor="none")
    ax.text(0.63, top - 0.052, left_name, fontsize=6.7, color=MUTED, va="center")
    ax.scatter([0.775], [top - 0.052], s=20, color=right_color, edgecolor="none")
    ax.text(0.80, top - 0.052, right_name, fontsize=6.7, color=MUTED, va="center")
    ax.plot([0.075, 0.925], [top - 0.082, top - 0.082], color="#DCE3EA", lw=0.7)

    row_top = top - 0.122
    row_step = 0.096
    for index, (row, direction) in enumerate(zip(rows, DIRECTION_LABELS)):
        y_direction = row_top - index * row_step
        method = row["method"].capitalize()
        ax.text(0.078, y_direction, direction, fontsize=7.35, fontweight="bold", color="#263746", va="center")
        ax.text(0.925, y_direction, method, fontsize=6.35, color=MUTED, ha="right", va="center")

        left_mean = value(row, keys[0])
        left_sd = value(row, keys[1])
        right_mean = value(row, keys[2])
        right_sd = value(row, keys[3])
        draw_metric(ax, y_direction - 0.030, left_name[0], left_mean, left_sd, left_color)
        draw_metric(ax, y_direction - 0.058, right_name[0], right_mean, right_sd, right_color)

        if index < 2:
            divider_y = y_direction - 0.079
            ax.plot([0.075, 0.925], [divider_y, divider_y], color="#E6EBF0", lw=0.65)


def main():
    rows = load_rows()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )

    fig = plt.figure(figsize=(3.2, 5.45), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.055, 0.967, "FINAL EVALUATION", fontsize=13.0, fontweight="bold", color=NAVY, va="top")
    ax.text(
        0.055,
        0.925,
        "Locked configurations  |  seeds 42 and 123",
        fontsize=6.9,
        color=MUTED,
        va="top",
    )

    draw_panel(
        ax,
        0.505,
        0.385,
        "Dual-domain accuracy",
        "Source",
        "Target",
        SOURCE,
        TARGET,
        rows,
        (
            "source_accuracy_mean",
            "source_accuracy_sd",
            "target_accuracy_mean",
            "target_accuracy_sd",
        ),
    )
    draw_panel(
        ax,
        0.075,
        0.385,
        "Balance metrics",
        "BS",
        "WDA",
        BS,
        WDA,
        rows,
        (
            "balance_score_mean",
            "balance_score_sd",
            "worst_domain_accuracy_mean",
            "worst_domain_accuracy_sd",
        ),
    )

    ax.text(
        0.5,
        0.034,
        "Mean ± sample SD (%)  |  progress scale: 75-100%",
        fontsize=6.15,
        color=MUTED,
        ha="center",
        va="center",
    )

    pdf_metadata = {
        "Title": "Polished narrow final evaluation summary for Fig. 1",
        "Subject": f"Generated from {CSV_PATH.as_posix()}",
    }
    svg_metadata = {
        "Title": "Polished narrow final evaluation summary for Fig. 1",
        "Description": f"Generated from {CSV_PATH.as_posix()}",
    }
    fig.savefig(OUT_STEM.with_suffix(".pdf"), metadata=pdf_metadata)
    fig.savefig(OUT_STEM.with_suffix(".svg"), metadata=svg_metadata)
    fig.savefig(OUT_STEM.with_suffix(".png"), dpi=450)
    plt.close(fig)

    for suffix in (".pdf", ".svg", ".png"):
        print(OUT_STEM.with_suffix(suffix))


if __name__ == "__main__":
    main()
