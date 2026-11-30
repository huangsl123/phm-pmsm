from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "result_upgrade" / "crossvit_locked_final_20260828" / "aggregated_results.csv"
OUT_DIR = (
    ROOT
    / "PHM_会议论文_中英文与图"
    / "revision_20260828_v14_reviewer_consistency"
    / "figures"
)
OUT_STEM = OUT_DIR / "fig1_evaluation_narrow_latest"


ORDER = ["1.0kW_to_3.0kW", "1.0kW_to_1.5kW", "1.5kW_to_3.0kW"]
LABELS = ["1.0 to 3.0", "1.0 to 1.5", "1.5 to 3.0"]

COLORS = {
    "source": "#3B6FB6",
    "target": "#E67E22",
    "bs": "#2E8B57",
    "wda": "#B04A5A",
}


def add_pair(ax, y, left, right, left_sd, right_sd, left_label, right_label, colors):
    offset = 0.13
    ax.hlines(y, min(left, right), max(left, right), color="#B8B8B8", lw=1.1, zorder=1)
    ax.errorbar(
        left,
        y + offset,
        xerr=left_sd,
        fmt="o",
        ms=5.0,
        color=colors[0],
        ecolor=colors[0],
        elinewidth=1.0,
        capsize=2.1,
        capthick=0.9,
        label=left_label,
        zorder=3,
    )
    ax.errorbar(
        right,
        y - offset,
        xerr=right_sd,
        fmt="s",
        ms=4.8,
        color=colors[1],
        ecolor=colors[1],
        elinewidth=1.0,
        capsize=2.1,
        capthick=0.9,
        label=right_label,
        zorder=3,
    )
    ax.text(left + 0.35, y + offset, f"{left:.1f}", va="center", ha="left", fontsize=7.2, color=colors[0])
    ax.text(right + 0.35, y - offset, f"{right:.1f}", va="center", ha="left", fontsize=7.2, color=colors[1])


def style_axis(ax, title, xlabel, xlim):
    ax.set_title(title, fontsize=10.0, fontweight="bold", y=1.13, pad=0)
    ax.set_xlim(*xlim)
    ax.set_yticks(range(3), LABELS)
    ax.set_ylim(2.45, -0.62)
    ax.set_xlabel(xlabel, fontsize=7.8, labelpad=4)
    ax.tick_params(axis="x", labelsize=7.2, length=3)
    ax.tick_params(axis="y", labelsize=8.0, length=0, pad=5)
    ax.xaxis.grid(True, color="#D9D9D9", linewidth=0.65, alpha=0.8)
    ax.yaxis.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#777777")
    ax.spines["bottom"].set_color("#777777")


def main():
    df = pd.read_csv(CSV_PATH).set_index("direction").loc[ORDER]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(3.15, 5.05), constrained_layout=False)
    fig.patch.set_facecolor("white")

    for y, (_, row) in enumerate(df.iterrows()):
        add_pair(
            axes[0],
            y,
            row.source_accuracy_mean,
            row.target_accuracy_mean,
            row.source_accuracy_sd,
            row.target_accuracy_sd,
            "Source",
            "Target",
            (COLORS["source"], COLORS["target"]),
        )
        add_pair(
            axes[1],
            y,
            row.balance_score_mean,
            row.worst_domain_accuracy_mean,
            row.balance_score_sd,
            row.worst_domain_accuracy_sd,
            "BS",
            "WDA",
            (COLORS["bs"], COLORS["wda"]),
        )

    style_axis(axes[0], "Source / Target Accuracy", "Mean accuracy (%)", (77.5, 99.5))
    style_axis(axes[1], "Balance Score / WDA", "Mean score (%)", (77.5, 94.5))

    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(
            unique.values(),
            unique.keys(),
            loc="upper center",
            bbox_to_anchor=(0.5, 1.035),
            ncol=2,
            frameon=False,
            fontsize=7.2,
            handletextpad=0.4,
            columnspacing=1.0,
        )

    fig.subplots_adjust(left=0.29, right=0.98, top=0.90, bottom=0.08, hspace=0.64)
    pdf_metadata = {
        "Title": "Narrow final evaluation summary for Fig. 1",
        "Subject": f"Generated from {CSV_PATH.as_posix()}",
    }
    svg_metadata = {
        "Title": "Narrow final evaluation summary for Fig. 1",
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
