#!/usr/bin/env python3
"""Re-express completed corrected experiments with one Balance Score definition.

BalanceScore is computed per run as min(source accuracy, target accuracy).
Validation BalanceScore is used for supervised configuration/checkpoint selection;
test BalanceScore is descriptive and is evaluated only after the lock.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result_upgrade" / "paper_revision_balance_score_v2_20260827"


def aggregate(values: list[tuple[float, float]]) -> dict:
    source = [pair[0] for pair in values]
    target = [pair[1] for pair in values]
    balance = [min(pair) for pair in values]
    return {
        "runs": [
            {"source_accuracy": s, "target_accuracy": t, "balance_score": min(s, t)}
            for s, t in values
        ],
        "source_mean": statistics.mean(source),
        "source_sample_std": statistics.stdev(source),
        "target_mean": statistics.mean(target),
        "target_sample_std": statistics.stdev(target),
        "balance_score_mean": statistics.mean(balance),
        "balance_score_sample_std": statistics.stdev(balance),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "definition": "BalanceScore_i = min(A_source_i, A_target_i)",
        "aggregation": "mean and sample standard deviation over fixed seeds",
        "selection_rule": (
            "maximize mean validation BalanceScore; if tied, maximize mean of source and target "
            "validation accuracy; test BalanceScore is reporting-only"
        ),
        "primary_1.0kW_to_3.0kW": {},
        "additional_directions": {},
        "semisupervised": {},
    }

    primary = summary["primary_1.0kW_to_3.0kW"]
    # Deterministic source-only re-evaluation under the same standardized V7 inputs.
    primary["source_only"] = aggregate([
        (87.3202614379085, 6.405228758169935),
        (85.09803921568627, 5.882352941176471),
    ])

    baseline = json.load(open(ROOT / "result_upgrade/paper_revision_baselines_20260827/summary.json"))
    for method in ("fine_tune", "freeze_input"):
        rows = [row for row in baseline["runs"] if row["method"] == method]
        primary[method] = aggregate([(row["source_accuracy"], row["target_accuracy"]) for row in rows])
        primary[method]["validation_balance_scores"] = [row["validation_worst_domain"] for row in rows]

    v6 = json.load(open(ROOT / "result_upgrade/exp3_v6_unsupervised_20260817_180019/summary.json"))
    for method in ("dann", "mmd", "pseudo"):
        rows = [row for row in v6["prelocked_tests"] if row["method"] == method]
        primary[method] = aggregate([
            (row["results"]["source"]["accuracy"], row["results"]["target"]["accuracy"])
            for row in rows
        ])
        primary[method]["selection_note"] = "parameter fixed before training; target labels not used for selection"

    v7 = json.load(open(ROOT / "result_upgrade/exp3_v7_supervised_20260817_181816/summary.json"))
    for method in ("lwf", "distill", "ewc", "replay"):
        rows = [row for row in v7["tests"] if row["method"] == method]
        primary[method] = aggregate([(row["source_accuracy"], row["target_accuracy"]) for row in rows])
        primary[method]["locked_validation_balance_score_mean"] = v7["locked"][method]["minimum_val_mean"]
        primary[method]["locked_config"] = v7["locked"][method]["config"]

    directions = json.load(open(ROOT / "result_upgrade/paper_revision_multidirection_20260827/summary.json"))
    for name, content in directions["directions"].items():
        rows = [row for row in content["runs"] if row["stage"] == "replay"]
        item = aggregate([(row["source_accuracy"], row["target_accuracy"]) for row in rows])
        item["validation_balance_scores"] = [row["validation_worst_domain"] for row in rows]
        item["locked_config"] = content["locked_config"]
        summary["additional_directions"][name] = item

    v8 = json.load(open(ROOT / "result_upgrade/exp3_v8_semisupervised_20260817_183259/summary.json"))
    for fraction in (0.05, 0.10, 0.20, 0.30, 0.40):
        key = f"{fraction:.2f}"
        summary["semisupervised"][key] = {}
        for method in ("labeled_only", "fixmatch"):
            rows = [
                row for row in v8["tests"]
                if abs(float(row["labeled_fraction"]) - fraction) < 1e-9 and row["method"] == method
            ]
            summary["semisupervised"][key][method] = aggregate([
                (row["source_accuracy"], row["target_accuracy"]) for row in rows
            ])

    with (OUT / "balance_score_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    with (OUT / "primary_balance_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "method", "source_mean", "source_sample_std", "target_mean", "target_sample_std",
            "balance_score_mean", "balance_score_sample_std",
        ])
        for method, item in primary.items():
            writer.writerow([
                method,
                item["source_mean"], item["source_sample_std"],
                item["target_mean"], item["target_sample_std"],
                item["balance_score_mean"], item["balance_score_sample_std"],
            ])

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
