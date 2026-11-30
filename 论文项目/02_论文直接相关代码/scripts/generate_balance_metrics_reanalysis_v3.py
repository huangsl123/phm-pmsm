#!/usr/bin/env python3
"""Reanalyse completed experiments with canonical dual-domain metrics.

For every seed/run:
  Balance Score = 2 * source_accuracy * target_accuracy
                  / (source_accuracy + target_accuracy)
  Worst-domain Accuracy = min(source_accuracy, target_accuracy)

Both metrics are then summarized with the arithmetic mean and sample standard
deviation across fixed seeds.  Existing models are not retrained or reselected:
their historical validation locking rule is retained explicitly in the output.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from balance_metrics import balance_score, worst_domain_accuracy


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result_upgrade" / "paper_revision_balance_metrics_v3_20260827"


def _sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def aggregate(values: list[tuple[float, float]]) -> dict:
    source = [pair[0] for pair in values]
    target = [pair[1] for pair in values]
    balance = [balance_score(*pair) for pair in values]
    worst = [worst_domain_accuracy(*pair) for pair in values]
    return {
        "runs": [
            {
                "source_accuracy": source_value,
                "target_accuracy": target_value,
                "balance_score": balance_score(source_value, target_value),
                "worst_domain_accuracy": worst_domain_accuracy(source_value, target_value),
            }
            for source_value, target_value in values
        ],
        "source_mean": statistics.mean(source),
        "source_sample_std": _sample_std(source),
        "target_mean": statistics.mean(target),
        "target_sample_std": _sample_std(target),
        "balance_score_mean": statistics.mean(balance),
        "balance_score_sample_std": _sample_std(balance),
        "worst_domain_accuracy_mean": statistics.mean(worst),
        "worst_domain_accuracy_sample_std": _sample_std(worst),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "metric_definitions": {
            "balance_score": "BS_i = 2*A_source_i*A_target_i/(A_source_i+A_target_i)",
            "worst_domain_accuracy": "WDA_i = min(A_source_i, A_target_i)",
            "zero_convention": "BS_i = 0 when A_source_i + A_target_i = 0",
        },
        "aggregation": "compute both metrics per seed, then report mean and sample standard deviation",
        "historical_selection_rule": (
            "completed V5/V7/V8 and paper-revision models were locked by maximum mean validation "
            "Worst-domain Accuracy, with validation target/mean accuracy as the recorded tie-break; "
            "test metrics are reporting-only"
        ),
        "selection_rule": (
            "retain the completed experiments' maximum mean validation Worst-domain Accuracy lock; "
            "their recorded validation secondary criterion resolves ties; test metrics are never used"
        ),
        "primary_1.0kW_to_3.0kW": {},
        "additional_directions": {},
        "semisupervised": {},
    }

    primary = summary["primary_1.0kW_to_3.0kW"]
    primary["source_only"] = aggregate([
        (87.3202614379085, 6.405228758169935),
        (85.09803921568627, 5.882352941176471),
    ])

    with (ROOT / "result_upgrade/paper_revision_baselines_20260827/summary.json").open() as stream:
        baseline = json.load(stream)
    for method in ("fine_tune", "freeze_input"):
        rows = [row for row in baseline["runs"] if row["method"] == method]
        primary[method] = aggregate([(row["source_accuracy"], row["target_accuracy"]) for row in rows])
        primary[method]["historical_validation_worst_domain"] = [
            row["validation_worst_domain"] for row in rows
        ]

    with (ROOT / "result_upgrade/exp3_v6_unsupervised_20260817_180019/summary.json").open() as stream:
        v6 = json.load(stream)
    for method in ("dann", "mmd", "pseudo"):
        rows = [row for row in v6["prelocked_tests"] if row["method"] == method]
        primary[method] = aggregate([
            (row["results"]["source"]["accuracy"], row["results"]["target"]["accuracy"])
            for row in rows
        ])
        primary[method]["selection_note"] = (
            "parameters fixed before training; target labels were not used for selection"
        )

    with (ROOT / "result_upgrade/exp3_v7_supervised_20260817_181816/summary.json").open() as stream:
        v7 = json.load(stream)
    for method in ("lwf", "distill", "ewc", "replay"):
        rows = [row for row in v7["tests"] if row["method"] == method]
        primary[method] = aggregate([(row["source_accuracy"], row["target_accuracy"]) for row in rows])
        primary[method]["historical_locked_validation_wda_mean"] = v7["locked"][method]["minimum_val_mean"]
        primary[method]["locked_config"] = v7["locked"][method]["config"]

    with (ROOT / "result_upgrade/paper_revision_multidirection_20260827/summary.json").open() as stream:
        directions = json.load(stream)
    for name, content in directions["directions"].items():
        rows = [row for row in content["runs"] if row["stage"] == "replay"]
        item = aggregate([(row["source_accuracy"], row["target_accuracy"]) for row in rows])
        item["historical_validation_worst_domain"] = [row["validation_worst_domain"] for row in rows]
        item["locked_config"] = content["locked_config"]
        summary["additional_directions"][name] = item

    with (ROOT / "result_upgrade/exp3_v8_semisupervised_20260817_183259/summary.json").open() as stream:
        v8 = json.load(stream)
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

    with (OUT / "balance_metrics_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    with (OUT / "primary_balance_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "method", "source_mean", "source_sample_std", "target_mean", "target_sample_std",
            "balance_score_mean", "balance_score_sample_std",
            "worst_domain_accuracy_mean", "worst_domain_accuracy_sample_std",
        ])
        for method, item in primary.items():
            writer.writerow([
                method,
                item["source_mean"], item["source_sample_std"],
                item["target_mean"], item["target_sample_std"],
                item["balance_score_mean"], item["balance_score_sample_std"],
                item["worst_domain_accuracy_mean"], item["worst_domain_accuracy_sample_std"],
            ])

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
