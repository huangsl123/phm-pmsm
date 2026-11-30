#!/usr/bin/env python3
"""Canonical dual-domain metrics used by the revised PMSM experiments.

Accuracies may be expressed either as fractions or percentages, but both inputs
must use the same scale.  Metrics are computed per seed before aggregation.
"""

from __future__ import annotations


def balance_score(source_accuracy: float, target_accuracy: float) -> float:
    """Return the equal-weight harmonic mean of source and target accuracy."""
    source = float(source_accuracy)
    target = float(target_accuracy)
    if source < 0.0 or target < 0.0:
        raise ValueError("accuracies must be non-negative")
    denominator = source + target
    return 0.0 if denominator == 0.0 else 2.0 * source * target / denominator


def worst_domain_accuracy(source_accuracy: float, target_accuracy: float) -> float:
    """Return the lower of source-domain and target-domain accuracy."""
    source = float(source_accuracy)
    target = float(target_accuracy)
    if source < 0.0 or target < 0.0:
        raise ValueError("accuracies must be non-negative")
    return min(source, target)
