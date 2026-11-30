#!/usr/bin/env python3
"""Regenerate result figures used by the organized v18 paper."""

from __future__ import annotations

import runpy
from pathlib import Path


SNAPSHOT = (
    Path(__file__).resolve().parent.parent
    / "00_论文项目_整理版_20260831"
    / "02_论文直接相关代码"
    / "scripts"
    / "regenerate_consistency_figures.py"
)


if __name__ == "__main__":
    runpy.run_path(str(SNAPSHOT), run_name="__main__")

