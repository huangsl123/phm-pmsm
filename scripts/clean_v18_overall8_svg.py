#!/usr/bin/env python3
"""Remove the single draw.io placeholder text from the v18 SVG copy."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PATH = (
    ROOT
    / "PHM_会议论文_中英文与图"
    / "revision_20260829_v18_three_direction_confusion"
    / "figures"
    / "overall8_drawio.svg"
)


def main() -> None:
    text = PATH.read_text(encoding="utf-8")
    replacements = {
        "value=&quot;Text&quot;": "value=&quot;&quot;",
        ">Text</div>": "></div>",
        ">Text</text>": "></text>",
    }
    counts = {old: text.count(old) for old in replacements}
    if counts != {"value=&quot;Text&quot;": 1, ">Text</div>": 1, ">Text</text>": 1}:
        raise ValueError(f"unexpected placeholder structure: {counts}")
    for old, new in replacements.items():
        text = text.replace(old, new)
    PATH.write_text(text, encoding="utf-8")
    print(PATH)


if __name__ == "__main__":
    main()
