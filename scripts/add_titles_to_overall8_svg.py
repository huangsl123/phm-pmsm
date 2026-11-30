#!/usr/bin/env python3
"""Add publication subtitles to the two evaluation plots in overall8 SVG."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "PHM_会议论文_中英文与图" / "overall8.drawio.svg"
OUTPUT = (
    ROOT
    / "PHM_会议论文_中英文与图"
    / "revision_20260829_v16_fig1_overall8"
    / "figures"
    / "overall8_drawio_titled.svg"
)

MARKER = "fig1-evaluation-subtitles"
SUBTITLES = f"""
<g id="{MARKER}" fill="#3d393d" font-family="Arial Narrow, Arial, sans-serif"
   font-size="16px" font-weight="700" text-anchor="middle">
  <text x="1782.5" y="184">(a) Target-domain confusion matrix</text>
  <text x="1782.5" y="530">(b) Cross-direction BS and WDA</text>
</g>
"""


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    if MARKER in text:
        raise ValueError("source SVG already contains the evaluation subtitles")
    closing = text.rfind("</svg>")
    if closing < 0:
        raise ValueError("invalid SVG: missing closing tag")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text[:closing] + SUBTITLES + text[closing:], encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
