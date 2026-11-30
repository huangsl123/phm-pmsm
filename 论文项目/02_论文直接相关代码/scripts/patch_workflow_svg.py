#!/usr/bin/env python3
"""Apply terminology and arrow-style fixes inside the draw.io workflow SVG."""

from __future__ import annotations

import base64
import re
from pathlib import Path


PATH = Path(__file__).resolve().parent / "figures" / "overall8_drawio.svg"


def patch_embedded_svg(match: re.Match[str]) -> str:
    prefix, payload = match.groups()
    decoded = base64.b64decode(payload).decode("utf-8")
    revised = decoded
    replacements = {
        "1.0-&gt;3.0": "1.0→3.0",
        "1.0-&gt;1.5": "1.0→1.5",
        "1.5-&gt;3.0": "1.5→3.0",
        "1.0->3.0": "1.0→3.0",
        "1.0->1.5": "1.0→1.5",
        "1.5->3.0": "1.5→3.0",
    }
    for old, new in replacements.items():
        revised = revised.replace(old, new)
    if revised == decoded:
        return match.group(0)
    return prefix + base64.b64encode(revised.encode("utf-8")).decode("ascii")


def main() -> None:
    text = PATH.read_text(encoding="utf-8")
    text = text.replace("Learn stable", "Retain")
    text = text.replace("discriminative", "")
    text = text.replace("fault knowledge", "source-domain features")
    text = text.replace("1.0-to-3.0 kW", "1.0→3.0 kW")
    pattern = re.compile(r"(data:image/svg\+xml,)([A-Za-z0-9+/=]+)")
    text, count = pattern.subn(patch_embedded_svg, text)
    PATH.write_text(text, encoding="utf-8")
    print(f"Patched {PATH}; inspected {count} embedded SVG images")


if __name__ == "__main__":
    main()
