#!/usr/bin/env python3
"""Audit the v13 papers and edge-aligned, untouched original-vector Fig. 1."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "PHM_会议论文_中英文与图/revision_20260828_v13_fig1_edge_aligned"
STEM = "PHM-Jinan2026_Huang_AntiForgettingTransfer_FINAL_"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def command(*args: str) -> str:
    return subprocess.check_output(args, text=True, errors="replace")


def main() -> None:
    checks: dict[str, bool] = {}
    texts: dict[str, str] = {}
    tex_sources: dict[str, str] = {}
    metadata: dict[str, dict[str, str | int]] = {}

    for lang in ("EN", "CN"):
        tex = OUT / f"{STEM}{lang}_v13.tex"
        pdf = OUT / f"{STEM}{lang}_v13.pdf"
        tex_sources[lang] = tex.read_text(encoding="utf-8")
        texts[lang] = command("pdftotext", "-layout", str(pdf), "-")
        info = command("pdfinfo", str(pdf))
        pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1))
        metadata[lang] = {"pages": pages, "page_size": "Letter 612 x 792 pt"}
        checks[f"{lang}_pdf_exists"] = pdf.is_file() and pdf.stat().st_size > 100_000
        checks[f"{lang}_letter_paper"] = "612 x 792 pts (letter)" in info
        checks[f"{lang}_ieee_conference_two_column"] = (
            r"\documentclass[conference,letterpaper]{IEEEtran}" in tex_sources[lang]
            and "onecolumn" not in tex_sources[lang]
        )
        checks[f"{lang}_fig1_spans_two_columns"] = bool(
            re.search(
                r"\\begin\{figure\*\}.*?width=\\textwidth,trim=48\.24pt 1\.44pt 0pt 8\.88pt,clip.*?fig1_original_framework\.pdf",
                tex_sources[lang],
                re.S,
            )
        )
        checks[f"{lang}_author_order_preserved"] = all(
            tex_sources[lang].find(name) < tex_sources[lang].find(next_name)
            for name, next_name in zip(
                ("Shilang Huang", "Zhenning Li", "Ruiguan Lin"),
                ("Zhenning Li", "Ruiguan Lin", "Ai He"),
            )
        )
        checks[f"{lang}_bs_wda_present"] = all(
            token in tex_sources[lang] for token in ("BS_i", "WDA_i", "\\min")
        )
        checks[f"{lang}_final_values_present"] = all(
            token in texts[lang]
            for token in ("84.69", "89.45", "85.83", "89.94", "92.59", "84.72", "86.95", "87.81", "88.48")
        )

    checks["EN_plus_minus_explained"] = all(
        phrase in texts["EN"]
        for phrase in ("plus or minus the sample standard deviation", "not a confidence interval")
    )
    checks["CN_plus_minus_explained"] = all(
        phrase in texts["CN"] for phrase in ("样本标准差", "不是置信区间")
    )
    checks["EN_no_revision_history_language"] = not re.search(
        r"reviewer|revision|previous version|initial submission|revalid|corrected implementation|legacy implementation",
        tex_sources["EN"],
        re.I,
    )
    checks["CN_no_revision_history_language"] = not re.search(
        r"初稿|审稿|上一版|旧实现|修正后|重新验证|相较于", tex_sources["CN"]
    )
    checks["no_docx_in_delivery"] = not any(OUT.glob("*.docx"))
    checks["fig1_is_untouched_original_vector"] = sha256(
        OUT / "figures/fig1_original_framework.pdf"
    ) == sha256(
        ROOT
        / "PHM_会议论文_中英文与图/revision_20260827_v6_crossvit_corrected/figures/fig1_original_framework.pdf"
    )
    checks["fig1_caption_is_enlarged_only"] = all(
        re.search(r"\\captionsetup\{font=small\}\s*\\caption", tex_sources[lang])
        is not None
        for lang in ("EN", "CN")
    )
    checks["fig1_asymmetric_canvas_whitespace_trimmed"] = all(
        "trim=48.24pt 1.44pt 0pt 8.88pt,clip" in tex_sources[lang]
        for lang in ("EN", "CN")
    )

    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "metadata": metadata,
        "fig1_sha256": sha256(OUT / "figures/fig1_original_framework.pdf"),
    }
    (OUT / "FORMAT_AUDIT_v13.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = ["# LaTeX/PDF 格式审计", "", f"结论：**{result['status']}**", ""]
    lines.extend(f"- [{'x' if ok else ' '}] {name}" for name, ok in checks.items())
    lines += [
        "",
        f"- 英文页数：{metadata['EN']['pages']}（Letter）",
        f"- 中文页数：{metadata['CN']['pages']}（Letter）",
        f"- Fig. 1 SHA-256：`{result['fig1_sha256']}`（与未修改的原始矢量图一致）",
    ]
    (OUT / "FORMAT_AUDIT_v13.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if result["status"] != "PASS":
        raise SystemExit(json.dumps({k: v for k, v in checks.items() if not v}, ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
