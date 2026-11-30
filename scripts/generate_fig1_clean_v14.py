from pathlib import Path

import pymupdf


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = (
    ROOT
    / "PHM_会议论文_中英文与图"
    / "revision_20260828_v14_reviewer_consistency"
    / "figures"
)
SOURCE = FIG_DIR / "fig1_dual_view_current_tight.pdf"
OUTPUT = FIG_DIR / "fig1_dual_view_current_clean.pdf"


def add_centered_box(page, rect, text, fill, stroke=(0.25, 0.25, 0.25)):
    page.draw_rect(rect, color=stroke, fill=fill, width=1.2)
    page.insert_textbox(
        rect + (8, 8, -8, -8),
        text,
        fontname="helv",
        fontsize=10.8,
        color=(0.18, 0.18, 0.18),
        align=pymupdf.TEXT_ALIGN_CENTER,
        lineheight=1.2,
    )


def main():
    source = pymupdf.open(SOURCE)
    output = pymupdf.open()
    width, height = 1257, 700
    page = output.new_page(width=width, height=height)

    # Retain the original vector content for modules 1--3, remove the old
    # evaluation graphics, crop unused top/bottom whitespace, and enlarge the
    # retained content uniformly by 10%.
    retained_clip = pymupdf.Rect(0, 80, 950, 680)
    retained_rect = pymupdf.Rect(0, 0, 1045, 660)
    page.show_pdf_page(
        retained_rect,
        source,
        0,
        clip=retained_clip,
        keep_proportion=False,
    )

    # Replace the old "Cross-modal" wording with terminology consistent with
    # two views derived from the same three-phase-current measurement.
    title_patch = pymupdf.Rect(632, 60, 717, 100)
    page.draw_rect(title_patch, color=(1, 1, 1), fill=(1, 1, 1), width=0)
    page.insert_textbox(
        title_patch,
        "C. Cross-view\nAttention Fusion",
        fontname="hebo",
        fontsize=11.1,
        color=(0.20, 0.20, 0.20),
        align=pymupdf.TEXT_ALIGN_CENTER,
        lineheight=1.08,
    )

    # Text-only evaluation module: no confusion matrix, curves, or signal
    # thumbnails. This preserves the workflow meaning while keeping the main
    # architecture readable at normal paper scale.
    eval_rect = pymupdf.Rect(1055, 0, 1257, 660)
    page.draw_rect(eval_rect, color=(0.12, 0.12, 0.12), fill=(1, 1, 1), width=1.5)
    page.insert_textbox(
        pymupdf.Rect(1068, 15, 1244, 65),
        "4. Evaluation &\nReporting",
        fontname="hebo",
        fontsize=14.2,
        color=(0.12, 0.12, 0.12),
        align=pymupdf.TEXT_ALIGN_CENTER,
        lineheight=1.12,
    )

    add_centered_box(
        page,
        pymupdf.Rect(1073, 105, 1239, 195),
        "Locked source and\ntarget test blocks",
        (0.96, 0.98, 1.00),
    )
    add_centered_box(
        page,
        pymupdf.Rect(1073, 250, 1239, 350),
        "Per-seed source and\ntarget accuracies",
        (0.96, 0.99, 0.96),
    )
    add_centered_box(
        page,
        pymupdf.Rect(1073, 405, 1239, 520),
        "Balance Score (BS)\nWorst-domain Accuracy (WDA)\nRow-normalized confusion analysis",
        (1.00, 0.98, 0.93),
    )

    for y1, y2 in ((195, 250), (350, 405)):
        page.draw_line((1156, y1), (1156, y2 - 8), color=(0, 0, 0), width=1.5)
        page.draw_polyline(
            [(1151, y2 - 15), (1156, y2 - 8), (1161, y2 - 15)],
            color=(0, 0, 0),
            width=1.5,
        )

    # Connect source pre-training to the text-only evaluation stage.
    page.draw_line((1045, 330), (1052, 330), color=(0, 0, 0), width=1.5)
    page.draw_polyline(
        [(1047, 325), (1054, 330), (1047, 335)],
        color=(0, 0, 0),
        width=1.5,
    )

    note = pymupdf.Rect(0, 668, 1257, 700)
    page.draw_rect(note, color=(0.20, 0.20, 0.20), fill=(0.98, 0.98, 0.98), width=1.2)
    page.insert_textbox(
        note + (18, 6, -18, -4),
        "Objective: adapt to the target capacity while retaining source-domain diagnostic knowledge.",
        fontname="hebo",
        fontsize=12.2,
        color=(0.16, 0.16, 0.16),
        align=pymupdf.TEXT_ALIGN_CENTER,
    )

    output.set_metadata(
        {
            "title": "Clean dual-view CrossViT workflow",
            "subject": "Vector Fig. 1 for the v14 reviewer-consistency manuscript",
            "author": "PHM-Jinan2026 manuscript team",
        }
    )
    output.save(OUTPUT, garbage=4, deflate=True)
    source.close()
    output.close()
    print(OUTPUT)


if __name__ == "__main__":
    main()
