"""Check that the final paper's inputs survive repository cleanup."""

import csv
import json
import re
import unittest
from pathlib import Path

from scripts._project_paths import DATASETS_DIR, RESULTS_DIR

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "论文项目"


class FinalPaperLayoutTests(unittest.TestCase):
    def test_dataset_path_points_to_preserved_signals(self):
        self.assertEqual(DATASETS_DIR, PAPER / "06_论文数据集/00_datasets_兼容结构")
        manifest = json.loads((DATASETS_DIR / "processed_v2/manifest.json").read_text(encoding="utf-8"))
        records = [r for r in manifest["records"] if r["include_in_dataset"]]
        self.assertEqual(len(records), 45)
        for record in records:
            with self.subTest(signal=record["processed_file"]):
                with (DATASETS_DIR / "processed_v2" / record["processed_file"]).open("rb") as handle:
                    self.assertEqual(handle.read(6), b"\x93NUMPY")

    def test_result_path_and_final_checkpoints_exist(self):
        self.assertEqual(RESULTS_DIR, PAPER / "07_完整实验结果与可视化/00_result_upgrade_兼容结构")
        runs = ["paper_revision_crossvit_full_tokenresidual_20260827",
                "paper_revision_crossvit_semisupervised_20260827", "crossvit_locked_final_20260828"]
        for run in runs:
            with (RESULTS_DIR / run / "all_runs.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            for row in rows:
                with self.subTest(run=run, checkpoint=row["checkpoint"]):
                    relative = row["checkpoint"].replace("\\", "/").split("/result_upgrade/", 1)[-1]
                    self.assertTrue((RESULTS_DIR / relative).is_file())

    def test_latex_dependencies_exist(self):
        tex = next((PAPER / "01_最终论文").rglob("*.tex"))
        content = tex.read_text(encoding="utf-8")
        assets = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", content)
        self.assertEqual(len(assets), 5)
        for asset in assets:
            self.assertTrue((tex.parent / asset).is_file(), asset)
        self.assertTrue((tex.parent / "IEEEtran.cls").is_file())
        self.assertTrue((tex.parent / "2026321291.pdf").is_file())


if __name__ == "__main__":
    unittest.main()
