"""Shared paths for scripts moved under the project ``scripts`` directory."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = PROJECT_ROOT / "论文项目"
DATASETS_DIR = PAPER_DIR / "06_论文数据集/00_datasets_兼容结构"
RESULTS_DIR = PAPER_DIR / "07_完整实验结果与可视化/00_result_upgrade_兼容结构"
PAPER_ASSETS_DIR = PAPER_DIR / "04_最终图表与源文件/00_Drawio原始工作目录"
PAPER_FIGURES_DIR = PAPER_DIR / "01_最终论文/英文论文_v18_最终修订/figures"

project_root_text = str(PROJECT_ROOT)
if project_root_text not in sys.path:
    sys.path.insert(0, project_root_text)
