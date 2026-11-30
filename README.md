# PHM-PMSM

本工作区用于跨工况永磁同步电机定子故障诊断、时间—频率 CrossViT 和源域保持迁移学习研究。

## 最终论文项目入口

所有提交、复现和追溯材料已经集中到：

`00_论文项目_整理版_20260831/`

请先阅读该目录的 `README_先看这里.md` 和 `00_总览与清单/最终论文_文件依赖清单.md`。当前最终 PDF 为：

`00_论文项目_整理版_20260831/01_最终论文/英文论文_v18_最终修订/PHM-Jinan-2026_paper_173_revised.pdf`

## 根目录保留内容

- `scripts/`、`data/`、`models/`、`modules/`、`tests/`：正式运行代码；全部论文相关 Python 文件也已在整理版 `02_论文直接相关代码/` 或 `08_重要历史代码与实验说明/` 中分类归档。
- `datasets/`：NTFS 目录联接，真实数据位于整理版 `06_论文数据集/00_datasets_兼容结构/`。
- `result_upgrade/`：NTFS 目录联接，真实完整结果位于整理版 `07_完整实验结果与可视化/00_result_upgrade_兼容结构/`。
- `PHM_会议论文_中英文与图/`：NTFS 目录联接，指向整理版中的当前 Draw.io 工作源目录。
- `99_待删除审查_20260831/`：缓存、重复件和旧交付包；尚未删除，需人工确认。

目录联接保留了旧脚本路径，因此仍可从项目根目录运行，例如：

```powershell
python scripts/paper_revision_crossvit_full.py
python -m pytest -q tests
```

最终实验读取 `datasets/processed_v2/manifest.json` 及其中指向的 45 个 NPY。`dataset2_*.csv` 仅是索引/历史兼容文件，不是 v18 模型样本。
