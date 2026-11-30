# PHM-PMSM：最终论文工作源文件

本仓库保留最终论文及其直接依赖；2026-12-01 已清理历史实验、未入选的搜索权重、重复代码/结果/图片、旧模板和可重建缓存。`会议/` 原样保留。

## 最终论文

- IEEE PDF eXpress 认证稿：`论文项目/01_最终论文/英文论文_v18_最终修订/2026321291.pdf`。PDF 元数据记录认证时间为 2026-09-09；8 页，正文与 v18 修订稿一致。
- 可编译源稿：同目录的 `PHM-Jinan2026_Huang_SourceRetentionTransfer_FINAL_EN_v18_revised.tex`、`IEEEtran.cls`、`figures/`。
- Fig. 1 可编辑 Draw.io 源：`论文项目/04_最终图表与源文件/00_Drawio原始工作目录/overall8.drawio.svg`；文件内含 Draw.io 图数据。
- Fig. 5–8 的绘图代码位于根目录 `scripts/`；Fig. 8 的 SVG 与机器可读 CSV 保存在最终稿 `figures/`。
- 最新审稿意见：`论文项目/05_审稿与模板/审稿意见_最新版.docx`。

## 论文与实验对应

完整结果统一位于 `论文项目/07_完整实验结果与可视化/00_result_upgrade_兼容结构/`，不再另存结果副本。

| 论文内容 | 唯一结果目录 | 执行脚本（根目录 scripts/） |
|---|---|---|
| Table II、IV；Fig. 5、7 | `paper_revision_crossvit_full_tokenresidual_20260827/` | `paper_revision_crossvit_full.py` |
| Table III；Fig. 6 | `paper_revision_crossvit_semisupervised_20260827/` | `paper_revision_crossvit_semisupervised.py` |
| Table V、摘要；Fig. 8 | `crossvit_locked_final_20260828/` | `crossvit_locked_final_evaluation.py` |
| 配置选择依据 | `crossvit_hparam_search_20260828/` | `crossvit_validation_hparam_search.py`、`crossvit_local_refine_1p0_to_1p5.py` |

保留最终实验的模型、源域预训练模型、逐次 JSON、汇总表和训练/混淆图。超参数搜索保留全部验证 JSON、搜索协议与汇总、初筛 winners、局部细化 winner，以及四个入选模型和最终评估依赖的两个源模型；未入选候选权重和搜索曲线已删除。搜索 JSON 内的原 Linux checkpoint 路径是历史运行记录，未改写；未入选模型路径不再表示当前存在的文件。

## 数据与运行

- 基础输入唯一存放于 `论文项目/06_论文数据集/00_datasets_兼容结构/processed_v2/`：`manifest.json` 和 45 个 NPY，三个功率各 15 类。
- 这些 NPY 已改用普通 Git 保存，不依赖 Git LFS 预算。当前保留文件均未超过 100 MiB。
- 当前快照没有原始 TDMS ZIP；清理前也不存在。训练视图可从保留的 NPY 重建；从 TDMS 重建基础输入时，需要另行提供原始 ZIP。
- 所有路径由 `scripts/_project_paths.py` 指向真实目录，不依赖 NTFS 目录联接。根目录 `scripts/`、`data/`、`models/` 是唯一代码版本。
- 已用原缓存生成函数完成三种功率 × 两种归一化、每类 10 窗口的重建检查；这不等于重跑完整实验或验证不同依赖版本下逐位一致。

安装 `requirements.txt` 的依赖后，可从仓库根目录运行：

```powershell
python scripts/paper_revision_crossvit_full.py --help
python scripts/paper_revision_crossvit_semisupervised.py --help
python scripts/regenerate_consistency_figures.py
python scripts/generate_three_direction_confusions_from_locked_png.py
```

绘图命令会重写最终稿 `figures/` 中的对应输出；正式绘图前可自行备份认证图件。最终实验训练仍需要相应计算环境；本次整理未重训或修改论文数值。

仅检查论文依赖、基础数据和 checkpoint 是否完整：

```powershell
python -m unittest discover -s tests -p test_project_layout.py
```

更详细的保留范围见 `论文项目/00_总览与清单/最终论文_文件依赖清单.md`。
