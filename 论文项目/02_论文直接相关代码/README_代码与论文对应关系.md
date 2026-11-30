# 论文直接相关代码

这里保存论文直接相关代码的集中快照。为避免破坏数据和结果路径，实际运行时使用工作区根目录 `scripts/`、`models/`、`data/` 中的同名正式文件。数据和完整结果已经物理集中到整理版的 `06_论文数据集/` 与 `07_完整实验结果与可视化/`，根目录旧路径由 NTFS 目录联接保持兼容。完整的逐表、逐图对应关系见整理版根目录的 `论文数据_脚本_结果_逐项对应清单.md`，全部 Python 文件的作用见本目录 `Python文件逐项说明.md`。

## 数据重建

- `scripts/rebuild_dataset.py`：从三个原始 TDMS ZIP 重建 `datasets/processed_v2/manifest.json` 和 45 个 10 kHz NPY；正式运行版本和整理版快照均已保留。
- 运行前应注意该脚本会重写 `dataset2_*.csv`。
- v18 主实验绕过 `dataset2_*.csv`，直接读取 manifest 和 NPY。

## 训练与评估

- `paper_revision_crossvit_full.py`：统一 CrossViT 消融及三方向完整比较；输出目录为 `result_upgrade/paper_revision_crossvit_full_tokenresidual_20260827/`，对应 Table II、Table IV、Fig. 5 和 Fig. 7。
- `paper_revision_crossvit_semisupervised.py`：半监督实验；输出目录为 `result_upgrade/paper_revision_crossvit_semisupervised_20260827/`，对应 Table III 和 Fig. 6。
- `crossvit_validation_hparam_search.py`：仅使用 seed 42 验证集进行方向特定配置筛选；输出到 `result_upgrade/crossvit_hparam_search_20260828/`。
- `crossvit_local_refine_1p0_to_1p5.py`：1.0→1.5 kW 局部验证集细化；最终 winner 位于 `refine_1p0_to_1p5/winner.json`。
- `crossvit_locked_final_evaluation.py`：锁定配置后的最终双种子评估；输出到 `result_upgrade/crossvit_locked_final_20260828/`，对应 Table V、当前 Fig. 8 和摘要。双域准确率柱状图仍保留，但未插入当前 8 页论文。
- `paper_revision_multidirection_full.py`：早期完整多方向实验脚本，只用于过程追溯；不是 v18 Table IV 的结果来源。
- `exp3_v5_single_model_transfer.py`、`exp3_v6_unsupervised_da.py`、`exp3_v7_supervised_strategies.py`：多方向脚本的依赖实现。

## 指标与绘图

- `balance_metrics.py`：BS 与 WDA 的统一实现。
- `generate_balance_metrics_reanalysis_v3.py`：早期 v5–v8 指标复核，其输出不是 v18 Table II–V 的数值来源。
- `regenerate_consistency_figures.py`：根据最终 CSV 重绘 Fig. 5–7 及保留但未插入的方向特定双域准确率图。
- `generate_three_direction_confusions_from_locked_png.py`：生成当前 Fig. 8（三方向双域混淆矩阵）。
- `generate_crossvit_revision_assets.py`、`generate_multidirection_full_assets.py`、`generate_crossvit_tuned_final_report.py`：论文结果图表与报告生成。
- `clean_v18_overall8_svg.py`、`patch_workflow_svg.py`、`generate_fig1_eval_compact_options.py`：Fig. 1 处理脚本。

## 核心模型与数据处理

- `models/crossvit_corrected.py`：论文采用的非退化 token-level 双向交叉注意力 CrossViT。
- `models/crossvit.py`：旧模型兼容依赖，用于保证包初始化完整；不是 v18 最终网络。
- `data/data_processor_v2.py`：按记录时间区域划分、guard band 和类别映射的数据处理实现。
- `tests/`：核心指标、模型结构和数据划分测试。

## 最终结果的三个权威入口

1. Table II、IV、Fig. 5、7：`result_upgrade/paper_revision_crossvit_full_tokenresidual_20260827/aggregated_results.csv`
2. Table III、Fig. 6：`result_upgrade/paper_revision_crossvit_semisupervised_20260827/aggregated_results.csv`
3. Table V、当前 Fig. 8、摘要结果：`result_upgrade/crossvit_locked_final_20260828/aggregated_results.csv` 与同目录六张逐 seed 混淆图
