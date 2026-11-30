# Python 文件逐项说明

本目录是与最终论文直接相关的审阅快照。项目根目录仍保留同名正式运行文件；其 `datasets/` 和 `result_upgrade/` 路径已通过目录联接保持兼容。

## A. 最终结果直接执行链

| 文件 | 输入 | 输出/论文对应 |
|---|---|---|
| `scripts/rebuild_dataset.py` | 三个容量的原始 TDMS ZIP | `processed_v2/manifest.json` 和 45 个 NPY；数据重建 |
| `scripts/paper_revision_crossvit_full.py` | manifest、NPY/视图缓存 | 统一三方向十配置结果；Table II、IV，Fig. 5、7 |
| `scripts/paper_revision_crossvit_semisupervised.py` | 统一数据与源 checkpoint | Labeled-only/FixMatch；Table III、Fig. 6 |
| `scripts/crossvit_validation_hparam_search.py` | 源 checkpoint、训练/验证数据 | 三方向 Distill/Replay 的验证集候选排名 |
| `scripts/crossvit_local_refine_1p0_to_1p5.py` | 1.0→1.5 kW 第一轮候选 | 该方向局部细化 winner |
| `scripts/crossvit_locked_final_evaluation.py` | 已锁定三个方向配置 | seeds 42/123 的六次最终运行；Table V、当前 Fig. 8 与摘要 |

## B. 最终模型、数据处理和指标

| 文件 | 作用 | 是否最终实现 |
|---|---|---|
| `models/crossvit_corrected.py` | 双视图 CrossViT、双向类 token 交叉注意力、四路 384 维融合和 15 类分类头 | 是 |
| `data/data_processor_v2.py` | 15 类映射、连续时间区间切分、guard band 和窗口起点 | 是 |
| `scripts/balance_metrics.py` | 逐 seed 计算 Balance Score 和 Worst-domain Accuracy | 是 |
| `scripts/_project_paths.py` | 统一解析项目根目录、数据、结果和论文资源路径 | 是 |
| `data/transfer_features.py` | 旧单模型迁移实验使用的无量纲特征 | 否；只服务早期实验 |
| `models/crossvit.py` | 旧 CrossViT 兼容实现 | 否；不得替代 `crossvit_corrected.py` |

## C. 最终图片和结果复核

| 文件 | 作用 | 当前地位 |
|---|---|---|
| `scripts/regenerate_consistency_figures.py` | 从三个最终聚合 CSV 一致性重绘 Fig. 5–7 和保留的方向特定双域准确率图 | 主要绘图入口 |
| `scripts/generate_three_direction_confusions_from_locked_png.py` | 合并六个锁定运行的混淆图/预测，生成当前 Fig. 8 和源 CSV | Fig. 8 正式入口 |
| `scripts/generate_crossvit_revision_assets.py` | 生成修订期表格、模型清单及图形 | 审计/辅助入口 |
| `scripts/generate_crossvit_tuned_final_report.py` | 生成锁定配置的 HTML 报告和双域准确率图 | 图仍归档保留，但未插入当前 8 页论文 |
| `scripts/generate_multidirection_full_assets.py` | 从早期多方向实验生成图表 | 历史辅助，不用于 v18 Fig. 7 |
| `scripts/generate_fig1_eval_compact_options.py` | 生成 Fig. 1 评估面板候选 | 历史设计辅助 |
| `scripts/clean_v18_overall8_svg.py` | 清理特定旧修订目录中的 SVG 占位文字 | 历史一次性修补脚本 |
| `scripts/patch_workflow_svg.py` | 修补旧 workflow SVG 的术语和箭头 | 历史一次性修补脚本；内部相对路径不对应当前归档结构 |
| `scripts/generate_balance_metrics_reanalysis_v3.py` | 重算早期 v5–v8 BS/WDA | 仅历史审计，不是 v18 表格来源 |

## D. 早期训练实现与兼容模块

| 文件 | 说明 |
|---|---|
| `scripts/paper_revision_multidirection_full.py` | 早期完整多方向训练入口，不是 Table IV 权威来源 |
| `scripts/exp3_v5_single_model_transfer.py` | 早期单模型迁移实现/依赖 |
| `scripts/exp3_v6_unsupervised_da.py` | 早期无监督域适应实现/依赖 |
| `scripts/exp3_v7_supervised_strategies.py` | 早期有监督策略实现/依赖 |
| `modules/domain_adaptation.py` | 旧 MK-MMD、域判别器和 GRL 模块 |
| `modules/domain_adaptation_fixed.py` | 上述模块的修正版/兼容版本 |
| `modules/advanced_da.py` | 旧高级域适应算法集合 |
| `modules/advanced_da_motor.py` | 面向电机任务的旧高级域适应集合 |
| `modules/improved_lmmd.py` | 旧 LMMD 改进实验实现 |
| 各目录 `__init__.py` | Python 包声明，无独立实验输出 |

## E. 测试

| 文件 | 覆盖内容 |
|---|---|
| `tests/test_balance_metrics.py` | BS/WDA 公式和边界行为 |
| `tests/test_crossvit_corrected.py` | 最终 CrossViT 形状、token 和前向传播 |
| `tests/test_dataset_pipeline.py` | manifest、数据切分和窗口管线 |
| `tests/test_transfer_features.py` | 早期无量纲特征实现 |

`requirements.txt` 记录 Python 依赖。任何需要最终论文数值的运行，必须优先采用 A、B 两组中标为最终实现的文件；C、D 中标为历史的脚本只用于追溯。
