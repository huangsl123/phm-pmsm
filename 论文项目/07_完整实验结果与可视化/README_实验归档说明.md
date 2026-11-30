# 完整实验结果与可视化归档说明

## 存储方式

- `00_result_upgrade_兼容结构/`：22 个实验/缓存目录的唯一真实存储位置，包含 checkpoint、日志、JSON、CSV、训练曲线和混淆矩阵。
- `01_论文最终使用的实验_索引/`：5 个目录联接，只列出最终论文链路。
- `02_重要但未用于最终论文_索引/`：17 个目录联接，列出重要历史实验。
- 项目根目录 `result_upgrade/`：指向 `00_result_upgrade_兼容结构/` 的兼容目录联接。

上述索引不会额外复制约 19 GB 数据。

## 最终论文使用的 5 个目录

| 目录 | 论文用途 | 关键文件 |
|---|---|---|
| `crossvit_raw_view_cache_20260827` | 三容量时间窗、STFT 与标签缓存 | 7 个 `.npz`；是加速缓存，不是论文数值表 |
| `paper_revision_crossvit_full_tokenresidual_20260827` | Table II、Table IV、Fig. 5、Fig. 7 | `aggregated_results.csv`、`all_runs.csv`、`protocol.json`、checkpoint 与逐次记录 |
| `paper_revision_crossvit_semisupervised_20260827` | Table III、Fig. 6 | `aggregated_results.csv`、`all_runs.csv`、`summary.json` |
| `crossvit_hparam_search_20260828` | 三方向验证集筛选与 1.0→1.5 kW 局部细化 | `search_protocol.json`、`search_summary.json`、`validation_winners.json` 及候选 checkpoint |
| `crossvit_locked_final_20260828` | Table V、当前 Fig. 8、摘要最终结果；双域准确率图保留但未插入论文 | `aggregated_results.csv`、`all_runs.csv`、`protocol.json`、六个最终运行及其可视化 |

## 重要但不能替代最终论文数值的目录

| 类别 | 目录 | 保留原因 |
|---|---|---|
| 旧主实验/修正版 | `corrected_retrain_20260817_133431`、`paper_revision_crossvit_full_20260827`、`paper_revision_crossvit_full_globalnorm_20260827` | 记录数据处理、归一化和模型结构修正过程；不是最终 token-residual 结果 |
| 早期迁移实验 | `exp3_v5_*`、`exp3_v6_*`、`exp3_v7_*`、`exp3_v8_*` | 早期单模型、无监督、有监督和半监督比较，用于追溯 |
| 早期多方向实验 | `paper_revision_multidirection_20260827`、`paper_revision_multidirection_full_20260827` | 协议早于最终统一消融，不用于 v18 Table IV |
| 旧基线与冒烟测试 | `paper_revision_baselines_20260827`、`crossvit_smoke_20260827` | 实现验证和快速测试 |
| 旧指标复核 | `paper_revision_balance_score_v2_20260827`、`paper_revision_balance_metrics_v3_20260827` | 早期 BS/WDA 审计，不是 Table II–V 数据源 |
| 注意力/图形输出 | `encoder_self_attention_fixed`、`final_test`、`visualizations`、`JSON` | 解释性可视化、单独导出和历史汇总 |

这些历史目录并非“垃圾文件”。它们统一归档的目的，是防止与最终五个目录混用，同时保留实验演进证据。

## 最终数值优先级

查论文数值时，优先使用 `../03_论文最终结果/` 的整理副本；需要 checkpoint、逐 seed 细节或训练曲线时，再通过 `01_论文最终使用的实验_索引/` 进入完整目录。不要从历史索引中抄数值到最终论文。
