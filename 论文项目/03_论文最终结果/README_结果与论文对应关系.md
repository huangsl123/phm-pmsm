# 最终结果与论文对应关系

完整文件级说明见整理版根目录的 `论文数据_脚本_结果_逐项对应清单.md`。

- `01_统一消融/`：统一 15 类 CrossViT 协议的完整三方向结果。对应 Table II、Table IV、Fig. 5 和 Fig. 7。权威完整目录为 `../07_完整实验结果与可视化/00_result_upgrade_兼容结构/paper_revision_crossvit_full_tokenresidual_20260827/`。
- `02_半监督实验/`：Labeled-only 与 FixMatch 在不同目标标签比例下的结果。对应 Table III 和 Fig. 6。权威完整目录为 `result_upgrade/paper_revision_crossvit_semisupervised_20260827/`。
- `03_多方向完整比较/`：从 `01_统一消融/` 同一批结果复制并改名的便捷文件，不是另一次实验。
- `04_方向特定最终结果/`：验证集锁定配置后的六次最终运行、逐次 JSON、训练曲线和混淆矩阵。对应 Table V、当前 Fig. 8 和摘要主要结果；双域准确率图仍保留，但未插入当前 8 页论文。权威完整目录为 `result_upgrade/crossvit_locked_final_20260828/`。
- `05_超参数选择/`：验证集筛选协议、全部筛选摘要、第一轮 winners 和 1.0→1.5 kW 局部细化 winner。第一轮 `validation_winners.json` 不能单独代表三个最终锁定配置。
- `06_指标复核/`：早期 v5–v8 结果的 BS、WDA 复核，只作历史审计；数值不是 v18 Table II–V 的来源。

完整模型权重、source checkpoints、特征缓存和全部中间运行未复制到此目录，统一保存在 `../07_完整实验结果与可视化/00_result_upgrade_兼容结构/`，以免产生数 GB 的重复文件。根目录 `result_upgrade/` 是指向该位置的兼容目录联接。
