# 最终论文基础数据

真实目录为 `00_datasets_兼容结构/processed_v2/`，包含 manifest.json 和 45 个 NPY（三种功率，各 15 类）。三个 dataset2 CSV 为记录索引兼容接口，最终 CrossViT 实验直接读取 manifest 和 NPY。

当前快照未包含原始 TDMS ZIP；这些 ZIP 在本次清理前也不存在。已有 NPY 足以重建时间窗、STFT、训练/验证/测试标签缓存；从原始 TDMS 重建 NPY 则需另行提供原始 ZIP，再使用根目录 scripts/rebuild_dataset.py。

45 个基础 NPY 使用普通 Git 保存，避免 Git LFS 预算影响下载。请勿把这些基础输入与可以重建的 NPZ 缓存混淆。
