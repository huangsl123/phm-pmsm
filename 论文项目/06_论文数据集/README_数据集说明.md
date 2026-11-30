# 数据集说明

## 目录用途

`00_datasets_兼容结构/` 是数据的唯一真实存储位置。项目根目录 `datasets/` 只是指向它的 NTFS 目录联接，以维持现有 Python 脚本中的路径兼容。

## 数据层级

| 内容 | 路径 | 是否直接用于最终实验 |
|---|---|---|
| 1.0 kW 原始 TDMS ZIP | `00_datasets_兼容结构/1.0kW.zip` | 间接；用于重建 |
| 1.5 kW 原始 TDMS ZIP | `00_datasets_兼容结构/1.5kW.zip` | 间接；用于重建 |
| 3.0 kW 原始 TDMS ZIP | `00_datasets_兼容结构/3.0kW.zip` | 间接；用于重建 |
| 15 类 manifest | `00_datasets_兼容结构/processed_v2/manifest.json` | 是 |
| 1.0/1.5/3.0 kW NPY | `00_datasets_兼容结构/processed_v2/<capacity>/*.npy` | 是；共 45 个 |
| `dataset2_*.csv` | `00_datasets_兼容结构/` | 否；仅索引/历史兼容，不作为 v18 模型样本 |

最终代码先读取 `processed_v2/manifest.json`，再加载其中指向的 `.npy`。数据重建脚本为 `../02_论文直接相关代码/scripts/rebuild_dataset.py`；该脚本从 ZIP 内读取 TDMS，统一健康类映射，并从 100 kHz 抗混叠重采样到 10 kHz。

不要只保留缓存而删除 NPY 或原始 ZIP：缓存可加速复现，但 NPY 是最终实验的标准输入，ZIP 是数据重建和来源审计所需材料。
