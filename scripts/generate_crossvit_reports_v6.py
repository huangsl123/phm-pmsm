#!/usr/bin/env python3
"""Create the v6 CrossViT experiment report and reviewer/internal change log."""

from __future__ import annotations

import csv
import base64
import html
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "result_upgrade/paper_revision_crossvit_full_tokenresidual_20260827"
SEMI = ROOT / "result_upgrade/paper_revision_crossvit_semisupervised_20260827"
OUT = ROOT / "PHM_会议论文_中英文与图/revision_20260827_v6_crossvit_corrected"

STYLE = """
@page { size: A4; margin: 18mm; }
body { font-family: 'Noto Sans CJK SC','Microsoft YaHei',sans-serif; color:#20242a; line-height:1.55; font-size:10.5pt; }
h1 { color:#17365d; font-size:22pt; border-bottom:3px solid #2f75b5; padding-bottom:8px; }
h2 { color:#1f4e79; margin-top:22px; page-break-after:avoid; }
h3 { color:#365f91; page-break-after:avoid; }
table { width:100%; border-collapse:collapse; margin:10px 0 18px; font-size:8.5pt; }
th,td { border:1px solid #9ca8b5; padding:5px; vertical-align:top; }
th { background:#d9eaf7; }
.note { background:#fff4ce; border-left:5px solid #e3a008; padding:10px; }
.ok { background:#e7f4e4; border-left:5px solid #4c8c4a; padding:10px; }
.formula { text-align:center; font-family:serif; font-size:13pt; padding:10px; }
.page { page-break-before:always; }
img { max-width:100%; }
code { font-family:monospace; font-size:9pt; }
"""


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(row, base):
    return f"{float(row[base + '_mean']):.2f} ± {float(row[base + '_sd']):.2f}"


def table(headers, data):
    return "<table><thead><tr>" + "".join(f"<th>{html.escape(x)}</th>" for x in headers) + \
        "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in data) + "</tbody></table>"


def document(title, body):
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{STYLE}</style></head><body><h1>{html.escape(title)}</h1>{body}</body></html>"


def embedded_png(name):
    payload = base64.b64encode((OUT / "figures" / name).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def experiment_report(full, semi):
    full_rows = [[r['direction'].replace('kW_to_', '→'), r['method'], fmt(r,'source_accuracy'),
                  fmt(r,'target_accuracy'), fmt(r,'balance_score'), fmt(r,'worst_domain_accuracy')]
                 for r in full]
    semi_rows = [[f"{100*float(r['fraction']):.0f}%", r['method'], fmt(r,'source_accuracy'),
                  fmt(r,'target_accuracy'), fmt(r,'balance_score'), fmt(r,'worst_domain_accuracy')]
                 for r in semi]
    body = """
<p><b>版本：</b>v6（修正数据 + 修正 token 级 CrossViT）　<b>日期：</b>2026-08-27</p>
<div class='note'><b>结果替换原则：</b>本报告中的 CrossViT 数值来自新运行，不与 v5 的 376 维 MLP 数值混合。此前模型在池化后对长度为 1 的序列做交叉注意力，注意力权重退化为 1；该实现及其数值均不再作为论文证据。</div>
<h2>1. 数据输入与防泄漏协议</h2>
<ul><li>直接读取 <code>datasets/processed_v2/manifest.json</code> 指向的 TDMS 派生 NPY；未使用旧 CSV 作为模型输入。</li>
<li>统一 15 类：健康 + 7 个匝间故障 + 7 个线圈间故障；跨功率按“故障类型 + 旁路电阻”映射。</li>
<li>每条连续记录先按 70%/20%/10% 划分训练/测试/验证，再生成 8192 点窗口；内部边界设置 8192 点 guard band。</li>
<li>每相去均值，但三相共享同一 RMS 除数；STFT 为 3×129×125，三相共同做对数功率百分位缩放。</li></ul>
<h2>2. 修正 CrossViT</h2>
<p>时间分支产生 64 个 96 维 token，频谱分支产生 128 个 96 维 token；每分支含两层、四头 Transformer。时间 CLS 查询全部频谱 patch，频谱 CLS 查询全部时间 patch，交叉注意力发生在池化前。两个交叉注意力 CLS 与两个 patch 全局均值拼接为 384 维特征，接共享 15 类分类头。</p>
<h2>3. 指标公式（代码与论文一致）</h2>
<div class='formula'>BSᵢ = 2A<sub>s,i</sub>A<sub>t,i</sub> / (A<sub>s,i</sub> + A<sub>t,i</sub>)</div>
<div class='formula'>WDAᵢ = min(A<sub>s,i</sub>, A<sub>t,i</sub>)</div>
<p>先对每个 seed 单独计算 BS 和 WDA，再报告两个 seed 的均值与样本标准差（ddof=1）。不从已平均的源域/目标域准确率反推指标。</p>
<h2>4. 全方法、全方向结果</h2>
""" + table(["迁移方向","方法","源域准确率(%)","目标域准确率(%)","BS(%)","WDA(%)"], full_rows) + """
<p><b>主要结论：</b>1.0→3.0 kW 上 Distill 的 BS 最高（74.37±5.22），Replay 的 WDA 最高（69.87±2.68）；1.0→1.5 kW 上 Replay 达到 BS 76.49±1.83、WDA 70.46±0.74；1.5→3.0 kW 最困难，Distill 的 WDA 最高（68.56±2.50），Replay 虽有 BS 72.71±0.34，但目标域仅 59.61%。因此不能宣称所有方向双域均超过 70%。</p>
<img src='""" + embedded_png("fig_crossvit_all_directions.png") + """'>
<h2 class='page'>5. 半监督结果（1.0→3.0 kW）</h2>
""" + table(["目标标签比例","方法","源域准确率(%)","目标域准确率(%)","BS(%)","WDA(%)"], semi_rows) + """
<p>20% 标签时 Labeled-only 与 FixMatch 的平均 WDA 分别为 71.24% 和 72.22%。FixMatch 在 5% 与 20% 有改善，但在 10%、30%、40% 变差，不能解释为稳定增益。</p>
<img src='""" + embedded_png("fig_crossvit_semisupervised.png") + """'>
<h2>6. 模型、曲线与混淆矩阵保存</h2>
<ul><li>主实验：60/60 模型、60 JSON、60 四联训练曲线、60 双域混淆矩阵。</li>
<li>半监督：20/20 模型、20 JSON、20 四联训练曲线、20 双域混淆矩阵。</li>
<li>四联曲线含源/目标 train loss、val loss、train accuracy、val accuracy，共 8 条曲线；混淆矩阵均含源域与目标域。</li></ul>
<p><code>result_upgrade/paper_revision_crossvit_full_tokenresidual_20260827/</code><br>
<code>result_upgrade/paper_revision_crossvit_semisupervised_20260827/</code></p>
<div class='ok'><b>审计：</b>主实验 60 个 checkpoint 哈希互异，半监督 20 个 checkpoint 哈希互异；所有张量有限；全部 BS/WDA 均可由 JSON 中的双域准确率精确复算；资产数量完整。</div>
<h2>7. 结果解释与限制</h2>
<p>修正 CrossViT 的结果显著低于 v5 工程特征 MLP，说明旧高分不能直接迁移到 CrossViT 论述。新结果更符合跨功率类别条件分布严重偏移的难度。两 seed 的方差仍偏大，单个容量-类别只有一条长记录；当前证据属于严格时间隔离的记录内迁移，不等同于跨电机、跨日期部署验证。</p>
"""
    return document("修正数据 CrossViT 全方法多方向与半监督实验报告", body)


def change_report():
    entries = [
        ("Reviewer 1-1", "Balance Score 定义/数值不一致", "Method → Domain Adaptation Candidates and Model Selection；式(6)-(8)", "删除 beta 与参考准确率形式；改为逐 seed 等权调和平均，并新增 WDA=min(As,At)，代码测试与结果复算一致。"),
        ("Reviewer 1-2", "高重叠窗口与 7:2:1 泄漏风险", "Experiments → Dataset and Experimental Settings；Table I", "从原始记录先做 70/20/10 时间切分，再窗口化；边界去除 8192 点；明确旧 CSV 不作输入。"),
        ("Reviewer 1-3", "Table II 混合不同协议", "Abstract；Contributions；Table II；Conclusion", "用修正数据上的 CrossViT 60 次新运行完整替换旧 MLP/旧窗口结果，明确禁止跨协议合并。"),
        ("Reviewer 1-4", "缺少其他迁移方向", "Table IV；Fig. 4；Conclusion", "新增 1.0→1.5 和 1.5→3.0 kW，每个方向均跑十种方法、两 seed。"),
        ("Reviewer 1-5", "缺少全方法定量消融", "Table II、Table IV、Fig. 3-4", "统一报告 Source-only、Fine-tune、Freeze、DANN、MMD、Pseudo、LwF、Distill、EWC、Replay 的源/目标/BS/WDA。"),
        ("Reviewer 1-6", "蒸馏样本、回放比、冻结层、标签、超参数不清", "Method → Anti-Forgetting Transfer；Algorithm 2", "分别定义 target-input LwF、source-input soft distillation、EWC、hard-label replay；写明 1:1、冻结双 patch embedding、标签参与方式及全部系数。"),
        ("Reviewer 2", "Algorithm 3 使用 test 选模", "Method → Model Selection；Algorithm 3", "监督方法仅用源/目标 validation WDA 锁定；无监督方法不使用目标标签；test 只在锁定后评估。"),
        ("Reviewer 3-1", "标题不宜含缩写", "Title", "保留自包含标题，不使用 PMSM 或 CrossViT 缩写。"),
        ("Reviewer 3-2", "摘要缩写未展开", "Abstract", "首次出现均写全称并在括号中给出 LwF、EWC、WDA。"),
        ("Reviewer 3-3", "Fig. 1 和 Fig. 8 字体过小", "Fig. 1 caption/file；全部新实验图", "Fig. 1 内容完全保留，仅放大字体、调整间距并矢量导出；CrossViT 新图使用出版级字号。"),
        ("内部意见：CrossViT", "原模型身份与实现一致性", "Related Work；Problem Definition；Backbone；Abstract；Conclusion", "恢复原论文 CrossViT 主体；修复池化后长度 1 注意力退化，改为 64↔128 patch token 的池化前双向交叉注意力。"),
        ("内部意见：Fig. 1", "保留初版内容并响应审稿", "Figure 1", "不更改任何阶段、模块、连线、示例或技术含义，仅做可读性修订。"),
        ("内部意见：新指标", "等权调和平均 + WDA 且与代码一致", "Eq. (6)-(8)；全部表格/图/报告", "逐 seed 计算后聚合，附样本标准差；论文、CSV、JSON 和测试使用同一函数。"),
        ("内部意见：结果真实性", "修正数据重新训练 CrossViT", "Abstract；Tables II-IV；Figs. 3-5；Conclusion", "80 次新训练全部保存。新结果未达到所有方向双域 70%，论文如实说明，不做测试集调参或标签泄漏。"),
    ]
    body = """
<p><b>对照版本：</b>初稿 + v5 内部修订 → v6 修正 CrossViT 稿。<br><b>原则：</b>与内部要求冲突时以审稿意见为准；Fig. 1 的初版内容保留，但按 Reviewer 3 放大文字、改善排版。</p>
""" + table(["来源","意见/问题","v6 具体位置","作出的修改"], entries) + """
<h2>旧结果与新结果的边界</h2>
<p>v5 的 376 维工程特征 MLP 数值仍保存在 v5 文件夹中供追溯，但不进入 v6 论文。v6 所有主表来自修正 token 级 CrossViT：三方向×十方法×两 seed=60 次；半监督五比例×两方法×两 seed=20 次。</p>
<h2>需要作者最终确认的事项</h2>
<ol><li>会议页数限制与最终模板要求；若需压缩，应优先移动完整附加方向表至补充材料，而不能删除指标定义。</li><li>相似度需由会议指定系统检测；本地不能替代官方查重。</li><li>作者信息、基金号和通讯邮箱需由作者最终核对。</li></ol>
"""
    return document("论文逐条修改对照报告 v6：审稿意见与内部意见", body)


def main():
    full, semi = read_csv(FULL / "aggregated_results.csv"), read_csv(SEMI / "aggregated_results.csv")
    (OUT / "修正CrossViT全方法多方向与半监督实验报告_20260827.html").write_text(experiment_report(full, semi), encoding="utf-8")
    (OUT / "论文逐条修改对照报告_v6_CrossViT_20260827.html").write_text(change_report(), encoding="utf-8")
    print("REPORTS_OK html=2")


if __name__ == "__main__":
    main()
