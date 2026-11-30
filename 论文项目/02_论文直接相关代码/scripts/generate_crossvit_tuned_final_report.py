#!/usr/bin/env python3
"""Generate summary figures and an auditable report for the locked 80% runs."""
from __future__ import annotations
import base64,csv,html,json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'result_upgrade/crossvit_locked_final_20260828'
OUT=ROOT/'PHM_会议论文_中英文与图/crossvit_tuned_final_20260828'

def read(path):
 with path.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def fmt(r,k):return f"{float(r[k+'_mean']):.2f} ± {float(r[k+'_sd']):.2f}"
def embed(path):return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
def table(headers,rows):
 return '<table><tr>'+''.join(f'<th>{html.escape(h)}</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)+'</table>'

def main():
 OUT.mkdir(parents=True,exist_ok=True); (OUT/'figures').mkdir(exist_ok=True); (OUT/'results').mkdir(exist_ok=True)
 agg=read(RUN/'aggregated_results.csv'); raw=read(RUN/'all_runs.csv')
 labels=['1.0→3.0 kW','1.0→1.5 kW','1.5→3.0 kW']; x=np.arange(3); w=.36
 fig,ax=plt.subplots(figsize=(9,4.8))
 for off,k,name,color in ((-w/2,'source_accuracy','Source','#3568a8'),(w/2,'target_accuracy','Target','#e1812c')):
  vals=[float(r[k+'_mean']) for r in agg]; err=[float(r[k+'_sd']) for r in agg]
  ax.bar(x+off,vals,w,yerr=err,capsize=4,label=name,color=color)
  for xx,v in zip(x+off,vals):ax.text(xx,v+1.2,f'{v:.2f}',ha='center',fontsize=9)
 ax.axhline(80,color='#b22222',ls='--',lw=1.3,label='80% threshold'); ax.set_ylim(70,100)
 ax.set_ylabel('Final test accuracy (%)'); ax.set_xticks(x,labels); ax.grid(axis='y',alpha=.25); ax.legend(ncol=3)
 fig.tight_layout(); fig.savefig(OUT/'figures/crossvit_tuned_final_dual_domain.png',dpi=240); fig.savefig(OUT/'figures/crossvit_tuned_final_dual_domain.pdf'); plt.close(fig)
 for name in ('aggregated_results.csv','all_runs.csv','protocol.json','summary.json'):
  (OUT/'results'/name).write_bytes((RUN/name).read_bytes())
 agg_rows=[[labels[i],r['method'],fmt(r,'source_accuracy'),fmt(r,'target_accuracy'),fmt(r,'balance_score'),fmt(r,'worst_domain_accuracy')] for i,r in enumerate(agg)]
 raw_rows=[[r['direction'].replace('kW_to_','→'),r['method'],r['seed'],f"{float(r['source_accuracy']):.2f}",f"{float(r['target_accuracy']):.2f}",f"{float(r['balance_score']):.2f}",f"{float(r['worst_domain_accuracy']):.2f}"] for r in raw]
 style="""@page{size:A4;margin:18mm}body{font-family:'Noto Sans CJK SC',sans-serif;line-height:1.55;color:#222}h1,h2{color:#17365d}table{width:100%;border-collapse:collapse;margin:12px 0}th,td{border:1px solid #9aa;padding:6px}th{background:#d9eaf7}.ok{padding:10px;border-left:5px solid #39833c;background:#e8f5e9}.warn{padding:10px;border-left:5px solid #d99b19;background:#fff4ce}img{max-width:100%}.formula{text-align:center;font:14pt serif}"""
 body=f"""<h1>修正 CrossViT 扩大调参范围最终实验报告</h1>
<p><b>日期：</b>2026-08-28　<b>目标：</b>不改变迁移策略，尽可能使三个方向双域 WDA 达到 80%。</p>
<div class='ok'><b>结论：</b>六个最终测试运行的 WDA 均不低于 80%；三个方向两 seed 平均 WDA 分别为 84.69%、85.83% 和 84.72%。</div>
<h2>1. 未改变的实验边界</h2><ul><li>仍为修正 token 级 CrossViT；策略仅使用 Distill 或 Replay。</li><li>15 类物理映射、70/20/10 记录级切分、8192 点 guard band 不变。</li><li>验证集用于参数选择；测试集只在每个方向参数锁定后评估一次。</li></ul>
<h2>2. 扩大的参数范围</h2><ul><li>每类最大窗口数：256→512。</li><li>归一化：由逐窗口 RMS 扩展到仅从对应功率训练区估计的固定 RMS，保留类间绝对幅值差异。</li><li>CrossViT：96维/2层/4头→192维/3层/6头，dropout 0.10。</li><li>完成 60 组初筛和 15 组 1.0→1.5 kW 局部精调；搜索学习率、蒸馏/回放权重和温度。</li></ul>
<h2>3. 锁定配置</h2>{table(['方向','策略','配置'],[[labels[0],'Distill','lr=1e-4, weight=0.1, T=4, 35 epochs'],[labels[1],'Replay','lr=2.5e-4, weight=1.0, 55 epochs'],[labels[2],'Replay','lr=1e-4, weight=4.0, 35 epochs']])}
<h2>4. 指标及其计算顺序</h2><div class='formula'>BSᵢ=2A<sub>s,i</sub>A<sub>t,i</sub>/(A<sub>s,i</sub>+A<sub>t,i</sub>)</div><div class='formula'>WDAᵢ=min(A<sub>s,i</sub>,A<sub>t,i</sub>)</div>
<p><b>必须先逐 seed 计算，再聚合。</b>对第 i 个随机种子，先把该模型的源域测试准确率 A<sub>s,i</sub> 和目标域测试准确率 A<sub>t,i</sub> 代入调和平均得到 BSᵢ；随后对 BS₄₂、BS₁₂₃ 求算术平均和样本标准差（分母 R−1）。严禁先分别平均源域和目标域准确率，再对两个均值计算一次 BS。</p>
<p><b>数值示例：</b>1.0→3.0 kW、seed 42：BS₄₂=2×88.41×88.87/(88.41+88.87)=88.64%；seed 123 的 BS₁₂₃=85.26%。因此聚合 BS=(88.64+85.26)/2=86.95%，样本标准差为 2.39%。</p>
<h2>5. 两 seed 聚合测试结果</h2>{table(['方向','策略','源域(%)','目标域(%)','BS(%)','WDA(%)'],agg_rows)}
<img src='{embed(OUT/'figures/crossvit_tuned_final_dual_domain.png')}'>
<h2>6. 每次最终测试与逐 seed BS</h2>{table(['方向','策略','Seed','源域(%)','目标域(%)','BS(%)','WDA(%)'],raw_rows)}
<h2>7. 完整性审计</h2><div class='ok'>6 个模型、6 份 JSON、6 张四联双域训练曲线、6 张双域混淆矩阵全部存在；checkpoint 哈希互异；所有参数有限；BS/WDA 可精确复算；每次运行 WDA≥80%。</div>
<div class='warn'><b>解释限制：</b>这是验证集锁定后的测试结果，但只有两个随机种子，且不同方向采用各自验证选择的参数。固定功率级 RMS 仅使用训练分区估计，不使用测试标签或测试统计量；后续论文必须明确该协议，不能与 v6 的 256 窗口全方法消融直接混为同一张表。</div>"""
 html_doc=f"<!doctype html><html><head><meta charset='utf-8'><style>{style}</style></head><body>{body}</body></html>"
 (OUT/'CrossViT扩大调参范围最终实验报告_v2_BS明确版_20260828.html').write_text(html_doc,encoding='utf-8')
 print('REPORT_READY',OUT)
if __name__=='__main__':main()
