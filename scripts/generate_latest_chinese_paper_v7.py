#!/usr/bin/env python3
"""Generate the latest Chinese paper with locked tuned CrossViT results."""
from __future__ import annotations
import base64,csv,html
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'PHM_会议论文_中英文与图/revision_20260828_v7_crossvit_tuned_chinese'
V6=ROOT/'result_upgrade/paper_revision_crossvit_full_tokenresidual_20260827'
SEMI=ROOT/'result_upgrade/paper_revision_crossvit_semisupervised_20260827'
FINAL=ROOT/'result_upgrade/crossvit_locked_final_20260828'

def read(path):
 with path.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def img(name):
 p=OUT/'figures'/name; return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
def tab(headers,rows,cls=''):
 return f"<table class='{cls}'><thead><tr>"+''.join(f'<th>{html.escape(str(h))}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table>'
def metric(r,k):return f"{float(r[k+'_mean']):.2f}±{float(r[k+'_sd']):.2f}"

def main():
 primary=[r for r in read(V6/'aggregated_results.csv') if r['direction']=='1.0kW_to_3.0kW']
 semi=read(SEMI/'aggregated_results.csv'); final=read(FINAL/'aggregated_results.csv'); raw=read(FINAL/'all_runs.csv')
 names={'source_only':'仅源域','fine_tune':'微调','freeze_input':'冻结','dann':'DANN','mmd':'MMD','pseudo':'伪标签','lwf':'LwF','distill':'蒸馏','ewc':'EWC','replay':'经验回放','labeled_only':'仅标注数据','fixmatch':'FixMatch'}
 t2=[[names[r['method']],metric(r,'source_accuracy'),metric(r,'target_accuracy'),metric(r,'balance_score'),metric(r,'worst_domain_accuracy')] for r in primary]
 t3=[[f"{100*float(r['fraction']):.0f}%",names[r['method']],metric(r,'source_accuracy'),metric(r,'target_accuracy'),metric(r,'balance_score'),metric(r,'worst_domain_accuracy')] for r in semi]
 dirs=['1.0→3.0 kW','1.0→1.5 kW','1.5→3.0 kW']
 t4=[[dirs[i],names[r['method']],metric(r,'source_accuracy'),metric(r,'target_accuracy'),metric(r,'balance_score'),metric(r,'worst_domain_accuracy')] for i,r in enumerate(final)]
 t5=[[r['direction'].replace('kW_to_','→'),r['seed'],f"{float(r['source_accuracy']):.2f}",f"{float(r['target_accuracy']):.2f}",f"{float(r['balance_score']):.2f}",f"{float(r['worst_domain_accuracy']):.2f}"] for r in raw]
 style="""
@page{size:A4;margin:18mm 17mm}body{font-family:'Noto Serif CJK SC','SimSun',serif;color:#171717;line-height:1.62;font-size:10.5pt}h1{text-align:center;font-size:20pt;margin:0 0 12px 0}h2{font-size:14pt;color:#17365d;border-bottom:1px solid #7996b5;padding-bottom:3px;page-break-after:avoid}h3{font-size:11.5pt;color:#244b73;page-break-after:avoid}.authors{text-align:center;margin:8px}.abstract{border:1px solid #aaa;background:#f7f9fb;padding:10px}.keywords{margin:7px 0}.figure{text-align:center;margin:13px 0;page-break-inside:avoid}.figure img{width:15.5cm;height:auto}.caption{font-size:9pt;margin-top:4px}.formula{text-align:center;font-family:'Times New Roman',serif;font-size:12pt;margin:8px}.algo{border-top:2px solid #555;border-bottom:2px solid #555;padding:7px;margin:10px 0;font-size:9.5pt}table{width:100%;border-collapse:collapse;margin:10px 0 16px;font-size:8.3pt;page-break-inside:avoid}th,td{border:1px solid #777;padding:4px;text-align:center}th{background:#dce8f2}.small{font-size:7.5pt}.note{background:#fff4ce;border-left:5px solid #d59b18;padding:9px}.ok{background:#e8f5e9;border-left:5px solid #3b8240;padding:9px}.page{page-break-before:always}.refs{font-size:8.7pt}.eqnote{font-weight:bold;color:#8b1a1a}
"""
 body=f"""
<h1>面向永磁同步电机跨容量定子故障诊断的抗遗忘迁移学习</h1>
<div class='authors'>黄诗琅<sup>1</sup>，李振宁<sup>1</sup>，林瑞冠<sup>1</sup>，何艾<sup>2</sup><br><sup>1</sup>清华大学工业工程系，北京 100084；<sup>2</sup>清华大学航空发动机研究院，北京 100084</div>
<div class='abstract'><b>摘要：</b>针对永磁同步电机额定容量变化导致的故障分布偏移以及目标域适应引发的源域遗忘问题，本文提出并重新验证一种基于双视图交叉注意力视觉Transformer（CrossViT）的抗遗忘迁移学习框架。数据处理从原始TDMS三相电流出发，按“故障类型+旁路电阻”统一为15类，在滑窗前按连续时间将每条记录划分为70%训练、20%测试和10%验证区，并设置8192点保护带。修正后的CrossViT在池化前令64个时间token与128个频谱token进行双向交叉注意力，避免旧实现中单token注意力退化。本文首先在统一参数下完成三方向、十方法、两随机种子的全方法消融，并进一步在不改变蒸馏/经验回放策略的前提下，仅依靠验证集扩大数据量、模型容量和超参数范围。最终锁定配置在1.0→3.0、1.0→1.5和1.5→3.0 kW上的平均最差域准确率分别为84.69±5.26%、85.83±1.83%和84.72±3.39%，相应平衡分数为86.95±2.39%、87.81±0.11%和88.48±2.58%。六次独立最终测试的最差域准确率均超过80%。平衡分数按每个seed的源域与目标域准确率先计算调和平均，再求均值和样本标准差，测试集不参与选模。</div>
<div class='keywords'><b>关键词：</b>永磁同步电机；定子故障；迁移学习；灾难性遗忘；交叉注意力；知识蒸馏；经验回放</div>

<h2>1 引言</h2>
<p>永磁同步电机广泛应用于制造、交通和能源转换系统。定子绕组故障会引起效率下降、热应力升高和非计划停机。近年来深度学习显著提高了复杂电流信号的表征能力，但常规方法通常假设训练数据与部署数据独立同分布。当额定容量从1.0 kW变化到1.5或3.0 kW时，电流幅值、谐波结构以及同一旁路电阻对应的故障百分比都会改变，源域分类器因而难以直接迁移。</p>
<p>本文将跨容量诊断定义为“目标域适应—源域保持”的双目标问题。我们从源TDMS文件重新构建数据链，消除初稿中容量相关标签编码、稀疏CSV降采样、重叠窗后随机切分以及测试集选模等有效性威胁。在统一共享分类头下，比较目标域微调、冻结、无回放学习而不遗忘（LwF）、源样本软蒸馏、弹性权重固化（EWC）、经验回放、域对抗网络（DANN）、最大均值差异（MMD）和伪标签。</p>
<p>本文贡献如下：（1）建立基于物理故障语义、先切分后窗口化的防泄漏数据协议；（2）修复CrossViT，使双分支在池化前进行非退化token级交叉注意力；（3）明确区分LwF、源样本蒸馏、EWC与硬标签回放，并完成三方向全方法消融；（4）在策略不变且测试集隔离的条件下扩大验证调参范围，使三个方向的最终双域WDA均超过80%；（5）统一采用逐seed计算的等权调和BS与WDA。</p>

<h2>2 相关工作</h2><h3>2.1 双视图故障诊断</h3>
<p>卷积网络能够捕获局部冲击和谐波模式，Transformer则有利于建模长程依赖。短时傅里叶变换（STFT）把非平稳电流映射到时频平面。双视图网络分别编码原始时间序列与STFT，再通过交叉注意力交换信息，可避免过早拼接造成的信息损失。</p>
<h3>2.2 迁移学习与域适应</h3><p>DANN通过梯度反转学习域不变特征，MMD最小化源域与目标域的核均值差异，伪标签利用高置信目标预测产生临时监督。然而边缘分布对齐并不保证类别条件对应，尤其在不同容量间类簇位置发生重排时，可能保持源域性能却把目标类对齐到错误类别。</p>
<h3>2.3 持续学习与知识保持</h3><p>EWC依据源任务Fisher信息限制重要参数变化；LwF在目标输入上保持教师响应且不存储源样本；源样本蒸馏在教师可信的源输入上匹配软输出；经验回放则以有限源样本及硬标签联合训练。四者相关但不可混称。</p>

<h2>3 方法</h2><div class='figure'><img width='585' src='{img('fig1_content_preserved_larger_text.png')}'><div class='caption'>图1　初稿CrossViT总体框架的内容保留版。所有阶段、模块、连线、示例和技术含义不变，仅依据审稿意见增大字号、改善间距并重新导出。</div></div>
<h3>3.1 问题定义与双视图构造</h3><p>记源域和目标域为 D<sub>s</sub>={{(x<sub>i</sub><sup>s</sup>,y<sub>i</sub><sup>s</sup>)}} 与 D<sub>t</sub>={{(x<sub>i</sub><sup>t</sup>,y<sub>i</sub><sup>t</sup>)}}，共享15类标签空间。类别0为健康；类别1—7为旁路电阻6、5、4、3、2、1、0.5 Ω的线圈间故障；类别8—14为对应匝间故障。跨容量映射只使用“故障类型+旁路电阻”，不使用容量相关故障百分比。</p>
<p>时间视图为8192×3三相电流窗。每相去均值，统一消融采用逐窗三相共享RMS；扩大调参阶段则采用仅由同一功率训练分区估计的固定RMS，从而保留类间绝对幅值差异。STFT使用256点Hann窗、192点重叠和256点变换，得到3×129×125频谱。</p>
<h3>3.2 修正CrossViT骨干</h3><p>时间卷积把信号映射为64个token，频谱卷积产生128个token。统一消融使用96维、2层、4头；扩大调参锁定模型为192维、3层、6头、dropout 0.10。时间CLS查询全部频谱patch，频谱CLS查询全部时间patch，随后将两个交叉注意力CLS与两个patch全局均值拼接，并接共享15类分类头。旧实现在全局池化后对长度1序列做注意力，权重恒为1，已停用。</p>
<h3>3.3 抗遗忘迁移目标</h3><div class='formula'>L<sub>LwF</sub>=(1−α)L<sub>t</sub>+αT²KL(p<sub>teacher</sub><sup>T</sup>(x<sub>t</sub>)||p<sub>student</sub><sup>T</sup>(x<sub>t</sub>))</div><div class='formula'>L<sub>Distill</sub>=L<sub>t</sub>+ηT²KL(p<sub>teacher</sub><sup>T</sup>(x<sub>s</sub>)||p<sub>student</sub><sup>T</sup>(x<sub>s</sub>))</div><div class='formula'>L<sub>EWC</sub>=L<sub>t</sub>+(λ/2)Σ<sub>j</sub>F<sub>j</sub>(θ<sub>j</sub>−θ<sub>j</sub><sup>*</sup>)²</div><div class='formula'>L<sub>Replay</sub>=L<sub>t</sub>+γL<sub>s</sub></div>
<p>LwF仅使用目标输入；源样本蒸馏使用源输入但不用其硬标签；EWC使用源Fisher信息；经验回放按1:1源/目标批次联合优化硬标签。DANN、MMD和伪标签严格不使用目标标签。</p>
<div class='algo'><b>算法1　验证集锁定与最终测试</b><br>1）所有候选只在训练分区优化；2）每轮计算源域和目标域验证准确率；3）按验证WDA及BS次级准则锁定；4）固定方向配置后，对seed 42、123重新训练；5）每个锁定模型只评估一次源域和目标域测试分区；6）逐seed计算BS/WDA，再汇总均值和样本标准差。</div>
<h3>3.4 双域评价指标</h3><div class='formula'>BS<sub>i</sub>=2A<sub>s,i</sub>A<sub>t,i</sub>/(A<sub>s,i</sub>+A<sub>t,i</sub>)　　(1)</div><div class='formula'>WDA<sub>i</sub>=min(A<sub>s,i</sub>,A<sub>t,i</sub>)　　(2)</div><div class='formula'>M̄=(1/R)ΣM<sub>i</sub>，　s<sub>M</sub>=√[Σ(M<sub>i</sub>−M̄)²/(R−1)]　　(3)</div>
<p class='eqnote'>计算顺序：必须先对每个seed分别计算BS<sub>i</sub>和WDA<sub>i</sub>，再对指标求均值与样本标准差；不能先平均源域和目标准确率后再计算一次BS。</p>
<p>例如1.0→3.0 kW、seed 42：BS<sub>42</sub>=2×88.41×88.87/(88.41+88.87)=88.64%；seed 123的BS为85.26%。最终BS均值为(88.64+85.26)/2=86.95%，样本标准差为2.39%。</p>

<h2>4 实验</h2><h3>4.1 数据集与设置</h3><p>实验使用KAIST/Mendeley三相永磁同步电机定子故障数据集，包含1.0、1.5、3.0 kW电机，转速3000 r/min，原始电流采样率100 kHz、单工况120 s。本文直接读取TDMS成员，经抗混叠多相FIR重采样至10 kHz；旧CSV不作为模型输入。</p>
{tab(['项目','设置'],[['类别','15：健康+7线圈间+7匝间'],['类别键','故障类型+旁路电阻'],['切分','每条记录先按70/20/10训练/测试/验证切分'],['窗口/步长','8192/512，边界设置8192点保护带'],['统一消融','每类最多256窗，96维/2层/4头'],['扩大调参','每类最多512窗，192维/3层/6头'],['随机种子','42、123；报告样本标准差'],['选模','仅验证集；测试集锁定后一次评估']])}
<h3>4.2 统一参数全方法消融</h3><p>表2给出1.0→3.0 kW统一参数基准。无监督DANN、MMD和伪标签没有恢复目标类别对应；蒸馏具有最高BS，经验回放具有最高WDA。该表用于公平方法比较，不与扩大调参表直接合并。</p>
{tab(['方法','源域(%)','目标域(%)','BS(%)','WDA(%)'],t2,'small')}
<div class='figure'><img width='585' src='{img('fig_crossvit_primary_ablation.png')}'><div class='caption'>图2　统一参数下1.0→3.0 kW全方法消融。误差棒为两个seed的样本标准差。</div></div>
<h3>4.3 半监督标签比例实验</h3>{tab(['标签比例','方法','源域(%)','目标域(%)','BS(%)','WDA(%)'],t3,'small')}
<div class='figure'><img width='585' src='{img('fig_crossvit_semisupervised.png')}'><div class='caption'>图3　1.0→3.0 kW半监督标签比例实验。20%标签时两种方法的平均WDA首次超过70%。</div></div>
<h3>4.4 策略不变的扩大调参与最终结果</h3><p>扩大调参不改变蒸馏或经验回放的损失定义，也不改变标签映射和切分。验证搜索包括60组初筛与15组1.0→1.5 kW局部精调。锁定配置分别为：1.0→3.0采用Distill（lr=1×10<sup>−4</sup>，η=0.1，T=4）；1.0→1.5采用Replay（lr=2.5×10<sup>−4</sup>，γ=1）；1.5→3.0采用Replay（lr=1×10<sup>−4</sup>，γ=4）。</p>
{tab(['方向','策略','源域(%)','目标域(%)','BS(%)','WDA(%)'],t4)}
<div class='figure'><img width='585' src='{img('crossvit_tuned_final_dual_domain.png')}'><div class='caption'>图4　验证锁定后的三方向双域最终测试结果。虚线表示80%目标。</div></div>
<h3>4.5 逐seed结果与BS复算</h3>{tab(['方向','Seed','源域(%)','目标域(%)','BS(%)','WDA(%)'],t5)}
<p>六次最终运行的WDA均不低于80%，因此聚合结果不是由某个高分seed掩盖失败seed。1.0→3.0的较大源域标准差表明随机初始化仍有影响；未来应增加seed数量。</p>
<h3>4.6 混淆矩阵与局限</h3><div class='figure'><img width='585' src='{img('fig_crossvit_distill_confusion.png')}'><div class='caption'>图5　蒸馏模型双域行归一化混淆矩阵示例。H为健康，IC/IT为线圈间/匝间故障，后缀为旁路电阻。</div></div>
<p>本研究每个“容量—类别”只有一条长记录。时间区域隔离能够避免窗口重叠泄漏，但不能替代跨电机、跨采集日期或重复故障安装验证。扩大调参使用方向专用配置，适合部署优化，但其数值不能被解释为所有方法在同一超参数下的公平消融结果。两个随机种子仍不足以精确刻画方差。</p>

<h2>5 结论</h2><p>本文从原始TDMS重新构建15类跨容量定子故障数据，修复CrossViT单token交叉注意力退化，并在防泄漏协议下系统比较无监督域适应、监督迁移和四类抗遗忘机制。统一消融表明边缘分布对齐难以恢复跨容量类别对应，源样本蒸馏和经验回放最稳定。在不改变策略的扩大调参阶段，通过训练区固定RMS、增加样本量和模型容量、扩大验证超参数范围，三个方向两seed平均WDA分别达到84.69%、85.83%和84.72%，六次最终运行均超过80%。BS采用逐seed等权调和平均并与WDA共同报告，从而同时反映双域整体性能与较弱域下界。未来工作将扩展到独立电机与日期、增加随机种子，并研究统一超参数下的类条件适应。</p>
<h2>致谢</h2><p>本研究得到智能控制实验室自主科研项目（2025-JKZK-HZ-14）支持。作者使用AI辅助工具进行语言润色、格式整理和代码检查；数据决策、实验结果与技术结论均由作者核验。</p>
<h2>参考文献</h2><ol class='refs'><li>Zhang Y, Li Y F. Prognostics and health management of lithium-ion battery using deep learning methods: A review. Renewable and Sustainable Energy Reviews, 2022.</li><li>Wang H, Li C, Li Y F. Large-scale visual language model boosted by contrast domain adaptation for intelligent industrial visual monitoring. IEEE TII, 2024.</li><li>Cao H, et al. Unsupervised domain-shared convolutional neural network for bearing fault transfer diagnosis. ICCSE, 2021.</li><li>Yang B, et al. A transfer learning method for intelligent fault diagnosis from laboratory machines to real-case machines. SDPC, 2018.</li><li>Du Z, et al. A hybrid transfer learning method for intelligent fault diagnosis of machinery under variable operating conditions. PHM-Qingdao, 2019.</li><li>Xing S, et al. Dual-domain signal fusion adversarial network based Vision Transformer for cross-domain fault diagnosis. PHM-Hangzhou, 2023.</li><li>Kirkpatrick J, et al. Overcoming catastrophic forgetting in neural networks. PNAS, 2017.</li><li>Hinton G, Vinyals O, Dean J. Distilling the knowledge in a neural network. 2015.</li><li>Li Z, Hoiem D. Learning without forgetting. IEEE TPAMI, 2018.</li><li>Gretton A, et al. A kernel two-sample test. JMLR, 2012.</li><li>Ganin Y, et al. Domain-adversarial training of neural networks. JMLR, 2016.</li><li>Jung W, et al. Vibration and current dataset of three-phase permanent magnet synchronous motors with stator faults. Data in Brief, 2023.</li></ol>
"""
 doc=f"<!doctype html><html><head><meta charset='utf-8'><title>最新中文论文v7</title><style>{style}</style></head><body>{body}</body></html>"
 (OUT/'PHM跨容量定子故障抗遗忘迁移学习_最新中文版_v7_20260828.html').write_text(doc,encoding='utf-8')
 print('CHINESE_PAPER_READY',OUT)
if __name__=='__main__':main()
