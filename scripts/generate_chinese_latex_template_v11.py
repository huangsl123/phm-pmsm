#!/usr/bin/env python3
"""Generate the v14 reviewer-consistent Chinese PHM paper."""
from __future__ import annotations
import re
from pathlib import Path
from bs4 import BeautifulSoup,Tag
from build_word_template_natural_papers import naturalize
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'PHM_会议论文_中英文与图/revision_20260828_v7_crossvit_tuned_bilingual/PHM跨容量定子故障抗遗忘迁移学习_最新中文版_v7_20260828.html'
OUT=ROOT/'PHM_会议论文_中英文与图/revision_20260828_v14_reviewer_consistency'
NAME='PHM-Jinan2026_Huang_AntiForgettingTransfer_FINAL_CN_v14.tex'
FIGS=['fig1_dual_view_current_tight.pdf','fig_crossvit_primary_ablation.pdf','fig_crossvit_semisupervised.pdf','crossvit_tuned_final_dual_domain.pdf','fig_crossvit_distill_confusion.pdf']
CAPS=['时频CrossViT诊断与抗遗忘跨容量迁移学习总体框架。','统一设置下1.0至3.0~kW全方法消融；误差棒为随机种子42和123的样本标准差。','1.0至3.0~kW半监督标签比例实验；误差棒为两个随机种子的样本标准差。','三个方向经验证集选择后的源域和目标域测试准确率；虚线表示80\%目标。','蒸馏模型在源域和目标域上的行归一化混淆矩阵。H表示健康，IC和IT表示线圈间和匝间故障，后缀为旁路电阻。']
TABLE_CAPS=['数据集与评价设置','统一设置下1.0至3.0~kW全方法消融','1.0至3.0~kW半监督实验','验证集配置选择后的最终结果','逐随机种子最终结果']
FORMULAS=[
r'\mathcal{L}_{\mathrm{LwF}}=(1-\alpha)\mathcal{L}_{t}+\alpha T^2\mathrm{KL}\!\left(p_{\theta^*}^{T}(x_t)\Vert p_{\theta}^{T}(x_t)\right)',
r'\mathcal{L}_{\mathrm{Distill}}=\mathcal{L}_{t}+\eta T^2\mathrm{KL}\!\left(p_{\theta^*}^{T}(x_s)\Vert p_{\theta}^{T}(x_s)\right)',
r'\mathcal{L}_{\mathrm{EWC}}=\mathcal{L}_{t}+\frac{\lambda}{2}\sum_jF_j(\theta_j-\theta_j^*)^2',
r'\mathcal{L}_{\mathrm{Replay}}=\mathcal{L}_{t}+\gamma\mathcal{L}_{s}',
r'BS_i=\frac{2A_{s,i}A_{t,i}}{A_{s,i}+A_{t,i}}',
r'WDA_i=\min\!\left(A_{s,i},A_{t,i}\right)',
r'\overline{M}=\frac{1}{R}\sum_{i=1}^{R}M_i,\qquad s_M=\sqrt{\frac{1}{R-1}\sum_{i=1}^{R}(M_i-\overline{M})^2}']

def esc(x):
    x=re.sub(r'\s+',' ',x).strip()
    for a,b in [('\\','\\textbackslash{}'),('&','\\&'),('%','\\%'),('#','\\#'),('_','\\_'),('{','\\{'),('}','\\}')]:x=x.replace(a,b)
    return x

def authors():
    return r'''\author{%
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}cc@{}}
\begin{minipage}{0.45\textwidth}\centering
\normalsize Shilang Huang\\[-0.15ex]
\small Department of Industrial Engineering\\
\small Tsinghua University\\
\small Beijing 100084, China\\
\small huangsl23@mails.tsinghua.edu.cn
\end{minipage} &
\begin{minipage}{0.45\textwidth}\centering
\normalsize Zhenning Li\\[-0.15ex]
\small Department of Industrial Engineering\\
\small Tsinghua University\\
\small Beijing 100084, China\\
\small lizhenning@mail.tsinghua.edu.cn
\end{minipage}\\[3.0em]
\begin{minipage}{0.45\textwidth}\centering
\normalsize Ruiguan Lin\\[-0.15ex]
\small Department of Industrial Engineering\\
\small Tsinghua University\\
\small Beijing 100084, China\\
\small linruiguan@nuaa.edu.cn
\end{minipage} &
\begin{minipage}{0.45\textwidth}\centering
\normalsize Ai He\\[-0.15ex]
\small Institute for Aero Engine\\
\small Tsinghua University\\
\small Beijing 100084, China\\
\small heai@mails.tsinghua.edu.cn
\end{minipage}
\end{tabular*}%
}'''

def table(node,index):
    rows=[]
    for tr in node.find_all('tr'):rows.append([esc(c.get_text(' ',strip=True)) for c in tr.find_all(['th','td'])])
    n=max(map(len,rows));wide=n>2;env='table*' if wide else 'table';width=r'\textwidth' if wide else r'\columnwidth'
    align='l'+'c'*(n-1);lines=[]
    for i,row in enumerate(rows):
        row += ['']*(n-len(row));lines.append(' & '.join(row)+r' \\' + ('\n\\midrule' if i==0 else ''))
    return f'''\\begin{{{env}}}[!t]
\\caption{{{TABLE_CAPS[index]}}}
\\centering\\scriptsize
\\resizebox{{{width}}}{{!}}{{%
\\begin{{tabular}}{{{align}}}
\\toprule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}}}
\\end{{{env}}}'''

def figure(index):
    wide=index in (0,1,3,4);env='figure*' if wide else 'figure';width=r'\textwidth' if index==0 else (r'0.90\textwidth' if index==3 else (r'0.96\textwidth' if wide else r'0.98\columnwidth'))
    caption_setup='\\captionsetup{font=small}\n' if index==0 else ''
    graphic_options=f'width={width}'
    return f'''\\begin{{{env}}}[!t]
\\centering
\\includegraphics[{graphic_options}]{{figures/{FIGS[index]}}}
{caption_setup}\\caption{{{CAPS[index]}}}
\\label{{fig:cn{index+1}}}
\\end{{{env}}}'''

def main():
    markup=naturalize(SRC.read_text(encoding='utf-8'),'cn')
    soup=BeautifulSoup(markup,'html.parser');title=esc(soup.find('h1').get_text(' ',strip=True));abstract=esc(soup.select_one('.abstract').get_text(' ',strip=True).replace('摘要：','',1));keywords=esc(soup.select_one('.keywords').get_text(' ',strip=True).replace('关键词：','',1))
    pre=r'''\documentclass[conference,letterpaper]{IEEEtran}
\IEEEoverridecommandlockouts
\usepackage{fontspec}
\usepackage{xeCJK}
\setmainfont{Liberation Serif}
\setCJKmainfont{Noto Serif CJK SC}
\setCJKsansfont{Noto Sans CJK SC}
\usepackage{graphicx,amsmath,amssymb,booktabs,array,tabularx,makecell,multirow,url,xcolor,cite,stfloats,placeins,balance,flushend,caption}
\captionsetup[figure]{font=footnotesize,skip=2pt}
\captionsetup[table]{font=footnotesize,skip=2pt}
\usepackage{fancyhdr}
\setlength{\headheight}{12pt}\setlength{\footskip}{27pt}
\fancypagestyle{phmregular}{\fancyhf{}\fancyfoot[R]{\scriptsize 2026 Global Reliability and Prognostics and Health Management\\[-1pt](PHM-Ji'nan)}\renewcommand{\headrulewidth}{0pt}\renewcommand{\footrulewidth}{0pt}}
\fancypagestyle{phmfirst}{\fancyhf{}\fancyfoot[L]{\scriptsize \begin{tabular}{@{}l@{}}\rule{0.43\columnwidth}{0.4pt}\\[-1pt]Supported by Grant No. 2025-JKZK-HZ-14.\end{tabular}}\fancyfoot[R]{\scriptsize 2026 Global Reliability and Prognostics and Health Management\\[-1pt](PHM-Ji'nan)}\renewcommand{\headrulewidth}{0pt}\renewcommand{\footrulewidth}{0pt}}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
\renewcommand{\arraystretch}{1.05}
\newcommand{\algorule}{\noindent\rule{\linewidth}{0.6pt}}
\newenvironment{algorithmblock}[1]{%
  \noindent\begin{minipage}{0.98\linewidth}\algorule\vspace{2pt}
  {\small\textbf{#1}}\par\vspace{2pt}\algorule\vspace{2pt}\footnotesize\raggedright
}{\vspace{2pt}\algorule\end{minipage}}
'''
    parts=[pre,f'\\title{{{title}}}',authors(),r'\begin{document}\maketitle\thispagestyle{phmfirst}\pagestyle{phmregular}',f'\\begin{{abstract}}\n{abstract}\n\\end{{abstract}}',f'\\begin{{IEEEkeywords}}\n{keywords}\n\\end{{IEEEkeywords}}']
    fi=ti=qi=0
    for node in soup.body.children:
        if not isinstance(node,Tag) or node.name=='h1' or any(c in node.get('class',[]) for c in ('authors','abstract','keywords')):continue
        if node.name=='h2':
            value=re.sub(r'^\d+\s*','',node.get_text(' ',strip=True));
            if value in ('参考文献',):continue
            parts.append(('\\section*' if value=='致谢' else '\\section')+'{'+esc(value)+'}')
        elif node.name=='h3':parts.append('\\subsection{'+esc(re.sub(r'^\d+\.\d+\s*','',node.get_text(' ',strip=True)))+'}')
        elif node.name=='p':parts.append(esc(node.get_text(' ',strip=True))+'\n')
        elif node.name=='div' and 'formula' in node.get('class',[]):parts.append('\\begin{equation}\n'+FORMULAS[qi]+'\n\\end{equation}');qi+=1
        elif node.name=='div' and 'algo' in node.get('class',[]):parts.append('\\noindent\\textbf{'+esc(node.get_text(' ',strip=True))+'}\n')
        elif node.name=='table':parts.append(table(node,ti));ti+=1
        elif node.name=='div' and 'figure' in node.get('class',[]):parts.append(figure(fi));fi+=1
        elif node.name=='ol':
            parts.append('\\begin{thebibliography}{12}')
            for i,li in enumerate(node.find_all('li'),1):parts.append(f'\\bibitem{{cn{i}}} '+esc(li.get_text(' ',strip=True)))
            parts.append('\\end{thebibliography}')
    parts.extend(['\\balance','\\end{document}'])
    tex='\n\n'.join(parts)
    tex=tex.replace(
        '在滑窗前按连续时间将每条记录划分为70\\%训练、20\\%测试和10\\%验证区',
        '在滑窗前将每条记录划分为70\\%训练、10\\%验证和20\\%测试数据'
    )
    tex=tex.replace(
        '本文直接读取TDMS成员，经抗混叠多相FIR重采样至10 kHz；模型输入均由TDMS电流生成。',
        '本文直接读取TDMS成员，经抗混叠多相FIR重采样至10 kHz；模型输入均由TDMS电流生成。三个分区在时间轴上的实际排列为训练—测试—验证（70/20/10）；按常规训练—验证—测试顺序列出比例并不改变其物理位置。'
    )
    tex=tex.replace(
        '切分 & 每条记录先按70/20/10训练/测试/验证切分',
        '切分 & 70/10/20训练/验证/测试（时间轴：训练/测试/验证）'
    )
    old_algo=r'''\noindent\textbf{算法1 验证集锁定与最终测试 1）所有候选只在训练分区优化；2）每轮计算源域和目标域验证准确率；3）按验证WDA及BS次级准则锁定；4）固定方向配置后，对seed 42、123重新训练；5）每个锁定模型只评估一次源域和目标域测试分区；6）逐seed计算BS/WDA，再汇总均值和样本标准差。}'''
    new_algo=r'''\begin{algorithmblock}{算法1：源域预训练}
\textbf{输入：}源域训练/验证分区，最大轮次 $E_s$，耐心值 $P_s$。\quad
\textbf{输出：}锁定教师 $f_{\theta^*}$。\\
1）由已隔离分区生成原始电流与STFT窗口对；初始化15类CrossViT和AdamW。\\
2）逐epoch打乱源训练批次，计算 $\mathcal L_s$、反向传播并更新骨干与分类头。\\
3）每轮仅计算源验证准确率；改善则保存并清零耐心计数，否则加一。\\
4）达到耐心值后停止，恢复最佳源验证状态；冻结教师副本并据此初始化学生；测试集始终关闭。
\end{algorithmblock}

\begin{algorithmblock}{算法2：有监督抗遗忘迁移}
\textbf{输入：}$f_{\theta^*}$、有标签目标批次、方法 $m$、可选源记忆/Fisher。\quad
\textbf{输出：}验证锁定状态 $\hat\theta_m$。\\
1）令 $\theta\leftarrow\theta^*$；仅Freeze冻结两路patch embedding。需要源样本时采用等批量1:1配对。\\
2）计算目标交叉熵；Fine-tune/Freeze不加保持项；LwF加入目标输入KL且不读取源样本。\\
3）Distill加入源输入KL但忽略源硬标签；EWC加入Fisher二次惩罚；Replay加入源硬标签交叉熵。\\
4）AdamW更新允许训练的参数；每轮计算双域验证WDA/BS，按 $(WDA,BS)$ 字典序改善保存并执行耐心停止。\\
5）恢复最佳验证状态；不访问源域或目标域测试分区。
\end{algorithmblock}

\begin{algorithmblock}{算法3：仅验证集选模与最终测试}
\textbf{输入：}候选集 $\mathcal C$、seed 42/123、监督类型。\quad
\textbf{输出：}锁定配置、checkpoint与测试统计。\\
1）在测试前声明候选集、轮次和并列规则；所有候选仅用训练分区优化。\\
2）监督候选按双域验证WDA排序、BS破同分；DANN/MMD/伪标签采用预设参数和固定末轮。\\
3）无监督目标验证预测只作事后诊断，不影响梯度、参数、checkpoint或停止轮次。\\
4）每方向锁定一个配置；每个seed只评估一次源/目标测试分区。\\
5）逐seed计算 $BS_i,WDA_i$，再报告原值、算术均值和样本标准差；禁止测试后重选。
\end{algorithmblock}'''
    tex=tex.replace(old_algo,new_algo)
    tex=tex.replace(
        '类别0为健康；类别1—7为旁路电阻6、5、4、3、2、1、0.5 Ω的线圈间故障；类别8—14为对应匝间故障。跨容量映射只使用“故障类型+旁路电阻”，不使用容量相关故障百分比。',
        '每个功率的源数据包含两条分别属于线圈间和匝间实验族的零严重度健康基线。代码先验证二者CRC-32完全一致，再将其映射为同一个合并健康基线类，并只保留一个代表记录以避免重复泄漏。所有非零故障类由故障族与旁路电阻共同确定：类别1—7为旁路电阻6、5、4、3、2、1、0.5 Ω的线圈间故障，类别8—14为对应匝间故障，因此形成1+7+7=15个物理类别。容量相关故障百分比不参与类别映射。'
    )
    tex=tex.replace(
        'LwF仅使用目标输入；源样本蒸馏使用源输入但不用其硬标签；EWC使用源Fisher信息；经验回放按1:1源/目标批次联合优化硬标签。DANN、MMD和伪标签严格不使用目标标签。',
        'LwF仅使用目标输入。源样本蒸馏为每个有标签目标批次配对一个等批量、均匀抽样的源记忆批次；源加载器每个epoch重新打乱，教师只在源输入上产生软标签，蒸馏项不使用源硬标签，而目标交叉熵只在有标签目标样本上计算。EWC使用源Fisher信息；经验回放按1:1源/目标批次联合优化硬标签。DANN、MMD和伪标签不使用目标训练标签。'
    )
    tex=tex.replace(
        '选模 & 仅验证集；测试集锁定后一次评估',
        '选模 & 监督方法用双域验证WDA；无监督方法用固定末轮；锁定后测试'
    )
    tex=tex.replace(
        '类别键 & 故障类型+旁路电阻',
        '类别键 & 合并健康基线；非零类为故障族+旁路电阻'
    )
    tex=tex.replace(
        '方向专用参数选择采用既定的蒸馏或经验回放目标、标签映射和数据切分。验证搜索包括60组初筛与15组1.0→1.5 kW局部精调。',
        '统一消融是唯一用于方法间直接比较的协议。方向专用结果属于独立的部署工作点研究，改变了每类窗口上限、归一化方式和骨干规模，不能与统一消融中的基线作直接优劣比较。该研究保持既定的蒸馏或经验回放目标、标签映射和数据切分，并采用仅验证集的60组初筛与15组1.0→1.5 kW局部精调。'
    )
    tex=tex.replace('\\caption{验证集配置选择后的最终结果}', '\\caption{独立的验证集配置选择最终工作点研究}')
    tex=tex.replace(
        '本研究每个“容量—类别”只有一条长记录。',
        '监督方法按双域验证WDA及BS并列规则选模。严格无监督的DANN、MMD和伪标签使用预先声明的超参数和固定末轮；目标验证准确率只用于事后诊断图，不影响参数、停止轮次或checkpoint。所有方法均在锁定后只评估一次测试集。\n\n本研究每个“容量—类别”只有一条长记录。'
    )
    tex=tex.replace('源样本蒸馏和经验回放最稳定。', '源样本蒸馏和经验回放在两随机种子实验中取得最佳观测双域平衡。')
    OUT.mkdir(parents=True,exist_ok=True);(OUT/NAME).write_text(tex,encoding='utf-8');print(OUT/NAME)
if __name__=='__main__':main()
