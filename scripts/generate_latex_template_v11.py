#!/usr/bin/env python3
"""Generate the v14 reviewer-consistent English PHM paper."""
from __future__ import annotations
import re,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'PHM_会议论文_中英文与图/revision_20260827_v6_crossvit_corrected/PHM-Jinan2026_Huang_AntiForgettingTransfer_REVISED_REVIEW_v6_CrossViT_20260827.tex'
OUT=ROOT/'PHM_会议论文_中英文与图/revision_20260828_v14_reviewer_consistency'
NAME='PHM-Jinan2026_Huang_AntiForgettingTransfer_FINAL_EN_v14.tex'

def replace(s,a,b):
    if a not in s:raise RuntimeError('missing anchor: '+a[:100])
    return s.replace(a,b)
def between(s,a,b,new):
    i=s.index(a)+len(a);j=s.index(b,i);return s[:i]+'\n'+new.strip()+'\n'+s[j:]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'figures').exists():shutil.rmtree(OUT/'figures')
    (OUT/'figures').mkdir()
    for name in (
        'fig_crossvit_all_directions.pdf', 'fig_crossvit_all_directions.png',
        'fig_crossvit_distill_confusion.pdf', 'fig_crossvit_distill_confusion.png',
        'fig_crossvit_primary_ablation.pdf', 'fig_crossvit_primary_ablation.png',
        'fig_crossvit_semisupervised.pdf', 'fig_crossvit_semisupervised.png',
    ):
        shutil.copy2(SRC.parent/'figures'/name,OUT/'figures'/name)
    shutil.copy2(ROOT/'PHM_会议论文_中英文与图/crossvit_tuned_final_20260828/figures/crossvit_tuned_final_dual_domain.pdf',OUT/'figures/crossvit_tuned_final_dual_domain.pdf')
    shutil.copy2(ROOT/'PHM_会议论文_中英文与图/fig1_dual_view_current_v14_tight.pdf',OUT/'figures/fig1_dual_view_current_tight.pdf')
    shutil.copy2(ROOT/'PHM_会议论文_中英文与图/fig1_dual_view_current_v14.svg',OUT/'figures/fig1_dual_view_current.svg')
    s=SRC.read_text(encoding='utf-8')
    s=s.replace(r'\algorule\vspace{2pt}\footnotesize',r'\algorule\vspace{2pt}\footnotesize\raggedright')
    abstract=r'''Cross-capacity stator-fault diagnosis is challenging because changes in rated motor capacity alter current amplitude and harmonic structure, while target-domain adaptation can erase source-domain knowledge. This paper develops an anti-forgetting transfer-learning framework using a dual-view cross-attention vision transformer (CrossViT). Raw three-phase-current TDMS recordings are aligned into 15 physical classes by fault type and bypass resistance. Each recording is split before windowing into contiguous 70\% training, 10\% validation, and 20\% test regions, with guard bands preventing cross-split overlap. The model converts an 8192-by-3 current window and its 3-by-129-by-125 short-time Fourier transform into 64 temporal and 128 spectral tokens and performs bidirectional cross-attention before pooling. Ten transfer methods are compared under unified settings, followed by validation-only direction-specific configuration selection for source-sample distillation and experience replay. Balance Score (BS) is the per-seed equal-weight harmonic mean of source and target accuracy, and Worst-domain Accuracy (WDA) is their minimum. The selected models achieve source/target accuracies of $84.69\pm5.26\%$/$89.45\pm0.82\%$, $85.83\pm1.83\%$/$89.94\pm1.78\%$, and $92.59\pm1.60\%$/$84.72\pm3.39\%$ on 1.0-to-3.0, 1.0-to-1.5, and 1.5-to-3.0~kW, respectively. The corresponding BS values are $86.95\pm2.39\%$, $87.81\pm0.11\%$, and $88.48\pm2.58\%$, and every final run has WDA above 80\%.'''
    s=between(s,'\\begin{abstract}','\\end{abstract}',abstract)
    old='''This paper treats cross-capacity diagnosis as an adaptation-and-retention problem. The deployed model is required to recognize the target motor without losing the source motor. We first reconstruct the public dataset from the original TDMS files and remove four threats to validity found in the initial submission: domain-specific label encoding, unfiltered sparse CSV decimation, random splitting after overlapping-window generation, and test-set-based configuration selection. We then compare target-only fine-tuning, layer freezing, LwF, source-sample distillation, EWC, experience replay, DANN, MMD, and pseudo-labeling with one shared classifier and a common split protocol.

The contributions are threefold. First, we provide a leakage-resistant preprocessing and evaluation protocol that aligns all capacities through physical fault semantics and separates time regions before window generation. Second, we correct the originally intended dual-view CrossViT so that class tokens attend non-singleton patch sequences before pooling; raw current and native STFT inputs are now used consistently in code and paper. Third, we give mutually exclusive implementations of four anti-forgetting mechanisms and report repeated-run source, target, Balance Score, and WDA results for ten methods in three transfer directions, plus a five-level semi-supervised study. The revision withdraws all results produced by the earlier compromised or architecture-inconsistent pipelines.'''
    new='''This paper treats cross-capacity diagnosis as an adaptation-and-retention problem: one deployed model must recognize the target motor without losing the source motor. The study compares target-only fine-tuning, layer freezing, LwF, source-sample distillation, EWC, experience replay, DANN, MMD, and pseudo-labeling with one shared classifier and a common split protocol.

The contributions are threefold. First, we provide a leakage-resistant preprocessing and evaluation protocol that aligns capacities through physical fault semantics and separates time regions before window generation. Second, we design a dual-view CrossViT whose class tokens attend non-singleton patch sequences before pooling, allowing raw-current and STFT representations to interact directly. Third, we provide distinct implementations of four anti-forgetting mechanisms, report a multi-direction full-method ablation and a semi-supervised study, and obtain WDA above 80\% in every final run through validation-only direction-specific configuration selection.'''
    s=replace(s,old,new)
    s=replace(s,"In the revised experiments, a CrossViT-style dual-branch backbone represents raw-current and STFT views separately and exchanges information through bidirectional token-level cross-attention. This preserves the original paper's time--frequency modeling intent while making the executable model consistent with Fig.~\\ref{fig:workflow}.","The CrossViT dual-branch backbone represents raw-current and STFT views separately and exchanges information through bidirectional token-level cross-attention, thereby retaining complementary temporal and spectral evidence.")
    s=replace(s,"Figure~\\ref{fig:workflow} preserves every conceptual stage, module, connection, and example from the initial submission while implementing the reviewer's readability request through enlarged internal typography, improved spacing, and vector re-export. The corrected implementation now follows its intended dual-view CrossViT structure; the following subsections give the executable details.","Figure~\\ref{fig:workflow} summarizes data construction, dual-view diagnosis, source pre-training, transfer, and dual-domain evaluation. The following subsections give the executable details.")
    s=replace(s,"Content-preserving revision of the original CrossViT conceptual framework. All submitted stages, modules, connections, examples, and technical meanings remain unchanged; only internal typography, spacing, alignment, and vector export were revised for legibility in response to Reviewer~3.","Overall framework of the time--frequency CrossViT diagnosis and anti-forgetting cross-capacity transfer pipeline.")
    s=s.replace(
        r'\includegraphics[width=0.99\textwidth]{figures/fig1_content_preserved_larger_text.pdf}',
        r'\includegraphics[width=\textwidth]{figures/fig1_dual_view_current_tight.pdf}',
    )
    s=s.replace(
        r'\caption{Overall framework of the time--frequency CrossViT diagnosis and anti-forgetting cross-capacity transfer pipeline.}',
        r'\captionsetup{font=small}\caption{Overall framework of the time--frequency CrossViT diagnosis and anti-forgetting cross-capacity transfer pipeline.}',
    )
    s=s.replace('The validated classifier is shared by all domains','The classifier is shared by all domains').replace('Denoting this corrected feature extractor','Denoting this feature extractor')
    s=replace(s,"Using a single state dictionary and head is essential: source and target accuracy cannot be obtained by switching between domain-specific experts. The legacy implementation pooled both branches to one token before attention, making every attention weight trivially one; that implementation and its results are not used here.","A single state dictionary and classification head are used for both domains, so source and target accuracy always characterize the same deployed model.")
    s=s.replace('The completed supervised experiments were locked by maximum mean validation WDA, with their recorded validation-only secondary criterion resolving numerical ties. We retain those locks rather than reselecting configurations after observing test results. Test metrics are descriptive only and are evaluated after locking. The ambiguous reward and forgetting-penalty forms used in earlier drafts are removed.','Configurations are selected by maximum mean validation WDA, with validation BS resolving numerical ties. Test metrics are evaluated only after configuration and checkpoint selection.')
    s=s.replace('Each original class recording','Each class recording').replace('View normalization is performed independently inside each window without fitting statistics to validation or test data. The earlier CSV and engineered-feature results are not mixed with these experiments.','For the unified ablation, normalization is performed independently inside each window without fitting validation or test statistics.')
    s=s.replace('Corrected Dataset and Evaluation Settings','Dataset and Evaluation Settings').replace('Item & Revised setting','Item & Setting').replace('Three-phase current from original TDMS','Three-phase current from raw TDMS')
    s=s.replace('Per recording, 70/20/10 train/test/validation before windowing','70/10/20 train/val/test (time order: train/test/val)')
    s=s.replace('under the corrected 15-class CrossViT protocol','under the unified 15-class CrossViT protocol').replace('Complete 1.0-to-3.0~kW Ablation Under the Corrected Protocol','Complete 1.0-to-3.0~kW Ablation Under Unified Settings').replace('Figure~\\ref{fig:ablation} visualizes this corrected comparison.','Figure~\\ref{fig:ablation} visualizes this comparison.')
    s=s.replace('Corrected CrossViT semi-supervised results.','CrossViT semi-supervised results.').replace('Corrected CrossViT comparison across all three transfer directions.','CrossViT comparison across all three transfer directions.')
    # Explicit explanation of every mean+-spread entry.
    anchor='''The primary direction is 1.0-to-3.0~kW. All candidates use seeds 42 and 123.'''
    explanation=r'''Throughout the text and tables, $x\pm y$ denotes the arithmetic mean $x$ plus or minus the sample standard deviation $y$ over the two independent random seeds 42 and 123. The ``$\pm$'' term describes run-to-run variability from stochastic initialization and optimization; it is not a confidence interval, measurement error, or accuracy tolerance. With only two seeds, the sample standard deviation is an initial sensitivity indicator rather than a precise population-variance estimate.

'''
    s=replace(s,anchor,explanation+anchor)
    tuned=r'''
\subsection{Direction-Specific Configuration Selection}
The full ablation uses a common architecture and common method settings for fair comparison. The final operating point in each direction is selected through a validation-only search over learning rate, retention weight, temperature, and training duration. The search uses at most 512 windows per class, a fixed RMS estimated only from the corresponding capacity's training partition, and a 192-dimensional CrossViT with three layers, six heads, and dropout 0.10. The selected settings are Distill with learning rate $10^{-4}$, $\eta=0.1$, and $T=4$ for 1.0-to-3.0~kW; Replay with learning rate $2.5\times10^{-4}$ and $\gamma=1$ for 1.0-to-1.5~kW; and Replay with learning rate $10^{-4}$ and $\gamma=4$ for 1.5-to-3.0~kW.

\begin{table}[!t]
\caption{Final Results After Validation-Only Configuration Selection}
\label{tab:tuned}
\centering\scriptsize\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{L{1.20cm} L{1.05cm} C{1.30cm} C{1.30cm} C{1.20cm} C{1.20cm}}
\toprule
Direction & Strategy & Source (\%) & Target (\%) & BS (\%) & WDA (\%)\\
\midrule
1.0$\to$3.0 & Distill & $84.69\pm5.26$ & $89.45\pm0.82$ & $86.95\pm2.39$ & $84.69\pm5.26$\\
1.0$\to$1.5 & Replay & $85.83\pm1.83$ & $89.94\pm1.78$ & $87.81\pm0.11$ & $85.83\pm1.83$\\
1.5$\to$3.0 & Replay & $92.59\pm1.60$ & $84.72\pm3.39$ & $88.48\pm2.58$ & $84.72\pm3.39$\\
\bottomrule
\end{tabular}
\end{table}

For 1.0-to-3.0~kW, seed 42 gives $A_s=88.41\%$ and $A_t=88.87\%$, hence $BS=2(88.41)(88.87)/(88.41+88.87)=88.64\%$ and $WDA=88.41\%$. Seed 123 gives $BS=85.26\%$ and $WDA=80.97\%$. BS is therefore aggregated as $(88.64+85.26)/2=86.95\%$, with sample standard deviation $2.39\%$. This per-seed order is used for every reported BS and WDA. Across the six final runs, the minimum WDA is $80.97\%$.

\begin{figure}[!t]
\centering
\includegraphics[width=0.98\columnwidth]{figures/crossvit_tuned_final_dual_domain.pdf}
\caption{Source and target test accuracy for the three validation-selected configurations. The dashed line marks 80\%. Error bars are sample standard deviations over seeds 42 and 123.}
\label{fig:tuned}
\end{figure}
'''
    s=replace(s,'\\subsection{Visualization Analysis}',tuned+'\n\\subsection{Visualization Analysis}')
    old_conclusion=s[s.index('\\section{Conclusion}'):s.index('\\FloatBarrier')]
    conclusion=r'''\section{Conclusion}
This paper develops an anti-forgetting CrossViT framework for cross-capacity stator-fault diagnosis. Raw three-phase currents are mapped to a shared 15-class physical label space, continuous records are split before windowing, and validation-only selection keeps test blocks isolated. The dual-view backbone exchanges information between temporal and spectral patch sequences, while distillation, LwF, EWC, and replay provide distinct retention mechanisms. BS is the per-seed equal-weight harmonic mean of source and target accuracy, and WDA is their minimum.

The unified ablation shows that marginal alignment through DANN, MMD, or pseudo-labeling does not reliably recover cross-capacity class correspondence. Source-sample distillation and experience replay provide the most stable balance between adaptation and retention. Direction-specific validation selection yields mean WDA values of $84.69\%$, $85.83\%$, and $84.72\%$ for 1.0-to-3.0, 1.0-to-1.5, and 1.5-to-3.0~kW, respectively, and all six final runs exceed 80\% WDA. Future work will evaluate independent motors and acquisition dates, add random seeds, and study class-conditional adaptation under a unified deployment configuration.

'''
    s=s.replace(old_conclusion,conclusion)
    s=s.replace('legacy CSV', 'pre-exported CSV')
    s=s.replace(
        'DANN learns domain-invariant features through a gradient-reversal domain classifier',
        'A Domain-Adversarial Neural Network (DANN) learns domain-invariant features through a gradient-reversal domain classifier',
    ).replace(
        'MMD-based methods minimize a kernel discrepancy',
        'Maximum Mean Discrepancy (MMD)-based methods minimize a kernel discrepancy',
    ).replace(
        'EWC constrains parameters according to their source-task Fisher information',
        'Elastic Weight Consolidation (EWC) constrains parameters according to their source-task Fisher information',
    ).replace(
        'and LwF preserves old-task responses',
        'and Learning without Forgetting (LwF) preserves old-task responses',
    )
    s=replace(s,
        'The physical label key is the pair of fault type and bypass resistance. Class 0 is the shared healthy recording; classes 1--7 are inter-coil faults at 6, 5, 4, 3, 2, 1, and 0.5~$\\Omega$; classes 8--14 are the corresponding inter-turn faults. Fault percentages differ across capacities and are not used as cross-domain class identifiers.',
        'The source data contain two fault-family-specific zero-severity baseline members per capacity. Their CRC-32 values are identical, confirming that they are duplicate recordings of the same physical healthy state. The parser therefore maps both to one merged healthy baseline class and retains one representative member to prevent duplicate leakage. Every nonzero class is keyed by fault family and bypass resistance: classes 1--7 are inter-coil faults at 6, 5, 4, 3, 2, 1, and 0.5~$\\Omega$, and classes 8--14 are the corresponding inter-turn faults. The resulting label space has $1+7+7=15$ physical classes. Capacity-dependent fault percentages are never class identifiers.'
    )
    s=replace(s,
        'where $\\eta=0.2$ and $T=2$. EWC uses',
        'where $\\eta=0.2$ and $T=2$. Each labeled target batch is paired with one uniformly sampled source-memory batch of the same batch size. The source loader is shuffled at every epoch, so the pairing is renewed; source hard labels are loaded for the shared batch interface but are not used by the distillation loss. Target cross-entropy is computed only on labeled target samples, and the frozen teacher produces soft targets only on source-memory inputs. EWC uses'
    )
    old_selection='''Configurations are selected by maximum mean validation WDA, with validation BS resolving numerical ties. Test metrics are evaluated only after configuration and checkpoint selection.'''
    new_selection='''Selection rules depend on the supervision regime. Supervised candidates use source- and target-validation WDA, with validation BS as the predeclared tie-break. Strict unsupervised DANN, MMD, and pseudo-label controls use predeclared hyperparameters and the fixed final adaptation epoch; target-validation accuracy is logged only for post-hoc diagnostic plotting and never changes a parameter, checkpoint, or stopping decision. Test partitions are evaluated once after the applicable rule has locked the model.'''
    s=replace(s,old_selection,new_selection)
    old_algorithm=r'''2: Compute validation $BS_i$ and $WDA_i$ for each epoch and seed.\\
3: Lock by mean validation WDA and the predeclared validation tie-break.\\
4: Run the locked checkpoint on source and target test blocks once.\\
5: Report both seeds, their mean, and sample standard deviation.'''
    new_algorithm=r'''2: For supervised candidates, compute source--target validation WDA and BS.\\
3: For unsupervised controls, use predeclared parameters and the fixed final epoch; do not use target validation labels.\\
4: Lock the supervised model by validation WDA/BS or the unsupervised model by its fixed rule.\\
5: Run the locked checkpoint on source and target test blocks once.\\
6: Report both seeds, their mean, and sample standard deviation.'''
    s=replace(s,old_algorithm,new_algorithm)
    old_alg1=r'''\begin{algorithmblock}{Algorithm 1: Source-Domain Pre-Training}
\textbf{Input:} source training and validation blocks.\\
\textbf{Output:} locked teacher $f_{\theta^*}$.\\[1mm]
1: Construct normalized raw-current and native-STFT views.\\
2: Train the shared 15-class classifier on labeled source batches.\\
3: Evaluate source validation accuracy after each epoch.\\
4: Save the best validation checkpoint; never query test labels.
\end{algorithmblock}'''
    new_alg1=r'''\begin{algorithmblock}{Algorithm 1: Source-Domain Pre-Training}
\textbf{Input:} source blocks $\mathcal D_s^{tr},\mathcal D_s^{val}$; epoch limit $E_s$; patience $P_s$.\\
\textbf{Output:} locked teacher $f_{\theta^*}$ and student initialization.\\[0.5mm]
1: Generate split-safe raw-current/STFT window pairs and labels.\\
2: Initialize the shared 15-class CrossViT and AdamW optimizer.\\
3: \textbf{for} epoch $e=1,\ldots,E_s$ \textbf{do}\\
4:\quad Shuffle $\mathcal D_s^{tr}$; for each batch compute $\mathcal L_s$.\\
5:\quad Back-propagate $\mathcal L_s$ and update all backbone/head parameters.\\
6:\quad Evaluate $A_s^{val}$ without gradient or test-set access.\\
7:\quad If $A_s^{val}$ improves, save $\theta_e$ and reset patience; otherwise increment it.\\
8:\quad Stop when the no-improvement count reaches $P_s$.\\
9: Restore the best source-validation state $\theta^*$; freeze one teacher copy and initialize the student from it.
\end{algorithmblock}'''
    s=replace(s,old_alg1,new_alg1)
    old_alg2=r'''\begin{algorithmblock}{Algorithm 2: Supervised Anti-Forgetting Transfer}
\textbf{Input:} teacher, student, target batches, optional source memory.\\
\textbf{Output:} validation-locked shared model.\\[1mm]
1: Initialize student from the source teacher.\\
2: Select exactly one retention mechanism.\\
3: Optimize target cross entropy plus its specified retention term.\\
4: After each epoch, evaluate source and target validation blocks.\\
5: Lock the checkpoint by the rule in Algorithm~\ref{alg:selection}.\\
6: Evaluate both test blocks once.
\end{algorithmblock}'''
    new_alg2=r'''\begin{algorithmblock}{Algorithm 2: Supervised Anti-Forgetting Transfer}
\textbf{Input:} $f_{\theta^*}$; labeled target loader; method $m$; optional source memory/Fisher.\\
\textbf{Output:} supervised validation-locked checkpoint $\hat\theta_m$.\\[0.5mm]
1: Set $\theta\leftarrow\theta^*$; freeze patch embeddings only when $m=\mathrm{Freeze}$.\\
2: \textbf{for} each epoch, shuffle loaders and pair every target batch with one equal-size source batch when required.\\
3: Compute target cross-entropy $\mathcal L_t$.\\
4: Set $\mathcal L\leftarrow\mathcal L_t$ for Fine-tune/Freeze.\\
5: If LwF, add target-input teacher--student KL; no source sample is read.\\
6: If Distill, add source-input KL; ignore source hard labels.\\
7: If EWC, add the source-Fisher quadratic penalty.\\
8: If Replay, add source hard-label cross-entropy at the 1:1 batch ratio.\\
9: Update the permitted parameters using AdamW and cosine decay.\\
10: Evaluate $A_s^{val},A_t^{val}$ after the epoch; compute validation WDA and BS.\\
11: Save on lexicographic improvement $(WDA,BS)$ and apply validation patience.\\
12: Restore the saved state as $\hat\theta_m$; leave both test blocks unopened.
\end{algorithmblock}'''
    s=replace(s,old_alg2,new_alg2)
    old_alg3=r'''\begin{algorithmblock}{Algorithm 3: Validation-Only Selection and Final Testing}
\textbf{Input:} candidate configurations and fixed seeds.\\
\textbf{Output:} unbiased test statistics.\\[1mm]
1: Train every configuration without test-set access.\\
2: For supervised candidates, compute source--target validation WDA and BS.\\
3: For unsupervised controls, use predeclared parameters and the fixed final epoch; do not use target validation labels.\\
4: Lock the supervised model by validation WDA/BS or the unsupervised model by its fixed rule.\\
5: Run the locked checkpoint on source and target test blocks once.\\
6: Report both seeds, their mean, and sample standard deviation.
\end{algorithmblock}'''
    new_alg3=r'''\begin{algorithmblock}{Algorithm 3: Validation-Only Selection and Final Testing}
\textbf{Input:} candidate set $\mathcal C$; seeds $\{42,123\}$; supervision flag.\\
\textbf{Output:} locked configurations, checkpoints, and test statistics.\\[0.5mm]
1: Declare $\mathcal C$, seeds, epoch limits, and tie-break rules before opening test blocks.\\
2: \textbf{for} each $c\in\mathcal C$ and seed, train using only training partitions.\\
3: For supervised $c$, retain the checkpoint from Algorithm 2 and rank configurations by mean validation $(WDA,BS)$.\\
4: For DANN/MMD/Pseudo, keep predeclared hyperparameters and the fixed final epoch; target labels affect neither gradients nor selection.\\
5: Log target-validation predictions for diagnostic plots only; never use them to alter step 4.\\
6: Lock one configuration per direction and record its checkpoint-selection rule.\\
7: Evaluate its source and target test partitions exactly once for each seed.\\
8: Compute $BS_i$ and $WDA_i$ from each seed's two test accuracies.\\
9: Report all per-seed values, arithmetic means, and sample standard deviations; perform no test-based reselection.
\end{algorithmblock}'''
    s=replace(s,old_alg3,new_alg3)
    s=s.replace(
        'Each class recording is split on its time axis into 70\\% training, 20\\% test, and 10\\% validation regions before windowing.',
        'Each class recording is split before windowing into 70\\% training, 10\\% validation, and 20\\% test data. Their actual chronological order in the released processing protocol is training--test--validation (70/20/10 along the time axis); naming the development subsets in the conventional training--validation--test order does not alter that physical placement.'
    )
    s=s.replace('Class key & Fault type + bypass resistance \\\\', 'Class key & Merged healthy baseline; otherwise fault family + bypass resistance \\\\')
    s=s.replace('Window/stride & 8192/512; maximum 256 per class \\\\', 'Unified ablation & 8192/512; max. 256/class; window RMS; 96-D/2-layer/4-head \\\\')
    s=s.replace('Leakage control & 8192-point guards; within-window normalization \\\\', 'Final operating point & 8192/512; max. 512/class; train-RMS; 192-D/3-layer/6-head \\\\')
    s=s.replace('Selection & Source + target validation; test after lock \\\\', 'Selection & Supervised: dual-validation WDA; unsupervised: fixed final epoch \\\\')
    s=replace(s,
        'The full ablation uses a common architecture and common method settings for fair comparison. The final operating point in each direction is selected through a validation-only search over learning rate, retention weight, temperature, and training duration.',
        'The full ablation uses one common protocol and is the only table used for direct method-to-method comparison. The final operating-point study is a separate deployment-oriented experiment, not an extension of the ablation table and not evidence that its selected strategy outperforms baselines trained under the smaller protocol. It changes the per-class window cap, normalization, and backbone size for every candidate in that study, then selects each direction through a validation-only search over learning rate, retention weight, temperature, and training duration.'
    )
    s=s.replace('\\begin{table}[!t]\n\\caption{Final Results After Validation-Only Configuration Selection}', '\\begin{table*}[!t]\n\\caption{Separate Final Operating-Point Study After Validation-Only Configuration Selection}')
    s=s.replace('\\centering\\scriptsize\\setlength{\\tabcolsep}{2.4pt}\n\\begin{tabular}{L{1.20cm} L{1.05cm} C{1.30cm} C{1.30cm} C{1.20cm} C{1.20cm}}', '\\centering\\small\\setlength{\\tabcolsep}{7pt}\n\\begin{tabular}{L{2.0cm} L{1.8cm} C{2.2cm} C{2.2cm} C{2.0cm} C{2.0cm}}')
    s=s.replace('\\end{tabular}\n\\end{table}\n\nFor 1.0-to-3.0~kW', '\\end{tabular}\n\\end{table*}\n\nFor 1.0-to-3.0~kW')
    s=s.replace('\\begin{figure}[!t]\n\\centering\n\\includegraphics[width=0.98\\columnwidth]{figures/crossvit_tuned_final_dual_domain.pdf}', '\\begin{figure*}[!t]\n\\centering\n\\includegraphics[width=0.90\\textwidth]{figures/crossvit_tuned_final_dual_domain.pdf}')
    s=s.replace('\\label{fig:tuned}\n\\end{figure}\n\n\\subsection{Visualization Analysis}', '\\label{fig:tuned}\n\\end{figure*}\n\n\\subsection{Visualization Analysis}')
    s=s.replace('Source-sample distillation and experience replay provide the most stable balance between adaptation and retention.', 'Source-sample distillation and experience replay give the best observed dual-domain balance in these two-seed experiments.')
    forbidden=['initial submission','reviewer','earlier draft','previous engineered','the revision','legacy implementation','corrected and reproducible','replace the earlier','revised experiments']
    hits=[x for x in forbidden if x.lower() in s.lower()]
    if hits:raise RuntimeError('revision language remains: '+str(hits))
    (OUT/NAME).write_text(s,encoding='utf-8')
    print(OUT/NAME)
if __name__=='__main__':main()
