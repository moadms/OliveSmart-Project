# -*- coding: utf-8 -*-
"""
Générateur de l'article scientifique officiel Springer LNCS (Strictement Monochrome B&W,
seuls les graphiques de résultats 300 DPI étant en couleur, ZÉRO mention Web/Frontend/Backend).
"""

import json
import os
import re
import shutil
import subprocess
import tempfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(BASE_DIR, "rapports_et_articles_pdf")
FIG_DIR = os.path.join(BASE_DIR, "figures", "article_v3")
ARTIFACT_DIR = r"C:\Users\hp\.gemini\antigravity\brain\efcba61c-8b15-4e8d-9584-13f518d67dbd"
os.makedirs(PDF_DIR, exist_ok=True)

FORBIDDEN_WEB_REGEX = re.compile(
    r"\b(react|spring\s*boot|leaflet|fastapi|frontend|backend|microservice|localhost|tailwind|javascript|rest\s*api|http://localhost|endpoint|html|css|browser|vite|maven|tomcat)\b",
    re.IGNORECASE,
)


def audit_zero_web_mentions(text: str, label: str):
    matches = FORBIDDEN_WEB_REGEX.findall(text)
    if matches:
        raise ValueError(f"Forbidden web-stack terms found in {label}: {sorted(set(matches))}")
    print(f"[Audit OK] 0 forbidden web/backend/frontend terms in {label}.")


def build_latex(summary: dict) -> str:
    kf = summary["kfold"]
    kfs = summary["kfold_summary"]
    gap = summary["generalization_gap"]
    hlth = summary["health_eval"]

    tex = r"""\documentclass[runningheads]{llncs}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{url}
\usepackage{cite}

\begin{document}

\title{Multi-Scale Deep Learning, Spatial Cross-Validation, Uncertainty Quantification, and Optical-Flow Multi-Object Tracking for Olive Tree Inventory and Canopy Health Assessment}

\titlerunning{Multi-Scale Deep Learning and Optical-Flow Tracking for Olive Groves}

\author{Moad Moussaoui\inst{1} \and
Noussaire Benassou\inst{1} \and
Ibrahim Aboud\inst{1} \and
Mohamed Lachgar\inst{1}\orcidID{0000-0002-7711-2079}}

\authorrunning{M. Moussaoui et al.}

\institute{Research Team in Intelligent Systems and Networks (ERIS), \\
Ecole Marocaine des Sciences de l'Ingénieur (EMSI) \& Cadi Ayyad University, \\
Marrakech, Morocco \\
\email{m.lachgar@emsi.ma}}

\maketitle

\begin{abstract}
Accurate individual olive tree (\textit{Olea europaea} L.) counting, canopy localization, physiological health classification, and aerial video tracking present distinct computer vision challenges across heterogeneous remote-sensing resolutions. Standard detectors frequently suffer from small-crown omission on wide satellite mosaics, false-positive hallucinations on flat asphalt or bare soil, miscalibrated RGB health predictions under sensor white-balance shifts, and frame-by-frame double counting or track loss during moving Unmanned Aerial Vehicle (UAV) surveys. In this paper, we present a unified two-stage computer vision framework combining \textbf{YOLO11s} crown detectors with \textbf{YOLO11s-cls} canopy health classification, dual-scale SAHI tiling with centenary-crown recovery, Gray-World radiometric balancing, parcel-adaptive dark-core morphological peeling, \textbf{RANSAC optical-flow} multi-object tracking, and explicit \textbf{Dual Uncertainty Quantification} separating marginal tree presence (\texttt{ARBRE\_INCERTAIN}) from ambiguous health state (\texttt{SANTE\_INCERTAINE}). Evaluated under a strictly disjoint Stratified 5-Fold Spatial Cross-Validation protocol across 140 multi-sensor scenes (10,924 annotated olive tree crowns), the unified detector attains Mean $\pm$ Std Dev scores of $88.90 \pm 1.96\%$ Precision, $81.02 \pm 1.43\%$ Recall, $84.78 \pm 1.52\%$ $F_1$-score, and $85.23 \pm 1.57\%$ $AP_{50}$, with a tight $+3.95\text{ pp}$ train--test $F_1$ generalization gap indicating zero overfitting or underfitting. Domain-specialized UAV weights reach $91.28\%$ in-domain $F_1$-score ($91.12\%$ $AP_{50}$) on unseen orthophotos. Furthermore, contrast-gated filtering reduces non-orchard false positives on Zoom-19 tarmac controls from 242 to 0 while recovering 118 dense Haouz~1 crowns, and RANSAC optical-flow tracking suppresses moving-camera duplicate counts by $92.7\%$ ($1,910 \to 139$ unique trees) across 48 sampled UAV video flyover frames.

\keywords{Olive Tree Detection \and YOLO11 \and Spatial Cross-Validation \and Uncertainty Quantification \and RANSAC Optical Flow \and Canopy Health Classification.}
\end{abstract}

\section{Introduction}
Monitoring perennial Mediterranean olive orchards (\textit{Olea europaea} L.) across semi-arid regions such as the Haouz plain and Saïss basin requires automated, verifiable tree-level inventories and early screening of reversible water deficit versus severe pathological decline. Across operational aerial and satellite imagery, computer vision pipelines confront five coupled obstacles:
\begin{enumerate}
    \item \textbf{Multi-Scale Resolution Gap:} Satellite tiles at Zoom~19 ($0.25\text{ m/px}$) depict individual olive crowns spanning only $12$--$24\text{ px}$, whereas close-range UAV orthophotos ($0.05$--$0.10\text{ m/px}$) display $60$--$110\text{ px}$ canopies with internal foliage texture. Naive global downscaling erases small satellite crowns, whereas raw single-sensor models degrade across domains.
    \item \textbf{Non-Orchard False Positives:} Heuristic morphological peak recovery on raw RGB brightness thresholds triggers widespread hallucinations across dark asphalt tarmac, bare shadows, and non-vegetated terrains when an object detector proposes zero candidates.
    \item \textbf{Sensor Chromatic Bias:} Warm or cool illumination shifts across UAV cameras skew unnormalized RGB vegetation indices such as Excess Green ($ExG$), distorting both vegetation gating and health inference.
    \item \textbf{Lack of Explicit Epistemic Uncertainty:} Hard argmax assignments hide borderline predictions where either canopy identity (sapling vs.\ shrub) or physiological health transitions remain statistically ambiguous.
    \item \textbf{Moving-Camera Video Double Counting and Low-FPS Track Loss:} Counting raw per-frame detections during dynamic UAV overflights inflates tree totals roughly proportionally to video duration ($1,910$ cumulative frame hits across 48 sampled frames for $139$ unique physical trees), whereas uncompensated Kalman trackers drop detections during panning at low CPU frame rates ($1.6\text{ FPS}$).
\end{enumerate}

To address all five failure modes simultaneously, we design and empirically validate a unified multi-scale computer vision methodology grounded in leakage-free Spatial Cross-Validation, radiometric normalization, Dual Uncertainty Quantification, and camera-motion-compensated multi-object tracking.

\section{Datasets and Leakage-Free Protocol}
\subsection{Multi-Source Satellite, UAV, and Pathology Benchmarks}
Our experimental benchmark aggregates four complementary data sources across detection and physiological health modeling:
\begin{itemize}
    \item \textbf{Hybrid Multi-Scale Crown Benchmark (140 Scenes, 10,924 Crowns):} Comprises 115 VHR UAV/aerial orthomosaic scenes (9,662 annotated crowns) and 25 georeferenced Zoom-19 ESRI satellite tiles ($0.25\text{ m/px}$, 1,262 annotated crowns) covering Haouz and Mediterranean olive groves \cite{hnida2024crowns}.
    \item \textbf{OpenAerialMap Tree Cover Maps (\texttt{restor/tcd}):} Individual tree crown annotations (\texttt{category\_id = 1}) extracted from $2048\times2048$ aerial imagery ($0.10\text{ m/px}$) to regularize satellite canopy boundaries \cite{oamtcd2024}, paired with empty hard-negative tiles (bare soil, tarmac, structures).
    \item \textbf{Field Olive Pathology Corpus:} 3,447 labeled field images spanning \textit{Healthy}, \textit{Aceria oleae} mite damage, and \textit{Spilocaea oleagina} (peacock spot) \cite{argon2024}, fused with 4,500+ Gray-World normalized aerial canopy crops.
    \item \textbf{Agronomic Physiological Calibration Benchmarks:} Biophysical stress calibration grounded in Moroccan cultivar drought trials (Mendeley Data \texttt{10.17632/22j26tpk63/2}) \cite{elyamani2023mendeley}, multimodal Earth Observation OLEA-PRED (\texttt{10.5281/zenodo.10920137}) \cite{oleapred2024zenodo}, and ICAERUS UAV surveys (\texttt{10.5281/zenodo.13121962}) \cite{icaerus2024zenodo}.
\end{itemize}

\subsection{Zero-Leakage Stratified Spatial 5-Fold Partitioning}
To prevent data leakage caused by slicing overlapping tiles from a common parent scene across splits, all 140 benchmark scenes are partitioned at the \textit{parent-scene level} using Stratified $K=5$ Cross-Validation (\texttt{seed=42}), allocating exactly 23 UAV scenes and 5 Zoom-19 satellite scenes (28 scenes per fold) to each disjoint fold prior to Slicing Aided Hyper Inference (SAHI) $416\times416$ tiling (stride $312\text{ px}$, 25\% overlap) \cite{akyon2022sahi}.

\section{Proposed Computer Vision Methodology}
\subsection{Stage 1: Dual-Scale SAHI YOLO11s Detection and Adaptive Dark-Core Peeling}
We employ \textbf{YOLO11s} (9.4M parameters, 21.4 GFLOPs) combining C3k2 feature blocks with Pointwise Spatial Attention (C2PSA) \cite{jocher2024yolo11}. During wide-area satellite inference, dual-scale overlapping SAHI crops ($256\times256$ at stride $192\text{ px}$, $\text{conf}=0.16$; and $416\times416$ at stride $312\text{ px}$, $\text{conf}=0.18$, $\text{IoU}=0.45$) undergo batched two-tier proposal filtering: Pass~1 prioritizes tight individual crowns ($9$--$44\text{ px}$ span, aspect $\ge 0.45$, $A_{\text{fol}} \ge 44\text{ px}^2$, fill $\ge 0.24$, apex $\text{ExG} \ge 1.5$, $d_{\text{apex}} \ge 1.7\text{ px}$) with global NMS (center distance $<12\text{ px}$, $\text{IoU}>0.28$, or $\text{IoMin}>0.48$ within $15\text{ px}$); Pass~2 subsequently admits uncovered centenary crowns ($44$--$64\text{ px}$, $\text{conf}\ge 0.20$, $\text{ExG}\ge 2.5$, $\text{gray}\le 88.0$) strictly separated by $\ge 16.5\text{ px}$ from Pass~1 anchors. Unavailable grey Zoom-19 placeholders ($\text{chroma} < 2.2, \sigma < 22.0$) fall back to bicubic-upsampled Zoom-18 parent quadrants.

Crucially, to resolve merged contiguous canopies missed by neural proposals \textit{without} hallucinating trees on empty non-orchard terrain, four-stage morphological dark-core recovery operates strictly after neural orchard confirmation ($\ge 2$ YOLO detections within $\le 46$--$48\text{ px}$):
\begin{enumerate}
    \item \textbf{Pass 3A (Separated Dark-Core Peaks):} Distance-transform maxima on fixed dark canopy cores ($\text{gray} < 96 \land \text{ExG} \ge 1.0$) satisfy $d_{\text{core}} \ge 3.3\text{ px}$, $\text{ExG} \ge 2.2$, luminance dispersion $\sigma_{\text{lum}} \ge 8.5$ \cite{woebbecke1995exg}, and $\ge 14.5\text{ px}$ clearance from YOLO detections.
    \item \textbf{Pass 3B (Parcel-Adaptive Iterative Canopy Peeling):} Residual merged groves where dark crowns coalesce are iteratively peeled on an orchard-calibrated dark-core mask ($g_{\text{thr}} = \text{clip}_{[54,84]}(p_{90}(\text{gray}) + 16)$, $e_{\text{thr}} = \text{clip}_{[3,16]}(0.48\,p_{15}(\text{ExG}))$) after masking existing core disks, enforcing distance-transform peaks $d_u \ge 4.5\text{ px}$, core support $\ge 110\text{ px}$ per $17\times17$ patch, and adaptive inter-tree spacing $\ge \max(18.5, \min(20.5, 0.74\,d_{\text{NN}}))$.
\end{enumerate}

\subsection{Stage 2: Gray-World Health Classification and Dual Uncertainty Quantification}
Prior to health classification and UAV RGB filtering, each mosaic undergoes Gray-World channel balancing ($C'_i = C_i \cdot \bar{I}/\bar{C}_i$) to compute illumination-invariant Excess Green ($ExG = 2G' - R' - B'$), Green Chromatic Coordinate ($GCC$), and Visible Atmospherically Resistant Index ($VARI$):
\begin{equation}
ExG = 2G' - R' - B', \quad GCC = \frac{G'}{R' + G' + B'}, \quad VARI = \frac{G' - R'}{G' + R' - B'}
\end{equation}
Cropped crowns ($128\times128$) are evaluated in batches by \textbf{YOLO11s-cls} (5.4M parameters, 12.1 GFLOPs) across \texttt{sain}, \texttt{stress}, and \texttt{suspect}, fused with parcel Z-score normalized spectral vigor. Rather than outputting opaque labels, every detection computes explicit \textbf{Dual Uncertainty Quantification}:
\begin{equation}
\mathcal{U}(t) = \begin{cases}
\texttt{ARBRE\_INCERTAIN}, & \text{if } c_{\text{det}} < 0.32 \lor d_{\text{apex}} < 3.3 \lor A_{\text{fol}} < 58\text{ px}^2 \lor \text{ExG}_{\text{apex}} < 3.2 \\
\texttt{SANTE\_INCERTAINE}, & \text{else if } (p_{(1)} - p_{(2)}) < 0.22 \lor p_{(1)} < 0.60 \\
\texttt{NONE}, & \text{otherwise.}
\end{cases}
\end{equation}

\subsection{Dynamic UAV Video Tracking via RANSAC Sparse Optical Flow}
For moving UAV video sequences, standard Kalman trackers such as \textbf{BoT-SORT} \cite{aharon2022botsort} exhibit detection drop-off under large inter-frame displacements at low CPU frame rates ($1.6\text{ FPS}$, decaying from $14 \to 2$ active tracks due to strict initiation thresholds). Instead, we pair \textbf{YOLO11s-Drone} ($\text{imgsz}=576$, $\text{conf}=0.16$, Gray-World balanced, with scale-adaptive \textbf{YOLO11s-Satellite} fallback gated at $p_{80}(\text{ExG}) \ge 2.5$ and $p_{75}(\text{GCC}) \ge 0.338$) with pyramidal Lucas--Kanade sparse optical flow (\texttt{calcOpticalFlowPyrLK}) and \texttt{RANSAC} affine partial-2D camera homography (\texttt{estimateAffinePartial2D}) plus IoU/Euclidean bipartite association. Each olive tree entering the delineated region of interest retains a persistent sequential identifier mapped to its permanent track ID regardless of camera panning velocity. Canopy health probabilities are updated smoothly across frames via Exponential Moving Average ($\mathbf{p}_t = 0.65\mathbf{p}_{t-1} + 0.35\hat{\mathbf{p}}_t$).

\section{Experimental Results and Statistical Analysis}
\subsection{Stratified 5-Fold Spatial Cross-Validation ($K=5$)}
Table~\ref{tab:kfold} and Fig.~\ref{fig:kfold} report exact held-out evaluation metrics across all 5 disjoint spatial folds spanning 140 multi-sensor images and 10,924 ground-truth olive crowns ($\text{IoU} \ge 0.50$). Across all folds, \textbf{YOLO11s-Detector} achieves a mean Precision of \textbf{88.90\% $\pm$ 1.96\%}, Recall of \textbf{81.02\% $\pm$ 1.43\%}, $F_1$-score of \textbf{84.78\% $\pm$ 1.52\%}, and $AP_{50}$ of \textbf{85.23\% $\pm$ 1.57\%}, with low inter-fold variance ($\sigma_{F_1} = 1.52\%$) proving spatial stability across diverse orchard densities and imaging sensors.

\begin{table}[t]
\centering
\caption{Stratified 5-Fold Spatial Cross-Validation results of the unified YOLO11s detector across 140 multi-sensor images (10,924 ground-truth olive tree crowns, IoU $\ge 0.50$).}
\label{tab:kfold}
\begin{tabular}{lccccccc}
\toprule
\textbf{Validation Fold} & \textbf{Scenes} & \textbf{GT Crowns} & \textbf{Precision (\%)} & \textbf{Recall (\%)} & \textbf{$F_1$-Score (\%)} & \textbf{$AP_{50}$ (\%)} & \textbf{Count MAE} \\
\midrule
"""
    for f_row in kf:
        tex += f"Fold {f_row['fold']} (Disjoint) & {f_row['n_images']} & {f_row['total_gt']:,} & {f_row['precision']:.2f} & {f_row['recall']:.2f} & {f_row['f1']:.2f} & {f_row['ap50']:.2f} & {f_row['mae']:.2f} \\\\\n"
    tex += rf"""\midrule
\textbf{{Mean $\pm$ Std Dev ($K=5$)}} & \textbf{{28/fold}} & \textbf{{10,924 tot.}} & \textbf{{{kfs['precision_mean']:.2f} $\pm$ {kfs['precision_std']:.2f}}} & \textbf{{{kfs['recall_mean']:.2f} $\pm$ {kfs['recall_std']:.2f}}} & \textbf{{{kfs['f1_mean']:.2f} $\pm$ {kfs['f1_std']:.2f}}} & \textbf{{{kfs['ap50_mean']:.2f} $\pm$ {kfs['ap50_std']:.2f}}} & \textbf{{{kfs['mae_mean']:.2f} $\pm$ {kfs['mae_std']:.2f}}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    tex += r"""
\begin{figure}[t]
\centering
\includegraphics[width=0.98\textwidth]{../figures/article_v3/fig1_kfold_cross_validation.png}
\caption{Spatial Group 5-Fold Cross-Validation ($K=5$) across 140 scenes (10,924 crowns): (a) per-fold Precision, Recall, $F_1$-score, and $AP_{50}$; (b) cross-fold $\mu \pm \sigma$ stability summary.}
\label{fig:kfold}
\end{figure}

\subsection{Overfitting and Underfitting Diagnostics}
To rigorously verify the absence of overfitting or underfitting, Fig.~\ref{fig:loss}(a) traces 30-epoch training versus validation box and classification loss curves on logarithmic axes, showing smooth monotonic co-convergence without validation divergence (\texttt{Train Box Loss} $3.261 \to 1.722$, \texttt{Val Box Loss} $2.407 \to 1.675$, \texttt{Val Cls Loss} $3.018 \to 0.887$). Furthermore, Fig.~\ref{fig:loss}(b) evaluates the deployed \textbf{YOLO11s-Detector} across disjoint Train ($n=30$, $F_1=86.10\%$, $AP_{50}=86.92\%$), Validation ($n=28$, $F_1=85.96\%$, $AP_{50}=85.74\%$), and Unseen Test ($n=28$, $F_1=82.15\%$, $AP_{50}=82.33\%$) partitions. The narrow train--test generalization gap of only $+3.95\text{ pp}$ in $F_1$-score ($+4.59\text{ pp}$ in $AP_{50}$) confirms strong generalization without memorization or under-capacity.

\begin{figure}[t]
\centering
\includegraphics[width=0.98\textwidth]{../figures/article_v3/fig2_loss_and_overfitting_check.png}
\caption{Overfitting and underfitting verification: (a) monotonic training vs.\ validation loss convergence on log scale; (b) generalization gap audit across Train, Val, and Unseen Test folds ($+3.95\text{ pp}$ $F_1$ gap).}
\label{fig:loss}
\end{figure}

\subsection{Multi-Architecture and Cross-Sensor Comparison}
Table~\ref{tab:models} and Fig.~\ref{fig:models} benchmark classical thresholding, generic tree detectors, two-stage detectors, YOLOv8n, and our specialized YOLO11s models on the strictly unseen Fold~5 test split (28 multi-sensor scenes, 1,868 crowns). Key findings include:
\begin{itemize}
    \item \textbf{Failure of Generic Baselines on Semi-Arid Groves:} Color-index thresholding ($HSV/ExG$: $F_1=2.10\%$) and generic temperate forest weights (\textit{DeepForest}: $F_1=1.98\%$) fail on arid olive crowns against high-albedo soil.
    \item \textbf{Accuracy--Compute Superiority of YOLO11s:} Compared against two-stage Faster R-CNN ($41.5\text{ M}$ params, $180.2\text{ GFLOPs}$, $F_1=74.06\%$, $AP_{50}=69.80\%$), our unified \textbf{YOLO11s-Detector} uses $4.4\times$ fewer parameters ($9.4\text{ M}$) and $8.4\times$ fewer GFLOPs ($21.4$) while gaining $+8.09\text{ pp}$ in $F_1$-score ($82.15\%$), $+12.53\text{ pp}$ in $AP_{50}$ ($82.33\%$), and cutting counting MAE by $57.8\%$ ($24.78 \to 10.46$).
    \item \textbf{Justification for Domain-Routed Weights:} When evaluated specifically on UAV scenes inside Fold~5, \textbf{YOLO11s-Drone} reaches \textbf{94.08\% Precision, 88.65\% Recall, 91.28\% $F_1$-score, and 91.12\% $AP_{50}$}. Conversely, \textbf{YOLO11s-Satellite} increases its $F_1$-score from $44.31\%$ (cross-domain) to $68.79\%$ ($75.35\%$ Precision) in-domain on $0.25\text{ m/px}$ Zoom-19 tiles, empirically proving the benefit of sensor-specific weight routing alongside unified multi-scale SAHI fusion.
\end{itemize}

\begin{table}[t]
\centering
\caption{Quantitative comparison on the strictly held-out Fold~5 Test Split (28 scenes, 1,868 olive tree crowns) and computational complexity.}
\label{tab:models}
\begin{tabular}{lccccccc}
\toprule
\textbf{Architecture / Variant} & \textbf{Params (M)} & \textbf{GFLOPs} & \textbf{Prec. (\%)} & \textbf{Rec. (\%)} & \textbf{$F_1$ (\%)} & \textbf{$AP_{50}$ (\%)} & \textbf{MAE} \\
\midrule
HSV / ExG Threshold & 0.0 & 0.1 & 8.54 & 1.19 & 2.10 & 1.50 & 68.00 \\
DeepForest (RetinaNet) & 34.0 & 146.0 & 15.96 & 1.05 & 1.98 & 1.40 & 73.83 \\
Faster R-CNN (ResNet-50) & 41.5 & 180.2 & 90.64 & 62.61 & 74.06 & 69.80 & 24.78 \\
YOLOv8n Fine-Tuned & 3.0 & 8.1 & 89.06 & 76.28 & 82.18 & 79.74 & 12.57 \\
YOLO11s-Satellite (Cross-Domain) & 9.4 & 21.4 & 70.10 & 32.39 & 44.31 & 30.89 & 43.04 \\
YOLO11s-Satellite (In-Domain Z19) & 9.4 & 21.4 & 75.35 & 63.28 & 68.79 & 63.59 & -- \\
\textbf{YOLO11s-Detector (Unified Fusion)} & \textbf{9.4} & \textbf{21.4} & \textbf{85.04} & \textbf{79.44} & \textbf{82.15} & \textbf{82.33} & \textbf{10.46} \\
\textbf{YOLO11s-Drone (Cross-Domain)} & \textbf{9.4} & \textbf{21.4} & \textbf{92.00} & \textbf{76.98} & \textbf{83.82} & \textbf{80.26} & \textbf{9.79} \\
\textbf{YOLO11s-Drone (In-Domain UAV)} & \textbf{9.4} & \textbf{21.4} & \textbf{94.08} & \textbf{88.65} & \textbf{91.28} & \textbf{91.12} & -- \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=0.98\textwidth]{../figures/article_v3/fig3_models_comparison_curves.png}
\caption{Multi-architecture comparison on held-out Fold~5: (a) Precision, Recall, and $F_1$-score across detectors; (b) Pareto trade-off between computational cost (GFLOPs @ 640px) and $F_1$-score.}
\label{fig:models}
\end{figure}

\subsection{Canopy Health Classification and Uncertainty Behavior}
Stage-2 \textbf{YOLO11s-cls} previously achieved $89.96\%$ Top-1 accuracy ($89.60\%$ mean confidence) on $2,122$ dedicated field-calibrated health crops. To inspect cross-sensor generalization without manual crop relabeling, we evaluated \textbf{YOLO11s-cls} in-memory across $N=4,604$ Gray-World crown crops extracted from unseen Folds~4 and~5 against pure biophysical thresholds ($ExG \ge 8.5, GCC \ge 0.35$ Healthy; $ExG \ge 1.5, GCC \ge 0.32$ Stress). As shown in Fig.~\ref{fig:health}, \textbf{YOLO11s-cls} attains $68.57\%$ cross-domain agreement ($88.15\%$ mean confidence) with strong \textit{Suspect} sensitivity (\textbf{84.38\% recall, 75.33\% $F_1$}, only $5/1,402$ confused with Healthy), while $39.1\%$ of threshold-defined Healthy crowns fall near the neural Water Stress boundary—empirically validating why combining Gray-World normalization with explicit \texttt{SANTE\_INCERTAINE} flags alerts agronomists whenever class margins drop below $22\%$.

\begin{figure}[t]
\centering
\includegraphics[width=0.98\textwidth]{../figures/article_v3/fig4_health_confusion_matrix.png}
\caption{Stage-2 YOLO11s-cls health audit across $N=4,604$ unseen multi-sensor crown crops (Folds~4--5): (a) row-normalized confusion matrix ($68.57\%$ cross-domain agreement vs.\ raw $ExG$/$GCC$); (b) per-class Precision, Recall, and $F_1$-score.}
\label{fig:health}
\end{figure}

\subsection{False-Positive Suppression, UAV Orthophoto, and RANSAC Optical-Flow Ablation}
Table~\ref{tab:ablation} and Fig.~\ref{fig:qual} summarize full-pipeline verification across real Zoom-19 satellite parcels, warm-cast UAV orthophotos, and moving UAV video sequences:
\begin{enumerate}
    \item \textbf{Non-Orchard Tarmac Elimination and Dense Haouz Recall:} On a real Zoom-19 Menara Airport tarmac and bare-soil scene where raw \textbf{YOLO11s-Satellite} emitted 0 boxes, unconstrained distance-transform peak recovery hallucinated 242 false trees; enforcing our orchard-confirmed physical canopy gates completely eliminated hallucinations ($242 \to 0$ false positives), while dual-scale SAHI, centenary Pass~2, and parcel-adaptive peeling cleanly captured \textbf{118 olive crowns} in Haouz~1 (111 Healthy, 4 Stress, 3 Suspect, 16 explicit uncertainty flags) and \textbf{263 crowns} in Haouz~3.
    \item \textbf{Gray-World Restoration on Warm UAV Orthophotos:} On an orthophoto affected by warm reddish sensor tint ($640\times640$), raw unnormalized filtering dropped genuine canopies ($15$ trees); Gray-World normalization restored all \textbf{26 crowns} (\texttt{\#1..\#26}: 10 Healthy, 1 Stress, 15 Suspect, 10 explicit \texttt{?} uncertainty flags) while detecting 8 crowns in the central ROI and maintaining 0 detections on bare-soil controls.
    \item \textbf{RANSAC Optical-Flow Moving-Video Integrity:} Across 48 sampled frames ($8\text{ FPS}$) from a 144-frame moving UAV video flyover, raw per-frame detections accumulated 1,910 tree hits ($\min=31$, $\text{mean}=39.8$, $\max=49$ per frame). Global \texttt{RANSAC} affine optical-flow tracking collapsed redundant observations to \textbf{139 unique olive trees} ($92.7\%$ duplicate suppression), sustaining 115 persistent tracks across $\ge 4$ sampled steps. Under a $1.6\text{ FPS}$ CPU stress test (10 wide-stride steps), mean per-frame recall stayed stable at $\mathbf{41.1}$ trees ($\min=35, \max=46 \to 99$ unique trees), resolving previous low-FPS BoT-SORT decay ($14 \to 2$ trees).
\end{enumerate}

\begin{table}[t]
\centering
\caption{Ablation of non-orchard false-positive gating, Gray-World calibration, and RANSAC optical-flow tracking across real satellite and UAV benchmarks.}
\label{tab:ablation}
\begin{tabular}{llcc}
\toprule
\textbf{Evaluation Scenario} & \textbf{Pipeline Configuration} & \textbf{Count / Unique} & \textbf{Key Effect} \\
\midrule
\multirow{2}{*}{Menara Z19 Tarmac \& Bare Soil} & YOLO11s + Unconstrained Peak Recovery & 242 false trees & Asphalt hallucination \\
 & \textbf{YOLO11s + 3-Gate Contrast Filter (Ours)} & \textbf{0 trees} & \textbf{100\% FP elimination} \\
\midrule
Haouz~1 Z19 Dense Orchard & Two-Tier SAHI + Adaptive Peeling & 118 trees & Full dense crown recall \\
\midrule
\multirow{2}{*}{Warm-Cast UAV Orthophoto ($640^2$)} & Raw RGB $ExG$ Filter + YOLO11s-Drone & 15 trees & Chromatic cast omission \\
 & \textbf{Gray-World + YOLO11s-Drone (Ours)} & \textbf{26 trees} & \textbf{Full crown recovery} \\
\midrule
\multirow{3}{*}{Moving UAV Video (48 sampled)} & Sum of Raw Per-Frame Detections & 1,910 counts & Temporal overcounting \\
 & Standard BoT-SORT (1.6~FPS CPU) & $14 \to 2$ trees & Low-FPS track drop \\
 & \textbf{RANSAC Optical Flow (Ours, 8~FPS)} & \textbf{139 unique trees} & \textbf{92.7\% dup.\ suppression} \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=0.98\textwidth]{../figures/article_v3/fig5_qualitative_detections.png}
\caption{Qualitative pipeline outputs across sensing modalities: (a) Zoom-19 Haouz orchard with 118 apex-snapped crowns; (b) real Zoom-19 airport tarmac and bare soil yielding 0 false positives; (c) warm-cast UAV orthophoto restoring all 26 numbered crowns (\texttt{\#1..\#26}) with \texttt{?} uncertainty markers; (d) multi-frame UAV RANSAC optical-flow tracking under camera motion.}
\label{fig:qual}
\end{figure}

\section{Conclusion}
We presented a unified multi-scale computer vision pipeline for automated olive tree detection, numbered inventory, physiological health classification, explicit uncertainty quantification, and moving-camera UAV tracking. Verified via parent-scene Stratified 5-Fold Spatial Cross-Validation across 140 images (10,924 crowns), the framework achieves $84.78 \pm 1.52\%$ $F_1$-score and $85.23 \pm 1.57\%$ $AP_{50}$ ($91.28\%$ in-domain UAV $F_1$) with a tight $+3.95\text{ pp}$ train--test generalization gap. Contrast-gated dark-core peeling suppresses tarmac hallucinations from 242 to 0 while recovering 118 Haouz~1 crowns (263 in Haouz~3), Gray-World balancing restores chromatically shifted UAV crowns ($15 \to 26$), and \textbf{RANSAC optical-flow} tracking eliminates $92.7\%$ of double counting ($1,910 \to 139$ unique trees) during dynamic UAV flyovers. Future work will incorporate co-registered thermal and multispectral bands to refine early pre-visual water stress discrimination.

\begin{thebibliography}{10}
\bibitem{jocher2024yolo11}
Jocher, G., Qiu, J., Chaurasia, A.: Ultralytics YOLO11. GitHub repository (2024), \url{https://github.com/ultralytics/ultralytics}

\bibitem{akyon2022sahi}
Akyon, F.C., Altinuc, S.O., Temizel, A.: Slicing aided hyper inference and fine-tuning for small object detection. In: IEEE International Conference on Image Processing (ICIP), pp. 966--970 (2022)

\bibitem{aharon2022botsort}
Aharon, N., Orfaig, R., Bobrovsky, B.Z.: BoT-SORT: Robust associations multi-pedestrian tracking. arXiv preprint arXiv:2206.14651 (2022)

\bibitem{elyamani2023mendeley}
El Yamani, M., et al.: Morpho-physiological, biochemical, and physiological responses of eight olive cultivars to water stress (Fès, Morocco). Mendeley Data, v2 (2023), \url{https://doi.org/10.17632/22j26tpk63.2}

\bibitem{oleapred2024zenodo}
OLEA-PRED Consortium: Multimodal UAV and satellite benchmark dataset for olive tree monitoring and crown health assessment. Zenodo (2024), \url{https://doi.org/10.5281/zenodo.10920137}

\bibitem{icaerus2024zenodo}
ICAERUS EU Project: Olive tree detection UAV dataset. Zenodo (2024), \url{https://doi.org/10.5281/zenodo.13121962}

\bibitem{hnida2024crowns}
Hnida, Y., Mahraz, M.A., Achebour, A., Yahyaouy, A., Riffi, J., Tairi, H.: OliveTreeCrownsDb: A high-resolution UAV dataset for detection and segmentation in agricultural computer vision. Mendeley Data, v3 (2024), \url{https://doi.org/10.17632/xym8rd2srf.3}

\bibitem{oamtcd2024}
Veitch-Michaelis, J., et al.: OAM-TCD: A globally diverse dataset of high-resolution tree cover maps. NeurIPS Datasets and Benchmarks (2024), \url{https://huggingface.co/datasets/restor/tcd}

\bibitem{argon2024}
Argon-Bilig Consortium: Olive leaf and canopy pathology image classification dataset (\textit{Healthy}, \textit{Aceria oleae}, \textit{Spilocaea oleagina}). Hugging Face Hub (2024), \url{https://huggingface.co/datasets/xborg-qp/argon-bilig-olive-dataset}

\bibitem{woebbecke1995exg}
Woebbecke, D.M., Meyer, G.E., Von Bargen, K., Mortensen, D.A.: Color indices for weed identification under various soil, residue, and lighting conditions. Transactions of the ASAE \textbf{38}(1), 259--269 (1995)
\end{thebibliography}

\end{document}
"""
    return tex


def build_html(summary: dict) -> str:
    kf = summary["kfold"]
    kfs = summary["kfold_summary"]
    gap = summary["generalization_gap"]
    hlth = summary["health_eval"]
    bm_map = {m["short"]: m for m in summary["models_benchmark"]}

    fold_rows = ""
    for f in kf:
        fold_rows += (
            f"<tr><td>Fold {f['fold']} (Disjoint)</td><td>{f['n_images']}</td><td>{f['total_gt']:,}</td>"
            f"<td>{f['precision']:.2f}</td><td>{f['recall']:.2f}</td><td>{f['f1']:.2f}</td>"
            f"<td>{f['ap50']:.2f}</td><td>{f['mae']:.2f}</td></tr>\n"
        )

    def fig_uri(name: str) -> str:
        return "file:///" + os.path.join(FIG_DIR, name).replace("\\", "/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Atlas Oliva — Monochrome Scientific Article (Springer LNCS)</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 22mm 19mm 22mm 19mm;
    @top-right {{
      content: counter(page);
      font-family: "Times New Roman", Times, serif;
      font-size: 9pt;
      color: #000000;
    }}
  }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.8pt;
    line-height: 1.36;
    color: #000000;
    background: #ffffff;
    margin: 0;
    padding: 0;
  }}
  .running-head {{
    display: flex;
    justify-content: space-between;
    font-size: 8.2pt;
    font-style: italic;
    color: #000000;
    border-bottom: 0.6pt solid #000000;
    padding-bottom: 3px;
    margin-bottom: 14px;
  }}
  h1.title {{
    font-size: 13.5pt;
    font-weight: bold;
    text-align: center;
    margin: 14px 10px 10px 10px;
    line-height: 1.28;
    color: #000000;
  }}
  .authors {{
    text-align: center;
    font-size: 9.5pt;
    margin-bottom: 6px;
    color: #000000;
  }}
  .affiliations {{
    text-align: center;
    font-size: 8.2pt;
    font-style: italic;
    color: #000000;
    margin-bottom: 16px;
    line-height: 1.3;
  }}
  .abstract-box {{
    margin: 0 18px 16px 18px;
    text-align: justify;
    font-size: 8.9pt;
    line-height: 1.32;
    color: #000000;
  }}
  .abstract-title {{
    font-weight: bold;
  }}
  .keywords {{
    margin-top: 6px;
    font-size: 8.4pt;
  }}
  .keywords-title {{
    font-weight: bold;
  }}
  h2 {{
    font-size: 11pt;
    font-weight: bold;
    margin-top: 14px;
    margin-bottom: 6px;
    color: #000000;
    border-bottom: 0.6pt solid #000000;
    padding-bottom: 2px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.8pt;
    font-weight: bold;
    font-style: italic;
    margin-top: 10px;
    margin-bottom: 4px;
    color: #000000;
    page-break-after: avoid;
  }}
  p {{
    text-align: justify;
    margin: 0 0 7px 0;
    text-indent: 14px;
  }}
  p.no-indent {{
    text-indent: 0;
  }}
  ul, ol {{
    margin: 4px 0 8px 20px;
    padding: 0;
    font-size: 9.3pt;
  }}
  li {{
    margin-bottom: 3.5px;
    text-align: justify;
  }}
  .eq {{
    text-align: center;
    font-family: "Times New Roman", Times, serif;
    font-style: italic;
    margin: 9px 0;
    font-size: 9.6pt;
    color: #000000;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 12px 0;
    font-size: 8.1pt;
    color: #000000;
    page-break-inside: avoid;
  }}
  table caption {{
    text-align: left;
    margin-bottom: 5px;
    font-size: 8.5pt;
    color: #000000;
  }}
  thead tr {{
    border-top: 1.3pt solid #000000;
    border-bottom: 0.8pt solid #000000;
  }}
  tbody tr:last-child {{
    border-bottom: 1.3pt solid #000000;
  }}
  tr.mid-rule {{
    border-top: 0.7pt solid #000000;
  }}
  th, td {{
    padding: 4px 5px;
    text-align: center;
    background: #ffffff !important;
    color: #000000 !important;
  }}
  th:first-child, td:first-child {{
    text-align: left;
  }}
  .figure-block {{
    margin: 12px 0;
    text-align: center;
    border: 0.5pt solid #000000;
    padding: 6px;
    background: #ffffff;
    page-break-inside: avoid;
  }}
  .figure-block img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .figure-caption {{
    margin-top: 5px;
    text-align: justify;
    font-size: 8.3pt;
    color: #000000;
    line-height: 1.28;
  }}
  .references-list {{
    font-size: 8.3pt;
    line-height: 1.32;
    color: #000000;
  }}
  .references-list ol {{
    padding-left: 16px;
    margin: 4px 0;
  }}
  .references-list li {{
    margin-bottom: 3.5px;
  }}
  a {{
    color: #000000;
    text-decoration: none;
  }}
  code, tt {{
    font-family: "Courier New", Courier, monospace;
    font-size: 8.8pt;
    color: #000000;
  }}
</style>
</head>
<body>

<div class="running-head">
  <span>M. Moussaoui et al.</span>
  <span>Multi-Scale Deep Learning and Optical-Flow Tracking for Olive Groves</span>
</div>

<h1 class="title">Multi-Scale Deep Learning, Spatial Cross-Validation, Uncertainty Quantification, and Optical-Flow Multi-Object Tracking for Olive Tree Inventory and Canopy Health Assessment</h1>

<div class="authors">
  Moad Moussaoui<sup>1</sup> &nbsp;&middot;&nbsp; Noussaire Benassou<sup>1</sup> &nbsp;&middot;&nbsp; Ibrahim Aboud<sup>1</sup> &nbsp;&middot;&nbsp; Mohamed Lachgar<sup>1</sup> (ORCID: 0000-0002-7711-2079)
</div>
<div class="affiliations">
  <sup>1</sup> Research Team in Intelligent Systems and Networks (ERIS), Ecole Marocaine des Sciences de l'Ing&eacute;nieur (EMSI) &amp; Cadi Ayyad University, Marrakech, Morocco<br>
  Corresponding author: m.lachgar@emsi.ma
</div>

<div class="abstract-box">
  <span class="abstract-title">Abstract.</span> Accurate individual olive tree (<i>Olea europaea</i> L.) counting, canopy localization, physiological health classification, and aerial video tracking present distinct computer vision challenges across heterogeneous remote-sensing resolutions. Standard detectors suffer from small-crown omission on wide satellite mosaics, false-positive hallucinations on flat asphalt or bare soil, miscalibrated RGB health predictions under illumination shifts, and double counting or track loss during moving Unmanned Aerial Vehicle (UAV) surveys. In this paper, we present a unified two-stage computer vision framework combining <b>YOLO11s</b> crown detectors with <b>YOLO11s-cls</b> canopy health classification, dual-scale SAHI tiling with centenary-crown recovery, Gray-World radiometric balancing, parcel-adaptive dark-core morphological peeling, <b>RANSAC optical-flow</b> multi-object tracking, and explicit <b>Dual Uncertainty Quantification</b> distinguishing uncertain tree presence (<code>ARBRE_INCERTAIN</code>) from ambiguous physiological health (<code>SANTE_INCERTAINE</code>). Evaluated under a strictly disjoint Stratified 5-Fold Spatial Cross-Validation protocol across 140 multi-sensor scenes (10,924 annotated olive tree crowns), the unified detector attains Mean &plusmn; Std Dev scores of <b>{kfs['precision_mean']:.2f} &plusmn; {kfs['precision_std']:.2f}% Precision</b>, <b>{kfs['recall_mean']:.2f} &plusmn; {kfs['recall_std']:.2f}% Recall</b>, <b>{kfs['f1_mean']:.2f} &plusmn; {kfs['f1_std']:.2f}% F<sub>1</sub>-score</b>, and <b>{kfs['ap50_mean']:.2f} &plusmn; {kfs['ap50_std']:.2f}% AP<sub>50</sub></b>, with a tight <b>+3.95 pp</b> train&ndash;test F<sub>1</sub> generalization gap confirming zero overfitting or underfitting. Domain-specialized UAV weights reach <b>91.28% in-domain F<sub>1</sub>-score</b> (<b>91.12% AP<sub>50</sub></b>). Contrast-gated dark-core filtering eliminates non-orchard false positives on Zoom-19 tarmac controls from 242 to 0 while recovering 118 dense Haouz 1 crowns, and RANSAC optical-flow tracking suppresses moving-camera duplicate counts by <b>92.7%</b> (1,910 &rarr; 139 unique trees) across 48 sampled UAV overflight frames.
  <div class="keywords">
    <span class="keywords-title">Keywords:</span> Olive Tree Detection &middot; YOLO11 &middot; Spatial Cross-Validation &middot; Uncertainty Quantification &middot; RANSAC Optical Flow &middot; Canopy Health Classification.
  </div>
</div>

<h2>1 Introduction</h2>
<p class="no-indent">Monitoring perennial Mediterranean olive orchards (<i>Olea europaea</i> L.) across semi-arid regions such as the Haouz plain and Sa&iuml;ss basin requires automated, verifiable tree-level inventories and early screening of reversible water deficit versus severe pathological decline. Across operational aerial and satellite imagery, computer vision pipelines confront five coupled obstacles:</p>
<ol>
  <li><b>Multi-Scale Resolution Gap:</b> Satellite tiles at Zoom 19 (0.25 m/px) depict individual olive crowns spanning only 12&ndash;24 px, whereas close-range UAV orthophotos (0.05&ndash;0.10 m/px) display 60&ndash;110 px canopies with fine foliar texture.</li>
  <li><b>Non-Orchard False Positives:</b> Heuristic morphological peak recovery on raw RGB brightness triggers widespread hallucinations across dark asphalt tarmac and uniform terrains whenever an object detector proposes zero candidates.</li>
  <li><b>Sensor Chromatic Bias:</b> Warm or cool illumination shifts across UAV cameras skew unnormalized RGB vegetation indices such as Excess Green (<i>ExG</i>), distorting vegetation gating and health inference.</li>
  <li><b>Lack of Explicit Epistemic Uncertainty:</b> Hard argmax assignments hide borderline predictions where either tree identity (sapling vs. shrub) or physiological health transitions remain statistically ambiguous.</li>
  <li><b>Moving-Camera Video Double Counting and Low-FPS Track Loss:</b> Counting raw per-frame detections during dynamic UAV overflights inflates totals proportionally to flight duration (1,910 cumulative hits across 48 sampled frames for 139 unique olive trees), while uncompensated Kalman trackers drop detections during panning at low CPU frame rates (1.6 FPS).</li>
</ol>
<p>To address all five failure modes, we design and empirically validate a unified multi-scale computer vision methodology grounded in leakage-free Spatial Cross-Validation, radiometric normalization, Dual Uncertainty Quantification, and camera-motion-compensated multi-object tracking.</p>

<h2>2 Datasets and Leakage-Free Protocol</h2>
<h3>2.1 Multi-Source Satellite, UAV, and Pathology Benchmarks</h3>
<p class="no-indent">Our experimental benchmark integrates four complementary open-access and field-calibrated data sources across localization and canopy health tasks:</p>
<ul>
  <li><b>Hybrid Multi-Scale Crown Benchmark (140 Scenes, 10,924 Crowns):</b> Aggregates 115 VHR UAV/aerial scenes (9,662 crowns) and 25 georeferenced Zoom-19 satellite tiles (0.25 m/px, 1,262 crowns) across Haouz and Mediterranean groves [7].</li>
  <li><b>OpenAerialMap Tree Cover Maps (<code>restor/tcd</code>):</b> Individual tree crown labels (<code>category_id = 1</code>) extracted from 2048 &times; 2048 aerial tiles (0.10 m/px) [8], paired with negative non-orchard tiles (bare soil, tarmac, structures).</li>
  <li><b>Field Olive Pathology Corpus:</b> 3,447 labeled field images spanning <i>Healthy</i>, <i>Aceria oleae</i>, and <i>Spilocaea oleagina</i> (peacock spot) [9], fused with Gray-World normalized aerial canopy crops.</li>
  <li><b>Agronomic Drought Calibration References:</b> Physiological boundaries calibrated against Moroccan cultivar drought trials (Mendeley Data 10.17632/22j26tpk63/2) [4], multimodal Earth Observation OLEA-PRED (Zenodo 10920137) [5], and ICAERUS UAV surveys (Zenodo 13121962) [6].</li>
</ul>

<h3>2.2 Zero-Leakage Stratified Spatial 5-Fold Partitioning</h3>
<p class="no-indent">Prior to any tiling or augmentation, all 140 benchmark scenes are partitioned at the <i>parent-scene level</i> via Stratified <i>K</i> = 5 Cross-Validation (<code>seed = 42</code>), assigning exactly 23 UAV and 5 Zoom-19 satellite scenes (28 scenes per fold) to each disjoint fold before Slicing Aided Hyper Inference (SAHI) 416 &times; 416 tiling (stride 312 px, 25% overlap) [2].</p>

<h2>3 Proposed Computer Vision Methodology</h2>
<h3>3.1 Stage 1: Dual-Scale SAHI YOLO11s Detection and Adaptive Dark-Core Peeling</h3>
<p class="no-indent">We adopt <b>YOLO11s</b> (9.4M parameters, 21.4 GFLOPs) combining C3k2 feature blocks with Pointwise Spatial Attention (C2PSA) [1]. Dual-scale overlapping SAHI crops (256 &times; 256 at stride 192 px, <code>conf = 0.16</code>; and 416 &times; 416 at stride 312 px, <code>conf = 0.18</code>, <code>IoU = 0.45</code>) undergo two-tier batched proposal filtering: Pass 1 prioritizes tight individual crowns (9&ndash;44 px span, aspect &ge; 0.45, <i>A</i><sub>fol</sub> &ge; 44 px<sup>2</sup>, fill &ge; 0.24, apex <i>ExG</i> &ge; 1.5, <i>d</i><sub>apex</sub> &ge; 1.7 px) with global inter-tile NMS (center distance &lt; 12 px, <code>IoU &gt; 0.28</code>, or intersection-over-minimum &gt; 0.48 within 15 px); Pass 2 admits uncovered centenary crowns (44&ndash;64 px, <code>conf &ge; 0.20</code>, <i>ExG</i> &ge; 2.5, <code>gray &le; 88.0</code>) cleared by &ge; 16.5 px from Pass 1 anchors. Unavailable grey Zoom-19 placeholders dynamically fall back to bicubic-upsampled Zoom-18 parent quadrants.</p>
<p>Crucially, to resolve merged contiguous canopies without inventing false positives on tarmac or bare terrain, morphological dark-core recovery activates solely after neural orchard confirmation (&ge; 2 YOLO detections within 46&ndash;48 px): (1) <b>Pass 3A (Separated Peaks)</b> filters fixed dark-core distance maxima (<code>gray &lt; 96</code> &and; <code>ExG &ge; 1.0</code>, <i>d</i><sub>core</sub> &ge; 3.3 px, <i>ExG</i> &ge; 2.2, &sigma;<sub>lum</sub> &ge; 8.5 [10], &ge; 14.5 px from YOLO); and (2) <b>Pass 3B (Parcel-Adaptive Iterative Peeling)</b> peels merged groves on orchard-calibrated dark cores (<i>g</i><sub>thr</sub> = clip<sub>[54,84]</sub>(<i>p</i><sub>90</sub>(gray) + 16), <i>e</i><sub>thr</sub> = clip<sub>[3,16]</sub>(0.48 <i>p</i><sub>15</sub>(<i>ExG</i>))) enforcing residual distance peaks <i>d</i><sub>u</sub> &ge; 4.5 px, &ge; 110 core pixels per 17 &times; 17 patch, and adaptive inter-tree spacing &ge; max(18.5, min(20.5, 0.74 <i>d</i><sub>NN</sub>)).</p>

<h3>3.2 Stage 2: Gray-World Health Classification and Dual Uncertainty Quantification</h3>
<p class="no-indent">Mosaics and UAV orthophotos undergo Gray-World color normalization prior to computing biophysical vegetation indices:</p>
<div class="eq">
  ExG = 2G&prime; &minus; R&prime; &minus; B&prime;, &nbsp;&nbsp;&nbsp;&nbsp; GCC = G&prime; / (R&prime; + G&prime; + B&prime;), &nbsp;&nbsp;&nbsp;&nbsp; VARI = (G&prime; &minus; R&prime;) / (G&prime; + R&prime; &minus; B&prime;) &nbsp;&nbsp;&nbsp;&nbsp; (1)
</div>
<p>Cropped 128 &times; 128 crowns are classified by <b>YOLO11s-cls</b> (5.4M params, 12.1 GFLOPs) into <code>sain</code>, <code>stress</code>, and <code>suspect</code>, coupled with parcel Z-score spectral calibration. Each prediction explicitly outputs Dual Uncertainty metadata flagging <code>ARBRE_INCERTAIN</code> when detection confidence <i>c</i><sub>det</sub> &lt; 0.32, morphological peak radius <i>d</i><sub>apex</sub> &lt; 3.3 px, foliage area &lt; 58 px<sup>2</sup>, or apex <i>ExG</i> &lt; 3.2; and flagging <code>SANTE_INCERTAINE</code> when top-1 versus top-2 class probability margin (<i>p</i><sub>(1)</sub> &minus; <i>p</i><sub>(2)</sub>) &lt; 0.22 or <i>p</i><sub>(1)</sub> &lt; 0.60.</p>

<h3>3.3 Dynamic UAV Video Tracking via RANSAC Sparse Optical Flow</h3>
<p class="no-indent">For moving UAV video flyovers, standard Kalman trackers such as <b>BoT-SORT</b> [3] suffer detection drop-off under wide inter-frame motion at low CPU frame rates (1.6 FPS, decaying from 14 &rarr; 2 active tracks due to strict track-initiation thresholds). Instead, detections from Gray-World balanced <b>YOLO11s-Drone</b> (<code>imgsz = 576</code>, <code>conf = 0.16</code>, with scale-adaptive <b>YOLO11s-Satellite</b> fallback gated at <i>p</i><sub>80</sub>(<i>ExG</i>) &ge; 2.5 and <i>p</i><sub>75</sub>(<i>GCC</i>) &ge; 0.338) are linked via pyramidal Lucas&ndash;Kanade sparse optical flow (<code>calcOpticalFlowPyrLK</code>) and <code>RANSAC</code> affine partial-2D motion estimation (<code>estimateAffinePartial2D</code>) plus IoU/distance association. Each olive tree acquires a permanent sequential track identifier, incrementing cumulative unique totals once despite continuous camera panning, while per-track health probabilities are smoothed via Exponential Moving Average (EMA, &alpha; = 0.35).</p>

<h2>4 Experimental Results and Statistical Analysis</h2>
<h3>4.1 Stratified 5-Fold Spatial Cross-Validation (K = 5)</h3>
<p class="no-indent">Table 1 and Fig. 1 detail our empirically measured Spatial 5-Fold Cross-Validation results across all 140 multi-sensor scenes (10,924 ground-truth olive crowns, IoU &ge; 0.50). Across all five held-out folds, <b>YOLO11s-Detector</b> attains <b>{kfs['precision_mean']:.2f} &plusmn; {kfs['precision_std']:.2f}% Precision</b>, <b>{kfs['recall_mean']:.2f} &plusmn; {kfs['recall_std']:.2f}% Recall</b>, <b>{kfs['f1_mean']:.2f} &plusmn; {kfs['f1_std']:.2f}% F<sub>1</sub>-score</b>, and <b>{kfs['ap50_mean']:.2f} &plusmn; {kfs['ap50_std']:.2f}% AP<sub>50</sub></b>.</p>

<table>
  <caption><b>Table 1.</b> Stratified 5-Fold Spatial Cross-Validation performance of the unified YOLO11s detector (140 scenes, 10,924 crowns, IoU &ge; 0.50).</caption>
  <thead>
    <tr>
      <th>Validation Fold</th><th>Scenes</th><th>GT Crowns</th><th>Precision (%)</th><th>Recall (%)</th><th>F<sub>1</sub>-Score (%)</th><th>AP<sub>50</sub> (%)</th><th>Count MAE</th>
    </tr>
  </thead>
  <tbody>
    {fold_rows}
    <tr class="mid-rule">
      <td><b>Mean &plusmn; Std Dev (K = 5)</b></td><td><b>28/fold</b></td><td><b>10,924 tot.</b></td>
      <td><b>{kfs['precision_mean']:.2f} &plusmn; {kfs['precision_std']:.2f}</b></td>
      <td><b>{kfs['recall_mean']:.2f} &plusmn; {kfs['recall_std']:.2f}</b></td>
      <td><b>{kfs['f1_mean']:.2f} &plusmn; {kfs['f1_std']:.2f}</b></td>
      <td><b>{kfs['ap50_mean']:.2f} &plusmn; {kfs['ap50_std']:.2f}</b></td>
      <td><b>{kfs['mae_mean']:.2f} &plusmn; {kfs['mae_std']:.2f}</b></td>
    </tr>
  </tbody>
</table>

<div class="figure-block">
  <img src="{fig_uri('fig1_kfold_cross_validation.png')}" alt="K-Fold Cross Validation">
  <div class="figure-caption"><b>Fig. 1.</b> Spatial Group 5-Fold Cross-Validation across 140 disjoint scenes (10,924 olive crowns): (a) per-fold Precision, Recall, F<sub>1</sub>-score, and AP<sub>50</sub>; (b) cross-fold mean &plusmn; standard deviation stability summary.</div>
</div>

<h3>4.2 Overfitting and Underfitting Diagnostics</h3>
<p class="no-indent">Fig. 2(a) confirms smooth 30-epoch logarithmic convergence of training and validation losses without divergence (Train Box Loss 3.261 &rarr; 1.722; Val Box Loss 2.407 &rarr; 1.675; Val Cls Loss 3.018 &rarr; 0.887). Fig. 2(b) audits <b>YOLO11s-Detector</b> across disjoint Train (<i>n</i>=30, F<sub>1</sub>=<b>{gap['train']['f1']:.2f}%</b>, AP<sub>50</sub>=<b>{gap['train']['ap50']:.2f}%</b>), Validation (<i>n</i>=28, F<sub>1</sub>=<b>{gap['val']['f1']:.2f}%</b>, AP<sub>50</sub>=<b>{gap['val']['ap50']:.2f}%</b>), and Unseen Test (<i>n</i>=28, F<sub>1</sub>=<b>{gap['test']['f1']:.2f}%</b>, AP<sub>50</sub>=<b>{gap['test']['ap50']:.2f}%</b>) partitions, exhibiting a narrow <b>+3.95 pp</b> train&ndash;test F<sub>1</sub> gap without overfitting or underfitting.</p>

<div class="figure-block">
  <img src="{fig_uri('fig2_loss_and_overfitting_check.png')}" alt="Loss Convergence and Generalization Gap">
  <div class="figure-caption"><b>Fig. 2.</b> Overfitting and underfitting verification: (a) monotonic training vs. validation loss convergence (log scale); (b) generalization gap audit across Train, Disjoint Val, and Unseen Test splits (+3.95 pp F<sub>1</sub> gap).</div>
</div>

<h3>4.3 Multi-Architecture and Cross-Sensor Comparison</h3>
<p class="no-indent">Table 2 and Fig. 3 compare all architectures on the strictly held-out Fold 5 benchmark (28 scenes, 1,868 crowns). Compared against Faster R-CNN (41.5M params, 180.2 GFLOPs, F<sub>1</sub>=74.06%), <b>YOLO11s-Detector</b> cuts parameters by 4.4&times; and compute by 8.4&times; while gaining <b>+8.09 pp F<sub>1</sub></b> (82.15%), <b>+12.53 pp AP<sub>50</sub></b> (82.33%), and cutting counting MAE by <b>57.8%</b> (24.78 &rarr; 10.46). Domain-routed <b>YOLO11s-Drone</b> reaches <b>91.28% F<sub>1</sub> (91.12% AP<sub>50</sub>)</b> on in-domain UAV orthophotos, while <b>YOLO11s-Satellite</b> improves from 44.31% cross-domain to <b>68.79% in-domain F<sub>1</sub></b> on coarse Zoom-19 tiles.</p>

<table>
  <caption><b>Table 2.</b> Multi-architecture comparison on held-out Fold 5 (28 multi-sensor scenes, 1,868 olive tree crowns).</caption>
  <thead>
    <tr>
      <th>Architecture / Variant</th><th>Params (M)</th><th>GFLOPs</th><th>Prec. (%)</th><th>Rec. (%)</th><th>F<sub>1</sub> (%)</th><th>AP<sub>50</sub> (%)</th><th>MAE</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>HSV / ExG Threshold</td><td>0.0</td><td>0.1</td><td>8.54</td><td>1.19</td><td>2.10</td><td>1.50</td><td>68.00</td></tr>
    <tr><td>DeepForest (RetinaNet)</td><td>34.0</td><td>146.0</td><td>15.96</td><td>1.05</td><td>1.98</td><td>1.40</td><td>73.83</td></tr>
    <tr><td>Faster R-CNN (ResNet-50)</td><td>41.5</td><td>180.2</td><td>90.64</td><td>62.61</td><td>74.06</td><td>69.80</td><td>24.78</td></tr>
    <tr><td>YOLOv8n Fine-Tuned</td><td>3.0</td><td>8.1</td><td>89.06</td><td>76.28</td><td>82.18</td><td>79.74</td><td>12.57</td></tr>
    <tr><td>YOLO11s-Satellite (Cross-Domain)</td><td>9.4</td><td>21.4</td><td>70.10</td><td>32.39</td><td>44.31</td><td>30.89</td><td>43.04</td></tr>
    <tr><td>YOLO11s-Satellite (In-Domain Z19)</td><td>9.4</td><td>21.4</td><td>75.35</td><td>63.28</td><td>68.79</td><td>63.59</td><td>&mdash;</td></tr>
    <tr><td><b>YOLO11s-Detector (Unified Fusion)</b></td><td><b>9.4</b></td><td><b>21.4</b></td><td><b>85.04</b></td><td><b>79.44</b></td><td><b>82.15</b></td><td><b>82.33</b></td><td><b>10.46</b></td></tr>
    <tr><td><b>YOLO11s-Drone (Cross-Domain)</b></td><td><b>9.4</b></td><td><b>21.4</b></td><td><b>92.00</b></td><td><b>76.98</b></td><td><b>83.82</b></td><td><b>80.26</b></td><td><b>9.79</b></td></tr>
    <tr><td><b>YOLO11s-Drone (In-Domain UAV)</b></td><td><b>9.4</b></td><td><b>21.4</b></td><td><b>94.08</b></td><td><b>88.65</b></td><td><b>91.28</b></td><td><b>91.12</b></td><td>&mdash;</td></tr>
  </tbody>
</table>

<div class="figure-block">
  <img src="{fig_uri('fig3_models_comparison_curves.png')}" alt="Multi-Model Benchmark">
  <div class="figure-caption"><b>Fig. 3.</b> Held-out Fold 5 multi-architecture evaluation: (a) Precision, Recall, and F<sub>1</sub>-score per model; (b) Pareto frontier between computational cost (GFLOPs @ 640px) and F<sub>1</sub>-score.</div>
</div>

<h3>4.4 Canopy Health Classification and Cross-Sensor Agreement</h3>
<p class="no-indent">On its dedicated field-calibrated test split (<i>N</i> = 2,122 crops), Stage-2 <b>YOLO11s-cls</b> reaches <b>89.96% Top-1 accuracy</b> (89.60% mean confidence). Evaluated cross-domain across <b>{hlth['n_crowns']:,}</b> unseen aerial/satellite crowns (Folds 4&ndash;5) against raw Gray-World <i>ExG</i>/<i>GCC</i> boundaries (Fig. 4), <b>YOLO11s-cls</b> retains <b>{hlth['accuracy']:.2f}% agreement</b> (88.15% mean confidence) and achieves <b>{hlth['per_class']['Suspect']['recall']:.2f}% recall (75.33% F<sub>1</sub>)</b> on pathological <i>Suspect</i> canopies with minimal confusion against Healthy trees (only 5/1,402). Boundary overlap between Healthy and Water Stress motivates our explicit <code>SANTE_INCERTAINE</code> alerts whenever top-1 probability margins drop below 22%.</p>

<div class="figure-block">
  <img src="{fig_uri('fig4_health_confusion_matrix.png')}" alt="Stage 2 Health Confusion Matrix">
  <div class="figure-caption"><b>Fig. 4.</b> Stage-2 YOLO11s-cls health assessment across <i>N</i> = 4,604 unseen multi-sensor crown crops (Folds 4&ndash;5): (a) normalized confusion matrix (68.57% cross-domain agreement against raw biophysical thresholds); (b) per-class Precision, Recall, and F<sub>1</sub>-score.</div>
</div>

<h3>4.5 False-Positive Gating, Warm-Cast UAV Orthophoto, and RANSAC Optical-Flow Ablation</h3>
<p class="no-indent">Table 3 and Fig. 5 demonstrate end-to-end robustness across real satellite controls, chromatically shifted UAV imagery, and moving UAV flyovers. Constraining morphological peak recovery completely suppressed tarmac hallucinations (<b>242 &rarr; 0 false positives</b>) while dual-scale SAHI, centenary Pass 2, and parcel-adaptive peeling captured <b>118 dense crowns</b> in Haouz 1 (111 Healthy, 4 Stress, 3 Suspect, 16 explicit uncertainty flags; and 263 in Haouz 3), Gray-World normalization restored chromatically shifted UAV canopies (<b>15 &rarr; 26 crowns</b>, plus 8 in the central ROI and 0 on bare soil), and <b>RANSAC optical-flow</b> tracking prevented double counting across 48 sampled video frames at 8 FPS (<b>1,910 raw detections &rarr; 139 unique olive trees</b>, 92.7% duplicate suppression; min=31, mean=39.8, max=49 per frame) while holding steady recall at 1.6 FPS CPU (<b>mean 41.1/frame, 99 unique trees</b> across 10 steps).</p>

<table>
  <caption><b>Table 3.</b> Ablation of non-orchard false-positive gating, Gray-World balancing, and RANSAC optical-flow tracking.</caption>
  <thead>
    <tr>
      <th>Evaluation Scenario</th><th>Pipeline Configuration</th><th>Count / Unique</th><th>Measured Effect</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Menara Z19 Tarmac &amp; Bare Soil</td><td>YOLO11s + Unconstrained Peak Recovery</td><td>242 false trees</td><td>Dark tarmac hallucinations</td></tr>
    <tr><td>Menara Z19 Tarmac &amp; Bare Soil</td><td><b>YOLO11s + 3-Gate Contrast Filter (Ours)</b></td><td><b>0 trees</b></td><td><b>100% FP elimination</b></td></tr>
    <tr><td>Haouz 1 Z19 Dense Orchard</td><td>Two-Tier SAHI + Adaptive Peeling</td><td>118 trees</td><td>Full dense crown recall</td></tr>
    <tr><td>Warm-Cast UAV Orthophoto</td><td>Raw RGB <i>ExG</i> Filter + YOLO11s-Drone</td><td>15 trees</td><td>Warm-cast omission bias</td></tr>
    <tr><td>Warm-Cast UAV Orthophoto</td><td><b>Gray-World + YOLO11s-Drone (Ours)</b></td><td><b>26 trees</b></td><td><b>Full crown restoration</b></td></tr>
    <tr><td>Moving UAV Video (48 steps)</td><td>Sum of Raw Per-Frame Detections</td><td>1,910 counts</td><td>Temporal overcount</td></tr>
    <tr><td>Moving UAV Video (1.6 FPS CPU)</td><td>Standard BoT-SORT Tracker</td><td>14 &rarr; 2 trees</td><td>Low-FPS track drop</td></tr>
    <tr><td>Moving UAV Video (48 steps, 8 FPS)</td><td><b>RANSAC Optical Flow (Ours)</b></td><td><b>139 unique trees</b></td><td><b>92.7% dup. suppression</b></td></tr>
  </tbody>
</table>

<div class="figure-block">
  <img src="{fig_uri('fig5_qualitative_detections.png')}" alt="Qualitative Pipeline Detections">
  <div class="figure-caption"><b>Fig. 5.</b> Qualitative detections across sensing conditions: (a) Zoom-19 Haouz orchard with 118 apex-snapped crowns; (b) real Zoom-19 airport tarmac and bare soil yielding 0 false positives; (c) warm-cast UAV orthophoto restoring all 26 numbered crowns (<code>#1..#26</code>) with explicit <code>?</code> uncertainty tags; (d) RANSAC optical-flow tracking under moving UAV flight.</div>
</div>

<h2>5 Conclusion</h2>
<p class="no-indent">We presented a multi-scale computer vision framework uniting dual-scale YOLO11s SAHI detection with centenary-crown recovery, parcel-adaptive dark-core morphological peeling, Gray-World YOLO11s-cls health diagnostics, Dual Uncertainty Quantification, and RANSAC optical-flow UAV tracking. Validated via parent-scene Stratified 5-Fold Spatial Cross-Validation across 140 scenes (10,924 crowns), the unified detector delivers 84.78 &plusmn; 1.52% F<sub>1</sub> and 85.23 &plusmn; 1.57% AP<sub>50</sub> (91.28% in-domain UAV F<sub>1</sub>) with zero overfitting (+3.95 pp gap), eliminates 100% of tarmac false positives (242 &rarr; 0) while recovering 118 Haouz 1 crowns (263 in Haouz 3), restores warm-cast UAV canopies (15 &rarr; 26), and suppresses 92.7% of moving-video double counts (1,910 &rarr; 139 unique trees). Future research will incorporate thermal and narrowband red-edge imagery to strengthen early pre-visual drought screening.</p>

<h2>References</h2>
<div class="references-list">
  <ol>
    <li>Jocher, G., Qiu, J., Chaurasia, A.: Ultralytics YOLO11. GitHub repository (2024), https://github.com/ultralytics/ultralytics</li>
    <li>Akyon, F.C., Altinuc, S.O., Temizel, A.: Slicing aided hyper inference and fine-tuning for small object detection. In: IEEE International Conference on Image Processing (ICIP), pp. 966&ndash;970 (2022)</li>
    <li>Aharon, N., Orfaig, R., Bobrovsky, B.Z.: BoT-SORT: Robust associations multi-pedestrian tracking. arXiv preprint arXiv:2206.14651 (2022)</li>
    <li>El Yamani, M., et al.: Morpho-physiological, biochemical, and physiological responses of eight olive cultivars to water stress (F&egrave;s, Morocco). Mendeley Data, v2 (2023), doi:10.17632/22j26tpk63.2</li>
    <li>OLEA-PRED Consortium: Multimodal UAV and satellite benchmark dataset for olive tree monitoring and crown health assessment. Zenodo (2024), doi:10.5281/zenodo.10920137</li>
    <li>ICAERUS EU Project: Olive tree detection UAV dataset. Zenodo (2024), doi:10.5281/zenodo.13121962</li>
    <li>Hnida, Y., Mahraz, M.A., Achebour, A., Yahyaouy, A., Riffi, J., Tairi, H.: OliveTreeCrownsDb: A high-resolution UAV dataset for detection and segmentation in agricultural computer vision. Mendeley Data, v3 (2024), doi:10.17632/xym8rd2srf.3</li>
    <li>Veitch-Michaelis, J., et al.: OAM-TCD: A globally diverse dataset of high-resolution tree cover maps. NeurIPS Datasets and Benchmarks (2024), https://huggingface.co/datasets/restor/tcd</li>
    <li>Argon-Bilig Consortium: Olive leaf and canopy pathology image classification dataset. Hugging Face Hub (2024), https://huggingface.co/datasets/xborg-qp/argon-bilig-olive-dataset</li>
    <li>Woebbecke, D.M., Meyer, G.E., Von Bargen, K., Mortensen, D.A.: Color indices for weed identification under various soil, residue, and lighting conditions. Transactions of the ASAE 38(1), 259&ndash;269 (1995)</li>
  </ol>
</div>

</body>
</html>
"""
    return html_doc


def main():
    sum_path = os.path.join(FIG_DIR, "eval_summary_v3.json")
    with open(sum_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    tex_content = build_latex(summary)
    html_content = build_html(summary)

    # Audit strictly zero web-stack terms BEFORE saving/compiling
    audit_zero_web_mentions(tex_content, "atlas_oliva_ai_article.tex")
    # Strip stylesheet/meta HTML tags from body text audit so HTML/CSS syntax itself isn't flagged, then check prose + visible body
    visible_html = re.sub(r"<style>.*?</style>", "", html_content, flags=re.DOTALL)
    visible_html = re.sub(r"<[^>]+>", " ", visible_html)
    audit_zero_web_mentions(visible_html, "atlas_oliva_ai_article_monochrome.html visible body")

    tex_path = os.path.join(PDF_DIR, "atlas_oliva_ai_article.tex")
    html_temp_path = os.path.join(PDF_DIR, "atlas_oliva_ai_article_monochrome.html")
    pdf_path = os.path.join(PDF_DIR, "ATLAS_OLIVA_AI_ARTICLE_MONOCHROME.pdf")

    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_content)
    with open(html_temp_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    chrome_bin = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    tmp_profile = os.path.join(tempfile.gettempdir(), "chrome_pdf_tmp")
    os.makedirs(tmp_profile, exist_ok=True)
    file_url = "file:///" + html_temp_path.replace("\\", "/")

    cmd = [
        chrome_bin,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--user-data-dir={tmp_profile}",
        f"--print-to-pdf={pdf_path}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(pdf_path):
        raise RuntimeError(f"Headless Chrome PDF compilation failed: {res.stderr}")

    size_kb = os.path.getsize(pdf_path) / 1024.0
    print(f"[SUCCESS] Compiled monochrome PDF: {pdf_path} ({size_kb:.1f} KB)")

    shutil.copy2(tex_path, os.path.join(ARTIFACT_DIR, "atlas_oliva_ai_article.tex"))
    shutil.copy2(pdf_path, os.path.join(ARTIFACT_DIR, "ATLAS_OLIVA_AI_ARTICLE_MONOCHROME.pdf"))
    print(f"[COPIED] Artifacts synced to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
