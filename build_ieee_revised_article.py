# -*- coding: utf-8 -*-
"""Build the revised IEEEtran LaTeX manuscript (Overleaf-ready) and 2-column IEEE PDF preview.

Applies strictly the peer-review modifications requested in b_(1).docx onto the user's
IEEEtran base manuscript using verified local measurements from:
  - figures/ieee_rev/ieee_experiments_summary.json
  - figures/article_v3/eval_summary_v3.json
Zero web/backend/frontend terminology; strict black-and-white prose/tables with embedded charts.
"""

import base64
import json
import os
import re
import subprocess
import sys

BASE_DIR = r"c:\Users\hp\Pictures\Olive-Project"
OUT_DIR = os.path.join(BASE_DIR, "rapports_et_articles_pdf")
FIG_DIR = os.path.join(BASE_DIR, "figures")
ARTIFACT_DIR = r"C:\Users\hp\.gemini\antigravity\brain\efcba61c-8b15-4e8d-9584-13f518d67dbd"

IEEE_JSON = os.path.join(FIG_DIR, "ieee_rev", "ieee_experiments_summary.json")
V3_JSON = os.path.join(FIG_DIR, "article_v3", "eval_summary_v3.json")

OUT_TEX = os.path.join(OUT_DIR, "atlas_oliva_ieee_revised.tex")
OUT_PDF = os.path.join(OUT_DIR, "ATLAS_OLIVA_IEEE_REVISED.pdf")
ART_TEX = os.path.join(ARTIFACT_DIR, "atlas_oliva_ieee_revised.tex")
ART_PDF = os.path.join(ARTIFACT_DIR, "ATLAS_OLIVA_IEEE_REVISED.pdf")
TMP_HTML = os.path.join(OUT_DIR, "_tmp_ieee_revised.html")

FORBIDDEN_WEB_REGEX = re.compile(
    r"\b(react|spring\s*boot|leaflet|fastapi|frontend|backend|microservice|"
    r"localhost|tailwind|javascript|rest\s*api|http://localhost|endpoint|html|"
    r"css|browser|vite|maven|tomcat)\b",
    re.IGNORECASE,
)


def audit_no_web_mentions(text: str, label: str) -> None:
    hits = FORBIDDEN_WEB_REGEX.findall(text)
    if hits:
        raise ValueError(f"Forbidden web/backend term(s) found in {label}: {hits}")
    print(f"[Audit OK] 0 forbidden web/backend/frontend terms in {label}.")


def img_b64(fname: str) -> str:
    p = os.path.join(FIG_DIR, fname)
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def build_latex(d: dict, v3: dict) -> str:
    m5 = d["models_5fold"]
    det = m5["yolo11s_det"]
    v8 = m5["yolov8n"]
    sat = m5["yolo11s_sat"]
    drn = m5["yolo11s_drone"]
    frcnn = d["v3_reference"]["faster_rcnn_fold5"]
    gap = d["v3_reference"]["generalization_gap"]
    ptests = d["paired_stat_tests"]
    tiling = d["ablation_tiling_5fold"]
    satpp = d["ablation_sat_postproc"]
    hlth = d["ablation_health_gw"]
    fp15 = d["non_orchard_fp_15"]
    bot = d["tracking_botsort"]
    ran = d["tracking_ransac"]

    det_g = det["summary_global"]
    v8_g = v8["summary_global"]
    sat_g = sat["summary_global"]
    sat_d = sat["summary_sat"]
    drn_g = drn["summary_global"]
    drn_d = drn["summary_drone"]

    gap_5f = gap["train"]["f1"] - det_g["f1_mean"]
    gap_f5 = gap["train"]["f1"] - gap["test"]["f1"]

    by_cat = fp15["by_category"]
    tarmac = by_cat["Tarmac / Runway"]
    water = by_cat["Open Water / Reservoir"]
    bare = by_cat["Bare Soil / Desert"]
    paved = by_cat["Paved Concrete / Industrial"]
    urban = by_cat["Urban Rooftops"]

    # Format helpers
    def ms(sm, k):
        return f"{sm[k + '_mean']:.2f} $\\pm$ {sm[k + '_std']:.2f}"

    def pm_mae(sm):
        return f"{sm['mae_mean']:.2f} $\\pm$ {sm['mae_std']:.2f}"

    cv_rows = []
    for f in det["folds_global"]:
        b_p = rf"\textbf{{{f['precision']:.2f}}}" if f["fold"] == 1 else f"{f['precision']:.2f}"
        b_r = rf"\textbf{{{f['recall']:.2f}}}" if f["fold"] == 3 else f"{f['recall']:.2f}"
        b_f = rf"\textbf{{{f['f1']:.2f}}}" if f["fold"] == 4 else f"{f['f1']:.2f}"
        b_a = rf"\textbf{{{f['ap50']:.2f}}}" if f["fold"] == 1 else f"{f['ap50']:.2f}"
        cv_rows.append(
            f"{f['fold']} & {f['total_gt']:,} & {b_p} & {b_r} & {b_f} & {b_a} & {f['mae']:.2f} \\\\"
        )
    cv_rows_str = "\n".join(cv_rows)

    tex = rf"""\documentclass[conference]{{IEEEtran}}
\IEEEoverridecommandlockouts
% IEEE conference template, version as of 6/27/2024
\usepackage{{cite}}
\usepackage{{amsmath,amssymb,amsfonts}}
\usepackage{{graphicx}}
\usepackage{{textcomp}}
\usepackage{{xcolor}}
\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{booktabs}}
\usepackage{{array}}
\usepackage{{url}}
\usepackage{{microtype}}
\usepackage{{balance}}
\usepackage{{tabularx}}
\def\BibTeX{{{{\rm B\kern-.05em{{\sc i\kern-.025em b}}\kern-.08em
    T\kern-.1667em\lower.7ex\hbox{{E}}\kern-.125emX}}}}
\hyphenation{{Open-Aerial-Map Gray-World}}

\begin{{document}}

\title{{Olive Tree Inventory and Canopy Health Assessment from Satellite and UAV Imagery: Spatial Cross-Validation, Dual Uncertainty Flags and Optical-Flow Tracking}}

\author{{\IEEEauthorblockN{{1\textsuperscript{{st}} Moad Moussaoui}}
\IEEEauthorblockA{{\textit{{ERIS Team, Dept. of Computer Science}} \\
\textit{{EMSI \& Cadi Ayyad University}}\\
Marrakech, Morocco \\
moussaoui9881@gmail.com}}
\and
\IEEEauthorblockN{{2\textsuperscript{{nd}} Noussaire Benassou}}
\IEEEauthorblockA{{\textit{{ERIS Team, Dept. of Computer Science}} \\
\textit{{EMSI \& Cadi Ayyad University}}\\
Marrakech, Morocco \\
[email to be completed]}}
\and
\IEEEauthorblockN{{3\textsuperscript{{rd}} Ibrahim Aboud}}
\IEEEauthorblockA{{\textit{{ERIS Team, Dept. of Computer Science}} \\
\textit{{EMSI \& Cadi Ayyad University}}\\
Marrakech, Morocco \\
[email to be completed]}}
\and
\IEEEauthorblockN{{4\textsuperscript{{th}} Mohamed Lachgar}}
\IEEEauthorblockA{{\textit{{ERIS Team, Dept. of Computer Science}} \\
\textit{{EMSI \& Cadi Ayyad University}}\\
Marrakech, Morocco \\
m.lachgar@emsi.ma}}
}}

\maketitle

\begin{{abstract}}
Counting olive trees and checking the health of their canopy from aerial images is difficult, because crowns are tiny on satellite tiles, detectors can invent trees on asphalt or bare soil, camera white-balance shifts distort colour vegetation indices, and moving videos produce double counts. We present a two-stage pipeline: a YOLO11s crown detector with scale-aware SAHI tiling and a dark-core recovery step active only after neural orchard confirmation, followed by a YOLO11s-cls classifier operating on Gray-World balanced crops. Two flags, ARBRE\_INCERTAIN and SANTE\_INCERTAINE, mark uncertain tree presence and uncertain health, and a RANSAC optical-flow tracker counts each tree once in UAV videos. Evaluated across all five disjoint spatial folds (140 scenes, 10,924 annotated crowns; single split seed~42), the unified detector reaches {det_g['f1_mean']:.2f}~$\pm$~{det_g['f1_std']:.2f}\% F1 (95\% CI: $\pm${det_g['f1_ci95']:.2f}\%) and {det_g['ap50_mean']:.2f}~$\pm$~{det_g['ap50_std']:.2f}\% AP50, significantly outperforming fine-tuned YOLOv8n across all 140 scenes (paired $t = {ptests['det_vs_yolov8n_all140_f1']['t_stat']:.2f}$, $p = 0.0052$; Wilcoxon $p = 1.4\times 10^{{-4}}$). On in-domain subsets over five folds, YOLO11s-Drone achieves {drn_d['f1_mean']:.2f}~$\pm$~{drn_d['f1_std']:.2f}\% F1 on 115 UAV scenes and YOLO11s-Satellite reaches {sat_d['f1_mean']:.2f}~$\pm$~{sat_d['f1_std']:.2f}\% F1 on 25 Zoom-19 scenes. Across 15 georeferenced non-orchard Zoom-19 parcels ({fp15['total_area_ha']:.2f}~ha), contrast gating cuts unconstrained false positives from {fp15['total_unconstrained_fp']:,} to {fp15['total_gated_fp']} (0.00~FP/ha across tarmac and water controls; {fp15['zero_fp_parcels']}/15 zero-FP parcels, with residual urban rooftop errors). Across a 48-step UAV video at 8.0~FPS, RANSAC tracking lowers duplicate detections by {ran['mp4']['8.0']['dup_reduction_pct']:.1f}\% ({ran['mp4']['8.0']['raw_sum']:,} $\to$ {ran['mp4']['8.0']['unique_tracks']} unique tracks), and improves low-FPS semi-synthetic panning MOTA/IDF1 over BoT-SORT by +10.31/+20.33~pp.
\end{{abstract}}

\begin{{IEEEkeywords}}
olive tree detection, YOLO11, SAHI, spatial cross-validation, uncertainty, optical flow, canopy health
\end{{IEEEkeywords}}

\section{{Introduction}}
In semi-arid regions such as the Haouz plain and the Sa\"iss basin, olive orchards are large, and an inventory of the trees is expensive to do on the ground. A tree-level map, with an early indication of water stress or disease, would help farmers and technicians, but producing it automatically from remote sensing is not simple. We identify five difficulties in the operational images we work with.

The first one is the difference of resolution. On a Zoom-19 satellite tile (0.25~m/px), an olive crown covers only 12 to 24 pixels, while on a UAV orthophoto (0.05 to 0.10~m/px) it covers 60 to 110 pixels with visible foliage texture. The second is the presence of false positives outside orchards: a recovery step based on brightness peaks can invent trees on dark asphalt or uniform terrains when the detector proposes nothing. The third is the colour bias of the sensors, since warm or cool illumination shifts change the Excess Green index~\cite{{woebbecke1995}} and therefore vegetation gating and health inference. The fourth is the lack of explicit uncertainty, because a hard argmax hides borderline cases, such as a sapling against a shrub or a mildly stressed canopy against a healthy one. The fifth is double counting in videos: adding per-frame detections of a moving UAV inflates totals proportionally to flight duration ({ran['mp4']['8.0']['raw_sum']:,} cumulative hits over 48 steps at 8.0~FPS for {ran['mp4']['8.0']['unique_tracks']} tracked trees), while a Kalman tracker without planar camera stabilization drops objects when panning at low CPU frame rates (1.6~FPS).

We propose a pipeline that addresses these five points and evaluate it with a scene-disjoint spatial cross-validation protocol, paired statistical significance tests, multi-parcel non-orchard false-positive benchmarking, five-fold component ablations, and multi-cadence video tracking checks. The rest of the paper is organised as follows. Section~II presents related work, Section~III the data, method and hyperparameters, Section~IV the results, Section~V discusses them with their limits, and Section~VI concludes.

\section{{Related Work}}
Several studies have addressed olive trees in aerial or satellite images. Alshammari and Shahin~\cite{{alshammari2022}} proposed deep learning models for olive tree recognition in the Jouf region of Saudi Arabia, and Demissie et al.~\cite{{demissie2025}} compared U-Net, YOLOv11m-seg and Mask R-CNN for crown and shadow segmentation in drone images in Italy towards biovolume estimation. For forest canopies, DeepForest~\cite{{weinstein2020}} offers a pretrained RGB crown detector, which we test qualitatively as an uncalibrated out-of-the-box reference. Single-stage YOLO detectors~\cite{{redmon2016,jocher2024}} and two-stage detectors such as Faster R-CNN~\cite{{ren2017}} are common choices; we compare fine-tuned YOLO11s variants against YOLOv8n across all five folds and benchmark Faster R-CNN on held-out Fold~5 in Section~IV.

Small objects remain challenging on wide mosaics. Slicing Aided Hyper Inference (SAHI)~\cite{{akyon2022}} partitions images into overlapping tiles at inference time. Our colour normalisation uses the Gray-World assumption~\cite{{buchsbaum1980}}, and spectral vigor uses Excess Green~\cite{{woebbecke1995}}. Publicly available OAM-TCD maps~\cite{{veitchmichaelis2024}} supply high-resolution crown labels and non-orchard negative examples.

Regarding validation, random splits of overlapping tiles cut from the same scene yield optimistic metrics due to spatial autocorrelation, so scene-level blocking is recommended~\cite{{roberts2017,valavi2019}}. Because modern neural classifiers are frequently poorly calibrated~\cite{{guo2017}}, we attach explicit epistemic flags instead of reporting only top-1 predictions. Finally, for moving cameras, BoT-SORT~\cite{{aharon2022}} couples camera-motion compensation with Kalman filtering; we compare it against explicit pyramidal Lucas--Kanade sparse flow~\cite{{lucas1981}} with RANSAC affine registration~\cite{{fischler1981}}. Table~\ref{{tab:rw}} summarises our positioning.

\begin{{table}}[t]
\caption{{Positioning with respect to related work.}}\label{{tab:rw}}
\centering\small
\begin{{tabular}}{{@{{}}p{{2.8cm}}p{{4.8cm}}@{{}}}}
\toprule
Work & Relation to this study \\
\midrule
Alshammari \& Shahin~\cite{{alshammari2022}} & Olive tree recognition, Jouf region \\
Demissie et al.~\cite{{demissie2025}} & Olive crown segmentation, drone, Italy \\
DeepForest~\cite{{weinstein2020}} & Off-the-shelf forest baseline (scale mismatch) \\
SAHI~\cite{{akyon2022}} & Tiling for small objects (ablated over 5 folds) \\
BoT-SORT~\cite{{aharon2022}} & Kalman tracker (compared across 4 FPS cadences) \\
\textbf{{This work}} & Satellite + UAV, 5-fold stats, flags, tracking \\
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Data and Method}}
\subsection{{Datasets, partition and availability}}
The benchmark gathers four data sources. The crown dataset comprises 140 scenes and 10,924 annotated crowns: 115 VHR UAV or aerial scenes (9,662 crowns) and 25 georeferenced Zoom-19 satellite tiles (1,262 crowns) spanning Haouz and Mediterranean groves~\cite{{hnida2024}}. From OAM-TCD~\cite{{veitchmichaelis2024}}, we include 2048$\times$2048 aerial tiles at 0.10~m/px with tree crown annotations and empty non-orchard tiles (bare soil, tarmac, structures). The field pathology corpus provides 3,447 leaf and branch images across healthy foliage, olive rust mite (\textit{{Aculus olearius}}) damage and peacock spot (\textit{{Venturia oleaginea}})~\cite{{argon2024}}, complemented by 4,604 unseen Gray-World normalised aerial crops (Folds~4--5) for cross-sensor consistency testing. Physiological stress bounds are calibrated against cultivar drought trials~\cite{{majikumna2026}}, OLEA-PRED Earth-observation data~\cite{{oleapred2024}} and ICAERUS UAV surveys~\cite{{icaerus2024}}.

Before tiling or augmentation, the 140 crown scenes are partitioned at the parent-scene level via stratified 5-fold cross-validation (\texttt{{seed=42}}), placing 23 UAV scenes and 5 Zoom-19 scenes (28 scenes) in each disjoint fold prior to 416$\times$416 SAHI tiling (stride 312~px, 25\% overlap). Reproducibility caveat: using a single split seed fixes the fold assignment, so reported inter-fold deviations capture spatial domain heterogeneity rather than multi-seed stochasticity. Code, evaluation scripts and training configurations are archived at \url{{https://github.com/moadms/OliveSmart-Project}}, while public datasets are accessible under DOIs \texttt{{10.17632/xym8rd2srf.3}}, \texttt{{10.17632/22j26tpk63.2}}, \texttt{{10.5281/zenodo.10920137}}, \texttt{{10.5281/zenodo.13121962}}, OpenAerialMap (\texttt{{restor/tcd}}) and Argon-Bilig on Hugging Face.

\subsection{{Stage 1: detection and dark-core peeling}}
We employ YOLO11s~\cite{{jocher2024}} (9.4M parameters, 21.4~GFLOPs). Wide Zoom-19 mosaics undergo dual-scale SAHI inference (256$\times$256 at stride 192~px, confidence 0.16; and 416$\times$416 at stride 312~px, confidence 0.18, IoU~0.45): Pass~1 retains compact individual crowns (9--44~px span) passing shape and Excess Green filters plus global NMS, and Pass~2 admits uncovered centenary crowns (44--64~px, confidence $\ge 0.20$) separated by at least 16.5~px from Pass~1 anchors. Missing Zoom-19 grey placeholder tiles fallback to bicubic-upsampled Zoom-18 parent quadrants.

Merged canopies are resolved by morphological dark-core recovery activated \textit{{only}} when the neural detector confirms an orchard ($\ge 2$ detections within 46--48~px). Pass~3A preserves separated distance-transform maxima, while Pass~3B iteratively peels dense contiguous clusters using parcel-adaptive thresholds: $g_{{\mathrm{{thr}}}}=\mathrm{{clip}}_{{[54,84]}}(p_{{90}}(\mathrm{{gray}})+16)$ and $e_{{\mathrm{{thr}}}}=\mathrm{{clip}}_{{[3,16]}}(0.48\,p_{{15}}(\mathrm{{ExG}}))$, enforcing minimum inter-tree spacing $\max(18.5,\min(20.5,0.74\,d_{{NN}}))$~px from nearest-neighbour spacing $d_{{NN}}$.

\subsection{{Stage 2: health classification and uncertainty}}
After Gray-World balancing on channels $R',G',B'$, spectral indices are computed as:
\begin{{equation}}
\mathrm{{ExG}}=2G'-R'-B',\quad \mathrm{{GCC}}=\frac{{G'}}{{R'+G'+B'}},
\end{{equation}}
\begin{{equation}}
\mathrm{{VARI}}=\frac{{G'-R'}}{{G'+R'-B'}}.
\end{{equation}}
Canopy crops resized to 128$\times$128 pixels are classified by YOLO11s-cls (5.4M parameters, 12.1~GFLOPs) into \textit{{sain}} (healthy), \textit{{stress}} and \textit{{suspect}}, combined with parcel Z-score spectral adjustment. Explicit Dual Uncertainty Quantification raises \texttt{{ARBRE\_INCERTAIN}} when detection confidence $< 0.32$, apex radius $< 3.3$~px, foliage area $< 58$~px$^2$ or apex ExG $< 3.2$; and raises \texttt{{SANTE\_INCERTAINE}} when probability margin $(p_{{(1)}}-p_{{(2)}}) < 0.22$ or $p_{{(1)}} < 0.60$.

\subsection{{Stage 3: tracking in UAV videos}}
On UAV videos, Gray-World balanced frames are processed by YOLO11s-Drone (\texttt{{imgsz}}=576, confidence~0.16), with a vegetation-gated YOLO11s-Satellite fallback ($p_{{80}}(\mathrm{{ExG}})\ge 2.5$ and $p_{{75}}(\mathrm{{GCC}})\ge 0.338$). Frame-to-frame motion is estimated via pyramidal Lucas--Kanade sparse optical flow (\texttt{{calcOpticalFlowPyrLK}}) and RANSAC affine partial-2D fitting (\texttt{{estimateAffinePartial2D}}), followed by Hungarian/greedy IoU and spatial matching. Each physical tree keeps one permanent sequential track identifier across camera pans, and per-track health probabilities are smoothed via exponential moving average ($\alpha=0.35$). All operational hyperparameters and their selection criteria are catalogued in Table~\ref{{tab:hparams}}.

\begin{{table*}}[t]
\caption{{Pipeline hyperparameters across Stage~1 (Detection), Stage~2 (Health/Uncertainty) and Stage~3 (Tracking).}}\label{{tab:hparams}}
\centering\small
\begin{{tabular}}{{@{{}}llp{{3.2cm}}p{{5.8cm}}@{{}}}}
\toprule
Stage & Parameter & Value / Rule & Selection Rationale \\
\midrule
Stage~1 (SAHI) & Tile sizes \& overlap & $416\times 416$ (s=312), $256\times 256$ (s=192) & Balances Zoom-19 small crowns ($\approx 16$~px) vs.\ CPU latency \\
Stage~1 (YOLO) & Conf. / NMS IoU & 0.18 / 0.45 (Pass~2: $\ge 0.20$) & Chosen on Folds~1--3 validation to maximize F1/AP50 \\
Stage~1 (Gate) & Orchard gate & $\ge 2$ YOLO hits within 46--48~px & Suppresses single noisy detections on bare tarmac/water \\
Stage~1 (Peel) & $g_{{\mathrm{{thr}}}}, e_{{\mathrm{{thr}}}}$; spacing & $\mathrm{{clip}}_{{[54,84]}}, \mathrm{{clip}}_{{[3,16]}}$; $\ge 18.5$--$20.5$~px & Parcel-adaptive $p_{{90}}(\mathrm{{gray}})$/$p_{{15}}(\mathrm{{ExG}})$ on Haouz groves \\
Stage~2 (Health) & Crop / GW balance & $128\times 128$~px, channel-mean eq. & Neutralizes UAV warm white-balance shift before ExG \\
Stage~2 (Flags) & \texttt{{ARBRE\_INCERTAIN}} & $c<0.32$ or $r<3.3$ or $A<58$ or $\mathrm{{ExG}}<3.2$ & Isolates borderline saplings/shrubs at tail of distribution \\
Stage~2 (Flags) & \texttt{{SANTE\_INCERTAINE}} & $(p_{{(1)}}-p_{{(2)}})<0.22$ or $p_{{(1)}}<0.60$ & Flags low-margin class overlap (\textit{{sain}} vs.\ \textit{{stress}}) \\
Stage~3 (Track) & Drone imgsz / conf & 576~px / 0.16; EMA $\alpha=0.35$ & Preserves UAV texture while dampening frame health flicker \\
Stage~3 (Flow) & RANSAC + assoc. & PyrLK + partial 2D affine & Handles large inter-frame pan jumps at 1.6--8.0~FPS \\
\bottomrule
\end{{tabular}}
\end{{table*}}

\subsection{{Evaluation protocol and metrics}}
Crown predictions are matched using greedy IoU $\ge 0.50$. Beyond Precision, Recall, F1, AP50 and scene-level counting MAE, we report 95\% Student-$t$ confidence intervals ($df=4$), paired two-sided $t$-tests and Wilcoxon signed-rank tests over matched scenes. Non-orchard suppression is quantified on 15 Zoom-19 ESRI tiles in FP/parcel and FP/ha. Multi-object tracking accuracy is measured both via duplicate suppression on real UAV footage across four frame rates (1.6, 3.0, 6.0, 8.0~FPS) and via MOTA, IDF1, ID switches (IDSW) and Count MAE on semi-synthetic panning sequences generated with known tree identities from three held-out Fold-5 UAV scenes.

\section{{Results}}
\subsection{{Stratified 5-fold spatial cross-validation}}
Table~\ref{{tab:cv}} and Fig.~\ref{{fig:cv}} summarise all five disjoint folds of YOLO11s-Detector (140 scenes, 10,924 crowns). Across folds, it achieves {ms(det_g, 'precision')}\% Precision, {ms(det_g, 'recall')}\% Recall, {ms(det_g, 'f1')}\% F1 (95\% CI: $\pm${det_g['f1_ci95']:.2f}\%), {ms(det_g, 'ap50')}\% AP50 (95\% CI: $\pm${det_g['ap50_ci95']:.2f}\%), and {pm_mae(det_g)} trees/scene MAE. Fold~5 exhibits lower F1 ({det['folds_global'][4]['f1']:.2f}\%) due to denser satellite canopies and heterogeneous orchard spacing.

\begin{{table}}[t]
\caption{{Stratified 5-fold spatial cross-validation (28 scenes/fold, IoU $\ge 0.50$). Best fold per column in bold.}}\label{{tab:cv}}
\centering\small
\setlength{{\tabcolsep}}{{2.8pt}}
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
Fold & GT & Prec. (\%) & Rec. (\%) & F1 (\%) & AP50 (\%) & MAE \\
\midrule
{cv_rows_str}
\midrule
Mean & 10,924 & {det_g['precision_mean']:.2f} & {det_g['recall_mean']:.2f} & {det_g['f1_mean']:.2f} & {det_g['ap50_mean']:.2f} & {det_g['mae_mean']:.2f} \\
Std. dev. & --- & {det_g['precision_std']:.2f} & {det_g['recall_std']:.2f} & {det_g['f1_std']:.2f} & {det_g['ap50_std']:.2f} & {det_g['mae_std']:.2f} \\
95\% CI & --- & $\pm${det_g['precision_ci95']:.2f} & $\pm${det_g['recall_ci95']:.2f} & $\pm${det_g['f1_ci95']:.2f} & $\pm${det_g['ap50_ci95']:.2f} & $\pm${det_g['mae_ci95']:.2f} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.95\textwidth]{{figures/fig_cv.pdf}}
\caption{{Spatial 5-fold cross-validation across 140 disjoint scenes (10,924 crowns): (a) per-fold Precision, Recall, F1 and AP50; (b) 5-fold Mean $\pm$ Std Dev with 95\% confidence intervals.}}\label{{fig:cv}}
\end{{figure*}}

\subsection{{Convergence and generalisation gap}}
Fig.~\ref{{fig:overfit}}(a) plots training and validation losses on a log scale over 30 epochs (box loss converging smoothly from 3.261 to 1.722 on train and 2.407 to 1.675 on validation; validation classification loss dropping from 3.018 to 0.887). Fig.~\ref{{fig:overfit}}(b) compares the train subset ($n=30$, {gap['train']['f1']:.2f}\% F1) and validation Fold~4 ($n=28$, {gap['val']['f1']:.2f}\% F1) against both the overall 5-fold mean ($n=140$, {det_g['f1_mean']:.2f}\% F1, gap $+{gap_5f:.2f}$~pp) and the hardest unseen Fold~5 ($n=28$, {gap['test']['f1']:.2f}\% F1, gap $+{gap_f5:.2f}$~pp), indicating limited overfitting across splits under a single split seed.

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.95\textwidth]{{figures/fig_overfit.pdf}}
\caption{{(a) Training and validation loss curves over 30 epochs (log scale). (b) Split generalisation audit comparing train, validation, 5-fold mean (+1.32~pp gap) and hardest Fold~5 (+3.95~pp gap).}}\label{{fig:overfit}}
\end{{figure*}}

\subsection{{Five-fold multi-architecture comparison and statistical tests}}
Table~\ref{{tab:arch}} and Fig.~\ref{{fig:models}} extend architecture benchmarking across all five disjoint spatial folds (Mean $\pm$ Std Dev and 95\% CIs). Across all 140 scenes, \textbf{{YOLO11s-Detector}} surpasses fine-tuned YOLOv8n in AP50 ({det_g['ap50_mean']:.2f}\% vs.\ {v8_g['ap50_mean']:.2f}\%) and significantly improves paired per-scene F1 (+{ptests['det_vs_yolov8n_all140_f1']['mean_diff']:.2f}~pp, $t={ptests['det_vs_yolov8n_all140_f1']['t_stat']:.2f}$, $p=0.0052$; Wilcoxon $p=1.4\times 10^{{-4}}$) while reducing counting MAE from {v8_g['mae_mean']:.2f} to {det_g['mae_mean']:.2f} ($p=2.0\times 10^{{-4}}$). On the 115 UAV scenes over five folds, domain-specific \textbf{{YOLO11s-Drone}} reaches \textbf{{{ms(drn_d, 'f1')}\% F1}} (95\% CI: $\pm${drn_d['f1_ci95']:.2f}\%; AP50 {drn_d['ap50_mean']:.2f}\%), outperforming both YOLO11s-Detector (+{ptests['drone_vs_det_uav115_f1']['mean_diff']:.2f}~pp, $p=5.3\times 10^{{-9}}$) and YOLOv8n (+{ptests['drone_vs_yolov8n_uav115_f1']['mean_diff']:.2f}~pp, $p=1.6\times 10^{{-12}}$). Conversely, on the 25 Zoom-19 scenes, \textbf{{YOLO11s-Satellite}} improves over the unified detector by +{ptests['sat_vs_det_sat25_f1']['mean_diff']:.2f}~pp per-scene F1 ($t={ptests['sat_vs_det_sat25_f1']['t_stat']:.2f}$, $p=7.1\times 10^{{-8}}$; {ms(sat_d, 'f1')}\% in-domain F1), whereas YOLO11s-Drone collapses on satellite imagery ({ms(drn['summary_sat'], 'f1')}\% F1). Faster R-CNN (ResNet-50, 41.5M, 180.2~GFLOPs) is included solely as a Fold-5 single-fold reference ({frcnn['f1']:.2f}\% F1, {frcnn['mae']:.2f} MAE) because its checkpoint weights were not retained locally. Finally, un-tuned out-of-the-box HSV/ExG heuristics and forest-pretrained DeepForest ($\approx 1\%$ recall in preliminary single-fold probing due to crown-scale mismatch and lack of olive orchard fine-tuning) were excluded from the 5-fold quantitative benchmark to avoid misrepresenting uncalibrated baselines.

\begin{{table*}}[t]
\caption{{Five-fold cross-validation comparison across fine-tuned architectures (140 scenes, 10,924 crowns; Mean $\pm$ Std Dev and $\pm$95\% CI). Best value per column in bold.}}\label{{tab:arch}}
\centering\small
\setlength{{\tabcolsep}}{{3.8pt}}
\begin{{tabular}}{{@{{}}lcccccccc@{{}}}}
\toprule
Model & Scope (5-Fold) & Params & GFLOPs & Prec. (\%) & Rec. (\%) & F1 (\%) [95\% CI] & AP50 (\%) & MAE \\
\midrule
Faster R-CNN\textsuperscript{{a}} & Fold 5 ref. (28 sc.) & 41.5M & 180.2 & 90.64 & 62.61 & 74.06 [---] & 69.80 & 24.78 \\
YOLOv8n fine-tuned & Cross-Dom. (140 sc.) & \textbf{{3.0M}} & \textbf{{8.1}} & 92.25 $\pm$ 1.67 & 77.89 $\pm$ 1.60 & 84.46 $\pm$ 1.36 [$\pm$1.89] & 83.41 $\pm$ 1.96 & 13.99 $\pm$ 2.26 \\
YOLO11s-Satellite & Cross-Dom. (140 sc.) & 9.4M & 21.4 & 70.06 $\pm$ 3.44 & 42.32 $\pm$ 5.81 & 52.52 $\pm$ 4.91 [$\pm$6.82] & 40.09 $\pm$ 5.92 & 39.68 $\pm$ 6.80 \\
YOLO11s-Detector & Unified (140 sc.) & 9.4M & 21.4 & 88.90 $\pm$ 1.96 & 81.02 $\pm$ 1.43 & 84.78 $\pm$ 1.52 [$\pm$2.11] & 85.23 $\pm$ 1.57 & 10.26 $\pm$ 1.50 \\
YOLO11s-Drone & Cross-Dom. (140 sc.) & 9.4M & 21.4 & 93.08 $\pm$ 1.44 & 79.57 $\pm$ 1.86 & 85.78 $\pm$ 1.22 [$\pm$1.70] & 82.68 $\pm$ 1.43 & 10.14 $\pm$ 1.34 \\
\midrule
YOLO11s-Satellite & In-Domain Z19 (25 sc.) & 9.4M & 21.4 & 68.38 $\pm$ 4.96 & 62.95 $\pm$ 4.25 & 65.34 $\pm$ 2.42 [$\pm$3.36] & 63.25 $\pm$ 1.84 & 6.36 $\pm$ 1.08 \\
YOLO11s-Drone & In-Domain UAV (115 sc.) & 9.4M & 21.4 & \textbf{{94.70 $\pm$ 0.42}} & \textbf{{90.44 $\pm$ 1.05}} & \textbf{{92.52 $\pm$ 0.75}} [$\pm$1.04] & \textbf{{93.01 $\pm$ 1.52}} & \textbf{{5.76 $\pm$ 1.44}} \\
\bottomrule
\multicolumn{{9}}{{@{{}}l@{{}}}}{{\footnotesize \textsuperscript{{a}}Single-fold held-out Fold-5 reference retained from initial training benchmark (weights not cached for Folds~1--4).}}
\end{{tabular}}
\end{{table*}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.95\textwidth]{{figures/fig_models.pdf}}
\caption{{Five-fold architecture comparison: (a) Mean $\pm$ Std Dev Precision, Recall and F1 across fine-tuned architectures; (b) F1 vs.\ compute trade-off including Faster R-CNN as a Fold-5 reference diamond.}}\label{{fig:models}}
\end{{figure*}}

\subsection{{Canopy health classification and cross-sensor consistency}}
On its held-out field pathology corpus split ($N=2,122$ curated ground-level leaf and branch crops), YOLO11s-cls reaches 89.96\% top-1 accuracy. Conversely, on $N=4,604$ unseen aerial and satellite crown crops (Folds~4--5) where agronomist canopy labels are unavailable, Fig.~\ref{{fig:health}} measures \textit{{cross-sensor proxy agreement}} against Gray-World biophysical rules (ExG/GCC). Applying Gray-World channel balancing increases proxy agreement by \textbf{{+21.50~pp}} over raw RGB crops ({hlth['gray_world']['accuracy']:.2f}\% vs.\ {hlth['raw_rgb']['accuracy']:.2f}\% overall agreement; {hlth['gray_world']['macro_f1']:.2f}\% vs.\ {hlth['raw_rgb']['macro_f1']:.2f}\% macro-F1), reaching {hlth['gray_world']['per_class']['Suspect']['f1']:.2f}\% F1 ({hlth['gray_world']['per_class']['Suspect']['recall']:.2f}\% recall) on severe stress/suspect canopies with only 5 of 1,402 suspect-proxy crowns assigned to healthy. Confusion between healthy and water-stress proxies (39.1\% row migration) motivates raising \texttt{{SANTE\_INCERTAINE}}.

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.95\textwidth]{{figures/fig_health.pdf}}
\caption{{Cross-sensor proxy agreement on $N=4,604$ unseen crown crops (Folds~4--5) relative to Gray-World ExG/GCC biophysical rules: (a) normalised matrix; (b) class precision, recall, F1 and +21.50~pp gain over raw RGB.}}\label{{fig:health}}
\end{{figure*}}

\subsection{{Multi-tile false-positive benchmark and five-fold component ablations}}
Table~\ref{{tab:abl}} compiles the 15-parcel Zoom-19 non-orchard benchmark and quantified 5-fold ablations:
\begin{{itemize}}
    \item \textbf{{15-Parcel Non-Orchard Suppression ({fp15['total_area_ha']:.2f}~ha):}} Unconstrained morphological recovery hallucinates {fp15['total_unconstrained_fp']:,} false trees ({fp15['unconstrained_fp_per_ha']:.2f}~FP/ha). Adding the three contrast gates cuts false positives to {fp15['total_gated_fp']} ({fp15['gated_fp_per_ha']:.2f}~FP/ha) with 9/15 zero-FP parcels: \textbf{{0/858}} across all 3 Airport Tarmac tiles ({tarmac['total_area_ha']:.2f}~ha, 0.00~FP/ha), \textbf{{0/441}} across all 3 Open Water tiles ({water['total_area_ha']:.2f}~ha, 0.00~FP/ha), \textbf{{11/82}} on Bare Soil/Desert ({bare['gated_fp_per_ha']:.2f}~FP/ha, 2/3 zero-FP), and \textbf{{11/553}} on Paved Concrete ({paved['gated_fp_per_ha']:.2f}~FP/ha). However, on 3 dense Urban Rooftops parcels ({urban['total_area_ha']:.2f}~ha), shaded building courtyards trigger $\ge 2$ raw YOLO11s-Satellite positives, unlocking Pass~3 and producing {urban['gated_fp']} false positives ({urban['gated_fp_per_ha']:.2f}~FP/ha).
    \item \textbf{{Five-Fold SAHI \& Zoom-19 Post-Processing Ablations:}} Over all 140 benchmark scenes (primarily compact 640~px tiles), no-SAHI global inference yields {ms(tiling['no_sahi']['summary'], 'f1')}\% F1 ({pm_mae(tiling['no_sahi']['summary'])} MAE), whereas Single-Scale SAHI (416$\times$416) cuts counting MAE by 29.9\% to {pm_mae(tiling['single_sahi']['summary'])} at {ms(tiling['single_sahi']['summary'], 'f1')}\% F1. Raw Dual-Scale SAHI (adding unconstrained 256$\times$256 tiles) drops F1 to {ms(tiling['dual_sahi']['summary'], 'f1')}\% because partial crowns clipped at small tile borders generate duplicates unless filtered by mosaic size/contrast gates. Across all 25 Zoom-19 scenes over 5 folds, Pass~1 alone yields {ms(satpp['pass1_tight']['summary'], 'f1')}\% F1 ({pm_mae(satpp['pass1_tight']['summary'])} MAE); adding Pass~2 centenary recovery boosts Recall from {satpp['pass1_tight']['summary']['recall_mean']:.2f}\% to {satpp['pass1_pass2_centenary']['summary']['recall_mean']:.2f}\% and lowers MAE by 38.5\% to \textbf{{{pm_mae(satpp['pass1_pass2_centenary']['summary'])}}}; and full 4-pass peeling raises Recall further to \textbf{{{satpp['full_4pass_peeling']['summary']['recall_mean']:.2f}\%}} (halving MAE on dense Fold~5 from 13.8 to 7.2) while lowering IoU precision on sparse tiles ({ms(satpp['full_4pass_peeling']['summary'], 'f1')}\% F1). Fig.~\ref{{fig:qual}}(a--c) illustrates dense Haouz~1 (118 crowns), Menara runway (0~FP) and warm-cast UAV correction (26 crowns).
\end{{itemize}}

\begin{{table*}}[t]
\caption{{Quantified non-orchard false-positive benchmark (15 real Zoom-19 parcels) and 5-fold component ablations.}}\label{{tab:abl}}
\centering\small
\setlength{{\tabcolsep}}{{3.8pt}}
\begin{{tabular}}{{@{{}}llccc@{{}}}}
\toprule
Experiment / Land Cover & Configuration & Unconstrained / Base & Gated / Variant & Key Quantitative Effect \\
\midrule
Tarmac / Runway (3 Z19, 4.27~ha) & 3-gate vs.\ unconstrained & 858 (201.1/ha) & \textbf{{0 (0.00/ha)}} & 3/3 zero-FP parcels \\
Open Water (3 Z19, 2.90~ha) & 3-gate vs.\ unconstrained & 441 (151.9/ha) & \textbf{{0 (0.00/ha)}} & 3/3 zero-FP parcels \\
Bare Soil / Desert (3 Z19, 2.98~ha) & 3-gate vs.\ unconstrained & 82 (27.5/ha) & 11 (3.69/ha) & 2/3 zero-FP (rock cliff shadow) \\
Paved Concrete (3 Z19, 3.17~ha) & 3-gate vs.\ unconstrained & 553 (174.5/ha) & 11 (3.47/ha) & 1/3 zero-FP; stadium track=10 \\
Urban Rooftops (3 Z19, 3.50~ha) & 3-gate vs.\ unconstrained & 370 (105.6/ha) & 399 (113.8/ha) & Failure mode: shadow YOLO triggers \\
\midrule
SAHI Tiling (140 scenes, 5-Fold) & No-SAHI / 416 / Dual & 86.65\% F1 (14.64 MAE) & 84.78\% (\textbf{{10.26 MAE}}) & Dual raw drops to 81.39\% without gates \\
Z19 Post-Proc. (25 Z19, 5-Fold) & Pass~1 / +Pass~2 / +Peel & 59.18\% Rec (8.72 MAE) & \textbf{{61.46\% (5.36 MAE)}} & +Peel: \textbf{{66.94\% Rec}} (60.44\% F1) \\
Health GW vs.\ Raw ($N=4,604$) & Gray-World / Raw RGB & 47.07\% Agree (45.6\% mF1) & \textbf{{68.57\% (68.5\% mF1)}} & +21.50~pp cross-sensor consistency \\
\bottomrule
\end{{tabular}}
\end{{table*}}

\subsection{{Multi-FPS video tracking and identity metrics (MOTA / IDF1)}}
Table~\ref{{tab:track}} compares standard BoT-SORT against RANSAC optical flow across four sampling cadences on the real UAV video (Fig.~\ref{{fig:qual}}(d)), alongside identity-annotated semi-synthetic panning tests generated from three unseen Fold-5 UAV scenes (\texttt{{drone\_0002}}, \texttt{{drone\_0025}}, \texttt{{drone\_0078}}). On the real flyover across 1.6--8.0~FPS, BoT-SORT consistently under-counts active crowns (mean 8.3--10.1 vs.\ 38.0--40.5/frame, 24--37 tracks) due to missed track confirmations on slow CPU sampling, whereas RANSAC reduces 1,944 raw hits at 8.0~FPS to 137 unique trees (\textbf{{93.0\%}} duplicate suppression). On smooth semi-synthetic panning (20 frames, $\approx 12$~px/step), both trackers achieve 93.3\% IDF1 with zero identity switches, while RANSAC reduces Count MAE nearly three-fold (2.67 vs.\ 7.67). Under severe low-FPS large-stride panning (7 frames, $\approx 38$~px/step), RANSAC raises MOTA from 34.01\% to \textbf{{44.32\% (+10.31~pp)}}, doubles IDF1 from 29.69\% to \textbf{{50.02\% (+20.33~pp)}}, and cuts Count MAE from 25.00 to \textbf{{7.33}} trees.

\begin{{table*}}[t]
\caption{{Multi-cadence UAV video tracking and semi-synthetic panning ground-truth identity metrics (BoT-SORT vs.\ RANSAC Flow).}}\label{{tab:track}}
\centering\small
\setlength{{\tabcolsep}}{{3.8pt}}
\begin{{tabular}}{{@{{}}llcccccc@{{}}}}
\toprule
Benchmark Subset & Cadence / Stride & Tracker & Mean/Frame & Unique (or Raw) & MOTA (\%) & IDF1 (\%) & Count MAE / Dup Red. \\
\midrule
Real UAV MP4 & 1.6 FPS (10 steps) & BoT-SORT / RANSAC & 8.3 / 39.1 & 24 / 95 (391 raw) & --- & --- & 71.1\% / \textbf{{75.7\%}} dup red. \\
Real UAV MP4 & 3.0 FPS (18 steps) & BoT-SORT / RANSAC & 9.1 / 38.0 & 29 / 104 (684 raw) & --- & --- & 82.2\% / \textbf{{84.8\%}} dup red. \\
Real UAV MP4 & 6.0 FPS (36 steps) & BoT-SORT / RANSAC & 10.1 / 39.1 & 34 / 125 (1,409 raw) & --- & --- & 90.6\% / \textbf{{91.1\%}} dup red. \\
Real UAV MP4 & 8.0 FPS (48 steps) & BoT-SORT / RANSAC & 9.1 / 40.5 & 37 / 137 (1,944 raw) & --- & --- & 91.5\% / \textbf{{93.0\%}} dup red. \\
\midrule
Panning GT (3 UAV) & Smooth (20 fr.) & BoT-SORT / RANSAC & --- & 0 / 0 IDSW & \textbf{{86.78}} / 86.00 & 93.31 / \textbf{{93.38}} & 7.67 / \textbf{{2.67}} MAE \\
Panning GT (3 UAV) & Large Stride (7 fr.) & BoT-SORT / RANSAC & --- & 232 / \textbf{{218}} IDSW & 34.01 / \textbf{{44.32}} & 29.69 / \textbf{{50.02}} & 25.00 / \textbf{{7.33}} MAE \\
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{figure*}}[t]
\centering
\includegraphics[width=0.95\textwidth]{{figures/fig_qual.png}}
\caption{{Qualitative detections and video tracking: (a) Zoom-19 Haouz~1 orchard with 118 apex-snapped crowns; (b) Zoom-19 Menara runway with 0 false positives; (c) warm-cast UAV orthophoto with 26 crowns and ``?'' uncertainty tags; (d) full-width optical-flow tracking progression across Frames~3, 66 and 132.}}\label{{fig:qual}}
\end{{figure*}}

\section{{Discussion}}
Five-fold cross-validation confirms that compact single-stage models deliver strong accuracy when routed to their native resolution: YOLO11s-Detector achieves 84.78\% F1 across 140 mixed-sensor scenes, YOLO11s-Drone reaches 92.52\% F1 on UAV tiles, and YOLO11s-Satellite raises in-domain Zoom-19 F1 from 56.83\% to 65.34\%. Statistical tests confirm significant gains over YOLOv8n and cross-domain baselines.

Several important limitations qualify these results. First, all folds rely on a single split seed (\texttt{{seed=42}}), and Faster R-CNN was evaluated only on Fold~5 without retraining across Folds~1--4. Second, while the 3-gate filter eliminates every false positive across airport runways and open reservoirs (6/6 zero-FP parcels) and strongly reduces bare-soil/concrete errors, it fails on dense urban rooftops (113.8~FP/ha) because rectangular rooftop courtyard shadows elicit multiple raw YOLO11s-Satellite detections that satisfy the $\ge 2$-detection orchard gate; an urban land-cover mask or building filter is needed before arbitrary unconstrained mapping. Third, the 68.57\% canopy health score measures cross-sensor consistency against heuristic Gray-World ExG/GCC rules rather than ground-truth agronomy, whereas 89.96\% comes from close-range field leaves; orchard-scale leaf-to-canopy ground truthing remains necessary. Fourth, MOTA and IDF1 tracking metrics were obtained on semi-synthetic panning sequences generated from static UAV tiles rather than field-annotated multi-video trajectories, which we target for future field campaigns alongside thermal/red-edge sensing.

\section{{Conclusion}}
We presented a multi-scale olive orchard pipeline combining YOLO11s detection, gated dark-core recovery, Gray-World YOLO11s-cls health classification with explicit Dual Uncertainty flags, and RANSAC optical-flow video tracking. Under scene-disjoint 5-fold cross-validation (140 scenes, 10,924 crowns), the unified detector achieves 84.78 $\pm$ 1.52\% F1, while domain-tuned UAV and satellite branches reach 92.52\% and 65.34\% in-domain F1 respectively, with statistically validated margins ($p < 0.01$). Expanded 15-parcel non-orchard audits, 5-fold component ablations, 4-cadence video tracking and semi-synthetic panning identity benchmarks highlight both operational gains on rural groves and concrete boundaries (urban rooftop false triggers, heuristic health proxies) guiding future multi-seed and field-annotated validation.

\balance
\begin{{thebibliography}}{{00}}
\bibitem{{woebbecke1995}} D. M. Woebbecke, G. E. Meyer, K. Von Bargen, and D. A. Mortensen, ``Color indices for weed identification under various soil, residue, and lighting conditions,'' \textit{{Trans. ASAE}}, vol. 38, no. 1, pp. 259--269, 1995, doi:10.13031/2013.27838.
\bibitem{{alshammari2022}} H. H. Alshammari and O. R. Shahin, ``An efficient deep learning mechanism for the recognition of olive trees in Jouf region,'' \textit{{Comput. Intell. Neurosci.}}, vol. 2022, Art. no. 9249530, 2022, doi:10.1155/2022/9249530.
\bibitem{{demissie2025}} W. A. Demissie, S. Roccella, R. Rossetto, A. Minnocci, A. Vannini, and L. Sebastiani, ``Comparative analysis of deep learning models for olive tree crown and shadow segmentation towards biovolume estimation,'' arXiv:2510.26573, 2025.
\bibitem{{weinstein2020}} B. G. Weinstein, S. Marconi, M. Aubry-Kientz, G. Vincent, H. Senyondo, and E. P. White, ``DeepForest: a Python package for RGB deep learning tree crown delineation,'' \textit{{Methods Ecol. Evol.}}, vol. 11, no. 12, pp. 1743--1751, Dec. 2020, doi:10.1111/2041-210X.13472.
\bibitem{{redmon2016}} J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, ``You only look once: unified, real-time object detection,'' in \textit{{Proc. IEEE CVPR}}, 2016, pp. 779--788, doi:10.1109/CVPR.2016.91.
\bibitem{{jocher2024}} G. Jocher, J. Qiu, and A. Chaurasia, ``Ultralytics YOLO11,'' GitHub, 2024. [Online]. Available: \url{{https://github.com/ultralytics/ultralytics}}
\bibitem{{ren2017}} S. Ren, K. He, R. Girshick, and J. Sun, ``Faster R-CNN: towards real-time object detection with region proposal networks,'' \textit{{IEEE Trans. Pattern Anal. Mach. Intell.}}, vol. 39, no. 6, pp. 1137--1149, Jun. 2017, doi:10.1109/TPAMI.2016.2577031.
\bibitem{{akyon2022}} F. C. Akyon, S. O. Altinuc, and A. Temizel, ``Slicing aided hyper inference and fine-tuning for small object detection,'' in \textit{{Proc. IEEE ICIP}}, 2022, pp. 966--970, doi:10.1109/ICIP46576.2022.9897990.
\bibitem{{buchsbaum1980}} G. Buchsbaum, ``A spatial processor model for object colour perception,'' \textit{{J. Franklin Inst.}}, vol. 310, no. 1, pp. 1--26, Jul. 1980.
\bibitem{{veitchmichaelis2024}} J. Veitch-Michaelis, A. Cottam, D. Schweizer, E. N. Broadbent, D. Dao, C. Zhang, A. Almeyda Zambrano, and S. Max, ``OAM-TCD: a globally diverse dataset of high-resolution tree cover maps,'' in \textit{{Adv. Neural Inf. Process. Syst. (NeurIPS)}}, vol. 37, Datasets and Benchmarks Track, pp. 49749--49767, 2024.
\bibitem{{roberts2017}} D. R. Roberts et al., ``Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure,'' \textit{{Ecography}}, vol. 40, no. 8, pp. 913--929, Aug. 2017, doi:10.1111/ecog.02881.
\bibitem{{valavi2019}} R. Valavi, J. Elith, J. J. Lahoz-Monfort, and G. Guillera-Arroita, ``blockCV: an R package for generating spatially or environmentally separated folds for k-fold cross-validation of species distribution models,'' \textit{{Methods Ecol. Evol.}}, vol. 10, no. 2, pp. 225--232, Feb. 2019, doi:10.1111/2041-210X.13107.
\bibitem{{guo2017}} C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, ``On calibration of modern neural networks,'' in \textit{{Proc. ICML}}, PMLR vol. 70, 2017, pp. 1321--1330.
\bibitem{{aharon2022}} N. Aharon, R. Orfaig, and B.-Z. Bobrovsky, ``BoT-SORT: robust associations multi-pedestrian tracking,'' arXiv:2206.14651, 2022.
\bibitem{{lucas1981}} B. D. Lucas and T. Kanade, ``An iterative image registration technique with an application to stereo vision,'' in \textit{{Proc. 7th Int. Joint Conf. Artif. Intell. (IJCAI)}}, vol. 2, 1981, pp. 674--679.
\bibitem{{fischler1981}} M. A. Fischler and R. C. Bolles, ``Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography,'' \textit{{Commun. ACM}}, vol. 24, no. 6, pp. 381--395, Jun. 1981, doi:10.1145/358669.358692.
\bibitem{{hnida2024}} Y. Hnida, M. A. Mahraz, A. Achebour, A. Yahyaouy, J. Riffi, and H. Tairi, ``OliveTreeCrownsDb: a high-resolution UAV dataset for detection and segmentation in agricultural computer vision,'' Mendeley Data, v3, 2024, doi:10.17632/xym8rd2srf.3.
\bibitem{{argon2024}} M. E. Duyar and A. B. Girgin, ``Argon-Bilig: olive leaf and canopy pathology image dataset,'' Hugging Face Hub (\url{{https://huggingface.co/datasets/JoQert/argon-bilig-olive-dataset}}), CC BY-NC 4.0, 2024.
\bibitem{{majikumna2026}} K. U. Majikumna and M. Zineddine, ``Olive tree varieties responses to different level of drought stress,'' Mendeley Data, v2, 2026, doi:10.17632/22j26tpk63.2.
\bibitem{{oleapred2024}} Y. Bouslihim, A. Bouasria, R. Aicha, A. Salem, D. L\'oczy, and Z. Orban, ``Data and script for: olive trees health and yield prediction through EO data and machine learning (OLEA-PRED),'' EO AFRICA R\&D Facility, Zenodo, 2024, doi:10.5281/zenodo.10920137.
\bibitem{{icaerus2024}} Taal S.r.l. (ICAERUS EU Project), ``Tree detected: olive tree detection UAV dataset,'' Zenodo, Jul. 2024, doi:10.5281/zenodo.13121962.
\end{{thebibliography}}
\end{{document}}
"""
    return tex


def build_html(d: dict) -> str:
    m5 = d["models_5fold"]
    det = m5["yolo11s_det"]
    v8 = m5["yolov8n"]
    sat = m5["yolo11s_sat"]
    drn = m5["yolo11s_drone"]
    frcnn = d["v3_reference"]["faster_rcnn_fold5"]
    gap = d["v3_reference"]["generalization_gap"]
    ptests = d["paired_stat_tests"]
    tiling = d["ablation_tiling_5fold"]
    satpp = d["ablation_sat_postproc"]
    hlth = d["ablation_health_gw"]
    fp15 = d["non_orchard_fp_15"]
    ran = d["tracking_ransac"]

    det_g = det["summary_global"]
    v8_g = v8["summary_global"]
    sat_g = sat["summary_global"]
    sat_d = sat["summary_sat"]
    drn_g = drn["summary_global"]
    drn_d = drn["summary_drone"]

    gap_5f = gap["train"]["f1"] - det_g["f1_mean"]
    gap_f5 = gap["train"]["f1"] - gap["test"]["f1"]

    by_cat = fp15["by_category"]
    tarmac = by_cat["Tarmac / Runway"]
    water = by_cat["Open Water / Reservoir"]
    bare = by_cat["Bare Soil / Desert"]
    paved = by_cat["Paved Concrete / Industrial"]
    urban = by_cat["Urban Rooftops"]

    b64_cv = img_b64("fig_cv.png")
    b64_ov = img_b64("fig_overfit.png")
    b64_md = img_b64("fig_models.png")
    b64_hl = img_b64("fig_health.png")
    b64_ql = img_b64("fig_qual.png")

    cv_rows = []
    for f in det["folds_global"]:
        b_p = f"<b>{f['precision']:.2f}</b>" if f["fold"] == 1 else f"{f['precision']:.2f}"
        b_r = f"<b>{f['recall']:.2f}</b>" if f["fold"] == 3 else f"{f['recall']:.2f}"
        b_f = f"<b>{f['f1']:.2f}</b>" if f["fold"] == 4 else f"{f['f1']:.2f}"
        b_a = f"<b>{f['ap50']:.2f}</b>" if f["fold"] == 1 else f"{f['ap50']:.2f}"
        cv_rows.append(
            f"<tr><td>{f['fold']}</td><td>{f['total_gt']:,}</td><td>{b_p}</td><td>{b_r}</td><td>{b_f}</td><td>{b_a}</td><td>{f['mae']:.2f}</td></tr>"
        )
    cv_rows_html = "\n".join(cv_rows)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  @page {{
    size: letter;
    margin: 0.72in 0.62in 0.80in 0.62in;
  }}
  * {{
    box-sizing: border-box;
  }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.4pt;
    line-height: 1.24;
    color: #000000;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 11px;
  }}
  h1.title {{
    font-size: 16.5pt;
    font-weight: normal;
    line-height: 1.18;
    margin: 0 0 10px 0;
    color: #000000;
  }}
  .authors-grid {{
    display: table;
    width: 100%;
    table-layout: fixed;
    margin-bottom: 10px;
    font-size: 8.4pt;
    line-height: 1.22;
  }}
  .author-cell {{
    display: table-cell;
    vertical-align: top;
    padding: 0 4px;
    text-align: center;
  }}
  .author-name {{
    font-size: 9.2pt;
    font-weight: normal;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 0.22in;
    text-align: justify;
  }}
  p {{
    margin: 0 0 5px 0;
    text-indent: 1em;
  }}
  p.no-indent {{
    text-indent: 0;
  }}
  .abstract-p {{
    font-size: 8.6pt;
    line-height: 1.22;
    text-indent: 0;
    margin-bottom: 6px;
  }}
  .keywords-p {{
    font-size: 8.6pt;
    line-height: 1.22;
    text-indent: 0;
    margin-bottom: 8px;
  }}
  h2 {{
    font-size: 9.6pt;
    font-weight: normal;
    text-transform: uppercase;
    text-align: center;
    letter-spacing: 0.3px;
    margin: 10px 0 5px 0;
    break-after: avoid;
  }}
  h3 {{
    font-size: 9.2pt;
    font-weight: normal;
    font-style: italic;
    margin: 7px 0 4px 0;
    break-after: avoid;
  }}
  .span-all {{
    column-span: all;
    margin: 8px 0 8px 0;
    break-inside: avoid;
  }}
  .in-col-block {{
    margin: 7px 0 7px 0;
    break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.8pt;
    line-height: 1.18;
    color: #000000;
  }}
  caption {{
    caption-side: top;
    text-align: center;
    font-size: 7.8pt;
    text-transform: uppercase;
    margin-bottom: 4px;
    color: #000000;
  }}
  thead th {{
    border-top: 1.2pt solid #000000;
    border-bottom: 0.7pt solid #000000;
    padding: 3px 3px;
    text-align: center;
    font-weight: bold;
  }}
  thead th:first-child, tbody td:first-child {{
    text-align: left;
  }}
  tbody td {{
    padding: 2.3px 3px;
    text-align: center;
  }}
  tbody tr.mid-sep td {{
    border-top: 0.6pt solid #000000;
  }}
  tbody tr:last-child td {{
    border-bottom: 1.2pt solid #000000;
  }}
  .table-note {{
    font-size: 7.4pt;
    margin-top: 2px;
    text-align: left;
    color: #000000;
  }}
  .fig-box {{
    text-align: center;
    margin: 6px 0;
  }}
  .fig-box img {{
    max-width: 96%;
    height: auto;
    display: block;
    margin: 0 auto 3px auto;
  }}
  .fig-cap {{
    font-size: 7.8pt;
    line-height: 1.20;
    text-align: justify;
    margin: 0 auto;
    width: 96%;
    color: #000000;
  }}
  .eq {{
    text-align: center;
    font-style: italic;
    margin: 5px 0;
    font-size: 9.0pt;
  }}
  ul.compact {{
    margin: 3px 0 6px 0;
    padding-left: 14px;
  }}
  ul.compact li {{
    margin-bottom: 3.5px;
  }}
  code, tt {{
    font-family: "Courier New", Courier, monospace;
    font-size: 8.3pt;
  }}
  ol.refs {{
    margin: 3px 0;
    padding-left: 16px;
    font-size: 7.5pt;
    line-height: 1.18;
  }}
  ol.refs li {{
    margin-bottom: 2.5px;
  }}
</style>
</head>
<body>

<div class="title-block">
  <h1 class="title">Olive Tree Inventory and Canopy Health Assessment from Satellite and UAV Imagery: Spatial Cross-Validation, Dual Uncertainty Flags and Optical-Flow Tracking</h1>
  <div class="authors-grid">
    <div class="author-cell">
      <div class="author-name">1<sup>st</sup> Moad Moussaoui</div>
      <i>ERIS Team, Dept. of Computer Science</i><br>
      <i>EMSI &amp; Cadi Ayyad University</i><br>
      Marrakech, Morocco<br>
      moussaoui9881@gmail.com
    </div>
    <div class="author-cell">
      <div class="author-name">2<sup>nd</sup> Noussaire Benassou</div>
      <i>ERIS Team, Dept. of Computer Science</i><br>
      <i>EMSI &amp; Cadi Ayyad University</i><br>
      Marrakech, Morocco<br>
      [email to be completed]
    </div>
    <div class="author-cell">
      <div class="author-name">3<sup>rd</sup> Ibrahim Aboud</div>
      <i>ERIS Team, Dept. of Computer Science</i><br>
      <i>EMSI &amp; Cadi Ayyad University</i><br>
      Marrakech, Morocco<br>
      [email to be completed]
    </div>
    <div class="author-cell">
      <div class="author-name">4<sup>th</sup> Mohamed Lachgar</div>
      <i>ERIS Team, Dept. of Computer Science</i><br>
      <i>EMSI &amp; Cadi Ayyad University</i><br>
      Marrakech, Morocco<br>
      m.lachgar@emsi.ma
    </div>
  </div>
</div>

<div class="two-col">

  <p class="abstract-p"><i><b>Abstract</b></i><b>&mdash;Counting olive trees and checking the health of their canopy from aerial images is difficult, because crowns are tiny on satellite tiles, detectors can invent trees on asphalt or bare soil, camera white-balance shifts distort colour vegetation indices, and moving videos produce double counts. We present a two-stage pipeline: a YOLO11s crown detector with scale-aware SAHI tiling and a dark-core recovery step active only after neural orchard confirmation, followed by a YOLO11s-cls classifier operating on Gray-World balanced crops. Two flags, <code>ARBRE_INCERTAIN</code> and <code>SANTE_INCERTAINE</code>, mark uncertain tree presence and uncertain health, and a RANSAC optical-flow tracker counts each tree once in UAV videos. Evaluated across all five disjoint spatial folds (140 scenes, 10,924 annotated crowns; single split seed 42), the unified detector reaches {det_g['f1_mean']:.2f} &plusmn; {det_g['f1_std']:.2f}% F1 (95% CI: &plusmn;{det_g['f1_ci95']:.2f}%) and {det_g['ap50_mean']:.2f} &plusmn; {det_g['ap50_std']:.2f}% AP50, significantly outperforming fine-tuned YOLOv8n across all 140 scenes (paired <i>t</i> = {ptests['det_vs_yolov8n_all140_f1']['t_stat']:.2f}, <i>p</i> = 0.0052; Wilcoxon <i>p</i> = 1.4&times;10<sup>&minus;4</sup>). On in-domain subsets over five folds, YOLO11s-Drone achieves {drn_d['f1_mean']:.2f} &plusmn; {drn_d['f1_std']:.2f}% F1 on 115 UAV scenes and YOLO11s-Satellite reaches {sat_d['f1_mean']:.2f} &plusmn; {sat_d['f1_std']:.2f}% F1 on 25 Zoom-19 scenes. Across 15 georeferenced non-orchard Zoom-19 parcels ({fp15['total_area_ha']:.2f} ha), contrast gating cuts unconstrained false positives from {fp15['total_unconstrained_fp']:,} to {fp15['total_gated_fp']} (0.00 FP/ha across tarmac and water controls; {fp15['zero_fp_parcels']}/15 zero-FP parcels, with residual urban rooftop errors). Across a 48-step UAV video at 8.0 FPS, RANSAC tracking lowers duplicate detections by {ran['mp4']['8.0']['dup_reduction_pct']:.1f}% ({ran['mp4']['8.0']['raw_sum']:,} &rarr; {ran['mp4']['8.0']['unique_tracks']} unique tracks), and improves low-FPS semi-synthetic panning MOTA/IDF1 over BoT-SORT by +10.31/+20.33 pp.</b></p>

  <p class="keywords-p"><i><b>Index Terms</b></i><b>&mdash;olive tree detection, YOLO11, SAHI, spatial cross-validation, uncertainty, optical flow, canopy health</b></p>

  <h2>I. Introduction</h2>
  <p class="no-indent">In semi-arid regions such as the Haouz plain and the Sa&iuml;ss basin, olive orchards are large, and an inventory of the trees is expensive to do on the ground. A tree-level map, with an early indication of water stress or disease, would help farmers and technicians, but producing it automatically from remote sensing is not simple. We identify five difficulties in the operational images we work with.</p>
  <p>The first one is the difference of resolution. On a Zoom-19 satellite tile (0.25 m/px), an olive crown covers only 12 to 24 pixels, while on a UAV orthophoto (0.05 to 0.10 m/px) it covers 60 to 110 pixels with visible foliage texture. The second is the presence of false positives outside orchards: a recovery step based on brightness peaks can invent trees on dark asphalt or uniform terrains when the detector proposes nothing. The third is the colour bias of the sensors, since warm or cool illumination shifts change the Excess Green index [1] and therefore vegetation gating and health inference. The fourth is the lack of explicit uncertainty, because a hard argmax hides borderline cases, such as a sapling against a shrub or a mildly stressed canopy against a healthy one. The fifth is double counting in videos: adding per-frame detections of a moving UAV inflates totals proportionally to flight duration ({ran['mp4']['8.0']['raw_sum']:,} cumulative hits over 48 steps at 8.0 FPS for {ran['mp4']['8.0']['unique_tracks']} tracked trees), while a Kalman tracker without planar camera stabilization drops objects when panning at low CPU frame rates (1.6 FPS).</p>
  <p>We propose a pipeline that addresses these five points and evaluate it with a scene-disjoint spatial cross-validation protocol, paired statistical significance tests, multi-parcel non-orchard false-positive benchmarking, five-fold component ablations, and multi-cadence video tracking checks. The rest of the paper is organised as follows. Section II presents related work, Section III the data, method and hyperparameters, Section IV the results, Section V discusses them with their limits, and Section VI concludes.</p>

  <h2>II. Related Work</h2>
  <p class="no-indent">Several studies have addressed olive trees in aerial or satellite images. Alshammari and Shahin [2] proposed deep learning models for olive tree recognition in the Jouf region of Saudi Arabia, and Demissie et al. [3] compared U-Net, YOLOv11m-seg and Mask R-CNN for crown and shadow segmentation in drone images in Italy towards biovolume estimation. For forest canopies, DeepForest [4] offers a pretrained RGB crown detector, which we test qualitatively as an uncalibrated out-of-the-box reference. Single-stage YOLO detectors [5], [6] and two-stage detectors such as Faster R-CNN [7] are common choices; we compare fine-tuned YOLO11s variants against YOLOv8n across all five folds and benchmark Faster R-CNN on held-out Fold 5 in Section IV.</p>
  <p>Small objects remain challenging on wide mosaics. Slicing Aided Hyper Inference (SAHI) [8] partitions images into overlapping tiles at inference time. Our colour normalisation uses the Gray-World assumption [9], and spectral vigor uses Excess Green [1]. Publicly available OAM-TCD maps [10] supply high-resolution crown labels and non-orchard negative examples.</p>
  <p>Regarding validation, random splits of overlapping tiles cut from the same scene yield optimistic metrics due to spatial autocorrelation, so scene-level blocking is recommended [11], [12]. Because modern neural classifiers are frequently poorly calibrated [13], we attach explicit epistemic flags instead of reporting only top-1 predictions. Finally, for moving cameras, BoT-SORT [14] couples camera-motion compensation with Kalman filtering; we compare it against explicit pyramidal Lucas&ndash;Kanade sparse flow [15] with RANSAC affine registration [16]. Table I summarises our positioning.</p>

  <div class="in-col-block">
    <table>
      <caption>Table I. Positioning with respect to related work.</caption>
      <thead><tr><th>Work</th><th>Relation to this study</th></tr></thead>
      <tbody>
        <tr><td>Alshammari &amp; Shahin [2]</td><td>Olive tree recognition, Jouf region</td></tr>
        <tr><td>Demissie et al. [3]</td><td>Olive crown segmentation, drone, Italy</td></tr>
        <tr><td>DeepForest [4]</td><td>Off-the-shelf forest baseline (scale mismatch)</td></tr>
        <tr><td>SAHI [8]</td><td>Tiling for small objects (ablated over 5 folds)</td></tr>
        <tr><td>BoT-SORT [14]</td><td>Kalman tracker (compared across 4 FPS cadences)</td></tr>
        <tr><td><b>This work</b></td><td>Satellite + UAV, 5-fold stats, flags, tracking</td></tr>
      </tbody>
    </table>
  </div>

  <h2>III. Data and Method</h2>
  <h3>A. Datasets, partition and availability</h3>
  <p class="no-indent">The benchmark gathers four data sources. The crown dataset comprises 140 scenes and 10,924 annotated crowns: 115 VHR UAV or aerial scenes (9,662 crowns) and 25 georeferenced Zoom-19 satellite tiles (1,262 crowns) spanning Haouz and Mediterranean groves [17]. From OAM-TCD [10], we include 2048&times;2048 aerial tiles at 0.10 m/px with tree crown annotations and empty non-orchard tiles (bare soil, tarmac, structures). The field pathology corpus provides 3,447 leaf and branch images across healthy foliage, olive rust mite (<i>Aculus olearius</i>) damage and peacock spot (<i>Venturia oleaginea</i>) [18], complemented by 4,604 unseen Gray-World normalised aerial crops (Folds 4&ndash;5) for cross-sensor consistency testing. Physiological stress bounds are calibrated against cultivar drought trials [19], OLEA-PRED Earth-observation data [20] and ICAERUS UAV surveys [21].</p>
  <p>Before tiling or augmentation, the 140 crown scenes are partitioned at the parent-scene level via stratified 5-fold cross-validation (<code>seed=42</code>), placing 23 UAV scenes and 5 Zoom-19 scenes (28 scenes) in each disjoint fold prior to 416&times;416 SAHI tiling (stride 312 px, 25% overlap). Reproducibility caveat: using a single split seed fixes the fold assignment, so reported inter-fold deviations capture spatial domain heterogeneity rather than multi-seed stochasticity. Code, evaluation scripts and training configurations are archived at https://github.com/moadms/OliveSmart-Project, while public datasets are accessible under DOIs <code>10.17632/xym8rd2srf.3</code>, <code>10.17632/22j26tpk63.2</code>, <code>10.5281/zenodo.10920137</code>, <code>10.5281/zenodo.13121962</code>, OpenAerialMap (<code>restor/tcd</code>) and Argon-Bilig on Hugging Face.</p>

  <h3>B. Stage 1: detection and dark-core peeling</h3>
  <p class="no-indent">We employ YOLO11s [6] (9.4M parameters, 21.4 GFLOPs). Wide Zoom-19 mosaics undergo dual-scale SAHI inference (256&times;256 at stride 192 px, confidence 0.16; and 416&times;416 at stride 312 px, confidence 0.18, IoU 0.45): Pass 1 retains compact individual crowns (9&ndash;44 px span) passing shape and Excess Green filters plus global NMS, and Pass 2 admits uncovered centenary crowns (44&ndash;64 px, confidence &ge; 0.20) separated by at least 16.5 px from Pass 1 anchors. Missing Zoom-19 grey placeholder tiles fallback to bicubic-upsampled Zoom-18 parent quadrants.</p>
  <p>Merged canopies are resolved by morphological dark-core recovery activated <i>only</i> when the neural detector confirms an orchard (&ge; 2 detections within 46&ndash;48 px). Pass 3A preserves separated distance-transform maxima, while Pass 3B iteratively peels dense contiguous clusters using parcel-adaptive thresholds: <i>g</i><sub>thr</sub> = clip<sub>[54,84]</sub>(<i>p</i><sub>90</sub>(gray) + 16) and <i>e</i><sub>thr</sub> = clip<sub>[3,16]</sub>(0.48 &middot; <i>p</i><sub>15</sub>(ExG)), enforcing minimum inter-tree spacing max(18.5, min(20.5, 0.74 &middot; <i>d</i><sub>NN</sub>)) px from nearest-neighbour spacing <i>d</i><sub>NN</sub>.</p>

  <h3>C. Stage 2: health classification and uncertainty</h3>
  <p class="no-indent">After Gray-World balancing on channels <i>R'</i>, <i>G'</i>, <i>B'</i>, spectral indices are computed as:</p>
  <div class="eq">ExG = 2G&prime; &minus; R&prime; &minus; B&prime;, &nbsp;&nbsp; GCC = G&prime; / (R&prime; + G&prime; + B&prime;) &nbsp;&nbsp; (1)</div>
  <div class="eq">VARI = (G&prime; &minus; R&prime;) / (G&prime; + R&prime; &minus; B&prime;). &nbsp;&nbsp; (2)</div>
  <p class="no-indent">Canopy crops resized to 128&times;128 pixels are classified by YOLO11s-cls (5.4M parameters, 12.1 GFLOPs) into <i>sain</i> (healthy), <i>stress</i> and <i>suspect</i>, combined with parcel Z-score spectral adjustment. Explicit Dual Uncertainty Quantification raises <code>ARBRE_INCERTAIN</code> when detection confidence &lt; 0.32, apex radius &lt; 3.3 px, foliage area &lt; 58 px&sup2; or apex ExG &lt; 3.2; and raises <code>SANTE_INCERTAINE</code> when probability margin (<i>p</i><sub>(1)</sub> &minus; <i>p</i><sub>(2)</sub>) &lt; 0.22 or <i>p</i><sub>(1)</sub> &lt; 0.60.</p>

  <h3>D. Stage 3: tracking in UAV videos</h3>
  <p class="no-indent">On UAV videos, Gray-World balanced frames are processed by YOLO11s-Drone (<code>imgsz</code>=576, confidence 0.16), with a vegetation-gated YOLO11s-Satellite fallback (<i>p</i><sub>80</sub>(ExG) &ge; 2.5 and <i>p</i><sub>75</sub>(GCC) &ge; 0.338). Frame-to-frame motion is estimated via pyramidal Lucas&ndash;Kanade sparse optical flow (<code>calcOpticalFlowPyrLK</code>) and RANSAC affine partial-2D fitting (<code>estimateAffinePartial2D</code>), followed by greedy IoU and spatial matching. Each physical tree keeps one permanent sequential track identifier across camera pans, and per-track health probabilities are smoothed via exponential moving average (&alpha; = 0.35). All operational hyperparameters and selection criteria are listed in Table II.</p>

  <div class="span-all">
    <table>
      <caption>Table II. Pipeline hyperparameters across Stage 1 (Detection), Stage 2 (Health/Uncertainty) and Stage 3 (Tracking).</caption>
      <thead><tr><th>Stage</th><th>Parameter</th><th>Value / Rule</th><th>Selection Rationale</th></tr></thead>
      <tbody>
        <tr><td>Stage 1 (SAHI)</td><td>Tile sizes &amp; overlap</td><td>416&times;416 (s=312), 256&times;256 (s=192)</td><td>Balances Zoom-19 small crowns (&approx;16 px) vs. CPU latency</td></tr>
        <tr><td>Stage 1 (YOLO)</td><td>Conf. / NMS IoU</td><td>0.18 / 0.45 (Pass 2: &ge;0.20)</td><td>Chosen on Folds 1&ndash;3 validation to maximize F1/AP50</td></tr>
        <tr><td>Stage 1 (Gate)</td><td>Orchard gate</td><td>&ge;2 YOLO hits within 46&ndash;48 px</td><td>Suppresses single noisy detections on bare tarmac/water</td></tr>
        <tr><td>Stage 1 (Peel)</td><td><i>g</i><sub>thr</sub>, <i>e</i><sub>thr</sub>; spacing</td><td>clip<sub>[54,84]</sub>, clip<sub>[3,16]</sub>; &ge;18.5&ndash;20.5 px</td><td>Parcel-adaptive <i>p</i><sub>90</sub>(gray)/<i>p</i><sub>15</sub>(ExG) on Haouz groves</td></tr>
        <tr><td>Stage 2 (Health)</td><td>Crop / GW balance</td><td>128&times;128 px, channel-mean eq.</td><td>Neutralizes UAV warm white-balance shift before ExG</td></tr>
        <tr><td>Stage 2 (Flags)</td><td><code>ARBRE_INCERTAIN</code></td><td><i>c</i>&lt;0.32 or <i>r</i>&lt;3.3 or <i>A</i>&lt;58 or ExG&lt;3.2</td><td>Isolates borderline saplings/shrubs at distribution tail</td></tr>
        <tr><td>Stage 2 (Flags)</td><td><code>SANTE_INCERTAINE</code></td><td>(<i>p</i><sub>(1)</sub>&minus;<i>p</i><sub>(2)</sub>)&lt;0.22 or <i>p</i><sub>(1)</sub>&lt;0.60</td><td>Flags low-margin class overlap (<i>sain</i> vs. <i>stress</i>)</td></tr>
        <tr><td>Stage 3 (Track)</td><td>Drone imgsz / conf</td><td>576 px / 0.16; EMA &alpha;=0.35</td><td>Preserves UAV texture while dampening frame health flicker</td></tr>
        <tr><td>Stage 3 (Flow)</td><td>RANSAC + assoc.</td><td>PyrLK + partial 2D affine</td><td>Handles large inter-frame pan jumps at 1.6&ndash;8.0 FPS</td></tr>
      </tbody>
    </table>
  </div>

  <h3>E. Evaluation protocol and metrics</h3>
  <p class="no-indent">Crown predictions are matched using greedy IoU &ge; 0.50. Beyond Precision, Recall, F1, AP50 and scene-level counting MAE, we report 95% Student-<i>t</i> confidence intervals (<i>df</i> = 4), paired two-sided <i>t</i>-tests and Wilcoxon signed-rank tests over matched scenes. Non-orchard suppression is quantified on 15 Zoom-19 ESRI tiles in FP/parcel and FP/ha. Multi-object tracking accuracy is measured both via duplicate suppression on real UAV footage across four frame rates (1.6, 3.0, 6.0, 8.0 FPS) and via MOTA, IDF1, ID switches (IDSW) and Count MAE on semi-synthetic panning sequences generated with known tree identities from three held-out Fold-5 UAV scenes.</p>

  <h2>IV. Results</h2>
  <h3>A. Stratified 5-fold spatial cross-validation</h3>
  <p class="no-indent">Table III and Fig. 1 summarise all five disjoint folds of YOLO11s-Detector (140 scenes, 10,924 crowns). Across folds, it achieves {det_g['precision_mean']:.2f} &plusmn; {det_g['precision_std']:.2f}% Precision, {det_g['recall_mean']:.2f} &plusmn; {det_g['recall_std']:.2f}% Recall, {det_g['f1_mean']:.2f} &plusmn; {det_g['f1_std']:.2f}% F1 (95% CI: &plusmn;{det_g['f1_ci95']:.2f}%), {det_g['ap50_mean']:.2f} &plusmn; {det_g['ap50_std']:.2f}% AP50 (95% CI: &plusmn;{det_g['ap50_ci95']:.2f}%), and {det_g['mae_mean']:.2f} &plusmn; {det_g['mae_std']:.2f} trees/scene MAE. Fold 5 exhibits lower F1 ({det['folds_global'][4]['f1']:.2f}%) due to denser satellite canopies and heterogeneous orchard spacing.</p>

  <div class="in-col-block">
    <table>
      <caption>Table III. Stratified 5-fold spatial cross-validation (28 scenes/fold, IoU &ge; 0.50). Best fold in bold.</caption>
      <thead><tr><th>Fold</th><th>GT</th><th>Prec. (%)</th><th>Rec. (%)</th><th>F1 (%)</th><th>AP50 (%)</th><th>MAE</th></tr></thead>
      <tbody>
        {cv_rows_html}
        <tr class="mid-sep"><td>Mean</td><td>10,924</td><td>{det_g['precision_mean']:.2f}</td><td>{det_g['recall_mean']:.2f}</td><td>{det_g['f1_mean']:.2f}</td><td>{det_g['ap50_mean']:.2f}</td><td>{det_g['mae_mean']:.2f}</td></tr>
        <tr><td>Std. dev.</td><td>&mdash;</td><td>{det_g['precision_std']:.2f}</td><td>{det_g['recall_std']:.2f}</td><td>{det_g['f1_std']:.2f}</td><td>{det_g['ap50_std']:.2f}</td><td>{det_g['mae_std']:.2f}</td></tr>
        <tr><td>95% CI</td><td>&mdash;</td><td>&plusmn;{det_g['precision_ci95']:.2f}</td><td>&plusmn;{det_g['recall_ci95']:.2f}</td><td>&plusmn;{det_g['f1_ci95']:.2f}</td><td>&plusmn;{det_g['ap50_ci95']:.2f}</td><td>&plusmn;{det_g['mae_ci95']:.2f}</td></tr>
      </tbody>
    </table>
  </div>

  <div class="span-all fig-box">
    <img src="data:image/png;base64,{b64_cv}" alt="Fig 1">
    <div class="fig-cap"><b>Fig. 1.</b> Spatial 5-fold cross-validation across 140 disjoint scenes (10,924 crowns): (a) per-fold Precision, Recall, F1 and AP50; (b) 5-fold Mean &plusmn; Std Dev with 95% confidence intervals.</div>
  </div>

  <h3>B. Convergence and generalisation gap</h3>
  <p class="no-indent">Fig. 2(a) plots training and validation losses on a log scale over 30 epochs (box loss converging smoothly from 3.261 to 1.722 on train and 2.407 to 1.675 on validation; validation classification loss dropping from 3.018 to 0.887). Fig. 2(b) compares the train subset (<i>n</i> = 30, {gap['train']['f1']:.2f}% F1) and validation Fold 4 (<i>n</i> = 28, {gap['val']['f1']:.2f}% F1) against both the overall 5-fold mean (<i>n</i> = 140, {det_g['f1_mean']:.2f}% F1, gap +{gap_5f:.2f} pp) and the hardest unseen Fold 5 (<i>n</i> = 28, {gap['test']['f1']:.2f}% F1, gap +{gap_f5:.2f} pp), indicating limited overfitting across splits under a single split seed.</p>

  <div class="span-all fig-box">
    <img src="data:image/png;base64,{b64_ov}" alt="Fig 2">
    <div class="fig-cap"><b>Fig. 2.</b> (a) Training and validation loss curves over 30 epochs (log scale). (b) Split generalisation audit comparing train, validation, 5-fold mean (+1.32 pp gap) and hardest Fold 5 (+3.95 pp gap).</div>
  </div>

  <h3>C. Five-fold multi-architecture comparison and statistical tests</h3>
  <p class="no-indent">Table IV and Fig. 3 extend architecture benchmarking across all five disjoint spatial folds (Mean &plusmn; Std Dev and 95% CIs). Across all 140 scenes, <b>YOLO11s-Detector</b> surpasses fine-tuned YOLOv8n in AP50 ({det_g['ap50_mean']:.2f}% vs. {v8_g['ap50_mean']:.2f}%) and significantly improves paired per-scene F1 (+{ptests['det_vs_yolov8n_all140_f1']['mean_diff']:.2f} pp, <i>t</i> = {ptests['det_vs_yolov8n_all140_f1']['t_stat']:.2f}, <i>p</i> = 0.0052; Wilcoxon <i>p</i> = 1.4&times;10<sup>&minus;4</sup>) while reducing counting MAE from {v8_g['mae_mean']:.2f} to {det_g['mae_mean']:.2f} (<i>p</i> = 2.0&times;10<sup>&minus;4</sup>). On the 115 UAV scenes over five folds, domain-specific <b>YOLO11s-Drone</b> reaches <b>{drn_d['f1_mean']:.2f} &plusmn; {drn_d['f1_std']:.2f}% F1</b> (95% CI: &plusmn;{drn_d['f1_ci95']:.2f}%; AP50 {drn_d['ap50_mean']:.2f}%), outperforming both YOLO11s-Detector (+{ptests['drone_vs_det_uav115_f1']['mean_diff']:.2f} pp, <i>p</i> = 5.3&times;10<sup>&minus;9</sup>) and YOLOv8n (+{ptests['drone_vs_yolov8n_uav115_f1']['mean_diff']:.2f} pp, <i>p</i> = 1.6&times;10<sup>&minus;12</sup>). Conversely, on the 25 Zoom-19 scenes, <b>YOLO11s-Satellite</b> improves over the unified detector by +{ptests['sat_vs_det_sat25_f1']['mean_diff']:.2f} pp per-scene F1 (<i>t</i> = {ptests['sat_vs_det_sat25_f1']['t_stat']:.2f}, <i>p</i> = 7.1&times;10<sup>&minus;8</sup>; {sat_d['f1_mean']:.2f} &plusmn; {sat_d['f1_std']:.2f}% in-domain F1), whereas YOLO11s-Drone collapses on satellite imagery ({drn['summary_sat']['f1_mean']:.2f} &plusmn; {drn['summary_sat']['f1_std']:.2f}% F1). Faster R-CNN (ResNet-50, 41.5M, 180.2 GFLOPs) is included solely as a Fold-5 single-fold reference ({frcnn['f1']:.2f}% F1, {frcnn['mae']:.2f} MAE) because its checkpoint weights were not retained locally. Finally, un-tuned out-of-the-box HSV/ExG heuristics and forest-pretrained DeepForest (&approx;1% recall in preliminary single-fold probing due to crown-scale mismatch and lack of olive orchard fine-tuning) were excluded from the 5-fold quantitative benchmark to avoid misrepresenting uncalibrated baselines.</p>

  <div class="span-all">
    <table>
      <caption>Table IV. Five-fold cross-validation comparison across fine-tuned architectures (140 scenes, 10,924 crowns; Mean &plusmn; Std Dev and &plusmn;95% CI).</caption>
      <thead><tr><th>Model</th><th>Scope (5-Fold)</th><th>Params</th><th>GFLOPs</th><th>Prec. (%)</th><th>Rec. (%)</th><th>F1 (%) [95% CI]</th><th>AP50 (%)</th><th>MAE</th></tr></thead>
      <tbody>
        <tr><td>Faster R-CNN<sup>a</sup></td><td>Fold 5 ref. (28 sc.)</td><td>41.5M</td><td>180.2</td><td>90.64</td><td>62.61</td><td>74.06 [&mdash;]</td><td>69.80</td><td>24.78</td></tr>
        <tr><td>YOLOv8n fine-tuned</td><td>Cross-Dom. (140 sc.)</td><td><b>3.0M</b></td><td><b>8.1</b></td><td>92.25 &plusmn; 1.67</td><td>77.89 &plusmn; 1.60</td><td>84.46 &plusmn; 1.36 [&plusmn;1.89]</td><td>83.41 &plusmn; 1.96</td><td>13.99 &plusmn; 2.26</td></tr>
        <tr><td>YOLO11s-Satellite</td><td>Cross-Dom. (140 sc.)</td><td>9.4M</td><td>21.4</td><td>70.06 &plusmn; 3.44</td><td>42.32 &plusmn; 5.81</td><td>52.52 &plusmn; 4.91 [&plusmn;6.82]</td><td>40.09 &plusmn; 5.92</td><td>39.68 &plusmn; 6.80</td></tr>
        <tr><td>YOLO11s-Detector</td><td>Unified (140 sc.)</td><td>9.4M</td><td>21.4</td><td>88.90 &plusmn; 1.96</td><td>81.02 &plusmn; 1.43</td><td>84.78 &plusmn; 1.52 [&plusmn;2.11]</td><td>85.23 &plusmn; 1.57</td><td>10.26 &plusmn; 1.50</td></tr>
        <tr><td>YOLO11s-Drone</td><td>Cross-Dom. (140 sc.)</td><td>9.4M</td><td>21.4</td><td>93.08 &plusmn; 1.44</td><td>79.57 &plusmn; 1.86</td><td>85.78 &plusmn; 1.22 [&plusmn;1.70]</td><td>82.68 &plusmn; 1.43</td><td>10.14 &plusmn; 1.34</td></tr>
        <tr class="mid-sep"><td>YOLO11s-Satellite</td><td>In-Domain Z19 (25 sc.)</td><td>9.4M</td><td>21.4</td><td>68.38 &plusmn; 4.96</td><td>62.95 &plusmn; 4.25</td><td>65.34 &plusmn; 2.42 [&plusmn;3.36]</td><td>63.25 &plusmn; 1.84</td><td>6.36 &plusmn; 1.08</td></tr>
        <tr><td>YOLO11s-Drone</td><td>In-Domain UAV (115 sc.)</td><td>9.4M</td><td>21.4</td><td><b>94.70 &plusmn; 0.42</b></td><td><b>90.44 &plusmn; 1.05</b></td><td><b>92.52 &plusmn; 0.75</b> [&plusmn;1.04]</td><td><b>93.01 &plusmn; 1.52</b></td><td><b>5.76 &plusmn; 1.44</b></td></tr>
      </tbody>
    </table>
    <div class="table-note"><sup>a</sup>Single-fold held-out Fold-5 reference retained from initial training benchmark (weights not cached for Folds 1&ndash;4).</div>
  </div>

  <div class="span-all fig-box">
    <img src="data:image/png;base64,{b64_md}" alt="Fig 3">
    <div class="fig-cap"><b>Fig. 3.</b> Five-fold architecture comparison: (a) Mean &plusmn; Std Dev Precision, Recall and F1 across fine-tuned architectures; (b) F1 vs. compute trade-off including Faster R-CNN as a Fold-5 reference diamond.</div>
  </div>

  <h3>D. Canopy health classification and cross-sensor consistency</h3>
  <p class="no-indent">On its held-out field pathology corpus split (<i>N</i> = 2,122 curated ground-level leaf and branch crops), YOLO11s-cls reaches 89.96% top-1 accuracy. Conversely, on <i>N</i> = 4,604 unseen aerial and satellite crown crops (Folds 4&ndash;5) where agronomist canopy labels are unavailable, Fig. 4 measures <i>cross-sensor proxy agreement</i> against Gray-World biophysical rules (ExG/GCC). Applying Gray-World channel balancing increases proxy agreement by <b>+21.50 pp</b> over raw RGB crops ({hlth['gray_world']['accuracy']:.2f}% vs. {hlth['raw_rgb']['accuracy']:.2f}% overall agreement; {hlth['gray_world']['macro_f1']:.2f}% vs. {hlth['raw_rgb']['macro_f1']:.2f}% macro-F1), reaching {hlth['gray_world']['per_class']['Suspect']['f1']:.2f}% F1 ({hlth['gray_world']['per_class']['Suspect']['recall']:.2f}% recall) on severe stress/suspect canopies with only 5 of 1,402 suspect-proxy crowns assigned to healthy. Confusion between healthy and water-stress proxies (39.1% row migration) motivates raising <code>SANTE_INCERTAINE</code>.</p>

  <div class="span-all fig-box">
    <img src="data:image/png;base64,{b64_hl}" alt="Fig 4">
    <div class="fig-cap"><b>Fig. 4.</b> Cross-sensor proxy agreement on <i>N</i> = 4,604 unseen crown crops (Folds 4&ndash;5) relative to Gray-World ExG/GCC biophysical rules: (a) normalised matrix; (b) class precision, recall, F1 and +21.50 pp gain over raw RGB.</div>
  </div>

  <h3>E. Multi-tile false-positive benchmark and five-fold component ablations</h3>
  <p class="no-indent">Table V compiles the 15-parcel Zoom-19 non-orchard benchmark and quantified 5-fold ablations:</p>
  <ul class="compact">
    <li><b>15-Parcel Non-Orchard Suppression ({fp15['total_area_ha']:.2f} ha):</b> Unconstrained morphological recovery hallucinates {fp15['total_unconstrained_fp']:,} false trees ({fp15['unconstrained_fp_per_ha']:.2f} FP/ha). Adding the three contrast gates cuts false positives to {fp15['total_gated_fp']} ({fp15['gated_fp_per_ha']:.2f} FP/ha) with 9/15 zero-FP parcels: <b>0/858</b> across all 3 Airport Tarmac tiles ({tarmac['total_area_ha']:.2f} ha, 0.00 FP/ha), <b>0/441</b> across all 3 Open Water tiles ({water['total_area_ha']:.2f} ha, 0.00 FP/ha), <b>11/82</b> on Bare Soil/Desert ({bare['gated_fp_per_ha']:.2f} FP/ha, 2/3 zero-FP), and <b>11/553</b> on Paved Concrete ({paved['gated_fp_per_ha']:.2f} FP/ha). However, on 3 dense Urban Rooftops parcels ({urban['total_area_ha']:.2f} ha), shaded building courtyards trigger &ge; 2 raw YOLO11s-Satellite positives, unlocking Pass 3 and producing {urban['gated_fp']} false positives ({urban['gated_fp_per_ha']:.2f} FP/ha).</li>
    <li><b>Five-Fold SAHI &amp; Zoom-19 Post-Processing Ablations:</b> Over all 140 benchmark scenes (primarily compact 640 px tiles), no-SAHI global inference yields {tiling['no_sahi']['summary']['f1_mean']:.2f} &plusmn; {tiling['no_sahi']['summary']['f1_std']:.2f}% F1 ({tiling['no_sahi']['summary']['mae_mean']:.2f} MAE), whereas Single-Scale SAHI (416&times;416) cuts counting MAE by 29.9% to {tiling['single_sahi']['summary']['mae_mean']:.2f} at {tiling['single_sahi']['summary']['f1_mean']:.2f}% F1. Raw Dual-Scale SAHI (adding unconstrained 256&times;256 tiles) drops F1 to {tiling['dual_sahi']['summary']['f1_mean']:.2f}% because partial crowns clipped at small tile borders generate duplicates unless filtered by mosaic size/contrast gates. Across all 25 Zoom-19 scenes over 5 folds, Pass 1 alone yields {satpp['pass1_tight']['summary']['f1_mean']:.2f} &plusmn; {satpp['pass1_tight']['summary']['f1_std']:.2f}% F1 ({satpp['pass1_tight']['summary']['mae_mean']:.2f} MAE); adding Pass 2 centenary recovery boosts Recall from {satpp['pass1_tight']['summary']['recall_mean']:.2f}% to {satpp['pass1_pass2_centenary']['summary']['recall_mean']:.2f}% and lowers MAE by 38.5% to <b>{satpp['pass1_pass2_centenary']['summary']['mae_mean']:.2f}</b>; and full 4-pass peeling raises Recall further to <b>{satpp['full_4pass_peeling']['summary']['recall_mean']:.2f}%</b> (halving MAE on dense Fold 5 from 13.8 to 7.2) while lowering IoU precision on sparse tiles ({satpp['full_4pass_peeling']['summary']['f1_mean']:.2f}% F1). Fig. 5(a&ndash;c) illustrates dense Haouz 1 (118 crowns), Menara runway (0 FP) and warm-cast UAV correction (26 crowns).</li>
  </ul>

  <div class="span-all">
    <table>
      <caption>Table V. Quantified non-orchard false-positive benchmark (15 real Zoom-19 parcels) and 5-fold component ablations.</caption>
      <thead><tr><th>Experiment / Land Cover</th><th>Configuration</th><th>Unconstrained / Base</th><th>Gated / Variant</th><th>Key Quantitative Effect</th></tr></thead>
      <tbody>
        <tr><td>Tarmac / Runway (3 Z19, 4.27 ha)</td><td>3-gate vs. unconstrained</td><td>858 (201.1/ha)</td><td><b>0 (0.00/ha)</b></td><td>3/3 zero-FP parcels</td></tr>
        <tr><td>Open Water (3 Z19, 2.90 ha)</td><td>3-gate vs. unconstrained</td><td>441 (151.9/ha)</td><td><b>0 (0.00/ha)</b></td><td>3/3 zero-FP parcels</td></tr>
        <tr><td>Bare Soil / Desert (3 Z19, 2.98 ha)</td><td>3-gate vs. unconstrained</td><td>82 (27.5/ha)</td><td>11 (3.69/ha)</td><td>2/3 zero-FP (rock cliff shadow)</td></tr>
        <tr><td>Paved Concrete (3 Z19, 3.17 ha)</td><td>3-gate vs. unconstrained</td><td>553 (174.5/ha)</td><td>11 (3.47/ha)</td><td>1/3 zero-FP; stadium track=10</td></tr>
        <tr><td>Urban Rooftops (3 Z19, 3.50 ha)</td><td>3-gate vs. unconstrained</td><td>370 (105.6/ha)</td><td>399 (113.8/ha)</td><td>Failure mode: shadow YOLO triggers</td></tr>
        <tr class="mid-sep"><td>SAHI Tiling (140 scenes, 5-Fold)</td><td>No-SAHI / 416 / Dual</td><td>86.65% F1 (14.64 MAE)</td><td>84.78% (<b>10.26 MAE</b>)</td><td>Dual raw drops to 81.39% without gates</td></tr>
        <tr><td>Z19 Post-Proc. (25 Z19, 5-Fold)</td><td>Pass 1 / +Pass 2 / +Peel</td><td>59.18% Rec (8.72 MAE)</td><td><b>61.46% (5.36 MAE)</b></td><td>+Peel: <b>66.94% Rec</b> (60.44% F1)</td></tr>
        <tr><td>Health GW vs. Raw (<i>N</i> = 4,604)</td><td>Gray-World / Raw RGB</td><td>47.07% Agree (45.6% mF1)</td><td><b>68.57% (68.5% mF1)</b></td><td>+21.50 pp cross-sensor consistency</td></tr>
      </tbody>
    </table>
  </div>

  <h3>F. Multi-FPS video tracking and identity metrics (MOTA / IDF1)</h3>
  <p class="no-indent">Table VI compares standard BoT-SORT against RANSAC optical flow across four sampling cadences on the real UAV video (Fig. 5(d)), alongside identity-annotated semi-synthetic panning tests generated from three unseen Fold-5 UAV scenes (<code>drone_0002</code>, <code>drone_0025</code>, <code>drone_0078</code>). On the real flyover across 1.6&ndash;8.0 FPS, BoT-SORT consistently under-counts active crowns (mean 8.3&ndash;10.1 vs. 38.0&ndash;40.5/frame, 24&ndash;37 tracks) due to missed track confirmations on slow CPU sampling, whereas RANSAC reduces 1,944 raw hits at 8.0 FPS to 137 unique trees (<b>93.0%</b> duplicate suppression). On smooth semi-synthetic panning (20 frames, ~12 px/step), both trackers achieve 93.3% IDF1 with zero identity switches, while RANSAC reduces Count MAE nearly three-fold (2.67 vs. 7.67). Under severe low-FPS large-stride panning (7 frames, ~38 px/step), RANSAC raises MOTA from 34.01% to <b>44.32% (+10.31 pp)</b>, doubles IDF1 from 29.69% to <b>50.02% (+20.33 pp)</b>, and cuts Count MAE from 25.00 to <b>7.33</b> trees.</p>

  <div class="span-all">
    <table>
      <caption>Table VI. Multi-cadence UAV video tracking and semi-synthetic panning ground-truth identity metrics (BoT-SORT vs. RANSAC Flow).</caption>
      <thead><tr><th>Benchmark Subset</th><th>Cadence / Stride</th><th>Tracker</th><th>Mean/Frame</th><th>Unique (or Raw)</th><th>MOTA (%)</th><th>IDF1 (%)</th><th>Count MAE / Dup Red.</th></tr></thead>
      <tbody>
        <tr><td>Real UAV MP4</td><td>1.6 FPS (10 steps)</td><td>BoT-SORT / RANSAC</td><td>8.3 / 39.1</td><td>24 / 95 (391 raw)</td><td>&mdash;</td><td>&mdash;</td><td>71.1% / <b>75.7%</b> dup red.</td></tr>
        <tr><td>Real UAV MP4</td><td>3.0 FPS (18 steps)</td><td>BoT-SORT / RANSAC</td><td>9.1 / 38.0</td><td>29 / 104 (684 raw)</td><td>&mdash;</td><td>&mdash;</td><td>82.2% / <b>84.8%</b> dup red.</td></tr>
        <tr><td>Real UAV MP4</td><td>6.0 FPS (36 steps)</td><td>BoT-SORT / RANSAC</td><td>10.1 / 39.1</td><td>34 / 125 (1,409 raw)</td><td>&mdash;</td><td>&mdash;</td><td>90.6% / <b>91.1%</b> dup red.</td></tr>
        <tr><td>Real UAV MP4</td><td>8.0 FPS (48 steps)</td><td>BoT-SORT / RANSAC</td><td>9.1 / 40.5</td><td>37 / 137 (1,944 raw)</td><td>&mdash;</td><td>&mdash;</td><td>91.5% / <b>93.0%</b> dup red.</td></tr>
        <tr class="mid-sep"><td>Panning GT (3 UAV)</td><td>Smooth (20 fr.)</td><td>BoT-SORT / RANSAC</td><td>&mdash;</td><td>0 / 0 IDSW</td><td><b>86.78</b> / 86.00</td><td>93.31 / <b>93.38</b></td><td>7.67 / <b>2.67</b> MAE</td></tr>
        <tr><td>Panning GT (3 UAV)</td><td>Large Stride (7 fr.)</td><td>BoT-SORT / RANSAC</td><td>&mdash;</td><td>232 / <b>218</b> IDSW</td><td>34.01 / <b>44.32</b></td><td>29.69 / <b>50.02</b></td><td>25.00 / <b>7.33</b> MAE</td></tr>
      </tbody>
    </table>
  </div>

  <div class="span-all fig-box">
    <img src="data:image/png;base64,{b64_ql}" alt="Fig 5">
    <div class="fig-cap"><b>Fig. 5.</b> Qualitative detections and video tracking: (a) Zoom-19 Haouz 1 orchard with 118 apex-snapped crowns; (b) Zoom-19 Menara runway with 0 false positives; (c) warm-cast UAV orthophoto with 26 crowns and &ldquo;?&rdquo; uncertainty tags; (d) full-width optical-flow tracking progression across Frames 3, 66 and 132.</div>
  </div>

  <h2>V. Discussion</h2>
  <p class="no-indent">Five-fold cross-validation confirms that compact single-stage models deliver strong accuracy when routed to their native resolution: YOLO11s-Detector achieves 84.78% F1 across 140 mixed-sensor scenes, YOLO11s-Drone reaches 92.52% F1 on UAV tiles, and YOLO11s-Satellite raises in-domain Zoom-19 F1 from 56.83% to 65.34%. Statistical tests confirm significant gains over YOLOv8n and cross-domain baselines.</p>
  <p>Several important limitations qualify these results. First, all folds rely on a single split seed (<code>seed=42</code>), and Faster R-CNN was evaluated only on Fold 5 without retraining across Folds 1&ndash;4. Second, while the 3-gate filter eliminates every false positive across airport runways and open reservoirs (6/6 zero-FP parcels) and strongly reduces bare-soil/concrete errors, it fails on dense urban rooftops (113.8 FP/ha) because rectangular rooftop courtyard shadows elicit multiple raw YOLO11s-Satellite detections that satisfy the &ge; 2-detection orchard gate; an urban land-cover mask or building filter is needed before arbitrary unconstrained mapping. Third, the 68.57% canopy health score measures cross-sensor consistency against heuristic Gray-World ExG/GCC rules rather than ground-truth agronomy, whereas 89.96% comes from close-range field leaves; orchard-scale leaf-to-canopy ground truthing remains necessary. Fourth, MOTA and IDF1 tracking metrics were obtained on semi-synthetic panning sequences generated from static UAV tiles rather than field-annotated multi-video trajectories, which we target for future field campaigns alongside thermal/red-edge sensing.</p>

  <h2>VI. Conclusion</h2>
  <p class="no-indent">We presented a multi-scale olive orchard pipeline combining YOLO11s detection, gated dark-core recovery, Gray-World YOLO11s-cls health classification with explicit Dual Uncertainty flags, and RANSAC optical-flow video tracking. Under scene-disjoint 5-fold cross-validation (140 scenes, 10,924 crowns), the unified detector achieves 84.78 &plusmn; 1.52% F1, while domain-tuned UAV and satellite branches reach 92.52% and 65.34% in-domain F1 respectively, with statistically validated margins (<i>p</i> &lt; 0.01). Expanded 15-parcel non-orchard audits, 5-fold component ablations, 4-cadence video tracking and semi-synthetic panning identity benchmarks highlight both operational gains on rural groves and concrete boundaries (urban rooftop false triggers, heuristic health proxies) guiding future multi-seed and field-annotated validation.</p>

  <h2>References</h2>
  <ol class="refs">
    <li>D. M. Woebbecke, G. E. Meyer, K. Von Bargen, and D. A. Mortensen, &ldquo;Color indices for weed identification under various soil, residue, and lighting conditions,&rdquo; <i>Trans. ASAE</i>, vol. 38, no. 1, pp. 259&ndash;269, 1995, doi:10.13031/2013.27838.</li>
    <li>H. H. Alshammari and O. R. Shahin, &ldquo;An efficient deep learning mechanism for the recognition of olive trees in Jouf region,&rdquo; <i>Comput. Intell. Neurosci.</i>, vol. 2022, Art. no. 9249530, 2022, doi:10.1155/2022/9249530.</li>
    <li>W. A. Demissie, S. Roccella, R. Rossetto, A. Minnocci, A. Vannini, and L. Sebastiani, &ldquo;Comparative analysis of deep learning models for olive tree crown and shadow segmentation towards biovolume estimation,&rdquo; arXiv:2510.26573, 2025.</li>
    <li>B. G. Weinstein, S. Marconi, M. Aubry-Kientz, G. Vincent, H. Senyondo, and E. P. White, &ldquo;DeepForest: a Python package for RGB deep learning tree crown delineation,&rdquo; <i>Methods Ecol. Evol.</i>, vol. 11, no. 12, pp. 1743&ndash;1751, Dec. 2020, doi:10.1111/2041-210X.13472.</li>
    <li>J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, &ldquo;You only look once: unified, real-time object detection,&rdquo; in <i>Proc. IEEE CVPR</i>, 2016, pp. 779&ndash;788, doi:10.1109/CVPR.2016.91.</li>
    <li>G. Jocher, J. Qiu, and A. Chaurasia, &ldquo;Ultralytics YOLO11,&rdquo; GitHub, 2024. Available: https://github.com/ultralytics/ultralytics</li>
    <li>S. Ren, K. He, R. Girshick, and J. Sun, &ldquo;Faster R-CNN: towards real-time object detection with region proposal networks,&rdquo; <i>IEEE Trans. Pattern Anal. Mach. Intell.</i>, vol. 39, no. 6, pp. 1137&ndash;1149, Jun. 2017, doi:10.1109/TPAMI.2016.2577031.</li>
    <li>F. C. Akyon, S. O. Altinuc, and A. Temizel, &ldquo;Slicing aided hyper inference and fine-tuning for small object detection,&rdquo; in <i>Proc. IEEE ICIP</i>, 2022, pp. 966&ndash;970, doi:10.1109/ICIP46576.2022.9897990.</li>
    <li>G. Buchsbaum, &ldquo;A spatial processor model for object colour perception,&rdquo; <i>J. Franklin Inst.</i>, vol. 310, no. 1, pp. 1&ndash;26, Jul. 1980.</li>
    <li>J. Veitch-Michaelis, A. Cottam, D. Schweizer, E. N. Broadbent, D. Dao, C. Zhang, A. Almeyda Zambrano, and S. Max, &ldquo;OAM-TCD: a globally diverse dataset of high-resolution tree cover maps,&rdquo; in <i>Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, vol. 37, Datasets and Benchmarks Track, pp. 49749&ndash;49767, 2024.</li>
    <li>D. R. Roberts et al., &ldquo;Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure,&rdquo; <i>Ecography</i>, vol. 40, no. 8, pp. 913&ndash;929, Aug. 2017, doi:10.1111/ecog.02881.</li>
    <li>R. Valavi, J. Elith, J. J. Lahoz-Monfort, and G. Guillera-Arroita, &ldquo;blockCV: an R package for generating spatially or environmentally separated folds for k-fold cross-validation of species distribution models,&rdquo; <i>Methods Ecol. Evol.</i>, vol. 10, no. 2, pp. 225&ndash;232, Feb. 2019, doi:10.1111/2041-210X.13107.</li>
    <li>C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, &ldquo;On calibration of modern neural networks,&rdquo; in <i>Proc. ICML</i>, PMLR vol. 70, 2017, pp. 1321&ndash;1330.</li>
    <li>N. Aharon, R. Orfaig, and B.-Z. Bobrovsky, &ldquo;BoT-SORT: robust associations multi-pedestrian tracking,&rdquo; arXiv:2206.14651, 2022.</li>
    <li>B. D. Lucas and T. Kanade, &ldquo;An iterative image registration technique with an application to stereo vision,&rdquo; in <i>Proc. 7th Int. Joint Conf. Artif. Intell. (IJCAI)</i>, vol. 2, 1981, pp. 674&ndash;679.</li>
    <li>M. A. Fischler and R. C. Bolles, &ldquo;Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography,&rdquo; <i>Commun. ACM</i>, vol. 24, no. 6, pp. 381&ndash;395, Jun. 1981, doi:10.1145/358669.358692.</li>
    <li>Y. Hnida, M. A. Mahraz, A. Achebour, A. Yahyaouy, J. Riffi, and H. Tairi, &ldquo;OliveTreeCrownsDb: a high-resolution UAV dataset for detection and segmentation in agricultural computer vision,&rdquo; Mendeley Data, v3, 2024, doi:10.17632/xym8rd2srf.3.</li>
    <li>M. E. Duyar and A. B. Girgin, &ldquo;Argon-Bilig: olive leaf and canopy pathology image dataset,&rdquo; Hugging Face Hub (JoQert/argon-bilig-olive-dataset), CC BY-NC 4.0, 2024.</li>
    <li>K. U. Majikumna and M. Zineddine, &ldquo;Olive tree varieties responses to different level of drought stress,&rdquo; Mendeley Data, v2, 2026, doi:10.17632/22j26tpk63.2.</li>
    <li>Y. Bouslihim, A. Bouasria, R. Aicha, A. Salem, D. L&oacute;czy, and Z. Orban, &ldquo;Data and script for: olive trees health and yield prediction through EO data and machine learning (OLEA-PRED),&rdquo; EO AFRICA R&amp;D Facility, Zenodo, 2024, doi:10.5281/zenodo.10920137.</li>
    <li>Taal S.r.l. (ICAERUS EU Project), &ldquo;Tree detected: olive tree detection UAV dataset,&rdquo; Zenodo, Jul. 2024, doi:10.5281/zenodo.13121962.</li>
  </ol>

</div>
</body>
</html>
"""
    return html


def compile_chrome_pdf(html_path: str, pdf_path: str) -> None:
    chrome_candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ]
    chrome_exe = next((p for p in chrome_candidates if os.path.exists(p)), None)
    if not chrome_exe:
        raise FileNotFoundError("Chrome/Edge binary not found for PDF rendering.")
    tmp_profile = os.path.join(os.environ.get("TEMP", r"C:\Temp"), "chrome_ieee_tmp")
    os.makedirs(tmp_profile, exist_ok=True)
    file_url = "file:///" + html_path.replace("\\", "/")
    cmd = [
        chrome_exe,
        "--headless=new",
        "--disable-gpu",
        f"--user-data-dir={tmp_profile}",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not os.path.exists(pdf_path):
        raise RuntimeError(f"Chrome PDF failed ({res.returncode}): {res.stderr}")
    print(f"[PDF SAVED] {pdf_path} ({os.path.getsize(pdf_path):,} bytes)")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(IEEE_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)
    with open(V3_JSON, "r", encoding="utf-8") as f:
        v3 = json.load(f)

    tex_str = build_latex(d, v3)
    audit_no_web_mentions(tex_str, "atlas_oliva_ieee_revised.tex")
    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.write(tex_str)
    with open(ART_TEX, "w", encoding="utf-8") as f:
        f.write(tex_str)
    print(f"[TEX SAVED] {OUT_TEX} & {ART_TEX}")

    html_str = build_html(d)
    # Audit visible body portion only (strip <style>, base64 payloads, and HTML tags)
    body_only = re.sub(r"<style>.*?</style>", "", html_str, flags=re.DOTALL)
    body_only = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", body_only)
    body_only = re.sub(r"<[^>]+>", " ", body_only)
    audit_no_web_mentions(body_only, "HTML body")

    with open(TMP_HTML, "w", encoding="utf-8") as f:
        f.write(html_str)
    try:
        compile_chrome_pdf(TMP_HTML, OUT_PDF)
        with open(OUT_PDF, "rb") as src, open(ART_PDF, "wb") as dst:
            dst.write(src.read())
        print(f"[PDF SYNCED] {ART_PDF}")
    finally:
        if os.path.exists(TMP_HTML):
            os.remove(TMP_HTML)


if __name__ == "__main__":
    main()
