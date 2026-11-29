# -*- coding: utf-8 -*-
"""
Generates high-clarity publication figures (Vector PDF + 400-DPI lossless PNG)
for the revised IEEEtran manuscript, driven directly by measured JSON outputs in:
  - figures/ieee_rev/ieee_experiments_summary.json
  - figures/article_v3/eval_summary_v3.json
Saves outputs to BOTH figures/ and rapports_et_articles_pdf/figures/.
"""

import csv
import json
import math
import os
import urllib.request

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
V3_SUM = os.path.join(BASE_DIR, "figures", "article_v3", "eval_summary_v3.json")
IEEE_SUM = os.path.join(BASE_DIR, "figures", "ieee_rev", "ieee_experiments_summary.json")
LOSS_CSV = os.path.join(BASE_DIR, "colab_results_extracted", "YOLOv8n_Benchmark", "results.csv")

OUT_DIRS = [
    os.path.join(BASE_DIR, "figures"),
    os.path.join(BASE_DIR, "rapports_et_articles_pdf", "figures"),
]
for d in OUT_DIRS:
    os.makedirs(d, exist_ok=True)

# Clean crisp typography sized for IEEE 2-column full-width / half-width scaling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#1e293b",
    "axes.linewidth": 1.0,
    "xtick.color": "#0f172a",
    "ytick.color": "#0f172a",
    "text.color": "#0f172a",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_both(fig, stem: str):
    paths = []
    for out_d in OUT_DIRS:
        for ext in ("pdf", "png"):
            p = os.path.join(out_d, f"{stem}.{ext}")
            kw = {"bbox_inches": "tight", "pad_inches": 0.08}
            if ext == "png":
                kw["dpi"] = 400
            fig.savefig(p, **kw)
            paths.append(p)
    plt.close(fig)
    print(f"[FIG SAVED] {stem}.pdf/.png -> {', '.join(OUT_DIRS)}")
    return paths


def make_fig_cv(ieee_sum: dict, v3_sum: dict):
    det = ieee_sum["models_5fold"]["yolo11s_det"]
    folds = det["folds_global"]
    s = det["summary_global"]
    # Note: verify consistency with Table I / K-fold summary if identical protocol
    if abs(v3_sum.get("kfold_summary", {}).get("f1_mean", 0) - s["f1_mean"]) < 0.05:
        folds = v3_sum["kfold"]
        kfs = v3_sum["kfold_summary"]
        # Recompute 95% t-CI from folds
        ci_vals = {}
        for k in ("precision", "recall", "f1", "ap50"):
            vals = [f[k] for f in folds]
            ci_vals[k] = 2.7764 * float(np.std(vals, ddof=1)) / math.sqrt(5.0)
    else:
        kfs = s
        ci_vals = {k: s[f"{k}_ci95"] for k in ("precision", "recall", "f1", "ap50")}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.35), gridspec_kw={"width_ratios": [1.38, 1.0]})

    x = np.arange(5)
    w = 0.19
    cols = ["#0072B2", "#009E73", "#CC79A7", "#D55E00"]  # Okabe-Ito colorblind-safe
    metrics = [
        ("precision", "Precision (%)", cols[0]),
        ("recall", "Recall (%)", cols[1]),
        ("f1", "F1-Score (%)", cols[2]),
        ("ap50", "AP@50 (%)", cols[3]),
    ]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (mk, mlbl, col), off in zip(metrics, offsets):
        vals = [f[mk] for f in folds]
        bars = ax1.bar(x + off, vals, width=w, color=col, edgecolor="#1e293b", linewidth=0.75, label=mlbl)
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Fold {i+1}" for i in range(5)], fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Detection Score (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) Per-Fold Spatial Cross-Validation (K = 5 Disjoint Folds)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.8, framealpha=0.95, ncol=2)

    m_names = ["Precision", "Recall", "F1-Score", "AP@50"]
    means = [kfs["precision_mean"], kfs["recall_mean"], kfs["f1_mean"], kfs["ap50_mean"]]
    stds = [kfs["precision_std"], kfs["recall_std"], kfs["f1_std"], kfs["ap50_std"]]
    cis = [ci_vals["precision"], ci_vals["recall"], ci_vals["f1"], ci_vals["ap50"]]

    bars2 = ax2.bar(
        np.arange(4), means, yerr=stds, capsize=6, width=0.52,
        color=cols, edgecolor="#1e293b", linewidth=0.9,
        error_kw={"elinewidth": 1.8, "ecolor": "#0f172a"},
    )
    for i, (mu, sd, ci) in enumerate(zip(means, stds, cis)):
        ax2.text(i, mu + sd + 1.8, f"{mu:.2f}±{sd:.2f}%\n(±{ci:.2f} CI)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(m_names, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(0, 113)
    ax2.set_ylabel("Mean Score ± Std Dev (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) 5-Fold Mean ± Std & 95% CI (140 Scenes, 10,924 Crowns)", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(w_pad=2.2)
    save_both(fig, "fig_cv")


def make_fig_overfit(ieee_sum: dict, v3_sum: dict):
    with open(LOSS_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    epochs = [int(r["epoch"]) for r in rows]
    tr_box = [float(r["train/box_loss"]) for r in rows]
    val_box = [float(r["val/box_loss"]) for r in rows]
    tr_cls = [float(r["train/cls_loss"]) for r in rows]
    val_cls = [float(r["val/cls_loss"]) for r in rows]

    gap = v3_sum["generalization_gap"]
    det_s = ieee_sum["models_5fold"]["yolo11s_det"]["summary_global"]
    f5 = ieee_sum["models_5fold"]["yolo11s_det"]["folds_global"][4]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.35), gridspec_kw={"width_ratios": [1.15, 1.15]})

    ax1.plot(epochs, tr_box, color="#0072B2", linewidth=2.2, marker="o", markersize=3.2, label="Train Box Loss")
    ax1.plot(epochs, val_box, color="#E69F00", linewidth=2.2, linestyle="--", marker="s", markersize=3.2, label="Val Box Loss")
    ax1.plot(epochs, tr_cls, color="#009E73", linewidth=2.0, label="Train Cls Loss")
    ax1.plot(epochs, val_cls, color="#D55E00", linewidth=2.0, linestyle="--", label="Val Cls Loss")
    ax1.set_yscale("log")
    ax1.set_xlabel("Training Epoch", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Loss (Log Scale)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) Training and Validation Loss Curves (30 Epochs)", fontsize=11, fontweight="bold", pad=10)
    ax1.tick_params(labelsize=9.5)
    ax1.grid(True, which="both", linestyle=":", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.8, framealpha=0.95)

    labels = ["Train Subset\n(n=30)", "Val Fold 4\n(n=28)", "5-Fold Mean\n(n=140)", "Fold 5 (Hardest)\n(n=28)"]
    p_s = [gap["train"]["precision"], gap["val"]["precision"], det_s["precision_mean"], f5["precision"]]
    r_s = [gap["train"]["recall"], gap["val"]["recall"], det_s["recall_mean"], f5["recall"]]
    f_s = [gap["train"]["f1"], gap["val"]["f1"], det_s["f1_mean"], f5["f1"]]

    x = np.arange(4)
    w = 0.24
    b1 = ax2.bar(x - w, p_s, width=w, color="#0072B2", edgecolor="#1e293b", linewidth=0.75, label="Precision (%)")
    b2 = ax2.bar(x, r_s, width=w, color="#009E73", edgecolor="#1e293b", linewidth=0.75, label="Recall (%)")
    b3 = ax2.bar(x + w, f_s, width=w, color="#CC79A7", edgecolor="#1e293b", linewidth=0.75, label="F1-Score (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", rotation=90)

    gap_5f = gap["train"]["f1"] - det_s["f1_mean"]
    gap_f5 = gap["train"]["f1"] - f5["f1"]
    ax2.annotate(
        f"Train - 5F Mean F1 Gap = {gap_5f:+.2f} pp\nTrain - Fold 5 F1 Gap = {gap_f5:+.2f} pp",
        xy=(1.5, 42),
        xytext=(0.15, 14),
        fontsize=8.6,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.38", fc="#f1f5f9", ec="#475569", lw=1.0),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.0, fontweight="bold")
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Detection Score (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Split Generalization Audit Across Folds", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    plt.tight_layout(w_pad=2.2)
    save_both(fig, "fig_overfit")


def make_fig_models(ieee_sum: dict):
    m5 = ieee_sum["models_5fold"]
    frcnn_ref = ieee_sum["v3_reference"].get("faster_rcnn_fold5", {"f1": 74.06, "params_m": 41.5, "gflops": 180.2})

    entries = [
        ("YOLOv8n\nCross-Dom.\n(5-Fold)", m5["yolov8n"]["summary_global"], 3.0, 8.1, "#E69F00"),
        ("YOLO11s-Sat\nCross-Dom.\n(5-Fold)", m5["yolo11s_sat"]["summary_global"], 9.4, 21.4, "#56B4E9"),
        ("YOLO11s-Det\nUnified\n(5-Fold)", m5["yolo11s_det"]["summary_global"], 9.4, 21.4, "#0072B2"),
        ("YOLO11s-Drone\nCross-Dom.\n(5-Fold)", m5["yolo11s_drone"]["summary_global"], 9.4, 21.4, "#009E73"),
        ("YOLO11s-Drone\nUAV-Only\n(5-Fold)", m5["yolo11s_drone"]["summary_drone"], 9.4, 21.4, "#CC79A7"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8), gridspec_kw={"width_ratios": [1.34, 1.0]})

    x = np.arange(len(entries))
    w = 0.25
    p_m = [e[1]["precision_mean"] for e in entries]
    p_s = [e[1]["precision_std"] for e in entries]
    r_m = [e[1]["recall_mean"] for e in entries]
    r_s = [e[1]["recall_std"] for e in entries]
    f_m = [e[1]["f1_mean"] for e in entries]
    f_s = [e[1]["f1_std"] for e in entries]

    b1 = ax1.bar(x - w, p_m, yerr=p_s, capsize=3, width=w, color="#0072B2", edgecolor="#1e293b", linewidth=0.7, label="Precision (%)")
    b2 = ax1.bar(x, r_m, yerr=r_s, capsize=3, width=w, color="#009E73", edgecolor="#1e293b", linewidth=0.7, label="Recall (%)")
    b3 = ax1.bar(x + w, f_m, yerr=f_s, capsize=3, width=w, color="#D55E00", edgecolor="#1e293b", linewidth=0.7, label="F1-Score (%)")

    for bars, errs in [(b1, p_s), (b2, r_s), (b3, f_s)]:
        for bar, er in zip(bars, errs):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + er + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=8.4, fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("5-Fold Mean Score ± Std Dev (%)", fontsize=10.5, fontweight="bold")
    ax1.set_title("(a) 5-Fold Architecture Comparison (Fine-Tuned Models)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    # Panel (b) Pareto Frontier with non-overlapping labels + Faster R-CNN Fold-5 diamond reference
    pts = [
        ("YOLOv8n (5F)", 8.1, m5["yolov8n"]["summary_global"]["f1_mean"], 3.0, "#E69F00", "o", (18, 63)),
        ("YOLO11s-Sat (5F)", 21.4, m5["yolo11s_sat"]["summary_global"]["f1_mean"], 9.4, "#56B4E9", "o", (42, 41)),
        ("YOLO11s-Det (5F)", 21.4, m5["yolo11s_det"]["summary_global"]["f1_mean"], 9.4, "#0072B2", "o", (48, 76)),
        ("YOLO11s-Drone (Cross 5F)", 21.4, m5["yolo11s_drone"]["summary_global"]["f1_mean"], 9.4, "#009E73", "o", (48, 88)),
        ("YOLO11s-Drone (UAV 5F)", 21.4, m5["yolo11s_drone"]["summary_drone"]["f1_mean"], 9.4, "#CC79A7", "s", (46, 100)),
        ("Faster R-CNN (Fold-5 ref.)", frcnn_ref["gflops"], frcnn_ref["f1"], frcnn_ref["params_m"], "#64748b", "D", (105, 53)),
    ]
    for lbl, gf, f1v, pm, col, mk, (tx, ty) in pts:
        ax2.scatter(gf, f1v, s=max(70, pm * 11), color=col, marker=mk, alpha=0.9, edgecolors="#0f172a", linewidth=1.2, zorder=4)
        ax2.annotate(
            f"{lbl}\n({f1v:.1f}%, {pm:.1f}M)",
            xy=(gf, f1v),
            xytext=(tx, ty),
            fontsize=8.2,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec=col, alpha=0.90, lw=0.8),
            arrowprops=dict(arrowstyle="->", color="#334155", lw=0.9),
        )

    ax2.set_xlabel("Computational Cost (GFLOPs @ 640 px)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("F1-Score (%)", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(-8, 200)
    ax2.set_ylim(28, 112)
    ax2.set_title("(b) Accuracy vs. Compute Trade-Off", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout(w_pad=2.2)
    save_both(fig, "fig_models")


def make_fig_health(ieee_sum: dict):
    gw_h = ieee_sum["ablation_health_gw"]["gray_world"]
    raw_h = ieee_sum["ablation_health_gw"]["raw_rgb"]
    cm = np.array(gw_h["confusion_matrix"], dtype=float)
    cm_norm = cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True)) * 100.0
    classes = ["Healthy\n(Sain)", "Water Stress\n(Stress)", "Suspect\n(Pathology)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4), gridspec_kw={"width_ratios": [1.05, 1.15]})

    im = ax1.imshow(cm_norm, cmap="YlGnBu", vmin=0, vmax=100)
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Agreement (%)", fontsize=9.2, fontweight="bold")

    ax1.set_xticks(np.arange(3))
    ax1.set_yticks(np.arange(3))
    ax1.set_xticklabels(classes, fontsize=9.2, fontweight="bold")
    ax1.set_yticklabels(classes, fontsize=9.2, fontweight="bold")
    ax1.set_xlabel("YOLO11s-cls Prediction (Gray-World Crops)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Biophysical Rule Proxy (ExG / GCC)", fontsize=10, fontweight="bold")
    ax1.set_title(f"(a) Cross-Sensor Proxy Agreement (N={gw_h['n_crowns']:,}, {gw_h['accuracy']:.2f}%)", fontsize=10.5, fontweight="bold", pad=10)

    for i in range(3):
        for j in range(3):
            pct = cm_norm[i, j]
            cnt = int(cm[i, j])
            txt_col = "#ffffff" if pct > 52 else "#0f172a"
            ax1.text(j, i, f"{pct:.1f}%\n(n={cnt})", ha="center", va="center", color=txt_col, fontsize=9.2, fontweight="bold")

    c_keys = ["Healthy (Sain)", "Water Stress", "Suspect"]
    p_c = [gw_h["per_class"][k]["precision"] for k in c_keys]
    r_c = [gw_h["per_class"][k]["recall"] for k in c_keys]
    f_c = [gw_h["per_class"][k]["f1"] for k in c_keys]
    x = np.arange(3)
    w = 0.25

    b1 = ax2.bar(x - w, p_c, width=w, color="#009E73", edgecolor="#1e293b", linewidth=0.75, label="Precision (%)")
    b2 = ax2.bar(x, r_c, width=w, color="#0072B2", edgecolor="#1e293b", linewidth=0.75, label="Recall (%)")
    b3 = ax2.bar(x + w, f_c, width=w, color="#D55E00", edgecolor="#1e293b", linewidth=0.75, label="F1-Score (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", rotation=35)

    ax2.annotate(
        f"Gray-World vs. Raw RGB Proxy Agreement:\n"
        f"Overall: {gw_h['accuracy']:.2f}% vs. {raw_h['accuracy']:.2f}%  |  Macro-F1: {gw_h['macro_f1']:.2f}% vs. {raw_h['macro_f1']:.2f}%",
        xy=(1, 10),
        xytext=(-0.10, 107),
        fontsize=8.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec="#64748b", lw=0.9),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(c_keys, fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Proxy Agreement Score (%)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Per-Class Proxy Precision, Recall & F1", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.8, framealpha=0.95)

    plt.tight_layout(w_pad=2.2)
    save_both(fig, "fig_health")


def _fetch_tile_19(x, y):
    cpath = os.path.join(BASE_DIR, "tile_cache", f"19_{y}_{x}.jpg")
    if os.path.exists(cpath):
        im = cv2.imread(cpath)
        if im is not None and im.shape[0] == 256:
            return im
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/19/{y}/{x}"
    req = urllib.request.Request(url, headers={"User-Agent": "OliveSmart-FigGen/4.0"})
    with urllib.request.urlopen(req, timeout=8) as r:
        return cv2.imdecode(np.asarray(bytearray(r.read()), dtype=np.uint8), cv2.IMREAD_COLOR)


def _render_mosaic(verts):
    lats = [v["lat"] for v in verts]
    lngs = [v["lng"] for v in verts]
    n = 2.0 ** 19
    x_min = int(math.floor((min(lngs) + 180.0) / 360.0 * n))
    y_min = int(math.floor((1.0 - math.asinh(math.tan(math.radians(max(lats)))) / math.pi) / 2.0 * n))
    x_max = int(math.floor((max(lngs) + 180.0) / 360.0 * n))
    y_max = int(math.floor((1.0 - math.asinh(math.tan(math.radians(min(lats)))) / math.pi) / 2.0 * n))
    cols, rows = x_max - x_min + 1, y_max - y_min + 1
    mos = np.zeros((rows * 256, cols * 256, 3), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            mos[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256] = _fetch_tile_19(x_min + c, y_min + r)
    poly = np.array([
        [int(((v["lng"] + 180.0) / 360.0 * n - x_min) * 256.0),
         int(((1.0 - math.asinh(math.tan(math.radians(v["lat"]))) / math.pi) / 2.0 * n - y_min) * 256.0)]
        for v in verts
    ], dtype=np.int32)
    return mos, poly


def make_fig_qual():
    # Use clean crisp full-parcel Haouz 1 proof (left half of verified_satellite_haouz1_v4.jpg!)
    img_sat_full = cv2.imread(os.path.join(BASE_DIR, "resultats_tests", "verified_satellite_haouz1_v4.jpg"))
    # verified_satellite_haouz1_v4.jpg is hstack([full_parcel, bottom_zoom]) -> take crisp left half!
    img_a = img_sat_full[:, :img_sat_full.shape[1] // 2]

    # Panel (b) Menara Tarmac control crisp render
    v_menara = [
        {"lat": 31.60750, "lng": -8.03200}, {"lat": 31.60750, "lng": -8.03050},
        {"lat": 31.60650, "lng": -8.03050}, {"lat": 31.60650, "lng": -8.03200},
    ]
    mos_m, poly_m = _render_mosaic(v_menara)
    cv2.polylines(mos_m, [poly_m], True, (0, 255, 255), 4)
    xm0, xm1 = poly_m[:, 0].min(), poly_m[:, 0].max()
    ym0, ym1 = poly_m[:, 1].min(), poly_m[:, 1].max()
    img_b = mos_m[max(0, ym0 - 30):min(mos_m.shape[0], ym1 + 30), max(0, xm0 - 30):min(mos_m.shape[1], xm1 + 30)]

    # Panel (c) Warm-Cast UAV Orthophoto (#1..#26)
    img_c = cv2.imread(os.path.join(BASE_DIR, "resultats_tests", "verified_drone_image_v3.jpg"))

    # Panel (d) Panoramic 3-frame RANSAC video tracking
    img_d = cv2.imread(os.path.join(BASE_DIR, "resultats_tests", "verified_drone_video_tracking_v3.jpg"))

    # Asymmetric 2-row crisp layout: Top 3 panels (a, b, c) + Bottom full-width panoramic panel (d)
    fig = plt.figure(figsize=(12.0, 7.6))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.22, 0.72], width_ratios=[0.78, 1.12, 1.10], hspace=0.18, wspace=0.10)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, :])

    panels = [
        (ax_a, img_a, "(a) Zoom-19 Haouz 1 Orchard:\n118 Apex-Snapped Crowns"),
        (ax_b, img_b, "(b) Zoom-19 Menara Runway:\n0 False Positives (3-Gate)"),
        (ax_c, img_c, "(c) Warm-Cast UAV Orthophoto:\n#1..#26 Crowns + '?' Uncertainty"),
        (ax_d, img_d, "(d) Moving UAV Flyover: RANSAC Optical-Flow Unique Tree Tracking (Frames 3, 66, 132)"),
    ]
    for ax, bgr_im, ttl in panels:
        ax.imshow(cv2.cvtColor(bgr_im, cv2.COLOR_BGR2RGB), interpolation="nearest" if bgr_im.shape[0] < 700 else "bilinear")
        ax.set_title(ttl, fontsize=10.2, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#475569")
            sp.set_linewidth(0.8)

    save_both(fig, "fig_qual")


def main():
    with open(IEEE_SUM, "r", encoding="utf-8") as f:
        ieee_sum = json.load(f)
    with open(V3_SUM, "r", encoding="utf-8") as f:
        v3_sum = json.load(f)

    make_fig_cv(ieee_sum, v3_sum)
    make_fig_overfit(ieee_sum, v3_sum)
    make_fig_models(ieee_sum)
    make_fig_health(ieee_sum)
    make_fig_qual()
    print("[ALL 5 VECTOR + 400-DPI FIGURES GENERATED SUCCESSFULLY]")


if __name__ == "__main__":
    main()
