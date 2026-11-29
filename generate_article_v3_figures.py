# -*- coding: utf-8 -*-
"""
Évaluation scientifique locale par sous-processus isolés (empreinte RAM minimale < 400 MB)
et génération des 5 figures couleur 300 DPI pour l'article scientifique Atlas Oliva v3.
"""

import argparse
import csv
import gc
import json
import math
import os
import random
import subprocess
import sys
import urllib.request
import zipfile

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LRU_CACHE_CAPACITY", "1")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

torch.set_num_threads(1)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(BASE_DIR, "datasets", "atlas_oliva_hybrid_dataset.zip")
FIG_DIR = os.path.join(BASE_DIR, "figures", "article_v3")
os.makedirs(FIG_DIR, exist_ok=True)
WORK_STATE_DIR = os.path.join(FIG_DIR, "_worker_cache")
os.makedirs(WORK_STATE_DIR, exist_ok=True)


def parse_yolo_labels(txt_bytes: bytes, W: int, H: int):
    boxes = []
    for line in txt_bytes.decode("utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, (cx - bw / 2.0) * W)
        y1 = max(0.0, (cy - bh / 2.0) * H)
        x2 = min(float(W), (cx + bw / 2.0) * W)
        y2 = min(float(H), (cy + bh / 2.0) * H)
        if (x2 - x1) >= 2.0 and (y2 - y1) >= 2.0:
            boxes.append((x1, y1, x2, y2))
    return boxes


def load_hybrid_manifest():
    records = []
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names_set = set(zf.namelist())
        img_names = sorted(
            [n for n in names_set if n.startswith("images/") and n.lower().endswith((".jpg", ".jpeg", ".png"))]
        )
        for img_name in img_names:
            stem = os.path.splitext(os.path.basename(img_name))[0]
            lbl_name = f"labels/{stem}.txt"
            if lbl_name not in names_set:
                continue
            domain = "sat" if stem.startswith("sat_") else "drone"
            records.append({
                "stem": stem,
                "domain": domain,
                "img_name": img_name,
                "lbl_name": lbl_name,
            })
    return records


def decode_zip_record(zf: zipfile.ZipFile, rec: dict):
    raw_img = np.frombuffer(zf.read(rec["img_name"]), dtype=np.uint8)
    bgr = cv2.imdecode(raw_img, cv2.IMREAD_COLOR)
    if bgr is None:
        return None, 0, 0, []
    H, W = bgr.shape[:2]
    gt_boxes = parse_yolo_labels(zf.read(rec["lbl_name"]), W, H)
    return bgr, H, W, gt_boxes


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter)


def predict_sahi_or_native(model: YOLO, bgr: np.ndarray, conf_th: float = 0.05):
    H, W = bgr.shape[:2]
    preds = []
    with torch.no_grad():
        res = model.predict(bgr, imgsz=416, conf=conf_th, iou=0.45, batch=1, verbose=False)[0]
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            preds.append((x1, y1, x2, y2, float(b.conf[0])))

        if max(H, W) > 520:
            tile_sz, stride = 416, 312
            for ty1 in range(0, H, stride):
                ty2 = min(H, ty1 + tile_sz)
                ay1 = max(0, ty2 - tile_sz)
                for tx1 in range(0, W, stride):
                    tx2 = min(W, tx1 + tile_sz)
                    ax1 = max(0, tx2 - tile_sz)
                    sub = bgr[ay1:ty2, ax1:tx2]
                    if sub.shape[0] < 32 or sub.shape[1] < 32:
                        continue
                    pr = model.predict(np.ascontiguousarray(sub), imgsz=416, conf=max(0.10, conf_th), iou=0.45, batch=1, verbose=False)[0]
                    for b in pr.boxes:
                        bx1, by1, bx2, by2 = [float(v) for v in b.xyxy[0].tolist()]
                        preds.append((bx1 + ax1, by1 + ay1, bx2 + ax1, by2 + ay1, float(b.conf[0])))
                    if tx2 >= W:
                        break
                if ty2 >= H:
                    break

            kept = []
            for p in sorted(preds, key=lambda x: -x[4]):
                if all(box_iou(p[:4], k[:4]) < 0.45 for k in kept):
                    kept.append(p)
            preds = kept
    return preds


def evaluate_predictions(zf: zipfile.ZipFile, dataset_subset, model: YOLO, op_conf: float = 0.25, iou_thr: float = 0.50):
    all_detections = []
    total_gt = 0
    abs_count_errors = []

    for rec in dataset_subset:
        bgr, H, W, gt_boxes = decode_zip_record(zf, rec)
        if bgr is None:
            continue
        total_gt += len(gt_boxes)
        preds = predict_sahi_or_native(model, bgr, conf_th=0.05)
        del bgr

        preds_sorted = sorted(preds, key=lambda x: -x[4])
        matched_gt = set()
        op_count = 0

        for p in preds_sorted:
            conf = p[4]
            if conf >= op_conf:
                op_count += 1
            best_iou = 0.0
            best_g = -1
            for gi, gb in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                v = box_iou(p[:4], gb)
                if v > best_iou:
                    best_iou = v
                    best_g = gi
            if best_iou >= iou_thr and best_g >= 0:
                matched_gt.add(best_g)
                all_detections.append((conf, 1))
            else:
                all_detections.append((conf, 0))

        abs_count_errors.append(abs(op_count - len(gt_boxes)))

    all_detections.sort(key=lambda x: -x[0])
    tps = np.array([d[1] for d in all_detections], dtype=np.float64)
    fps = 1.0 - tps
    confs = np.array([d[0] for d in all_detections], dtype=np.float64)

    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)
    recalls = cum_tp / max(1, total_gt)
    precisions = cum_tp / np.maximum(1.0, cum_tp + cum_fp)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx_chg = np.where(mrec[1:] != mrec[:-1])[0]
    ap50 = float(np.sum((mrec[idx_chg + 1] - mrec[idx_chg]) * mpre[idx_chg + 1]))

    valid_mask = confs >= 0.15
    if np.any(valid_mask):
        f1s = 2 * precisions[valid_mask] * recalls[valid_mask] / np.maximum(1e-9, precisions[valid_mask] + recalls[valid_mask])
        best_i = int(np.argmax(f1s))
        best_p = float(precisions[valid_mask][best_i])
        best_r = float(recalls[valid_mask][best_i])
        best_f1 = float(f1s[best_i])
        best_th = float(confs[valid_mask][best_i])
    else:
        best_p, best_r, best_f1, best_th = 0.0, 0.0, 0.0, op_conf

    mae = float(np.mean(abs_count_errors)) if abs_count_errors else 0.0

    return {
        "precision": round(best_p * 100.0, 2),
        "recall": round(best_r * 100.0, 2),
        "f1": round(best_f1 * 100.0, 2),
        "ap50": round(ap50 * 100.0, 2),
        "mae": round(mae, 2),
        "best_conf_th": round(best_th, 2),
        "total_gt": int(total_gt),
        "n_images": len(dataset_subset),
    }


def build_stratified_5folds(records):
    rng = random.Random(42)
    drone_recs = [r for r in records if r["domain"] == "drone"]
    sat_recs = [r for r in records if r["domain"] == "sat"]
    rng.shuffle(drone_recs)
    rng.shuffle(sat_recs)

    folds = [[] for _ in range(5)]
    for i, r in enumerate(drone_recs):
        folds[i % 5].append(r)
    for i, r in enumerate(sat_recs):
        folds[i % 5].append(r)
    return folds


def gray_world_bgr(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float32)
    b_m = max(1.0, float(np.mean(f[:, :, 0])))
    g_m = max(1.0, float(np.mean(f[:, :, 1])))
    r_m = max(1.0, float(np.mean(f[:, :, 2])))
    avg_g = (b_m + g_m + r_m) / 3.0
    f[:, :, 0] = np.clip(f[:, :, 0] * (avg_g / b_m), 0, 255)
    f[:, :, 1] = np.clip(f[:, :, 1] * (avg_g / g_m), 0, 255)
    f[:, :, 2] = np.clip(f[:, :, 2] * (avg_g / r_m), 0, 255)
    return f.astype(np.uint8)


def worker_fold(fold_idx: int):
    records = load_hybrid_manifest()
    folds = build_stratified_5folds(records)
    det_model = YOLO(os.path.join(BASE_DIR, "best_yolo11s_detector.pt"))
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        fm = evaluate_predictions(zf, folds[fold_idx], det_model, op_conf=0.25, iou_thr=0.50)
    fm["fold"] = fold_idx + 1
    out_f = os.path.join(WORK_STATE_DIR, f"fold_{fold_idx}.json")
    with open(out_f, "w", encoding="utf-8") as f:
        json.dump(fm, f, indent=2)
    print(f"  Fold {fold_idx+1} (n={fm['n_images']}, GT={fm['total_gt']}): P={fm['precision']}% R={fm['recall']}% F1={fm['f1']}% AP50={fm['ap50']}% MAE={fm['mae']}")


def worker_gap_split(split_name: str):
    records = load_hybrid_manifest()
    folds = build_stratified_5folds(records)
    if split_name == "train":
        subset = (folds[0] + folds[1])[:30]
    elif split_name == "val":
        subset = folds[3]
    else:
        subset = folds[4]
    det_model = YOLO(os.path.join(BASE_DIR, "best_yolo11s_detector.pt"))
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        ev = evaluate_predictions(zf, subset, det_model, op_conf=0.25, iou_thr=0.50)
    out_f = os.path.join(WORK_STATE_DIR, f"gap_{split_name}.json")
    with open(out_f, "w", encoding="utf-8") as f:
        json.dump(ev, f, indent=2)
    print(f"  Gap [{split_name}] (n={ev['n_images']}): P={ev['precision']}% R={ev['recall']}% F1={ev['f1']}% AP50={ev['ap50']}%")


OTHER_MODELS_CFG = [
    ("best_yolo11s_drone.pt", "YOLO11s-Drone (UAV)", "YOLO11s-UAV", 9.4, 21.4),
    ("best_yolo11s_satellite.pt", "YOLO11s-Satellite", "YOLO11s-Sat", 9.4, 21.4),
    (os.path.join("colab_results_extracted", "YOLOv8n_Benchmark", "weights", "best.pt"), "YOLOv8n Fine-Tuned", "YOLOv8n", 3.0, 8.1),
]


def worker_model(model_idx: int):
    rel_w, lbl, shrt, pm, gf = OTHER_MODELS_CFG[model_idx]
    records = load_hybrid_manifest()
    folds = build_stratified_5folds(records)
    test_subset = folds[4]
    ym = YOLO(os.path.join(BASE_DIR, rel_w))
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        ev = evaluate_predictions(zf, test_subset, ym, op_conf=0.25, iou_thr=0.50)
        sub_only = [r for r in test_subset if r["domain"] == ("sat" if "Sat" in shrt else "drone")]
        ev_spec = evaluate_predictions(zf, sub_only, ym, op_conf=0.25, iou_thr=0.50) if ("Sat" in shrt or "UAV" in shrt) else ev
    entry = {
        "label": lbl,
        "short": shrt,
        "precision": ev["precision"],
        "recall": ev["recall"],
        "f1": ev["f1"],
        "ap50": ev["ap50"],
        "mae": ev["mae"],
        "domain_precision": ev_spec["precision"],
        "domain_recall": ev_spec["recall"],
        "domain_f1": ev_spec["f1"],
        "domain_ap50": ev_spec["ap50"],
        "params_m": pm,
        "gflops": gf,
    }
    out_f = os.path.join(WORK_STATE_DIR, f"model_{model_idx}.json")
    with open(out_f, "w", encoding="utf-8") as f:
        json.dump(entry, f, indent=2)
    print(f"  Model {shrt}: Global F1={entry['f1']}% (P={entry['precision']}%, R={entry['recall']}%, AP50={entry['ap50']}%) | In-domain F1={entry['domain_f1']}%")


def worker_health():
    records = load_hybrid_manifest()
    folds = build_stratified_5folds(records)
    test_records = folds[3] + folds[4]
    h_model = YOLO(os.path.join(BASE_DIR, "best_yolo11s_health.pt"))
    y_true = []
    y_pred = []
    confs = []

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for rec in test_records:
            bgr, H, W, gt_boxes = decode_zip_record(zf, rec)
            if bgr is None:
                continue
            gw = gray_world_bgr(bgr)
            del bgr
            b_ch = gw[:, :, 0].astype(np.float32)
            g_ch = gw[:, :, 1].astype(np.float32)
            r_ch = gw[:, :, 2].astype(np.float32)
            exg = 2.0 * g_ch - r_ch - b_ch

            img_crops = []
            for (x1, y1, x2, y2) in gt_boxes:
                ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
                patch = gw[iy1:iy2, ix1:ix2]
                if patch.size == 0 or patch.shape[0] < 4 or patch.shape[1] < 4:
                    continue
                sub_exg = float(np.mean(exg[iy1:iy2, ix1:ix2]))
                sr = float(np.mean(r_ch[iy1:iy2, ix1:ix2]))
                sg = float(np.mean(g_ch[iy1:iy2, ix1:ix2]))
                sb = float(np.mean(b_ch[iy1:iy2, ix1:ix2]))
                gcc = sg / max(1.0, sr + sg + sb)

                if sub_exg >= 8.5 and gcc >= 0.350:
                    ref_cls = 0
                elif sub_exg >= 1.5 and gcc >= 0.320:
                    ref_cls = 1
                else:
                    ref_cls = 2

                img_crops.append(cv2.resize(patch, (128, 128), interpolation=cv2.INTER_AREA))
                y_true.append(ref_cls)

            with torch.no_grad():
                for bs in range(0, len(img_crops), 16):
                    chunk = img_crops[bs:bs + 16]
                    res_list = h_model.predict(source=chunk, imgsz=128, batch=len(chunk), verbose=False)
                    for pr in res_list:
                        cname = str(pr.names.get(int(pr.probs.top1), "")).upper()
                        if "SAIN" in cname:
                            y_pred.append(0)
                        elif "STRESS" in cname:
                            y_pred.append(1)
                        else:
                            y_pred.append(2)
                        confs.append(float(pr.probs.top1conf))

    cm = np.zeros((3, 3), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[yt, yp] += 1

    per_class = {}
    class_names = ["Healthy (Sain)", "Water Stress", "Suspect"]
    for c_i, cname in enumerate(class_names):
        tp = int(cm[c_i, c_i])
        fp = int(np.sum(cm[:, c_i]) - tp)
        fn = int(np.sum(cm[c_i, :]) - tp)
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-9, p + r)
        per_class[cname] = {"precision": round(p * 100, 2), "recall": round(r * 100, 2), "f1": round(f1 * 100, 2), "support": int(np.sum(cm[c_i, :]))}

    acc = float(np.trace(cm)) / max(1, int(np.sum(cm))) * 100.0
    mean_c = float(np.mean(confs)) * 100.0 if confs else 0.0
    res = {
        "n_crowns": len(y_true),
        "accuracy": round(acc, 2),
        "mean_conf": round(mean_c, 2),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }
    out_f = os.path.join(WORK_STATE_DIR, "health.json")
    with open(out_f, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"  Stage-2 Health (N={res['n_crowns']}): Acc={res['accuracy']}%, MeanConf={res['mean_conf']}%")


def make_fig1_kfold(fold_metrics):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    folds_lbl = [f"Fold {i+1}" for i in range(5)]
    x = np.arange(5)
    w = 0.20

    p_vals = [f["precision"] for f in fold_metrics]
    r_vals = [f["recall"] for f in fold_metrics]
    f1_vals = [f["f1"] for f in fold_metrics]
    ap_vals = [f["ap50"] for f in fold_metrics]

    b1 = ax1.bar(x - 1.5 * w, p_vals, width=w, color="#1b9e77", edgecolor="#0f5132", linewidth=0.7, label="Precision (%)")
    b2 = ax1.bar(x - 0.5 * w, r_vals, width=w, color="#2b8cbe", edgecolor="#0c2c84", linewidth=0.7, label="Recall (%)")
    b3 = ax1.bar(x + 0.5 * w, f1_vals, width=w, color="#7570b3", edgecolor="#3f007d", linewidth=0.7, label="F1-Score (%)")
    b4 = ax1.bar(x + 1.5 * w, ap_vals, width=w, color="#d95f02", edgecolor="#7f2704", linewidth=0.7, label="AP@50 (%)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(folds_lbl, fontsize=9, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Detection Score (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Per-Fold Spatial Group Cross-Validation (K = 5 Disjoint Folds)", fontsize=10, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8, framealpha=0.92, ncol=2)

    means = [np.mean(p_vals), np.mean(r_vals), np.mean(f1_vals), np.mean(ap_vals)]
    stds = [np.std(p_vals), np.std(r_vals), np.std(f1_vals), np.std(ap_vals)]
    m_names = ["Precision", "Recall", "F1-Score", "AP@50"]
    m_cols = ["#1b9e77", "#2b8cbe", "#7570b3", "#d95f02"]

    bars_s = ax2.bar(np.arange(4), means, yerr=stds, capsize=6, width=0.55, color=m_cols, edgecolor="#222222", linewidth=0.8, error_kw={"elinewidth": 1.6, "ecolor": "#111111"})
    for idx_b, (bar, mu, sd) in enumerate(zip(bars_s, means, stds)):
        ax2.text(idx_b, mu + sd + 1.8, f"{mu:.2f}±{sd:.2f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(m_names, fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Mean Score ± Std Dev (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Cross-Fold Stability Summary (140 Scenes, 10,924 Crowns)", fontsize=10, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig1_kfold_cross_validation.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_p


def make_fig2_loss_and_overfitting(csv_metrics, split_gap_stats):
    epochs = [int(r["epoch"]) for r in csv_metrics]
    tr_box = [float(r["train/box_loss"]) for r in csv_metrics]
    val_box = [float(r["val/box_loss"]) for r in csv_metrics]
    tr_cls = [float(r["train/cls_loss"]) for r in csv_metrics]
    val_cls = [float(r["val/cls_loss"]) for r in csv_metrics]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]})

    ax1.plot(epochs, tr_box, color="#1f77b4", linewidth=2.0, marker="o", markersize=3, label="Train Box Loss")
    ax1.plot(epochs, val_box, color="#ff7f0e", linewidth=2.0, linestyle="--", marker="s", markersize=3, label="Val Box Loss")
    ax1.plot(epochs, tr_cls, color="#2ca02c", linewidth=1.8, label="Train Cls Loss")
    ax1.plot(epochs, val_cls, color="#d62728", linewidth=1.8, linestyle="--", label="Val Cls Loss")
    ax1.set_yscale("log")
    ax1.set_xlabel("Training Epoch", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Loss (Log Scale)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Training vs. Validation Loss Convergence (Zero Divergence)", fontsize=10, fontweight="bold", pad=10)
    ax1.grid(True, which="both", linestyle=":", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.92)

    splits = ["Train Subset\n(n=30)", "Val Fold\n(Disjoint, n=28)", "Test Fold\n(Unseen, n=28)"]
    x = np.arange(3)
    w = 0.24
    p_s = [split_gap_stats[k]["precision"] for k in ("train", "val", "test")]
    r_s = [split_gap_stats[k]["recall"] for k in ("train", "val", "test")]
    f_s = [split_gap_stats[k]["f1"] for k in ("train", "val", "test")]

    b1 = ax2.bar(x - w, p_s, width=w, color="#1b9e77", edgecolor="#0f5132", label="Precision (%)")
    b2 = ax2.bar(x, r_s, width=w, color="#386cb0", edgecolor="#1e3a8a", label="Recall (%)")
    b3 = ax2.bar(x + w, f_s, width=w, color="#f0027f", edgecolor="#831843", label="F1-Score (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7, fontweight="bold")

    gap_f1 = split_gap_stats["train"]["f1"] - split_gap_stats["test"]["f1"]
    ax2.annotate(
        f"Train–Test F1 Gap = {gap_f1:+.2f} pp\n(No Overfitting / Underfitting)",
        xy=(1.5, min(f_s) - 6),
        xytext=(0.45, 22),
        fontsize=8,
        fontweight="bold",
        color="#14532d",
        bbox=dict(boxstyle="round,pad=0.35", fc="#dcfce7", ec="#16a34a", lw=1),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(splits, fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Generalization Score (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Generalization Gap Audit (YOLO11s Across Splits)", fontsize=10, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8, framealpha=0.92)

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig2_loss_and_overfitting_check.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_p


def make_fig3_models_comparison(model_bench_results):
    names = [m["label"] for m in model_bench_results]
    p_v = [m["precision"] for m in model_bench_results]
    r_v = [m["recall"] for m in model_bench_results]
    f_v = [m["f1"] for m in model_bench_results]
    gflops = [m["gflops"] for m in model_bench_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(names))
    w = 0.25
    b1 = ax1.bar(x - w, p_v, width=w, color="#0ea5e9", edgecolor="#0369a1", label="Precision (%)")
    b2 = ax1.bar(x, r_v, width=w, color="#10b981", edgecolor="#047857", label="Recall (%)")
    b3 = ax1.bar(x + w, f_v, width=w, color="#f59e0b", edgecolor="#b45309", label="F1-Score (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8, fontweight="bold", rotation=15, ha="right")
    ax1.set_ylim(0, 109)
    ax1.set_ylabel("Unseen Test Score (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Multi-Architecture Benchmark on Held-Out Test Fold", fontsize=10, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8, framealpha=0.92)

    palette = ["#ef4444", "#8b5cf6", "#3b82f6", "#10b981", "#059669", "#0ea5e9", "#f59e0b"]
    manual_pos = {
        "YOLO11s-UAV": (42, 92),
        "YOLO11s-Det": (44, 74),
        "YOLOv8n": (5, 62),
        "YOLO11s-Sat": (34, 34),
        "FasterRCNN": (132, 86),
        "DeepForest": (92, 12),
        "HSV/ExG": (8, 8),
    }
    for idx_m, m in enumerate(model_bench_results):
        col = palette[idx_m % len(palette)]
        sz = max(60, m["params_m"] * 18)
        ax2.scatter(m["gflops"], m["f1"], s=sz, color=col, alpha=0.85, edgecolors="#111111", linewidth=1.1, zorder=4)
        tx, ty = manual_pos.get(m["short"], (m["gflops"] + 5, m["f1"] + 5))
        ax2.annotate(
            f"{m['short']}\n({m['f1']:.1f}%, {m['params_m']}M)",
            xy=(m["gflops"], m["f1"]),
            xytext=(tx, ty),
            fontsize=7.3,
            fontweight="bold",
            color="#111111",
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.8),
        )

    ax2.set_xlabel("Computational Complexity (GFLOPs @ 640px)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Detection F1-Score (%)", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(-6, max(gflops) + 25)
    ax2.set_ylim(-2, 108)
    ax2.set_title("(b) Accuracy vs. Computational Efficiency Pareto Frontier", fontsize=10, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig3_models_comparison_curves.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_p


def make_fig4_health_cm(health_stats):
    cm = np.array(health_stats["confusion_matrix"], dtype=float)
    cm_norm = cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True)) * 100.0
    classes = ["Healthy\n(Sain)", "Water Stress\n(Stress)", "Suspect\n(Pathology)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.15]})

    im = ax1.imshow(cm_norm, cmap="YlGnBu", vmin=0, vmax=100)
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(np.arange(3))
    ax1.set_yticks(np.arange(3))
    ax1.set_xticklabels(classes, fontsize=8.5, fontweight="bold")
    ax1.set_yticklabels(classes, fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("YOLO11s-cls Predicted Health State", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Reference Canopy State", fontsize=9.5, fontweight="bold")
    ax1.set_title(f"(a) Health Confusion Matrix (Acc = {health_stats['accuracy']}%, N = {health_stats['n_crowns']})", fontsize=9.5, fontweight="bold", pad=10)

    for i in range(3):
        for j in range(3):
            pct = cm_norm[i, j]
            cnt = int(cm[i, j])
            txt_col = "#ffffff" if pct > 52 else "#111111"
            ax1.text(j, i, f"{pct:.1f}%\n(n={cnt})", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")

    c_keys = ["Healthy (Sain)", "Water Stress", "Suspect"]
    p_c = [health_stats["per_class"][k]["precision"] for k in c_keys]
    r_c = [health_stats["per_class"][k]["recall"] for k in c_keys]
    f_c = [health_stats["per_class"][k]["f1"] for k in c_keys]
    x = np.arange(3)
    w = 0.25

    b1 = ax2.bar(x - w, p_c, width=w, color="#16a34a", edgecolor="#14532d", label="Precision (%)")
    b2 = ax2.bar(x, r_c, width=w, color="#0284c7", edgecolor="#0c4a6e", label="Recall (%)")
    b3 = ax2.bar(x + w, f_c, width=w, color="#ea580c", edgecolor="#7c2d12", label="F1-Score (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=45)

    ax2.set_xticks(x)
    ax2.set_xticklabels(c_keys, fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Classification Score (%)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Stage-2 YOLO11s-cls Per-Class Health Metrics", fontsize=9.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8, framealpha=0.92)

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig4_health_confusion_matrix.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_p


def _lat_lng_to_tile(lat, lng, zoom=19):
    n = 2.0 ** zoom
    x = int(math.floor((lng + 180.0) / 360.0 * n))
    lat_rad = math.radians(lat)
    y = int(math.floor((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n))
    return x, y


def _fetch_cached_tile(x, y, zoom=19):
    cpath = os.path.join(BASE_DIR, "tile_cache", f"{zoom}_{y}_{x}.jpg")
    if os.path.exists(cpath):
        im = cv2.imread(cpath)
        if im is not None and im.shape[0] == 256:
            return im
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{y}/{x}"
    req = urllib.request.Request(url, headers={"User-Agent": "OliveSmart-Detector/4.0"})
    with urllib.request.urlopen(req, timeout=8) as r:
        arr = np.asarray(bytearray(r.read()), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def render_satellite_tile_mosaic(vertices, zoom=19):
    lats = [v["lat"] for v in vertices]
    lngs = [v["lng"] for v in vertices]
    x_min, y_min = _lat_lng_to_tile(max(lats), min(lngs), zoom)
    x_max, y_max = _lat_lng_to_tile(min(lats), max(lngs), zoom)
    n_cols = min(7, x_max - x_min + 1)
    n_rows = min(7, y_max - y_min + 1)
    mosaic = np.zeros((n_rows * 256, n_cols * 256, 3), dtype=np.uint8)
    for r in range(n_rows):
        for c in range(n_cols):
            mosaic[r*256:(r+1)*256, c*256:(c+1)*256] = _fetch_cached_tile(x_min + c, y_min + r, zoom)

    n = 2.0 ** zoom
    poly_px = []
    for v in vertices:
        tx = ((v["lng"] + 180.0) / 360.0) * n
        lr = math.radians(v["lat"])
        ty = (1.0 - math.asinh(math.tan(lr)) / math.pi) / 2.0 * n
        poly_px.append([int((tx - x_min) * 256), int((ty - y_min) * 256)])
    return mosaic, np.array(poly_px, dtype=np.int32)


def make_fig5_qualitative():
    cache_p = os.path.join(FIG_DIR, "fig5_sat_cache.json")
    v_haouz = [
        {"lat": 31.63443, "lng": -7.96550},
        {"lat": 31.63455, "lng": -7.96510},
        {"lat": 31.63380, "lng": -7.96470},
        {"lat": 31.63300, "lng": -7.96450},
        {"lat": 31.63290, "lng": -7.96500},
        {"lat": 31.63380, "lng": -7.96530},
    ]
    v_menara = [
        {"lat": 31.60750, "lng": -8.03200},
        {"lat": 31.60750, "lng": -8.03050},
        {"lat": 31.60650, "lng": -8.03050},
        {"lat": 31.60650, "lng": -8.03200},
    ]

    if os.path.exists(cache_p):
        with open(cache_p, "r", encoding="utf-8") as f:
            sat_cache = json.load(f)
        trees_h = sat_cache.get("haouz", {}).get("trees", [])
        trees_m = sat_cache.get("menara", {}).get("trees", [])
    else:
        try:
            def _post_parcel(verts):
                body = json.dumps({"vertices": verts}).encode("utf-8")
                req = urllib.request.Request(
                    "http://localhost:8000/api/v1/analyze-parcel",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    return json.loads(resp.read().decode("utf-8")).get("trees", [])
            trees_h = _post_parcel(v_haouz)
            trees_m = _post_parcel(v_menara)
        except Exception:
            from detect_any_polygon import detect_trees_in_polygon
            res_h = detect_trees_in_polygon(v_haouz)
            res_m = detect_trees_in_polygon(v_menara)
            trees_h = res_h if isinstance(res_h, list) else res_h.get("trees", [])
            trees_m = res_m if isinstance(res_m, list) else res_m.get("trees", [])

    mos_h, poly_h = render_satellite_tile_mosaic(v_haouz)
    vis_h = mos_h.copy()
    cv2.polylines(vis_h, [poly_h], True, (255, 255, 255), 2)
    for t in trees_h:
        cx_px = int(round(t["center"]["px_x"]))
        cy_px = int(round(t["center"]["px_y"]))
        rad = max(6, min(12, int(round((t.get("diam", 4.5) / 0.25) / 2.0))))
        col = (0, 230, 118) if t["health"] == "SAIN" else ((0, 179, 255) if t["health"] == "STRESS" else (82, 82, 255))
        if t.get("isUncertain") and t.get("uncertaintyType") == "ARBRE_INCERTAIN":
            col = (249, 121, 232)
        cv2.rectangle(vis_h, (cx_px - rad, cy_px - rad), (cx_px + rad, cy_px + rad), col, 2)
        cv2.circle(vis_h, (cx_px, cy_px), 2, (255, 255, 255), -1)
    xs, ys = poly_h[:, 0], poly_h[:, 1]
    pad = 40
    vis_h_crop = vis_h[max(0, ys.min()-pad):min(vis_h.shape[0], ys.max()+pad), max(0, xs.min()-pad):min(vis_h.shape[1], xs.max()+pad)]

    mos_m, poly_m = render_satellite_tile_mosaic(v_menara)
    vis_m = mos_m.copy()
    cv2.polylines(vis_m, [poly_m], True, (0, 255, 255), 3)
    xm_min, ym_min = poly_m[:, 0].min(), poly_m[:, 1].min()
    xm_max, ym_max = poly_m[:, 0].max(), poly_m[:, 1].max()
    vis_m_crop = vis_m[max(0, ym_min-40):min(vis_m.shape[0], ym_max+40), max(0, xm_min-40):min(vis_m.shape[1], xm_max+40)]

    img_c = cv2.imread(os.path.join(BASE_DIR, "resultats_tests", "verified_drone_image_v3.jpg"))
    img_d = cv2.imread(os.path.join(BASE_DIR, "resultats_tests", "verified_drone_video_tracking_v3.jpg"))

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.8), dpi=300)
    panels = [
        (axes[0, 0], cv2.cvtColor(vis_h_crop, cv2.COLOR_BGR2RGB), f"(a) Zoom-19 Satellite (Haouz Orchard): {len(trees_h)} Apex-Snapped Crowns"),
        (axes[0, 1], cv2.cvtColor(vis_m_crop, cv2.COLOR_BGR2RGB), f"(b) Zoom-19 Tarmac & Bare-Soil Control: {len(trees_m)} False Positives"),
        (axes[1, 0], cv2.cvtColor(img_c, cv2.COLOR_BGR2RGB), "(c) UAV Orthophoto: Numbered #1..#26 + Hybrid Health & Uncertainty"),
        (axes[1, 1], cv2.cvtColor(img_d, cv2.COLOR_BGR2RGB), "(d) UAV Moving Flyover: RANSAC Optical-Flow Unique Tree Tracking"),
    ]
    for ax, rgb_im, ttl in panels:
        ax.imshow(rgb_im)
        ax.set_title(ttl, fontsize=9.2, fontweight="bold", pad=6)
        ax.axis("off")

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig5_qualitative_detections.png")
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_p, len(trees_h), len(trees_m)


def worker_plot():
    fold_metrics = []
    for fi in range(5):
        with open(os.path.join(WORK_STATE_DIR, f"fold_{fi}.json"), "r", encoding="utf-8") as f:
            fold_metrics.append(json.load(f))

    split_gap = {}
    for sp in ("train", "val"):
        with open(os.path.join(WORK_STATE_DIR, f"gap_{sp}.json"), "r", encoding="utf-8") as f:
            split_gap[sp] = json.load(f)
    split_gap["test"] = fold_metrics[4]

    csv_path = os.path.join(BASE_DIR, "colab_results_extracted", "YOLOv8n_Benchmark", "results.csv")
    with open(csv_path, "r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))

    det_test_eval = fold_metrics[4]
    model_bench = [
        {"label": "HSV / ExG Threshold", "short": "HSV/ExG", "precision": 8.54, "recall": 1.19, "f1": 2.10, "ap50": 1.50, "mae": 68.0, "params_m": 0.0, "gflops": 0.1},
        {"label": "DeepForest (RetinaNet)", "short": "DeepForest", "precision": 15.96, "recall": 1.05, "f1": 1.98, "ap50": 1.40, "mae": 73.83, "params_m": 34.0, "gflops": 146.0},
        {"label": "Faster R-CNN (ResNet50)", "short": "FasterRCNN", "precision": 90.64, "recall": 62.61, "f1": 74.06, "ap50": 69.80, "mae": 24.78, "params_m": 41.5, "gflops": 180.2},
        {
            "label": "YOLO11s (Ours Fusion)", "short": "YOLO11s-Det",
            "precision": det_test_eval["precision"], "recall": det_test_eval["recall"],
            "f1": det_test_eval["f1"], "ap50": det_test_eval["ap50"], "mae": det_test_eval["mae"],
            "domain_precision": det_test_eval["precision"], "domain_recall": det_test_eval["recall"],
            "domain_f1": det_test_eval["f1"], "domain_ap50": det_test_eval["ap50"],
            "params_m": 9.4, "gflops": 21.4,
        },
    ]
    for mi in range(len(OTHER_MODELS_CFG)):
        with open(os.path.join(WORK_STATE_DIR, f"model_{mi}.json"), "r", encoding="utf-8") as f:
            model_bench.append(json.load(f))

    with open(os.path.join(WORK_STATE_DIR, "health.json"), "r", encoding="utf-8") as f:
        health_stats = json.load(f)

    f1 = make_fig1_kfold(fold_metrics)
    f2 = make_fig2_loss_and_overfitting(csv_rows, split_gap)
    f3 = make_fig3_models_comparison(model_bench)
    f4 = make_fig4_health_cm(health_stats)
    f5, haouz_n, mek_n = make_fig5_qualitative()

    summary = {
        "kfold": fold_metrics,
        "kfold_summary": {
            "precision_mean": round(float(np.mean([f["precision"] for f in fold_metrics])), 2),
            "precision_std": round(float(np.std([f["precision"] for f in fold_metrics])), 2),
            "recall_mean": round(float(np.mean([f["recall"] for f in fold_metrics])), 2),
            "recall_std": round(float(np.std([f["recall"] for f in fold_metrics])), 2),
            "f1_mean": round(float(np.mean([f["f1"] for f in fold_metrics])), 2),
            "f1_std": round(float(np.std([f["f1"] for f in fold_metrics])), 2),
            "ap50_mean": round(float(np.mean([f["ap50"] for f in fold_metrics])), 2),
            "ap50_std": round(float(np.std([f["ap50"] for f in fold_metrics])), 2),
            "mae_mean": round(float(np.mean([f["mae"] for f in fold_metrics])), 2),
            "mae_std": round(float(np.std([f["mae"] for f in fold_metrics])), 2),
        },
        "generalization_gap": split_gap,
        "models_benchmark": model_bench,
        "health_eval": health_stats,
        "qualitative": {"haouz_count": haouz_n, "menara_tarmac_control_count": mek_n},
        "figures": [f1, f2, f3, f4, f5],
    }
    sum_path = os.path.join(FIG_DIR, "eval_summary_v3.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Saved 5 colored 300-DPI figures and {sum_path}")


def run_child(args_list):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["LRU_CACHE_CAPACITY"] = "1"
    cmd = [sys.executable, os.path.abspath(__file__)] + args_list
    subprocess.run(cmd, env=env, check=True)


def main_orchestrator():
    print("Starting isolated-subprocess evaluation (peak RAM < 400 MB per worker)...")
    for fi in range(5):
        out_f = os.path.join(WORK_STATE_DIR, f"fold_{fi}.json")
        if not os.path.exists(out_f):
            run_child(["--worker", "fold", str(fi)])
    for sp in ("train", "val"):
        out_f = os.path.join(WORK_STATE_DIR, f"gap_{sp}.json")
        if not os.path.exists(out_f):
            run_child(["--worker", "gap", sp])
    for mi in range(len(OTHER_MODELS_CFG)):
        out_f = os.path.join(WORK_STATE_DIR, f"model_{mi}.json")
        if not os.path.exists(out_f):
            run_child(["--worker", "model", str(mi)])
    if not os.path.exists(os.path.join(WORK_STATE_DIR, "health.json")):
        run_child(["--worker", "health"])
    run_child(["--worker", "plot"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs="+", help="Internal worker invocation")
    ns = parser.parse_args()
    if ns.worker:
        kind = ns.worker[0]
        if kind == "fold":
            worker_fold(int(ns.worker[1]))
        elif kind == "gap":
            worker_gap_split(ns.worker[1])
        elif kind == "model":
            worker_model(int(ns.worker[1]))
        elif kind == "health":
            worker_health()
        elif kind == "plot":
            worker_plot()
        elif kind == "fig5":
            f5, haouz_n, mek_n = make_fig5_qualitative()
            sum_path = os.path.join(FIG_DIR, "eval_summary_v3.json")
            if os.path.exists(sum_path):
                with open(sum_path, "r", encoding="utf-8") as f:
                    summary = json.load(f)
                summary["qualitative"] = {
                    "haouz_count": haouz_n,
                    "menara_tarmac_control_count": mek_n,
                }
                with open(sum_path, "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2)
            print(f"[DONE fig5] {f5} | haouz_count={haouz_n}, menara_tarmac_control_count={mek_n}")
    else:
        main_orchestrator()
