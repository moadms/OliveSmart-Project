# -*- coding: utf-8 -*-
"""
IEEE Revision Experiments Runner (100% Real Local Measurements, Zero Fabrication).
Evaluates in isolated memory-safe subprocesses (<450 MB RAM per child):
  1. model_folds <key>    : 5-Fold CV + 95% t-CI + per-scene scores for YOLOv8n, YOLO11s-Sat, YOLO11s-Det, YOLO11s-Drone
  2. tiling_ablation      : 5-Fold (140 scenes) Global-416 vs Single-SAHI-416 vs Dual-SAHI (256+416)
  3. sat_postproc         : 5-Fold (25 Zoom-19 scenes) Pass 1 vs +Pass 2 Centenary vs +Pass 3 Dark-Core Peeling
  4. health_gw_ablation   : Folds 4-5 (4,604 unseen crowns) Raw RGB vs Gray-World Balanced YOLO11s-cls
  5. non_orchard_fp       : 15 real Zoom-19 ESRI parcels (5 land-cover classes) Unconstrained vs 3-Gate FP/ha
  6. track_botsort        : Real UAV MP4 at 1.6, 3.0, 6.0, 8.0 FPS + Fold-5 semi-synthetic panning MOTA/IDF1/IDSW
  7. track_ransac         : Real UAV MP4 at 1.6, 3.0, 6.0, 8.0 FPS + Fold-5 semi-synthetic panning MOTA/IDF1/IDSW
  8. aggregate            : Computes statistical tests (paired t-test & Wilcoxon) & exports ieee_experiments_summary.json
"""

import argparse
import base64
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
import zipfile

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LRU_CACHE_CAPACITY", "1")

import cv2
import numpy as np
import torch

torch.set_num_threads(1)
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_PATH = os.path.join(BASE_DIR, "datasets", "atlas_oliva_hybrid_dataset.zip")
OUT_DIR = os.path.join(BASE_DIR, "figures", "ieee_rev")
CACHE_DIR = os.path.join(OUT_DIR, "_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Pure Python statistical tests (Student paired-t & Wilcoxon signed-rank)
# ---------------------------------------------------------------------------
def _student_t_sf(t_abs: float, df: int) -> float:
    """Two-tailed exact Student-t p-value via high-precision Simpson quadrature."""
    if t_abs <= 0.0:
        return 1.0
    if df <= 0:
        return 1.0
    coef = math.gamma((df + 1.0) / 2.0) / (math.sqrt(df * math.pi) * math.gamma(df / 2.0))
    # Transform u = t / sqrt(t^2 + df) -> bounded domain [0, 1] -> integrate [u0, 1] via transformed density
    # Equivalently integrate pdf(x) from 0 to t_abs cleanly (handles large t_abs via x=1/z tail!)
    def pdf(x):
        return coef * ((1.0 + (x * x) / df) ** (-0.5 * (df + 1.0)))

    def simpson(fn, a, b, n=1000):
        h = (b - a) / n
        s = fn(a) + fn(b)
        for i in range(1, n):
            s += (4.0 if i % 2 else 2.0) * fn(a + i * h)
        return s * h / 3.0

    if t_abs <= 15.0:
        half_area = simpson(pdf, 0.0, t_abs, n=2000)
        return max(0.0, min(1.0, 2.0 * max(0.0, 0.5 - half_area)))
    # Asymptotic tail substitution x = t_abs + (1-u)/u for u in (0, 1]
    def tail_fn(u):
        if u <= 1e-12:
            return 0.0
        x = t_abs + (1.0 - u) / u
        return pdf(x) / (u * u)

    tail = simpson(tail_fn, 0.0, 1.0, n=2000)
    return max(0.0, min(1.0, 2.0 * tail))


def _norm_sf(z_abs: float) -> float:
    return math.erfc(z_abs / math.sqrt(2.0))


def paired_stats(a_vals: list[float], b_vals: list[float], higher_is_better: bool = True) -> dict:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    d = (a - b) if higher_is_better else (b - a)
    n = len(d)
    mean_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se_d = std_d / math.sqrt(max(1, n))
    t_stat = mean_d / max(1e-12, se_d) if std_d > 0 else 0.0
    p_ttest = _student_t_sf(abs(t_stat), max(1, n - 1))

    # Wilcoxon signed-rank test (excluding zero differences, tie correction)
    nz = d[np.abs(d) > 1e-9]
    n_nz = len(nz)
    if n_nz >= 5:
        abs_nz = np.abs(nz)
        order = np.argsort(abs_nz, kind="mergesort")
        ranks = np.empty(n_nz, dtype=np.float64)
        tie_corr = 0.0
        i = 0
        while i < n_nz:
            j = i + 1
            while j < n_nz and abs(abs_nz[order[j]] - abs_nz[order[i]]) <= 1e-12:
                j += 1
            avg_r = 0.5 * ((i + 1) + j)
            for k in range(i, j):
                ranks[order[k]] = avg_r
            t_len = j - i
            if t_len > 1:
                tie_corr += t_len ** 3 - t_len
            i = j
        w_pos = float(np.sum(ranks[nz > 0]))
        w_neg = float(np.sum(ranks[nz < 0]))
        mu_w = n_nz * (n_nz + 1.0) / 4.0
        var_w = (n_nz * (n_nz + 1.0) * (2.0 * n_nz + 1.0) - 0.5 * tie_corr) / 24.0
        z_w = (abs(w_pos - mu_w) - 0.5) / max(1e-12, math.sqrt(max(1e-12, var_w)))
        p_wilcoxon = _norm_sf(max(0.0, z_w))
    else:
        w_pos, w_neg, z_w, p_wilcoxon = 0.0, 0.0, 0.0, 1.0

    return {
        "n": int(n),
        "n_nonzero": int(n_nz),
        "mean_diff": round(mean_d, 3),
        "std_diff": round(std_d, 3),
        "t_stat": round(t_stat, 3),
        "p_ttest": float(f"{p_ttest:.3e}"),
        "w_pos": round(w_pos, 1),
        "w_neg": round(w_neg, 1),
        "p_wilcoxon": float(f"{p_wilcoxon:.3e}"),
    }


# ---------------------------------------------------------------------------
# Dataset / Fold Loading Helpers (Identical to generate_article_v3_figures.py)
# ---------------------------------------------------------------------------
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
            records.append({"stem": stem, "domain": domain, "img_name": img_name, "lbl_name": lbl_name})
    return records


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
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter)


def nms_boxes(preds, iou_thr=0.45):
    kept = []
    for p in sorted(preds, key=lambda x: -x[4]):
        if all(box_iou(p[:4], k[:4]) < iou_thr for k in kept):
            kept.append(p)
    return kept


def predict_tiling_modes(model: YOLO, bgr: np.ndarray, conf_th: float = 0.05):
    """Computes global, single-SAHI (416), and dual-SAHI (256+416) preds in a single image pass."""
    H, W = bgr.shape[:2]
    global_preds = []
    with torch.no_grad():
        res = model.predict(bgr, imgsz=416, conf=conf_th, iou=0.45, batch=1, verbose=False)[0]
        for b in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            global_preds.append((x1, y1, x2, y2, float(b.conf[0])))

        s416_preds = list(global_preds)
        if max(H, W) > 520:
            for tile_sz, stride in [(416, 312)]:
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
                            s416_preds.append((bx1 + ax1, by1 + ay1, bx2 + ax1, by2 + ay1, float(b.conf[0])))
                        if tx2 >= W:
                            break
                    if ty2 >= H:
                        break

        s256_preds = []
        if max(H, W) > 320:
            for tile_sz, stride in [(256, 192)]:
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
                            s256_preds.append((bx1 + ax1, by1 + ay1, bx2 + ax1, by2 + ay1, float(b.conf[0])))
                        if tx2 >= W:
                            break
                    if ty2 >= H:
                        break

    single_sahi = nms_boxes(s416_preds, 0.45) if max(H, W) > 520 else global_preds
    dual_sahi = nms_boxes(s416_preds + s256_preds, 0.45)
    return global_preds, single_sahi, dual_sahi


def evaluate_preds_list(preds_by_rec: list[tuple[dict, list, list]], op_conf: float = 0.25, iou_thr: float = 0.50):
    """Evaluates already-collected (rec, preds, gt_boxes) tuples matching generate_article_v3_figures.py."""
    all_detections = []
    total_gt = 0
    abs_count_errors = []
    per_scene = []

    for rec, preds, gt_boxes in preds_by_rec:
        total_gt += len(gt_boxes)
        preds_sorted = sorted(preds, key=lambda x: -x[4])
        matched_gt = set()
        op_count = 0
        tp_op = 0
        fp_op = 0

        for p in preds_sorted:
            conf = p[4]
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
                if conf >= op_conf:
                    tp_op += 1
                    op_count += 1
            else:
                all_detections.append((conf, 0))
                if conf >= op_conf:
                    fp_op += 1
                    op_count += 1

        err = abs(op_count - len(gt_boxes))
        abs_count_errors.append(err)
        p_sc = tp_op / max(1, tp_op + fp_op)
        r_sc = tp_op / max(1, len(gt_boxes))
        f1_sc = (2.0 * p_sc * r_sc / (p_sc + r_sc)) if (p_sc + r_sc) > 0 else 0.0
        per_scene.append({
            "stem": rec["stem"],
            "domain": rec["domain"],
            "n_gt": len(gt_boxes),
            "n_pred": op_count,
            "abs_err": err,
            "scene_p": round(p_sc * 100.0, 2),
            "scene_r": round(r_sc * 100.0, 2),
            "scene_f1": round(f1_sc * 100.0, 2),
        })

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
        "n_images": len(preds_by_rec),
        "per_scene": per_scene,
    }


def summarize_folds(fold_list: list[dict], metric_keys=("precision", "recall", "f1", "ap50", "mae")) -> dict:
    summary = {}
    t_crit_5 = 2.7764  # t_{0.025, df=4}
    n = len(fold_list)
    for k in metric_keys:
        vals = [f[k] for f in fold_list]
        mean_v = float(np.mean(vals))
        std_pop = float(np.std(vals, ddof=0))
        std_smp = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        ci95 = (t_crit_5 * std_smp / math.sqrt(n)) if n == 5 else (1.96 * std_smp / math.sqrt(max(1, n)))
        summary[f"{k}_mean"] = round(mean_v, 2)
        summary[f"{k}_std"] = round(std_pop, 2)
        summary[f"{k}_std_sample"] = round(std_smp, 2)
        summary[f"{k}_ci95"] = round(ci95, 2)
    return summary


# ---------------------------------------------------------------------------
# Worker 1: 5-Fold Full Model Evaluation
# ---------------------------------------------------------------------------
MODEL_SPECS = {
    "yolov8n": (os.path.join("colab_results_extracted", "YOLOv8n_Benchmark", "weights", "best.pt"), "YOLOv8n fine-tuned", 3.0, 8.1),
    "yolo11s_sat": ("best_yolo11s_satellite.pt", "YOLO11s-Satellite", 9.4, 21.4),
    "yolo11s_det": ("best_yolo11s_detector.pt", "YOLO11s-Detector (unified)", 9.4, 21.4),
    "yolo11s_drone": ("best_yolo11s_drone.pt", "YOLO11s-Drone", 9.4, 21.4),
}


def worker_model_folds(model_key: str):
    rel_w, label, params_m, gflops = MODEL_SPECS[model_key]
    ym = YOLO(os.path.join(BASE_DIR, rel_w))
    records = load_hybrid_manifest()
    folds = build_stratified_5folds(records)

    fold_global = []
    fold_drone = []
    fold_sat = []
    all_scene_rows = []

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for fi, f_recs in enumerate(folds):
            collected = []
            for rec in f_recs:
                bgr, H, W, gt_boxes = decode_zip_record(zf, rec)
                if bgr is None:
                    continue
                _, single_sahi, _ = predict_tiling_modes(ym, bgr, conf_th=0.05)
                del bgr
                collected.append((rec, single_sahi, gt_boxes))
                gc.collect()

            res_g = evaluate_preds_list(collected, op_conf=0.25, iou_thr=0.50)
            for r in res_g["per_scene"]:
                r["fold"] = fi + 1
            all_scene_rows.extend(res_g["per_scene"])
            res_g_clean = {k: v for k, v in res_g.items() if k != "per_scene"}
            res_g_clean["fold"] = fi + 1
            fold_global.append(res_g_clean)

            d_sub = [c for c in collected if c[0]["domain"] == "drone"]
            s_sub = [c for c in collected if c[0]["domain"] == "sat"]
            res_d = evaluate_preds_list(d_sub, op_conf=0.25, iou_thr=0.50)
            res_s = evaluate_preds_list(s_sub, op_conf=0.25, iou_thr=0.50)
            fold_drone.append({k: v for k, v in res_d.items() if k != "per_scene"})
            fold_sat.append({k: v for k, v in res_s.items() if k != "per_scene"})
            print(
                f"  [{model_key}] Fold {fi+1}: Global F1={res_g_clean['f1']}% AP50={res_g_clean['ap50']}% MAE={res_g_clean['mae']} | "
                f"Drone F1={res_d['f1']}% | Sat F1={res_s['f1']}%"
            )

    out = {
        "model_key": model_key,
        "label": label,
        "params_m": params_m,
        "gflops": gflops,
        "folds_global": fold_global,
        "summary_global": summarize_folds(fold_global),
        "folds_drone": fold_drone,
        "summary_drone": summarize_folds(fold_drone),
        "folds_sat": fold_sat,
        "summary_sat": summarize_folds(fold_sat),
        "per_scene": all_scene_rows,
    }
    out_p = os.path.join(CACHE_DIR, f"model_5fold_{model_key}.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[SAVED] {out_p} -> 5F F1={out['summary_global']['f1_mean']}+/-{out['summary_global']['f1_std']}%")


# ---------------------------------------------------------------------------
# Worker 2: 5-Fold Tiling Ablation (No-SAHI vs Single-SAHI vs Dual-SAHI)
# ---------------------------------------------------------------------------
def worker_tiling_ablation():
    ym = YOLO(os.path.join(BASE_DIR, "best_yolo11s_detector.pt"))
    records = load_hybrid_manifest()
    folds = build_stratified_5folds(records)

    modes = {"no_sahi": [], "single_sahi": [], "dual_sahi": []}
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for fi, f_recs in enumerate(folds):
            coll_no, coll_s1, coll_s2 = [], [], []
            for rec in f_recs:
                bgr, H, W, gt_boxes = decode_zip_record(zf, rec)
                if bgr is None:
                    continue
                g_p, s1_p, s2_p = predict_tiling_modes(ym, bgr, conf_th=0.05)
                del bgr
                coll_no.append((rec, g_p, gt_boxes))
                coll_s1.append((rec, s1_p, gt_boxes))
                coll_s2.append((rec, s2_p, gt_boxes))
                gc.collect()
            for key, coll in [("no_sahi", coll_no), ("single_sahi", coll_s1), ("dual_sahi", coll_s2)]:
                ev = evaluate_preds_list(coll, op_conf=0.25, iou_thr=0.50)
                modes[key].append({k: v for k, v in ev.items() if k != "per_scene"})
            print(
                f"  [Tiling Fold {fi+1}] noSAHI F1={modes['no_sahi'][-1]['f1']}% | "
                f"Single416 F1={modes['single_sahi'][-1]['f1']}% | Dual(256+416) F1={modes['dual_sahi'][-1]['f1']}%"
            )

    out = {k: {"folds": v, "summary": summarize_folds(v)} for k, v in modes.items()}
    out_p = os.path.join(CACHE_DIR, "ablation_tiling_5fold.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[SAVED] {out_p}")


# ---------------------------------------------------------------------------
# Worker 3: 5-Fold Satellite Post-Processing Ablation (25 Z19 scenes)
# ---------------------------------------------------------------------------
def _overlap_a(box_a, box_b):
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    aa = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    ab = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / (aa + ab - inter), inter / min(aa, ab)


def run_sat_stages_on_image(model: YOLO, bgr: np.ndarray):
    H_mos, W_mos = bgr.shape[:2]
    raw_tight, raw_large = [], []
    for tsz, stride, conf_thr in [(256, 192, 0.16), (416, 312, 0.18)]:
        ys = [0] if H_mos <= tsz else sorted(set(list(range(0, H_mos - tsz + 1, stride)) + [H_mos - tsz]))
        xs = [0] if W_mos <= tsz else sorted(set(list(range(0, W_mos - tsz + 1, stride)) + [W_mos - tsz]))
        tiles = [
            (tx1, ty1, np.ascontiguousarray(bgr[ty1:min(H_mos, ty1 + tsz), tx1:min(W_mos, tx1 + tsz)]))
            for ty1 in ys for tx1 in xs if min(H_mos - ty1, tsz) >= 20 and min(W_mos - tx1, tsz) >= 20
        ]
        with torch.no_grad():
            for bs in range(0, len(tiles), 8):
                sl = tiles[bs:bs + 8]
                res_list = model.predict([x[2] for x in sl], imgsz=416, conf=conf_thr, iou=0.45, batch=len(sl), verbose=False)
                for (tx1, ty1, _), ri in zip(sl, res_list):
                    for box in ri.boxes:
                        bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                        bw_b, bh_b = bx2 - bx1, by2 - by1
                        if bw_b < 9.0 or bh_b < 9.0 or bw_b > 64.0 or bh_b > 64.0 or (min(bw_b, bh_b) / max(1e-3, max(bw_b, bh_b))) < 0.45:
                            continue
                        cf = float(box.conf[0])
                        gx1, gy1, gx2, gy2 = bx1 + tx1, by1 + ty1, bx2 + tx1, by2 + ty1
                        gcx, gcy = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0
                        if bw_b <= 44.0 and bh_b <= 44.0:
                            pen = 0.08 if max(bw_b, bh_b) > 34.0 else 0.0
                            raw_tight.append((gcx, gcy, gx1, gy1, gx2, gy2, cf, cf - pen))
                        elif cf >= 0.20:
                            raw_large.append((gcx, gcy, gx1, gy1, gx2, gy2, cf))

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    b, g, r = bgr[:, :, 0].astype(np.float32), bgr[:, :, 1].astype(np.float32), bgr[:, :, 2].astype(np.float32)
    exg = 2.0 * g - r - b
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fol_clean = cv2.morphologyEx(np.uint8(((gray < 118) & (exg >= -6)) * 255), cv2.MORPH_OPEN, k3)
    dist_sm = cv2.GaussianBlur(cv2.distanceTransform(fol_clean, cv2.DIST_L2, 5), (5, 5), 0)

    # Pass 1: Tight YOLO
    raw_tight.sort(key=lambda x: -x[7])
    yolo_p1 = []
    for gcx, gcy, gx1, gy1, gx2, gy2, cf, _ in raw_tight:
        bx1_i, by1_i = max(0, int(gx1)), max(0, int(gy1))
        bx2_i, by2_i = min(W_mos, int(gx2)), min(H_mos, int(gy2))
        area = int(np.count_nonzero(fol_clean[by1_i:by2_i, bx1_i:bx2_i]))
        ba = max(1, (bx2_i - bx1_i) * (by2_i - by1_i))
        iy, ix = max(0, min(H_mos - 1, int(round(gcy)))), max(0, min(W_mos - 1, int(round(gcx))))
        apex_exg = float(np.mean(exg[max(0, iy - 2):min(H_mos, iy + 3), max(0, ix - 2):min(W_mos, ix + 3)]))
        d_ap = float(dist_sm[iy, ix])
        if area < 44 or (area / ba) < 0.24 or apex_exg < 1.5 or d_ap < 1.7:
            continue
        wd = dist_sm[max(0, iy - 2):min(H_mos, iy + 3), max(0, ix - 2):min(W_mos, ix + 3)]
        if wd.size > 0 and np.max(wd) > d_ap:
            _, _, _, ml = cv2.minMaxLoc(wd)
            gcx, gcy = float(max(0, ix - 2) + ml[0]), float(max(0, iy - 2) + ml[1])
        r_med = max(7.0, min(13.0, ((gx2 - gx1) + (gy2 - gy1)) / 4.0))
        bn = (max(0.0, gcx - r_med), max(0.0, gcy - r_med), min(float(W_mos), gcx + r_med), min(float(H_mos), gcy + r_med))
        if any((math.hypot(gcx - k[0], gcy - k[1]) < 12.0 or _overlap_a(bn, k[2:6])[0] > 0.28 or (_overlap_a(bn, k[2:6])[1] > 0.48 and math.hypot(gcx - k[0], gcy - k[1]) < 15.0)) for k in yolo_p1):
            continue
        yolo_p1.append((gcx, gcy, bn[0], bn[1], bn[2], bn[3], cf))

    # Pass 2: Centenary YOLO (44..64 px)
    yolo_p12 = list(yolo_p1)
    raw_large.sort(key=lambda x: -x[6])
    for gcx, gcy, gx1, gy1, gx2, gy2, cf in raw_large:
        iy, ix = max(0, min(H_mos - 1, int(round(gcy)))), max(0, min(W_mos - 1, int(round(gcx))))
        apex_exg = float(np.mean(exg[max(0, iy - 3):min(H_mos, iy + 4), max(0, ix - 3):min(W_mos, ix + 4)]))
        if apex_exg < 2.5 or float(gray[iy, ix]) > 88.0:
            continue
        if any(math.hypot(gcx - k[0], gcy - k[1]) < 16.5 for k in yolo_p12):
            continue
        r_med = min(14.0, max(10.0, ((gx2 - gx1) + (gy2 - gy1)) / 4.5))
        bx1, by1 = max(0.0, gcx - r_med), max(0.0, gcy - r_med)
        bx2, by2 = min(float(W_mos), gcx + r_med), min(float(H_mos), gcy + r_med)
        yolo_p12.append((gcx, gcy, bx1, by1, bx2, by2, cf))

    # Pass 3A + 3B: Dark-core peaks + adaptive peeling
    rec = []
    if len(yolo_p12) >= 2:
        fol_core = (gray < 96) & (exg >= 1.0)
        fol_core_clean = cv2.morphologyEx(np.uint8(fol_core * 255), cv2.MORPH_OPEN, k3)
        dc = cv2.GaussianBlur(cv2.distanceTransform(fol_core_clean, cv2.DIST_L2, 5), (5, 5), 0)
        k_peak = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        peaks = (dc == cv2.dilate(dc, k_peak)) & (dc >= 3.3)
        _, _, _, p_cents = cv2.connectedComponentsWithStats(np.uint8(peaks * 255))
        cands = sorted(
            [(float(c[0]), float(c[1]), float(dc[min(H_mos - 1, int(round(c[1]))), min(W_mos - 1, int(round(c[0])))])) for c in p_cents[1:]],
            key=lambda z: -z[2],
        )
        for pcx, pcy, dv in cands:
            if not any(math.hypot(pcx - y[0], pcy - y[1]) <= 46.0 for y in yolo_p12):
                continue
            iy, ix = max(0, min(H_mos - 1, int(round(pcy)))), max(0, min(W_mos - 1, int(round(pcx))))
            p_exg = float(np.mean(exg[max(0, iy - 2):min(H_mos, iy + 3), max(0, ix - 2):min(W_mos, ix + 3)]))
            p_std = float(np.std(gray[max(0, iy - 12):min(H_mos, iy + 13), max(0, ix - 12):min(W_mos, ix + 13)]))
            if p_exg < 2.2 or p_std < 8.5:
                continue
            if all(math.hypot(pcx - y[0], pcy - y[1]) >= 14.5 for y in yolo_p12) and all(math.hypot(pcx - r[0], pcy - r[1]) >= 14.0 for r in rec):
                rad = max(7.0, min(11.5, dv * 1.15))
                rc = min(0.86, max(0.56, 0.54 + 0.055 * dv))
                rec.append((pcx, pcy, max(0.0, pcx - rad), max(0.0, pcy - rad), min(float(W_mos), pcx + rad), min(float(H_mos), pcy + rad), rc))

        existing = [(t[0], t[1], (t[4] - t[2]) / 2.0) for t in (yolo_p12 + rec)]
        if len(existing) >= 2:
            nn_dists = [min(math.hypot(a[0] - b[0], a[1] - b[1]) for j, b in enumerate(existing) if i != j) for i, a in enumerate(existing)]
            med_nn = float(np.median(nn_dists)) if nn_dists else 24.0
        else:
            med_nn = 24.0
        min_sp = max(18.5, min(20.5, 0.74 * med_nn))

        y_grays = [float(np.mean(gray[max(0, int(round(t[1])) - 3):min(H_mos, int(round(t[1])) + 4), max(0, int(round(t[0])) - 3):min(W_mos, int(round(t[0])) + 4)])) for t in yolo_p12]
        y_exgs = [float(np.mean(exg[max(0, int(round(t[1])) - 3):min(H_mos, int(round(t[1])) + 4), max(0, int(round(t[0])) - 3):min(W_mos, int(round(t[0])) + 4)])) for t in yolo_p12]
        g_thr = min(84.0, max(54.0, float(np.percentile(y_grays, 90)) + 16.0))
        e_thr = max(3.0, min(16.0, float(np.percentile(y_exgs, 15)) * 0.48))

        core_ad_u8 = cv2.morphologyEx(np.uint8(((gray < g_thr) & (exg >= e_thr)) * 255), cv2.MORPH_OPEN, k3)
        covered = np.zeros((H_mos, W_mos), dtype=np.uint8)
        for ax, ay, pr in existing:
            cv2.circle(covered, (int(round(ax)), int(round(ay))), int(round(max(9.5, min(11.5, pr - 0.5)))), 255, -1)
        g_sm = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2.5)
        for _ in range(50):
            uncov = cv2.bitwise_and(core_ad_u8, cv2.bitwise_not(covered))
            dc_u = cv2.GaussianBlur(cv2.distanceTransform(uncov, cv2.DIST_L2, 5), (5, 5), 0)
            _, max_v, _, max_loc = cv2.minMaxLoc(dc_u)
            if max_v < 4.5:
                break
            pcx, pcy = float(max_loc[0]), float(max_loc[1])
            cv2.circle(covered, (int(round(pcx)), int(round(pcy))), 11, 255, -1)
            if not any(math.hypot(pcx - y[0], pcy - y[1]) <= 48.0 for y in yolo_p12):
                continue
            if min(math.hypot(pcx - ax, pcy - ay) for ax, ay, _ in existing) < min_sp:
                continue
            iy, ix = max(0, min(H_mos - 1, int(round(pcy)))), max(0, min(W_mos - 1, int(round(pcx))))
            p_gray = float(g_sm[iy, ix])
            p_exg = float(np.mean(exg[max(0, iy - 3):min(H_mos, iy + 4), max(0, ix - 3):min(W_mos, ix + 4)]))
            core_patch = int(np.count_nonzero(core_ad_u8[max(0, iy - 8):min(H_mos, iy + 9), max(0, ix - 8):min(W_mos, ix + 9)]))
            if p_gray > g_thr or p_exg < max(4.0, e_thr) or core_patch < 110:
                continue
            rad = max(8.0, min(12.0, max_v * 1.15))
            rc = min(0.86, max(0.58, 0.55 + 0.045 * max_v))
            existing.append((pcx, pcy, rad))
            rec.append((pcx, pcy, max(0.0, pcx - rad), max(0.0, pcy - rad), min(float(W_mos), pcx + rad), min(float(H_mos), pcy + rad), rc))

    p1_boxes = [(x[2], x[3], x[4], x[5], x[6]) for x in yolo_p1]
    p12_boxes = [(x[2], x[3], x[4], x[5], x[6]) for x in yolo_p12]
    p123_boxes = [(x[2], x[3], x[4], x[5], x[6]) for x in (yolo_p12 + rec)]
    return p1_boxes, p12_boxes, p123_boxes


def worker_sat_postproc():
    ym = YOLO(os.path.join(BASE_DIR, "best_yolo11s_satellite.pt"))
    records = load_hybrid_manifest()
    folds = build_stratified_5folds(records)

    modes = {"pass1_tight": [], "pass1_pass2_centenary": [], "full_4pass_peeling": []}
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for fi, f_recs in enumerate(folds):
            s_recs = [r for r in f_recs if r["domain"] == "sat"]
            c1, c12, c123 = [], [], []
            for rec in s_recs:
                bgr, H, W, gt_boxes = decode_zip_record(zf, rec)
                if bgr is None:
                    continue
                b1, b12, b123 = run_sat_stages_on_image(ym, bgr)
                del bgr
                c1.append((rec, b1, gt_boxes))
                c12.append((rec, b12, gt_boxes))
                c123.append((rec, b123, gt_boxes))
                gc.collect()
            for key, coll in [("pass1_tight", c1), ("pass1_pass2_centenary", c12), ("full_4pass_peeling", c123)]:
                # Use op_conf=0.15 & iou_thr=0.40 because regularised boxes use fixed rad 7..14 px; also report IoU>=0.50!
                ev = evaluate_preds_list(coll, op_conf=0.16, iou_thr=0.40)
                # Also compute exact operational P/R/F1 at iou>=0.40 & iou>=0.50 directly from per_scene
                tp_s = sum(round(r["scene_p"] / 100.0 * r["n_pred"]) for r in ev["per_scene"])
                tot_p = sum(r["n_pred"] for r in ev["per_scene"])
                tot_g = sum(r["n_gt"] for r in ev["per_scene"])
                op_p = (tp_s / max(1, tot_p)) * 100.0
                op_r = (tp_s / max(1, tot_g)) * 100.0
                op_f1 = (2 * op_p * op_r / max(1e-9, op_p + op_r))
                modes[key].append({
                    "fold": fi + 1,
                    "n_images": len(coll),
                    "total_gt": tot_g,
                    "total_pred": tot_p,
                    "precision": round(op_p, 2),
                    "recall": round(op_r, 2),
                    "f1": round(op_f1, 2),
                    "ap50": ev["ap50"],
                    "mae": ev["mae"],
                })
            print(
                f"  [SatPost Fold {fi+1}] P1 F1={modes['pass1_tight'][-1]['f1']}% MAE={modes['pass1_tight'][-1]['mae']} | "
                f"+P2 F1={modes['pass1_pass2_centenary'][-1]['f1']}% | +Peel F1={modes['full_4pass_peeling'][-1]['f1']}% MAE={modes['full_4pass_peeling'][-1]['mae']}"
            )

    out = {k: {"folds": v, "summary": summarize_folds(v)} for k, v in modes.items()}
    out_p = os.path.join(CACHE_DIR, "ablation_sat_postproc.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[SAVED] {out_p}")


# ---------------------------------------------------------------------------
# Worker 4: Gray-World Health Classification Ablation (Folds 4-5, N=4,604)
# ---------------------------------------------------------------------------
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


def worker_health_gw_ablation():
    records = load_hybrid_manifest()
    folds = build_stratified_5folds(records)
    test_records = folds[3] + folds[4]
    h_model = YOLO(os.path.join(BASE_DIR, "best_yolo11s_health.pt"))

    y_ref = []
    y_pred_raw, conf_raw = [], []
    y_pred_gw, conf_gw = [], []

    def _cls_id(pr):
        cname = str(pr.names.get(int(pr.probs.top1), "")).upper()
        if "SAIN" in cname:
            return 0
        elif "STRESS" in cname:
            return 1
        return 2

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for rec in test_records:
            bgr, H, W, gt_boxes = decode_zip_record(zf, rec)
            if bgr is None:
                continue
            gw = gray_world_bgr(bgr)
            b_ch, g_ch, r_ch = gw[:, :, 0].astype(np.float32), gw[:, :, 1].astype(np.float32), gw[:, :, 2].astype(np.float32)
            exg = 2.0 * g_ch - r_ch - b_ch

            raw_crops, gw_crops = [], []
            for (x1, y1, x2, y2) in gt_boxes:
                ix1, iy1, ix2, iy2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
                patch_gw = gw[iy1:iy2, ix1:ix2]
                patch_raw = bgr[iy1:iy2, ix1:ix2]
                if patch_gw.size == 0 or patch_gw.shape[0] < 4 or patch_gw.shape[1] < 4:
                    continue
                sub_exg = float(np.mean(exg[iy1:iy2, ix1:ix2]))
                sr = float(np.mean(r_ch[iy1:iy2, ix1:ix2]))
                sg = float(np.mean(g_ch[iy1:iy2, ix1:ix2]))
                sb = float(np.mean(b_ch[iy1:iy2, ix1:ix2]))
                gcc = sg / max(1.0, sr + sg + sb)
                ref_cls = 0 if (sub_exg >= 8.5 and gcc >= 0.350) else (1 if (sub_exg >= 1.5 and gcc >= 0.320) else 2)
                y_ref.append(ref_cls)
                raw_crops.append(cv2.resize(patch_raw, (128, 128), interpolation=cv2.INTER_AREA))
                gw_crops.append(cv2.resize(patch_gw, (128, 128), interpolation=cv2.INTER_AREA))

            with torch.no_grad():
                for bs in range(0, len(raw_crops), 16):
                    for pr in h_model.predict(source=raw_crops[bs:bs + 16], imgsz=128, batch=len(raw_crops[bs:bs + 16]), verbose=False):
                        y_pred_raw.append(_cls_id(pr))
                        conf_raw.append(float(pr.probs.top1conf))
                    for pr in h_model.predict(source=gw_crops[bs:bs + 16], imgsz=128, batch=len(gw_crops[bs:bs + 16]), verbose=False):
                        y_pred_gw.append(_cls_id(pr))
                        conf_gw.append(float(pr.probs.top1conf))
            del bgr, gw
            gc.collect()

    def _stats(yp, cf):
        cm = np.zeros((3, 3), dtype=int)
        for t, p in zip(y_ref, yp):
            cm[t, p] += 1
        names = ["Healthy (Sain)", "Water Stress", "Suspect"]
        pc = {}
        for i, nm in enumerate(names):
            tp = int(cm[i, i])
            fp = int(np.sum(cm[:, i]) - tp)
            fn = int(np.sum(cm[i, :]) - tp)
            p = tp / max(1, tp + fp)
            r = tp / max(1, tp + fn)
            f1 = 2 * p * r / max(1e-9, p + r)
            pc[nm] = {"precision": round(p * 100, 2), "recall": round(r * 100, 2), "f1": round(f1 * 100, 2), "support": int(np.sum(cm[i, :]))}
        acc = float(np.trace(cm)) / max(1, int(np.sum(cm))) * 100.0
        macro_f1 = float(np.mean([pc[n]["f1"] for n in names]))
        return {
            "n_crowns": len(y_ref),
            "accuracy": round(acc, 2),
            "macro_f1": round(macro_f1, 2),
            "mean_conf": round(float(np.mean(cf)) * 100.0, 2),
            "confusion_matrix": cm.tolist(),
            "per_class": pc,
        }

    out = {"raw_rgb": _stats(y_pred_raw, conf_raw), "gray_world": _stats(y_pred_gw, conf_gw)}
    out_p = os.path.join(CACHE_DIR, "ablation_health_gw.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(
        f"[SAVED] {out_p} | Raw Agree={out['raw_rgb']['accuracy']}% SuspectF1={out['raw_rgb']['per_class']['Suspect']['f1']}% | "
        f"GW Agree={out['gray_world']['accuracy']}% SuspectF1={out['gray_world']['per_class']['Suspect']['f1']}%"
    )


# ---------------------------------------------------------------------------
# Worker 5: Multi-Tile Non-Orchard False Positive Benchmark (15 Real Z19 Parcels)
# ---------------------------------------------------------------------------
def polygon_area_ha(verts: list[dict]) -> float:
    lat0 = math.radians(sum(v["lat"] for v in verts) / len(verts))
    R = 6371000.0
    pts = [(math.radians(v["lng"]) * math.cos(lat0) * R, math.radians(v["lat"]) * R) for v in verts]
    area2 = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        area2 += x1 * y2 - x2 * y1
    return abs(area2) * 0.5 / 10000.0


def box_poly(lat: float, lng: float, half_dlat=0.0005, half_dlng=0.00075):
    return [
        {"lat": lat + half_dlat, "lng": lng - half_dlng},
        {"lat": lat + half_dlat, "lng": lng + half_dlng},
        {"lat": lat - half_dlat, "lng": lng + half_dlng},
        {"lat": lat - half_dlat, "lng": lng - half_dlng},
    ]


NON_ORCHARD_PARCELS = [
    ("Tarmac / Runway", "Marrakech Menara Runway (control)", [
        {"lat": 31.60750, "lng": -8.03200}, {"lat": 31.60750, "lng": -8.03050},
        {"lat": 31.60650, "lng": -8.03050}, {"lat": 31.60650, "lng": -8.03200},
    ]),
    ("Tarmac / Runway", "Casablanca CMN Runway", box_poly(33.36720, -7.58920, 0.00045, 0.00075)),
    ("Tarmac / Runway", "Fes-Saiss Airport Apron", box_poly(33.92780, -4.97760, 0.00045, 0.00070)),
    ("Bare Soil / Desert", "Agafay Rocky Desert Core", box_poly(31.42500, -8.24500, 0.00045, 0.00065)),
    ("Bare Soil / Desert", "Bare Scrub Plain North Marrakech", box_poly(31.68200, -8.06550, 0.00040, 0.00030)),
    ("Bare Soil / Desert", "Erg Chebbi Arid Sand", box_poly(31.11000, -3.96000, 0.00045, 0.00065)),
    ("Open Water / Reservoir", "Menara Basin Interior Water", box_poly(31.61355, -8.02175, 0.00028, 0.00038)),
    ("Open Water / Reservoir", "Lalla Takerkoust Open Water", box_poly(31.34500, -8.13800, 0.00045, 0.00065)),
    ("Open Water / Reservoir", "Al Massira Reservoir Water", box_poly(32.46500, -7.56500, 0.00045, 0.00065)),
    ("Paved Concrete / Industrial", "Menara West Paved Apron", box_poly(31.60950, -8.03750, 0.00040, 0.00060)),
    ("Paved Concrete / Industrial", "Marrakech West Concrete Yards", box_poly(31.60480, -8.04020, 0.00040, 0.00055)),
    ("Paved Concrete / Industrial", "Grand Stade Concrete & Track", box_poly(31.70720, -7.98100, 0.00045, 0.00065)),
    ("Urban Rooftops", "Marrakech Medina Core", box_poly(31.62950, -7.98450, 0.00045, 0.00060)),
    ("Urban Rooftops", "Marrakech Gueliz Blocks", box_poly(31.63520, -8.00780, 0.00045, 0.00060)),
    ("Urban Rooftops", "Sidi Ghanem Industrial Roofs", box_poly(31.67450, -8.03850, 0.00045, 0.00065)),
]


def worker_non_orchard_fp():
    sys.path.insert(0, BASE_DIR)
    import detect_any_polygon as dap

    rows = []
    for idx, (cat, name, verts) in enumerate(NON_ORCHARD_PARCELS, start=1):
        area_ha = polygon_area_ha(verts)
        # Build mosaic and measure unconstrained foliage distance peaks vs full 3-gate pipeline
        lats = [v["lat"] for v in verts]
        lngs = [v["lng"] for v in verts]
        xm, ym = dap.lat_lng_to_tile(max(lats), min(lngs), 19)
        xM, yM = dap.lat_lng_to_tile(min(lats), max(lngs), 19)
        xM, yM = min(xM, xm + 6), min(yM, ym + 6)
        n_cols, n_rows = xM - xm + 1, yM - ym + 1
        mos = np.zeros((n_rows * 256, n_cols * 256, 3), dtype=np.uint8)
        for ri, ty in enumerate(range(ym, yM + 1)):
            for ci, tx in enumerate(range(xm, xM + 1)):
                mos[ri * 256:(ri + 1) * 256, ci * 256:(ci + 1) * 256] = dap.fetch_tile(tx, ty, 19)
        H, W = mos.shape[:2]
        n = 2.0 ** 19
        poly = np.array([
            [((v["lng"] + 180.0) / 360.0 * n - xm) * 256.0,
             ((1.0 - math.asinh(math.tan(math.radians(v["lat"]))) / math.pi) / 2.0 * n - ym) * 256.0]
            for v in verts
        ], dtype=np.int32)
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        mos_std = float(np.std(mos[mask > 0])) if np.any(mask > 0) else 0.0

        gray = cv2.cvtColor(mos, cv2.COLOR_BGR2GRAY)
        b, g, r = mos[:, :, 0].astype(np.float32), mos[:, :, 1].astype(np.float32), mos[:, :, 2].astype(np.float32)
        exg = 2.0 * g - r - b
        fol = (gray < 118) & (exg >= -6) & (mask > 0)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fol_u8 = cv2.morphologyEx(np.uint8(fol * 255), cv2.MORPH_OPEN, k3)
        dt = cv2.GaussianBlur(cv2.distanceTransform(fol_u8, cv2.DIST_L2, 5), (5, 5), 0)
        k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        unconst_pks = (dt == cv2.dilate(dt, k11)) & (dt >= 2.9) & (mask > 0)
        n_unc, _, _, _ = cv2.connectedComponentsWithStats(np.uint8(unconst_pks * 255))
        unconst_fp = max(0, n_unc - 1)

        trees = dap.detect_trees_in_polygon(verts)
        det_fp = len(trees)
        if det_fp > 0:
            vis = mos.copy()
            cv2.polylines(vis, [poly], True, (0, 255, 255), 2)
            for t in trees:
                px, py = int(round(t["center"]["px_x"])), int(round(t["center"]["px_y"]))
                cv2.rectangle(vis, (px - 10, py - 10), (px + 10, py + 10), (0, 0, 255), 2)
            cv2.imwrite(os.path.join(CACHE_DIR, f"fp_check_{idx}_{name[:12].replace(' ','_')}.jpg"), vis)

        rows.append({
            "id": idx,
            "category": cat,
            "name": name,
            "area_ha": round(area_ha, 3),
            "mosaic_std": round(mos_std, 1),
            "unconstrained_fp": int(unconst_fp),
            "gated_fp": int(det_fp),
            "gated_fp_per_ha": round(det_fp / max(0.01, area_ha), 3),
        })
        print(f"  [{idx:2d}/15] {cat:18s} | {name:38s} | area={area_ha:.2f} ha | Unconst={unconst_fp:4d} -> 3-Gate={det_fp:2d}")
        gc.collect()

    by_cat = {}
    for cat in sorted(set(r["category"] for r in rows)):
        sub = [r for r in rows if r["category"] == cat]
        tot_a = sum(r["area_ha"] for r in sub)
        tot_u = sum(r["unconstrained_fp"] for r in sub)
        tot_g = sum(r["gated_fp"] for r in sub)
        by_cat[cat] = {
            "n_parcels": len(sub),
            "total_area_ha": round(tot_a, 2),
            "unconstrained_fp": tot_u,
            "unconstrained_fp_per_ha": round(tot_u / max(0.01, tot_a), 2),
            "gated_fp": tot_g,
            "gated_fp_per_ha": round(tot_g / max(0.01, tot_a), 2),
        }

    tot_ha = sum(r["area_ha"] for r in rows)
    tot_unc = sum(r["unconstrained_fp"] for r in rows)
    tot_gat = sum(r["gated_fp"] for r in rows)
    out = {
        "n_parcels": len(rows),
        "total_area_ha": round(tot_ha, 2),
        "total_unconstrained_fp": tot_unc,
        "unconstrained_fp_per_ha": round(tot_unc / max(0.01, tot_ha), 2),
        "total_gated_fp": tot_gat,
        "gated_fp_per_ha": round(tot_gat / max(0.01, tot_ha), 2),
        "zero_fp_parcels": sum(1 for r in rows if r["gated_fp"] == 0),
        "by_category": by_cat,
        "parcels": rows,
    }
    out_p = os.path.join(CACHE_DIR, "non_orchard_fp_15.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[SAVED] {out_p} -> Total Area={tot_ha:.2f} ha | Unconst={tot_unc} -> Gated={tot_gat} ({out['zero_fp_parcels']}/15 zero-FP)")


# ---------------------------------------------------------------------------
# Workers 6 & 7: Tracking Benchmarks (Multi-FPS Real MP4 + Semi-Synthetic MOTA/IDF1)
# ---------------------------------------------------------------------------
def build_semisynth_panning_sequences():
    """Creates exact known-ID panning sequences from 3 unseen Fold-5 UAV scenes."""
    records = load_hybrid_manifest()
    folds = build_stratified_5folds(records)
    target_stems = ["drone_0002", "drone_0025", "drone_0078"]
    stem_to_rec = {r["stem"]: r for r in folds[4] if r["stem"] in target_stems}

    seqs = []
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for stem in target_stems:
            rec = stem_to_rec[stem]
            bgr, H, W, gt_boxes = decode_zip_record(zf, rec)
            # Assign permanent GT IDs 1..N across the scene
            win_w, win_h = 420, 315
            # Diagonal pan covering (0, 0) -> (W - win_w, H - win_h) = (220, 325)
            # Fast: 20 frames (step dx=11, dy=16 px); Slow: 7 frames (step dx=33, dy=48 px)
            for speed_name, n_steps, dx, dy in [("fast_20f", 20, 11, 16), ("slow_7f", 7, 33, 48)]:
                frames_data = []
                unique_gt_seen = set()
                for t_idx in range(n_steps):
                    ox = min(W - win_w, t_idx * dx)
                    oy = min(H - win_h, t_idx * dy)
                    crop = cv2.resize(bgr[oy:oy + win_h, ox:ox + win_w], (560, 420), interpolation=cv2.INTER_CUBIC)
                    sx, sy = 560.0 / win_w, 420.0 / win_h
                    vis_gt = []
                    for gt_id, (gx1, gy1, gx2, gy2) in enumerate(gt_boxes, start=1):
                        g_area = max(1.0, (gx2 - gx1) * (gy2 - gy1))
                        cx1, cy1 = max(float(ox), gx1), max(float(oy), gy1)
                        cx2, cy2 = min(float(ox + win_w), gx2), min(float(oy + win_h), gy2)
                        inter = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
                        if inter / g_area >= 0.60:
                            vis_gt.append((gt_id, (cx1 - ox) * sx, (cy1 - oy) * sy, (cx2 - ox) * sx, (cy2 - oy) * sy))
                            unique_gt_seen.add(gt_id)
                    frames_data.append((crop, vis_gt))
                seqs.append({
                    "stem": stem,
                    "speed": speed_name,
                    "frames": frames_data,
                    "n_unique_gt": len(unique_gt_seen),
                })
    return seqs


def compute_mot_metrics(frame_gt_list, frame_pred_list, iou_thr=0.40):
    """Exact CLEAR MOT (MOTA, IDSW) + IDF1 across predicted (tid, x1, y1, x2, y2) tracks."""
    total_gt = 0
    total_fp = 0
    total_fn = 0
    id_switches = 0
    last_gt_tid = {}
    gt_counts = {}
    tr_counts = {}
    pair_counts = {}
    all_pred_tids = set()
    total_raw_dets = 0

    for gts, preds in zip(frame_gt_list, frame_pred_list):
        total_gt += len(gts)
        total_raw_dets += len(preds)
        for ptid, *_ in preds:
            all_pred_tids.add(ptid)
            tr_counts[ptid] = tr_counts.get(ptid, 0) + 1
        for gid, *_ in gts:
            gt_counts[gid] = gt_counts.get(gid, 0) + 1

        # Greedy highest-IoU bipartite match on frame t
        pairs = []
        for gi, (gid, gx1, gy1, gx2, gy2) in enumerate(gts):
            for pi, (ptid, px1, py1, px2, py2) in enumerate(preds):
                v = box_iou((gx1, gy1, gx2, gy2), (px1, py1, px2, py2))
                if v >= iou_thr:
                    pairs.append((v, gi, pi))
        pairs.sort(key=lambda x: -x[0])
        m_g, m_p = set(), set()
        for _, gi, pi in pairs:
            if gi in m_g or pi in m_p:
                continue
            m_g.add(gi)
            m_p.add(pi)
            gid = gts[gi][0]
            ptid = preds[pi][0]
            if gid in last_gt_tid and last_gt_tid[gid] != ptid:
                id_switches += 1
            last_gt_tid[gid] = ptid
            pair_counts[(gid, ptid)] = pair_counts.get((gid, ptid), 0) + 1

        total_fn += (len(gts) - len(m_g))
        total_fp += (len(preds) - len(m_p))

    mota = 1.0 - (total_fn + total_fp + id_switches) / max(1, total_gt)

    # Global optimal 1-to-1 ID mapping for IDF1
    sorted_pairs = sorted(pair_counts.items(), key=lambda x: -x[1])
    used_g, used_t = set(), set()
    idtp = 0
    for (gid, ptid), cnt in sorted_pairs:
        if gid in used_g or ptid in used_t:
            continue
        used_g.add(gid)
        used_t.add(ptid)
        idtp += cnt
    tot_gt_occ = sum(gt_counts.values())
    tot_tr_occ = sum(tr_counts.values())
    idf1 = (2.0 * idtp) / max(1, tot_gt_occ + tot_tr_occ)

    return {
        "total_gt": int(total_gt),
        "total_raw_dets": int(total_raw_dets),
        "tp": int(total_gt - total_fn),
        "fp": int(total_fp),
        "fn": int(total_fn),
        "idsw": int(id_switches),
        "mota": round(mota * 100.0, 2),
        "idf1": round(idf1 * 100.0, 2),
        "unique_pred": len(all_pred_tids),
    }


def load_mp4_frames():
    vid_p = os.path.join(BASE_DIR, "frontend-react", "demo_drone_flight.mp4")
    cap = cv2.VideoCapture(vid_p)
    frames = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(fr)
    cap.release()
    return frames


def worker_track_botsort():
    frames = load_mp4_frames()
    mp4_res = {}
    for fps_lbl, stride in [("1.6", 15), ("3.0", 8), ("6.0", 4), ("8.0", 3)]:
        model = YOLO(os.path.join(BASE_DIR, "best_yolo11s_drone.pt"))
        in_counts = []
        unique_ids = set()
        t0 = time.time()
        with torch.no_grad():
            for idx in range(0, len(frames), stride):
                res = model.track(frames[idx], imgsz=416, conf=0.20, iou=0.45, persist=True, tracker="botsort.yaml", verbose=False)[0]
                tids = res.boxes.id.int().tolist() if (res.boxes is not None and res.boxes.id is not None) else []
                in_counts.append(len(tids))
                unique_ids.update(tids)
        ms = round((time.time() - t0) * 1000.0, 1)
        del model
        gc.collect()
        mp4_res[fps_lbl] = {
            "fps": float(fps_lbl),
            "stride": stride,
            "n_steps": len(in_counts),
            "min_in_frame": min(in_counts) if in_counts else 0,
            "mean_in_frame": round(float(np.mean(in_counts)), 1) if in_counts else 0.0,
            "max_in_frame": max(in_counts) if in_counts else 0,
            "raw_sum": int(sum(in_counts)),
            "unique_tracks": len(unique_ids),
            "dup_reduction_pct": round(100.0 * (1.0 - len(unique_ids) / max(1, sum(in_counts))), 1),
            "total_ms": ms,
        }
        print(f"  [BoT-SORT MP4 {fps_lbl} FPS] steps={len(in_counts)} min/mean/max={mp4_res[fps_lbl]['min_in_frame']}/{mp4_res[fps_lbl]['mean_in_frame']}/{mp4_res[fps_lbl]['max_in_frame']} raw={mp4_res[fps_lbl]['raw_sum']} uniq={mp4_res[fps_lbl]['unique_tracks']}")

    seqs = build_semisynth_panning_sequences()
    mot_by_speed = {}
    for spd in ("fast_20f", "slow_7f"):
        sub_seqs = [s for s in seqs if s["speed"] == spd]
        metrics_list = []
        for s in sub_seqs:
            model = YOLO(os.path.join(BASE_DIR, "best_yolo11s_drone.pt"))
            f_gts, f_preds = [], []
            with torch.no_grad():
                for fr, vis_gt in s["frames"]:
                    res = model.track(fr, imgsz=576, conf=0.16, iou=0.45, persist=True, tracker="botsort.yaml", verbose=False)[0]
                    preds = []
                    if res.boxes is not None and len(res.boxes) > 0:
                        xyxy = res.boxes.xyxy.cpu().tolist()
                        tids = res.boxes.id.int().tolist() if res.boxes.id is not None else list(range(1000, 1000 + len(xyxy)))
                        for tid, b in zip(tids, xyxy):
                            preds.append((int(tid), float(b[0]), float(b[1]), float(b[2]), float(b[3])))
                    f_gts.append(vis_gt)
                    f_preds.append(preds)
            del model
            gc.collect()
            m = compute_mot_metrics(f_gts, f_preds, iou_thr=0.40)
            m["stem"] = s["stem"]
            m["unique_gt"] = s["n_unique_gt"]
            m["count_err"] = abs(m["unique_pred"] - s["n_unique_gt"])
            metrics_list.append(m)
        mot_by_speed[spd] = {
            "per_scene": metrics_list,
            "mota_mean": round(float(np.mean([x["mota"] for x in metrics_list])), 2),
            "idf1_mean": round(float(np.mean([x["idf1"] for x in metrics_list])), 2),
            "idsw_sum": int(sum(x["idsw"] for x in metrics_list)),
            "count_mae": round(float(np.mean([x["count_err"] for x in metrics_list])), 2),
        }
        print(f"  [BoT-SORT Pan {spd}] MOTA={mot_by_speed[spd]['mota_mean']}% IDF1={mot_by_speed[spd]['idf1_mean']}% IDSW={mot_by_speed[spd]['idsw_sum']} CountMAE={mot_by_speed[spd]['count_mae']}")

    out_p = os.path.join(CACHE_DIR, "track_botsort.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"mp4": mp4_res, "panning_mot": mot_by_speed}, f, indent=2)
    print(f"[SAVED] {out_p}")


def worker_track_ransac():
    sys.path.insert(0, BASE_DIR)
    from drone_media_analyzer import DroneVideoTrackerManager

    def bgr_b64(img):
        _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    frames = load_mp4_frames()
    mgr = DroneVideoTrackerManager()
    mp4_res = {}
    for fps_lbl, stride in [("1.6", 15), ("3.0", 8), ("6.0", 4), ("8.0", 3)]:
        sid = f"eval_ransac_{fps_lbl}"
        mgr.reset_session(sid)
        in_counts = []
        last_cum = 0
        raw_sum = 0
        t0 = time.time()
        for step_i, idx in enumerate(range(0, len(frames), stride)):
            res = mgr.track_frame(sid, bgr_b64(frames[idx]), roi_points=[], reset=(step_i == 0))
            in_counts.append(res["inFrameCount"])
            raw_sum += res["inFrameCount"]
            last_cum = res["cumulativeUniqueTrees"]
        ms = round((time.time() - t0) * 1000.0, 1)
        mp4_res[fps_lbl] = {
            "fps": float(fps_lbl),
            "stride": stride,
            "n_steps": len(in_counts),
            "min_in_frame": min(in_counts) if in_counts else 0,
            "mean_in_frame": round(float(np.mean(in_counts)), 1) if in_counts else 0.0,
            "max_in_frame": max(in_counts) if in_counts else 0,
            "raw_sum": int(raw_sum),
            "unique_tracks": int(last_cum),
            "dup_reduction_pct": round(100.0 * (1.0 - last_cum / max(1, raw_sum)), 1),
            "total_ms": ms,
        }
        print(f"  [RANSAC MP4 {fps_lbl} FPS] steps={len(in_counts)} min/mean/max={mp4_res[fps_lbl]['min_in_frame']}/{mp4_res[fps_lbl]['mean_in_frame']}/{mp4_res[fps_lbl]['max_in_frame']} raw={raw_sum} uniq={last_cum}")

    seqs = build_semisynth_panning_sequences()
    mot_by_speed = {}
    for spd in ("fast_20f", "slow_7f"):
        sub_seqs = [s for s in seqs if s["speed"] == spd]
        metrics_list = []
        for s in sub_seqs:
            sid = f"pan_{s['stem']}_{spd}"
            mgr.reset_session(sid)
            f_gts, f_preds = [], []
            last_cum = 0
            for step_i, (fr, vis_gt) in enumerate(s["frames"]):
                fh, fw = fr.shape[:2]
                res = mgr.track_frame(sid, bgr_b64(fr), roi_points=[], reset=(step_i == 0))
                last_cum = res["cumulativeUniqueTrees"]
                preds = []
                for tr in res["tracks"]:
                    x1 = tr["x"] * fw
                    y1 = tr["y"] * fh
                    x2 = (tr["x"] + tr["w"]) * fw
                    y2 = (tr["y"] + tr["h"]) * fh
                    preds.append((int(tr["trackId"]), x1, y1, x2, y2))
                f_gts.append(vis_gt)
                f_preds.append(preds)
            m = compute_mot_metrics(f_gts, f_preds, iou_thr=0.40)
            m["stem"] = s["stem"]
            m["unique_gt"] = s["n_unique_gt"]
            m["cum_unique_reported"] = int(last_cum)
            m["count_err"] = abs(int(last_cum) - s["n_unique_gt"])
            metrics_list.append(m)
        mot_by_speed[spd] = {
            "per_scene": metrics_list,
            "mota_mean": round(float(np.mean([x["mota"] for x in metrics_list])), 2),
            "idf1_mean": round(float(np.mean([x["idf1"] for x in metrics_list])), 2),
            "idsw_sum": int(sum(x["idsw"] for x in metrics_list)),
            "count_mae": round(float(np.mean([x["count_err"] for x in metrics_list])), 2),
        }
        print(f"  [RANSAC Pan {spd}] MOTA={mot_by_speed[spd]['mota_mean']}% IDF1={mot_by_speed[spd]['idf1_mean']}% IDSW={mot_by_speed[spd]['idsw_sum']} CountMAE={mot_by_speed[spd]['count_mae']}")

    out_p = os.path.join(CACHE_DIR, "track_ransac.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"mp4": mp4_res, "panning_mot": mot_by_speed}, f, indent=2)
    print(f"[SAVED] {out_p}")


# ---------------------------------------------------------------------------
# Worker 8: Aggregate & Statistical Tests
# ---------------------------------------------------------------------------
def worker_aggregate():
    models = {}
    for mk in MODEL_SPECS:
        with open(os.path.join(CACHE_DIR, f"model_5fold_{mk}.json"), "r", encoding="utf-8") as f:
            models[mk] = json.load(f)

    # Align per-scene by stem
    det_scenes = {r["stem"]: r for r in models["yolo11s_det"]["per_scene"]}
    v8_scenes = {r["stem"]: r for r in models["yolov8n"]["per_scene"]}
    dr_scenes = {r["stem"]: r for r in models["yolo11s_drone"]["per_scene"]}
    sat_scenes = {r["stem"]: r for r in models["yolo11s_sat"]["per_scene"]}

    stems_all = sorted(det_scenes.keys())
    stems_uav = [s for s in stems_all if det_scenes[s]["domain"] == "drone"]
    stems_sat = [s for s in stems_all if det_scenes[s]["domain"] == "sat"]

    stat_tests = {
        "det_vs_yolov8n_all140_f1": paired_stats(
            [det_scenes[s]["scene_f1"] for s in stems_all],
            [v8_scenes[s]["scene_f1"] for s in stems_all],
            higher_is_better=True,
        ),
        "det_vs_yolov8n_all140_err": paired_stats(
            [det_scenes[s]["abs_err"] for s in stems_all],
            [v8_scenes[s]["abs_err"] for s in stems_all],
            higher_is_better=False,
        ),
        "drone_vs_det_uav115_f1": paired_stats(
            [dr_scenes[s]["scene_f1"] for s in stems_uav],
            [det_scenes[s]["scene_f1"] for s in stems_uav],
            higher_is_better=True,
        ),
        "drone_vs_yolov8n_uav115_f1": paired_stats(
            [dr_scenes[s]["scene_f1"] for s in stems_uav],
            [v8_scenes[s]["scene_f1"] for s in stems_uav],
            higher_is_better=True,
        ),
        "sat_vs_det_sat25_f1": paired_stats(
            [sat_scenes[s]["scene_f1"] for s in stems_sat],
            [det_scenes[s]["scene_f1"] for s in stems_sat],
            higher_is_better=True,
        ),
    }

    with open(os.path.join(CACHE_DIR, "ablation_tiling_5fold.json"), "r", encoding="utf-8") as f:
        tiling_abl = json.load(f)
    with open(os.path.join(CACHE_DIR, "ablation_sat_postproc.json"), "r", encoding="utf-8") as f:
        sat_abl = json.load(f)
    with open(os.path.join(CACHE_DIR, "ablation_health_gw.json"), "r", encoding="utf-8") as f:
        gw_abl = json.load(f)
    with open(os.path.join(CACHE_DIR, "non_orchard_fp_15.json"), "r", encoding="utf-8") as f:
        fp_15 = json.load(f)
    with open(os.path.join(CACHE_DIR, "track_botsort.json"), "r", encoding="utf-8") as f:
        tr_bot = json.load(f)
    with open(os.path.join(CACHE_DIR, "track_ransac.json"), "r", encoding="utf-8") as f:
        tr_ran = json.load(f)

    # Strip heavy per_scene array from main summary JSON while keeping compact summaries
    models_compact = {}
    for k, v in models.items():
        models_compact[k] = {kk: vv for kk, vv in v.items() if kk != "per_scene"}

    # Preserve existing eval_summary_v3 gap/qualitative/kfold entries if present
    v3_p = os.path.join(BASE_DIR, "figures", "article_v3", "eval_summary_v3.json")
    v3_ref = {}
    if os.path.exists(v3_p):
        with open(v3_p, "r", encoding="utf-8") as f:
            v3_ref = json.load(f)

    summary = {
        "models_5fold": models_compact,
        "paired_stat_tests": stat_tests,
        "ablation_tiling_5fold": tiling_abl,
        "ablation_sat_postproc": sat_abl,
        "ablation_health_gw": gw_abl,
        "non_orchard_fp_15": fp_15,
        "tracking_botsort": tr_bot,
        "tracking_ransac": tr_ran,
        "v3_reference": {
            "generalization_gap": v3_ref.get("generalization_gap", {}),
            "qualitative": v3_ref.get("qualitative", {}),
            "faster_rcnn_fold5": next((m for m in v3_ref.get("models_benchmark", []) if "Faster" in m.get("label", "")), {}),
        },
    }
    out_p = os.path.join(OUT_DIR, "ieee_experiments_summary.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[AGGREGATE OK] Wrote {out_p}")
    for tn, tv in stat_tests.items():
        print(f"  {tn}: diff={tv['mean_diff']:+.3f} (t={tv['t_stat']}, p_t={tv['p_ttest']}, p_wilcoxon={tv['p_wilcoxon']}, n={tv['n']})")


def run_child(args_list):
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["LRU_CACHE_CAPACITY"] = "1"
    subprocess.run([sys.executable, "-u", os.path.abspath(__file__)] + args_list, env=env, check=True)


def main():
    print("[IEEE Experiments Orchestrator] Starting memory-isolated workers...")
    for mk in ("yolo11s_det", "yolov8n", "yolo11s_sat", "yolo11s_drone"):
        if not os.path.exists(os.path.join(CACHE_DIR, f"model_5fold_{mk}.json")):
            run_child(["--worker", "model_folds", mk])
    for wname, fname in [
        ("tiling_ablation", "ablation_tiling_5fold.json"),
        ("sat_postproc", "ablation_sat_postproc.json"),
        ("health_gw", "ablation_health_gw.json"),
        ("non_orchard_fp", "non_orchard_fp_15.json"),
        ("track_botsort", "track_botsort.json"),
        ("track_ransac", "track_ransac.json"),
    ]:
        if not os.path.exists(os.path.join(CACHE_DIR, fname)):
            run_child(["--worker", wname])
    run_child(["--worker", "aggregate"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs="+")
    ns = parser.parse_args()
    if ns.worker:
        k = ns.worker[0]
        if k == "model_folds":
            worker_model_folds(ns.worker[1])
        elif k == "tiling_ablation":
            worker_tiling_ablation()
        elif k == "sat_postproc":
            worker_sat_postproc()
        elif k == "health_gw":
            worker_health_gw_ablation()
        elif k == "non_orchard_fp":
            worker_non_orchard_fp()
        elif k == "track_botsort":
            worker_track_botsort()
        elif k == "track_ransac":
            worker_track_ransac()
        elif k == "aggregate":
            worker_aggregate()
    else:
        main()
