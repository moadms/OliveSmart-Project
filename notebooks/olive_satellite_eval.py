"""Evaluate satellite olive detectors on real Esri tiles with crowns transferred from RTK drone labels.

Selection (candidate model, upsample factor, confidence) uses only the validation zone; the test
zone is read once with the frozen configuration. Metrics are restricted to the area covered by the
drone photos (where labels are complete) intersected with the zone.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np


def greedy_center_match(pred_xy, scores, gt_xy, radius):
    """Match predictions to ground truth by descending score within a centre radius."""
    order = np.argsort(-np.asarray(scores))
    used = np.zeros(len(gt_xy), bool)
    tp = np.zeros(len(pred_xy), bool)
    gt_xy = np.asarray(gt_xy, np.float64).reshape(-1, 2)
    for i in order:
        if not len(gt_xy):
            break
        d = np.hypot(gt_xy[:, 0] - pred_xy[i][0], gt_xy[:, 1] - pred_xy[i][1])
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= radius:
            used[j] = True
            tp[i] = True
    return tp


def greedy_iou_match(pred_boxes, scores, gt_boxes, threshold=0.5):
    order = np.argsort(-np.asarray(scores))
    gt = np.asarray(gt_boxes, np.float64).reshape(-1, 4)
    used = np.zeros(len(gt), bool)
    tp = np.zeros(len(pred_boxes), bool)
    area_g = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    for i in order:
        if not len(gt):
            break
        b = pred_boxes[i]
        ix = np.clip(np.minimum(b[2], gt[:, 2]) - np.maximum(b[0], gt[:, 0]), 0, None)
        iy = np.clip(np.minimum(b[3], gt[:, 3]) - np.maximum(b[1], gt[:, 1]), 0, None)
        inter = ix * iy
        iou = inter / np.maximum((b[2] - b[0]) * (b[3] - b[1]) + area_g - inter, 1e-9)
        iou[used] = -1
        j = int(np.argmax(iou))
        if iou[j] >= threshold:
            used[j] = True
            tp[i] = True
    return tp


def average_precision(scores, tp, n_gt):
    """101-point interpolated AP (not the full COCO protocol)."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores))
    hits = np.asarray(tp, float)[order]
    cum_tp = np.cumsum(hits)
    recall = cum_tp / n_gt
    precision = cum_tp / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0, 1, 101)
    values = [envelope[recall >= r].max() if np.any(recall >= r) else 0.0 for r in points]
    return float(np.mean(values))


def cell_counts(region, gt_xy, pred_xy, cell_px, min_cover=0.9):
    h, w = region.shape
    errors, gt_total, pred_total = [], 0, 0
    for y in range(0, h - cell_px + 1, cell_px):
        for x in range(0, w - cell_px + 1, cell_px):
            if region[y:y + cell_px, x:x + cell_px].mean() < min_cover:
                continue
            def inside(points):
                p = np.asarray(points).reshape(-1, 2)
                return int(np.sum((p[:, 0] >= x) & (p[:, 0] < x + cell_px) & (p[:, 1] >= y) & (p[:, 1] < y + cell_px)))
            g, p = inside(gt_xy), inside(pred_xy)
            errors.append(p - g)
            gt_total += g
            pred_total += p
    errors = np.asarray(errors, float)
    return {
        "cells": int(len(errors)),
        "cell_size_px": int(cell_px),
        "count_MAE_per_cell": float(np.mean(np.abs(errors))) if len(errors) else float("nan"),
        "count_bias_per_cell": float(np.mean(errors)) if len(errors) else float("nan"),
        "trees_in_full_cells": int(gt_total),
        "predicted_in_full_cells": int(pred_total),
    }


def evaluate(pred, gt_boxes, region, m_per_px, conf, radius_m=1.5, far_m=3.0, cell_m=20.0):
    """pred: (N,5) boxes in mosaic px; gt_boxes: (M,4); region: bool mask of labelled area."""
    region = np.asarray(region, bool)
    if region.ndim != 2:
        raise ValueError("region must be a 2-D mask")
    def centers(b):
        b = np.asarray(b, np.float64).reshape(-1, 4)
        return np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2])

    def in_region(xy):
        if not len(xy):
            return np.zeros(0, bool)
        ix = np.clip(np.round(xy[:, 0]).astype(int), 0, region.shape[1] - 1)
        iy = np.clip(np.round(xy[:, 1]).astype(int), 0, region.shape[0] - 1)
        return region[iy, ix]

    gt_xy_all = centers(gt_boxes)
    gt_mask = in_region(gt_xy_all)
    gt_boxes, gt_xy = np.asarray(gt_boxes).reshape(-1, 4)[gt_mask], gt_xy_all[gt_mask]
    pred = np.asarray(pred, np.float64).reshape(-1, 5)
    pred = pred[in_region(centers(pred[:, :4]))]
    pred_xy = centers(pred[:, :4])
    radius = radius_m / m_per_px
    tp_all = greedy_center_match(pred_xy, pred[:, 4], gt_xy, radius)
    ap_center = average_precision(pred[:, 4], tp_all, len(gt_xy))
    ap50 = average_precision(pred[:, 4], greedy_iou_match(pred[:, :4], pred[:, 4], gt_boxes), len(gt_xy))
    keep = pred[:, 4] >= conf
    p, p_xy = pred[keep], pred_xy[keep]
    tp = greedy_center_match(p_xy, p[:, 4], gt_xy, radius)
    n_tp = int(tp.sum())
    precision = n_tp / max(1, len(p))
    recall = n_tp / max(1, len(gt_xy))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    far = 0
    if len(p_xy):
        if len(gt_xy):
            dmin = np.min(np.hypot(p_xy[:, None, 0] - gt_xy[None, :, 0], p_xy[:, None, 1] - gt_xy[None, :, 1]), axis=1)
        else:
            dmin = np.full(len(p_xy), np.inf)
        far = int(np.sum(~tp & (dmin > far_m / m_per_px)))
    area_ha = float(region.sum()) * m_per_px ** 2 / 10000.0
    return {
        "labelled_trees": int(len(gt_xy)),
        "predictions": int(len(p)),
        "true_positives": n_tp,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "AP_center_1_5m": ap_center,
        "AP50_iou": ap50,
        "count_error_total": int(len(p) - len(gt_xy)),
        "false_positives_far_from_any_tree": far,
        "far_false_positives_per_ha": far / area_ha if area_ha else float("nan"),
        "area_ha": area_ha,
        **cell_counts(region, gt_xy, p_xy, max(4, int(round(cell_m / m_per_px)))),
    }


def blob_baseline(image, m_per_px, min_contrast):
    """Classical dark-blob detector (difference of Gaussians), used only as a reference."""
    inv = 255.0 - cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dog = cv2.GaussianBlur(inv, (0, 0), 1.5) - cv2.GaussianBlur(inv, (0, 0), 6.0)
    peaks = (dog == cv2.dilate(dog, np.ones((9, 9), np.uint8))) & (dog > min_contrast)
    ys, xs = np.nonzero(peaks)
    r = 1.4 / m_per_px
    scores = dog[ys, xs] / 50.0
    return np.column_stack([xs - r, ys - r, xs + r, ys + r, scores]).astype(np.float32)


def run(args):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from satellite_inference import detect_crowns
    from ultralytics import YOLO

    data = json.loads(Path(args.eval_set).read_text(encoding="utf-8"))
    mosaic = cv2.imread(args.mosaic)
    zones = np.load(args.zone_map)
    footprint = cv2.imread(args.footprint, cv2.IMREAD_GRAYSCALE)
    footprint = (footprint[..., 0] if footprint.ndim == 3 else footprint) > 0
    mpp = float(data["meters_per_pixel"])
    gt = np.array([[t["x"] - t["w"] / 2, t["y"] - t["h"] / 2, t["x"] + t["w"] / 2, t["y"] + t["h"] / 2]
                   for t in data["trees"]], np.float32)
    regions = {"val": footprint & (zones == 1), "test": footprint & (zones == 2)}
    # Starts at the prediction floor (0.01) so the selected threshold is not clipped by the grid.
    confs = [0.01, 0.02, 0.03, 0.04] + [round(c, 3) for c in np.arange(0.05, 0.851, 0.025)]
    predictions = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        model = YOLO(path)
        if model.names != {0: "Olive_Tree"}:
            raise SystemExit(f"{name}: unexpected classes {model.names}")
        for factor in args.factors:
            predictions[(name, factor)] = detect_crowns(model, mosaic, mpp, conf=0.01, upsample=factor)
            print("PREDICTED", name, factor, len(predictions[(name, factor)]), flush=True)
    for c in (4, 6, 8, 10, 12):
        predictions[("blob_baseline", c)] = blob_baseline(mosaic, mpp, c)
    selection = []
    for (name, factor), pred in predictions.items():
        for conf in (confs if name != "blob_baseline" else [0.0]):
            m = evaluate(pred, gt, regions["val"], mpp, conf)
            selection.append({"model": name, "factor": factor, "conf": conf, **m})
    learned = [s for s in selection if s["model"] != "blob_baseline"]
    best = max(learned, key=lambda s: (round(s["F1"], 4), -s["count_MAE_per_cell"]))
    best_blob = max((s for s in selection if s["model"] == "blob_baseline"), key=lambda s: s["F1"])
    frozen = {"model": best["model"], "factor": best["factor"], "conf": best["conf"]}
    test = evaluate(predictions[(best["model"], best["factor"])], gt, regions["test"], mpp, best["conf"])
    blob_test = evaluate(predictions[("blob_baseline", best_blob["factor"])], gt, regions["test"], mpp, 0.0)
    report = {
        "selection_rule": "max F1 (centre distance <= 1.5 m) on the Esri validation zone; tie -> lower count MAE",
        "frozen_configuration": frozen,
        "validation": best,
        "test": test,
        "baseline_dog_blob": {"min_contrast": best_blob["factor"], "validation": best_blob, "test": blob_test},
        "imagery": data["imagery"],
        "meters_per_pixel": mpp,
        "limitations": data["limitations"],
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    Path(args.out).with_name(Path(args.out).stem + "_selection.json").write_text(json.dumps(selection), encoding="utf-8")
    print(json.dumps({"frozen": frozen, "val_F1": best["F1"], "test": test}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mosaic", required=True)
    parser.add_argument("--eval-set", required=True)
    parser.add_argument("--zone-map", required=True)
    parser.add_argument("--footprint", required=True)
    parser.add_argument("--models", nargs="+", required=True, help="name=path/to/best.pt")
    parser.add_argument("--factors", nargs="+", type=int, default=[3, 4, 5])
    parser.add_argument("--out", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
