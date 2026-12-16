"""Cross-site check of the DEPLOYED drone detector on the OliveTreeCrownsDb (Meknes) originals.

Inference only. The detector was trained on OTD; Meknes is another farm, camera and altitude, so
this measures how much of the OTD score survives a site change. The 46 originals are cut into
windows rescaled to 960x640 so that the median crown size matches a chosen target in pixels
(OTD median is ~125 px at 960x640). Ground truth boxes visible for >= 50 % are positives; boxes
visible 10-50 % are 'ignore' regions (a detection on them is neither a hit nor a false positive).

No threshold is tuned on Meknes for the headline numbers: the deployed value (0.6, chosen on OTD
validation) is reported first, and the best-F1 threshold is reported separately as an oracle.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "notebooks"))

import drone_pipeline_eval as dpe  # noqa: E402
import olive_colab_pipeline as pipeline  # noqa: E402

TILE_W, TILE_H = 960, 640
DEPLOYED_CONF = 0.6
GRID = [0.16, 0.25, 0.35, 0.45, 0.55, 0.60, 0.70, 0.80]


def starts(length, size):
    count = max(1, math.ceil(length / size))
    return [0] if count == 1 else [round(i * (length - size) / (count - 1)) for i in range(count)]


def tiles_for(image_path, label_path, target_crown_px, native_crown_px):
    image = cv2.imread(str(image_path))
    height, width = image.shape[:2]
    scale = target_crown_px / native_crown_px
    win_w, win_h = round(TILE_W / scale), round(TILE_H / scale)
    truth = []
    for line in Path(label_path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            cx, cy, w, h = (float(v) for v in parts[1:])
            truth.append([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
    for y0 in starts(height, win_h):
        for x0 in starts(width, win_w):
            crop = image[y0:y0 + win_h, x0:x0 + win_w]
            tile = cv2.resize(crop, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
            positives, ignored = [], []
            for x1, y1, x2, y2 in truth:
                cx1, cy1 = max(x1, x0), max(y1, y0)
                cx2, cy2 = min(x2, x0 + win_w), min(y2, y0 + win_h)
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                visible = (cx2 - cx1) * (cy2 - cy1) / ((x2 - x1) * (y2 - y1))
                box = [(cx1 - x0) * scale, (cy1 - y0) * scale, (cx2 - x0) * scale, (cy2 - y0) * scale]
                if visible >= 0.5:
                    positives.append(box)
                elif visible >= 0.1:
                    ignored.append(box)
            if positives:
                yield {"scene_id": f"{Path(image_path).stem}@{x0},{y0}", "group_id": Path(image_path).stem,
                       "boxes": positives, "ignore": ignored, "area_ha": 0.0, "image": tile}


def drop_ignored(boxes, ignore):
    kept = []
    for box in boxes:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if any(pipeline.iou(box, ig) >= 0.3 or (ig[0] <= cx <= ig[2] and ig[1] <= cy <= ig[3]) for ig in ignore):
            continue
        kept.append(box)
    return kept


def evaluate_rows(rows, floor_pred):
    rows = [r for r in rows if r["scene_id"] in floor_pred]
    deployed = dpe.per_image_counts(rows, floor_pred, DEPLOYED_CONF)
    sweep = [{"confidence": c, **dpe.summary(dpe.per_image_counts(rows, floor_pred, c))} for c in GRID]
    oracle = max(sweep, key=lambda s: (s["F1"], -s["count_MAE"]))
    metrics = pipeline.scene_metrics(rows, floor_pred, DEPLOYED_CONF)
    truth, predicted = deployed["truth"], deployed["predicted"]
    diff = predicted - truth
    spread = float(1.96 * diff.std(ddof=1)) if len(diff) > 1 else 0.0
    return {"tiles": len(rows), "objects": int(truth.sum()),
            "at_deployed_conf_0.6": {**dpe.summary(deployed), "AP50": metrics["AP50"], "mAP50-95": metrics["mAP50-95"],
                                     "predicted_over_truth_total": float(predicted.sum() / max(1, truth.sum())),
                                     "bland_altman": {"bias": float(diff.mean()), "lower": float(diff.mean() - spread),
                                                      "upper": float(diff.mean() + spread)}},
            "oracle_best_F1_on_meknes": oracle, "sweep": sweep}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meknes", default=str(ROOT / "dataset_extracted/training_sources/Meknes_1x1"))
    parser.add_argument("--crown-px", type=float, nargs="+", default=[125.0])
    parser.add_argument("--native-crown-px", type=float, default=155.0, help="median crown size in the originals")
    parser.add_argument("--images", type=int, default=0, help="debug/subset: first N originals")
    parser.add_argument("--app-images", type=int, default=12, help="originals also run through the app pipeline")
    parser.add_argument("--output", default=str(ROOT / "evaluation/results/cross_site_meknes.json"))
    args = parser.parse_args()

    import drone_media_analyzer as analyzer
    from model_registry import load_detector

    detector = dpe.CachedDetector(load_detector("drone"))
    images = sorted(Path(args.meknes, "images").glob("*.JPG"))
    if args.images:
        images = images[:args.images]
    report = {"note": "Deployed OTD-trained detector on another farm; Meknes species/labels not independently verified; "
                      "no negatives; windows rescaled to match crown size; oracle threshold is tuned on the test data.",
              "deployed_confidence_from_OTD_validation": DEPLOYED_CONF, "originals": len(images), "scales": {}}
    for target in args.crown_px:
        begin = time.time()
        subset_names = {p.stem for p in images[:args.app_images]}
        runners = {"detector_640": (dpe.raw_variant(detector, 640), False),
                   "app_sahi_640": (dpe.app_variant(detector, analyzer, 640, True), True)}
        rows, predictions = [], {name: {} for name in runners}
        for image_path in images:
            label = Path(args.meknes, "labels", image_path.stem + ".txt")
            for row in tiles_for(image_path, label, target, args.native_crown_px):
                for name, (runner, subset_only) in runners.items():
                    if subset_only and row["group_id"] not in subset_names:
                        continue
                    predictions[name][row["scene_id"]] = {
                        "boxes": drop_ignored(runner(row, min(GRID)), row["ignore"]), "latency_ms": 0.0}
                row.pop("image")
                rows.append(row)
        entry = {"target_crown_px": target, "detector_640": evaluate_rows(rows, predictions["detector_640"])}
        if predictions["app_sahi_640"]:
            same_subset = {k: v for k, v in predictions["detector_640"].items() if k in predictions["app_sahi_640"]}
            entry["app_pipeline_subset"] = {"originals": len(subset_names),
                                            "app_sahi_640": evaluate_rows(rows, predictions["app_sahi_640"]),
                                            "detector_640_same_subset": evaluate_rows(rows, same_subset)}
        entry["seconds"] = round(time.time() - begin, 1)
        report["scales"][str(target)] = entry
        d = entry["detector_640"]["at_deployed_conf_0.6"]
        print(f"crown~{target}px tiles={entry['detector_640']['tiles']} F1={d['F1']:.3f} P={d['precision']:.3f} "
              f"R={d['recall']:.3f} AP50={d['AP50']:.3f} MAE={d['count_MAE']:.2f} pred/true={d['predicted_over_truth_total']:.2f}", flush=True)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("written", args.output)


if __name__ == "__main__":
    main()
