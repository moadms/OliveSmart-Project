"""Evaluate the *application* drone pipeline against the plain detector.

Inference only (no training, no network). The model is run once per image and scale at a low
confidence floor; every variant and threshold is then derived from that cache, so all numbers
come from the same raw predictions. Thresholds are chosen on the validation split only and the
test split is scored once per variant.

The OTD publisher splits are not proven independent (same day / probably same flight, one
species label "tree"), so these figures compare configurations on one dataset; they are not an
estimate of field performance.
"""
import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

import olive_colab_pipeline as pipeline  # noqa: E402

CONF_GRID = [0.16, 0.25, 0.35, 0.45, 0.55, 0.60, 0.70, 0.80]
FLOOR = 0.05


class CachedDetector:
    """Runs the real model once per (image, imgsz) and serves any confidence >= FLOOR."""

    def __init__(self, model):
        self.model = model
        self.cache = {}
        self.inference_seconds = 0.0

    def predict(self, source, imgsz=640, conf=0.25, iou=0.45, batch=1, verbose=False, **_):
        images = source if isinstance(source, list) else [source]
        results = []
        for image in images:
            key = (hashlib.md5(np.ascontiguousarray(image).tobytes()).hexdigest(), imgsz)
            if key not in self.cache:
                begin = time.perf_counter()
                raw = self.model.predict(image, imgsz=imgsz, conf=FLOOR, iou=iou, batch=1,
                                         max_det=3000, verbose=False)[0]
                self.inference_seconds += time.perf_counter() - begin
                self.cache[key] = (raw.boxes.xyxy.cpu().numpy(), raw.boxes.conf.cpu().numpy())
            xyxy, scores = self.cache[key]
            keep = scores >= conf
            results.append(SimpleNamespace(boxes=[
                SimpleNamespace(xyxy=np.array([box]), conf=np.array([score]))
                for box, score in zip(xyxy[keep], scores[keep])]))
        return results


def load_split(archive, split):
    rows = []
    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        for name in sorted(n for n in names if "/images/" in n and n.lower().endswith(".jpg")):
            label_name = name.replace("/images/", "/labels/")[:-4] + ".txt"
            if label_name not in names:
                raise ValueError(f"Missing label for {name}")
            image = cv2.imdecode(np.frombuffer(bundle.read(name), np.uint8), cv2.IMREAD_COLOR)
            height, width = image.shape[:2]
            boxes = []
            for line in bundle.read(label_name).decode("utf-8").splitlines():
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 5 or parts[0] != "0":
                    raise ValueError(f"Unexpected label line in {label_name}: {line!r}")
                cx, cy, w, h = (float(v) for v in parts[1:])
                boxes.append([(cx - w / 2) * width, (cy - h / 2) * height,
                              (cx + w / 2) * width, (cy + h / 2) * height])
            rows.append({"scene_id": f"{split}/{Path(name).name}", "group_id": split,
                         "boxes": boxes, "area_ha": 0.0, "image": image})
    return rows


def raw_variant(detector, imgsz):
    def run(row, conf):
        result = detector.predict(row["image"], imgsz=imgsz, conf=conf)[0]
        return [[*b.xyxy[0].tolist(), float(b.conf[0])] for b in result.boxes]
    return run


def app_variant(detector, analyzer, imgsz, sahi):
    def run(row, conf):
        analyzer.get_drone_model = lambda: detector
        image = row["image"]
        kept = analyzer._detect_uav_trees(image, analyzer._gray_world(image), roi_poly=None,
                                          imgsz=imgsz, conf=conf, allow_sahi=sahi)
        return [[x1, y1, x2, y2, score] for x1, y1, x2, y2, score in kept]
    return run


def predictions_for(rows, runner, conf):
    return {row["scene_id"]: {"boxes": runner(row, conf), "latency_ms": 0.0} for row in rows}


def per_image_counts(rows, predictions, confidence, threshold=0.5):
    tp, fp, fn, predicted, truth = [], [], [], [], []
    for row in rows:
        boxes = sorted((b for b in predictions[row["scene_id"]]["boxes"] if b[4] >= confidence),
                       key=lambda b: -b[4])
        used, hits = set(), 0
        for box in boxes:
            score, index = max(((pipeline.iou(box, gt), i) for i, gt in enumerate(row["boxes"])
                                if i not in used), default=(0, -1))
            if score >= threshold:
                used.add(index)
                hits += 1
        tp.append(hits)
        fp.append(len(boxes) - hits)
        fn.append(len(row["boxes"]) - hits)
        predicted.append(len(boxes))
        truth.append(len(row["boxes"]))
    return {key: np.array(value) for key, value in
            dict(tp=tp, fp=fp, fn=fn, predicted=predicted, truth=truth).items()}


def summary(counts, indices=None):
    pick = (lambda a: a) if indices is None else (lambda a: a[indices])
    tp, fp, fn = (pick(counts[k]).sum() for k in ("tp", "fp", "fn"))
    error = pick(counts["predicted"]) - pick(counts["truth"])
    return {"F1": float(2 * tp / max(1, 2 * tp + fp + fn)), "precision": float(tp / max(1, tp + fp)),
            "recall": float(tp / max(1, tp + fn)), "count_MAE": float(np.abs(error).mean()),
            "count_bias": float(error.mean()), "TP": int(tp), "FP": int(fp), "FN": int(fn)}


def bootstrap(counts_by_name, reference, samples=2000, seed=42):
    """95% percentile CIs per variant and paired differences against a reference variant."""
    rng = np.random.default_rng(seed)
    size = len(next(iter(counts_by_name.values()))["truth"])
    draws = rng.integers(0, size, (samples, size))
    stats = {name: [summary(counts, d) for d in draws] for name, counts in counts_by_name.items()}
    out = {}
    for name, values in stats.items():
        entry = {}
        for metric in ("F1", "count_MAE"):
            series = np.array([v[metric] for v in values])
            entry[metric] = [float(np.percentile(series, 2.5)), float(np.percentile(series, 97.5))]
            if name != reference:
                ref = np.array([v[metric] for v in stats[reference]])
                delta = series - ref
                entry[f"{metric}_diff_vs_{reference}"] = {
                    "mean": float(delta.mean()),
                    "ci95": [float(np.percentile(delta, 2.5)), float(np.percentile(delta, 97.5))]}
        out[name] = entry
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--valid-zip", default=str(ROOT / "dataset_extracted/training_sources/_archives/valid.zip"))
    parser.add_argument("--test-zip", default=str(ROOT / "dataset_extracted/training_sources/_archives/test.zip"))
    parser.add_argument("--output", default=str(ROOT / "evaluation/results/drone_pipeline_eval.json"))
    parser.add_argument("--limit", type=int, default=0, help="debug: first N images per split")
    args = parser.parse_args()

    import drone_media_analyzer as analyzer
    from model_registry import load_detector

    detector = CachedDetector(load_detector("drone"))
    valid = load_split(args.valid_zip, "valid")
    test = load_split(args.test_zip, "test")
    if args.limit:
        valid, test = valid[:args.limit], test[:args.limit]

    variants = {
        "detector_640": raw_variant(detector, 640),
        "detector_960": raw_variant(detector, 960),
        "app_global_640": app_variant(detector, analyzer, 640, False),
        "app_sahi_640": app_variant(detector, analyzer, 640, True),
    }
    report = {"note": "Same-dataset configuration comparison; OTD splits not proven independent; "
                      "class 'tree' not verified as olive; no verified negatives.",
              "conf_grid": CONF_GRID, "valid_scenes": len(valid), "test_scenes": len(test),
              "valid_objects": sum(len(r["boxes"]) for r in valid),
              "test_objects": sum(len(r["boxes"]) for r in test), "variants": {}}
    test_counts = {}
    for name, runner in variants.items():
        begin = time.time()
        grid = []
        for conf in CONF_GRID:
            counts = per_image_counts(valid, predictions_for(valid, runner, conf), conf)
            grid.append({"confidence": conf, **summary(counts)})
        chosen = max(grid, key=lambda g: (g["F1"], -g["count_MAE"]))["confidence"]
        test_pred = predictions_for(test, runner, min(CONF_GRID))
        metrics = pipeline.scene_metrics(test, test_pred, chosen)
        counts = per_image_counts(test, test_pred, chosen)
        test_counts[name] = counts
        test_counts[f"{name}@0.16"] = per_image_counts(test, test_pred, 0.16)
        report["variants"][name] = {
            "valid_grid": grid, "confidence_chosen_on_valid": chosen,
            "test_at_chosen": {**summary(counts), "AP50": metrics["AP50"], "mAP50-95": metrics["mAP50-95"]},
            "test_at_app_default_0.16": summary(test_counts[f"{name}@0.16"]),
            "seconds": round(time.time() - begin, 1)}
        print(name, json.dumps(report["variants"][name]["test_at_chosen"]), flush=True)

    report["bootstrap_test"] = bootstrap(test_counts, reference="detector_640")
    truth = test_counts["detector_640"]["truth"]
    bins = np.array_split(np.argsort(truth), 3)
    report["density_bins_test_MAE"] = {
        name: [{"gt_per_image_range": [int(truth[b].min()), int(truth[b].max())],
                "count_MAE": summary(counts, b)["count_MAE"]} for b in bins]
        for name, counts in test_counts.items() if "@" not in name}
    report["model_inference_seconds"] = round(detector.inference_seconds, 1)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("written", args.output)


if __name__ == "__main__":
    main()
