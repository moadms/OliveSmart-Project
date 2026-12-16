"""Helpers for the OliveSmart strategy-comparison notebook. No downloads or training on import."""
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

DJI_NAME = re.compile(r"DJI_(\d{14})_(\d{4})")


def parse_dji_name(name):
    match = DJI_NAME.search(str(name))
    if not match:
        raise ValueError(f"Not a DJI file name with timestamp and counter: {name}")
    return datetime.strptime(match.group(1), "%Y%m%d%H%M%S"), int(match.group(2))


def infer_flights(names, max_gap_seconds=300):
    """Group frames into flights: a new flight starts when the DJI counter decreases or the
    time gap is large. This is an inference from file names (spatial independence is not
    verified), so the evidence string must be kept next to any split built from it."""
    ordered = sorted(names, key=parse_dji_name)
    flights, current, previous = {}, 0, None
    for name in ordered:
        stamp, counter = parse_dji_name(name)
        if previous and (counter < previous[1] or (stamp - previous[0]).total_seconds() > max_gap_seconds):
            current += 1
        flights[name] = current
        previous = (stamp, counter)
    return flights


def group_split(flight_sizes, targets=(0.6, 0.2, 0.2), names=("train", "valid", "test")):
    """Deterministically assign whole flights to splits, largest first, to the split with the
    biggest remaining deficit. Every split must receive at least one flight."""
    if len(flight_sizes) < len(names):
        raise ValueError("Not enough flights to fill every split")
    total = sum(flight_sizes.values())
    filled = dict.fromkeys(names, 0)
    assignment = {}
    for flight, size in sorted(flight_sizes.items(), key=lambda kv: (-kv[1], kv[0])):
        empty = [n for n in names if not filled[n]]
        pool = empty if len(empty) >= len(flight_sizes) - len(assignment) else names
        choice = max(pool, key=lambda n: targets[names.index(n)] * total - filled[n])
        assignment[flight] = choice
        filled[choice] += size
    if not all(filled.values()):
        raise ValueError("A split received no flight; provide more flights or other targets")
    return assignment, filled


def leakage_diagnostic(names, split_of, held_out="test", reference="train", max_seconds=10):
    """Share of held-out frames that have a reference-split frame immediately next to them in
    capture order (and within `max_seconds`). High values mean overlapping neighbours leak."""
    ordered = sorted(names, key=parse_dji_name)
    stamps = [parse_dji_name(n)[0] for n in ordered]
    adjacent = close = total = 0
    for index, name in enumerate(ordered):
        if split_of[name] != held_out:
            continue
        total += 1
        neighbours = [j for j in (index - 1, index + 1) if 0 <= j < len(ordered)
                      and split_of[ordered[j]] == reference]
        adjacent += bool(neighbours)
        close += any(abs((stamps[j] - stamps[index]).total_seconds()) <= max_seconds for j in neighbours)
    return {"held_out_frames": total, "adjacent_to_reference_share": adjacent / total if total else None,
            "adjacent_within_seconds_share": close / total if total else None, "max_seconds": max_seconds}


def degrade_to_gsd(image, factor, blur_sigma=0.6, jpeg_quality=80):
    """Simulate a coarser sensor: blur, downsample by `factor`, JPEG, return at the reduced size.
    A simulation, never a substitute for real satellite imagery."""
    import cv2
    if factor < 1:
        raise ValueError("factor must be >= 1")
    blurred = cv2.GaussianBlur(image, (0, 0), blur_sigma * factor / 2) if factor > 1 else image
    height, width = image.shape[:2]
    small = cv2.resize(blurred, (max(1, round(width / factor)), max(1, round(height / factor))),
                       interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def paired_bootstrap(values_a, values_b, samples=2000, seed=42, statistic=np.mean):
    """Paired image-level bootstrap of statistic(a) - statistic(b); 95% percentile interval."""
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError("Paired samples must be non-empty vectors of equal length")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(a), (samples, len(a)))
    diff = np.array([statistic(a[d]) - statistic(b[d]) for d in draws])
    return {"mean_diff": float(statistic(a) - statistic(b)),
            "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "ci_excludes_zero": bool(np.percentile(diff, 2.5) > 0 or np.percentile(diff, 97.5) < 0)}


def paired_bootstrap_f1(per_image_a, per_image_b, samples=2000, seed=42):
    """Paired bootstrap of F1(a) - F1(b) over the same scenes; per_image_* come from evaluate_scenes."""
    a = {k: np.asarray(per_image_a[k]) for k in ("tp", "fp", "fn")}
    b = {k: np.asarray(per_image_b[k]) for k in ("tp", "fp", "fn")}
    if len(a["tp"]) != len(b["tp"]) or not len(a["tp"]):
        raise ValueError("Paired runs must cover the same non-empty scene list")

    def f1(counts, idx):
        tp, fp, fn = (counts[k][idx].sum() for k in ("tp", "fp", "fn"))
        return 2 * tp / max(1, 2 * tp + fp + fn)

    full = np.arange(len(a["tp"]))
    rng = np.random.default_rng(seed)
    diff = np.array([f1(a, d) - f1(b, d) for d in rng.integers(0, len(full), (samples, len(full)))])
    low, high = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
    return {"mean_diff": float(f1(a, full) - f1(b, full)), "ci95": [low, high],
            "ci_excludes_zero": bool(low > 0 or high < 0)}


def pareto_front(points):
    """points: {name: (error, latency)}, both lower-is-better. Returns names not dominated."""
    front = []
    for name, (error, latency) in points.items():
        dominated = any(e <= error and l <= latency and (e < error or l < latency)
                        for other, (e, l) in points.items() if other != name)
        if not dominated:
            front.append(name)
    return sorted(front)


def box_iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _ranked_matches(rows, predictions, threshold, confidence=0.0):
    ranked = sorted(((box[4], row["scene_id"], box) for row in rows
                     for box in predictions[row["scene_id"]]["boxes"] if box[4] >= confidence),
                    key=lambda item: -item[0])
    truth = {row["scene_id"]: row["boxes"] for row in rows}
    used = {key: set() for key in truth}
    hits = []
    for _, key, box in ranked:
        score, index = max(((box_iou(box, gt), i) for i, gt in enumerate(truth[key]) if i not in used[key]),
                           default=(0.0, -1))
        hit = score >= threshold
        if hit:
            used[key].add(index)
        hits.append(int(hit))
    return hits


def _average_precision(hits, total_truth):
    cumulative, points = 0, []
    for index, hit in enumerate(hits, 1):
        cumulative += hit
        points.append((cumulative / total_truth, cumulative / index))
    return sum(max((p for r, p in points if r >= level / 100), default=0.0) for level in range(101)) / 101


def evaluate_scenes(rows, predictions, confidence, with_ap=True):
    """rows: [{'scene_id','boxes'}]; predictions: {scene_id: {'boxes': [[x1,y1,x2,y2,conf]]}}.
    AP uses 101-point interpolation over scenes (not the COCO area/maxDet protocol). Per-image
    arrays are returned so that paired bootstrap tests can be run between configurations."""
    total = sum(len(r["boxes"]) for r in rows)
    if not rows or not total:
        raise ValueError("Evaluation needs scenes with annotated objects")
    ap = [_average_precision(_ranked_matches(rows, predictions, 0.5 + 0.05 * i), total) for i in range(10)] \
        if with_ap else [None] * 10
    tp, fp, fn, predicted, truth = [], [], [], [], []
    for row in rows:
        boxes = [b for b in predictions[row["scene_id"]]["boxes"] if b[4] >= confidence]
        single = {row["scene_id"]: {"boxes": boxes}}
        hits = sum(_ranked_matches([row], single, 0.5))
        tp.append(hits)
        fp.append(len(boxes) - hits)
        fn.append(len(row["boxes"]) - hits)
        predicted.append(len(boxes))
        truth.append(len(row["boxes"]))
    tp_s, fp_s, fn_s = sum(tp), sum(fp), sum(fn)
    precision, recall = tp_s / max(1, tp_s + fp_s), tp_s / max(1, tp_s + fn_s)
    error = np.array(predicted) - np.array(truth)
    return {"AP50": ap[0], "mAP50-95": sum(ap) / 10 if with_ap else None, "precision": precision, "recall": recall,
            "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "count_MAE": float(np.abs(error).mean()), "count_bias": float(error.mean()),
            "count_RMSE": float(math.sqrt((error ** 2).mean())),
            "scenes": len(rows), "objects": total, "confidence": confidence,
            "per_image": {"tp": tp, "fp": fp, "fn": fn, "predicted": predicted, "truth": truth}}


def choose_confidence(rows, predictions, grid):
    """Pick the confidence maximising F1 (ties: lower count MAE). Call on validation data only."""
    scored = [(evaluate_scenes(rows, predictions, c, with_ap=False), c) for c in grid]
    best = max(scored, key=lambda item: (item[0]["F1"], -item[0]["count_MAE"]))
    return best[1]


def detect_scenes(model, rows, imgsz=640, floor=0.05, iou=0.5, device=0):
    """Run an Ultralytics detector on full scenes, keeping everything above `floor` so one pass
    serves every later threshold. rows need 'scene_id' and 'image' (path)."""
    import time
    predictions = {}
    for row in rows:
        begin = time.perf_counter()
        result = model.predict(str(row["image"]), imgsz=imgsz, conf=floor, iou=iou, max_det=3000,
                               device=device, verbose=False)[0]
        latency = (time.perf_counter() - begin) * 1000
        boxes = [[*xyxy, float(conf)] for xyxy, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]
        predictions[row["scene_id"]] = {"boxes": boxes, "latency_ms": latency}
    return predictions


def read_yolo_labels(label_path, width, height):
    boxes = []
    for line in Path(label_path).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"Malformed label line in {label_path}: {line!r}")
        cx, cy, w, h = (float(v) for v in parts[1:])
        boxes.append([(cx - w / 2) * width, (cy - h / 2) * height,
                      (cx + w / 2) * width, (cy + h / 2) * height])
    return boxes


def materialize_yolo(rows, root, class_name="tree", transform=None):
    """rows: [{'name','image','label','split'}]. Copies (or transforms) images and labels into a
    YOLO tree under `root` and writes data.yaml. `transform(bgr) -> bgr` must keep the aspect
    ratio so normalised labels stay valid (used for the sensor-degradation simulation)."""
    import shutil
    import cv2
    root = Path(root)
    for row in rows:
        for kind in ("images", "labels"):
            (root / kind / row["split"]).mkdir(parents=True, exist_ok=True)
        target = root / "images" / row["split"] / Path(row["image"]).name
        if transform is None:
            shutil.copy2(row["image"], target)
        else:
            image = cv2.imread(str(row["image"]))
            if not cv2.imwrite(str(target), transform(image)):
                raise ValueError(f"Could not write {target}")
        shutil.copy2(row["label"], root / "labels" / row["split"] / (target.stem + ".txt"))
    splits = {r["split"] for r in rows}
    if not {"train", "valid"} <= splits:
        raise ValueError("train and valid splits are required")
    lines = [f"path: {root.resolve().as_posix()}", "train: images/train", "val: images/valid"]
    if "test" in splits:
        lines.append("test: images/test")
    lines += ["names:", f"  0: {class_name}"]
    (root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root / "data.yaml"


def rows_from_yolo_dir(root, split):
    """Scene rows (pixel boxes) read from a YOLO tree such as the one materialize_yolo writes."""
    from PIL import Image
    rows = []
    for image in sorted((Path(root) / "images" / split).glob("*.jpg")):
        label = Path(root) / "labels" / split / (image.stem + ".txt")
        with Image.open(image) as opened:
            width, height = opened.size
        rows.append({"scene_id": f"{split}/{image.name}", "image": image,
                     "boxes": read_yolo_labels(label, width, height)})
    return rows


def median_box_px(rows):
    sizes = [math.sqrt((b[2] - b[0]) * (b[3] - b[1])) for r in rows for b in r["boxes"]]
    return float(np.median(sizes)) if sizes else None


def bland_altman(predicted, truth):
    """Bias and 95% limits of agreement of per-image counts (predicted - truth)."""
    diff = np.asarray(predicted, float) - np.asarray(truth, float)
    bias, spread = float(diff.mean()), float(1.96 * diff.std(ddof=1)) if len(diff) > 1 else 0.0
    return {"bias": bias, "lower_limit": bias - spread, "upper_limit": bias + spread}


def simulate_flight(image, boxes_xyxy, window=(480, 320), frames=60, step=(7.0, 0.0), jitter=1.5,
                    zoom_per_frame=0.0, min_visibility=0.6, seed=0):
    """Pan a window across a still annotated image to mimic a drone moving over a field.
    Ground-truth identities are the annotation indices. This is a controlled simulation: no
    real occlusion, wind, rolling shutter or illumination change."""
    import cv2
    rng = np.random.default_rng(seed)
    width, height = window
    out_frames, truth = [], []
    for t in range(frames):
        zoom = 1.0 + zoom_per_frame * t
        ox = step[0] * t + rng.normal(0, jitter)
        oy = step[1] * t + rng.normal(0, jitter)
        matrix = np.array([[zoom, 0, -ox * zoom], [0, zoom, -oy * zoom]], dtype=np.float32)
        out_frames.append(cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REFLECT))
        visible = []
        for identity, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
            bx1, by1, bx2, by2 = (x1 - ox) * zoom, (y1 - oy) * zoom, (x2 - ox) * zoom, (y2 - oy) * zoom
            cx1, cy1, cx2, cy2 = max(0, bx1), max(0, by1), min(width, bx2), min(height, by2)
            area = max(1e-9, (bx2 - bx1) * (by2 - by1))
            if cx2 > cx1 and cy2 > cy1 and (cx2 - cx1) * (cy2 - cy1) / area >= min_visibility:
                visible.append((identity, cx1, cy1, cx2, cy2))
        truth.append(visible)
    return out_frames, truth


def _iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def mot_metrics(truth, predictions, iou_threshold=0.5):
    """truth/predictions: per frame lists of (id, x1, y1, x2, y2). Returns MOTA, IDF1, ID switches,
    fragmentations, identity inflation (distinct predicted ids / distinct truth ids)."""
    from scipy.optimize import linear_sum_assignment
    tp = fp = fn = switches = fragments = 0
    last_match, last_seen_matched = {}, {}
    pair_frames = defaultdict(int)
    truth_frames, pred_frames = defaultdict(int), defaultdict(int)
    truth_ids, pred_ids = set(), set()
    for frame, (gts, preds) in enumerate(zip(truth, predictions)):
        for gt in gts:
            truth_frames[gt[0]] += 1
            truth_ids.add(gt[0])
        for pred in preds:
            pred_frames[pred[0]] += 1
            pred_ids.add(pred[0])
        matches = []
        if gts and preds:
            cost = np.array([[1 - _iou(g[1:], p[1:]) for p in preds] for g in gts])
            rows, cols = linear_sum_assignment(cost)
            matches = [(r, c) for r, c in zip(rows, cols) if 1 - cost[r, c] >= iou_threshold]
        tp += len(matches)
        fp += len(preds) - len(matches)
        fn += len(gts) - len(matches)
        matched_truth = set()
        for r, c in matches:
            gt_id, pred_id = gts[r][0], preds[c][0]
            pair_frames[(gt_id, pred_id)] += 1
            matched_truth.add(gt_id)
            if gt_id in last_match and last_match[gt_id] != pred_id:
                switches += 1
            if gt_id in last_seen_matched and last_seen_matched[gt_id] != frame - 1:
                fragments += 1
            last_match[gt_id] = pred_id
            last_seen_matched[gt_id] = frame
    total_truth = sum(truth_frames.values())
    idtp = 0
    if pair_frames:
        t_list, p_list = sorted(truth_ids), sorted(pred_ids)
        gain = np.zeros((len(t_list), len(p_list)))
        for (gt_id, pred_id), count in pair_frames.items():
            gain[t_list.index(gt_id), p_list.index(pred_id)] = count
        rows, cols = linear_sum_assignment(-gain)
        idtp = int(gain[rows, cols].sum())
    total_pred = sum(pred_frames.values())
    idf1 = 2 * idtp / (total_truth + total_pred) if total_truth + total_pred else None
    return {"MOTA": 1 - (fp + fn + switches) / total_truth if total_truth else None,
            "IDF1": idf1, "ID_switches": switches, "fragmentations": fragments,
            "TP": tp, "FP": fp, "FN": fn, "truth_identities": len(truth_ids),
            "predicted_identities": len(pred_ids),
            "identity_inflation": len(pred_ids) / len(truth_ids) if truth_ids else None}
