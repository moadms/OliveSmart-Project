"""Standalone Colab helpers. No downloads or training happen on import."""
import csv
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def read_manifest(path, root, clip_boxes=False):
    required = {"scene_id", "group_id", "group_evidence", "sensor", "image", "label",
                "source", "licence", "species_verified", "negative_verified", "is_full_scene"}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Manifest missing columns: " + str(sorted(required - set(reader.fieldnames or []))))
        rows = list(reader)
    if not rows:
        raise ValueError("Empty manifest")
    from PIL import Image
    root = Path(root).resolve()
    seen, hashes, audit = set(), {}, {"clipped_boxes": 0, "boxes_outside_image": 0, "scenes": len(rows)}
    for row in rows:
        for key in ("scene_id", "group_id", "group_evidence", "source", "licence"):
            if not row[key].strip():
                raise ValueError(f"Missing {key}; no independent split can be claimed")
        if row["scene_id"] in seen or row["sensor"] not in ("satellite", "drone"):
            raise ValueError("Duplicate scene_id or invalid sensor")
        seen.add(row["scene_id"])
        if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in row["scene_id"]):
            raise ValueError("scene_id must be a safe filename")
        if row["is_full_scene"].lower() != "true":
            raise ValueError("Use FULL source scenes, not untraceable tiles")
        for key in ("image", "label"):
            file = (root / row[key]).resolve()
            if not file.is_relative_to(root) or not file.is_file():
                raise ValueError(f"Invalid/missing {key}: {row[key]}")
            row[key] = str(file)
        digest = sha256(row["image"])
        if digest in hashes:
            raise ValueError("Duplicate source image; resized/derived views must also share a global group")
        hashes[digest] = row["group_id"]
        row["image_sha256"] = digest
        row["label_sha256"] = sha256(row["label"])
        with Image.open(row["image"]) as image:
            row["width"], row["height"] = image.size
        row["boxes"] = []
        for line in Path(row["label"]).read_text().splitlines():
            values = line.split()
            if len(values) != 5:
                raise ValueError(f"{row['scene_id']}: expected YOLO detection labels, 5 columns")
            cls, cx, cy, w, h = map(float, values)
            if cls != 0 or not all(math.isfinite(v) for v in (cx, cy, w, h)) or w <= 0 or h <= 0:
                raise ValueError(f"{row['scene_id']}: only class 0 Olive_Tree with finite positive boxes")
            box = [cx - w/2, cy - h/2, cx + w/2, cy + h/2]
            if min(box) < 0 or max(box) > 1:
                audit["boxes_outside_image"] += 1
                audit["clipped_boxes"] += int(clip_boxes)
                if clip_boxes:
                    box = [max(0, min(1, v)) for v in box]
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f"{row['scene_id']}: box has no visible area after clipping")
            row["boxes"].append([box[i] * (row["width"] if i % 2 == 0 else row["height"]) for i in range(4)])
        row["area_ha"] = float(row.get("area_ha") or 0)
        if not math.isfinite(row["area_ha"]) or row["area_ha"] < 0:
            raise ValueError("Invalid area_ha; use independently measured scene footprint")
        if row["boxes"] and row["species_verified"].lower() != "true":
            raise ValueError(f"{row['scene_id']}: positive labels need species-verified olive trees")
        if not row["boxes"] and row["negative_verified"].lower() != "true":
            raise ValueError(f"{row['scene_id']}: empty labels need verified absence of olives")
    print("Label audit:", audit)
    if audit["boxes_outside_image"] and not clip_boxes:
        raise ValueError(f"{audit['boxes_outside_image']} boxes cross image edges. "
                         "Inspect labels then set CLIP_BOXES=True to clip visible extent and record the audit; "
                         "do not silently discard them.")
    return rows, audit


def grouped_split(rows, seed=42):
    groups = sorted({r["group_id"] for r in rows})
    if len(groups) < 5:
        raise ValueError("Need at least five independent provenance groups, not five tiles")
    sensors = {r["sensor"] for r in rows}
    if not sensors or not sensors.issubset({"satellite", "drone"}):
        raise ValueError("At least one valid sensor domain is required")
    rng = random.Random(seed)
    n_val = max(1, round(len(groups) * .15))
    n_test = max(1, round(len(groups) * .15))
    for _ in range(1000):
        rng.shuffle(groups)
        assignment = {g: ("val" if i < n_val else "test" if i < n_val+n_test else "train")
                      for i, g in enumerate(groups)}
        split = {s: [dict(r, split=s) for r in rows if assignment[r["group_id"]] == s]
                 for s in ("train", "val", "test")}
        valid = all(any(r["sensor"] == d and r["boxes"] for r in split[s])
                    for s in split for d in sensors)
        valid &= all(any(r["sensor"] == d and not r["boxes"] for r in split[s])
                     for s in ("val", "test") for d in sensors)
        if valid:
            return split
    raise ValueError("Cannot form grouped train/val/test with positive scenes in every partition and "
                     "verified negative scenes in validation and test for each sensor. Acquire independent "
                     "groups; never split overlapping tiles.")


def split_sizes(split):
    sensors = sorted({r["sensor"] for rows in split.values() for r in rows})
    return {s: {d: {"scenes": len(rr := [r for r in rows if r["sensor"] == d]),
                    "groups": len({r["group_id"] for r in rr}),
                    "objects": sum(len(r["boxes"]) for r in rr),
                    "negative_scenes": sum(not r["boxes"] for r in rr)}
                for d in sensors} for s, rows in split.items()}


def starts(length, size=640, stride=480):
    return [0] if length <= size else sorted(set(range(0, length-size+1, stride)) | {length-size})


def tile_dataset(split, destination, size=640, stride=480):
    from PIL import Image
    import yaml
    if not isinstance(size, int) or not isinstance(stride, int) or not 1 <= stride <= size:
        raise ValueError("Tile size/stride must be integers with 1 <= stride <= size; no uncovered gaps")
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Tile destination exists; choose a new RUN_ID instead of mixing datasets")
    domains = sorted({r["sensor"] for rows in split.values() for r in rows})
    tile_count = sum(len(starts(r["width"], size, stride)) * len(starts(r["height"], size, stride))
                     for rows in split.values() for r in rows)
    estimate = tile_count * size * size * 3
    if shutil.disk_usage(destination.parent).free < estimate:
        raise ValueError(f"Insufficient disk for {tile_count} tiles; conservative RGB estimate {estimate/2**30:.2f} GiB")
    print("Tile count:", tile_count, "conservative RGB GiB:", estimate/2**30)
    for domain in domains:
        for partition, rows in split.items():
            images = destination / domain / "images" / partition
            labels = destination / domain / "labels" / partition
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for row in rows:
                if row["sensor"] != domain:
                    continue
                with Image.open(row["image"]) as source:
                    source = source.convert("RGB")
                    for y in starts(source.height, size, stride):
                        for x in starts(source.width, size, stride):
                            tile = Image.new("RGB", (size, size))
                            tile.paste(source.crop((x, y, min(x+size, source.width), min(y+size, source.height))), (0, 0))
                            name = f"{row['scene_id']}_{x}_{y}"
                            tile.save(images / (name + ".jpg"), quality=95)
                            boxes = []
                            for a, b, c, d in row["boxes"]:
                                a, b, c, d = max(a, x)-x, max(b, y)-y, min(c, x+size)-x, min(d, y+size)-y
                                if c > a and d > b:
                                    boxes.append(f"0 {(a+c)/2/size} {(b+d)/2/size} {(c-a)/size} {(d-b)/size}")
                            (labels / (name + ".txt")).write_text("\n".join(boxes))
        config = {
            "path": str((destination/domain).resolve()), "train": "images/train",
            "val": "images/val", "names": {0: "Olive_Tree"}}
        if "test" in split:
            config["test"] = "images/test"
        (destination / domain / "data.yaml").write_text(yaml.safe_dump(config))


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0


def nms(boxes, threshold=.5):
    kept = []
    for box in sorted(boxes, key=lambda b: -b[4]):
        if all(iou(box, other) <= threshold for other in kept):
            kept.append(box)
    return kept


def predict_scenes(model, rows, mode="tile640"):
    from PIL import Image
    import torch
    output = {}
    for row in rows:
        with Image.open(row["image"]) as source:
            source = source.convert("RGB")
            boxes, elapsed = [], 0
            sizes = [max(source.size)] if mode == "full" else [640, 960] if mode == "dual" else [640]
            for size in sizes:
                for y in starts(source.height, size, max(1, int(size*.75))):
                    for x in starts(source.width, size, max(1, int(size*.75))):
                        tile = source.crop((x, y, min(x+size, source.width), min(y+size, source.height)))
                        torch.cuda.synchronize()
                        begin = time.perf_counter()
                        result = model.predict(tile, imgsz=640, conf=.001, iou=.5, max_det=3000,
                                               device=0, verbose=False)[0]
                        torch.cuda.synchronize()
                        elapsed += (time.perf_counter()-begin)*1000
                        for box, conf, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
                            if cls != 0:
                                raise ValueError("Checkpoint contains a non-olive class")
                            boxes.append([box[0]+x, box[1]+y, box[2]+x, box[3]+y, conf])
            begin = time.perf_counter()
            boxes = nms(boxes)
            elapsed += (time.perf_counter()-begin)*1000
            output[row["scene_id"]] = {"boxes": boxes, "latency_ms": elapsed}
    return output


def matched_predictions(rows, predictions, threshold=.5, confidence=0):
    ranked = sorted([(box[4], row["scene_id"], box)
                     for row in rows for box in predictions[row["scene_id"]]["boxes"] if box[4] >= confidence],
                    key=lambda b: -b[0])
    truth = {r["scene_id"]: r["boxes"] for r in rows}
    used = {key: set() for key in truth}
    matches = []
    for _, key, box in ranked:
        scores = [(iou(box, gt), i) for i, gt in enumerate(truth[key]) if i not in used[key]]
        score, index = max(scores, default=(0, -1))
        hit = score >= threshold
        if hit:
            used[key].add(index)
        matches.append(int(hit))
    return matches


def average_precision(matches, total_truth):
    if not total_truth:
        return None
    cumulative, points = 0, []
    for index, hit in enumerate(matches, 1):
        cumulative += hit
        points.append((cumulative/total_truth, cumulative/index))
    return sum(max((p for r, p in points if r >= recall/100), default=0)
               for recall in range(101)) / 101


def scene_metrics(rows, predictions, confidence=.25):
    truth = sum(len(r["boxes"]) for r in rows)
    if not rows or not truth:
        raise ValueError("Evaluation requires positive scenes and complete ground truth")
    ap = [average_precision(matched_predictions(rows, predictions, .5 + .05*i), truth) for i in range(10)]
    matches = matched_predictions(rows, predictions, .5, confidence)
    tp, fp = sum(matches), len(matches)-sum(matches)
    precision = tp/len(matches) if matches else 0
    recall = tp/truth
    negatives = [r for r in rows if not r["boxes"]]
    neg_counts = [sum(b[4] >= confidence for b in predictions[r["scene_id"]]["boxes"]) for r in negatives]
    area_available = bool(negatives) and all(r["area_ha"] > 0 for r in negatives)
    return {"AP50": ap[0], "mAP50-95": sum(ap)/10,
            "precision": precision, "recall": recall, "F1": 2*precision*recall/(precision+recall) if precision+recall else 0,
            "count_MAE_per_scene": sum(abs(sum(b[4] >= confidence for b in predictions[r["scene_id"]]["boxes"])-len(r["boxes"])) for r in rows)/len(rows),
            "negative_FP_total": sum(neg_counts) if negatives else None,
            "negative_FP_per_scene": sum(neg_counts)/len(negatives) if negatives else None,
            "negative_FP_per_ha": sum(neg_counts)/sum(r["area_ha"] for r in negatives) if area_available else None,
            "latency_ms_per_scene": sum(predictions[r["scene_id"]]["latency_ms"] for r in rows)/len(rows),
            "scenes": len(rows), "groups": len({r["group_id"] for r in rows}), "objects": truth,
            "negative_scenes": len(negatives), "confidence": confidence,
            "warning": "Grouped holdout, not independently collected field validation. Exhaustive olive labels required. "
                       "AP is 101-point interpolation on original scenes after cross-tile NMS, not COCO area/maxDet protocol. "
                       "Latency excludes image decode and downloads; Colab GPU latency is not application CPU latency."}


def benchmark(split, data_dir, output_dir, models, epochs=100, batch=4, seed=42, resume=False):
    import gc
    import platform
    import torch
    import ultralytics
    from ultralytics import YOLO, RTDETR
    output_dir = Path(output_dir)
    sizes = split_sizes(split)
    all_candidates, winners, config = [], {}, {}
    domains = sorted({r["sensor"] for rows in split.values() for r in rows})
    for domain in domains:
        validation = [r for r in split["val"] if r["sensor"] == domain]
        candidates = []
        for architecture in models:
            factory = RTDETR if architecture.startswith("rtdetr") else YOLO
            run_name = f"{domain}_{architecture}"
            last = output_dir / "runs" / run_name / "weights" / "last.pt"
            completed = output_dir / "runs" / run_name / "training_complete.json"
            model = factory(str(last) if resume and last.exists() else architecture + ".pt")
            args = dict(data=str(Path(data_dir)/domain/"data.yaml"), epochs=epochs, batch=batch,
                        imgsz=640, device=0, seed=seed, deterministic=True, workers=2,
                        patience=20, project=str(output_dir/"runs"), name=run_name, exist_ok=True,
                        save=True, save_period=5, plots=True)
            best = output_dir / "runs" / run_name / "weights" / "best.pt"
            if resume and completed.exists():
                if not best.exists() or json.loads(completed.read_text())["best_sha256"] != sha256(best):
                    raise ValueError("Completed run checkpoint was modified")
            else:
                model.train(resume=True) if resume and last.exists() else model.train(**args)
                write_json(completed, {"best_sha256": sha256(best)})
            model = factory(str(best))
            names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
            if names != ["Olive_Tree"]:
                raise ValueError("Training did not produce a monoclass olive checkpoint")
            # Same validation scenes and inference modes for every architecture.
            model.predict(Image_for_warmup(), device=0, imgsz=640, verbose=False)
            for mode in ("full", "tile640", "dual"):
                predictions = predict_scenes(model, validation, mode)
                thresholds = [scene_metrics(validation, predictions, c) for c in (.15, .25, .35, .5)]
                metrics = max(thresholds, key=lambda m: (m["F1"], -m["count_MAE_per_scene"]))
                candidates.append(dict(architecture=architecture, inference_mode=mode, weights=str(best), **metrics))
            del model
            gc.collect()
            torch.cuda.empty_cache()
        # Selection uses validation ONLY; test is measured once on the selected model/mode.
        winner = max(candidates, key=lambda m: (m["mAP50-95"], -m["count_MAE_per_scene"],
                                              -(m["negative_FP_per_scene"] or 0), -m["latency_ms_per_scene"]))
        all_candidates.extend(dict(domain=domain, partition="val", **m) for m in candidates)
        write_json(output_dir/"validation_benchmark.json", all_candidates)
        factory = RTDETR if winner["architecture"].startswith("rtdetr") else YOLO
        selected = factory(winner["weights"])
        selected.predict(Image_for_warmup(), device=0, imgsz=640, verbose=False)
        test = [r for r in split["test"] if r["sensor"] == domain]
        export = output_dir / "models" / domain
        export.mkdir(parents=True, exist_ok=True)
        if resume and (export/"metrics.json").exists():
            metrics = json.loads((export/"metrics.json").read_text())
            if metrics["weights_sha256"] != sha256(winner["weights"]) or metrics["inference_mode"] != winner["inference_mode"] or metrics["confidence"] != winner["confidence"]:
                raise ValueError("Validation choice differs from already evaluated test; do not tune against test")
            test_predictions = json.loads((export/"scene_predictions.json").read_text())
        else:
            test_predictions = predict_scenes(selected, test, winner["inference_mode"])
            metrics = scene_metrics(test, test_predictions, winner["confidence"])
        shutil.copy2(winner["weights"], export/"best.pt")
        version = sha256(export/"best.pt")[:12]
        metrics.update(domain=domain, version=version, architecture=winner["architecture"],
                       inference_mode=winner["inference_mode"], partition="test",
                       weights_sha256=sha256(export/"best.pt"), sizes={p: sizes[p][domain] for p in sizes},
                       application_pipeline_evaluated=False,
                       deployment_warning="Application adds morphology/colour filters and custom tracking. "
                                          "These detector metrics do not validate the deployed end-to-end pipeline.")
        write_json(export/"metrics.json", metrics)
        write_json(export/"scene_predictions.json", test_predictions)
        card = {"domain": domain, "version": version, "classes": ["Olive_Tree"], "epochs_requested": epochs,
                "selection": "Validation mAP50-95, then scene MAE, negative FP, latency; test never selects",
                "validation_winner": winner, "test": metrics, "seed": seed,
                "ultralytics": ultralytics.__version__, "python": platform.python_version(),
                "torch": torch.__version__, "GPU": torch.cuda.get_device_name(0),
                "licence": "Ultralytics AGPL-3.0; check deployment licence and each dataset licence",
                "provenance": [{k: r[k] for k in ("scene_id", "group_id", "group_evidence", "sensor", "source",
                                                  "licence", "image_sha256", "label_sha256", "split")}
                               for rows in split.values() for r in rows],
                "health": "No health diagnosis trained; ExG/GCC are proxies, not field truth"}
        write_json(export/"model_card.json", card)
        config[domain] = {"domain": domain, "version": version, "architecture": winner["architecture"],
                          "classes": ["Olive_Tree"], "weights": f"{domain}/best.pt", "metrics": f"{domain}/metrics.json"}
        winners[domain] = metrics
        write_json(output_dir/"models"/"config.json", config)
        del selected
        gc.collect()
        torch.cuda.empty_cache()
    return all_candidates, winners


def Image_for_warmup():
    from PIL import Image
    return Image.new("RGB", (640, 640))


def video_benchmark(manifest, model_path, output, ransac_runner=None, architecture="yolo11s"):
    """Measure count errors only; IDF1/HOTA require frame-level identity ground truth."""
    from ultralytics import YOLO, RTDETR
    factory = RTDETR if architecture.startswith("rtdetr") else YOLO
    rows = json.loads(Path(manifest).read_text())
    results = []
    for row in rows:
        if not row.get("group_id") or not row.get("group_evidence"):
            raise ValueError("Video provenance group/evidence is required")
        if row.get("partition") != "test":
            raise ValueError("Video benchmark must use a held-out test group")
        count = row.get("unique_olive_count")
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
            raise ValueError("unique_olive_count must be a nonnegative annotated integer")
        for tracker in ("bytetrack.yaml", "botsort.yaml"):
            model = factory(str(model_path))
            ids, frames, begin = set(), 0, time.perf_counter()
            for result in model.track(row["path"], tracker=tracker, stream=True, persist=True,
                                      device=0, conf=.16, imgsz=576, verbose=False):
                frames += 1
                if result.boxes.id is not None:
                    ids.update(map(int, result.boxes.id.tolist()))
            if not frames:
                raise ValueError("Video had no decodable frames")
            results.append({"video": row["path"], "tracker": tracker, "frames": frames, "unique_track_ids": len(ids),
                            "count_absolute_error": abs(len(ids)-count) if count is not None else None,
                            "latency_ms_per_frame": (time.perf_counter()-begin)*1000/frames,
                            "warning": "IDs can fragment with camera motion; no IDF1/HOTA without identity annotations"})
        if ransac_runner:
            results.append(ransac_runner(row))
    write_json(output, results)
    return results


def make_ransac_runner(code_dir, model_config_path):
    """User supplies application files manually; nothing is uploaded by this helper."""
    import base64
    import os
    import sys
    import cv2
    import torch
    code_dir = Path(code_dir).resolve()
    required = ["drone_media_analyzer.py", "detect_any_polygon.py", "model_registry.py", "satellite_coverage.py"]
    if not all((code_dir/name).is_file() for name in required):
        raise ValueError("Copy the corrected application modules manually before running the RANSAC comparison")
    os.environ["OLIVESMART_MODEL_CONFIG"] = str(Path(model_config_path).resolve())
    sys.path.insert(0, str(code_dir))
    from drone_media_analyzer import VIDEO_TRACKER_MANAGER
    def run(row):
        session = "colab-ransac-benchmark"
        VIDEO_TRACKER_MANAGER.reset_session(session)
        capture = cv2.VideoCapture(row["path"])
        frames, count = 0, 0
        torch.cuda.synchronize()
        begin = time.perf_counter()
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                encoded, jpeg = cv2.imencode(".jpg", frame)
                if not encoded:
                    raise ValueError("Video JPEG encoding failed")
                result = VIDEO_TRACKER_MANAGER.track_frame(session, base64.b64encode(jpeg).decode(), [])
                frames += 1
                count = result["cumulativeUniqueTrees"]
        finally:
            capture.release()
            VIDEO_TRACKER_MANAGER.reset_session(session)
        torch.cuda.synchronize()
        if not frames:
            raise ValueError("RANSAC video had no decodable frames")
        truth = row.get("unique_olive_count")
        return {"video": row["path"], "tracker": "application_RANSAC_pipeline", "frames": frames,
                "unique_track_ids": count, "count_absolute_error": abs(count-truth) if truth is not None else None,
                "latency_ms_per_frame": (time.perf_counter()-begin)*1000/frames,
                "warning": "Pipeline comparison, not isolated tracker ablation: application adds colour/morphology filters. "
                           "No IDF1/HOTA without identity ground truth; camera revisits can fragment IDs."}
    return run


def train_health_classifier(manifest, root, output, detector_split, epochs=100, seed=42):
    """Optional supervised crown classifier; never consume detector pseudo-labels."""
    from ultralytics import YOLO
    root, output = Path(root).resolve(), Path(output)
    with Path(manifest).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"crown_id", "image", "class_name", "group_id", "group_evidence",
                "label_evidence", "field_verified", "scope", "source", "licence"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Health manifest requires verified crown-level field labels and provenance")
    classes, digests, ids = set(), set(), set()
    for row in rows:
        if row["field_verified"].lower() != "true" or row["scope"] != "crown" or not all(row[k].strip() for k in required):
            raise ValueError("No ExG/GCC, leaf close-ups or unverified health labels allowed")
        for key in ("crown_id", "class_name"):
            if not all(c.isalnum() or c in "_-" for c in row[key]):
                raise ValueError("Unsafe crown ID or class name")
        image = (root / row["image"]).resolve()
        if not image.is_relative_to(root) or not image.is_file():
            raise ValueError("Missing health crown image")
        row["image"] = str(image)
        row["image_sha256"] = sha256(image)
        if row["image_sha256"] in digests or row["crown_id"] in ids:
            raise ValueError("Duplicate health crown")
        digests.add(row["image_sha256"])
        ids.add(row["crown_id"])
        classes.add(row["class_name"])
    if len(classes) < 2:
        raise ValueError("Health classifier needs at least two verified classes")
    fixed = {r["group_id"]: partition for partition, rr in detector_split.items() for r in rr}
    groups = sorted({r["group_id"] for r in rows} - fixed.keys())
    rng = random.Random(seed)
    for _ in range(1000):
        rng.shuffle(groups)
        n = max(1, round(len(groups)*.15))
        assigned = dict(fixed, **{g: ("val" if i < n else "test" if i < 2*n else "train") for i, g in enumerate(groups)})
        partitioned = {p: [r for r in rows if assigned[r["group_id"]] == p] for p in ("train", "val", "test")}
        if all({r["class_name"] for r in rr} == classes for rr in partitioned.values()):
            break
    else:
        raise ValueError("Cannot form group-disjoint health partitions with every class; acquire field labels")
    data = output / "crops"
    if data.exists():
        raise ValueError("Health output already exists; choose a new run")
    for p, rr in partitioned.items():
        for row in rr:
            destination = data/p/row["class_name"]
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy2(row["image"], destination/(row["crown_id"]+Path(row["image"]).suffix))
    model = YOLO("yolo11s-cls.pt")
    model.train(data=str(data), epochs=epochs, batch=16, imgsz=224, device=0, seed=seed,
                deterministic=True, patience=20, project=str(output), name="health", save=True, save_period=5)
    best = output/"health"/"weights"/"best.pt"
    model = YOLO(str(best))
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    confusion = {a: {b: 0 for b in names} for a in names}
    for row in partitioned["test"]:
        result = model.predict(row["image"], imgsz=224, device=0, verbose=False)[0]
        confusion[row["class_name"]][names[result.probs.top1]] += 1
    total = sum(sum(v.values()) for v in confusion.values())
    correct = sum(confusion[c][c] for c in names)
    metrics = {"accuracy": correct/total, "balanced_accuracy": sum(confusion[c][c]/sum(confusion[c].values()) for c in names)/len(names),
               "confusion": confusion, "test_crowns": total,
               "groups": {p: len({r["group_id"] for r in rr}) for p, rr in partitioned.items()},
               "weights_sha256": sha256(best), "classes": names,
               "warning": "Supervised research classifier, not a calibrated clinical diagnosis; no automatic deployment"}
    write_json(output/"health_metrics.json", metrics)
    write_json(output/"health_model_card.json", {"metrics": metrics, "provenance": rows, "seed": seed,
                                               "licence": "Ultralytics AGPL-3.0 plus source dataset licences"})
    return metrics
