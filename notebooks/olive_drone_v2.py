"""Multi-resolution drone olive detector (photos and video-like frames).

Same Meknes spatial holdout as v1: exploratory within-farm evidence, never an independent test.
Video-like frames are simulations derived from the three validation photos.
"""
import hashlib
import io
import json
import random
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, UnidentifiedImageError

from notebooks import olive_colab_pipeline as pipeline
from notebooks import olive_experiments as metrics
from notebooks import olive_meknes_adaptation as adaptation


V1_CHECKPOINTS = {
    "n": "6748759a4037da43d9c6b1a92d1261e87864b967c3b2c2ceb268229e937e9ea5",
    "s": "7aa94f704254f6ae488f0d905c8b1cc217ed63098e54295484b41d0305586d33",
}
POLICY = {
    "protocol": "meknes_multires_drone_v2",
    "base_policy_sha256": adaptation.digest_json(adaptation.POLICY),
    "imgsz": 640,
    "train_windows": [960, 1440, 2160, 3240],
    "window_overlap": 0.25,
    "video_variant_windows": [1440, 2160, 3240],
    "video_long_side": [320, 512],
    "video_jpeg_quality": [30, 70],
    "video_blur_probability": 0.5,
    "min_box_px": 2.0,
    "photo_windows": [960, 1440],
    "photo_resized_long_side": 1600,
    "frame_size": [480, 320],
    "frame_factors": [2, 3, 4],
    "frame_jpeg_quality": 50,
    "frame_min_visibility": 0.5,
    "ignore_overlap": 0.5,
    "prediction_floor": 0.001,
    "nms_iou": 0.5,
    "max_det": 3000,
    "confidence_grid": [round(0.05 + 0.05 * i, 2) for i in range(18)],
    "seed": 42, "epochs": 80, "patience": 15,
    "selection_rule": "max mean(photo F1, frame F1) on validation; ties < 0.005 -> lower frame latency",
    "independent_evaluation": False, "test": None,
}


def window_starts(length, size, overlap):
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    return pipeline.starts(length, size, max(1, round(size * (1 - overlap))))


def _rng(name, seed):
    return random.Random(int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:16], 16))


def _jpeg(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=int(quality))
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB")


def video_degrade(tile, rng, policy=POLICY):
    """Downsample, compress and optionally blur, then upsample back: a low-resolution video source."""
    long_side = rng.randint(*policy["video_long_side"])
    scale = long_side / max(tile.size)
    small = tile.resize((max(1, round(tile.width * scale)), max(1, round(tile.height * scale))),
                        Image.Resampling.BOX)
    small = _jpeg(small, rng.randint(*policy["video_jpeg_quality"]))
    if rng.random() < policy["video_blur_probability"]:
        small = small.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    return small.resize(tile.size, Image.Resampling.BILINEAR)


def crop_boxes(boxes, x, y, width, height, scale, min_visibility):
    """Boxes visible in a window, rescaled; partially visible ones below min_visibility are 'ignore'."""
    kept, ignored = [], []
    for a, b, c, d in (box[:4] for box in boxes):
        ca, cb, cc, cd = max(a, x), max(b, y), min(c, x + width), min(d, y + height)
        if cc <= ca or cd <= cb:
            continue
        visibility = (cc - ca) * (cd - cb) / ((c - a) * (d - b))
        box = [(ca - x) * scale, (cb - y) * scale, (cc - x) * scale, (cd - y) * scale]
        (kept if visibility >= min_visibility else ignored).append(box)
    return kept, ignored


def _yolo_lines(boxes, size, min_px):
    lines = []
    for a, b, c, d in boxes:
        if c - a >= min_px and d - b >= min_px:
            lines.append(f"0 {(a + c) / 2 / size:.6f} {(b + d) / 2 / size:.6f} "
                         f"{(c - a) / size:.6f} {(d - b) / size:.6f}")
    return lines


def build_training_tiles(split, destination, policy=POLICY):
    """Multi-scale tiles (native windows resized to imgsz) plus deterministic video-like variants."""
    import yaml
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Tile destination exists; use a fresh folder instead of mixing datasets")
    size, counts = policy["imgsz"], {}
    for partition in ("train", "val"):
        images, labels = destination / "images" / partition, destination / "labels" / partition
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        counts[partition] = {"tiles": 0, "video_variants": 0, "boxes": 0}
        for row in split[partition]:
            with Image.open(row["image"]) as opened:
                source = opened.convert("RGB")
            for window in policy["train_windows"]:
                scale = size / window
                for y in window_starts(source.height, window, policy["window_overlap"]):
                    for x in window_starts(source.width, window, policy["window_overlap"]):
                        canvas = Image.new("RGB", (window, window))
                        canvas.paste(source.crop((x, y, min(x + window, source.width),
                                                  min(y + window, source.height))), (0, 0))
                        tile = canvas.resize((size, size), Image.Resampling.BOX)
                        boxes, _ = crop_boxes(row["boxes"], x, y, window, window, scale, 0.0)
                        lines = _yolo_lines(boxes, size, policy["min_box_px"])
                        name = f"{row['scene_id']}_w{window}_{x}_{y}"
                        variants = [(name, tile)]
                        if partition == "train" and window in policy["video_variant_windows"]:
                            variants.append((name + "_video", video_degrade(
                                tile, _rng(name, policy["seed"]), policy)))
                        for variant, image in variants:
                            image.save(images / f"{variant}.jpg", quality=95)
                            (labels / f"{variant}.txt").write_text("\n".join(lines))
                            counts[partition]["boxes"] += len(lines)
                        counts[partition]["tiles"] += 1
                        counts[partition]["video_variants"] += len(variants) - 1
    (destination / "data.yaml").write_text(yaml.safe_dump({
        "path": str(destination.resolve()), "train": "images/train", "val": "images/val",
        "names": {0: "Olive_Tree"}}))
    return counts


def frame_set(rows, policy=POLICY):
    """Deterministic video-like frames cut from validation photos (simulation, not real video)."""
    frame_w, frame_h = policy["frame_size"]
    frames = []
    for row in rows:
        with Image.open(row["image"]) as opened:
            source = opened.convert("RGB")
        for factor in policy["frame_factors"]:
            width, height = round(frame_w * factor), round(frame_h * factor)
            for y in pipeline.starts(source.height, height, height):
                for x in pipeline.starts(source.width, width, width):
                    frame = source.crop((x, y, x + width, y + height)).resize(
                        (frame_w, frame_h), Image.Resampling.BOX)
                    truth, ignore = crop_boxes(row["boxes"], x, y, width, height, 1 / factor,
                                               policy["frame_min_visibility"])
                    frames.append({
                        "scene_id": f"{row['scene_id']}_f{factor}_{x}_{y}", "parent": row["scene_id"],
                        "factor": factor, "image": _jpeg(frame, policy["frame_jpeg_quality"]),
                        "boxes": truth, "ignore": ignore})
    return frames


def resized_photo_set(rows, policy=POLICY):
    target = policy["photo_resized_long_side"]
    resized = []
    for row in rows:
        with Image.open(row["image"]) as opened:
            source = opened.convert("RGB")
        scale = target / max(source.size)
        image = _jpeg(source.resize((round(source.width * scale), round(source.height * scale)),
                                    Image.Resampling.BOX), 85)
        resized.append({"scene_id": f"{row['scene_id']}_long{target}", "parent": row["scene_id"],
                        "image": image, "boxes": [[v * scale for v in box[:4]] for box in row["boxes"]]})
    return resized


def _intersection_over_first(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return inter / area if area > 0 else 0.0


def apply_ignore(boxes, truth, ignore, overlap=POLICY["ignore_overlap"]):
    """Drop predictions on barely visible edge crowns unless they also match a counted crown."""
    if not ignore:
        return boxes
    return [box for box in boxes
            if max((metrics.box_iou(box, gt) for gt in truth), default=0.0) >= 0.5
            or max(_intersection_over_first(box, region) for region in ignore) < overlap]


def _load(item):
    image = item["image"]
    if isinstance(image, Image.Image):
        return image
    if Path(image).suffix.lower() in (".tif", ".tiff"):
        return _load_spade_tiff(image)
    with Image.open(image) as opened:
        return opened.convert("RGB")


def _check_model(model, expected_class="Olive_Tree"):
    if model.task != "detect" or model.names != {0: expected_class}:
        raise ValueError("Unexpected checkpoint class/task; no generic-model fallback")


def _sync(device):
    import torch
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _boxes(result, x=0, y=0):
    if any(cls != 0 for cls in result.boxes.cls.tolist()):
        raise ValueError("Unexpected predicted class")
    return [[a + x, b + y, c + x, d + y, score] for (a, b, c, d), score in
            zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]


def predict_tiled(model, items, window, policy=POLICY, device=0, expected_class="Olive_Tree"):
    """Native windows of `window` px, stride 75 %, each resized to imgsz, merged by global NMS."""
    import torch
    from torchvision.ops import nms
    _check_model(model, expected_class)
    predictions = {}
    for item in items:
        image = _load(item)
        stride = max(1, window * 3 // 4)
        boxes = []
        _sync(device)
        begin = time.perf_counter()
        for y in pipeline.starts(image.height, window, stride):
            for x in pipeline.starts(image.width, window, stride):
                tile = image.crop((x, y, min(image.width, x + window), min(image.height, y + window)))
                boxes.extend(_boxes(model.predict(
                    tile, imgsz=policy["imgsz"], conf=policy["prediction_floor"], iou=policy["nms_iou"],
                    max_det=policy["max_det"], device=device, verbose=False)[0], x, y))
        if boxes:
            tensor = torch.tensor(boxes, dtype=torch.float32)
            if not torch.isfinite(tensor).all():
                raise ValueError("Non-finite model predictions")
            boxes = tensor[nms(tensor[:, :4], tensor[:, 4], policy["nms_iou"])].tolist()
        _sync(device)
        predictions[item["scene_id"]] = {"boxes": boxes, "latency_ms": (time.perf_counter() - begin) * 1000}
    return predictions


def predict_whole(model, items, policy=POLICY, device=0, expected_class="Olive_Tree"):
    """Whole image at imgsz, as the application does for video frames."""
    _check_model(model, expected_class)
    predictions = {}
    for item in items:
        image = _load(item)
        _sync(device)
        begin = time.perf_counter()
        boxes = _boxes(model.predict(image, imgsz=policy["imgsz"], conf=policy["prediction_floor"],
                                     iou=policy["nms_iou"], max_det=policy["max_det"], device=device,
                                     verbose=False)[0])
        _sync(device)
        predictions[item["scene_id"]] = {
            "boxes": apply_ignore(boxes, item["boxes"], item.get("ignore", []), policy["ignore_overlap"]),
            "latency_ms": (time.perf_counter() - begin) * 1000}
    return predictions


def _summary(report):
    return {k: report[k] for k in ("AP50", "mAP50-95", "precision", "recall", "F1", "count_MAE",
                                   "count_bias", "scenes", "objects", "confidence")}


def _negative_frames(negatives, policy=POLICY):
    factor = policy["frame_factors"][len(policy["frame_factors"]) // 2]
    frames = []
    for row in negatives:
        image = _load(row)
        frames.append({"scene_id": row["scene_id"], "boxes": [], "ignore": [],
                       "image": _jpeg(image.resize((round(image.width / factor), round(image.height / factor)),
                                                   Image.Resampling.BOX), policy["frame_jpeg_quality"])})
    return frames


def evaluate_candidate(model, tag, val_rows, frames, resized, negatives, policy=POLICY, device=0,
                       expected_class="Olive_Tree"):
    """Thresholds are chosen on validation per family: one for photos, one pooled for frames."""
    grid = policy["confidence_grid"]
    photo = {}
    for window in policy["photo_windows"]:
        predictions = predict_tiled(model, val_rows, window, policy, device, expected_class)
        confidence = metrics.choose_confidence(val_rows, predictions, grid)
        negative = predict_tiled(model, negatives, window, policy, device, expected_class)
        photo[f"tile{window}"] = {
            "window": window, "stride": max(1, window * 3 // 4),
            "validation": metrics.evaluate_scenes(val_rows, predictions, confidence),
            "negatives": adaptation.negative_crop_metrics(negatives, negative, confidence),
            "latency_ms_median": float(np.median([p["latency_ms"] for p in predictions.values()])),
            "predictions": predictions,
        }
    best_photo = max(photo.values(), key=lambda r: (r["validation"]["F1"], -r["latency_ms_median"]))
    resized_predictions = predict_tiled(model, resized, best_photo["window"], policy, device, expected_class)
    frame_predictions = predict_whole(model, frames, policy, device, expected_class)
    frame_confidence = metrics.choose_confidence(frames, frame_predictions, grid)
    frame_negative = predict_whole(model, _negative_frames(negatives, policy), policy, device, expected_class)
    per_factor = {}
    for factor in policy["frame_factors"]:
        subset = [f for f in frames if f["factor"] == factor]
        per_factor[str(factor)] = _summary(metrics.evaluate_scenes(subset, frame_predictions, frame_confidence))
    frames_report = metrics.evaluate_scenes(frames, frame_predictions, frame_confidence)
    result = {
        "tag": tag, "photo_strategy": f"tile{best_photo['window']}",
        "photo": {k: {kk: (vv if kk != "validation" else _summary(vv)) for kk, vv in v.items()
                      if kk != "predictions"} for k, v in photo.items()},
        "photo_resized": _summary(metrics.evaluate_scenes(
            resized, resized_predictions, best_photo["validation"]["confidence"])),
        "frames": {
            "pooled": _summary(frames_report), "per_factor": per_factor,
            "negatives": adaptation.negative_crop_metrics(
                _negative_frames(negatives, policy), frame_negative, frame_confidence),
            "latency_ms_median": float(np.median([p["latency_ms"] for p in frame_predictions.values()])),
            "per_image": frames_report["per_image"],
        },
        "selection_score": (best_photo["validation"]["F1"] + frames_report["F1"]) / 2,
        "photo_per_image": best_photo["validation"]["per_image"],
        "independent_evaluation": False, "test": None,
        "validation_scene_ids": [r["scene_id"] for r in val_rows],
    }
    predictions = {"photo": best_photo["predictions"], "photo_resized": resized_predictions,
                   "frames": frame_predictions}
    return result, predictions


def select_candidate(results):
    if not results:
        raise ValueError("No completed v2 candidate; keep the deployed model unchanged")
    best = max(r["selection_score"] for r in results)
    tied = [r for r in results if best - r["selection_score"] < 0.005]
    return min(tied, key=lambda r: (r["frames"]["latency_ms_median"], r["tag"]))


def download_spade_tiles(destination):
    """Download and checksum-check SPADE OC2 orthomosaic tiles via Zenodo's record API."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    metadata_url = "https://zenodo.org/api/records/21510492"
    with urllib.request.urlopen(metadata_url, timeout=60) as response:
        record = json.loads(response.read())
    if record.get("metadata", {}).get("license", {}).get("id") != "cc-by-4.0":
        raise ValueError("SPADE license is not the expected CC BY 4.0")
    entries = [item for item in record.get("files", []) if item.get("key") == "Ortho_tiles.zip"]
    if len(entries) != 1:
        raise ValueError("Zenodo record does not contain exactly one Ortho_tiles.zip")
    entry = entries[0]
    checksum = entry.get("checksum", "")
    if not checksum.startswith(("md5:", "sha256:")):
        raise ValueError("Zenodo file checksum is missing or uses an unsupported algorithm")
    algorithm, expected = checksum.split(":", 1)
    archive_path = destination / "Ortho_tiles.zip"
    if not archive_path.exists():
        temporary = archive_path.with_suffix(".zip.part")
        url = "https://zenodo.org/records/21510492/files/Ortho_tiles.zip?download=1"
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                stream.write(block)
    else:
        temporary = archive_path
    digest = hashlib.new(algorithm)
    with temporary.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if temporary.stat().st_size != int(entry["size"]) or digest.hexdigest() != expected:
        if temporary != archive_path:
            temporary.unlink(missing_ok=True)
        raise ValueError("SPADE archive size/checksum does not match Zenodo metadata")
    if temporary != archive_path:
        temporary.replace(archive_path)
    extracted = destination / "Ortho_tiles"
    marker = extracted / ".source-sha256"
    archive_sha = pipeline.sha256(archive_path)
    if extracted.exists():
        if not marker.is_file() or marker.read_text().strip() != archive_sha:
            raise ValueError("Existing SPADE extraction is not tied to this verified archive")
        return extracted
    extracted.mkdir()
    root = extracted.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        seen = set()
        for item in archive.infolist():
            path = (root / item.filename).resolve()
            is_symlink = (item.external_attr >> 16) & 0o170000 == 0o120000
            if (not path.is_relative_to(root) or str(path).casefold() in seen or is_symlink):
                raise ValueError(f"Unsafe or duplicate SPADE archive member: {item.filename}")
            seen.add(str(path).casefold())
        archive.extractall(root)
    marker.write_text(archive_sha, encoding="utf-8")
    return extracted


def _spade_tiff_shape(path):
    try:
        with Image.open(path) as image:
            return image.size
    except UnidentifiedImageError:
        from tifffile import TiffFile
        with TiffFile(path) as tif:
            page = tif.pages[0]
            if (len(page.shape) != 3 or page.shape[2] != 7 or page.dtype != np.dtype("uint16")
                    or page.samplesperpixel != 7 or page.bitspersample != 16
                    or int(page.photometric) != 1):
                raise ValueError(f"{path}: unsupported SPADE raster layout; expected 7-channel uint16 stack")
            return page.shape[1], page.shape[0]


def _spade_rgb(array):
    """Use the visually verified first three RGB channels; ignore the four multispectral bands."""
    array = np.asarray(array)
    if (array.ndim != 3 or array.shape[2] != 7 or array.dtype != np.dtype("uint16")):
        raise ValueError("SPADE tile must be a seven-channel uint16 RGB+multispectral stack")
    rgb = array[:, :, :3].astype(np.float32)
    limits = np.percentile(rgb, [2, 98], axis=(0, 1))
    span = limits[1] - limits[0]
    span[span < 1] = 1
    rgb = np.clip((rgb - limits[0]) * (255.0 / span), 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _load_spade_tiff(path):
    try:
        with Image.open(path) as opened:
            return opened.convert("RGB")
    except UnidentifiedImageError:
        import tifffile
        return _spade_rgb(tifffile.imread(path))


def read_spade_rows(root, cache_dir=None):
    """Read annotated SPADE OC2 LabelMe tiles; never infer negatives from absent labels."""
    rows, skipped, audit = [], [], {"tiffs": 0, "annotated_tiles": 0, "polygons": 0}
    root = Path(root)
    cache_dir = Path(cache_dir) if cache_dir is not None else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    label_files = {}
    for label_path in root.rglob("*.json"):
        label_files.setdefault(label_path.stem, []).append(label_path)
    image_paths = sorted(path for path in root.rglob("*")
                         if path.is_file() and path.suffix.lower() in (".tif", ".tiff"))
    for image_path in image_paths:
        if image_path.name.startswith("."):
            continue
        audit["tiffs"] += 1
        labels = label_files.get(image_path.stem, [])
        if len(labels) != 1:
            skipped.append({"image": image_path.name, "reason": "missing_or_ambiguous_annotation"})
            continue
        value = json.loads(labels[0].read_text(encoding="utf-8"))
        shapes = value.get("shapes")
        if not isinstance(shapes, list):
            raise ValueError(f"{labels[0]} does not have a LabelMe shapes list")
        width, height = _spade_tiff_shape(image_path)
        boxes = []
        for shape in shapes:
            if str(shape.get("label", "")).strip().lower() != "plant":
                raise ValueError(f"{labels[0]} has an unrecognized label; expected publisher label 'plant'")
            points = shape.get("points")
            if not isinstance(points, list) or len(points) < 3:
                raise ValueError(f"{labels[0]} contains a plant shape without a valid polygon")
            coords = np.asarray(points, dtype=float)
            if coords.ndim != 2 or coords.shape[1] != 2 or not np.isfinite(coords).all():
                raise ValueError(f"{labels[0]} contains non-finite polygon coordinates")
            x1, y1 = np.maximum(coords.min(axis=0), [0, 0])
            x2, y2 = np.minimum(coords.max(axis=0), [width, height])
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"{labels[0]} contains a polygon with no visible image area")
            boxes.append([float(x1), float(y1), float(x2), float(y2)])
        if not boxes:
            skipped.append({"image": image_path.name, "reason": "empty_label_not_verified_negative"})
            continue
        audit["annotated_tiles"] += 1
        audit["polygons"] += len(boxes)
        prediction_image = image_path
        if cache_dir is not None:
            prediction_image = cache_dir / f"{image_path.stem}.jpg"
            _load_spade_tiff(image_path).save(prediction_image, quality=95)
        rows.append({"scene_id": image_path.stem, "image": str(prediction_image), "boxes": boxes,
                     "group_id": "SPADE_OC2_single_farm_single_orthomosaic",
                     "source": "SPADE OC2, Zenodo record 21510492, CC BY 4.0",
                     "license": "CC BY 4.0", "sensor": "drone_orthomosaic",
                     "group_count_independent_sites": 1})
    if not rows:
        raise ValueError(f"No positively annotated SPADE tiles found; audit: {audit}")
    return rows, {"audit": audit, "skipped": skipped,
                  "independent_site_count": 1, "independent_flight_count": 1,
                  "negative_scenes_verified": 0,
                            "raster_interpretation": (
                                "Publisher describes RGB plus 4-band multispectral tiles; source TIFF is 7-channel "
                                "uint16. Uses channels 0-2 as RGB, independently percentile-stretched at 2-98; "
                                "channels 3-6 discarded. Channel names are not embedded in TIFF tags."),
                            "limitation": "External site holdout from one orthomosaic; no verified negative tiles."}


def inference_policy(result, policy=POLICY):
    window = result["photo"][result["photo_strategy"]]["window"]
    return {
        "photo": {"mode": "tile", "tile_size": window, "tile_stride": max(1, window * 3 // 4),
                  "imgsz": policy["imgsz"], "prediction_floor": policy["prediction_floor"],
                  "confidence": result["photo"][result["photo_strategy"]]["validation"]["confidence"],
                  "iou": policy["nms_iou"], "max_det": policy["max_det"],
                  "min_long_side": 2 * window},
        "frame": {"mode": "whole", "imgsz": policy["imgsz"], "prediction_floor": policy["prediction_floor"],
                  "confidence": result["frames"]["pooled"]["confidence"], "iou": policy["nms_iou"],
                  "max_det": policy["max_det"], "max_long_side": 960},
        "routing": "long side >= photo.min_long_side: photo tiling; <= frame.max_long_side: whole frame; "
                   "between: photo tiling flagged as unvalidated resolution",
    }


def write_report(path, value):
    pipeline.write_json(path, json.loads(json.dumps(value)))
