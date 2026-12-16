"""Exploratory within-farm adaptation, never an independent-site evaluation."""
import csv
import hashlib
import json
import math
import re
import shutil
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from notebooks import olive_colab_pipeline as pipeline
from notebooks.olive_data_preparation import _curl_download, download_mendeley_1x1, download_mendeley_file


MANIFEST_SHA256 = "20c91a948ad61679836df3d26842eee6c75f64436dc47bdb803e2571c4bcf810"
BASELINE_SHA256 = "738ad90ff77d99ba25cdde57c53f5287243a24a0310aa50263bc3b052e880d94"
SOURCE_GROUP = "OliveTreeCrownsDb_Meknes_one_farm"
PUBLIC_ARCHIVE_URL = "https://data.mendeley.com/public-api/zip/xym8rd2srf/download/3"
DEM = {
    "name": "DEM_Meknas.txt", "size": 4069344,
    "sha256": "f32d2413b55dbe9c8bf4dbbb11d5fffba8416989e50be05becf3268e68056413",
    "url": "https://data.mendeley.com/public-files/datasets/xym8rd2srf/files/e4db7593-7b93-4a17-b83b-5d7db6bd0c42/file_downloaded",
}
PUBLISHER_NEGATIVES = [
    {"name": "DJI_0385_3x3_0_0.jpg", "parent": "DJI_0385", "size": 1125298,
     "sha256": "655619f604d1e4c6bff5470eb1f955c3577b708d9fb2f8c12b6c9860aa24e69a",
     "url": "https://data.mendeley.com/public-files/datasets/xym8rd2srf/files/536b5b95-5f81-48c5-9a12-7e2c1af27545/file_downloaded"},
    {"name": "DJI_0386_3x3_0_0.jpg", "parent": "DJI_0386", "size": 1132222,
     "sha256": "b28566dd2cded7f5017844e58719621d9ba0279b3acc2bd0522ca5a8a2a44e86",
     "url": "https://data.mendeley.com/public-files/datasets/xym8rd2srf/files/633556ad-3800-4608-8941-1890d73be020/file_downloaded"},
]
POLICY = {
    "protocol": "meknes_exploratory_spatial_holdout_v1",
    "source_manifest_sha256": MANIFEST_SHA256,
    "terrain_sha256": DEM["sha256"],
    "baseline_sha256": BASELINE_SHA256,
    "validation_rule": "westernmost camera and its two nearest camera centres",
    "height_margin_m": 10.0, "edge_margin_m": 10.0,
    "validation_images": 3, "minimum_train_images": 10,
    "tile_size": 960, "tile_stride": 720,
    "seed": 42, "epochs": 60, "patience": 12,
    "imgsz": 640, "prediction_floor": 0.001, "nms_iou": 0.5,
    "confidence_grid": [round(0.10 + 0.05 * i, 2) for i in range(17)],
    "independent_evaluation": False, "test": None,
}


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def source_records(manifest, publisher=False):
    records = []
    for kind, entries in manifest["files"].items():
        published = "1x1/Images" if kind == "images" else "1x1/Labels"
        records.extend((kind, published if publisher else kind, entry) for entry in entries)
    records.append(("geo", "Other File" if publisher else "geo", DEM))
    records.extend(("negatives", "Images Without Crowns/3x3" if publisher else "negatives", entry)
                   for entry in PUBLISHER_NEGATIVES)
    return records


def extract_public_sources(archive_path, destination, manifest, publisher=False):
    """Extract only pinned public files, not unrelated archive entries or derivative tiles."""
    if digest_json(manifest) != MANIFEST_SHA256:
        raise ValueError("Unrecognised public source manifest")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "source_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing source manifest differs; preserved")
    with zipfile.ZipFile(archive_path) as archive:
        for folder, archive_folder, entry in source_records(manifest, publisher):
            target = destination / folder / entry["name"]
            if target.exists():
                _source_file(destination, folder, entry, False)
                continue
            suffix = f"/{archive_folder}/{entry['name']}"
            members = [info for info in archive.infolist()
                       if ("/" + info.filename.replace("\\", "/")).endswith(suffix)]
            if len(members) != 1 or members[0].file_size != entry["size"]:
                raise ValueError(f"Published archive entry missing, ambiguous or changed: {suffix}")
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            with archive.open(members[0]) as source, partial.open("wb") as stream:
                shutil.copyfileobj(source, stream)
            if partial.stat().st_size != entry["size"] or pipeline.sha256(partial) != entry["sha256"]:
                raise ValueError(f"Public archive checksum mismatch: {entry['name']}")
            partial.replace(target)
    pipeline.write_json(manifest_path, manifest)
    return destination


def download_public_archive(destination, manifest):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if digest_json(manifest) != MANIFEST_SHA256:
        raise ValueError("Unrecognised public source manifest")
    archive_path = destination.parent / "OliveTreeCrownsDb_v3.zip"
    if not archive_path.exists():
        if shutil.disk_usage(destination).free < 5 * 2**30:
            raise RuntimeError("Need 5 GiB for the published archive and verified originals")
        partial = archive_path.with_suffix(".zip.part")
        print("DOWNLOADING_PUBLISHED_ARCHIVE", PUBLIC_ARCHIVE_URL, flush=True)
        _curl_download(PUBLIC_ARCHIVE_URL, partial)
        if not zipfile.is_zipfile(partial):
            raise ValueError("Publisher response is not a complete ZIP archive")
        partial.replace(archive_path)
    return extract_public_sources(archive_path, destination, manifest, publisher=True)


def camera_metadata(path):
    with Path(path).open("rb") as stream:
        attrs = dict(re.findall(r'drone-dji:(\w+)="([^"]+)"',
                                stream.read(65536).decode("utf-8", errors="ignore")))
    fields = {
        "latitude": "GpsLatitude", "longitude": "GpsLongtitude",
        "absolute_altitude": "AbsoluteAltitude", "yaw": "GimbalYawDegree",
        "pitch": "GimbalPitchDegree", "roll": "GimbalRollDegree",
        "focal_px": "CalibratedFocalLength", "cx": "CalibratedOpticalCenterX",
        "cy": "CalibratedOpticalCenterY",
    }
    if any(field not in attrs for field in fields.values()) or attrs.get("RtkFlag") != "50":
        raise ValueError(f"{path}: missing calibrated DJI/RTK metadata; no spatial split")
    camera = {name: float(attrs[field]) for name, field in fields.items()}
    if (not all(math.isfinite(v) for v in camera.values())
            or not -90 <= camera["latitude"] <= 90 or not -180 <= camera["longitude"] <= 180
            or camera["focal_px"] <= 0 or abs(camera["pitch"] + 90) > 0.5
            or abs(camera["roll"]) > 0.5):
        raise ValueError(f"{path}: invalid or non-nadir camera; no guessed footprint")
    with Image.open(path) as image:
        exif = image.getexif()
        if exif.get(274, 1) != 1:
            raise ValueError(f"{path}: unsupported EXIF orientation")
        stamp = exif.get(306)
        if not stamp:
            raise ValueError(f"{path}: missing capture timestamp")
        camera["capture_time"] = datetime.strptime(stamp, "%Y:%m:%d %H:%M:%S").isoformat()
        if not 0 < camera["cx"] < image.width or not 0 < camera["cy"] < image.height:
            raise ValueError(f"{path}: principal point outside the source image")
    return camera


def footprint(row, centre, height, margin):
    camera = row["camera"]
    yaw = math.radians(camera["yaw"])
    left = -camera["cx"] * height / camera["focal_px"] - margin
    right = (row["width"] - camera["cx"]) * height / camera["focal_px"] + margin
    top = -camera["cy"] * height / camera["focal_px"] - margin
    bottom = (row["height"] - camera["cy"]) * height / camera["focal_px"] + margin
    return np.array([[centre[0] + x * math.cos(yaw) - y * math.sin(yaw),
                      centre[1] - x * math.sin(yaw) - y * math.cos(yaw)]
                     for x, y in ((left, top), (right, top), (right, bottom), (left, bottom))])


def polygons_overlap(a, b):
    """Separating-axis test; touching buffered footprints are excluded too."""
    a, b = np.asarray(a), np.asarray(b)
    for polygon in (a, b):
        for index in range(len(polygon)):
            edge = polygon[(index + 1) % len(polygon)] - polygon[index]
            axis = np.array([-edge[1], edge[0]])
            aa, bb = a @ axis, b @ axis
            if aa.max() < bb.min() or bb.max() < aa.min():
                return False
    return True


def spatial_holdout(rows, terrain_min):
    if len(rows) < POLICY["validation_images"] + POLICY["minimum_train_images"]:
        raise ValueError("Too few source images for the predeclared spatial protocol")
    lat0 = float(np.mean([r["camera"]["latitude"] for r in rows]))
    lon0 = float(np.mean([r["camera"]["longitude"] for r in rows]))
    height = max(75.0, max(r["camera"]["absolute_altitude"] for r in rows)
                 - terrain_min + POLICY["height_margin_m"])
    if not math.isfinite(height) or not 75 <= height <= 120:
        raise ValueError("Inconsistent altitude/terrain reference; do not guess an image footprint")
    geometry = {}
    for row in rows:
        camera = row["camera"]
        centre = np.array([
            math.radians(camera["longitude"] - lon0) * 6371000 * math.cos(math.radians(lat0)),
            math.radians(camera["latitude"] - lat0) * 6371000,
        ])
        geometry[row["scene_id"]] = {
            "centre_m": centre.tolist(),
            "footprint_m": footprint(row, centre, height, POLICY["edge_margin_m"]).tolist(),
        }
    anchor = min(geometry, key=lambda key: (geometry[key]["centre_m"][0], key))
    ordered = sorted(rows, key=lambda row: (
        float(np.linalg.norm(np.array(geometry[row["scene_id"]]["centre_m"])
                             - geometry[anchor]["centre_m"])), row["scene_id"]))
    validation = ordered[:POLICY["validation_images"]]
    validation_ids = {row["scene_id"] for row in validation}
    training = [row for row in rows if row["scene_id"] not in validation_ids
                and all(not polygons_overlap(geometry[row["scene_id"]]["footprint_m"],
                                             geometry[v["scene_id"]]["footprint_m"])
                        for v in validation)]
    if len(training) < POLICY["minimum_train_images"]:
        raise ValueError("Buffered footprints leave too few training scenes; acquire other scenes")
    training_ids = {row["scene_id"] for row in training}
    excluded = [row["scene_id"] for row in rows
                if row["scene_id"] not in training_ids | validation_ids]
    split = {"train": training, "val": validation}
    report = {
        "protocol": POLICY["protocol"], "independent_evaluation": False, "test": None,
        "source_groups_total": len({r["group_id"] for r in rows}),
        "source_groups_disjoint": False, "spatial_footprints_estimated_disjoint": True,
        "assignment": {r["scene_id"]: part for part, members in split.items() for r in members},
        "sizes": {part: {"original_images": len(members), "annotation_instances": sum(len(r["boxes"]) for r in members),
                         "source_groups": len({r["group_id"] for r in members})}
                  for part, members in split.items()},
        "excluded_overlapping_images": excluded, "geometry": geometry,
        "height_bound_m": height, "terrain_min_m": terrain_min,
        "edge_margin_m": POLICY["edge_margin_m"], "validation_anchor": anchor,
        "assumptions": [
            "Nadir pinhole camera; calibrated focal length and DJI yaw; local WGS84 tangent plane.",
            "Published numeric terrain and DJI absolute altitude assumed vertically aligned, not independently surveyed.",
            "Height uses global terrain minimum plus 10 m; every footprint edge adds 10 m.",
            "Same farm and mission; repeated crowns within each partition are not independent samples.",
            "Estimated geometry reduces leakage risk; it does not certify external generalisation.",
        ],
        "independent_negative_scenes": 0, "health_labels": 0, "satellite_scenes": 0,
    }
    return split, report


def _source_file(root, folder, entry, download):
    if download:
        return download_mendeley_file(root / folder, entry)
    path = root / folder / entry["name"]
    if (not path.is_file() or path.stat().st_size != entry["size"]
            or pipeline.sha256(path) != entry["sha256"]):
        raise ValueError(f"Missing/changed public source: {path}")
    return path


def verify_negative_crop(parent, path):
    width, height = parent["width"] // 3, parent["height"] // 3
    bounds = [0, 0, width, height]
    if any(pipeline.iou(bounds, box) > 0 for box in parent["boxes"]):
        raise ValueError(f"{path}: publisher negative intersects a source crown annotation")
    with Image.open(parent["image"]) as original, Image.open(path) as crop:
        if crop.size != (width, height):
            raise ValueError(f"{path}: publisher crop size does not match the original")
        a = np.asarray(original.crop(bounds).resize((256, 256)).convert("RGB"), dtype=float)
        b = np.asarray(crop.resize((256, 256)).convert("RGB"), dtype=float)
    error = float(np.abs(a - b).mean())
    if error > 3:
        raise ValueError(f"{path}: cannot verify crop against its parent (RGB MAE {error:.3f})")
    return error


def prepare_meknes(root, output, download=False, clip_boxes=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = download_mendeley_1x1(root) if download else json.loads(
        (root / "source_manifest.json").read_text(encoding="utf-8"))
    if digest_json(manifest) != MANIFEST_SHA256:
        raise ValueError("Public v3 manifest changed; do not silently substitute another dataset")
    for kind, entries in manifest["files"].items():
        for entry in entries:
            _source_file(root, kind, entry, False)
    numeric_dem = _source_file(root, "geo", DEM, download)
    terrain = np.loadtxt(numeric_dem, usecols=(0, 1, 2))
    if terrain.ndim != 2 or not np.isfinite(terrain).all():
        raise ValueError("Invalid numeric terrain data; RGB DEM TIFF pixels are not heights")
    csv_rows = [{
        "scene_id": Path(entry["name"]).stem, "group_id": SOURCE_GROUP,
        "group_evidence": "Dataset authors: one Meknes farm; DJI RTK metadata retained; not independent flights",
        "sensor": "drone", "image": f"images/{entry['name']}",
        "label": f"labels/{Path(entry['name']).stem}.txt",
        "source": manifest["source"], "licence": manifest["license"],
        "species_verified": "true", "negative_verified": "false", "is_full_scene": "true",
    } for entry in manifest["files"]["images"]]
    csv_path = output / "source_scenes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    rows, audit = pipeline.read_manifest(csv_path, root, clip_boxes=clip_boxes)
    for row in rows:
        row["camera"] = camera_metadata(row["image"])
    stamps = [datetime.fromisoformat(r["camera"]["capture_time"]) for r in rows]
    if (max(stamps) - min(stamps)).total_seconds() > 600:
        raise ValueError("Capture timestamps contradict the pinned single-mission protocol")
    split, report = spatial_holdout(rows, float(terrain[:, 2].min()))
    audit.update({
        "clipping_policy": "Intersect visible original boxes with image bounds; reject zero-area or invalid labels",
        "species_evidence": "Publisher olive crown annotations; not a field health diagnosis",
        "capture_first": min(stamps).isoformat(), "capture_last": max(stamps).isoformat(),
        "source_manifest_sha256": MANIFEST_SHA256,
    })
    negatives = []
    parents = {row["scene_id"]: row for row in split["val"]}
    for entry in PUBLISHER_NEGATIVES:
        if entry["parent"] not in parents:
            raise ValueError("Publisher negative must inherit a validation parent, never another split")
        path = _source_file(root, "negatives", entry, download)
        error = verify_negative_crop(parents[entry["parent"]], path)
        negatives.append({
            "scene_id": path.stem, "image": str(path), "boxes": [], "group_id": SOURCE_GROUP,
            "parent_scene_id": entry["parent"], "pixel_match_rgb_MAE": error,
            "evidence": "Publisher Images Without Crowns; checked against original pixels and annotations",
        })
    report["publisher_negative_crops"] = [
        {k: v for k, v in row.items() if k != "image"} for row in negatives]
    for name, value in (("source_manifest.json", manifest), ("label_audit.json", audit),
                        ("split_report.json", report), ("policy.json", POLICY)):
        pipeline.write_json(output / name, value)
    return split, negatives, report


def extract_baseline(archive_path, destination):
    destination = Path(destination)
    with zipfile.ZipFile(archive_path) as archive:
        members = [info for info in archive.infolist()
                   if (info.filename == "best.pt" or info.filename.endswith("/best.pt"))
                   and info.file_size < 100 * 2**20]
        verified = []
        for info in members:
            content = archive.read(info)
            if hashlib.sha256(content).hexdigest() == BASELINE_SHA256:
                verified.append(content)
    if len(verified) != 1:
        raise ValueError("Expected the pinned n640_flight model from the previous Kaggle output")
    if destination.exists() and pipeline.sha256(destination) != BASELINE_SHA256:
        raise ValueError("Existing baseline differs; refusing to overwrite it")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(verified[0])
    return destination


def predict(model, rows, mode, expected_class, device=0):
    import torch
    from torchvision.ops import nms

    if mode not in ("full", "tile960"):
        raise ValueError("Unregistered inference strategy")
    if model.task != "detect" or model.names != {0: expected_class}:
        raise ValueError("Unexpected checkpoint class/task; no generic-model fallback")
    predictions = {}
    gpu = device != "cpu"
    for row in rows:
        with Image.open(row["image"]) as opened:
            image = opened.convert("RGB")
        size = max(image.size) if mode == "full" else POLICY["tile_size"]
        stride = max(1, size * 3 // 4)
        boxes = []
        if gpu:
            torch.cuda.synchronize()
        begin = time.perf_counter()
        for y in pipeline.starts(image.height, size, stride):
            for x in pipeline.starts(image.width, size, stride):
                tile = image.crop((x, y, min(image.width, x + size), min(image.height, y + size)))
                result = model.predict(tile, imgsz=POLICY["imgsz"], conf=POLICY["prediction_floor"],
                                       iou=POLICY["nms_iou"], max_det=3000, device=device, verbose=False)[0]
                if any(cls != 0 for cls in result.boxes.cls.tolist()):
                    raise ValueError("Unexpected predicted class")
                boxes.extend([[a + x, b + y, c + x, d + y, score]
                              for (a, b, c, d), score in zip(result.boxes.xyxy.tolist(),
                                                           result.boxes.conf.tolist())])
        if boxes:
            tensor = torch.tensor(boxes, dtype=torch.float32)
            if not torch.isfinite(tensor).all():
                raise ValueError("Non-finite model predictions")
            keep = nms(tensor[:, :4], tensor[:, 4], POLICY["nms_iou"])
            boxes = tensor[keep].tolist()
        if gpu:
            torch.cuda.synchronize()
        predictions[row["scene_id"]] = {"boxes": boxes, "latency_ms": (time.perf_counter() - begin) * 1000}
    return predictions


def negative_crop_metrics(negatives, predictions, confidence):
    counts = {row["scene_id"]: sum(b[4] >= confidence for b in predictions[row["scene_id"]]["boxes"])
              for row in negatives}
    return {
        "publisher_negative_crops": len(counts), "FP_per_crop": sum(counts.values()) / len(counts) if counts else None,
        "FP_total": sum(counts.values()) if counts else None, "per_crop": counts,
        "independent_negative_scenes": 0, "FP_per_independent_scene": None,
        "note": "Same-farm publisher negative crops, not an independent species-confuser test",
    }


def select_candidate(results):
    candidates = [r for r in results if r["adapted"]]
    if not candidates:
        raise ValueError("No completed adapted model to select; keep the deployed model unchanged")
    best_f1 = max(r["validation"]["F1"] for r in candidates)
    tied = [r for r in candidates if best_f1 - r["validation"]["F1"] < 0.005]
    return min(tied, key=lambda r: (r["latency_ms_median_gpu_pipeline"],
                                   r["validation"]["count_MAE"], r["tag"], r["mode"]))
