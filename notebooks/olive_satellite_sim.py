"""Satellite-resolution olive crown detector built only from open drone data.

Esri World Imagery is never used for training. Expert drone crowns (OTD Zenodo 13121962 and
selected OliveTreeCrownsDb/Meknes photos) are degraded to satellite-like ground sampling
(native median crown 4-22 px, optical blur, noise, JPEG) and then upsampled by the factor the
application applies before inference (canonical ~0.125 m/px). Model selection and testing
are done on real Esri tiles with labels transferred from the Meknes drone survey.
"""
import hashlib
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

CANONICAL_GSD_M = 0.125
CLASS_NAME = "Olive_Tree"
NATIVE_CROWN_PX = (4.0, 32.0)
TILE_CROWN_PX = (14.0, 72.0)
UPSAMPLE_FACTORS = (2, 3, 4, 5)
TILE = 640
STRIDE = 512
MAX_BOXES_PER_TILE = 600


def inference_upsample_factor(native_gsd_m):
    """Integer factor bringing native imagery close to the canonical training GSD."""
    if not math.isfinite(native_gsd_m) or native_gsd_m <= 0:
        raise ValueError("native GSD must be a positive finite number")
    return int(min(6, max(1, round(native_gsd_m / CANONICAL_GSD_M))))


def read_yolo_boxes(label_path, width, height):
    rows = []
    for line in Path(label_path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, cx, cy, w, h = map(float, parts)
        rows.append(((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height))
    return np.array(rows, dtype=np.float32).reshape(-1, 4)


def median_crown(boxes):
    if len(boxes) == 0:
        raise ValueError("cannot scale an image without crowns")
    return float(np.median(np.sqrt((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))))


def _satellite_color(image, rng):
    img = image.astype(np.float32) / 255.0
    gamma = rng.uniform(0.8, 1.25)
    img = np.power(np.clip(img, 0, 1), gamma)
    gray = img.mean(axis=2, keepdims=True)
    img = gray + (img - gray) * rng.uniform(0.45, 1.05)
    img = (img - 0.5) * rng.uniform(0.7, 1.15) + 0.5 + rng.uniform(-0.08, 0.08)
    img *= np.array([rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.08), rng.uniform(0.92, 1.12)], np.float32)
    haze = rng.uniform(0.0, 0.15)
    img = img * (1 - haze) + np.array([0.55, 0.6, 0.62], np.float32) * haze
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def _crown_tone(image, boxes, rng):
    """Jitter crown brightness inside soft ellipses (Esri crowns are often darker than drone ones)."""
    if not len(boxes):
        return image
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.float32)
    for x1, y1, x2, y2 in boxes:
        cx, cy = int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))
        ax, ay = max(1, int(round((x2 - x1) * 0.42))), max(1, int(round((y2 - y1) * 0.42)))
        cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)
    sigma = max(0.6, float(np.median(np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]))) * 0.15)
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)[..., None]
    gain = rng.uniform(0.5, 1.1)
    tint = np.array([rng.uniform(0.9, 1.05), rng.uniform(0.95, 1.1), rng.uniform(0.9, 1.05)], np.float32)
    out = image.astype(np.float32) * (1 - mask + mask * gain * tint)
    return np.clip(out, 0, 255).astype(np.uint8)


def downscale(image, boxes, scale):
    h, w = image.shape[:2]
    size = (max(8, round(w * scale)), max(8, round(h * scale)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return small, boxes * np.array([size[0] / w, size[1] / h, size[0] / w, size[1] / h], np.float32)


def satellite_style(image, boxes, rng):
    """Apply one consistent satellite-like rendering to a whole native-resolution scene."""
    small = _satellite_color(image, rng)
    if rng.random() < 0.5:
        small = _crown_tone(small, boxes, rng)
    small = cv2.GaussianBlur(small, (0, 0), rng.uniform(0.45, 1.35))
    h, w = small.shape[:2]
    if rng.random() < 0.5:
        r = rng.uniform(0.6, 0.9)
        tiny = cv2.resize(small, (max(4, round(w * r)), max(4, round(h * r))), interpolation=cv2.INTER_AREA)
        small = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_LINEAR)
    noise = rng.normal(0, rng.uniform(0.5, 4.0), (h, w, 1)).astype(np.float32)
    small = np.clip(small.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 91))])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    small = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if rng.random() < 0.35:
        blur = cv2.GaussianBlur(small, (0, 0), 1.0)
        k = rng.uniform(0.2, 0.7)
        small = cv2.addWeighted(small, 1.0 + k, blur, -k, 0)
    return small


def degrade_to_satellite(image, boxes, scale, rng):
    """Resample a drone image to satellite-like native resolution (no upsampling)."""
    small, out_boxes = downscale(image, boxes, scale)
    return satellite_style(small, out_boxes, rng), out_boxes


def upsample(image, boxes, factor):
    h, w = image.shape[:2]
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    big = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)
    fx, fy = size[0] / w, size[1] / h
    return big, boxes * np.array([fx, fy, fx, fy], np.float32)


def _pad_background(image, height, width, rng=None):
    """Pad with a smooth soil-like texture (never black) so tiles keep their native scale."""
    h, w = image.shape[:2]
    rng = rng or np.random.default_rng(0)
    base = np.median(image.reshape(-1, 3), axis=0).astype(np.float32)
    field = rng.normal(0, 8, (max(2, height // 24), max(2, width // 24), 1)).astype(np.float32)
    field = cv2.resize(field, (width, height), interpolation=cv2.INTER_CUBIC)[..., None]
    canvas = np.clip(base + field, 0, 255).astype(np.uint8)
    canvas[:h, :w] = image
    return canvas


def tile_scene(image, boxes, tile=TILE, stride=STRIDE, min_visible=0.6, rng=None):
    """Cut a scene into tiles; keep boxes whose visible area is >= min_visible."""
    h, w = image.shape[:2]
    if h < tile or w < tile:
        image = _pad_background(image, max(h, tile), max(w, tile), rng)
        h, w = image.shape[:2]
    ys = list(range(0, h - tile + 1, stride))
    xs = list(range(0, w - tile + 1, stride))
    if ys[-1] != h - tile:
        ys.append(h - tile)
    if xs[-1] != w - tile:
        xs.append(w - tile)
    area = np.maximum(boxes[:, 2] - boxes[:, 0], 0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0)
    tiles = []
    for y in ys:
        for x in xs:
            clip = boxes.copy()
            clip[:, [0, 2]] = np.clip(clip[:, [0, 2]] - x, 0, tile)
            clip[:, [1, 3]] = np.clip(clip[:, [1, 3]] - y, 0, tile)
            vis = np.maximum(clip[:, 2] - clip[:, 0], 0) * np.maximum(clip[:, 3] - clip[:, 1], 0)
            keep = (area > 0) & (vis >= min_visible * area) & (np.minimum(clip[:, 2] - clip[:, 0], clip[:, 3] - clip[:, 1]) >= 3)
            tiles.append((image[y:y + tile, x:x + tile].copy(), clip[keep], (x, y)))
    return tiles


def write_yolo(image_dir, label_dir, stem, image, boxes):
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    h, w = image.shape[:2]
    if not cv2.imwrite(str(image_dir / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"cannot write {stem}")
    lines = [f"0 {(b[0] + b[2]) / 2 / w:.6f} {(b[1] + b[3]) / 2 / h:.6f} {(b[2] - b[0]) / w:.6f} {(b[3] - b[1]) / h:.6f}"
             for b in boxes]
    (label_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def sample_geometry(rng):
    """Return (native crown px, upsample factor) with a realistic crown size after upsampling."""
    factor = float(rng.choice(UPSAMPLE_FACTORS)) * rng.uniform(0.92, 1.08)
    lo = max(NATIVE_CROWN_PX[0], TILE_CROWN_PX[0] / factor)
    hi = min(NATIVE_CROWN_PX[1], TILE_CROWN_PX[1] / factor)
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi)))), factor


def _emit(scene, boxes, factor, rng, split_dir, stem, max_tiles, empty_ratio, stats):
    big, big_boxes = upsample(scene, boxes, factor)
    tiles = tile_scene(big, big_boxes, rng=rng)
    dense = [t for t in tiles if len(t[1]) > MAX_BOXES_PER_TILE]
    stats["skipped_dense_tiles"] = stats.get("skipped_dense_tiles", 0) + len(dense)
    tiles = [t for t in tiles if len(t[1]) <= MAX_BOXES_PER_TILE]
    order = rng.permutation(len(tiles))
    tiles = [tiles[i] for i in order]
    positives = [t for t in tiles if len(t[1])]
    empties = [t for t in tiles if not len(t[1])]
    chosen = positives[:max_tiles] + empties[:max(0, int(round(empty_ratio * max_tiles)))]
    for i, (img, bx, _) in enumerate(chosen):
        write_yolo(split_dir / "images", split_dir / "labels", f"{stem}_{i:02d}", img, bx)
        stats["tiles"] += 1
        stats["boxes"] += int(len(bx))
        stats["empty_tiles"] += int(len(bx) == 0)
        stats["max_boxes_per_tile"] = max(stats.get("max_boxes_per_tile", 0), int(len(bx)))


def otd_items(otd_split_dirs):
    items = []
    for split_dir in otd_split_dirs:
        for image in sorted(Path(split_dir).rglob("*.jpg")):
            label = image.parent.parent / "labels" / f"{image.stem}.txt"
            if label.is_file():
                items.append((image, label))
    if not items:
        raise ValueError("no OTD image/label pairs found")
    return items


def _load(image_path, label_path):
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"unreadable image {image_path}")
    return img, read_yolo_boxes(label_path, img.shape[1], img.shape[0])


def build_scenes(items, out_split, seed, passes, prefix, max_tiles=8, empty_ratio=0.1, max_cells=64):
    """Shelf-pack drone images normalised to one crown size, render once as satellite, then tile."""
    rng = np.random.default_rng(seed)
    usable, sizes = [], []
    for image_path, label_path in items:
        _, b = _load(image_path, label_path)
        if len(b):
            usable.append((image_path, label_path))
            sizes.append(median_crown(b))
    if not usable:
        raise ValueError(f"no labelled images for {prefix}")
    stats = {"tiles": 0, "boxes": 0, "empty_tiles": 0, "scenes": 0, "source_images": len(usable),
             "median_source_crown_px": float(np.median(sizes)), "passes": passes}
    for p in range(passes):
        order = list(rng.permutation(len(usable)))
        while order:
            crown, factor = sample_geometry(rng)
            need = int(math.ceil(1.6 * TILE / factor))
            placed, x, y, row_h, width = [], 0, 0, 0, need
            while order and len(placed) < max_cells and y < need:
                i = order.pop(0)
                img, b = downscale(*_load(*usable[i]), crown / sizes[i])
                h, w = img.shape[:2]
                if x > 0 and x + w > width:
                    x, y, row_h = 0, y + row_h, 0
                placed.append((img, b, x, y))
                x, row_h = x + w, max(row_h, h)
                width = max(width, x)
            height = max(py + c.shape[0] for c, _, _, py in placed)
            width = max(px + c.shape[1] for c, _, px, _ in placed)
            scene = _pad_background(placed[0][0], height, width, rng)
            boxes = []
            for img, b, px, py in placed:
                scene[py:py + img.shape[0], px:px + img.shape[1]] = img
                boxes.append(b + np.array([px, py, px, py], np.float32))
            boxes = np.concatenate(boxes)
            scene = satellite_style(scene, boxes, rng)
            _emit(scene, boxes, factor, rng, out_split, f"{prefix}_p{p:03d}_s{stats['scenes']:05d}",
                  max_tiles, empty_ratio, stats)
            stats["scenes"] += 1
    return stats

def write_data_yaml(root):
    root = Path(root)
    text = (f"path: {root.as_posix()}\ntrain: train/images\nval: val/images\n"
            f"nc: 1\nnames: ['{CLASS_NAME}']\n")
    (root / "data.yaml").write_text(text, encoding="utf-8")
    return root / "data.yaml"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_variant(root, otd_train_dirs, otd_val_dirs, meknes_photos, seed=0, otd_passes=10, meknes_passes=60,
                  val_passes=3):
    """Variant A: OTD only (meknes_photos=[]); variant B adds Meknes train-zone photos."""
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"refusing to overwrite non-empty dataset directory {root}")
    random.seed(seed)
    manifest = {"seed": seed, "canonical_gsd_m": CANONICAL_GSD_M, "native_crown_px": NATIVE_CROWN_PX,
                "tile_crown_px": TILE_CROWN_PX, "upsample_factors": UPSAMPLE_FACTORS, "tile": TILE,
                "stride": STRIDE, "max_boxes_per_tile": MAX_BOXES_PER_TILE, "esri_used_for_training": False}
    manifest["train_otd"] = build_scenes(otd_items(otd_train_dirs), root / "train", seed, otd_passes, "otd")
    if meknes_photos:
        manifest["train_meknes"] = build_scenes(meknes_photos, root / "train", seed + 1, meknes_passes,
                                                "meknes", max_tiles=6, empty_ratio=0.15)
        manifest["meknes_photos"] = sorted(Path(p).name for p, _ in meknes_photos)
    manifest["val_otd_simulated"] = build_scenes(otd_items(otd_val_dirs), root / "val", seed + 2, val_passes, "otdval")
    write_data_yaml(root)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest