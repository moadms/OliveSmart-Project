"""Satellite v3 multi-source corpus builder, dense-cluster miner, spectral cleaner, and multi-IoU evaluator.

Improves on Satellite v2 by:
1. Preserving inter-crown saddle cues on clustered/grouped orchards via scale-coupled blur,
   Esri pan-sharpening simulation, directional cast-shadow rendering, and dedicated dense-cluster passes.
2. Enforcing spectral vegetation rejection on OAM-TCD empty candidates so unlabeled green trees
   never poison negative training samples or suppress detector confidence calibration.
3. Adding synthetic non-vegetated distractors (bright/terracotta roofs, asphalt roads, ploughed furrows).
4. Supporting custom YOLO11 P2/4-P3/8-P4/16 BiFPN + C2PSA architectures and strict IoU@0.50 / IoU@0.70
   + grouped-cluster evaluation.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from notebooks import olive_drone_v2 as v2
from notebooks import olive_satellite_sim as sim
from notebooks import olive_satellite_v2 as sat_v2

MAX_BOXES_PER_TILE_V3 = 900

YOLO11S_P2P4_BIFPN_YAML = """nc: 1
scales:
  s: [0.50, 0.50, 1024]
backbone:
  - [-1, 1, Conv, [64, 3, 2]]         # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]        # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]] # 2-P2/4
  - [-1, 1, Conv, [256, 3, 2]]        # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]] # 4-P3/8
  - [-1, 1, Conv, [512, 3, 2]]        # 5-P4/16
  - [-1, 2, C3k2, [512, True]]        # 6-P4/16
  - [-1, 1, Conv, [1024, 3, 2]]       # 7-P5/32
  - [-1, 2, C3k2, [1024, True]]       # 8-P5/32
  - [-1, 1, SPPF, [1024, 5]]          # 9
  - [-1, 2, C2PSA, [1024]]            # 10
head:
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']] # 11
  - [[-1, 6], 1, Concat, [1]]                  # 12
  - [-1, 2, C3k2, [512, False]]                # 13
  - [-1, 1, C2PSA, [512]]                      # 14 P4 spatial attention
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']] # 15
  - [[-1, 4], 1, Concat, [1]]                  # 16
  - [-1, 2, C3k2, [256, False]]                # 17
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']] # 18
  - [[-1, 2], 1, Concat, [1]]                  # 19
  - [-1, 2, C3k2, [128, True]]                 # 20 P2/4 head (C3k=True for dense crown edges)
  - [-1, 1, Conv, [128, 3, 2]]                 # 21
  - [[-1, 17, 4], 1, Concat, [1]]              # 22 BiFPN P3 skip
  - [-1, 2, C3k2, [256, True]]                 # 23 P3/8 head
  - [-1, 1, Conv, [256, 3, 2]]                 # 24
  - [[-1, 14, 6], 1, Concat, [1]]              # 25 BiFPN P4 skip
  - [-1, 2, C3k2, [512, True]]                 # 26 P4/16 head
  - [[20, 23, 26], 1, Detect, [nc]]            # 27 Detect(P2, P3, P4)
"""

YOLO11M_P2P4_BIFPN_YAML = """nc: 1
scales:
  m: [0.50, 1.00, 512]
backbone:
  - [-1, 1, Conv, [64, 3, 2]]         # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]        # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]] # 2-P2/4
  - [-1, 1, Conv, [256, 3, 2]]        # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]] # 4-P3/8
  - [-1, 1, Conv, [512, 3, 2]]        # 5-P4/16
  - [-1, 2, C3k2, [512, True]]        # 6-P4/16
  - [-1, 1, Conv, [1024, 3, 2]]       # 7-P5/32
  - [-1, 2, C3k2, [1024, True]]       # 8-P5/32
  - [-1, 1, SPPF, [1024, 5]]          # 9
  - [-1, 2, C2PSA, [1024]]            # 10
head:
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']] # 11
  - [[-1, 6], 1, Concat, [1]]                  # 12
  - [-1, 2, C3k2, [384, False]]                # 13
  - [-1, 1, C2PSA, [384]]                      # 14 P4 spatial attention
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']] # 15
  - [[-1, 4], 1, Concat, [1]]                  # 16
  - [-1, 2, C3k2, [192, False]]                # 17
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']] # 18
  - [[-1, 2], 1, Concat, [1]]                  # 19
  - [-1, 2, C3k2, [96, True]]                  # 20 P2/4 head
  - [-1, 1, Conv, [96, 3, 2]]                  # 21
  - [[-1, 17, 4], 1, Concat, [1]]              # 22 BiFPN P3 skip
  - [-1, 2, C3k2, [192, True]]                 # 23 P3/8 head
  - [-1, 1, Conv, [192, 3, 2]]                 # 24
  - [[-1, 14, 6], 1, Concat, [1]]              # 25 BiFPN P4 skip
  - [-1, 2, C3k2, [384, True]]                 # 26 P4/16 head
  - [[20, 23, 26], 1, Detect, [nc]]            # 27 Detect(P2, P3, P4)
"""

ARCHITECTURE_SPECS = {
    "yolo11s_p2_bifpn": {
        "yaml_name": "yolo11s-p2p4-bifpn.yaml",
        "yaml_text": YOLO11S_P2P4_BIFPN_YAML,
        "pretrained": "yolo11s.pt",
        "batch": 24,
        "batch_single_gpu": 16,
        "lr0": 0.0012,
    },
    "yolo11m_p2_bifpn": {
        "yaml_name": "yolo11m-p2p4-bifpn.yaml",
        "yaml_text": YOLO11M_P2P4_BIFPN_YAML,
        "pretrained": "yolo11m.pt",
        "batch": 16,
        "batch_single_gpu": 10,
        "lr0": 0.0010,
    },
}

POLICY = {
    "version": "sat_v3_p2_bifpn_yolo11",
    "architectures": ["yolo11s_p2_bifpn", "yolo11m_p2_bifpn"],
    "class_name": sim.CLASS_NAME,
    "canonical_gsd_m": sim.CANONICAL_GSD_M,
    "seed": 42,
    "epochs": 170,
    "patience": 35,
    "nbs": 64,
    "imgsz": 640,
    "optimizer": "AdamW",
    "lrf": 0.01,
    "weight_decay": 0.0012,
    "cos_lr": True,
    "warmup_epochs": 6,
    "close_mosaic": 25,
    "mosaic": 0.70,
    "mixup": 0.05,
    "copy_paste": 0.15,
    "scale": 0.50,
    "degrees": 15.0,
    "erasing": 0.08,
    "cls": 0.65,
    "box": 8.5,
    "dfl": 2.0,
    "max_det": 1500,
    "otd_passes": 10,
    "dense_cluster_passes": 6,
    "meknes_passes": 75,
    "meknes_val_passes": 5,
    "spade_passes": 24,
    "spade_val_passes": 4,
    "val_passes": 3,
    "oam_max_tiles": 420,
    "synthetic_neg_tiles": 40,
    "conf_sweep": [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
}


def is_strictly_treeless_bgr(
    bgr: np.ndarray,
    max_veg_frac: float = 0.012,
    max_blob_area: int = 45,
) -> bool:
    """Reject empty-labeled OAM/negative tiles that actually contain unannotated green canopies."""
    if bgr is None or bgr.size == 0:
        return False
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    exg = 2.0 * g - r - b
    gcc = g / np.maximum(1.0, r + g + b)
    gb = g - b

    bright_green = (exg >= 14.0) & (gcc >= 0.365) & (gb >= 6.0)
    shaded_green = (exg >= 10.0) & (gcc >= 0.355) & (gb >= 5.0) & (g < 140.0)
    veg = bright_green | shaded_green
    if float(veg.mean()) > max_veg_frac:
        return False

    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(veg.astype(np.uint8))
    if n_labels > 1:
        max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
        if max_area >= max_blob_area:
            return False
    return True


def _apply_arid_moroccan_palette(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shift soil/foliage toward semi-arid Mediterranean ochre soil and dusty olive tones."""
    img = image.astype(np.float32) / 255.0
    gray = img.mean(axis=2, keepdims=True)
    img = gray + (img - gray) * float(rng.uniform(0.38, 0.90))
    # Subtle warm ochre lift in BGR order
    tint = np.array([rng.uniform(0.86, 0.98), rng.uniform(0.92, 1.04), rng.uniform(0.98, 1.14)], dtype=np.float32)
    img = np.clip(img * tint, 0.0, 1.0)
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def _apply_cast_shadows(image: np.ndarray, boxes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add consistent directional sun-cast shadows beside crowns so boxes fit canopies, not shadows."""
    if len(boxes) == 0:
        return image
    h, w = image.shape[:2]
    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    shadow_mask = np.zeros((h, w), dtype=np.float32)
    for x1, y1, x2, y2 in boxes:
        bw, bh = max(2.0, float(x2 - x1)), max(2.0, float(y2 - y1))
        offset = 0.45 * 0.5 * (bw + bh)
        sx = int(round((x1 + x2) * 0.5 + math.cos(angle) * offset))
        sy = int(round((y1 + y2) * 0.5 + math.sin(angle) * offset))
        if 0 <= sx < w and 0 <= sy < h:
            ax = max(1, int(round(bw * 0.34)))
            ay = max(1, int(round(bh * 0.34)))
            cv2.ellipse(shadow_mask, (sx, sy), (ax, ay), 0, 0, 360, 1.0, -1)
    shadow_mask = cv2.GaussianBlur(shadow_mask, (0, 0), 0.9)[..., None]
    gain = float(rng.uniform(0.55, 0.78))
    out = image.astype(np.float32) * (1.0 - shadow_mask + shadow_mask * gain)
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_subtle_clahe(image: np.ndarray, clip_limit: float = 1.5, grid_size: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(grid_size), int(grid_size)))
    return cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def v3_satellite_style(image: np.ndarray, boxes: np.ndarray, native_crown_px: float, rng: np.random.Generator) -> np.ndarray:
    """Render satellite domain appearance while preserving inter-crown boundary saddles on dense groves."""
    small = sim._satellite_color(image, rng)
    if rng.random() < 0.35:
        small = _apply_arid_moroccan_palette(small, rng)
    if rng.random() < 0.50:
        small = sim._crown_tone(small, boxes, rng)
    if rng.random() < 0.35:
        small = _apply_cast_shadows(small, boxes, rng)

    # Scale-coupled optical PSF blur so small z18 grouped crowns keep separation valleys
    sigma = float(rng.uniform(0.25, 0.70)) if native_crown_px <= 10.0 else float(rng.uniform(0.35, 1.00))
    small = cv2.GaussianBlur(small, (0, 0), sigma)

    h, w = small.shape[:2]
    if rng.random() < 0.40:
        r = float(rng.uniform(0.68, 0.92))
        tiny = cv2.resize(small, (max(4, round(w * r)), max(4, round(h * r))), interpolation=cv2.INTER_AREA)
        small = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_LINEAR)

    noise = rng.normal(0.0, float(rng.uniform(0.5, 3.5)), (h, w, 1)).astype(np.float32)
    small = np.clip(small.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(42, 93))])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    small = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    if rng.random() < 0.45:
        blur = cv2.GaussianBlur(small, (0, 0), 0.9)
        k = float(rng.uniform(0.20, 0.65))
        small = cv2.addWeighted(small, 1.0 + k, blur, -k, 0)
    if rng.random() < 0.15:
        small = _apply_subtle_clahe(small, clip_limit=1.5, grid_size=8)
    return small


def v3_degrade_to_satellite(
    image: np.ndarray,
    boxes: np.ndarray,
    scale: float,
    rng: np.random.Generator,
    native_crown_px: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample drone imagery to satellite native GSD and apply scale-aware satellite rendering."""
    small, out_boxes = sim.downscale(image, boxes, scale)
    crown = native_crown_px if native_crown_px is not None else (sim.median_crown(out_boxes) if len(out_boxes) else 12.0)
    return v3_satellite_style(small, out_boxes, crown, rng), out_boxes


def is_grouped_dense_scene(boxes: np.ndarray, min_trees: int = 18, max_nn_ratio: float = 1.75) -> bool:
    """True when an orchard scene contains tightly grouped/touching crowns."""
    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if len(arr) < min_trees:
        return False
    cx = 0.5 * (arr[:, 0] + arr[:, 2])
    cy = 0.5 * (arr[:, 1] + arr[:, 3])
    centers = np.column_stack([cx, cy])
    dists = np.hypot(centers[:, None, 0] - centers[None, :, 0], centers[:, None, 1] - centers[None, :, 1])
    np.fill_diagonal(dists, np.inf)
    med_nn = float(np.median(dists.min(axis=1)))
    med_crown = sim.median_crown(arr)
    return med_nn <= max_nn_ratio * max(1.0, med_crown)


def _augment_grouped_cluster_overlay(
    scene: np.ndarray,
    boxes: np.ndarray,
    rng: np.random.Generator,
    max_add: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Soft-blend real crown patches right beside existing crowns to synthesize tight grouped clusters."""
    if len(boxes) < 6 or scene is None or scene.size == 0:
        return scene, boxes
    h, w = scene.shape[:2]
    out_img = scene.copy()
    all_boxes = boxes.copy()
    added = 0

    cand_indices = rng.permutation(len(boxes))[:min(len(boxes), max_add * 3)]
    for src_idx in cand_indices:
        if added >= max_add:
            break
        sx1, sy1, sx2, sy2 = [int(round(v)) for v in boxes[src_idx]]
        sx1, sy1 = max(0, sx1), max(0, sy1)
        sx2, sy2 = min(w, sx2), min(h, sy2)
        bw, bh = sx2 - sx1, sy2 - sy1
        if bw < 6 or bh < 6 or bw > 48 or bh > 48:
            continue

        anchor = all_boxes[int(rng.integers(0, len(all_boxes)))]
        acx, acy = 0.5 * (anchor[0] + anchor[2]), 0.5 * (anchor[1] + anchor[3])
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        dist = float(rng.uniform(0.82, 1.18)) * 0.5 * ((anchor[2] - anchor[0]) + bw)
        nx1 = int(round(acx + math.cos(ang) * dist - bw * 0.5))
        ny1 = int(round(acy + math.sin(ang) * dist - bh * 0.5))
        nx2, ny2 = nx1 + bw, ny1 + bh
        if nx1 < 2 or ny1 < 2 or nx2 >= w - 2 or ny2 >= h - 2:
            continue

        cand_box = np.array([nx1, ny1, nx2, ny2], dtype=np.float32)
        ious = sat_v2._box_iou_one_to_many(cand_box, all_boxes)
        if float(ious.max()) > 0.22:
            continue

        patch = scene[sy1:sy2, sx1:sx2].astype(np.float32)
        mask = np.zeros((bh, bw), dtype=np.float32)
        cv2.ellipse(mask, (bw // 2, bh // 2), (max(2, int(bw * 0.46)), max(2, int(bh * 0.46))), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 0.85)[..., None]
        roi = out_img[ny1:ny2, nx1:nx2].astype(np.float32)
        out_img[ny1:ny2, nx1:nx2] = np.clip(roi * (1.0 - mask) + patch * mask, 0, 255).astype(np.uint8)
        all_boxes = np.vstack([all_boxes, cand_box[None, :]])
        added += 1

    return out_img, all_boxes


def _emit_v3_scene(scene, boxes, factor, rng, split_dir, stem, max_tiles, empty_ratio, stats):
    big, big_boxes = sim.upsample(scene, boxes, factor)
    tiles = sim.tile_scene(big, big_boxes, min_visible=0.55, rng=rng)
    dense = [t for t in tiles if len(t[1]) > MAX_BOXES_PER_TILE_V3]
    stats["skipped_dense_tiles"] = stats.get("skipped_dense_tiles", 0) + len(dense)
    tiles = [t for t in tiles if len(t[1]) <= MAX_BOXES_PER_TILE_V3]
    order = rng.permutation(len(tiles))
    tiles = [tiles[i] for i in order]
    positives = [t for t in tiles if len(t[1])]
    empties = [t for t in tiles if not len(t[1])]
    chosen = positives[:max_tiles] + empties[:max(0, int(round(empty_ratio * max_tiles)))]
    for i, (img, bx, _) in enumerate(chosen):
        sim.write_yolo(split_dir / "images", split_dir / "labels", f"{stem}_{i:02d}", img, bx)
        stats["tiles"] += 1
        stats["boxes"] += int(len(bx))
        stats["empty_tiles"] += int(len(bx) == 0)
        stats["max_boxes_per_tile"] = max(stats.get("max_boxes_per_tile", 0), int(len(bx)))


def v3_build_scenes(
    items: list[tuple[Path, Path]],
    out_split: Path,
    seed: int,
    passes: int,
    prefix: str,
    max_tiles: int = 8,
    empty_ratio: float = 0.08,
    max_cells: int = 64,
    dense_only: bool = False,
) -> dict:
    """Shelf-pack drone images with v3 scale-aware satellite rendering; optionally restrict to dense grouped orchards."""
    rng = np.random.default_rng(seed)
    usable, sizes = [], []
    for image_path, label_path in items:
        _, b = sim._load(image_path, label_path)
        if not len(b):
            continue
        if dense_only and not is_grouped_dense_scene(b):
            continue
        usable.append((image_path, label_path))
        sizes.append(sim.median_crown(b))
    if not usable:
        return {"tiles": 0, "boxes": 0, "empty_tiles": 0, "scenes": 0, "source_images": 0, "passes": passes}

    stats = {
        "tiles": 0, "boxes": 0, "empty_tiles": 0, "scenes": 0,
        "source_images": len(usable), "median_source_crown_px": float(np.median(sizes)), "passes": passes,
    }
    for p in range(passes):
        order = list(rng.permutation(len(usable)))
        while order:
            crown, factor = sim.sample_geometry(rng)
            need = int(math.ceil(1.6 * sim.TILE / factor))
            placed, x, y, row_h, width = [], 0, 0, 0, need
            while order and len(placed) < max_cells and y < need:
                i = order.pop(0)
                img, b = sim.downscale(*sim._load(*usable[i]), crown / sizes[i])
                h, w = img.shape[:2]
                if x > 0 and x + w > width:
                    x, y, row_h = 0, y + row_h, 0
                placed.append((img, b, x, y))
                x, row_h = x + w, max(row_h, h)
                width = max(width, x)
            height = max(py + c.shape[0] for c, _, _, py in placed)
            width = max(px + c.shape[1] for c, _, px, _ in placed)
            scene = sim._pad_background(placed[0][0], height, width, rng)
            boxes = []
            for img, b, px, py in placed:
                scene[py:py + img.shape[0], px:px + img.shape[1]] = img
                boxes.append(b + np.array([px, py, px, py], np.float32))
            boxes = np.concatenate(boxes)
            if dense_only and rng.random() < 0.45:
                scene, boxes = _augment_grouped_cluster_overlay(scene, boxes, rng)
            scene = v3_satellite_style(scene, boxes, crown, rng)
            _emit_v3_scene(scene, boxes, factor, rng, out_split, f"{prefix}_p{p:03d}_s{stats['scenes']:05d}",
                           max_tiles, empty_ratio, stats)
            stats["scenes"] += 1
    return stats


def v3_build_spade_scenes(
    spade_rows: list[dict],
    out_split: Path,
    seed: int = 101,
    passes: int = 24,
    loader=None,
    prefix: str = "spade",
) -> dict:
    """Degrade SPADE OC2 mature olive crops to satellite scale with v3 boundary-preserving rendering."""
    rng = np.random.default_rng(seed)
    stats = {"tiles": 0, "boxes": 0, "empty_tiles": 0, "scenes": 0, "skipped": 0}
    if not spade_rows:
        return stats
    load_fn = loader or (lambda row: cv2.cvtColor(np.asarray(v2._load_spade_tiff(row["image"])), cv2.COLOR_RGB2BGR))

    crops = []
    for row in spade_rows:
        bgr = load_fn(row)
        cropped = sat_v2.tight_annotated_crop(bgr, row.get("boxes", []))
        if cropped is None:
            stats["skipped"] += 1
            continue
        c_img, c_boxes = cropped
        if not len(c_boxes):
            stats["skipped"] += 1
            continue
        crops.append((row["scene_id"], c_img, c_boxes, sim.median_crown(c_boxes)))

    if not crops:
        return stats

    for p in range(passes):
        order = list(rng.permutation(len(crops)))
        for idx in order:
            scene_id, img, boxes, med = crops[idx]
            crown, factor = sim.sample_geometry(rng)
            sat_img, sat_boxes = v3_degrade_to_satellite(img, boxes, crown / med, rng, native_crown_px=crown)
            big, big_boxes = sim.upsample(sat_img, sat_boxes, factor)
            for t_idx, (tile_img, tile_bx, _) in enumerate(sim.tile_scene(big, big_boxes, min_visible=0.55, rng=rng)):
                if not len(tile_bx) or len(tile_bx) > MAX_BOXES_PER_TILE_V3:
                    continue
                stem = f"{prefix}_{scene_id}_p{p:02d}_{t_idx:02d}"
                sim.write_yolo(out_split / "images", out_split / "labels", stem, tile_img, tile_bx)
                stats["tiles"] += 1
                stats["boxes"] += int(len(tile_bx))
            stats["scenes"] += 1
    return stats


def v3_build_oam_negatives(
    records,
    train_split: Path,
    val_split: Path,
    seed: int = 202,
    max_total_tiles: int = 420,
    train_frac: float = 0.78,
) -> dict:
    """Emit satellite-resolution empty background tiles strictly from spectrally verified treeless OAM-TCD records."""
    rng = np.random.default_rng(seed)
    stats = {
        "tiles": 0, "empty_tiles": 0, "train_tiles": 0, "val_tiles": 0,
        "source_scenes": 0, "rejected_green_tiles": 0,
    }
    empty_boxes = np.zeros((0, 4), dtype=np.float32)

    seen_groups = {}
    for idx, rec in enumerate(records):
        if stats["tiles"] >= max_total_tiles:
            break
        if not sat_v2.is_verified_empty_oam_record(rec):
            continue
        bgr = sat_v2._decode_pil_or_bgr(rec["image"])
        if not is_strictly_treeless_bgr(bgr):
            stats["rejected_green_tiles"] += 1
            continue
        gid = str(rec.get("oam_id") or rec.get("image_id") or f"oam_{idx}")
        if gid not in seen_groups:
            seen_groups[gid] = "train" if rng.random() < train_frac else "val"
        target_split = train_split if seen_groups[gid] == "train" else val_split

        scale = float(rng.uniform(0.20, 0.45))
        factor = max(2.0, min(4.0, float(round(0.10 / scale / sim.CANONICAL_GSD_M))))
        sat_bgr, _ = v3_degrade_to_satellite(bgr, empty_boxes, scale, rng, native_crown_px=12.0)
        big, _ = sim.upsample(sat_bgr, empty_boxes, factor)
        tiles = sim.tile_scene(big, empty_boxes, tile=sim.TILE, stride=sim.TILE, rng=rng)
        clean_indices = [ti for ti, (timg, _, _) in enumerate(tiles) if is_strictly_treeless_bgr(timg)]
        stats["rejected_green_tiles"] += len(tiles) - len(clean_indices)
        if not clean_indices:
            continue
        budget = max_total_tiles - stats["tiles"]
        perm = list(rng.permutation(len(clean_indices)))[:min(4, budget)]
        chosen = [clean_indices[p] for p in perm]
        count = sat_v2._emit_empty_tiles(target_split, f"oam_neg_{stats['source_scenes']:04d}", tiles, chosen)
        stats["tiles"] += count
        stats["empty_tiles"] += count
        if target_split == train_split:
            stats["train_tiles"] += count
        else:
            stats["val_tiles"] += count
        stats["source_scenes"] += 1
    return stats


def v3_build_synthetic_hard_negatives(out_split: Path, seed: int = 505, num_tiles: int = 40) -> dict:
    """Generate non-vegetated distractor tiles (roofs, roads, soil furrows, dark shadows) to prevent FP."""
    rng = np.random.default_rng(seed)
    empty_boxes = np.zeros((0, 4), dtype=np.float32)
    stats = {"tiles": 0, "empty_tiles": 0}
    tile = sim.TILE

    for i in range(num_tiles):
        mode = i % 4
        if mode == 0:  # Bright/terracotta rooftops + shadows on soil
            base = np.array([rng.uniform(100, 145), rng.uniform(115, 160), rng.uniform(135, 185)], np.float32)
            canvas = np.clip(base + rng.normal(0, 6, (tile, tile, 3)), 0, 255).astype(np.uint8)
            for _ in range(int(rng.integers(3, 8))):
                x0, y0 = int(rng.integers(30, tile - 140)), int(rng.integers(30, tile - 140))
                rw, rh = int(rng.integers(45, 130)), int(rng.integers(40, 110))
                cv2.rectangle(canvas, (x0 + 8, y0 + 8), (x0 + rw + 8, y0 + rh + 8), (45, 48, 52), -1)
                col = tuple(int(v) for v in rng.integers(155, 235, size=3))
                cv2.rectangle(canvas, (x0, y0), (x0 + rw, y0 + rh), col, -1)
        elif mode == 1:  # Asphalt road / tracks with dark tar seams
            base = np.array([rng.uniform(110, 150), rng.uniform(120, 155), rng.uniform(130, 170)], np.float32)
            canvas = np.clip(base + rng.normal(0, 7, (tile, tile, 3)), 0, 255).astype(np.uint8)
            y_mid = int(rng.integers(160, tile - 160))
            cv2.line(canvas, (0, y_mid), (tile, y_mid + int(rng.integers(-90, 90))), (48, 52, 56), int(rng.integers(28, 55)))
            cv2.line(canvas, (0, y_mid), (tile, y_mid + 20), (195, 195, 190), 2)
        elif mode == 2:  # Ploughed bare ochre soil furrows (no trees)
            base = np.array([rng.uniform(85, 115), rng.uniform(110, 145), rng.uniform(145, 185)], np.float32)
            canvas = np.clip(base + rng.normal(0, 5, (tile, tile, 3)), 0, 255).astype(np.uint8)
            step = int(rng.integers(18, 34))
            for yy in range(0, tile, step):
                cv2.line(canvas, (0, yy), (tile, yy + int(rng.integers(-12, 12))), (65, 82, 105), 3)
        else:  # Dark dry rocks / water patches on barren land
            base = np.array([rng.uniform(105, 140), rng.uniform(115, 145), rng.uniform(125, 155)], np.float32)
            canvas = np.clip(base + rng.normal(0, 8, (tile, tile, 3)), 0, 255).astype(np.uint8)
            for _ in range(int(rng.integers(4, 12))):
                cx, cy = int(rng.integers(40, tile - 40)), int(rng.integers(40, tile - 40))
                cv2.circle(canvas, (cx, cy), int(rng.integers(10, 28)), (48, 50, 54), -1)

        canvas = cv2.GaussianBlur(canvas, (0, 0), float(rng.uniform(0.5, 1.1)))
        sim.write_yolo(out_split / "images", out_split / "labels", f"syn_neg_{i:04d}", canvas, empty_boxes)
        stats["tiles"] += 1
        stats["empty_tiles"] += 1
    return stats


def build_merged_satellite_v3_dataset(
    root: Path,
    otd_train_dirs: list[Path],
    otd_val_dirs: list[Path],
    meknes_photos: list[tuple[Path, Path]] = (),
    meknes_negatives: list[Path] = (),
    spade_rows: list[dict] = (),
    oam_records=(),
    esri_fetcher=None,
    seed: int = POLICY["seed"],
    otd_passes: int = POLICY["otd_passes"],
    dense_cluster_passes: int = POLICY["dense_cluster_passes"],
    meknes_passes: int = POLICY["meknes_passes"],
    meknes_val_passes: int = POLICY["meknes_val_passes"],
    spade_passes: int = POLICY["spade_passes"],
    spade_val_passes: int = POLICY["spade_val_passes"],
    val_passes: int = POLICY["val_passes"],
    oam_max_tiles: int = POLICY["oam_max_tiles"],
    synthetic_neg_tiles: int = POLICY["synthetic_neg_tiles"],
    spade_loader=None,
) -> dict:
    """Assemble the Satellite v3 multi-source YOLO dataset with dense-cluster boost and clean negatives."""
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Refusing to overwrite non-empty dataset directory {root}")

    train_dir, val_dir = root / "train", root / "val"
    otd_tr_items = sim.otd_items(otd_train_dirs)
    otd_va_items = sim.otd_items(otd_val_dirs)
    manifest = {
        "policy": dict(POLICY),
        "seed": seed,
        "train_otd": v3_build_scenes(otd_tr_items, train_dir, seed, otd_passes, "otd"),
        "train_otd_dense_clusters": v3_build_scenes(
            otd_tr_items, train_dir, seed + 5, dense_cluster_passes, "otddense", max_tiles=8, empty_ratio=0.04, dense_only=True
        ),
        "val_otd_simulated": v3_build_scenes(otd_va_items, val_dir, seed + 2, val_passes, "otdval"),
    }
    if meknes_photos:
        mk_val_cnt = max(1, len(meknes_photos) // 4) if len(meknes_photos) >= 4 else 0
        mk_tr, mk_va = sat_v2.split_by_scene_key(meknes_photos, mk_val_cnt, lambda pair: Path(pair[0]).stem)
        manifest["train_meknes"] = v3_build_scenes(
            mk_tr, train_dir, seed + 1, meknes_passes, "meknes", max_tiles=6, empty_ratio=0.10
        )
        if mk_va:
            manifest["val_meknes"] = v3_build_scenes(
                mk_va, val_dir, seed + 3, meknes_val_passes, "mkval", max_tiles=6, empty_ratio=0.10
            )
    if spade_rows:
        sp_val_cnt = max(1, len(spade_rows) // 5) if len(spade_rows) >= 5 else 0
        sp_tr, sp_va = sat_v2.split_by_scene_key(spade_rows, sp_val_cnt, lambda row: str(row.get("scene_id", "")))
        manifest["train_spade"] = v3_build_spade_scenes(
            sp_tr, train_dir, seed=seed + 10, passes=spade_passes, loader=spade_loader, prefix="spade"
        )
        if sp_va:
            manifest["val_spade"] = v3_build_spade_scenes(
                sp_va, val_dir, seed=seed + 11, passes=spade_val_passes, loader=spade_loader, prefix="spadeval"
            )
    if meknes_negatives:
        neg_sorted = sorted(Path(p) for p in meknes_negatives)
        mk_neg_tr, mk_neg_va = (neg_sorted[:-1], neg_sorted[-1:]) if len(neg_sorted) >= 2 else (neg_sorted, [])
        manifest["train_meknes_negatives"] = sat_v2.build_meknes_negative_scenes(mk_neg_tr, train_dir, seed=seed + 20, passes=6)
        if mk_neg_va:
            manifest["val_meknes_negatives"] = sat_v2.build_meknes_negative_scenes(mk_neg_va, val_dir, seed=seed + 21, passes=2)
    if oam_records:
        manifest["oam_tcd_negatives"] = v3_build_oam_negatives(
            oam_records, train_dir, val_dir, seed=seed + 30, max_total_tiles=oam_max_tiles
        )
    if esri_fetcher is not None:
        manifest["esri_treeless_negatives"] = sat_v2.build_esri_negative_scenes(
            train_dir, fetch_fn=esri_fetcher, tiles_spec=sat_v2.VERIFIED_TREELESS_ESRI_TRAIN_TILES, seed=seed + 40
        )
        manifest["val_esri_treeless_negatives"] = sat_v2.build_esri_negative_scenes(
            val_dir, fetch_fn=esri_fetcher, tiles_spec=sat_v2.VERIFIED_TREELESS_ESRI_VAL_TILES, seed=seed + 41
        )
    if synthetic_neg_tiles > 0:
        manifest["synthetic_hard_negatives"] = v3_build_synthetic_hard_negatives(
            train_dir, seed=seed + 50, num_tiles=synthetic_neg_tiles
        )

    manifest["totals"] = {
        "train": sat_v2._summarize_yolo_split(train_dir),
        "val": sat_v2._summarize_yolo_split(val_dir),
    }
    sim.write_data_yaml(root)
    (root / "manifest_v3.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def evaluate_tile_predictions_v3(
    gt_by_stem: dict,
    raw_preds_by_stem: dict,
    conf_thresholds=POLICY["conf_sweep"],
    dense_min_boxes: int = 40,
) -> dict:
    """Evaluate predictions across IoU@0.50, strict IoU@0.70, per-domain splits, and grouped dense clusters."""
    eval_50 = sat_v2.evaluate_tile_predictions(gt_by_stem, raw_preds_by_stem, conf_thresholds, iou_match=0.50)
    best_conf = eval_50["recommended_conf"]
    eval_70_at_conf = sat_v2._eval_threshold(gt_by_stem, raw_preds_by_stem, best_conf, iou_match=0.70)
    ap70_conf01 = sat_v2._eval_threshold(gt_by_stem, raw_preds_by_stem, 0.01, iou_match=0.70)["ap50"]

    dense_stems = [s for s, boxes in gt_by_stem.items() if len(boxes) >= dense_min_boxes]
    if dense_stems:
        d_gt = {s: gt_by_stem[s] for s in dense_stems}
        d_pr = {s: raw_preds_by_stem.get(s, []) for s in dense_stems}
        grouped_50 = sat_v2._eval_threshold(d_gt, d_pr, best_conf, iou_match=0.50)
        grouped_70 = sat_v2._eval_threshold(d_gt, d_pr, best_conf, iou_match=0.70)
    else:
        grouped_50, grouped_70 = None, None

    return {
        **eval_50,
        "ap70_conf01": ap70_conf01,
        "strict_iou70_at_recommended": eval_70_at_conf,
        "grouped_dense_tiles": len(dense_stems),
        "grouped_clusters_iou50": grouped_50,
        "grouped_clusters_iou70": grouped_70,
    }


def audit_training_curve_v3(results_csv_path: Path) -> dict:
    """Extend curve audit with mAP75-proxy, convergence slope over final epochs, and fit diagnosis."""
    base = sat_v2.audit_training_curve(results_csv_path)
    with Path(results_csv_path).open(encoding="utf-8", newline="") as handle:
        rows = [{k.strip(): v.strip() for k, v in r.items() if k is not None} for r in csv.DictReader(handle)]
    tail = rows[-min(20, len(rows)):]
    tail_maps = [float(r["metrics/mAP50-95(B)"]) for r in tail if r.get("metrics/mAP50-95(B)")]
    tail_delta = round(tail_maps[-1] - tail_maps[0], 4) if len(tail_maps) >= 2 else 0.0
    base["tail_20ep_map50_95_delta"] = tail_delta
    return base


def select_winning_candidate_v3(results_summary: dict) -> str:
    """Rank candidates by IoU@0.50 F1, strict IoU@0.70 F1, mAP50-95, grouped cluster F1, and zero-FP control."""
    if not results_summary:
        raise ValueError("No trained candidates to compare")

    def _score(tag: str) -> tuple:
        cand = results_summary[tag]
        te = cand["tile_eval"]
        m50 = te["best_threshold_metrics"]
        m70 = te["strict_iou70_at_recommended"]
        grp = te.get("grouped_clusters_iou50") or m50
        return (
            round(0.45 * float(m50["f1"]) + 0.30 * float(m70["f1"]) + 0.25 * float(grp["f1"]), 5),
            float(cand["val_640"]["map50_95"]),
            float(cand["val_640"].get("map75", 0.0)),
            float(m50.get("count_r2") or 0.0),
            -float(m50["empty_fp_per_tile"]),
        )

    return max(results_summary, key=_score)
