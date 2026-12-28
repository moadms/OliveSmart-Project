"""Multi-source satellite olive-tree corpus builder & training-audit helpers (Satellite v2).

Combines strictly verified olive crown sources (OTD, OliveTreeCrownsDb Meknes train zone,
SPADE OC2 mature Mediterranean orchard tiles) degraded to satellite GSDs (z18 ~0.50 m/px and
z19 ~0.25 m/px), paired with verified treeless hard negatives (OAM-TCD 0-tree scenes,
Meknes negative crops, and inspected Esri runway tiles) so the detector suppresses roofs,
tarmac, roads, and open fields without dropping real olive crowns.
"""

from __future__ import annotations

import csv
import io
import json
import math
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from notebooks import olive_drone_v2 as v2
from notebooks import olive_satellite_sim as sim

POLICY = {
    "version": "sat_v2_multisource_yolo11",
    "architectures": ["yolo11s", "yolo11m"],
    "class_name": sim.CLASS_NAME,
    "canonical_gsd_m": sim.CANONICAL_GSD_M,
    "seed": 42,
    "epochs": 140,
    "patience": 28,
    "batch_by_arch": {"yolo11s": 24, "yolo11m": 16},
    "nbs": 64,
    "imgsz": 640,
    "optimizer": "AdamW",
    "lr0": 0.0012,
    "lrf": 0.01,
    "weight_decay": 0.001,
    "cos_lr": True,
    "warmup_epochs": 5,
    "close_mosaic": 20,
    "mosaic": 0.65,
    "mixup": 0.05,
    "copy_paste": 0.05,
    "scale": 0.45,
    "degrees": 10.0,
    "erasing": 0.10,
    "cls": 0.60,
    "box": 7.5,
    "dfl": 1.5,
    "max_det": 1000,
    "otd_passes": 10,
    "meknes_passes": 60,
    "meknes_val_passes": 4,
    "spade_passes": 18,
    "spade_val_passes": 3,
    "val_passes": 3,
    "oam_max_tiles": 550,
    "conf_sweep": [0.05, 0.10, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35, 0.40],
}

# Verified zero-tree Esri tiles (Marrakech Menara Airport asphalt runway, checked visually).
VERIFIED_TREELESS_ESRI_TRAIN_TILES = (
    (19, 250439, 213583),
    (19, 250440, 213583),
    (19, 250441, 213583),
    (18, 125219, 106791),
)
VERIFIED_TREELESS_ESRI_VAL_TILES = (
    (18, 125220, 106791),
)
VERIFIED_TREELESS_ESRI_TILES = VERIFIED_TREELESS_ESRI_TRAIN_TILES + VERIFIED_TREELESS_ESRI_VAL_TILES


def _is_placeholder_bgr(img: np.ndarray) -> bool:
    if img is None or img.size == 0:
        return True
    b_c = img[:, :, 0].astype(np.int32)
    r_c = img[:, :, 2].astype(np.int32)
    return float(np.mean(np.abs(r_c - b_c))) < 2.2 and float(np.std(img)) < 22.0


def fetch_esri_tile_bgr(zoom: int, tx: int, ty: int, timeout: int = 10) -> np.ndarray:
    """Download one 256x256 Esri World Imagery tile as BGR ndarray."""
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
    req = urllib.request.Request(url, headers={"User-Agent": "OliveSmart-SatV2/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        arr = np.asarray(bytearray(resp.read()), dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape[:2] != (256, 256) or _is_placeholder_bgr(decoded):
        raise ValueError(f"Unavailable or placeholder Esri tile z{zoom}/{ty}/{tx}")
    return decoded


def tight_annotated_crop(
    image: np.ndarray,
    boxes: np.ndarray | list,
    pad_px: int = 48,
    min_size: int = 128,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Crop a partially annotated tile tightly around its labeled boxes to avoid unlabeled edge bias."""
    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if len(arr) == 0 or image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    x1 = max(0, int(math.floor(float(arr[:, 0].min()))) - pad_px)
    y1 = max(0, int(math.floor(float(arr[:, 1].min()))) - pad_px)
    x2 = min(w, int(math.ceil(float(arr[:, 2].max()))) + pad_px)
    y2 = min(h, int(math.ceil(float(arr[:, 3].max()))) + pad_px)
    if x2 - x1 < min_size:
        cx = (x1 + x2) // 2
        x1 = max(0, min(w - min_size, cx - min_size // 2))
        x2 = min(w, x1 + min_size)
    if y2 - y1 < min_size:
        cy = (y1 + y2) // 2
        y1 = max(0, min(h - min_size, cy - min_size // 2))
        y2 = min(h, y1 + min_size)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    shifted = arr.copy()
    shifted[:, [0, 2]] = np.clip(shifted[:, [0, 2]] - x1, 0, x2 - x1)
    shifted[:, [1, 3]] = np.clip(shifted[:, [1, 3]] - y1, 0, y2 - y1)
    keep = (shifted[:, 2] - shifted[:, 0] >= 2.0) & (shifted[:, 3] - shifted[:, 1] >= 2.0)
    if not keep.any():
        return None
    return np.ascontiguousarray(image[y1:y2, x1:x2]), shifted[keep]


def split_by_scene_key(items, val_count: int, key_fn) -> tuple[list, list]:
    """Deterministically hold out tail scenes by sorted key so train and val stay scene-disjoint."""
    ordered = sorted(items, key=key_fn)
    if val_count <= 0 or len(ordered) <= val_count:
        return ordered, []
    return ordered[:-val_count], ordered[-val_count:]


def build_spade_satellite_scenes(
    spade_rows: list[dict],
    out_split: Path,
    seed: int = 101,
    passes: int = 18,
    loader=None,
    prefix: str = "spade",
) -> dict:
    """Degrade SPADE OC2 mature olive crops to z18/z19 satellite scales without unlabeled borders."""
    rng = np.random.default_rng(seed)
    stats = {"tiles": 0, "boxes": 0, "empty_tiles": 0, "scenes": 0, "skipped": 0}
    if not spade_rows:
        return stats
    load_fn = loader or (lambda row: cv2.cvtColor(np.asarray(v2._load_spade_tiff(row["image"])), cv2.COLOR_RGB2BGR))

    crops = []
    for row in spade_rows:
        bgr = load_fn(row)
        cropped = tight_annotated_crop(bgr, row.get("boxes", []))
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
            sat_img, sat_boxes = sim.degrade_to_satellite(img, boxes, crown / med, rng)
            big, big_boxes = sim.upsample(sat_img, sat_boxes, factor)
            for t_idx, (tile_img, tile_bx, _) in enumerate(sim.tile_scene(big, big_boxes, rng=rng)):
                if not len(tile_bx) or len(tile_bx) > sim.MAX_BOXES_PER_TILE:
                    continue
                stem = f"{prefix}_{scene_id}_p{p:02d}_{t_idx:02d}"
                sim.write_yolo(out_split / "images", out_split / "labels", stem, tile_img, tile_bx)
                stats["tiles"] += 1
                stats["boxes"] += int(len(tile_bx))
            stats["scenes"] += 1
    return stats


def is_verified_empty_oam_record(record: dict) -> bool:
    """True only when OAM-TCD metadata and annotation mask both prove zero trees are present."""
    lic = str(record.get("license") or "").lower()
    if not lic or "nc" in lic or "noncommercial" in lic:
        return False
    raw_coco = record.get("coco_annotations")
    if isinstance(raw_coco, str):
        raw_coco = raw_coco.strip()
        if not raw_coco:
            return False
        try:
            parsed = json.loads(raw_coco)
        except ValueError:
            return False
    elif isinstance(raw_coco, list):
        parsed = raw_coco
    else:
        return False
    if parsed:
        return False

    mask = record.get("annotation")
    if mask is not None:
        if isinstance(mask, dict) and mask.get("bytes") is not None:
            with Image.open(io.BytesIO(mask["bytes"])) as opened:
                arr = np.asarray(opened)
        elif isinstance(mask, (bytes, bytearray, memoryview)):
            with Image.open(io.BytesIO(mask)) as opened:
                arr = np.asarray(opened)
        elif isinstance(mask, Image.Image):
            arr = np.asarray(mask)
        else:
            arr = np.asarray(mask)
        if arr.size == 0 or int(np.max(arr)) > 0:
            return False
    return True


def _decode_pil_or_bgr(value) -> np.ndarray:
    if isinstance(value, dict) and value.get("bytes") is not None:
        with Image.open(io.BytesIO(value["bytes"])) as opened:
            return cv2.cvtColor(np.asarray(opened.convert("RGB")), cv2.COLOR_RGB2BGR)
    if isinstance(value, Image.Image):
        return cv2.cvtColor(np.asarray(value.convert("RGB")), cv2.COLOR_RGB2BGR)
    arr = np.asarray(value)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr
    raise ValueError("Unsupported image record payload")


def _emit_empty_tiles(out_split: Path, stem_prefix: str, tiles: list, indices=None) -> int:
    """Serialize zero-box background tiles cleanly using one shared YOLO writer path."""
    empty_boxes = np.zeros((0, 4), dtype=np.float32)
    chosen = indices if indices is not None else range(len(tiles))
    emitted = 0
    for idx in chosen:
        tile_img, _, _ = tiles[int(idx)]
        sim.write_yolo(
            out_split / "images",
            out_split / "labels",
            f"{stem_prefix}_{int(idx):02d}",
            tile_img,
            empty_boxes,
        )
        emitted += 1
    return emitted


def build_oam_negative_scenes(
    records,
    train_split: Path,
    val_split: Path,
    seed: int = 202,
    max_total_tiles: int = 550,
    train_frac: float = 0.80,
) -> dict:
    """Emit satellite-resolution empty background tiles strictly from verified 0-tree OAM-TCD records."""
    rng = np.random.default_rng(seed)
    stats = {"tiles": 0, "empty_tiles": 0, "train_tiles": 0, "val_tiles": 0, "source_scenes": 0}
    empty_boxes = np.zeros((0, 4), dtype=np.float32)

    seen_groups = {}
    for idx, rec in enumerate(records):
        if stats["tiles"] >= max_total_tiles:
            break
        if not is_verified_empty_oam_record(rec):
            continue
        bgr = _decode_pil_or_bgr(rec["image"])
        gid = str(rec.get("oam_id") or rec.get("image_id") or f"oam_{idx}")
        if gid not in seen_groups:
            seen_groups[gid] = "train" if rng.random() < train_frac else "val"
        target_split = train_split if seen_groups[gid] == "train" else val_split

        scale = float(rng.uniform(0.20, 0.45))
        factor = max(2.0, min(4.0, float(round(0.10 / scale / sim.CANONICAL_GSD_M))))
        sat_bgr, _ = sim.degrade_to_satellite(bgr, empty_boxes, scale, rng)
        big, _ = sim.upsample(sat_bgr, empty_boxes, factor)
        tiles = sim.tile_scene(big, empty_boxes, tile=sim.TILE, stride=sim.TILE, rng=rng)
        budget = max_total_tiles - stats["tiles"]
        chosen = list(rng.permutation(len(tiles)))[:min(4, budget)]
        count = _emit_empty_tiles(target_split, f"oam_neg_{stats['source_scenes']:04d}", tiles, chosen)
        stats["tiles"] += count
        stats["empty_tiles"] += count
        if target_split == train_split:
            stats["train_tiles"] += count
        else:
            stats["val_tiles"] += count
        stats["source_scenes"] += 1
    return stats


def build_esri_negative_scenes(
    out_split: Path,
    fetch_fn=fetch_esri_tile_bgr,
    tiles_spec=VERIFIED_TREELESS_ESRI_TILES,
    seed: int = 303,
) -> dict:
    """Emit empty YOLO tiles from inspected treeless Esri tiles so YOLO learns real Esri textures."""
    rng = np.random.default_rng(seed)
    stats = {"tiles": 0, "empty_tiles": 0, "fetched": 0, "errors": 0}
    empty_boxes = np.zeros((0, 4), dtype=np.float32)

    for zoom, tx, ty in tiles_spec:
        try:
            bgr = fetch_fn(zoom, tx, ty)
        except Exception:
            stats["errors"] += 1
            continue
        stats["fetched"] += 1
        factor = 2 if zoom >= 19 else 4
        big, _ = sim.upsample(bgr, empty_boxes, factor)
        tiles = sim.tile_scene(big, empty_boxes, tile=sim.TILE, stride=256, rng=rng)
        emitted = _emit_empty_tiles(out_split, f"esri_neg_z{zoom}_{ty}_{tx}", tiles)
        stats["tiles"] += emitted
        stats["empty_tiles"] += emitted
    return stats


def build_meknes_negative_scenes(neg_paths: list[Path], out_split: Path, seed: int = 404, passes: int = 4) -> dict:
    """Degrade verified negative Meknes crops ('Images Without Crowns') to satellite scale."""
    rng = np.random.default_rng(seed)
    stats = {"tiles": 0, "empty_tiles": 0, "source_images": 0}
    empty_boxes = np.zeros((0, 4), dtype=np.float32)
    for path in sorted(Path(p) for p in neg_paths):
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        stats["source_images"] += 1
        for p in range(passes):
            scale = float(rng.uniform(0.10, 0.25))
            factor = float(rng.choice([2, 3, 4]))
            sat_bgr, _ = sim.degrade_to_satellite(bgr, empty_boxes, scale, rng)
            big, _ = sim.upsample(sat_bgr, empty_boxes, factor)
            tiles = sim.tile_scene(big, empty_boxes, tile=sim.TILE, stride=sim.TILE, rng=rng)
            emitted = _emit_empty_tiles(out_split, f"mk_neg_{path.stem}_p{p:02d}", tiles)
            stats["tiles"] += emitted
            stats["empty_tiles"] += emitted
    return stats


def _summarize_yolo_split(split_dir: Path) -> dict:
    imgs = sorted((split_dir / "images").glob("*.jpg"))
    total_boxes = 0
    empty_tiles = 0
    for img_path in imgs:
        lbl = split_dir / "labels" / f"{img_path.stem}.txt"
        lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()] if lbl.is_file() else []
        total_boxes += len(lines)
        if not lines:
            empty_tiles += 1
    return {"tiles": len(imgs), "boxes": total_boxes, "empty_tiles": empty_tiles}


def build_merged_satellite_v2_dataset(
    root: Path,
    otd_train_dirs: list[Path],
    otd_val_dirs: list[Path],
    meknes_photos: list[tuple[Path, Path]] = (),
    meknes_negatives: list[Path] = (),
    spade_rows: list[dict] = (),
    oam_records=(),
    esri_fetcher=None,
    seed: int = 42,
    otd_passes: int = POLICY["otd_passes"],
    meknes_passes: int = POLICY["meknes_passes"],
    meknes_val_passes: int = POLICY["meknes_val_passes"],
    spade_passes: int = POLICY["spade_passes"],
    spade_val_passes: int = POLICY["spade_val_passes"],
    val_passes: int = POLICY["val_passes"],
    oam_max_tiles: int = POLICY["oam_max_tiles"],
    spade_loader=None,
) -> dict:
    """Assemble the unified, species-pure Satellite v2 training/validation YOLO tree with multi-domain validation."""
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"Refusing to overwrite non-empty dataset directory {root}")

    train_dir, val_dir = root / "train", root / "val"
    manifest = {
        "policy": dict(POLICY),
        "seed": seed,
        "train_otd": sim.build_scenes(sim.otd_items(otd_train_dirs), train_dir, seed, otd_passes, "otd"),
        "val_otd_simulated": sim.build_scenes(sim.otd_items(otd_val_dirs), val_dir, seed + 2, val_passes, "otdval"),
    }
    if meknes_photos:
        mk_val_cnt = max(1, len(meknes_photos) // 4) if len(meknes_photos) >= 4 else 0
        mk_tr, mk_va = split_by_scene_key(meknes_photos, mk_val_cnt, lambda pair: Path(pair[0]).stem)
        manifest["train_meknes"] = sim.build_scenes(
            mk_tr, train_dir, seed + 1, meknes_passes, "meknes", max_tiles=6, empty_ratio=0.15
        )
        if mk_va:
            manifest["val_meknes"] = sim.build_scenes(
                mk_va, val_dir, seed + 3, meknes_val_passes, "mkval", max_tiles=6, empty_ratio=0.15
            )
    if spade_rows:
        sp_val_cnt = max(1, len(spade_rows) // 5) if len(spade_rows) >= 5 else 0
        sp_tr, sp_va = split_by_scene_key(spade_rows, sp_val_cnt, lambda row: str(row.get("scene_id", "")))
        manifest["train_spade"] = build_spade_satellite_scenes(
            sp_tr, train_dir, seed=seed + 10, passes=spade_passes, loader=spade_loader, prefix="spade"
        )
        if sp_va:
            manifest["val_spade"] = build_spade_satellite_scenes(
                sp_va, val_dir, seed=seed + 11, passes=spade_val_passes, loader=spade_loader, prefix="spadeval"
            )
    if meknes_negatives:
        neg_sorted = sorted(Path(p) for p in meknes_negatives)
        mk_neg_tr, mk_neg_va = (neg_sorted[:-1], neg_sorted[-1:]) if len(neg_sorted) >= 2 else (neg_sorted, [])
        manifest["train_meknes_negatives"] = build_meknes_negative_scenes(mk_neg_tr, train_dir, seed=seed + 20)
        if mk_neg_va:
            manifest["val_meknes_negatives"] = build_meknes_negative_scenes(mk_neg_va, val_dir, seed=seed + 21, passes=2)
    if oam_records:
        manifest["oam_tcd_negatives"] = build_oam_negative_scenes(
            oam_records, train_dir, val_dir, seed=seed + 30, max_total_tiles=oam_max_tiles
        )
    if esri_fetcher is not None:
        manifest["esri_treeless_negatives"] = build_esri_negative_scenes(
            train_dir, fetch_fn=esri_fetcher, tiles_spec=VERIFIED_TREELESS_ESRI_TRAIN_TILES, seed=seed + 40
        )
        manifest["val_esri_treeless_negatives"] = build_esri_negative_scenes(
            val_dir, fetch_fn=esri_fetcher, tiles_spec=VERIFIED_TREELESS_ESRI_VAL_TILES, seed=seed + 41
        )

    manifest["totals"] = {
        "train": _summarize_yolo_split(train_dir),
        "val": _summarize_yolo_split(val_dir),
    }
    sim.write_data_yaml(root)
    (root / "manifest_v2.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def compute_count_metrics(gt_counts: list[int], pred_counts: list[int]) -> dict:
    """Compute crown counting MAE, RMSE, bias, MAPE (non-empty), and R^2 across scenes."""
    gt = np.asarray(gt_counts, dtype=np.float64)
    pr = np.asarray(pred_counts, dtype=np.float64)
    if gt.size == 0 or gt.size != pr.size:
        raise ValueError("Count arrays must be non-empty and have equal length")
    err = pr - gt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    pos = gt > 0
    mape = float(np.mean(np.abs(err[pos]) / gt[pos]) * 100.0) if pos.any() else None
    ss_tot = float(np.sum((gt - np.mean(gt)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 1e-9 else None
    return {
        "scenes": int(gt.size),
        "gt_total": int(np.sum(gt)),
        "pred_total": int(np.sum(pr)),
        "count_mae": round(mae, 4),
        "count_rmse": round(rmse, 4),
        "count_bias": round(bias, 4),
        "count_mape_pct": None if mape is None else round(mape, 2),
        "count_r2": None if r2 is None else round(r2, 4),
    }


def _box_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = max(0.0, float((box[2] - box[0]) * (box[3] - box[1])))
    area_b = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


def _eval_threshold(gt_by_stem: dict, preds_by_stem: dict, conf: float, iou_match: float = 0.50) -> dict:
    tp = fp = fn = empty_tiles = empty_fp = empty_alarm_tiles = 0
    gt_counts, pred_counts = [], []
    ranked_hits = []
    total_gt = 0

    for stem, gt_list in gt_by_stem.items():
        gt_arr = np.asarray(gt_list, dtype=np.float32).reshape(-1, 4)
        total_gt += len(gt_arr)
        raw = np.asarray(preds_by_stem.get(stem, []), dtype=np.float32).reshape(-1, 5)
        kept = raw[raw[:, 4] >= conf] if len(raw) else raw
        order = np.argsort(-kept[:, 4]) if len(kept) else np.empty((0,), dtype=np.int64)
        kept = kept[order]

        gt_counts.append(len(gt_arr))
        pred_counts.append(len(kept))
        if len(gt_arr) == 0:
            empty_tiles += 1
            empty_fp += len(kept)
            if len(kept) > 0:
                empty_alarm_tiles += 1
            fp += len(kept)
            for row in kept:
                ranked_hits.append((float(row[4]), 0))
            continue

        used = np.zeros(len(gt_arr), dtype=bool)
        for row in kept:
            ious = _box_iou_one_to_many(row[:4], gt_arr)
            ious[used] = -1.0
            best_idx = int(np.argmax(ious))
            if float(ious[best_idx]) >= iou_match:
                used[best_idx] = True
                tp += 1
                ranked_hits.append((float(row[4]), 1))
            else:
                fp += 1
                ranked_hits.append((float(row[4]), 0))
        fn += int((~used).sum())

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    ap50 = 0.0
    if total_gt > 0 and ranked_hits:
        ranked_hits.sort(key=lambda x: -x[0])
        hits_arr = np.cumsum([h for _, h in ranked_hits], dtype=np.float64)
        rec_curve = hits_arr / total_gt
        prec_curve = hits_arr / np.arange(1, len(hits_arr) + 1, dtype=np.float64)
        ap50 = float(np.mean([prec_curve[rec_curve >= thr].max() if (rec_curve >= thr).any() else 0.0
                              for thr in np.linspace(0.0, 1.0, 101)]))

    out = {
        "conf": round(float(conf), 3),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "ap50": round(ap50, 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "empty_tiles": int(empty_tiles),
        "empty_fp_total": int(empty_fp),
        "empty_fp_per_tile": round(empty_fp / max(1, empty_tiles), 4),
        "empty_false_alarm_rate": round(empty_alarm_tiles / max(1, empty_tiles), 4),
    }
    out.update(compute_count_metrics(gt_counts, pred_counts))
    return out


def _domain_of_stem(stem: str) -> str:
    if stem.startswith("otdval_"):
        return "otd_val"
    if stem.startswith("mkval_"):
        return "meknes_val"
    if stem.startswith("spadeval_"):
        return "spade_val"
    if stem.startswith(("oam_neg_", "mk_neg_", "esri_neg_")):
        return "hard_negatives"
    return "other"


def evaluate_tile_predictions(
    gt_by_stem: dict,
    raw_preds_by_stem: dict,
    conf_thresholds=POLICY["conf_sweep"],
    iou_match: float = 0.50,
) -> dict:
    """Compute threshold-swept detection, counting, negative-FP, and per-domain validation metrics."""
    curve = {f"{float(c):.2f}": _eval_threshold(gt_by_stem, raw_preds_by_stem, float(c), iou_match)
             for c in conf_thresholds}
    best_key = max(
        curve,
        key=lambda k: (curve[k]["f1"], -curve[k]["empty_fp_per_tile"], -curve[k]["count_mae"]),
    )
    best_conf = float(best_key)
    all_ap50 = _eval_threshold(gt_by_stem, raw_preds_by_stem, 0.01, iou_match)["ap50"]

    by_domain = {}
    stems_by_dom = {}
    for stem in gt_by_stem:
        stems_by_dom.setdefault(_domain_of_stem(stem), []).append(stem)
    for dom, stems in sorted(stems_by_dom.items()):
        sub_gt = {s: gt_by_stem[s] for s in stems}
        sub_pr = {s: raw_preds_by_stem.get(s, []) for s in stems}
        by_domain[dom] = _eval_threshold(sub_gt, sub_pr, best_conf, iou_match)

    return {
        "ap50_conf01": all_ap50,
        "recommended_conf": best_conf,
        "best_threshold_metrics": curve[best_key],
        "threshold_curve": curve,
        "per_domain_at_recommended": by_domain,
    }


def read_yolo_val_ground_truth(val_dir: Path) -> dict[str, list[list[float]]]:
    """Load validation tile pixel ground-truth boxes keyed by filename stem."""
    val_dir = Path(val_dir)
    gt = {}
    for img_path in sorted((val_dir / "images").glob("*.jpg")):
        with Image.open(img_path) as opened:
            w, h = opened.size
        lbl_path = val_dir / "labels" / f"{img_path.stem}.txt"
        gt[img_path.stem] = sim.read_yolo_boxes(lbl_path, w, h).tolist() if lbl_path.is_file() else []
    return gt


def select_winning_candidate(results_summary: dict) -> str:
    """Choose best trained architecture using multi-domain F1, mAP50-95, count R2, and FP control."""
    if not results_summary:
        raise ValueError("No trained candidates to compare")
    return max(
        results_summary,
        key=lambda t: (
            results_summary[t]["tile_eval"]["best_threshold_metrics"]["f1"],
            results_summary[t]["val_640"]["map50_95"],
            results_summary[t]["tile_eval"]["best_threshold_metrics"]["count_r2"] or 0.0,
            -results_summary[t]["tile_eval"]["best_threshold_metrics"]["empty_fp_per_tile"],
        ),
    )


def audit_training_curve(results_csv_path: Path) -> dict:
    """Analyze Ultralytics results.csv to quantify convergence and overfit/underfit risk."""
    rows = []
    with Path(results_csv_path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            cleaned = {k.strip(): v.strip() for k, v in raw.items() if k is not None}
            rows.append(cleaned)
    if not rows:
        raise ValueError(f"Empty training curve file: {results_csv_path}")

    def _f(row, key, default=0.0):
        try:
            return float(row[key])
        except (KeyError, ValueError, TypeError):
            return default

    best_row = max(rows, key=lambda r: (_f(r, "metrics/mAP50-95(B)"), _f(r, "metrics/mAP50(B)")))
    last_row = rows[-1]
    p = _f(best_row, "metrics/precision(B)")
    r = _f(best_row, "metrics/recall(B)")
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    tr_box = _f(last_row, "train/box_loss")
    va_box = _f(last_row, "val/box_loss")
    tr_cls = _f(last_row, "train/cls_loss")
    va_cls = _f(last_row, "val/cls_loss")
    tr_dfl = _f(last_row, "train/dfl_loss")
    va_dfl = _f(last_row, "val/dfl_loss")
    gap = va_box - tr_box

    if _f(best_row, "metrics/mAP50(B)") < 0.65:
        status = "underfitting_risk"
    elif tr_box > 0 and (va_box / tr_box) > 1.35 and gap > 0.35:
        status = "overfitting_risk"
    else:
        status = "healthy"

    return {
        "epochs_completed": len(rows),
        "best_epoch": int(_f(best_row, "epoch")),
        "best_map50": round(_f(best_row, "metrics/mAP50(B)"), 4),
        "best_map50_95": round(_f(best_row, "metrics/mAP50-95(B)"), 4),
        "best_precision": round(p, 4),
        "best_recall": round(r, 4),
        "best_f1": round(f1, 4),
        "final_train_box_loss": round(tr_box, 4),
        "final_val_box_loss": round(va_box, 4),
        "box_loss_gap": round(gap, 4),
        "final_train_cls_loss": round(tr_cls, 4),
        "final_val_cls_loss": round(va_cls, 4),
        "cls_loss_gap": round(va_cls - tr_cls, 4),
        "final_train_dfl_loss": round(tr_dfl, 4),
        "final_val_dfl_loss": round(va_dfl, 4),
        "fit_status": status,
    }
