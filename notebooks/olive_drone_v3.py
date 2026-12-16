"""Multi-site, multi-altitude drone image and video training helpers (Kaggle GPU v3)."""

import hashlib
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

from notebooks import olive_drone_v2 as v2
from notebooks import olive_experiments as exp

POLICY = {
    "version": "v3_yolo11s_multisite_multialt",
    "base_model": "yolo11s.pt",
    "class_name": "Olive_Tree",
    "seed": 42,
    "imgsz": 640,
    "epochs": 60,
    "patience": 12,
    "batch": 16,
    "lr0": 0.005,
    "cos_lr": True,
    "min_box_px": 4.0,
    "min_visibility": 0.45,
    "meknes_train_windows": [640, 960, 1440, 2240, 3240],
    "meknes_val_window": 1440,
    "tile_overlap": 0.20,
    "oblique_prob": 0.30,
    "video_degrade_prob": 0.35,
    "otd_video_aug_prob": 0.45,
    "closeup_crop_prob": 0.35,
    "prediction_floor": 0.01,
    "nms_iou": 0.50,
    "max_det": 3000,
    "confidence_grid": [round(0.15 + 0.05 * i, 2) for i in range(13)],
}


def stable_rng(key: str, seed: int = POLICY["seed"]) -> np.random.Generator:
    """Return a deterministic NumPy generator keyed by string and seed."""
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def motion_blur_bgr(bgr: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    """Apply directional linear motion blur to simulate panning drone video."""
    k = max(3, int(ksize) | 1)
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    s = float(kernel.sum())
    if s > 1e-6:
        kernel /= s
    return cv2.filter2D(bgr, -1, kernel)


def video_stream_degrade(pil_img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Simulate compressed/panning drone video frame artifacts deterministically."""
    bgr = cv2.cvtColor(np.asarray(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    if rng.random() < 0.65:
        k = int(rng.choice([5, 7, 9, 11]))
        ang = float(rng.uniform(-40.0, 40.0))
        bgr = motion_blur_bgr(bgr, k, ang)
    out = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if rng.random() < 0.55:
        out = out.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.5, 1.4))))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=int(rng.integers(38, 72)))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def oblique_warp_sample(
    pil_img: Image.Image,
    boxes_xyxy: list,
    rng: np.random.Generator,
    tilt_strength: float = 0.18,
    min_visibility: float = 0.45,
):
    """Apply keystone tilt homography (gimbal pitch) and clip transformed bounding boxes."""
    w, h = pil_img.size
    if w < 32 or h < 32:
        return pil_img, list(boxes_xyxy)

    dx_top = float(rng.uniform(0.06, tilt_strength)) * w
    dy_top = float(rng.uniform(0.02, tilt_strength * 0.6)) * h
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    if rng.random() < 0.5:
        dst = np.array([[dx_top, dy_top], [w - dx_top, dy_top], [w, h], [0, h]], dtype=np.float32)
    else:
        dst = np.array([[0, 0], [w, 0], [w - dx_top, h - dy_top], [dx_top, h - dy_top]], dtype=np.float32)

    H_mat = cv2.getPerspectiveTransform(src, dst)
    bgr = cv2.cvtColor(np.asarray(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    warped = cv2.warpPerspective(bgr, H_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    new_boxes = []
    for x1, y1, x2, y2 in boxes_xyxy:
        orig_area = max(1e-6, (x2 - x1) * (y2 - y1))
        corners = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float32)
        tc = cv2.perspectiveTransform(corners, H_mat)[0]
        nx1, ny1 = float(np.min(tc[:, 0])), float(np.min(tc[:, 1]))
        nx2, ny2 = float(np.max(tc[:, 0])), float(np.max(tc[:, 1]))
        cx1, cy1 = max(0.0, nx1), max(0.0, ny1)
        cx2, cy2 = min(float(w), nx2), min(float(h), ny2)
        vis_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
        raw_area = max(1e-6, (nx2 - nx1) * (ny2 - ny1))
        if (cx2 - cx1) >= 4.0 and (cy2 - cy1) >= 4.0 and (vis_area / max(orig_area, raw_area)) >= min_visibility:
            new_boxes.append([cx1, cy1, cx2, cy2])

    return Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)), new_boxes


def closeup_crop_sample(
    pil_img: Image.Image,
    boxes_xyxy: list,
    rng: np.random.Generator,
    scale_frac: float = 0.55,
    min_visibility: float = 0.45,
):
    """Crop a zoomed sub-window anchored near a crown to mimic low-altitude drone video."""
    w, h = pil_img.size
    cw = max(64, int(round(w * scale_frac)))
    ch = max(64, int(round(h * scale_frac)))
    if boxes_xyxy:
        bx1, by1, bx2, by2 = boxes_xyxy[int(rng.integers(0, len(boxes_xyxy)))]
        cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        ox = int(round(max(0, min(w - cw, cx - cw / 2.0 + rng.uniform(-cw * 0.15, cw * 0.15)))))
        oy = int(round(max(0, min(h - ch, cy - ch / 2.0 + rng.uniform(-ch * 0.15, ch * 0.15)))))
    else:
        ox = int(rng.integers(0, max(1, w - cw + 1)))
        oy = int(rng.integers(0, max(1, h - ch + 1)))
    cropped = pil_img.crop((ox, oy, ox + cw, oy + ch))
    c_boxes, _ = v2.crop_boxes(boxes_xyxy, ox, oy, cw, ch, 1.0, min_visibility)
    return cropped, c_boxes


def split_otd_by_flight(rows: list, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42) -> dict:
    """Split OTD scenes strictly by inferred DJI flight ID so zero adjacent frames leak."""
    flights = exp.infer_flights([Path(r["image"]).name for r in rows])
    by_flight = {}
    for row in rows:
        fname = Path(row["image"]).name
        fid = flights[fname]
        by_flight.setdefault(fid, []).append(row)

    flight_ids = sorted(by_flight.keys())
    rng = np.random.default_rng(seed)
    order = [flight_ids[i] for i in rng.permutation(len(flight_ids))]
    total = len(rows)
    n_val_target = max(1, round(total * val_frac))
    n_test_target = max(1, round(total * test_frac))

    splits = {"train": [], "val": [], "test": []}
    for fid in order:
        group = by_flight[fid]
        if len(splits["test"]) < n_test_target and len(flight_ids) >= 3:
            splits["test"].extend(group)
        elif len(splits["val"]) < n_val_target and len(flight_ids) >= 3:
            splits["val"].extend(group)
        else:
            splits["train"].extend(group)
    if not splits["train"] or not splits["val"] or not splits["test"]:
        raise ValueError("Unable to populate train/val/test flight partitions cleanly")
    return splits


def write_yolo_tile(
    tile_img: Image.Image,
    boxes_xyxy: list,
    out_img_path: Path,
    out_lbl_path: Path,
    target_size: int = 640,
    min_box_px: float = 4.0,
):
    """Resize tile to target_size square and write YOLO class-0 Olive_Tree labels."""
    w, h = tile_img.size
    if (w, h) != (target_size, target_size):
        resized = tile_img.resize((target_size, target_size), Image.Resampling.BILINEAR)
        sx, sy = target_size / max(1.0, float(w)), target_size / max(1.0, float(h))
        scaled = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in boxes_xyxy]
    else:
        resized, scaled = tile_img, boxes_xyxy

    out_img_path.parent.mkdir(parents=True, exist_ok=True)
    out_lbl_path.parent.mkdir(parents=True, exist_ok=True)
    resized.save(out_img_path, quality=92)
    lines = []
    for x1, y1, x2, y2 in scaled:
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(target_size), x2), min(float(target_size), y2)
        bw, bh = x2 - x1, y2 - y1
        if bw >= min_box_px and bh >= min_box_px:
            lines.append(f"0 {(x1 + x2) / 2.0 / target_size:.6f} {(y1 + y2) / 2.0 / target_size:.6f} "
                         f"{bw / target_size:.6f} {bh / target_size:.6f}")
    out_lbl_path.write_text("\n".join(lines), encoding="utf-8")


def build_multisite_dataset(
    meknes_splits: dict,
    otd_splits: dict,
    negatives: list,
    destination: Path,
    policy: dict = POLICY,
) -> dict:
    """Build combined multi-site, multi-altitude YOLO dataset with train-only oblique/video augmentations."""
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    imgsz = int(policy["imgsz"])
    min_px = float(policy["min_box_px"])
    min_vis = float(policy["min_visibility"])
    counts = {p: {"meknes_tiles": 0, "otd_tiles": 0, "aug_tiles": 0, "negatives": 0}
              for p in ("train", "val", "test")}

    for partition in ("train", "val", "test"):
        windows = list(policy["meknes_train_windows"]) if partition == "train" else [int(policy["meknes_val_window"])]
        for row in meknes_splits.get(partition, []):
            sid = row["scene_id"]
            with Image.open(row["image"]) as src_im:
                src = src_im.convert("RGB")
                sw, sh = src.size
                for win in windows:
                    xs = v2.window_starts(sw, win, policy["tile_overlap"])
                    ys = v2.window_starts(sh, win, policy["tile_overlap"])
                    for y in ys:
                        for x in xs:
                            w_crop = min(win, sw - x)
                            h_crop = min(win, sh - y)
                            if w_crop < 64 or h_crop < 64:
                                continue
                            tile = src.crop((x, y, x + w_crop, y + h_crop))
                            t_boxes, _ = v2.crop_boxes(row["boxes"], x, y, w_crop, h_crop, 1.0, min_vis)
                            tag = f"mk_{sid}_w{win}_{x}_{y}"
                            write_yolo_tile(
                                tile, t_boxes,
                                dest / "images" / partition / f"{tag}.jpg",
                                dest / "labels" / partition / f"{tag}.txt",
                                target_size=imgsz, min_box_px=min_px,
                            )
                            counts[partition]["meknes_tiles"] += 1

                            if partition == "train" and t_boxes:
                                rng = stable_rng(tag, policy["seed"])
                                if rng.random() < policy["oblique_prob"]:
                                    w_tile, w_boxes = oblique_warp_sample(tile, t_boxes, rng, min_visibility=min_vis)
                                    write_yolo_tile(
                                        w_tile, w_boxes,
                                        dest / "images" / partition / f"{tag}_obl.jpg",
                                        dest / "labels" / partition / f"{tag}_obl.txt",
                                        target_size=imgsz, min_box_px=min_px,
                                    )
                                    counts[partition]["aug_tiles"] += 1
                                elif rng.random() < policy["video_degrade_prob"]:
                                    v_tile = video_stream_degrade(tile, rng)
                                    write_yolo_tile(
                                        v_tile, t_boxes,
                                        dest / "images" / partition / f"{tag}_vid.jpg",
                                        dest / "labels" / partition / f"{tag}_vid.txt",
                                        target_size=imgsz, min_box_px=min_px,
                                    )
                                    counts[partition]["aug_tiles"] += 1

        for row in otd_splits.get(partition, []):
            sid = row["scene_id"]
            with Image.open(row["image"]) as src_im:
                src = src_im.convert("RGB")
                tag = f"otd_{sid}"
                write_yolo_tile(
                    src, row["boxes"],
                    dest / "images" / partition / f"{tag}.jpg",
                    dest / "labels" / partition / f"{tag}.txt",
                    target_size=imgsz, min_box_px=min_px,
                )
                counts[partition]["otd_tiles"] += 1

                if partition == "train" and row["boxes"]:
                    rng = stable_rng(tag, policy["seed"])
                    if rng.random() < policy["otd_video_aug_prob"]:
                        aug_img = video_stream_degrade(src, rng)
                        aug_boxes = row["boxes"]
                        if rng.random() < 0.45:
                            aug_img, aug_boxes = oblique_warp_sample(aug_img, aug_boxes, rng, min_visibility=min_vis)
                        write_yolo_tile(
                            aug_img, aug_boxes,
                            dest / "images" / partition / f"{tag}_vid.jpg",
                            dest / "labels" / partition / f"{tag}_vid.txt",
                            target_size=imgsz, min_box_px=min_px,
                        )
                        counts[partition]["aug_tiles"] += 1
                    if rng.random() < policy.get("closeup_crop_prob", 0.35):
                        c_img, c_boxes = closeup_crop_sample(src, row["boxes"], rng, min_visibility=min_vis)
                        if c_boxes:
                            write_yolo_tile(
                                c_img, c_boxes,
                                dest / "images" / partition / f"{tag}_zoom.jpg",
                                dest / "labels" / partition / f"{tag}_zoom.txt",
                                target_size=imgsz, min_box_px=min_px,
                            )
                            counts[partition]["aug_tiles"] += 1

        if partition in ("train", "val"):
            neg_slice = negatives[:max(0, len(negatives) // 2)] if partition == "train" else negatives[len(negatives) // 2:]
            for idx, neg_path in enumerate(neg_slice):
                with Image.open(neg_path) as nim:
                    ntag = f"neg_{partition}_{idx}_{Path(neg_path).stem}"
                    write_yolo_tile(
                        nim.convert("RGB"), [],
                        dest / "images" / partition / f"{ntag}.jpg",
                        dest / "labels" / partition / f"{ntag}.txt",
                        target_size=imgsz, min_box_px=min_px,
                    )
                    counts[partition]["negatives"] += 1

    yaml_text = "\n".join([
        f"path: {dest.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        f"  0: {policy['class_name']}",
        "",
    ])
    (dest / "data.yaml").write_text(yaml_text, encoding="utf-8")
    return counts


def balanced_selection_score(meknes_metrics: dict, otd_metrics: dict) -> tuple:
    """Rank checkpoints by macro-F1 across both Meknes dense groves and OTD UAV flights."""
    macro_f1 = 0.5 * (float(meknes_metrics["F1"]) + float(otd_metrics["F1"]))
    min_f1 = min(float(meknes_metrics["F1"]), float(otd_metrics["F1"]))
    mean_ap = 0.5 * (float(meknes_metrics["AP50"]) + float(otd_metrics["AP50"]))
    neg_fp = int(meknes_metrics.get("negative_FP_total") or 0)
    return (round(macro_f1, 6), round(min_f1, 6), round(mean_ap, 6), -neg_fp)
