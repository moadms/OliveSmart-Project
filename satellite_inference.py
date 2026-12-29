"""Tiled olive-crown inference on satellite imagery, shared by the API and the offline evaluation.

Native imagery (Esri z18 ~0.5 m/px, z19 ~0.25-0.3 m/px) is upsampled with bicubic interpolation to
the canonical training resolution (~0.125 m/px) before 640 px tiles are passed to the detector.
Each detection is kept only by the tile whose core contains its centre, so overlapping tiles never
produce duplicate trees; a final NMS removes residual overlaps.
"""
import math

import cv2
import numpy as np

CANONICAL_GSD_M = 0.125
TILE = 640
STRIDE = 512


def upsample_factor(gsd_m, target_gsd_m=CANONICAL_GSD_M):
    if not isinstance(gsd_m, (int, float)) or isinstance(gsd_m, bool) or not math.isfinite(gsd_m) or gsd_m <= 0:
        raise ValueError("ground sampling distance must be a positive finite number")
    if not isinstance(target_gsd_m, (int, float)) or isinstance(target_gsd_m, bool) or not math.isfinite(target_gsd_m) or target_gsd_m <= 0:
        raise ValueError("target ground sampling distance must be a positive finite number")
    return int(min(6, max(1, math.floor(gsd_m / target_gsd_m + 0.60))))


def web_mercator_gsd(lat, zoom):
    return 156543.03392 * math.cos(math.radians(lat)) / (2 ** zoom)


def _starts(length, tile=TILE, stride=STRIDE):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _cores(starts, length, tile=TILE):
    cores = []
    for i, s in enumerate(starts):
        lo = 0.0 if i == 0 else (starts[i - 1] + tile + s) / 2.0
        hi = float(length) if i == len(starts) - 1 else (s + tile + starts[i + 1]) / 2.0
        cores.append((lo, hi))
    return cores


def _nms(boxes, iou):
    if len(boxes) == 0:
        return boxes
    order = np.argsort(-boxes[:, 4])
    boxes = boxes[order]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = np.ones(len(boxes), bool)
    for i in range(len(boxes)):
        if not keep[i]:
            continue
        xx1 = np.maximum(boxes[i, 0], boxes[i + 1:, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[i + 1:, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[i + 1:, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[i + 1:, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        overlap = inter / np.maximum(area[i] + area[i + 1:] - inter, 1e-6)
        keep[i + 1:] &= overlap <= iou
    return boxes[keep]


def enhance_contrast_clahe(image, clip_limit=1.5, grid_size=8):
    """Apply subtle lightness-only CLAHE to separate faint/shaded olive crowns from soil or grass."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(grid_size), int(grid_size)))
    return cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def detect_crowns(model, image, gsd_m, conf, upsample=None, iou=0.5, max_det=1000, batch=None, polygon=None):
    """Return an (N, 5) array of [x1, y1, x2, y2, confidence] in native image pixels."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected a BGR image")
    eff_batch = max(1, int(batch if batch is not None else getattr(model, "_olivesmart_batch", 8)))
    factor = int(upsample or upsample_factor(gsd_m))
    big = image if factor == 1 else cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    height, width = big.shape[:2]
    if height < TILE or width < TILE:
        fill = [int(v) for v in np.median(big.reshape(-1, 3), axis=0)]
        big = cv2.copyMakeBorder(big, 0, max(0, TILE - height), 0, max(0, TILE - width),
                                 cv2.BORDER_CONSTANT, value=fill)
    ys, xs = _starts(big.shape[0]), _starts(big.shape[1])
    y_cores, x_cores = _cores(ys, big.shape[0]), _cores(xs, big.shape[1])
    jobs = [(x, y, xc, yc) for y, yc in zip(ys, y_cores) for x, xc in zip(xs, x_cores)]

    if polygon is not None and len(polygon) >= 3:
        poly_big = np.round(np.asarray(polygon, dtype=np.float32) * factor).astype(np.int32)
        poly_mask = np.zeros((big.shape[0], big.shape[1]), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [poly_big], 1)
        pad_big = max(16, int(round(32 * factor)))
        jobs = [
            (x, y, xc, yc) for x, y, xc, yc in jobs
            if poly_mask[max(0, int(yc[0]) - pad_big):min(big.shape[0], int(yc[1]) + pad_big),
                         max(0, int(xc[0]) - pad_big):min(big.shape[1], int(xc[1]) + pad_big)].any()
        ]

    found = []
    for start in range(0, len(jobs), eff_batch):
        chunk = jobs[start:start + eff_batch]
        tiles = [np.ascontiguousarray(big[y:y + TILE, x:x + TILE]) for x, y, _, _ in chunk]
        results = model.predict(tiles, imgsz=TILE, conf=conf, iou=iou, max_det=max_det, verbose=False)
        for (x, y, xc, yc), result in zip(chunk, results):
            if result.boxes is None or len(result.boxes) == 0:
                continue
            data = np.column_stack([result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()])
            data[:, [0, 2]] += x
            data[:, [1, 3]] += y
            cx, cy = (data[:, 0] + data[:, 2]) / 2, (data[:, 1] + data[:, 3]) / 2
            inside = (cx >= xc[0]) & (cx < xc[1]) & (cy >= yc[0]) & (cy < yc[1]) & (cx < width) & (cy < height)
            found.append(data[inside])
    del big
    boxes = np.concatenate(found) if found else np.zeros((0, 5), np.float32)
    boxes = _nms(boxes.astype(np.float32), iou)
    boxes[:, :4] /= factor
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, image.shape[1])
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, image.shape[0])
    return boxes
