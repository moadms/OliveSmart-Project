import base64
import gc
import math
import os
import threading
import time
import cv2
import numpy as np
import torch

from detect_any_polygon import get_drone_model, get_health_model
from model_registry import HEALTH_WARNING, load_drone_video_detector

_DEFAULT_GET_DRONE_MODEL = get_drone_model


def _decode_base64_image(image_b64: str):
    if not image_b64:
        raise ValueError("Empty image_base64 payload")
    if "," in image_b64 and image_b64.strip().startswith("data:"):
        image_b64 = image_b64.split(",", 1)[1]
    raw_bytes = base64.b64decode(image_b64)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("Unable to decode image_base64 into a valid BGR frame")
    return bgr


def _gray_world(bgr_img: np.ndarray) -> np.ndarray:
    """Equilibrage chromatique Gray-World ignorant les pixels de ciel bleu, sans allocation float32 plein cadre."""
    h, w = bgr_img.shape[:2]
    max_dim = max(h, w)
    if max_dim > 320:
        scale = 320.0 / max_dim
        sample = cv2.resize(bgr_img, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
                            interpolation=cv2.INTER_AREA)
    else:
        sample = bgr_img

    sf = sample.astype(np.float32)
    b_pix, g_pix, r_pix = sf[:, :, 0], sf[:, :, 1], sf[:, :, 2]
    sum_rgb = b_pix + g_pix + r_pix
    non_sky = (~((b_pix > 175.0) & (b_pix > g_pix + 15.0))) & (sum_rgb > 24.0) & (sum_rgb < 735.0)
    if float(np.mean(non_sky)) < 0.05:
        non_sky = np.ones(sample.shape[:2], dtype=bool)
    b_m = max(1.0, float(np.mean(b_pix[non_sky])))
    g_m = max(1.0, float(np.mean(g_pix[non_sky])))
    r_m = max(1.0, float(np.mean(r_pix[non_sky])))
    avg_g = (b_m + g_m + r_m) / 3.0

    # Eviter qu'une prairie verte dominante (g_m >> r_m, b_m) fasse virer le feuillage au magenta.
    g_b, g_g, g_r = avg_g / b_m, avg_g / g_m, avg_g / r_m
    if g_m > r_m + 10.0 and g_m > b_m + 10.0:
        g_b = max(0.86, min(1.18, g_b))
        g_g = max(0.86, min(1.18, g_g))
        g_r = max(0.86, min(1.18, g_r))

    ramp = np.arange(256, dtype=np.float32)
    lut = np.stack([
        np.clip(ramp * g_b, 0, 255).astype(np.uint8),
        np.clip(ramp * g_g, 0, 255).astype(np.uint8),
        np.clip(ramp * g_r, 0, 255).astype(np.uint8),
    ], axis=-1).reshape(256, 1, 3)
    return cv2.LUT(bgr_img, lut)


def _health_color(health: str) -> str:
    if health == "SUSPECT":
        return "#ff5252"
    if health == "STRESS":
        return "#ffb300"
    return "#00e676"


def _health_texts(health: str):
    return (
        "Categorie RGB indicative, non validee sur le terrain: " + health,
        "Inspection agronomique requise; aucun diagnostic ni traitement deduit de ce proxy",
    )


def _classify_crops_hybrid(bgr_img: np.ndarray, bgr_gw: np.ndarray, boxes_xyxy: list):
    """
    Classifie un lot de couronnes via YOLO11s-cls (Gray-World) + calibration spectrale ExG/VARI/Z-score sur image équilibrée Gray-World.
    Retourne pour chaque boîte: (health, health_conf, raw_margin, raw_top1, p_sain, p_stress, p_suspect, sub_exg, z_exg)
    """
    H, W = bgr_gw.shape[:2]

    crown_stats = []
    for (x1, y1, x2, y2) in boxes_xyxy:
        cx, cy = int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0))
        rh = max(3, int(round((y2 - y1) * 0.25)))
        rw = max(3, int(round((x2 - x1) * 0.25)))
        wy1, wy2 = max(0, cy - rh), min(H, cy + rh + 1)
        wx1, wx2 = max(0, cx - rw), min(W, cx + rw + 1)
        patch_f = bgr_gw[wy1:wy2, wx1:wx2].astype(np.float32)
        raw_f = bgr_img[wy1:wy2, wx1:wx2].astype(np.float32)
        if patch_f.size == 0:
            crown_stats.append((0.0, 0.0, 0.0, 0.0))
            continue
        gw_b = float(np.mean(patch_f[:, :, 0]))
        gw_g = float(np.mean(patch_f[:, :, 1]))
        gw_r = float(np.mean(patch_f[:, :, 2]))
        gw_exg = 2.0 * gw_g - gw_r - gw_b
        raw_b = float(np.mean(raw_f[:, :, 0]))
        raw_g = float(np.mean(raw_f[:, :, 1]))
        raw_r = float(np.mean(raw_f[:, :, 2]))
        raw_exg = 2.0 * raw_g - raw_r - raw_b
        if raw_g > raw_r + 3.0 and raw_g > raw_b + 3.0 and raw_exg > gw_exg:
            crown_stats.append((raw_exg, raw_r, raw_g, raw_b))
        else:
            crown_stats.append((gw_exg, gw_r, gw_g, gw_b))

    crown_exgs = [s[0] for s in crown_stats]
    exg_med = float(np.median(crown_exgs)) if crown_exgs else 12.0
    exg_std = max(4.0, float(np.std(crown_exgs)) if crown_exgs else 6.0)

    h_model = get_health_model()
    cls_probs = [None] * len(boxes_xyxy)
    if h_model is not None and boxes_xyxy:
        try:
            crops_128 = []
            crop_idxs = []
            for idx_b, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
                patch = bgr_gw[max(0, int(y1)):min(H, int(y2)), max(0, int(x1)):min(W, int(x2))]
                if patch.size > 0 and patch.shape[0] >= 4 and patch.shape[1] >= 4:
                    crops_128.append(cv2.resize(patch, (128, 128), interpolation=cv2.INTER_AREA))
                    crop_idxs.append(idx_b)
            for b_start in range(0, len(crops_128), 64):
                sub_c = crops_128[b_start:b_start + 64]
                sub_i = crop_idxs[b_start:b_start + 64]
                preds = h_model.predict(source=sub_c, imgsz=128, batch=len(sub_c), verbose=False)
                for bi, pred in zip(sub_i, preds):
                    raw_p = pred.probs.data.tolist()
                    names_map = pred.names
                    p_sain, p_stress, p_suspect = 0.34, 0.33, 0.33
                    for k_idx, pv in enumerate(raw_p):
                        cname = str(names_map.get(k_idx, "")).upper()
                        if "SAIN" in cname or "HEALTH" in cname:
                            p_sain = float(pv)
                        elif "STRESS" in cname:
                            p_stress = float(pv)
                        elif "SUSPECT" in cname or "DISEASE" in cname or "PEACOCK" in cname:
                            p_suspect = float(pv)
                    cls_probs[bi] = (p_sain, p_stress, p_suspect)
        except Exception as err:
            print(f"[Drone Health Classifier Warning]: {err}")

    results = []
    for idx_b, (sub_exg, sub_r, sub_g, sub_b) in enumerate(crown_stats):
        gcc = sub_g / max(1.0, sub_r + sub_g + sub_b)
        vari = (sub_g - sub_r) / max(1.0, sub_g + sub_r - sub_b)
        z_exg = (sub_exg - exg_med) / exg_std

        ct = cls_probs[idx_b]
        if ct is not None:
            p_sain, p_stress, p_suspect = ct
            sp = sorted([p_sain, p_stress, p_suspect], reverse=True)
            raw_top1 = sp[0]
            raw_margin = sp[0] - sp[1]

            if z_exg >= -0.45 and vari >= 0.01 and (p_sain + p_stress) > 0.18:
                if p_sain >= p_stress or sub_exg >= 8.5:
                    health = "SAIN"
                    h_conf = max(0.76, min(0.98, 0.55 * p_sain + 0.45 * min(1.0, max(0.0, (sub_exg + 6.0) / 32.0))))
                else:
                    health = "STRESS"
                    h_conf = max(0.68, min(0.94, 0.60 * p_stress + 0.32))
            else:
                if p_sain >= p_stress and p_sain >= p_suspect:
                    health, h_conf = "SAIN", p_sain
                elif p_stress >= p_sain and p_stress >= p_suspect:
                    health, h_conf = "STRESS", p_stress
                else:
                    health, h_conf = "SUSPECT", p_suspect
        else:
            if sub_exg >= 8.5 and gcc >= 0.35:
                health, h_conf = "SAIN", 0.88
            elif sub_exg >= 1.5 and gcc >= 0.32:
                health, h_conf = "STRESS", 0.80
            else:
                health, h_conf = "SUSPECT", 0.75
            p_sain = 0.85 if health == "SAIN" else 0.15
            p_stress = 0.80 if health == "STRESS" else 0.10
            p_suspect = 0.75 if health == "SUSPECT" else 0.05
            raw_top1 = h_conf
            raw_margin = 0.26

        results.append((health, float(h_conf), float(raw_margin), float(raw_top1), float(p_sain), float(p_stress), float(p_suspect), sub_exg, z_exg))
    return results


def _build_roi_poly_px(roi_points, W: int, H: int):
    if not roi_points or len(roi_points) < 3:
        return None
    pts = []
    for p in roi_points:
        rx = float(p.get("x", 0.0))
        ry = float(p.get("y", 0.0))
        pts.append([int(round(max(0.0, min(1.0, rx)) * W)), int(round(max(0.0, min(1.0, ry)) * H))])
    return np.array(pts, dtype=np.int32)


def _filter_boxes_by_roi(kept, roi_poly):
    if roi_poly is None:
        return kept
    return [
        (x1, y1, x2, y2, score)
        for (x1, y1, x2, y2, score) in kept
        if cv2.pointPolygonTest(roi_poly, ((x1 + x2) / 2.0, (y1 + y2) / 2.0), False) >= 0
    ]


def _detect_image_v2(bgr: np.ndarray, roi_poly):
    """Inférence tuilée 1440 px du détecteur Kaggle Drone v2 (Meknès / multi-résolution) filtrée sur la ROI."""
    from experimental_olive_detector import _detect_experimental_olive_boxes
    from model_registry import experimental_drone_v2_metadata, load_experimental_drone_v2_detector

    metadata = experimental_drone_v2_metadata()
    kept, _, _ = _detect_experimental_olive_boxes(bgr, metadata, load_experimental_drone_v2_detector)
    return _filter_boxes_by_roi(kept, roi_poly)


def _detect_image_kaggle_olive_v1(bgr: np.ndarray, roi_poly):
    """Inférence tuilée 960 px du détecteur Kaggle Meknès v1 filtrée sur la ROI."""
    from experimental_olive_detector import _detect_experimental_olive_boxes
    from model_registry import experimental_olive_metadata, load_experimental_olive_detector

    metadata = experimental_olive_metadata()
    kept, _, _ = _detect_experimental_olive_boxes(bgr, metadata, load_experimental_olive_detector)
    return _filter_boxes_by_roi(kept, roi_poly)


def _detect_image_kaggle_otd(bgr: np.ndarray, roi_poly):
    """Inférence Kaggle OTD (olivesmart-experiments-gpu, n640_flight) filtrée sur la ROI."""
    from experimental_tree_detector import _detect_experimental_tree_boxes

    kept, _, _ = _detect_experimental_tree_boxes(bgr)
    return _filter_boxes_by_roi(kept, roi_poly)


def _detect_video_v2(bgr, roi_poly):
    """Experimental whole-frame protocol, selected on simulated video frames."""
    from experimental_olive_detector import _INFERENCE_LOCK
    from model_registry import load_experimental_drone_v2_detector

    height, width = bgr.shape[:2]
    with _INFERENCE_LOCK, torch.inference_mode():
        model = load_experimental_drone_v2_detector()
        result = model.predict(bgr, imgsz=640, conf=0.45, iou=0.5, max_det=3000, verbose=False)[0]
    detections = []
    for box in result.boxes:
        if int(box.cls[0]) != 0:
            raise ValueError("Unexpected class from experimental video detector")
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
        score = float(box.conf[0])
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2, score)):
            raise ValueError("Non-finite experimental video prediction")
        x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
        y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        if roi_poly is not None and cv2.pointPolygonTest(
                roi_poly, ((x1 + x2) / 2, (y1 + y2) / 2), False) < 0:
            continue
        detections.append((x1, y1, x2, y2, score))
    return detections


def _detect_uav_trees(
    bgr: np.ndarray,
    bgr_gw: np.ndarray,
    roi_poly=None,
    imgsz: int = 640,
    conf: float = 0.35,
    allow_sahi: bool = False,
):
    """
    Détection multi-échelle UAV unifiée Kaggle V3 (OTD + Meknès + vidéo) :
    - Orthophotos >= 1800 px (avec allow_sahi) : tuiles natives 1440x1440 (stride 1080) -> imgsz=640 + NMS globale
    - Images standard (< 1800 px) et frames vidéo : passe globale imgsz=640 (conf=0.35)
    - Filtrage texture/ExG anti-sol nu + découpage strict ROI
    """
    H, W = bgr.shape[:2]
    if not allow_sahi and imgsz <= 416 and get_drone_model is _DEFAULT_GET_DRONE_MODEL:
        drone_model = load_drone_video_detector()
    else:
        drone_model = get_drone_model()
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray_full)) <= 3.5:
        return []

    def _starts(length: int, size: int, stride: int) -> list[int]:
        if length <= size:
            return [0]
        return sorted(set(range(0, length - size + 1, stride)) | {length - size})

    raw_proposals = []
    use_tiled_1440 = bool(allow_sahi and max(H, W) >= 1800)
    effective_conf = max(conf, 0.45) if use_tiled_1440 else conf

    if drone_model is not None:
        if use_tiled_1440:
            from torchvision.ops import nms

            tile_sz, stride = 1440, 1080
            windows = [(x, y) for y in _starts(H, tile_sz, stride) for x in _starts(W, tile_sz, stride)]
            tiled_boxes = []
            for x, y in windows:
                sub = np.ascontiguousarray(bgr[y:min(H, y + tile_sz), x:min(W, x + tile_sz)])
                with torch.no_grad():
                    preds = drone_model.predict(
                        sub, imgsz=imgsz, conf=0.25, iou=0.50, max_det=3000, verbose=False
                    )
                if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
                    for (bx1, by1, bx2, by2), sc in zip(
                        preds[0].boxes.xyxy.tolist(), preds[0].boxes.conf.tolist()
                    ):
                        tiled_boxes.append([float(bx1 + x), float(by1 + y), float(bx2 + x), float(by2 + y), float(sc)])
            if tiled_boxes:
                tensor = torch.tensor(tiled_boxes, dtype=torch.float32)
                keep_idx = nms(tensor[:, :4], tensor[:, 4], 0.50)
                for row in tensor[keep_idx].tolist():
                    if row[4] >= effective_conf:
                        raw_proposals.append((row[0], row[1], row[2], row[3], row[4], "DRONE"))
        else:
            with torch.no_grad():
                res_global = drone_model.predict(
                    bgr, imgsz=imgsz, conf=effective_conf, iou=0.50, max_det=3000, batch=1, verbose=False
                )
            if res_global and res_global[0].boxes is not None:
                for box in res_global[0].boxes:
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    raw_proposals.append((x1, y1, x2, y2, float(box.conf[0]), "DRONE"))

    filtered_props = []
    ordered = sorted(raw_proposals, key=lambda item: -item[4])
    for (x1, y1, x2, y2, det_c, _) in ordered:
        x1, x2 = max(0.0, min(float(W), x1)), max(0.0, min(float(W), x2))
        y1, y2 = max(0.0, min(float(H), y1)), max(0.0, min(float(H), y2))
        bw, bh = x2 - x1, y2 - y1
        if bw < 8.0 or bh < 8.0 or bw > W * 0.85 or bh > H * 0.85:
            continue
        aspect = bw / max(1.0, bh)
        if aspect < 0.12 or aspect > 8.5:
            continue
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if roi_poly is not None and cv2.pointPolygonTest(roi_poly, (cx, cy), True) < -1.0:
            continue

        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(W, int(x2)), min(H, int(y2))
        p_gray = gray_full[iy1:iy2, ix1:ix2]
        if p_gray.size == 0 or float(np.std(p_gray)) < 5.0:
            continue

        p_gw_slice = bgr_gw[iy1:iy2, ix1:ix2].astype(np.float32)
        p_exg_gw = 2.0 * p_gw_slice[:, :, 1] - p_gw_slice[:, :, 2] - p_gw_slice[:, :, 0]
        if float(np.percentile(p_exg_gw, 80)) < -12.0 and det_c < 0.45:
            continue

        dup = False
        for (kx1, ky1, kx2, ky2, _) in filtered_props:
            inter_x1, inter_y1 = max(x1, kx1), max(y1, ky1)
            inter_x2, inter_y2 = min(x2, kx2), min(y2, ky2)
            iw, ih = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
            inter = iw * ih
            if inter > 0:
                area_a = bw * bh
                area_b = (kx2 - kx1) * (ky2 - ky1)
                iou = inter / max(1.0, area_a + area_b - inter)
                iomin = inter / max(1.0, min(area_a, area_b))
                if iou > 0.48 or iomin > 0.85:
                    dup = True
                    break
        if not dup:
            filtered_props.append((x1, y1, x2, y2, det_c))

    return filtered_props


IMAGE_DETECTORS = ("standard", "experimental_v2", "kaggle_otd", "kaggle_olive_v1")


def analyze_drone_image(
    image_b64: str,
    roi_points: list | None = None,
    gsd_m_px: float = 0.075,
    detector: str = "standard",
) -> dict:
    """
    Détection réelle sur image drone / orthophoto (plein cadre ou polygone ROI) :
    - Inférence selon `detector` : modèles Kaggle (`kaggle_otd`, `experimental_v2`,
      `kaggle_olive_v1`) ou `standard` (passe globale 640px + SAHI 416x416)
    - Filtrage anti-sol nu Gray-World (ExG/GCC + texture)
    - Classification sanitaire YOLO11s-cls + quantification d'incertitude double
    - Numérotation séquentielle #1..#N
    """
    if detector not in IMAGE_DETECTORS:
        raise ValueError("Unknown image detector")
    t0 = time.time()
    bgr = _decode_base64_image(image_b64)
    H, W = bgr.shape[:2]
    bgr_gw = _gray_world(bgr)
    roi_poly = _build_roi_poly_px(roi_points, W, H)

    if detector == "experimental_v2":
        filtered_props = _detect_image_v2(bgr, roi_poly)
    elif detector == "kaggle_otd":
        filtered_props = _detect_image_kaggle_otd(bgr, roi_poly)
    elif detector == "kaggle_olive_v1":
        filtered_props = _detect_image_kaggle_olive_v1(bgr, roi_poly)
    else:
        filtered_props = _detect_uav_trees(
            bgr, bgr_gw, roi_poly=roi_poly, imgsz=640, conf=0.30, allow_sahi=True
        )

    row_band = max(18.0, H * 0.05)
    filtered_props.sort(key=lambda b: (int(((b[1] + b[3]) / 2.0) // row_band), (b[0] + b[2]) / 2.0))

    boxes_only = [(b[0], b[1], b[2], b[3]) for b in filtered_props]
    health_evals = _classify_crops_hybrid(bgr, bgr_gw, boxes_only) if filtered_props else []

    trees_out = []
    for idx, ((x1, y1, x2, y2, det_conf), h_info) in enumerate(zip(filtered_props, health_evals), start=1):
        health, h_conf, raw_margin, raw_top1, p_sain, p_stress, p_suspect, sub_exg, z_exg = h_info
        bw_px = x2 - x1
        bh_px = y2 - y1
        cx_px = (x1 + x2) / 2.0
        cy_px = (y1 + y2) / 2.0

        diam_m = round(max(1.8, min(12.5, ((bw_px + bh_px) / 2.0) * gsd_m_px)), 1)
        crown_area = round(math.pi * ((diam_m / 2.0) ** 2), 1)
        age_cat = "JEUNE" if diam_m < 3.5 else ("ADULTE" if diam_m <= 7.0 else "CENTENAIRE")
        age_years = max(3, int(round(diam_m * 3.4))) if diam_m < 6.5 else int(round(22 + (diam_m - 6.0) * 9.5))

        is_uncertain = False
        uncertainty_type = "NONE"
        uncertainty_reason = ""
        if det_conf < 0.34:
            is_uncertain = True
            uncertainty_type = "ARBRE_INCERTAIN"
            uncertainty_reason = f"Confiance de détection drone modérée ({int(round(det_conf * 100))}%) — arbuste ou jeune plant à confirmer."
        elif raw_margin < 0.22 or raw_top1 < 0.60:
            is_uncertain = True
            uncertainty_type = "SANTE_INCERTAINE"
            uncertainty_reason = f"Signature spectrale intermédiaire (marge {int(round(raw_margin * 100))}%) entre deux états sanitaires."
        elif (-0.55 <= z_exg <= -0.20) and abs(p_sain - p_stress) < 0.20:
            is_uncertain = True
            uncertainty_type = "SANTE_INCERTAINE"
            uncertainty_reason = "Indice foliaire Z-ExG limite entre arbre sain et début de stress hydrique."

        diag_txt, act_txt = _health_texts(health)
        comb_conf = det_conf

        trees_out.append({
            "id": idx,
            "x": round(x1 / W, 5),
            "y": round(y1 / H, 5),
            "w": round(bw_px / W, 5),
            "h": round(bh_px / H, 5),
            "cx": round(cx_px / W, 5),
            "cy": round(cy_px / H, 5),
            "bw": int(round(bw_px)),
            "bh": int(round(bh_px)),
            "diam": diam_m,
            "crownDiameterMeters": diam_m,
            "crownAreaM2": crown_area,
            "health": health,
            "healthStatus": health,
            "healthBasis": "PROXY_EXG_GCC",
            "healthWarning": HEALTH_WARNING,
            "color": _health_color(health),
            "conf": comb_conf,
            "confidence": comb_conf,
            "treeConfidence": round(det_conf, 2),
            "healthConfidence": round(h_conf, 2),
            "isUncertain": is_uncertain,
            "uncertaintyType": uncertainty_type,
            "uncertaintyReason": uncertainty_reason,
            "ageCategory": age_cat,
            "age": f"{age_years} ans ({age_cat.capitalize()})",
            "estimatedAgeYears": age_years,
            "diagnostic": diag_txt,
            "action": act_txt,
        })

    elapsed_ms = int(round((time.time() - t0) * 1000))
    total = len(trees_out)
    sains = sum(1 for t in trees_out if t["health"] == "SAIN")
    stress = sum(1 for t in trees_out if t["health"] == "STRESS")
    suspects = sum(1 for t in trees_out if t["health"] == "SUSPECT")
    uncertain = sum(1 for t in trees_out if t["isUncertain"])
    mean_conf = round(sum(t["conf"] for t in trees_out) / max(1, total), 3) if total > 0 else 0.0
    mean_diam = round(sum(t["diam"] for t in trees_out) / max(1, total), 1) if total > 0 else 0.0

    return {
        "totalTrees": total,
        "healthyCount": sains,
        "stressCount": stress,
        "suspectCount": suspects,
        "uncertainCount": uncertain,
        "meanConfidence": mean_conf,
        "meanCrownDiameterMeters": mean_diam,
        "inferenceTimeMs": elapsed_ms,
        "imageWidth": W,
        "imageHeight": H,
        "healthWarning": HEALTH_WARNING,
        "trees": trees_out,
    }


class _VideoTrackerSession:
    def __init__(self):
        self.lock = threading.Lock()
        self.last_used = time.time()
        self.frame_idx = 0
        self.next_tid = 1
        self.prev_gray = None
        self.prev_non_sky = None
        self.active_tracks: dict[int, dict] = {}
        self.seen_roi_ids: dict[int, int] = {}
        self.health_records: dict[int, dict] = {}
        self.detector = None
        self.roi_sig = None

    def clear_state(self):
        self.frame_idx = 0
        self.next_tid = 1
        self.prev_gray = None
        self.prev_non_sky = None
        self.active_tracks.clear()
        self.seen_roi_ids.clear()
        self.health_records.clear()
        self.detector = None
        self.roi_sig = None
        self.last_used = time.time()


class DroneVideoTrackerManager:
    """
    Suivi multi-objets temps réel sur vidéo drone ou flux caméra en mouvement :
    - Prédiction YOLO11s-Drone multi-échelle sans blocage par seuil new_track_thresh
    - Compensation affine du mouvement caméra par flux optique pyramidal Lucas-Kanade + RANSAC
    - Association optimale IoU + distance pour résister au sous-échantillonnage CPU (~1.5 FPS)
    - Identifiants persistants sans double comptage inter-frames (cumulativeUniqueTrees)
    - Lissage temporel EMA des probabilités sanitaires YOLO11s-cls + incertitude
    """

    def __init__(self):
        self._map_lock = threading.Lock()
        self._sessions: dict[str, _VideoTrackerSession] = {}

    def _get_session(self, session_id: str) -> _VideoTrackerSession:
        sid = str(session_id or "default")[:64]
        now = time.time()
        with self._map_lock:
            expired = [k for k, v in self._sessions.items() if now - v.last_used > 600]
            for k in expired:
                del self._sessions[k]
            if sid not in self._sessions:
                if len(self._sessions) >= 8:
                    oldest_k = min(self._sessions.keys(), key=lambda k: self._sessions[k].last_used)
                    del self._sessions[oldest_k]
                self._sessions[sid] = _VideoTrackerSession()
            sess = self._sessions[sid]
            sess.last_used = now
            return sess

    def reset_session(self, session_id: str) -> dict:
        sid = str(session_id or "default")[:64]
        sess = self._get_session(sid)
        with sess.lock:
            sess.clear_state()
        return {"status": "RESET_OK", "sessionId": sid}

    def track_frame(
        self,
        session_id: str,
        image_b64: str,
        roi_points: list | None = None,
        gsd_m_px: float = 0.08,
        reset: bool = False,
        detector: str = "standard",
    ) -> dict:
        if detector not in ("standard", "experimental_v2"):
            raise ValueError("Unknown video detector")
        t0 = time.time()
        raw_bgr = _decode_base64_image(image_b64)
        orig_h, orig_w = raw_bgr.shape[:2]

        max_dim = max(orig_h, orig_w)
        if max_dim > 480:
            scale = 480.0 / max_dim
            proc_w = max(64, int(round(orig_w * scale)))
            proc_h = max(64, int(round(orig_h * scale)))
            bgr = cv2.resize(raw_bgr, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        else:
            bgr = raw_bgr
            proc_h, proc_w = orig_h, orig_w

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        roi_poly = _build_roi_poly_px(roi_points, proc_w, proc_h)
        roi_sig = tuple(tuple(pt.tolist()) for pt in roi_poly) if roi_poly is not None else None

        sess = self._get_session(session_id)
        with sess.lock:
            if reset or (sess.detector is not None and sess.detector != detector):
                sess.clear_state()
            roi_changed = sess.roi_sig != roi_sig
            sess.detector = detector
            sess.roi_sig = roi_sig
            sess.frame_idx += 1
            f_idx = sess.frame_idx
            sess.last_used = time.time()

            # Estimation affine globale du mouvement caméra (masquant ciel / surimpressions bleues sur la frame précédente)
            m_aff = None
            inliers_count = 0
            non_sky_mask = (~((bgr[:, :, 0] > 175) & (bgr[:, :, 0].astype(np.int16) - bgr[:, :, 1].astype(np.int16) > 15))).astype(np.uint8) * 255
            if float(np.mean(non_sky_mask > 0)) < 0.15:
                non_sky_mask = None
            if sess.prev_gray is not None and sess.prev_gray.shape == gray.shape and sess.active_tracks:
                prev_mask = sess.prev_non_sky if (sess.prev_non_sky is not None and sess.prev_non_sky.shape == sess.prev_gray.shape) else None
                pts0 = cv2.goodFeaturesToTrack(
                    sess.prev_gray, maxCorners=120, qualityLevel=0.015, minDistance=12, mask=prev_mask
                )
                if pts0 is not None and len(pts0) >= 8:
                    pts1, st, _ = cv2.calcOpticalFlowPyrLK(
                        sess.prev_gray, gray, pts0, None, winSize=(21, 21), maxLevel=3
                    )
                    if pts1 is not None and st is not None:
                        good0 = pts0[st.ravel() == 1]
                        good1 = pts1[st.ravel() == 1]
                        if len(good0) >= 6:
                            m_aff, inliers = cv2.estimateAffinePartial2D(
                                good0, good1, method=cv2.RANSAC, ransacReprojThreshold=5.0
                            )
                            if inliers is not None:
                                inliers_count = int(np.sum(inliers))

            # Prédire les positions (et l'échelle zoom) compensées des pistes actives (jusqu'à 12 itérations sans vue)
            warped_tracks = {}
            scale_aff = 1.0
            if m_aff is not None:
                scale_aff = max(0.75, min(1.35, math.hypot(float(m_aff[0, 0]), float(m_aff[1, 0]))))
            for tid, tr in list(sess.active_tracks.items()):
                if f_idx - tr["last_step"] > 12:
                    del sess.active_tracks[tid]
                    continue
                x1, y1, x2, y2 = tr["box"]
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                bw, bh = (x2 - x1) * scale_aff, (y2 - y1) * scale_aff
                if m_aff is not None:
                    nx = float(m_aff[0, 0] * cx + m_aff[0, 1] * cy + m_aff[0, 2])
                    ny = float(m_aff[1, 0] * cx + m_aff[1, 1] * cy + m_aff[1, 2])
                else:
                    nx, ny = cx, cy
                tr["box"] = (nx - bw / 2.0, ny - bh / 2.0, nx + bw / 2.0, ny + bh / 2.0)
                warped_tracks[tid] = (tr["box"], nx, ny, bw, bh)

            use_flow_only = (
                detector == "standard"
                and not reset
                and not roi_changed
                and len(warped_tracks) >= 2
                and m_aff is not None
                and inliers_count >= 10
                and (f_idx % 4) != 1
            )

            active_items = []
            bgr_gw = None
            if use_flow_only:
                for tid, ((wx1, wy1, wx2, wy2), wcx, wcy, _, _) in warped_tracks.items():
                    if wcx < 0 or wcx >= proc_w or wcy < 0 or wcy >= proc_h:
                        continue
                    if roi_poly is not None and cv2.pointPolygonTest(roi_poly, (wcx, wcy), False) < 0:
                        continue
                    cx1, cy1 = max(0.0, min(float(proc_w), wx1)), max(0.0, min(float(proc_h), wy1))
                    cx2, cy2 = max(0.0, min(float(proc_w), wx2)), max(0.0, min(float(proc_h), wy2))
                    if cx2 - cx1 < 6.0 or cy2 - cy1 < 6.0:
                        continue
                    # Ignore tracks that drifted into black letterbox borders
                    if float(gray[int(wcy), int(wcx)]) < 14.0:
                        continue
                    crop_gray = gray[int(cy1):int(cy2), int(cx1):int(cx2)]
                    if crop_gray.size == 0 or float(crop_gray.mean()) < 14.0:
                        continue
                    tr = sess.active_tracks[tid]
                    tr["box"] = (cx1, cy1, cx2, cy2)
                    tr["hits"] += 1
                    tr["last_step"] = f_idx
                    det_c = float(tr.get("conf", 0.55))
                    if tid not in sess.seen_roi_ids and (det_c >= 0.24 or tr["hits"] >= 2):
                        sess.seen_roi_ids[tid] = len(sess.seen_roi_ids) + 1
                    disp_id = sess.seen_roi_ids.get(tid, len(sess.seen_roi_ids) + tid)
                    is_confirmed = tid in sess.seen_roi_ids
                    active_items.append((tid, disp_id, cx1, cy1, cx2, cy2, det_c, is_confirmed))
            else:
                bgr_gw = _gray_world(bgr)
                if detector == "experimental_v2":
                    dets = _detect_video_v2(bgr, roi_poly)
                else:
                    dets = _detect_uav_trees(
                        bgr, bgr_gw, roi_poly=roi_poly, imgsz=416, conf=0.35, allow_sahi=False
                    )

                # Association gloutonne IoU + distance compensée par flux optique
                pairs = []
                for di, (dx1, dy1, dx2, dy2, det_c) in enumerate(dets):
                    dcx, dcy = (dx1 + dx2) / 2.0, (dy1 + dy2) / 2.0
                    dbw, dbh = dx2 - dx1, dy2 - dy1
                    d_area = max(1.0, dbw * dbh)
                    for tid, ((wx1, wy1, wx2, wy2), wcx, wcy, wbw, wbh) in warped_tracks.items():
                        dist = math.hypot(dcx - wcx, dcy - wcy)
                        ix1, iy1 = max(dx1, wx1), max(dy1, wy1)
                        ix2, iy2 = min(dx2, wx2), min(dy2, wy2)
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        iou = inter / max(1.0, d_area + max(1.0, wbw * wbh) - inter)
                        max_rad = max(28.0, 0.90 * max(dbw, dbh, wbw, wbh))
                        if iou >= 0.10 or dist <= max_rad:
                            pairs.append((dist - 45.0 * iou, di, tid))

                pairs.sort(key=lambda item: item[0])
                matched_d, matched_t = set(), set()

                for _, di, tid in pairs:
                    if di in matched_d or tid in matched_t:
                        continue
                    matched_d.add(di)
                    matched_t.add(tid)
                    dx1, dy1, dx2, dy2, det_c = dets[di]
                    tr = sess.active_tracks[tid]
                    tr["box"] = (dx1, dy1, dx2, dy2)
                    tr["conf"] = float(det_c)
                    tr["hits"] += 1
                    tr["last_step"] = f_idx
                    if tid not in sess.seen_roi_ids and (det_c >= 0.24 or tr["hits"] >= 2):
                        sess.seen_roi_ids[tid] = len(sess.seen_roi_ids) + 1
                    disp_id = sess.seen_roi_ids.get(tid, len(sess.seen_roi_ids) + tid)
                    is_confirmed = tid in sess.seen_roi_ids
                    active_items.append((tid, disp_id, dx1, dy1, dx2, dy2, float(det_c), is_confirmed))

                for di, (dx1, dy1, dx2, dy2, det_c) in enumerate(dets):
                    if di in matched_d:
                        continue
                    tid = sess.next_tid
                    sess.next_tid += 1
                    sess.active_tracks[tid] = {
                        "box": (dx1, dy1, dx2, dy2), "conf": float(det_c), "hits": 1, "last_step": f_idx
                    }
                    if det_c >= 0.24:
                        sess.seen_roi_ids[tid] = len(sess.seen_roi_ids) + 1
                    disp_id = sess.seen_roi_ids.get(tid, len(sess.seen_roi_ids) + tid)
                    is_confirmed = tid in sess.seen_roi_ids
                    active_items.append((tid, disp_id, dx1, dy1, dx2, dy2, float(det_c), is_confirmed))

            sess.prev_gray = gray
            sess.prev_non_sky = non_sky_mask

            to_eval_indices = []
            to_eval_boxes = []
            for idx_item, (tid_int, _, x1, y1, x2, y2, _, _) in enumerate(active_items):
                rec = sess.health_records.get(tid_int)
                if rec is None or (not use_flow_only and (f_idx - rec["last_frame"]) >= 15):
                    to_eval_indices.append(idx_item)
                    to_eval_boxes.append((x1, y1, x2, y2))

            if to_eval_boxes:
                if bgr_gw is None:
                    bgr_gw = _gray_world(bgr)
                eval_out = _classify_crops_hybrid(bgr, bgr_gw, to_eval_boxes)
                for idx_item, h_info in zip(to_eval_indices, eval_out):
                    tid_int, _, x1, y1, x2, y2, det_c, _ = active_items[idx_item]
                    _, _, _, _, p_sain, p_stress, p_suspect, _, z_exg = h_info
                    prev = sess.health_records.get(tid_int)
                    if prev is not None:
                        ema_sain = 0.65 * prev["p_sain"] + 0.35 * p_sain
                        ema_stress = 0.65 * prev["p_stress"] + 0.35 * p_stress
                        ema_suspect = 0.65 * prev["p_suspect"] + 0.35 * p_suspect
                    else:
                        ema_sain, ema_stress, ema_suspect = p_sain, p_stress, p_suspect

                    if z_exg >= -0.45 and ema_sain >= ema_stress * 0.85:
                        final_h = "SAIN"
                        final_hc = max(0.76, min(0.97, ema_sain + 0.15))
                    elif ema_sain >= ema_stress and ema_sain >= ema_suspect:
                        final_h, final_hc = "SAIN", ema_sain
                    elif ema_stress >= ema_sain and ema_stress >= ema_suspect:
                        final_h, final_hc = "STRESS", ema_stress
                    else:
                        final_h, final_hc = "SUSPECT", ema_suspect

                    sp = sorted([ema_sain, ema_stress, ema_suspect], reverse=True)
                    margin_ema = sp[0] - sp[1]
                    is_unc = False
                    unc_type = "NONE"
                    unc_reason = ""
                    if det_c < 0.32:
                        is_unc = True
                        unc_type = "ARBRE_INCERTAIN"
                        unc_reason = f"Confiance de suivi drone modérée ({int(round(det_c * 100))}%) en mouvement."
                    elif margin_ema < 0.20 or sp[0] < 0.58:
                        is_unc = True
                        unc_type = "SANTE_INCERTAINE"
                        unc_reason = "Signature spectrale intermédiaire sous mouvement caméra."

                    sess.health_records[tid_int] = {
                        "last_frame": f_idx,
                        "p_sain": ema_sain,
                        "p_stress": ema_stress,
                        "p_suspect": ema_suspect,
                        "health": final_h,
                        "health_conf": round(float(final_hc), 2),
                        "is_uncertain": is_unc,
                        "uncertainty_type": unc_type,
                        "uncertainty_reason": unc_reason,
                    }

            tracks_payload = []
            for (tid_int, disp_id, x1, y1, x2, y2, det_c, is_conf) in sorted(active_items, key=lambda t: t[1]):
                rec = sess.health_records.get(
                    tid_int,
                    {
                        "health": "SAIN",
                        "health_conf": 0.88,
                        "is_uncertain": det_c < 0.32,
                        "uncertainty_type": "ARBRE_INCERTAIN" if det_c < 0.32 else "NONE",
                        "uncertainty_reason": "Validation en cours sur les prochaines frames." if det_c < 0.32 else "",
                    },
                )
                bw, bh = x2 - x1, y2 - y1
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                diam_m = round(max(2.0, min(11.5, ((bw + bh) / 2.0) * (orig_w / proc_w) * gsd_m_px)), 1)
                health = rec["health"]
                diag_txt, act_txt = _health_texts(health)
                comb_c = det_c

                tracks_payload.append({
                    "id": disp_id,
                    "displayId": disp_id,
                    "trackId": tid_int,
                    "confirmed": is_conf,
                    "x": round(x1 / proc_w, 5),
                    "y": round(y1 / proc_h, 5),
                    "w": round(bw / proc_w, 5),
                    "h": round(bh / proc_h, 5),
                    "cx": round(cx / proc_w, 5),
                    "cy": round(cy / proc_h, 5),
                    "diam": diam_m,
                    "crownDiameterMeters": diam_m,
                    "health": health,
                    "healthStatus": health,
                    "healthBasis": "PROXY_EXG_GCC",
                    "healthWarning": HEALTH_WARNING,
                    "color": _health_color(health),
                    "conf": comb_c,
                    "confidence": comb_c,
                    "treeConfidence": round(det_c, 2),
                    "healthConfidence": rec["health_conf"],
                    "isUncertain": rec["is_uncertain"],
                    "uncertaintyType": rec["uncertainty_type"],
                    "uncertaintyReason": rec["uncertainty_reason"],
                    "diagnostic": diag_txt,
                    "action": act_txt,
                })

            cum_total = len(sess.seen_roi_ids)
            cum_sain = sum(1 for tid in sess.seen_roi_ids if sess.health_records.get(tid, {}).get("health", "SAIN") == "SAIN")
            cum_stress = sum(1 for tid in sess.seen_roi_ids if sess.health_records.get(tid, {}).get("health") == "STRESS")
            cum_suspect = sum(1 for tid in sess.seen_roi_ids if sess.health_records.get(tid, {}).get("health") == "SUSPECT")
            cum_uncertain = sum(1 for tid in sess.seen_roi_ids if sess.health_records.get(tid, {}).get("is_uncertain", False))

        elapsed_ms = int(round((time.time() - t0) * 1000))
        fps_est = round(1000.0 / max(1.0, float(elapsed_ms)), 1)

        in_sain = sum(1 for t in tracks_payload if t["health"] == "SAIN")
        in_stress = sum(1 for t in tracks_payload if t["health"] == "STRESS")
        in_suspect = sum(1 for t in tracks_payload if t["health"] == "SUSPECT")
        in_uncertain = sum(1 for t in tracks_payload if t["isUncertain"])
        mean_conf = round(sum(t["conf"] for t in tracks_payload) / max(1, len(tracks_payload)), 3) if tracks_payload else 0.0

        return {
            "sessionId": str(session_id or "default"),
            "frameIndex": f_idx,
            "inFrameCount": len(tracks_payload),
            "inFrameHealthy": in_sain,
            "inFrameStress": in_stress,
            "inFrameSuspect": in_suspect,
            "inFrameUncertain": in_uncertain,
            "cumulativeUniqueTrees": cum_total,
            "cumulativeHealthy": cum_sain,
            "cumulativeStress": cum_stress,
            "cumulativeSuspect": cum_suspect,
            "cumulativeUncertain": cum_uncertain,
            "meanConfidence": mean_conf,
            "inferenceTimeMs": elapsed_ms,
            "fps": fps_est,
            "fpsBasis": "inverse_frame_processing_time_not_video_throughput",
            "tracker": "RANSAC-OpticalFlow + IoU",
            "tracks": tracks_payload,
        }


VIDEO_TRACKER_MANAGER = DroneVideoTrackerManager()
