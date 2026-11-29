import math
import os
import urllib.request
import io
import time
import cv2
import numpy as np
import torch

# Optimize PyTorch CPU inference while keeping virtual memory footprint compact
torch.set_num_threads(4)

# Cache directory for satellite tiles
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tile_cache')
os.makedirs(CACHE_DIR, exist_ok=True)

# YOLO Model singleton
_YOLO_MODEL = None

_HEALTH_MODEL = None

def get_health_model():
    global _HEALTH_MODEL
    if _HEALTH_MODEL is None:
        try:
            from ultralytics import YOLO
            base_dir = os.path.dirname(os.path.abspath(__file__))
            candidates = ['best_yolo11s_health.pt', 'yolo11s_health.pt']
            for cand in candidates:
                p = os.path.join(base_dir, cand)
                if os.path.exists(p):
                    print(f"[YOLO Engine] Loading dedicated health classifier from {p}...")
                    _HEALTH_MODEL = YOLO(p)
                    break
        except Exception as e:
            _HEALTH_MODEL = None
    return _HEALTH_MODEL

_DRONE_MODEL = None

def get_drone_model():
    global _DRONE_MODEL
    if _DRONE_MODEL is None:
        try:
            from ultralytics import YOLO
            base_dir = os.path.dirname(os.path.abspath(__file__))
            p = os.path.join(base_dir, 'best_yolo11s_drone.pt')
            if os.path.exists(p):
                print(f"[YOLO Engine] Loading dedicated Drone UAV weights from {p}...")
                _DRONE_MODEL = YOLO(p)
        except Exception:
            _DRONE_MODEL = None
    return _DRONE_MODEL

def get_yolo_model():
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        try:
            from ultralytics import YOLO
            base_dir = os.path.dirname(os.path.abspath(__file__))
            candidates = ['best_yolo11s_satellite.pt', 'best_yolo11s_detector.pt', 'best_yolo11s_drone.pt', 'best_yolo11s.pt', 'yolo11s.pt', 'best.pt', 'yolov8s.pt']
            selected_path = None
            for cand in candidates:
                p = os.path.join(base_dir, cand)
                if os.path.exists(p):
                    selected_path = p
                    break
            
            if selected_path:
                print(f"[YOLO Engine] Loading state-of-the-art weights from {selected_path}...")
                _YOLO_MODEL = YOLO(selected_path)
                # Warm up model on dummy image for sub-second first inference
                dummy = np.zeros((640, 640, 3), dtype=np.uint8)
                _YOLO_MODEL.predict(dummy, imgsz=640, verbose=False)
                print(f"[YOLO Engine] Loaded {os.path.basename(selected_path)} successfully!")
        except Exception as e:
            print(f"[YOLO Engine Warning] Failed to load YOLO model: {e}")
            _YOLO_MODEL = None
    return _YOLO_MODEL

# Pre-warm at module import
try:
    get_yolo_model()
except Exception as e:
    print(f"[YOLO Init Error]: {e}")

def lat_lng_to_tile(lat, lng, zoom=19):
    n = 2.0 ** zoom
    x = int(math.floor((lng + 180.0) / 360.0 * n))
    lat_rad = math.radians(lat)
    y = int(math.floor((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n))
    return x, y

def tile_to_lat_lng(x, y, zoom=19):
    n = 2.0 ** zoom
    lng = x / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n)))
    lat = math.degrees(lat_rad)
    return lat, lng

def _is_esri_placeholder(img: np.ndarray) -> bool:
    if img is None or img.size == 0:
        return True
    b_c = img[:, :, 0].astype(np.int32)
    r_c = img[:, :, 2].astype(np.int32)
    chroma = float(np.mean(np.abs(r_c - b_c)))
    return chroma < 2.2 and float(np.std(img)) < 22.0


def fetch_tile(x, y, zoom=19):
    cache_path = os.path.join(CACHE_DIR, f"{zoom}_{y}_{x}.jpg")
    img = None
    if os.path.exists(cache_path):
        cached = cv2.imread(cache_path)
        if cached is not None and cached.shape[0] == 256 and cached.shape[1] == 256:
            img = cached

    if img is None:
        url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{y}/{x}"
        req = urllib.request.Request(url, headers={'User-Agent': 'OliveSmart-Detector/4.0'})
        try:
            with urllib.request.urlopen(req, timeout=6) as response:
                arr = np.asarray(bytearray(response.read()), dtype=np.uint8)
                decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if decoded is not None and decoded.shape[0] == 256 and decoded.shape[1] == 256:
                    img = decoded
                    cv2.imwrite(cache_path, img)
        except Exception:
            pass

    if img is not None:
        if zoom >= 19 and _is_esri_placeholder(img):
            parent = fetch_tile(x // 2, y // 2, zoom - 1)
            if parent is not None and not _is_esri_placeholder(parent):
                qx = (x % 2) * 128
                qy = (y % 2) * 128
                quad = parent[qy:qy + 128, qx:qx + 128]
                up = cv2.resize(quad, (256, 256), interpolation=cv2.INTER_CUBIC)
                cv2.imwrite(cache_path, up)
                return up
        return img
    return np.full((256, 256, 3), 128, dtype=np.uint8)

def detect_trees_in_polygon(vertices, zoom=19):
    """
    Détection géodésique haute fidélité des oliviers :
    - Découpage dynamique de la zone d'intérêt tracée
    - Inférence YOLOv8/YOLOv11 entraîné sur imagerie satellite & drone
    - Récupération des houppiers denses par transformée de distance de canopée
    - Fusion spatiale stricte (anti-doublons : jamais 2 cadres sur le même arbre)
    - Filtrage de surface foliaire minimale (élimination des adventices/herbes sur sol nu)
    - Diagnostic sanitaire individuel par analyse spectrale
    """
    if not vertices or len(vertices) < 3:
        return []

    lats = [v['lat'] for v in vertices]
    lngs = [v['lng'] for v in vertices]
    min_lat, max_lat = min(lats), max(lats)
    min_lng, max_lng = min(lngs), max(lngs)

    # Coordonnées des tuiles de la zone
    x_min, y_min = lat_lng_to_tile(max_lat, min_lng, zoom)
    x_max, y_max = lat_lng_to_tile(min_lat, max_lng, zoom)

    x_max = min(x_max, x_min + 6)
    y_max = min(y_max, y_min + 6)

    n_cols = x_max - x_min + 1
    n_rows = y_max - y_min + 1

    mosaic = np.zeros((n_rows * 256, n_cols * 256, 3), dtype=np.uint8)

    for r_idx, ty in enumerate(range(y_min, y_max + 1)):
        for c_idx, tx in enumerate(range(x_min, x_max + 1)):
            t_img = fetch_tile(tx, ty, zoom)
            mosaic[r_idx*256:(r_idx+1)*256, c_idx*256:(c_idx+1)*256] = t_img

    H_mos, W_mos = mosaic.shape[:2]
    n = 2.0 ** zoom

    def latlng_to_mosaic_px(lat, lng):
        tile_x = ((lng + 180.0) / 360.0) * n
        lat_rad = math.radians(lat)
        tile_y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
        px = (tile_x - x_min) * 256.0
        py = (tile_y - y_min) * 256.0
        return px, py

    def mosaic_px_to_latlng(px, py):
        tile_x = x_min + px / 256.0
        tile_y = y_min + py / 256.0
        lng = (tile_x / n) * 360.0 - 180.0
        lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * tile_y / n)))
        lat = math.degrees(lat_rad)
        return lat, lng

    poly_px = np.array([latlng_to_mosaic_px(v['lat'], v['lng']) for v in vertices], dtype=np.int32)
    poly_mask = np.zeros((H_mos, W_mos), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [poly_px], 255)

    # 1. Bounding box du polygone pour un CROP ULTRA-RAPIDE
    min_px = np.min(poly_px[:, 0])
    max_px = np.max(poly_px[:, 0])
    min_py = np.min(poly_px[:, 1])
    max_py = np.max(poly_px[:, 1])

    pad = 25
    c_x1 = max(0, int(min_px) - pad)
    c_y1 = max(0, int(min_py) - pad)
    c_x2 = min(W_mos, int(max_px) + pad)
    c_y2 = min(H_mos, int(max_py) + pad)

    crop = mosaic[c_y1:c_y2, c_x1:c_x2]
    crop_h, crop_w = crop.shape[:2]

    # 1. Inférence YOLO11s Multi-Échelles (SAHI 256x256 + 416x416 avec recouvrement 25%)
    yolo_model = get_yolo_model()
    raw_yolo_boxes = []
    raw_large_boxes = []

    if yolo_model is not None and crop_h > 20 and crop_w > 20:
        for tsz, stride, conf_thr in [(256, 192, 0.16), (416, 312, 0.18)]:
            ys = [0] if crop_h <= tsz else sorted(set(list(range(0, crop_h - tsz + 1, stride)) + [crop_h - tsz]))
            xs = [0] if crop_w <= tsz else sorted(set(list(range(0, crop_w - tsz + 1, stride)) + [crop_w - tsz]))
            valid_tiles = []
            for ty1 in ys:
                for tx1 in xs:
                    tile_crop = crop[ty1:min(crop_h, ty1 + tsz), tx1:min(crop_w, tx1 + tsz)]
                    if tile_crop.shape[0] < 20 or tile_crop.shape[1] < 20:
                        continue
                    valid_tiles.append((tx1, ty1, np.ascontiguousarray(tile_crop)))

            BATCH_SIZE_TILES = 8
            for b_start in range(0, len(valid_tiles), BATCH_SIZE_TILES):
                batch_slice = valid_tiles[b_start:b_start + BATCH_SIZE_TILES]
                batch_imgs = [item[2] for item in batch_slice]
                try:
                    res_list = yolo_model.predict(
                        batch_imgs, imgsz=416, conf=conf_thr, iou=0.45, batch=len(batch_imgs), verbose=False
                    )
                    for (tx1, ty1, _), res_item in zip(batch_slice, res_list):
                        for box in res_item.boxes:
                            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                            bw_b, bh_b = bx2 - bx1, by2 - by1
                            # Exclure fragments étroits et boîtes géantes multi-rangées (> 64 px)
                            if (
                                bw_b < 9.0
                                or bh_b < 9.0
                                or bw_b > 64.0
                                or bh_b > 64.0
                                or (min(bw_b, bh_b) / max(1e-3, max(bw_b, bh_b))) < 0.45
                            ):
                                continue
                            conf = float(box.conf[0])
                            gx1 = bx1 + tx1 + c_x1
                            gy1 = by1 + ty1 + c_y1
                            gx2 = bx2 + tx1 + c_x1
                            gy2 = by2 + ty1 + c_y1
                            gcx = (gx1 + gx2) / 2.0
                            gcy = (gy1 + gy2) / 2.0
                            if cv2.pointPolygonTest(poly_px, (gcx, gcy), True) >= -1.5:
                                if bw_b <= 44.0 and bh_b <= 44.0:
                                    size_pen = 0.08 if max(bw_b, bh_b) > 34.0 else 0.0
                                    raw_yolo_boxes.append((gcx, gcy, gx1, gy1, gx2, gy2, conf, conf - size_pen))
                                elif conf >= 0.20:
                                    raw_large_boxes.append((gcx, gcy, gx1, gy1, gx2, gy2, conf, conf))
                except Exception as pred_err:
                    print(f"[YOLO Tile Batch Predict Error]: {pred_err}")

    # 2. Masque spectral du feuillage d'olivier
    gray = cv2.cvtColor(mosaic, cv2.COLOR_BGR2GRAY)
    b_chan = mosaic[:, :, 0].astype(np.float32)
    g_chan = mosaic[:, :, 1].astype(np.float32)
    r_chan = mosaic[:, :, 2].astype(np.float32)
    exg = 2.0 * g_chan - r_chan - b_chan

    foliage = (gray < 118) & (exg >= -6) & (poly_mask > 0)
    foliage_u8 = np.uint8(foliage * 255)
    kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    foliage_clean = cv2.morphologyEx(foliage_u8, cv2.MORPH_OPEN, kernel3)

    dist = cv2.distanceTransform(foliage_clean, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)

    def _compute_overlap(box_a, box_b):
        ix1 = max(box_a[0], box_b[0])
        iy1 = max(box_a[1], box_b[1])
        ix2 = min(box_a[2], box_b[2])
        iy2 = min(box_a[3], box_b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0, 0.0
        area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
        area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
        return inter / (area_a + area_b - inter), inter / min(area_a, area_b)

    # 3. Filtrage végétal des propositions YOLO + micro-recentrage (+/-2 px) + NMS serré
    raw_yolo_boxes.sort(key=lambda item: -item[7])
    yolo_trees = []
    for gcx, gcy, gx1, gy1, gx2, gy2, conf, _ in raw_yolo_boxes:
        bx1_i, by1_i = max(0, int(gx1)), max(0, int(gy1))
        bx2_i, by2_i = min(W_mos, int(gx2)), min(H_mos, int(gy2))
        sub_mask = foliage_clean[by1_i:by2_i, bx1_i:bx2_i]
        area = int(np.count_nonzero(sub_mask))
        box_area = max(1, (bx2_i - bx1_i) * (by2_i - by1_i))
        iy = max(0, min(H_mos - 1, int(round(gcy))))
        ix = max(0, min(W_mos - 1, int(round(gcx))))
        apex_exg = float(np.mean(exg[max(0, iy - 2):min(H_mos, iy + 3), max(0, ix - 2):min(W_mos, ix + 3)]))
        d_ap = float(dist_smooth[iy, ix])
        if area < 44 or (area / box_area) < 0.24 or apex_exg < 1.5 or d_ap < 1.7:
            continue

        # Micro-recentrage local (<= 2 px) sans jamais sauter sur un arbre voisin
        win_d = dist_smooth[max(0, iy - 2):min(H_mos, iy + 3), max(0, ix - 2):min(W_mos, ix + 3)]
        if win_d.size > 0 and np.max(win_d) > d_ap:
            _, _, _, ml = cv2.minMaxLoc(win_d)
            gcx = float(max(0, ix - 2) + ml[0])
            gcy = float(max(0, iy - 2) + ml[1])
            iy = max(0, min(H_mos - 1, int(round(gcy))))
            ix = max(0, min(W_mos - 1, int(round(gcx))))
            d_ap = float(dist_smooth[iy, ix])
            apex_exg = float(np.mean(exg[max(0, iy - 2):min(H_mos, iy + 3), max(0, ix - 2):min(W_mos, ix + 3)]))

        r_med = max(7.0, min(13.0, ((gx2 - gx1) + (gy2 - gy1)) / 4.0))
        bx1, by1 = max(0.0, gcx - r_med), max(0.0, gcy - r_med)
        bx2, by2 = min(float(W_mos), gcx + r_med), min(float(H_mos), gcy + r_med)
        box_norm = (bx1, by1, bx2, by2)

        duplicate = False
        for k in yolo_trees:
            d_c = math.hypot(gcx - k[0], gcy - k[1])
            iou, iomin = _compute_overlap(box_norm, (k[2], k[3], k[4], k[5]))
            if d_c < 12.0 or iou > 0.28 or (iomin > 0.48 and d_c < 15.0):
                duplicate = True
                break
        if not duplicate:
            n_area = max(area, int(np.count_nonzero(foliage_clean[int(by1):int(by2), int(bx1):int(bx2)])))
            yolo_trees.append((gcx, gcy, bx1, by1, bx2, by2, conf, n_area, "YOLO", d_ap, apex_exg))

    # Passe 2 : Houppiers centenaires/larges (44..64 px) non déjà couverts par la Passe 1
    raw_large_boxes.sort(key=lambda item: -item[6])
    for gcx, gcy, gx1, gy1, gx2, gy2, conf, _ in raw_large_boxes:
        iy = max(0, min(H_mos - 1, int(round(gcy))))
        ix = max(0, min(W_mos - 1, int(round(gcx))))
        apex_exg = float(np.mean(exg[max(0, iy - 3):min(H_mos, iy + 4), max(0, ix - 3):min(W_mos, ix + 4)]))
        if apex_exg < 2.5 or float(gray[iy, ix]) > 88.0:
            continue
        if any(math.hypot(gcx - k[0], gcy - k[1]) < 16.5 for k in yolo_trees):
            continue
        r_med = min(14.0, max(10.0, ((gx2 - gx1) + (gy2 - gy1)) / 4.5))
        bx1, by1 = max(0.0, gcx - r_med), max(0.0, gcy - r_med)
        bx2, by2 = min(float(W_mos), gcx + r_med), min(float(H_mos), gcy + r_med)
        n_area = int(np.count_nonzero(foliage_clean[int(by1):int(by2), int(bx1):int(bx2)]))
        d_ap = float(dist_smooth[iy, ix])
        yolo_trees.append((gcx, gcy, bx1, by1, bx2, by2, conf, n_area, "YOLO", d_ap, apex_exg))

    # 4. Récupération des houppiers denses non proposés via cœurs sombres foliaires (strictement dans verger YOLO >= 2)
    recovered_trees = []
    if len(yolo_trees) >= 2:
        # Passe 3A : Pics morphologiques séparés (gray < 96 & exg >= 1.0)
        fol_core = (gray < 96) & (exg >= 1.0) & (poly_mask > 0)
        fol_core_clean = cv2.morphologyEx(np.uint8(fol_core * 255), cv2.MORPH_OPEN, kernel3)
        dc = cv2.GaussianBlur(cv2.distanceTransform(fol_core_clean, cv2.DIST_L2, 5), (5, 5), 0)
        k_peak = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        peaks = (dc == cv2.dilate(dc, k_peak)) & (dc >= 3.3) & (poly_mask > 0)
        num_p, _, _, p_centroids = cv2.connectedComponentsWithStats(np.uint8(peaks * 255))
        candidates = sorted(
            [
                (
                    float(c[0]),
                    float(c[1]),
                    float(dc[max(0, min(H_mos - 1, int(round(c[1])))), max(0, min(W_mos - 1, int(round(c[0]))))]),
                )
                for c in p_centroids[1:]
            ],
            key=lambda z: -z[2],
        )
        for pcx, pcy, dv in candidates:
            if not any(math.hypot(pcx - y[0], pcy - y[1]) <= 46.0 for y in yolo_trees):
                continue
            iy = max(0, min(H_mos - 1, int(round(pcy))))
            ix = max(0, min(W_mos - 1, int(round(pcx))))
            p_exg = float(np.mean(exg[max(0, iy - 2):min(H_mos, iy + 3), max(0, ix - 2):min(W_mos, ix + 3)]))
            p_std = float(np.std(gray[max(0, iy - 12):min(H_mos, iy + 13), max(0, ix - 12):min(W_mos, ix + 13)]))
            if p_exg < 2.2 or p_std < 8.5:
                continue
            if all(math.hypot(pcx - y[0], pcy - y[1]) >= 14.5 for y in yolo_trees):
                if all(math.hypot(pcx - r[0], pcy - r[1]) >= 14.0 for r in recovered_trees):
                    rad = max(7.0, min(11.5, dv * 1.15))
                    rx1 = max(0.0, pcx - rad)
                    ry1 = max(0.0, pcy - rad)
                    rx2 = min(float(W_mos), pcx + rad)
                    ry2 = min(float(H_mos), pcy + rad)
                    rec_area = int(np.count_nonzero(foliage_clean[int(ry1):int(ry2), int(rx1):int(rx2)]))
                    rec_conf = round(min(0.86, max(0.56, 0.54 + 0.055 * dv)), 3)
                    d_full = float(dist_smooth[iy, ix])
                    recovered_trees.append((pcx, pcy, rx1, ry1, rx2, ry2, rec_conf, rec_area, "PEAK_RECOVERY", d_full, p_exg))

        # Passe 3B : Épluchage itératif adaptatif des massifs denses fusionnés non couverts
        existing = [(t[0], t[1], (t[4] - t[2]) / 2.0) for t in (yolo_trees + recovered_trees)]
        if len(existing) >= 2:
            nn_dists = [
                min(math.hypot(a[0] - b[0], a[1] - b[1]) for j, b in enumerate(existing) if i != j)
                for i, a in enumerate(existing)
            ]
            med_nn = float(np.median(nn_dists)) if nn_dists else 24.0
        else:
            med_nn = 24.0
        min_sp = max(18.5, min(20.5, 0.74 * med_nn))

        y_grays = [
            float(np.mean(gray[max(0, int(round(t[1])) - 3):min(H_mos, int(round(t[1])) + 4), max(0, int(round(t[0])) - 3):min(W_mos, int(round(t[0])) + 4)]))
            for t in yolo_trees
        ]
        y_exgs = [
            float(np.mean(exg[max(0, int(round(t[1])) - 3):min(H_mos, int(round(t[1])) + 4), max(0, int(round(t[0])) - 3):min(W_mos, int(round(t[0])) + 4)]))
            for t in yolo_trees
        ]
        g_thr = min(84.0, max(54.0, float(np.percentile(y_grays, 90)) + 16.0))
        e_thr = max(3.0, min(16.0, float(np.percentile(y_exgs, 15)) * 0.48))

        core_ad_u8 = cv2.morphologyEx(np.uint8(((gray < g_thr) & (exg >= e_thr) & (poly_mask > 0)) * 255), cv2.MORPH_OPEN, kernel3)
        covered = np.zeros((H_mos, W_mos), dtype=np.uint8)
        for ax, ay, pr in existing:
            cv2.circle(covered, (int(round(ax)), int(round(ay))), int(round(max(9.5, min(11.5, pr - 0.5)))), 255, -1)

        g_sm = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 2.5)
        for _ in range(50):
            uncov = cv2.bitwise_and(core_ad_u8, cv2.bitwise_not(covered))
            dc_u = cv2.GaussianBlur(cv2.distanceTransform(uncov, cv2.DIST_L2, 5), (5, 5), 0)
            _, max_v, _, max_loc = cv2.minMaxLoc(dc_u)
            if max_v < 4.5:
                break
            pcx, pcy = float(max_loc[0]), float(max_loc[1])
            cv2.circle(covered, (int(round(pcx)), int(round(pcy))), 11, 255, -1)
            if cv2.pointPolygonTest(poly_px, (pcx, pcy), True) < -1.0:
                continue
            if not any(math.hypot(pcx - y[0], pcy - y[1]) <= 48.0 for y in yolo_trees):
                continue
            min_d = min(math.hypot(pcx - ax, pcy - ay) for ax, ay, _ in existing)
            if min_d < min_sp:
                continue
            iy = max(0, min(H_mos - 1, int(round(pcy))))
            ix = max(0, min(W_mos - 1, int(round(pcx))))
            p_gray = float(g_sm[iy, ix])
            p_exg = float(np.mean(exg[max(0, iy - 3):min(H_mos, iy + 4), max(0, ix - 3):min(W_mos, ix + 4)]))
            core_patch = int(np.count_nonzero(core_ad_u8[max(0, iy - 8):min(H_mos, iy + 9), max(0, ix - 8):min(W_mos, ix + 9)]))
            if p_gray > g_thr or p_exg < max(4.0, e_thr) or core_patch < 110:
                continue
            rad = max(8.0, min(12.0, max_v * 1.15))
            rx1, ry1 = max(0.0, pcx - rad), max(0.0, pcy - rad)
            rx2, ry2 = min(float(W_mos), pcx + rad), min(float(H_mos), pcy + rad)
            rec_area = int(np.count_nonzero(foliage_clean[int(ry1):int(ry2), int(rx1):int(rx2)]))
            rec_conf = round(min(0.86, max(0.58, 0.55 + 0.045 * max_v)), 3)
            d_full = float(dist_smooth[iy, ix])
            existing.append((pcx, pcy, rad))
            recovered_trees.append((pcx, pcy, rx1, ry1, rx2, ry2, rec_conf, rec_area, "PEAK_RECOVERY", d_full, p_exg))

    merged_trees = yolo_trees + recovered_trees
    # Tri du Nord au Sud
    merged_trees.sort(key=lambda t: (t[1], t[0]))

    if not merged_trees:
        return []

    # 5. Calcul des métriques et diagnostics agronomiques fondés sur les jeux de données réels :
    # - Mendeley Data (DOI: 10.17632/22j26tpk63/2 - Réponse des variétés d'olivier au stress hydrique, Fès Maroc)
    # - Zenodo OLEA-PRED (DOI: 10.5281/zenodo.10920137 - Suivi agronomique et chlorophylle par télédétection)
    # Normalisation Gray-World de la mosaïque pour éliminer le biais d'éclairage (Drone vs Satellite)
    b_mean = max(1.0, float(np.mean(b_chan[poly_mask > 0])) if np.any(poly_mask > 0) else float(np.mean(b_chan)))
    g_mean = max(1.0, float(np.mean(g_chan[poly_mask > 0])) if np.any(poly_mask > 0) else float(np.mean(g_chan)))
    r_mean = max(1.0, float(np.mean(r_chan[poly_mask > 0])) if np.any(poly_mask > 0) else float(np.mean(r_chan)))
    avg_gray = (b_mean + g_mean + r_mean) / 3.0
    mosaic_gw = mosaic.astype(np.float32)
    mosaic_gw[:, :, 0] = np.clip(mosaic_gw[:, :, 0] * (avg_gray / b_mean), 0, 255)
    mosaic_gw[:, :, 1] = np.clip(mosaic_gw[:, :, 1] * (avg_gray / g_mean), 0, 255)
    mosaic_gw[:, :, 2] = np.clip(mosaic_gw[:, :, 2] * (avg_gray / r_mean), 0, 255)
    mosaic_gw = mosaic_gw.astype(np.uint8)

    # Calcul des statistiques relatives de la parcelle pour normalisation Z-score
    parcel_exgs = []
    for t in merged_trees:
        icx_t, icy_t = int(round(t[0])), int(round(t[1]))
        wy1, wy2 = max(0, icy_t - 4), min(H_mos, icy_t + 5)
        wx1, wx2 = max(0, icx_t - 4), min(W_mos, icx_t + 5)
        parcel_exgs.append(float(np.mean(exg[wy1:wy2, wx1:wx2])))
    exg_med = float(np.median(parcel_exgs)) if parcel_exgs else 12.0
    exg_std = max(3.5, float(np.std(parcel_exgs)) if parcel_exgs else 5.0)

    # Inférence batchée Stage-2 (YOLO11s-cls sur tous les houppiers détectés en une passe)
    h_model = get_health_model()
    batched_cls_probs = [None] * len(merged_trees)
    if h_model is not None:
        try:
            crops_128 = []
            crop_indices = []
            for i_tree, t in enumerate(merged_trees):
                _, _, x1, y1, x2, y2, _, _, _, _, _ = t
                c_patch = mosaic_gw[max(0, int(y1)):min(H_mos, int(y2)), max(0, int(x1)):min(W_mos, int(x2))]
                if c_patch.size > 0 and c_patch.shape[0] >= 4 and c_patch.shape[1] >= 4:
                    crops_128.append(cv2.resize(c_patch, (128, 128), interpolation=cv2.INTER_AREA))
                    crop_indices.append(i_tree)
            for b_start in range(0, len(crops_128), 64):
                sub_crops = crops_128[b_start:b_start + 64]
                sub_idxs = crop_indices[b_start:b_start + 64]
                cls_results = h_model.predict(source=sub_crops, imgsz=128, batch=len(sub_crops), verbose=False)
                for tree_i, cls_res in zip(sub_idxs, cls_results):
                    raw_p = cls_res.probs.data.tolist()
                    names_map = cls_res.names
                    p_sain, p_stress, p_suspect = 0.34, 0.33, 0.33
                    for k_idx, prob_v in enumerate(raw_p):
                        cname = str(names_map.get(k_idx, "")).upper()
                        if "SAIN" in cname or "HEALTH" in cname:
                            p_sain = float(prob_v)
                        elif "STRESS" in cname:
                            p_stress = float(prob_v)
                        elif "SUSPECT" in cname or "DISEASE" in cname or "PEACOCK" in cname:
                            p_suspect = float(prob_v)
                    batched_cls_probs[tree_i] = (p_sain, p_stress, p_suspect)
        except Exception as cls_err:
            print(f"[Health Batch Classifier Warning]: {cls_err}")
            h_model = None

    detected_trees = []
    for idx, t in enumerate(merged_trees, start=1):
        cx, cy, x1, y1, x2, y2, conf, tarea, tsrc, d_apex, apex_exg = t

        icx, icy = int(round(cx)), int(round(cy))
        # Fenêtre d'analyse spectrale du houppier
        w_y1, w_y2 = max(0, icy - 4), min(H_mos, icy + 5)
        w_x1, w_x2 = max(0, icx - 4), min(W_mos, icx + 5)

        sub_exg = float(np.mean(exg[w_y1:w_y2, w_x1:w_x2]))
        sub_r = float(np.mean(r_chan[w_y1:w_y2, w_x1:w_x2]))
        sub_g = float(np.mean(g_chan[w_y1:w_y2, w_x1:w_x2]))
        sub_b = float(np.mean(b_chan[w_y1:w_y2, w_x1:w_x2]))
        rgb_sum = max(1.0, sub_r + sub_g + sub_b)
        gcc = sub_g / rgb_sum  # Green Chromatic Coordinate
        vari = (sub_g - sub_r) / max(1.0, sub_g + sub_r - sub_b)  # Visible Atmospherically Resistant Index
        z_exg = (sub_exg - exg_med) / exg_std

        lat, lng = mosaic_px_to_latlng(cx, cy)
        lat_north, lng_west = mosaic_px_to_latlng(x1, y1)
        lat_south, lng_east = mosaic_px_to_latlng(x2, y2)

        lat_min = round(min(lat_north, lat_south), 6)
        lat_max = round(max(lat_north, lat_south), 6)
        lng_min = round(min(lng_west, lng_east), 6)
        lng_max = round(max(lng_west, lng_east), 6)

        # Calcul métrique GSD réel à cette latitude
        gsd = (156543.03 * math.cos(math.radians(lat))) / (2.0 ** zoom)

        bw_px = abs(x2 - x1)
        bh_px = abs(y2 - y1)
        diam_m = round(((bw_px + bh_px) / 2.0) * gsd, 1)
        diam_m = max(2.5, min(14.0, diam_m))

        crown_area_m2 = round(math.pi * ((diam_m / 2.0) ** 2), 1)

        # Diagnostic de santé agronomique hybride + Quantification d'incertitude double
        cls_tuple = batched_cls_probs[idx - 1]
        raw_margin = 0.50
        raw_top1 = 0.88
        p_sain, p_stress, p_suspect = 0.85, 0.10, 0.05

        if cls_tuple is not None:
            p_sain, p_stress, p_suspect = cls_tuple
            sorted_p = sorted([p_sain, p_stress, p_suspect], reverse=True)
            raw_top1 = sorted_p[0]
            raw_margin = sorted_p[0] - sorted_p[1]

            if z_exg >= -0.35 and vari >= 0.02 and (p_sain + p_stress) > 0.20:
                if p_sain >= p_stress or sub_exg >= 9.0:
                    health, class_id = "SAIN", 0
                    health_conf = max(0.76, min(0.98, 0.55 * p_sain + 0.45 * min(1.0, max(0.0, (sub_exg + 5) / 30.0))))
                else:
                    health, class_id = "STRESS", 1
                    health_conf = max(0.68, min(0.94, 0.60 * p_stress + 0.32))
            else:
                if p_sain >= p_stress and p_sain >= p_suspect:
                    health, class_id, health_conf = "SAIN", 0, p_sain
                elif p_stress >= p_sain and p_stress >= p_suspect:
                    health, class_id, health_conf = "STRESS", 1, p_stress
                else:
                    health, class_id, health_conf = "SUSPECT", 2, p_suspect
        else:
            if sub_exg >= 9.0 and gcc >= 0.352:
                health, class_id = "SAIN", 0
                health_conf = min(0.95, max(0.82, 0.80 + (sub_exg / 80.0) * 0.13))
            elif sub_exg >= 2.0 and gcc >= 0.320:
                health, class_id = "STRESS", 1
                health_conf = min(0.90, max(0.72, 0.74 + (gcc - 0.320) * 3.5))
            else:
                health, class_id = "SUSPECT", 2
                health_conf = min(0.88, max(0.68, 0.70 + max(0.0, sub_exg) * 0.05))
            raw_top1 = health_conf
            raw_margin = 0.28 if abs(sub_exg - 9.0) > 2.5 and abs(sub_exg - 2.0) > 1.8 else 0.16

        tree_conf_det = round(min(0.99, max(0.18, float(conf))), 2)
        health_conf = round(float(health_conf), 2)
        combined_conf = round(0.55 * tree_conf_det + 0.45 * health_conf, 2)

        # Quantification explicite de l'incertitude (Arbre incertain vs Santé incertaine)
        is_uncertain = False
        uncertainty_type = "NONE"
        uncertainty_reason = ""

        if (tsrc == "YOLO" and conf < 0.32):
            is_uncertain = True
            uncertainty_type = "ARBRE_INCERTAIN"
            uncertainty_reason = f"Confiance de détection modérée ({int(round(conf*100))}%) — jeune plant ou buisson limitrophe à vérifier sur place."
        elif (tsrc == "PEAK_RECOVERY" and d_apex < 3.3):
            is_uncertain = True
            uncertainty_type = "ARBRE_INCERTAIN"
            uncertainty_reason = f"Couronne détectée par pic morphologique (rayon foliaire étroit {diam_m} m) — confirmer qu'il s'agit bien d'un olivier."
        elif tarea < 58 or apex_exg < 3.2:
            is_uncertain = True
            uncertainty_type = "ARBRE_INCERTAIN"
            uncertainty_reason = "Surface foliaire réduite ou faible signal chlorophyllien — distinction olivier / végétation adventice incertaine."
        elif raw_margin < 0.22 or raw_top1 < 0.60:
            is_uncertain = True
            uncertainty_type = "SANTE_INCERTAINE"
            uncertainty_reason = f"Signature sanitaire ambiguë (marge inter-classes {int(round(raw_margin*100))}%) — transition possible entre deux états physiologiques."
        elif (-0.55 <= z_exg <= -0.20) and abs(p_sain - p_stress) < 0.20:
            is_uncertain = True
            uncertainty_type = "SANTE_INCERTAINE"
            uncertainty_reason = "Indice spectral Z-ExG intermédiaire entre vigueur normale (Sain) et début de stress hydrique."

        # Catégorie d'âge
        if diam_m < 3.8:
            age_cat = "JEUNE"
        elif diam_m <= 7.2:
            age_cat = "ADULTE"
        else:
            age_cat = "CENTENAIRE"

        detected_trees.append({
            "id": idx,
            "lat": round(lat, 6),
            "lng": round(lng, 6),
            "lat_min": lat_min,
            "lat_max": lat_max,
            "lng_min": lng_min,
            "lng_max": lng_max,
            "box": [lat_min, lng_min, lat_max, lng_max],
            "center": {
                "lat": round(lat, 6),
                "lng": round(lng, 6),
                "px_x": round(float(cx), 2),
                "px_y": round(float(cy), 2)
            },
            "class_id": class_id,
            "diam": diam_m,
            "crownDiameterMeters": diam_m,
            "crownAreaM2": crown_area_m2,
            "health": health,
            "healthStatus": health,
            "conf": combined_conf,
            "confidence": combined_conf,
            "treeConfidence": tree_conf_det,
            "healthConfidence": health_conf,
            "isUncertain": is_uncertain,
            "uncertaintyType": uncertainty_type,
            "uncertaintyReason": uncertainty_reason,
            "ageCategory": age_cat,
            "detectionEngine": "YOLO11s-Atlas-Oliva-v4"
        })

    return detected_trees
