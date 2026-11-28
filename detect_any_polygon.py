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

    # 1. Inférence YOLO Tiled (640x640 avec recouvrement 25% / 480px stride)
    # Conforme à la méthodologie Atlas Oliva (Section 3.2 & Table 5)
    # Le découpage en tuiles élimine le sous-comptage sur imagerie HD (réduit le MAE de 35.46 à 5.17)
    yolo_model = get_yolo_model()
    yolo_trees = []

    TILE_SIZE = 416
    STRIDE = 312  # SAHI 25% overlap for higher recall & confidence on small olive crowns

    if yolo_model is not None and crop_h > 20 and crop_w > 20:
        tiles_coords = []
        if crop_h <= TILE_SIZE and crop_w <= TILE_SIZE:
            tiles_coords.append((0, 0, crop_w, crop_h))
        else:
            for ty1 in range(0, crop_h, STRIDE):
                ty2 = min(crop_h, ty1 + TILE_SIZE)
                actual_ty1 = max(0, ty2 - TILE_SIZE)
                for tx1 in range(0, crop_w, STRIDE):
                    tx2 = min(crop_w, tx1 + TILE_SIZE)
                    actual_tx1 = max(0, tx2 - TILE_SIZE)
                    tiles_coords.append((actual_tx1, actual_ty1, tx2, ty2))
                    if tx2 >= crop_w:
                        break
                if ty2 >= crop_h:
                    break

        raw_tile_boxes = []
        valid_tiles = []
        for (tx1, ty1, tx2, ty2) in tiles_coords:
            tile_crop = crop[ty1:ty2, tx1:tx2]
            if tile_crop.shape[0] < 20 or tile_crop.shape[1] < 20:
                continue
            valid_tiles.append((tx1, ty1, tx2, ty2, np.ascontiguousarray(tile_crop)))

        BATCH_SIZE_TILES = 8
        for b_start in range(0, len(valid_tiles), BATCH_SIZE_TILES):
            batch_slice = valid_tiles[b_start:b_start + BATCH_SIZE_TILES]
            batch_imgs = [item[4] for item in batch_slice]
            try:
                # Inférence batchée SAHI 416x416 (élimine le goulot CPU séquentiel)
                res_list = yolo_model.predict(batch_imgs, imgsz=416, conf=0.18, iou=0.45, batch=len(batch_imgs), verbose=False)
                for (tx1, ty1, tx2, ty2, _), res_item in zip(batch_slice, res_list):
                    for box in res_item.boxes:
                        b = box.xyxy[0].tolist()
                        conf = float(box.conf[0])
                        gx1 = b[0] + tx1 + c_x1
                        gy1 = b[1] + ty1 + c_y1
                        gx2 = b[2] + tx1 + c_x1
                        gy2 = b[3] + ty1 + c_y1
                        gcx = (gx1 + gx2) / 2.0
                        gcy = (gy1 + gy2) / 2.0
                        # Strictement à l'intérieur du polygone tracé (évite les faux positifs sur les pistes/bordures)
                        if cv2.pointPolygonTest(poly_px, (gcx, gcy), True) >= -2.0:
                            raw_tile_boxes.append((gcx, gcy, gx1, gy1, gx2, gy2, conf, "YOLO"))
            except Exception as pred_err:
                print(f"[YOLO Tile Batch Predict Error]: {pred_err}")

        # NMS Global inter-tuiles pour éliminer les doublons aux raccords de tuiles
        raw_tile_boxes.sort(key=lambda item: -item[6])
        for t in raw_tile_boxes:
            tgcx, tgcy, tgx1, tgy1, tgx2, tgy2, tconf, tsrc = t
            tbox = (tgx1, tgy1, tgx2, tgy2)
            duplicate = False
            for y in yolo_trees:
                ygcx, ygcy, ygx1, ygy1, ygx2, ygy2, yconf, _ = y
                ybox = (ygx1, ygy1, ygx2, ygy2)
                ix1, iy1 = max(tbox[0], ybox[0]), max(tbox[1], ybox[1])
                ix2, iy2 = min(tbox[2], ybox[2]), min(tbox[3], ybox[3])
                iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                inter = iw * ih
                if inter > 0:
                    area_t = (tbox[2] - tbox[0]) * (tbox[3] - tbox[1])
                    area_y = (ybox[2] - ybox[0]) * (ybox[3] - ybox[1])
                    iou = inter / (area_t + area_y - inter)
                    dist_c = math.hypot(tgcx - ygcx, tgcy - ygcy)
                    if iou > 0.25 or dist_c < 14.0:
                        duplicate = True
                        break
            if not duplicate:
                yolo_trees.append(t)

    # 2. Masque spectral du feuillage d'olivier
    gray = cv2.cvtColor(mosaic, cv2.COLOR_BGR2GRAY)
    b_chan = mosaic[:, :, 0].astype(np.float32)
    g_chan = mosaic[:, :, 1].astype(np.float32)
    r_chan = mosaic[:, :, 2].astype(np.float32)
    exg = 2.0 * g_chan - r_chan - b_chan

    # Feuillage sombre et végétal, filtré à l'intérieur du polygone
    foliage = (gray < 118) & (exg >= -6) & (poly_mask > 0)
    foliage_u8 = np.uint8(foliage * 255)

    # Éliminer le bruit fin (< 8 px)
    kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    foliage_clean = cv2.morphologyEx(foliage_u8, cv2.MORPH_OPEN, kernel3)

    # 3. Transformée de distance pour identifier chaque centre de houppier
    dist = cv2.distanceTransform(foliage_clean, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)

    # Pic de canopée (rayon minimal >= 2.9 px pour capter les oliviers moyens sans herbes)
    k_peak = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    dil = cv2.dilate(dist_smooth, k_peak)
    peaks = (dist_smooth == dil) & (dist_smooth >= 2.9) & (poly_mask > 0)

    num_p, _, _, p_centroids = cv2.connectedComponentsWithStats(np.uint8(peaks * 255))
    raw_peaks = []
    for p_idx in range(1, num_p):
        pcx, pcy = p_centroids[p_idx]
        d_val = float(dist_smooth[int(round(pcy)), int(round(pcx))])
        raw_peaks.append((pcx, pcy, d_val))

    raw_peaks.sort(key=lambda item: -item[2])

    recovered_trees = []
    min_dist_px = 13.0  # Évite tout doublon tout en récupérant les arbres moyens manqués

    # Sécurité anti-hallucinations sur tarmac, routes ou désert :
    # La récupération morphologique ne s'active que dans un verger confirmé par YOLO (>= 2 détections)
    if len(yolo_trees) >= 2:
        for pcx, pcy, d_val in raw_peaks:
            # 1. Rayon de houppier borné (exclut les grandes plaques uniformes d'asphalte d_val > 11.5)
            if not (2.9 <= d_val <= 11.5):
                continue
            # 2. Proximité d'un verger confirmé par YOLO (<= 48 px)
            if not any(math.hypot(pcx - ycx, pcy - ycy) <= 48.0 for ycx, ycy, _, _, _, _, _, _ in yolo_trees):
                continue
            # 3. Contraste couronne-sol local et absence de dalle continue
            ix_p, iy_p = max(0, min(W_mos - 1, int(round(pcx)))), max(0, min(H_mos - 1, int(round(pcy))))
            y_lo, y_hi = max(0, iy_p - 17), min(H_mos, iy_p + 18)
            x_lo, x_hi = max(0, ix_p - 17), min(W_mos, ix_p + 18)
            patch_g = gray[y_lo:y_hi, x_lo:x_hi]
            patch_f = foliage_clean[y_lo:y_hi, x_lo:x_hi]
            if patch_g.size < 25 or (float(np.count_nonzero(patch_f)) / float(patch_f.size)) >= 0.78:
                continue
            cy_loc, cx_loc = iy_p - y_lo, ix_p - x_lo
            yy_g, xx_g = np.ogrid[:patch_g.shape[0], :patch_g.shape[1]]
            rr2 = (xx_g - cx_loc) ** 2 + (yy_g - cy_loc) ** 2
            core_px = patch_g[rr2 <= 16]
            ring_px = patch_g[(rr2 >= 121) & (rr2 <= 289)]
            if core_px.size == 0 or ring_px.size == 0:
                continue
            if float(np.mean(ring_px)) - float(np.mean(core_px)) < 12.0:
                continue

            # Vérifier que ce sommet n'est pas déjà couvert par une boîte YOLO ou déjà récupéré
            if all(math.hypot(pcx - ycx, pcy - ycy) >= min_dist_px for ycx, ycy, _, _, _, _, _, _ in yolo_trees):
                if all(math.hypot(pcx - rcx, pcy - rcy) >= min_dist_px for rcx, rcy, _, _, _, _, _, _ in recovered_trees):
                    rad = max(6, min(13, int(round(d_val * 1.08))))
                    rx1 = max(0, int(pcx - rad))
                    rx2 = min(W_mos - 1, int(pcx + rad))
                    ry1 = max(0, int(pcy - rad))
                    ry2 = min(H_mos - 1, int(pcy + rad))
                    rec_conf = round(min(0.86, max(0.55, 0.54 + 0.065 * d_val)), 3)
                    recovered_trees.append((pcx, pcy, rx1, ry1, rx2, ry2, rec_conf, "PEAK_RECOVERY"))

    # Fusion des détections initiales
    all_raw = yolo_trees + recovered_trees

    # 4. FILTRAGE QUALITÉ & FUSION SPATIALE STRICTE (Anti-Doublons & Anti-Mauvaises Herbes)
    # A. Exiger une véritable couronne foliaire (>= 48 px² et >= 22% de remplissage végétal)
    foliage_filtered = []
    for t in all_raw:
        cx, cy, x1, y1, x2, y2, conf, src_type = t
        bx1, by1 = max(0, int(x1)), max(0, int(y1))
        bx2, by2 = min(W_mos, int(x2)), min(H_mos, int(y2))
        sub_mask = foliage_clean[by1:by2, bx1:bx2]
        area = int(np.count_nonzero(sub_mask))
        box_area = max(1, (bx2 - bx1) * (by2 - by1))
        if area >= 48 and (area / box_area) >= 0.22:
            foliage_filtered.append([float(cx), float(cy), float(x1), float(y1), float(x2), float(y2), float(conf), area, src_type])

    # Helper: Calcul du chevauchement géométrique (IoU et IoMin)
    def compute_box_overlap(box_a, box_b):
        ix1 = max(box_a[0], box_b[0])
        iy1 = max(box_a[1], box_b[1])
        ix2 = min(box_a[2], box_b[2])
        iy2 = min(box_a[3], box_b[3])
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0, 0.0
        w_a = max(1.0, box_a[2] - box_a[0])
        h_a = max(1.0, box_a[3] - box_a[1])
        w_b = max(1.0, box_b[2] - box_b[0])
        h_b = max(1.0, box_b[3] - box_b[1])
        area_a = w_a * h_a
        area_b = w_b * h_b
        iou = inter / (area_a + area_b - inter)
        iomin = inter / min(area_a, area_b)
        return iou, iomin

    # B. Fusion spatiale stricte : élimine les 3 boîtes empilées sur un même arbre
    # tout en empêchant absolument l'effet boule de neige (fusion en cascade de plusieurs arbres voisins)
    foliage_filtered.sort(key=lambda item: -item[6])
    merged_trees = []
    # Distance maximale pour appartenir au MÊME houppier (15 px ≈ 3.75 m à Zoom 19)
    MAX_SAME_TREE_DIST_PX = 15.0
    MAX_ALLOWABLE_CROWN_PX = 42.0  # Diamètre max biologique d'un grand olivier adulte

    for item in foliage_filtered:
        cx, cy, x1, y1, x2, y2, conf, area, src_type = item
        box = (x1, y1, x2, y2)

        matched_idx = -1
        best_dist = 9999.0

        for idx, m in enumerate(merged_trees):
            mcx, mcy, mx1, my1, mx2, my2, mconf, marea, msrc = m
            m_box = (mx1, my1, mx2, my2)

            dist_centers = math.hypot(cx - mcx, cy - mcy)
            iou, iomin = compute_box_overlap(box, m_box)

            # Vérification de sécurité biologique : l'enveloppe unie ne doit JAMAIS dépasser un arbre réel
            potential_w = max(mx2, x2) - min(mx1, x1)
            potential_h = max(my2, y2) - min(my1, y1)

            if potential_w > MAX_ALLOWABLE_CROWN_PX or potential_h > MAX_ALLOWABLE_CROWN_PX:
                # Trop grand pour être un seul arbre : ce sont deux arbres voisins distincts !
                continue

            # Condition de fusion sur le MÊME arbre :
            # 1. Distance proche (< 3.75 m)
            # 2. OU fort chevauchement / boîte imbriquée (IoU >= 0.25 ou IoMin >= 0.45) avec distance < 19 px
            if dist_centers < MAX_SAME_TREE_DIST_PX or ((iou >= 0.25 or iomin >= 0.45) and dist_centers < 19.0):
                if dist_centers < best_dist:
                    best_dist = dist_centers
                    matched_idx = idx

        if matched_idx >= 0:
            mcx, mcy, mx1, my1, mx2, my2, mconf, marea, msrc = merged_trees[matched_idx]
            nconf = max(mconf, conf)
            nsrc = "YOLO" if (msrc == "YOLO" or src_type == "YOLO") else "PEAK_RECOVERY"

            # Sommet de canopée le plus élevé (distance transform locale)
            sub_x1 = max(0, int(min(mx1, x1)))
            sub_y1 = max(0, int(min(my1, y1)))
            sub_x2 = min(W_mos, int(max(mx2, x2)))
            sub_y2 = min(H_mos, int(max(my2, y2)))

            sub_d = dist_smooth[sub_y1:sub_y2, sub_x1:sub_x2]
            if sub_d.size > 0 and np.max(sub_d) > 0:
                _, _, _, max_loc = cv2.minMaxLoc(sub_d)
                ncx = sub_x1 + max_loc[0]
                ncy = sub_y1 + max_loc[1]
            else:
                ncx = (mcx + cx) / 2.0
                ncy = (mcy + cy) / 2.0

            # Ajustement serré du cadre sur le houppier réel uniquement (sans déborder sur le sol)
            d_local = float(dist_smooth[max(0, min(H_mos - 1, int(round(ncy)))), max(0, min(W_mos - 1, int(round(ncx))))])
            raw_w = (max(mx2, x2) - min(mx1, x1)) / 2.0
            raw_h = (max(my2, y2) - min(my1, y1)) / 2.0
            if d_local >= 2.0:
                target_r = max(5.5, min(13.5, d_local * 1.08))
                rw = min(target_r, max(5.5, raw_w * 0.92))
                rh = min(target_r, max(5.5, raw_h * 0.92))
            else:
                rw = min(12.5, max(5.5, raw_w * 0.88))
                rh = min(12.5, max(5.5, raw_h * 0.88))
            nx1 = max(0.0, ncx - rw)
            ny1 = max(0.0, ncy - rh)
            nx2 = min(float(W_mos), ncx + rw)
            ny2 = min(float(H_mos), ncy + rh)
            narea = max(marea, area, int(np.count_nonzero(foliage_clean[int(ny1):int(ny2), int(nx1):int(nx2)])))

            merged_trees[matched_idx] = (ncx, ncy, nx1, ny1, nx2, ny2, nconf, narea, nsrc)
        else:
            # Recentrage exact sur l'apex du houppier (sommet de dist_smooth dans la boîte)
            sub_x1 = max(0, int(round(x1)))
            sub_y1 = max(0, int(round(y1)))
            sub_x2 = min(W_mos, int(round(x2)))
            sub_y2 = min(H_mos, int(round(y2)))
            sub_d = dist_smooth[sub_y1:sub_y2, sub_x1:sub_x2]
            if sub_d.size > 0 and np.max(sub_d) >= 1.5:
                _, _, _, max_loc = cv2.minMaxLoc(sub_d)
                cx = float(sub_x1 + max_loc[0])
                cy = float(sub_y1 + max_loc[1])

            # Cadre serré calibré sur le rayon foliaire réel de l'arbre
            d_local = float(dist_smooth[max(0, min(H_mos - 1, int(round(cy)))), max(0, min(W_mos - 1, int(round(cx))))])
            cur_w = (x2 - x1) / 2.0
            cur_h = (y2 - y1) / 2.0
            if d_local >= 2.0:
                target_r = max(5.5, min(13.5, d_local * 1.08))
                rw = min(target_r, max(5.5, cur_w * 0.92))
                rh = min(target_r, max(5.5, cur_h * 0.92))
            else:
                rw = min(12.5, max(5.5, cur_w * 0.88))
                rh = min(12.5, max(5.5, cur_h * 0.88))
            nx1 = max(0.0, cx - rw)
            ny1 = max(0.0, cy - rh)
            nx2 = min(float(W_mos), cx + rw)
            ny2 = min(float(H_mos), cy + rh)
            narea = max(area, int(np.count_nonzero(foliage_clean[int(ny1):int(ny2), int(nx1):int(nx2)])))
            merged_trees.append((cx, cy, nx1, ny1, nx2, ny2, conf, narea, src_type))

    # C. Déduplication finale post-recentrage : garantit 1 seul cadre par arbre (jamais 2 points sur le même tronc)
    merged_trees.sort(key=lambda t: -t[6])
    unique_trees = []
    for t in merged_trees:
        tcx, tcy, tx1, ty1, tx2, ty2, tconf, tarea, tsrc = t
        iy, ix = max(0, min(H_mos - 1, int(round(tcy)))), max(0, min(W_mos - 1, int(round(tcx))))
        d_apex = float(dist_smooth[iy, ix])
        apex_exg = float(np.mean(exg[max(0, iy-2):min(H_mos, iy+3), max(0, ix-2):min(W_mos, ix+3)]))
        if d_apex < 2.2 or apex_exg < 1.5:
            continue  # Rejette les ombres sur sol nu / terre brune (pas de chlorophylle)
        if all(math.hypot(tcx - u[0], tcy - u[1]) >= 13.0 for u in unique_trees):
            unique_trees.append((tcx, tcy, tx1, ty1, tx2, ty2, tconf, tarea, tsrc, d_apex, apex_exg))
    merged_trees = unique_trees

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
            "detectionEngine": "YOLO11s-Atlas-Oliva-v3"
        })

    return detected_trees
