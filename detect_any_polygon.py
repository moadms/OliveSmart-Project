from concurrent.futures import ThreadPoolExecutor
import math
import os
import threading
import urllib.request
import cv2
import numpy as np
import torch
from model_registry import load_detector, model_metadata, ModelUnavailableError, HEALTH_WARNING
from satellite_coverage import tile_bounds, plan_parcel_coverage, CoverageError
from satellite_inference import detect_crowns, web_mercator_gsd

# Optimize PyTorch CPU inference while keeping virtual memory footprint compact
torch.set_num_threads(4)

REQUESTED_ZOOM = 19
FALLBACK_ZOOM = 18

# Cache directory for satellite tiles
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tile_cache')
os.makedirs(CACHE_DIR, exist_ok=True)


def get_health_model():
    # Legacy checkpoints have no verified crown-level field label provenance.
    return None


def get_drone_model():
    return load_detector("drone")


def get_yolo_model():
    return load_detector("satellite")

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
                    tmp_path = f"{cache_path}.tmp.{threading.get_ident()}.jpg"
                    if cv2.imwrite(tmp_path, img):
                        os.replace(tmp_path, cache_path)
        except (OSError, TimeoutError) as exc:
            raise CoverageError(f"Satellite tile download failed: {zoom}/{y}/{x}",
                                {"status": "NOT_COVERED", "reason": "DOWNLOAD_FAILED",
                                 "tile": [zoom, y, x]}) from exc

    if img is not None:
        if zoom >= FALLBACK_ZOOM and _is_esri_placeholder(img):
            raise CoverageError(f"Satellite imagery is unavailable at zoom {zoom}",
                                {"status": "NOT_COVERED", "reason": "PLACEHOLDER", "tile": [zoom, y, x]})
        return img
    raise CoverageError("Invalid satellite tile image",
                        {"status": "NOT_COVERED", "reason": "INVALID_TILE", "tile": [zoom, y, x]})

def _fetch_mosaic_box(x_min, y_min, x_max, y_max, zoom):
    coords = [(r, c, tx, ty)
              for r, ty in enumerate(range(y_min, y_max + 1))
              for c, tx in enumerate(range(x_min, x_max + 1))]
    mosaic = np.zeros(((y_max - y_min + 1) * 256, (x_max - x_min + 1) * 256, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(coords)))) as pool:
        tiles = list(pool.map(lambda rc: (rc[0], rc[1], fetch_tile(rc[2], rc[3], zoom)), coords))
    for r, c, tile_img in tiles:
        mosaic[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256] = tile_img
    return mosaic


def _fetch_mosaic(vertices, zoom):
    (x_min, y_min, x_max, y_max), coverage = tile_bounds(vertices, zoom)
    mosaic = _fetch_mosaic_box(x_min, y_min, x_max, y_max, zoom)
    return mosaic, (x_min, y_min), coverage


def _load_satellite_imagery(vertices):
    """Prefer Esri z19; fall back to z18 for the whole parcel when z19 is only a placeholder."""
    try:
        mosaic, origin, coverage = _fetch_mosaic(vertices, REQUESTED_ZOOM)
        return mosaic, origin, dict(coverage, requestedZoom=REQUESTED_ZOOM, fallbackFromZoom=None)
    except CoverageError as exc:
        if exc.coverage.get("reason") != "PLACEHOLDER":
            raise
        missing_tile = exc.coverage.get("tile")
    try:
        mosaic, origin, coverage = _fetch_mosaic(vertices, FALLBACK_ZOOM)
    except CoverageError as exc:
        if exc.coverage.get("status") == "NOT_ANALYZED":
            raise
        raise CoverageError("Satellite imagery is unavailable at zoom 19 and zoom 18 for this parcel",
                            dict(exc.coverage, requestedZoom=REQUESTED_ZOOM,
                                 triedZooms=[REQUESTED_ZOOM, FALLBACK_ZOOM])) from exc
    return mosaic, origin, dict(coverage, requestedZoom=REQUESTED_ZOOM, fallbackFromZoom=REQUESTED_ZOOM,
                                fallbackReason=f"Esri z19 placeholder tile {missing_tile}")


def _load_box_imagery(bx0, by0, bx1, by1):
    """Fetch a <=7x7 sub-block at z19 or fallback z18 (quarter parent coords)."""
    try:
        mosaic = _fetch_mosaic_box(bx0, by0, bx1, by1, REQUESTED_ZOOM)
        return mosaic, (bx0, by0), REQUESTED_ZOOM, None
    except CoverageError as exc:
        if exc.coverage.get("reason") != "PLACEHOLDER":
            raise
    z18_x0, z18_y0 = bx0 // 2, by0 // 2
    z18_x1, z18_y1 = bx1 // 2, by1 // 2
    mosaic = _fetch_mosaic_box(z18_x0, z18_y0, z18_x1, z18_y1, FALLBACK_ZOOM)
    return mosaic, (z18_x0, z18_y0), FALLBACK_ZOOM, REQUESTED_ZOOM


def _satellite_policy(metadata):
    policy = metadata.get("inference") if isinstance(metadata, dict) else None
    try:
        conf = float(policy["conf"])
        target = float(policy["target_gsd_m"])
        iou = float(policy.get("nms_iou", 0.5))
    except (TypeError, KeyError, ValueError) as exc:
        raise ModelUnavailableError("satellite: metrics.json lacks a validated inference policy") from exc
    if not (0 < conf < 1 and 0.05 <= target <= 0.5 and 0 < iou < 1):
        raise ModelUnavailableError("satellite: invalid inference policy")
    return conf, target, iou


def _dedup_geo_detections(candidates, iou_threshold=0.30):
    """Suppress cross-block seam duplicates using geographic box IoU and crown-center proximity."""
    if len(candidates) <= 1:
        return candidates
    ordered = sorted(candidates, key=lambda c: -c["det_conf"])
    kept = []
    for cand in ordered:
        cos_lat = math.cos(math.radians(cand["lat"])) or 1e-6
        dup = False
        for ref in kept:
            ix1 = max(cand["lng_min"], ref["lng_min"])
            iy1 = max(cand["lat_min"], ref["lat_min"])
            ix2 = min(cand["lng_max"], ref["lng_max"])
            iy2 = min(cand["lat_max"], ref["lat_max"])
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                area_c = max(1e-18, (cand["lng_max"] - cand["lng_min"]) * (cand["lat_max"] - cand["lat_min"]))
                area_r = max(1e-18, (ref["lng_max"] - ref["lng_min"]) * (ref["lat_max"] - ref["lat_min"]))
                if inter / max(1e-18, area_c + area_r - inter) >= iou_threshold:
                    dup = True
                    break
            dx_m = (cand["lng"] - ref["lng"]) * 111320.0 * cos_lat
            dy_m = (cand["lat"] - ref["lat"]) * 111320.0
            dist_m = math.hypot(dx_m, dy_m)
            min_diam_m = min(cand["diam_m"], ref["diam_m"])
            if dist_m < max(1.4, 0.55 * min_diam_m):
                dup = True
                break
        if not dup:
            kept.append(cand)
    return kept


def _detect_block_georeferenced(model, mosaic, x_min, y_min, zoom, vertices, conf_threshold, target_gsd, nms_iou):
    """Detect olive crowns in one fetched tile mosaic and project strictly inside vertices."""
    n = 2.0 ** zoom
    centroid_lat = sum(v["lat"] for v in vertices) / len(vertices)
    gsd = web_mercator_gsd(centroid_lat, zoom)
    factor = int(min(6, max(1, round(gsd / target_gsd))))

    def to_px(lat, lng):
        tile_y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
        return ((lng + 180.0) / 360.0 * n - x_min) * 256.0, (tile_y - y_min) * 256.0

    def to_latlng(px, py):
        lng = (x_min + px / 256.0) / n * 360.0 - 180.0
        lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y_min + py / 256.0) / n))))
        return lat, lng

    poly = np.array([to_px(v["lat"], v["lng"]) for v in vertices], dtype=np.float32)
    height, width = mosaic.shape[:2]
    pad = 32
    x1 = max(0, int(math.floor(poly[:, 0].min())) - pad)
    y1 = max(0, int(math.floor(poly[:, 1].min())) - pad)
    x2 = min(width, int(math.ceil(poly[:, 0].max())) + pad)
    y2 = min(height, int(math.ceil(poly[:, 1].max())) + pad)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return [], gsd, factor

    boxes = detect_crowns(
        model,
        mosaic[y1:y2, x1:x2],
        gsd,
        conf=conf_threshold,
        upsample=factor,
        iou=nms_iou,
        polygon=poly - np.array([x1, y1], dtype=np.float32),
    )
    boxes[:, [0, 2]] += x1
    boxes[:, [1, 3]] += y1
    inside = [
        b for b in boxes
        if cv2.pointPolygonTest(poly, (float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2)), False) >= 0
    ]
    if not inside:
        return [], gsd, factor

    items = []
    for b in inside:
        bx1, by1, bx2, by2, det_conf = (float(v) for v in b)
        cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
        rx, ry = max(1.0, (bx2 - bx1) / 4), max(1.0, (by2 - by1) / 4)
        patch_bgr = mosaic[int(max(0, cy - ry)):int(min(height, cy + ry + 1)), int(max(0, cx - rx)):int(min(width, cx + rx + 1))]
        if patch_bgr.size:
            p = patch_bgr.astype(np.float32)
            exg_val = float((2.0 * p[:, :, 1] - p[:, :, 2] - p[:, :, 0]).mean())
        else:
            exg_val = 0.0
        lat, lng = to_latlng(cx, cy)
        lat_a, lng_a = to_latlng(bx1, by1)
        lat_b, lng_b = to_latlng(bx2, by2)
        crown_px = ((bx2 - bx1) + (by2 - by1)) / 2
        diam = round(crown_px * gsd, 1)
        items.append({
            "lat": lat, "lng": lng,
            "lat_min": min(lat_a, lat_b), "lat_max": max(lat_a, lat_b),
            "lng_min": min(lng_a, lng_b), "lng_max": max(lng_a, lng_b),
            "cx": cx, "cy": cy,
            "crown_px": crown_px,
            "diam_m": diam,
            "width_m": round((bx2 - bx1) * gsd, 1),
            "height_m": round((by2 - by1) * gsd, 1),
            "det_conf": det_conf,
            "exg": exg_val,
        })
    return items, gsd, factor


def analyze_satellite_polygon(vertices):
    """Detect olive crowns inside a polygon on Esri imagery, auto-subdividing large parcels."""
    blocks, plan_cov = plan_parcel_coverage(vertices, REQUESTED_ZOOM)
    model = get_yolo_model()
    metadata = model_metadata("satellite")
    conf_threshold, target_gsd, nms_iou = _satellite_policy(metadata)

    if not plan_cov.get("subdivided"):
        mosaic, (x_min, y_min), coverage = _load_satellite_imagery(vertices)
        zoom = coverage["zoom"]
        items, gsd, factor = _detect_block_georeferenced(
            model, mosaic, x_min, y_min, zoom, vertices, conf_threshold, target_gsd, nms_iou
        )
        items.sort(key=lambda c: (c["cy"], c["cx"]))
    else:
        bx0, by0, bx1, by1 = blocks[0]
        mosaic, (ox, oy), blk_zoom, fallback_from = _load_box_imagery(bx0, by0, bx1, by1)
        items, gsd, factor = _detect_block_georeferenced(
            model, mosaic, ox, oy, blk_zoom, vertices, conf_threshold, target_gsd, nms_iou
        )
        items.sort(key=lambda c: (-c["lat"], c["lng"]))
        coverage = dict(
            plan_cov,
            zoom=blk_zoom,
            requestedZoom=REQUESTED_ZOOM,
            fallbackFromZoom=fallback_from,
            blocksProcessed=plan_cov.get("blocksTotal", 1),
        )

    coverage.update(status="COMPLETE", metersPerPixel=round(gsd, 4), upsampleFactor=factor,
                    imagery="Esri World Imagery", detectorInputGsdMeters=round(gsd / factor, 4))

    crown_exg = [it["exg"] for it in items]
    median = float(np.median(crown_exg)) if crown_exg else 0.0
    spread = max(3.5, float(np.std(crown_exg))) if crown_exg else 3.5

    trees = []
    for idx, it in enumerate(items, start=1):
        det_conf = it["det_conf"]
        crown_px = it["crown_px"]
        diam = it["diam_m"]
        z_score = (it["exg"] - median) / spread
        health = "SAIN" if z_score >= -0.5 else ("STRESS" if z_score >= -1.5 else "SUSPECT")
        if det_conf < conf_threshold + 0.1:
            uncertainty = ("ARBRE_INCERTAIN",
                           f"Score détecteur {det_conf:.2f} proche du seuil validé {conf_threshold:.2f} : vérifier sur place.")
        elif crown_px < 8:
            uncertainty = ("SANTE_INCERTAINE",
                           f"Couronne de {crown_px:.0f} px seulement : le proxy couleur satellite est peu fiable.")
        else:
            uncertainty = ("NONE", "")
        trees.append({
            "id": idx,
            "lat": round(it["lat"], 7), "lng": round(it["lng"], 7),
            "lat_min": round(it["lat_min"], 7), "lat_max": round(it["lat_max"], 7),
            "lng_min": round(it["lng_min"], 7), "lng_max": round(it["lng_max"], 7),
            "box": [round(it["lat_min"], 7), round(it["lng_min"], 7),
                    round(it["lat_max"], 7), round(it["lng_max"], 7)],
            "center": {"lat": round(it["lat"], 7), "lng": round(it["lng"], 7),
                       "px_x": round(it["cx"], 2), "px_y": round(it["cy"], 2)},
            "widthMeters": it["width_m"], "heightMeters": it["height_m"],
            "diam": diam, "crownDiameterMeters": diam,
            "crownAreaM2": round(math.pi * (diam / 2.0) ** 2, 1),
            "health": health, "healthStatus": health, "healthBasis": "PROXY_EXG_RELATIVE_TO_PARCEL",
            "healthIndex": round(z_score, 2), "healthWarning": HEALTH_WARNING, "healthConfidence": None,
            "conf": round(det_conf, 3), "confidence": round(det_conf, 3), "treeConfidence": round(det_conf, 3),
            "isUncertain": uncertainty[0] != "NONE", "uncertaintyType": uncertainty[0],
            "uncertaintyReason": uncertainty[1],
            "ageCategory": "JEUNE" if diam < 3.8 else ("ADULTE" if diam <= 7.2 else "CENTENAIRE"),
            "ageBasis": "CROWN_DIAMETER_PROXY",
            "detectionEngine": f"satellite detector {metadata.get('version', 'unversioned')}",
        })
    return {"trees": trees, "coverage": coverage}


def detect_trees_in_polygon(vertices):
    return analyze_satellite_polygon(vertices)["trees"]
