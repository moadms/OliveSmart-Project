import math
import os
import urllib.request
import cv2
import numpy as np
import torch
from model_registry import load_detector, model_metadata, ModelUnavailableError, HEALTH_WARNING
from satellite_coverage import tile_bounds, CoverageError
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
                    cv2.imwrite(cache_path, img)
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

def _fetch_mosaic(vertices, zoom):
    (x_min, y_min, x_max, y_max), coverage = tile_bounds(vertices, zoom)
    mosaic = np.zeros(((y_max - y_min + 1) * 256, (x_max - x_min + 1) * 256, 3), dtype=np.uint8)
    for r, ty in enumerate(range(y_min, y_max + 1)):
        for c, tx in enumerate(range(x_min, x_max + 1)):
            mosaic[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256] = fetch_tile(tx, ty, zoom)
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


def analyze_satellite_polygon(vertices):
    """Detect olive crowns inside a polygon on Esri imagery with the verified satellite detector."""
    tile_bounds(vertices, REQUESTED_ZOOM)
    model = get_yolo_model()
    metadata = model_metadata("satellite")
    conf_threshold, target_gsd, nms_iou = _satellite_policy(metadata)
    mosaic, (x_min, y_min), coverage = _load_satellite_imagery(vertices)
    zoom = coverage["zoom"]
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
    boxes = detect_crowns(model, mosaic[y1:y2, x1:x2], gsd, conf=conf_threshold, upsample=factor, iou=nms_iou)
    boxes[:, [0, 2]] += x1
    boxes[:, [1, 3]] += y1
    inside = [b for b in boxes
              if cv2.pointPolygonTest(poly, (float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2)), False) >= 0]
    inside.sort(key=lambda b: ((b[1] + b[3]) / 2, (b[0] + b[2]) / 2))

    coverage.update(status="COMPLETE", metersPerPixel=round(gsd, 4), upsampleFactor=factor,
                    imagery="Esri World Imagery", detectorInputGsdMeters=round(gsd / factor, 4))

    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    img = mosaic.astype(np.float32)
    exg = 2.0 * img[:, :, 1] - img[:, :, 2] - img[:, :, 0]
    crown_exg = []
    for b in inside:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        rx, ry = max(1.0, (b[2] - b[0]) / 4), max(1.0, (b[3] - b[1]) / 4)
        patch = exg[int(max(0, cy - ry)):int(min(height, cy + ry + 1)), int(max(0, cx - rx)):int(min(width, cx + rx + 1))]
        crown_exg.append(float(patch.mean()) if patch.size else 0.0)
    median = float(np.median(crown_exg)) if crown_exg else 0.0
    spread = max(3.5, float(np.std(crown_exg))) if crown_exg else 3.5

    trees = []
    for idx, (b, value) in enumerate(zip(inside, crown_exg), start=1):
        bx1, by1, bx2, by2, det_conf = (float(v) for v in b)
        cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
        lat, lng = to_latlng(cx, cy)
        lat_a, lng_a = to_latlng(bx1, by1)
        lat_b, lng_b = to_latlng(bx2, by2)
        crown_px = ((bx2 - bx1) + (by2 - by1)) / 2
        diam = round(crown_px * gsd, 1)
        z_score = (value - median) / spread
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
            "lat": round(lat, 7), "lng": round(lng, 7),
            "lat_min": round(min(lat_a, lat_b), 7), "lat_max": round(max(lat_a, lat_b), 7),
            "lng_min": round(min(lng_a, lng_b), 7), "lng_max": round(max(lng_a, lng_b), 7),
            "box": [round(min(lat_a, lat_b), 7), round(min(lng_a, lng_b), 7),
                    round(max(lat_a, lat_b), 7), round(max(lng_a, lng_b), 7)],
            "center": {"lat": round(lat, 7), "lng": round(lng, 7), "px_x": round(cx, 2), "px_y": round(cy, 2)},
            "widthMeters": round((bx2 - bx1) * gsd, 1), "heightMeters": round((by2 - by1) * gsd, 1),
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
