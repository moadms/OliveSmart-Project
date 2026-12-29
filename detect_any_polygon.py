from collections import OrderedDict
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
from satellite_inference import detect_crowns, upsample_factor, web_mercator_gsd, _nms, enhance_contrast_clahe

# Optimize PyTorch CPU inference while keeping virtual memory footprint compact
torch.set_num_threads(4)

REQUESTED_ZOOM = 19
FALLBACK_ZOOM = 18

# Cache directory and bounded in-memory LRU cache for satellite tiles
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tile_cache')
os.makedirs(CACHE_DIR, exist_ok=True)
_TILE_MEMORY_CACHE: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()
_TILE_MEMORY_CACHE_MAX = 192
_TILE_CACHE_LOCK = threading.Lock()
_DEFAULT_URLOPEN = urllib.request.urlopen
try:
    import urllib3
    _TILE_RETRY = urllib3.Retry(total=3, connect=3, read=2, status=2, backoff_factor=0.35,
                                status_forcelist=(429, 500, 502, 503, 504))
    _TILE_HTTP_POOL = urllib3.PoolManager(num_pools=4, maxsize=16, retries=_TILE_RETRY,
                                          headers={'User-Agent': 'OliveSmart-Detector/4.0'})
except Exception:
    _TILE_RETRY = 1
    _TILE_HTTP_POOL = None


def get_health_model():
    # Legacy checkpoints have no verified crown-level field label provenance.
    return None


def get_drone_model():
    return load_detector("drone")


def get_yolo_model():
    return load_detector("satellite")

def _tile_transform(x_min, y_min, zoom):
    n = 2.0 ** zoom

    def to_px(lat, lng):
        tile_y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
        return ((lng + 180.0) / 360.0 * n - x_min) * 256.0, (tile_y - y_min) * 256.0

    def to_latlng(px, py):
        lng = (x_min + px / 256.0) / n * 360.0 - 180.0
        lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y_min + py / 256.0) / n))))
        return lat, lng

    return to_px, to_latlng

def _is_esri_placeholder(img: np.ndarray) -> bool:
    if img is None or img.size == 0:
        return True
    b_c = img[:, :, 0].astype(np.int32)
    r_c = img[:, :, 2].astype(np.int32)
    chroma = float(np.mean(np.abs(r_c - b_c)))
    return chroma < 2.2 and float(np.std(img)) < 22.0


def _cache_put_tile(key: tuple[int, int, int], img: np.ndarray):
    with _TILE_CACHE_LOCK:
        _TILE_MEMORY_CACHE[key] = img
        _TILE_MEMORY_CACHE.move_to_end(key)
        while len(_TILE_MEMORY_CACHE) > _TILE_MEMORY_CACHE_MAX:
            _TILE_MEMORY_CACHE.popitem(last=False)


def fetch_tile(x, y, zoom=19):
    tile_key = (int(zoom), int(y), int(x))
    with _TILE_CACHE_LOCK:
        mem_cached = _TILE_MEMORY_CACHE.get(tile_key)
        if mem_cached is not None:
            _TILE_MEMORY_CACHE.move_to_end(tile_key)
            return mem_cached

    cache_path = os.path.join(CACHE_DIR, f"{zoom}_{y}_{x}.jpg")
    img = None
    if os.path.exists(cache_path):
        cached = cv2.imread(cache_path)
        if cached is not None and cached.shape[0] == 256 and cached.shape[1] == 256:
            img = cached

    if img is None:
        url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{y}/{x}"
        try:
            raw_bytes = None
            if _TILE_HTTP_POOL is not None and urllib.request.urlopen is _DEFAULT_URLOPEN:
                resp = _TILE_HTTP_POOL.request("GET", url, timeout=8.0)
                if resp.status == 200:
                    raw_bytes = resp.data
            else:
                req = urllib.request.Request(url, headers={'User-Agent': 'OliveSmart-Detector/4.0'})
                with urllib.request.urlopen(req, timeout=6) as response:
                    raw_bytes = response.read()
            if raw_bytes:
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if decoded is not None and decoded.shape[0] == 256 and decoded.shape[1] == 256:
                    img = decoded
                    tmp_path = f"{cache_path}.tmp.{threading.get_ident()}.jpg"
                    if cv2.imwrite(tmp_path, img):
                        os.replace(tmp_path, cache_path)
        except Exception as exc:
            if isinstance(exc, CoverageError):
                raise
            raise CoverageError(f"Satellite tile download failed: {zoom}/{y}/{x}",
                                {"status": "NOT_COVERED", "reason": "DOWNLOAD_FAILED",
                                 "tile": [zoom, y, x]}) from exc

    if img is not None:
        if zoom >= FALLBACK_ZOOM and _is_esri_placeholder(img):
            raise CoverageError(f"Satellite imagery is unavailable at zoom {zoom}",
                                {"status": "NOT_COVERED", "reason": "PLACEHOLDER", "tile": [zoom, y, x]})
        _cache_put_tile(tile_key, img)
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


def _load_box_imagery(bx0, by0, bx1, by1, zoom=REQUESTED_ZOOM):
    """Fetch a <=7x7 sub-block at requested zoom or fall back to z18 (quarter parent coords)."""
    try:
        mosaic = _fetch_mosaic_box(bx0, by0, bx1, by1, zoom)
        return mosaic, (bx0, by0), zoom, None
    except CoverageError as exc:
        if zoom <= FALLBACK_ZOOM or exc.coverage.get("reason") != "PLACEHOLDER":
            raise
    z18_x0, z18_y0 = bx0 // 2, by0 // 2
    z18_x1, z18_y1 = bx1 // 2, by1 // 2
    mosaic = _fetch_mosaic_box(z18_x0, z18_y0, z18_x1, z18_y1, FALLBACK_ZOOM)
    return mosaic, (z18_x0, z18_y0), FALLBACK_ZOOM, zoom


def _satellite_policy(metadata):
    policy = metadata.get("inference") if isinstance(metadata, dict) else None
    try:
        conf = float(policy["conf"])
        target = float(policy["target_gsd_m"])
        iou = float(policy.get("nms_iou", 0.5))
        z19_floor = float(policy.get("z19_conf_floor", Z19_CONF_FLOOR))
    except (TypeError, KeyError, ValueError) as exc:
        raise ModelUnavailableError("satellite: metrics.json lacks a validated inference policy") from exc
    if not (0 < conf < 1 and 0.05 <= target <= 0.5 and 0 < iou < 1 and 0 < z19_floor < 1):
        raise ModelUnavailableError("satellite: invalid inference policy")
    return {
        "conf": conf,
        "target_gsd_m": target,
        "nms_iou": iou,
        "z19_conf_floor": z19_floor,
        "multi_contrast": bool(policy.get("multi_contrast", False)),
        "multi_scale": bool(policy.get("multi_scale", False)),
        "spectral_gate": bool(policy.get("spectral_gate", False)),
        "gate_min_gb": float(policy.get("gate_min_gb", 5.0)),
        "gate_min_dark": float(policy.get("gate_min_dark", 3.5)),
        "gate_min_exg": float(policy.get("gate_min_exg", 8.0)),
        "gate_min_gcc": float(policy.get("gate_min_gcc", 0.340)),
    }


MIN_CROWN_DIM_M = 1.05
MAX_CROWN_DIM_M = 12.0
MAX_CROWN_ASPECT = 3.8
Z19_CONF_FLOOR = 0.16


def _effective_satellite_conf(conf_threshold, zoom, z19_floor=Z19_CONF_FLOOR):
    """Apply the validated z19 floor so low z18/calibrated thresholds do not hallucinate bare soil or asphalt."""
    return max(conf_threshold, z19_floor) if zoom >= REQUESTED_ZOOM else conf_threshold


def _filter_satellite_boxes(boxes, gsd):
    """Drop non-olive geometries (roofs, fields, linear walls/shadows, enclosing cluster boxes)."""
    candidates = []
    for b in boxes:
        bx1, by1, bx2, by2, det_conf = (float(v) for v in b)
        wm, hm = (bx2 - bx1) * gsd, (by2 - by1) * gsd
        lo, hi = min(wm, hm), max(wm, hm)
        if lo < MIN_CROWN_DIM_M or hi > MAX_CROWN_DIM_M or (hi / max(lo, 1e-6)) > MAX_CROWN_ASPECT:
            continue
        candidates.append((bx1, by1, bx2, by2, det_conf))

    if len(candidates) <= 2:
        return candidates

    areas = [(c[2] - c[0]) * (c[3] - c[1]) for c in candidates]
    kept = []
    for idx, cand in enumerate(candidates):
        bx1, by1, bx2, by2, _ = cand
        parent_area = max(1e-6, areas[idx])
        enclosed = 0
        for other_idx, (ox1, oy1, ox2, oy2, _) in enumerate(candidates):
            if idx == other_idx or areas[other_idx] >= 0.7 * parent_area:
                continue
            ix1, iy1 = max(bx1, ox1), max(by1, oy1)
            ix2, iy2 = min(bx2, ox2), min(by2, oy2)
            if ix2 > ix1 and iy2 > iy1:
                if (ix2 - ix1) * (iy2 - iy1) / max(1e-6, areas[other_idx]) >= 0.60:
                    enclosed += 1
                    if enclosed >= 2:
                        break
        if enclosed < 2:
            kept.append(cand)
    return kept


def _compute_crown_patch_details(mosaic, bx1, by1, bx2, by2):
    """Return (ExG, top50_ExG, GCC, G-B, G-R, local_darkness_contrast) for a crown box."""
    height, width = mosaic.shape[:2]
    cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
    rx, ry = max(1.5, (bx2 - bx1) * 0.30), max(1.5, (by2 - by1) * 0.30)
    patch_bgr = mosaic[
        int(max(0, cy - ry)):int(min(height, cy + ry + 1)),
        int(max(0, cx - rx)):int(min(width, cx + rx + 1)),
    ].astype(np.float32)
    if not patch_bgr.size:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    b_chan = patch_bgr[:, :, 0]
    g_chan = patch_bgr[:, :, 1]
    r_chan = patch_bgr[:, :, 2]
    b_val = float(b_chan.mean())
    g_val = float(g_chan.mean())
    r_val = float(r_chan.mean())
    exg = 2.0 * g_val - r_val - b_val
    exg_flat = (2.0 * g_chan - r_chan - b_chan).reshape(-1)
    top50_thr = float(np.percentile(exg_flat, 50))
    top50_exg = float(exg_flat[exg_flat >= top50_thr].mean())
    gcc = g_val / max(1.0, r_val + g_val + b_val)
    g_minus_b = g_val - b_val
    g_minus_r = g_val - r_val

    ox1 = int(max(0, bx1 - (bx2 - bx1) * 0.5))
    oy1 = int(max(0, by1 - (by2 - by1) * 0.5))
    ox2 = int(min(width, bx2 + (bx2 - bx1) * 0.5))
    oy2 = int(min(height, by2 + (by2 - by1) * 0.5))
    outer = mosaic[oy1:oy2, ox1:ox2]
    dark_diff = float(outer.mean()) - float(patch_bgr.mean()) if outer.size else 0.0
    return exg, top50_exg, gcc, g_minus_b, g_minus_r, dark_diff


def _compute_crown_patch_metrics(mosaic, bx1, by1, bx2, by2):
    """Return (ExG, GCC, G-B, local_darkness_contrast) for a crown bounding box."""
    exg, _, gcc, g_minus_b, _, dark_diff = _compute_crown_patch_details(mosaic, bx1, by1, bx2, by2)
    return exg, gcc, g_minus_b, dark_diff


def _is_bare_nonvegetated_surface(mosaic, box):
    """Reject achromatic tarmac/roofs and low-conf bare red-earth planting pits."""
    exg, top50_exg, _, g_minus_b, g_minus_r, _ = _compute_crown_patch_details(
        mosaic, box[0], box[1], box[2], box[3]
    )
    if abs(g_minus_r) <= 2.5 and abs(g_minus_b) <= 3.5 and top50_exg < 6.0:
        return True
    if box[4] < 0.28 and g_minus_r < -3.0 and top50_exg < 16.5 and exg < 14.5:
        return True
    return False


def _passes_chlorophyll_dark_gate(mosaic, box, policy):
    """Reject neutral tarmac, cars, bare dirt pits, and bright roofs while preserving faint/shaded olive crowns."""
    exg, top50_exg, gcc, g_minus_b, g_minus_r, dark_diff = _compute_crown_patch_details(
        mosaic, box[0], box[1], box[2], box[3]
    )
    if _is_bare_nonvegetated_surface(mosaic, box):
        return False
    if g_minus_r < -6.0 and top50_exg < 17.0:
        return False
    return (
        g_minus_b >= policy["gate_min_gb"]
        and dark_diff >= policy["gate_min_dark"]
        and exg >= policy["gate_min_exg"]
        and gcc >= policy["gate_min_gcc"]
    )


def _max_iou(box, existing):
    if not existing:
        return 0.0
    ax1, ay1, ax2, ay2 = box[:4]
    a_area = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    best = 0.0
    for ob in existing:
        ix1, iy1 = max(ax1, ob[0]), max(ay1, ob[1])
        ix2, iy2 = min(ax2, ob[2]), min(ay2, ob[3])
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            union = a_area + max(1e-6, (ob[2] - ob[0]) * (ob[3] - ob[1])) - inter
            best = max(best, inter / max(1e-6, union))
    return best


def _boxes_inside_poly(raw_boxes, poly_loc):
    out = []
    for b in raw_boxes:
        vals = [float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])]
        cx, cy = (vals[0] + vals[2]) / 2.0, (vals[1] + vals[3]) / 2.0
        if cv2.pointPolygonTest(poly_loc, (cx, cy), False) >= 0:
            out.append(vals)
    return out


def _enhance_dark_canopies_clahe(image, gamma=0.70, clip_limit=2.0, grid_size=8):
    """Brighten dark shaded olive crowns over undergrowth while applying local CLAHE contrast."""
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    return enhance_contrast_clahe(cv2.LUT(image, lut), clip_limit=clip_limit, grid_size=grid_size)


def _passes_dark_recovery_gate(mosaic, box):
    """Strict chlorophyll + darkness check for faint shaded crowns found under gamma/CLAHE lifting."""
    if _is_bare_nonvegetated_surface(mosaic, box):
        return False
    exg, _, gcc, g_minus_b, g_minus_r, dark_diff = _compute_crown_patch_details(
        mosaic, box[0], box[1], box[2], box[3]
    )
    return (
        g_minus_b >= 5.0
        and exg >= 11.0
        and g_minus_r >= 0.0
        and dark_diff >= 4.0
        and gcc >= 0.355
    )


def _split_grouped_canopies(roi, boxes, gsd):
    """Split merged multi-crown boxes (>=6.0m) in confirmed orchards only when deep saddle valleys separate >=2 crowns."""
    if len(boxes) < 4 or gsd > 0.35 or roi is None or not roi.size:
        return boxes
    h, w = roi.shape[:2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b_f, g_f, r_f = roi[:, :, 0].astype(np.float32), roi[:, :, 1].astype(np.float32), roi[:, :, 2].astype(np.float32)
    exg_map = 2.0 * g_f - r_f - b_f
    canopy_score = np.maximum(0.0, 235.0 - gray) * np.clip(0.35 + 0.65 * (exg_map / 28.0), 0.15, 1.4)
    smooth = cv2.GaussianBlur(canopy_score, (0, 0), sigmaX=1.25)

    min_sep_px = max(8.5, 2.5 / max(0.1, gsd))
    crown_half_px = max(6.0, min(9.5, 1.85 / max(0.1, gsd)))
    kept = []

    for box in boxes:
        bx1, by1, bx2, by2, det_c = (float(v) for v in box)
        wm, hm = (bx2 - bx1) * gsd, (by2 - by1) * gsd
        hi_m, lo_m = max(wm, hm), max(0.1, min(wm, hm))
        if not (hi_m >= 6.0 or (hi_m >= 5.4 and hi_m / lo_m >= 1.25)):
            kept.append([bx1, by1, bx2, by2, det_c])
            continue

        ix1, iy1 = max(0, int(math.floor(bx1))), max(0, int(math.floor(by1)))
        ix2, iy2 = min(w, int(math.ceil(bx2))), min(h, int(math.ceil(by2)))
        patch = smooth[iy1:iy2, ix1:ix2]
        if patch.shape[0] < 14 or patch.shape[1] < 14:
            kept.append([bx1, by1, bx2, by2, det_c])
            continue

        dil = cv2.dilate(patch, np.ones((5, 5), np.float32))
        ys, xs = np.where((patch >= dil - 1e-5) & (patch >= float(patch.max()) * 0.45))
        cand_peaks = sorted(
            [(float(patch[y, x]), ix1 + float(x), iy1 + float(y)) for y, x in zip(ys, xs)],
            reverse=True,
        )

        chosen = []
        for val, px, py in cand_peaks:
            if px - bx1 < 3.0 or bx2 - px < 3.0 or py - by1 < 3.0 or by2 - py < 3.0:
                continue
            ok = True
            for pval, cx, cy in chosen:
                if math.hypot(px - cx, py - cy) < min_sep_px:
                    ok = False
                    break
                steps = max(5, int(math.hypot(px - cx, py - cy)))
                ls_x = np.clip(np.round(np.linspace(cx, px, steps)).astype(int) - ix1, 0, patch.shape[1] - 1)
                ls_y = np.clip(np.round(np.linspace(cy, py, steps)).astype(int) - iy1, 0, patch.shape[0] - 1)
                if float(patch[ls_y, ls_x].min()) > 0.80 * min(val, pval):
                    ok = False
                    break
            if ok:
                sb = [
                    max(0.0, px - crown_half_px),
                    max(0.0, py - crown_half_px),
                    min(float(w), px + crown_half_px),
                    min(float(h), py + crown_half_px),
                    det_c,
                ]
                _, top50_c, gcc_c, gb_c, gr_c, dark_c = _compute_crown_patch_details(roi, sb[0], sb[1], sb[2], sb[3])
                if top50_c >= 12.5 and gb_c >= 5.0 and gr_c >= 0.0 and gcc_c >= 0.352 and dark_c >= 3.5:
                    chosen.append((val, px, py))
            if len(chosen) >= 4:
                break

        if len(chosen) >= 2:
            for _, px, py in chosen:
                kept.append([
                    max(0.0, px - crown_half_px),
                    max(0.0, py - crown_half_px),
                    min(float(w), px + crown_half_px),
                    min(float(h), py + crown_half_px),
                    max(0.16, det_c * 0.90),
                ])
        else:
            kept.append([bx1, by1, bx2, by2, det_c])
    return kept


def _append_gated_extras(collected, candidates, roi, policy):
    for cand in candidates:
        iou_thr = 0.42 if _compute_crown_patch_details(roi, cand[0], cand[1], cand[2], cand[3])[0] >= 11.0 else 0.35
        if _max_iou(cand, collected) < iou_thr and (
            not policy["spectral_gate"]
            or (not _is_bare_nonvegetated_surface(roi, cand) and _passes_chlorophyll_dark_gate(roi, cand, policy))
        ):
            collected.append(cand)


def _detect_block_georeferenced(
    model, mosaic, x_min, y_min, zoom, vertices, policy,
    allow_multi_contrast=True, allow_multi_scale=True, max_upsample=None, allow_dark_recovery=False,
):
    """Detect olive crowns in one fetched tile mosaic and project strictly inside vertices."""
    centroid_lat = sum(v["lat"] for v in vertices) / len(vertices)
    gsd = web_mercator_gsd(centroid_lat, zoom)
    factor = upsample_factor(gsd, policy["target_gsd_m"])
    if max_upsample is not None:
        factor = min(factor, int(max_upsample))
    eff_conf = _effective_satellite_conf(policy["conf"], zoom, policy["z19_conf_floor"])
    nms_iou = policy["nms_iou"]
    to_px, to_latlng = _tile_transform(x_min, y_min, zoom)

    poly = np.array([to_px(v["lat"], v["lng"]) for v in vertices], dtype=np.float32)
    height, width = mosaic.shape[:2]
    pad = 32
    x1 = max(0, int(math.floor(poly[:, 0].min())) - pad)
    y1 = max(0, int(math.floor(poly[:, 1].min())) - pad)
    x2 = min(width, int(math.ceil(poly[:, 0].max())) + pad)
    y2 = min(height, int(math.ceil(poly[:, 1].max())) + pad)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return [], gsd, factor, eff_conf

    roi = mosaic[y1:y2, x1:x2]
    poly_loc = poly - np.array([x1, y1], dtype=np.float32)
    raw_in = _boxes_inside_poly(
        detect_crowns(model, roi, gsd, conf=eff_conf, upsample=factor, iou=nms_iou, polygon=poly_loc),
        poly_loc,
    )

    high_conf_cut = max(0.14, eff_conf + 0.06)
    if policy["spectral_gate"]:
        collected = [
            b for b in raw_in
            if not _is_bare_nonvegetated_surface(roi, b)
            and (b[4] >= high_conf_cut or _passes_chlorophyll_dark_gate(roi, b, policy))
        ]
    else:
        collected = list(raw_in)

    extra_conf = max(eff_conf, 0.08)
    if allow_multi_contrast and policy["multi_contrast"]:
        roi_clahe = enhance_contrast_clahe(roi, clip_limit=1.5, grid_size=8)
        cl_in = _boxes_inside_poly(
            detect_crowns(model, roi_clahe, gsd, conf=extra_conf, upsample=factor, iou=nms_iou, polygon=poly_loc),
            poly_loc,
        )
        _append_gated_extras(collected, cl_in, roi, policy)

    if allow_multi_scale and policy["multi_scale"] and factor >= 3 and max(roi.shape[:2]) <= 1850:
        lo_in = _boxes_inside_poly(
            detect_crowns(model, roi, gsd, conf=extra_conf, upsample=max(2, factor - 1), iou=nms_iou, polygon=poly_loc),
            poly_loc,
        )
        _append_gated_extras(collected, lo_in, roi, policy)

    if allow_dark_recovery and allow_multi_contrast and policy["multi_contrast"] and len(collected) >= 3:
        roi_dark = _enhance_dark_canopies_clahe(roi, gamma=0.70, clip_limit=2.0, grid_size=8)
        dark_up = max(2, factor - 1) if max(roi.shape[:2]) >= 1400 else factor
        dl_in = _boxes_inside_poly(
            detect_crowns(model, roi_dark, gsd, conf=extra_conf, upsample=dark_up, iou=nms_iou, polygon=poly_loc),
            poly_loc,
        )
        for cand in dl_in:
            if _max_iou(cand, collected) < 0.42 and _passes_dark_recovery_gate(roi, cand):
                collected.append(cand)

    merged = _nms(np.asarray(collected, dtype=np.float32), min(0.50, nms_iou)).tolist() if collected else []
    filtered = _filter_satellite_boxes(merged, gsd)
    if not filtered:
        return [], gsd, factor, eff_conf

    items = []
    for bx1, by1, bx2, by2, det_conf in filtered:
        gx1, gy1, gx2, gy2 = bx1 + x1, by1 + y1, bx2 + x1, by2 + y1
        cx, cy = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0
        lat, lng = to_latlng(cx, cy)
        lat_a, lng_a = to_latlng(gx1, gy1)
        lat_b, lng_b = to_latlng(gx2, gy2)
        crown_px = ((gx2 - gx1) + (gy2 - gy1)) / 2.0
        exg, top50_exg, _, _, _, _ = _compute_crown_patch_details(mosaic, gx1, gy1, gx2, gy2)
        items.append({
            "lat": lat, "lng": lng,
            "lat_min": min(lat_a, lat_b), "lat_max": max(lat_a, lat_b),
            "lng_min": min(lng_a, lng_b), "lng_max": max(lng_a, lng_b),
            "cx": cx, "cy": cy,
            "crown_px": crown_px,
            "diam_m": round(crown_px * gsd, 1),
            "width_m": round((gx2 - gx1) * gsd, 1),
            "height_m": round((gy2 - gy1) * gsd, 1),
            "det_conf": det_conf,
            "exg": exg,
            "health_score": 0.5 * exg + 0.5 * top50_exg,
        })
    return items, gsd, factor, eff_conf


def _dedup_geo_items(items, min_center_dist_m=1.2, iou_thr=0.45):
    """Merge duplicate detections across overlapping parcel subdivision blocks."""
    if len(items) <= 1:
        return items
    ordered = sorted(items, key=lambda c: (-c["det_conf"], -c["crown_px"]))
    kept = []
    for cand in ordered:
        cos_lat = max(0.2, math.cos(math.radians(cand["lat"])))
        duplicate = False
        for prev in kept:
            dlat_m = (cand["lat"] - prev["lat"]) * 111320.0
            dlng_m = (cand["lng"] - prev["lng"]) * 111320.0 * cos_lat
            if math.hypot(dlat_m, dlng_m) < min_center_dist_m:
                duplicate = True
                break
            ila = max(cand["lat_min"], prev["lat_min"])
            ilb = min(cand["lat_max"], prev["lat_max"])
            ilo = max(cand["lng_min"], prev["lng_min"])
            ilp = min(cand["lng_max"], prev["lng_max"])
            if ilb > ila and ilp > ilo:
                inter = (ilb - ila) * (ilp - ilo)
                area_c = max(1e-12, (cand["lat_max"] - cand["lat_min"]) * (cand["lng_max"] - cand["lng_min"]))
                area_p = max(1e-12, (prev["lat_max"] - prev["lat_min"]) * (prev["lng_max"] - prev["lng_min"]))
                if inter / max(1e-12, area_c + area_p - inter) >= iou_thr:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(cand)
    return kept


def _compute_spatial_health_references(items):
    """Compute per-tree ExG baselines, blending 120m local neighborhood medians on wide estates."""
    if not items:
        return [], [], 0.0, 3.5
    vals = np.asarray([it.get("health_score", it["exg"]) for it in items], dtype=np.float32)
    global_med = float(np.median(vals))
    spread = max(3.5, float(np.std(vals)))
    if len(items) < 120:
        return vals.tolist(), [global_med] * len(items), global_med, spread

    lats = np.asarray([it["lat"] for it in items], dtype=np.float64)
    lngs = np.asarray([it["lng"] for it in items], dtype=np.float64)
    cos_lat = max(0.2, math.cos(math.radians(float(lats.mean()))))
    span_m = math.hypot(
        float(lats.max() - lats.min()) * 111320.0,
        float(lngs.max() - lngs.min()) * 111320.0 * cos_lat,
    )
    if span_m < 250.0:
        return vals.tolist(), [global_med] * len(items), global_med, spread

    dlat = (lats[:, None] - lats[None, :]) * 111320.0
    dlng = (lngs[:, None] - lngs[None, :]) * 111320.0 * cos_lat
    dists = np.hypot(dlat, dlng)
    refs = []
    for idx in range(len(items)):
        neighbors = vals[dists[idx] <= 120.0]
        if neighbors.size >= 20:
            refs.append(0.35 * global_med + 0.65 * float(np.median(neighbors)))
        else:
            refs.append(global_med)
    return vals.tolist(), refs, global_med, spread


def _build_satellite_tree_record(idx, item, eff_conf, median_exg, spread_exg, model_version, health_metric=None):
    """Build API response entry for a single detected satellite crown with uncertainty flags."""
    det_conf = item["det_conf"]
    crown_px = item["crown_px"]
    diam = item["diam_m"]
    metric = item.get("health_score", item["exg"]) if health_metric is None else health_metric
    z_score = (metric - median_exg) / spread_exg
    health = "SAIN" if z_score >= -0.5 else ("STRESS" if z_score >= -1.5 else "SUSPECT")
    if det_conf < eff_conf + 0.12:
        uncertainty = ("ARBRE_INCERTAIN",
                       f"Score détecteur {det_conf:.2f} proche du seuil effectif {eff_conf:.2f} : vérifier sur place.")
    elif crown_px < 8:
        uncertainty = ("SANTE_INCERTAINE",
                       f"Couronne de {crown_px:.0f} px seulement : le proxy couleur satellite est peu fiable.")
    else:
        uncertainty = ("NONE", "")
    return {
        "id": idx,
        "lat": round(item["lat"], 7), "lng": round(item["lng"], 7),
        "lat_min": round(item["lat_min"], 7), "lat_max": round(item["lat_max"], 7),
        "lng_min": round(item["lng_min"], 7), "lng_max": round(item["lng_max"], 7),
        "box": [round(item["lat_min"], 7), round(item["lng_min"], 7),
                round(item["lat_max"], 7), round(item["lng_max"], 7)],
        "center": {"lat": round(item["lat"], 7), "lng": round(item["lng"], 7),
                   "px_x": round(item["cx"], 2), "px_y": round(item["cy"], 2)},
        "widthMeters": item["width_m"], "heightMeters": item["height_m"],
        "diam": diam, "crownDiameterMeters": diam,
        "crownAreaM2": round(math.pi * (diam / 2.0) ** 2, 1),
        "health": health, "healthStatus": health, "healthBasis": "PROXY_EXG_RELATIVE_TO_PARCEL",
        "healthIndex": round(z_score, 2), "healthWarning": HEALTH_WARNING, "healthConfidence": None,
        "conf": round(det_conf, 3), "confidence": round(det_conf, 3), "treeConfidence": round(det_conf, 3),
        "isUncertain": uncertainty[0] != "NONE", "uncertaintyType": uncertainty[0],
        "uncertaintyReason": uncertainty[1],
        "ageCategory": "JEUNE" if diam < 3.8 else ("ADULTE" if diam <= 7.2 else "CENTENAIRE"),
        "ageBasis": "CROWN_DIAMETER_PROXY",
        "detectionEngine": f"satellite detector {model_version}",
    }


def analyze_satellite_polygon(vertices):
    """Detect olive crowns inside any traced polygon via single-block, multi-block z19, or z18 auto-tiling."""
    blocks, plan_cov = plan_parcel_coverage(vertices, REQUESTED_ZOOM, overlap=1)
    model = get_yolo_model()
    metadata = model_metadata("satellite")
    policy = _satellite_policy(metadata)

    is_openvino = getattr(model, "_olivesmart_runtime", None) == "openvino"
    if not plan_cov.get("subdivided"):
        mosaic, (x_min, y_min), coverage = _load_satellite_imagery(vertices)
        zoom = coverage["zoom"]
        items, gsd, factor, eff_conf = _detect_block_georeferenced(
            model, mosaic, x_min, y_min, zoom, vertices, policy,
            allow_multi_scale=True, allow_dark_recovery=is_openvino,
        )
        items.sort(key=lambda c: (c["cy"], c["cx"]))
    else:
        block_zoom = int(plan_cov.get("zoom", REQUESTED_ZOOM))
        centroid_lat = sum(v["lat"] for v in vertices) / len(vertices)
        gsd = web_mercator_gsd(centroid_lat, block_zoom)
        factor = upsample_factor(gsd, policy["target_gsd_m"])
        eff_conf = _effective_satellite_conf(policy["conf"], block_zoom, policy["z19_conf_floor"])
        fallback_from = plan_cov.get("fallbackFromZoom")
        used_zoom = block_zoom
        all_items = []
        blocks_processed = 0
        # OpenVINO runtime enables multi-contrast & coarse multi-scale passes on subdivided estates without gateway timeouts.
        subdiv_mc = is_openvino and len(blocks) <= 6
        subdiv_ms = is_openvino and len(blocks) <= 2
        subdiv_dark = is_openvino and len(blocks) <= 2
        block_max_up = 3 if len(blocks) >= 3 else None

        for bx0, by0, bx1, by1 in blocks:
            mosaic, (ox, oy), blk_zoom, blk_fb = _load_box_imagery(bx0, by0, bx1, by1, zoom=block_zoom)
            blk_items, gsd, factor, eff_conf = _detect_block_georeferenced(
                model, mosaic, ox, oy, blk_zoom, vertices, policy,
                allow_multi_contrast=subdiv_mc, allow_multi_scale=subdiv_ms,
                max_upsample=block_max_up, allow_dark_recovery=subdiv_dark,
            )
            all_items.extend(blk_items)
            used_zoom = blk_zoom
            if blk_fb and not fallback_from:
                fallback_from = blk_fb
            blocks_processed += 1

        items = _dedup_geo_items(all_items)
        items.sort(key=lambda c: (-c["lat"], c["lng"]))
        coverage = dict(
            plan_cov,
            zoom=used_zoom,
            requestedZoom=REQUESTED_ZOOM,
            fallbackFromZoom=fallback_from,
            blocksProcessed=blocks_processed,
        )

    coverage.update(status="COMPLETE", metersPerPixel=round(gsd, 4), upsampleFactor=factor,
                    effectiveConfidence=round(eff_conf, 3),
                    imagery="Esri World Imagery", detectorInputGsdMeters=round(gsd / factor, 4))

    vals, refs, median, spread = _compute_spatial_health_references(items)
    version = metadata.get("version", "unversioned")
    trees = [_build_satellite_tree_record(idx, it, eff_conf, ref, spread, version, health_metric=val)
             for idx, (it, val, ref) in enumerate(zip(items, vals, refs), start=1)]
    return {"trees": trees, "coverage": coverage}


def detect_trees_in_polygon(vertices):
    return analyze_satellite_polygon(vertices)["trees"]
