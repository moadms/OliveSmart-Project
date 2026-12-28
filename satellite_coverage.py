import math

SINGLE_BLOCK_TILES = 7
Z19_MAX_AXIS = 13
MAX_SUBDIV_AXIS = 28
MAX_SUBDIV_BLOCKS = 25


class CoverageError(ValueError):
    def __init__(self, message, coverage):
        super().__init__(message)
        self.coverage = coverage


def _validate_and_raw_bounds(vertices, zoom=19):
    if not isinstance(vertices, list) or len(vertices) < 3 or not all(isinstance(v, dict) for v in vertices):
        raise ValueError("At least three polygon vertices are required")
    for point in vertices:
        for key, limit in (("lat", 85.05112878), ("lng", 180)):
            value = point.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > limit:
                raise ValueError(f"Invalid Web Mercator polygon coordinate: {key}")
    lats = [v["lat"] for v in vertices]
    lngs = [v["lng"] for v in vertices]
    area = sum(a["lng"] * b["lat"] - b["lng"] * a["lat"]
               for a, b in zip(vertices, vertices[1:] + vertices[:1]))
    if abs(area) < 1e-12 or max(lngs) - min(lngs) > 180:
        raise ValueError("Degenerate or antimeridian-crossing polygon is not supported")
    n = 2 ** zoom

    def tile(lat, lng):
        x = min(n - 1, int((lng + 180) / 360 * n))
        y = min(n - 1, max(0, int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)))
        return x, y

    x_min, y_min = tile(max(lats), min(lngs))
    x_max, y_max = tile(min(lats), max(lngs))
    return (x_min, y_min, x_max, y_max)


def tile_bounds(vertices, zoom=19):
    x_min, y_min, x_max, y_max = _validate_and_raw_bounds(vertices, zoom)
    coverage = {"status": "COMPLETE", "zoom": zoom, "columns": x_max - x_min + 1,
                "rows": y_max - y_min + 1, "maxColumns": SINGLE_BLOCK_TILES, "maxRows": SINGLE_BLOCK_TILES,
                "limitedTo7x7": True}
    if coverage["columns"] > SINGLE_BLOCK_TILES or coverage["rows"] > SINGLE_BLOCK_TILES:
        coverage["status"] = "NOT_ANALYZED"
        raise CoverageError("Parcel exceeds the 7x7 satellite tile limit; subdivide it", coverage)
    return (x_min, y_min, x_max, y_max), coverage


def _point_in_ring(lat, lng, vertices):
    inside = False
    j = len(vertices) - 1
    for i, vi in enumerate(vertices):
        vj = vertices[j]
        if ((vi["lat"] > lat) != (vj["lat"] > lat)) and (
            lng < (vj["lng"] - vi["lng"]) * (lat - vi["lat"]) / ((vj["lat"] - vi["lat"]) or 1e-15) + vi["lng"]
        ):
            inside = not inside
        j = i
    return inside


def _segments_intersect(ax, ay, bx, by, cx, cy, dx, dy):
    def orient(px, py, qx, qy, rx, ry):
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    o1 = orient(ax, ay, bx, by, cx, cy)
    o2 = orient(ax, ay, bx, by, dx, dy)
    o3 = orient(cx, cy, dx, dy, ax, ay)
    o4 = orient(cx, cy, dx, dy, bx, by)
    return (o1 * o2 <= 0) and (o3 * o4 <= 0)


def _block_intersects_polygon(bx0, by0, bx1, by1, zoom, vertices):
    n = 2.0 ** zoom
    lng_w = bx0 / n * 360.0 - 180.0
    lng_e = (bx1 + 1) / n * 360.0 - 180.0
    lat_n = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * by0 / n))))
    lat_s = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (by1 + 1) / n))))

    for v in vertices:
        if lat_s <= v["lat"] <= lat_n and lng_w <= v["lng"] <= lng_e:
            return True
    corners = [(lat_n, lng_w), (lat_n, lng_e), (lat_s, lng_e), (lat_s, lng_w)]
    for clat, clng in corners:
        if _point_in_ring(clat, clng, vertices):
            return True
    edges = [(corners[k], corners[(k + 1) % 4]) for k in range(4)]
    for idx in range(len(vertices)):
        v1 = vertices[idx]
        v2 = vertices[(idx + 1) % len(vertices)]
        for (c1_lat, c1_lng), (c2_lat, c2_lng) in edges:
            if _segments_intersect(v1["lng"], v1["lat"], v2["lng"], v2["lat"], c1_lng, c1_lat, c2_lng, c2_lat):
                return True
    return False


def _axis_slices(a_min, a_max, block_size, overlap):
    step = max(1, block_size - overlap)
    slices = []
    pos = a_min
    while pos <= a_max:
        end = min(a_max, pos + block_size - 1)
        slices.append((pos, end))
        if end == a_max:
            break
        pos += step
    return slices


def plan_parcel_coverage(vertices, zoom=19, block_size=SINGLE_BLOCK_TILES, overlap=1):
    """Plan single-block (<=7x7), multi-block z19, or z18 auto-stepdown grid for arbitrary orchards."""
    x_min, y_min, x_max, y_max = _validate_and_raw_bounds(vertices, zoom)
    cols = x_max - x_min + 1
    rows = y_max - y_min + 1
    if cols <= block_size and rows <= block_size:
        cov = {
            "status": "COMPLETE", "zoom": zoom, "columns": cols, "rows": rows,
            "maxColumns": block_size, "maxRows": block_size, "limitedTo7x7": True, "subdivided": False,
        }
        return [(x_min, y_min, x_max, y_max)], cov

    plan_zoom = zoom
    auto_zoom = False
    fallback_from = None
    if plan_zoom > 18 and (cols > Z19_MAX_AXIS or rows > Z19_MAX_AXIS):
        plan_zoom = 18
        auto_zoom = True
        fallback_from = zoom
        x_min, y_min, x_max, y_max = _validate_and_raw_bounds(vertices, plan_zoom)
        cols = x_max - x_min + 1
        rows = y_max - y_min + 1

    if cols > MAX_SUBDIV_AXIS or rows > MAX_SUBDIV_AXIS:
        cov = {
            "status": "NOT_ANALYZED", "zoom": plan_zoom, "columns": cols, "rows": rows,
            "maxColumns": MAX_SUBDIV_AXIS, "maxRows": MAX_SUBDIV_AXIS,
            "limitedTo7x7": False, "subdivided": False,
        }
        raise CoverageError(
            f"Parcel spans {cols}x{rows} tiles at z{plan_zoom} (max {MAX_SUBDIV_AXIS}x{MAX_SUBDIV_AXIS} ~2.7x2.7 km); draw a smaller orchard",
            cov,
        )

    xs = _axis_slices(x_min, x_max, block_size, overlap)
    ys = _axis_slices(y_min, y_max, block_size, overlap)
    all_blocks = [(bx0, by0, bx1, by1) for by0, by1 in ys for bx0, bx1 in xs]
    active_blocks = [b for b in all_blocks if _block_intersects_polygon(*b, plan_zoom, vertices)]
    if not active_blocks:
        active_blocks = all_blocks

    cov = {
        "status": "COMPLETE", "zoom": plan_zoom, "columns": cols, "rows": rows,
        "maxColumns": MAX_SUBDIV_AXIS, "maxRows": MAX_SUBDIV_AXIS,
        "limitedTo7x7": False, "subdivided": True,
        "autoZoomForArea": auto_zoom,
        "requestedZoom": zoom,
        "fallbackFromZoom": fallback_from,
        "blocksTotal": len(active_blocks),
        "blocksSkippedEmpty": len(all_blocks) - len(active_blocks),
        "blockMaxTiles": block_size,
        "overlapTiles": overlap,
    }
    return active_blocks, cov
