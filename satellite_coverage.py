import math


class CoverageError(ValueError):
    def __init__(self, message, coverage):
        super().__init__(message)
        self.coverage = coverage


def tile_bounds(vertices, zoom=19):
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
    coverage = {"status": "COMPLETE", "zoom": zoom, "columns": x_max - x_min + 1,
                "rows": y_max - y_min + 1, "maxColumns": 7, "maxRows": 7,
                "limitedTo7x7": True}
    if coverage["columns"] > 7 or coverage["rows"] > 7:
        coverage["status"] = "NOT_ANALYZED"
        raise CoverageError("Parcel exceeds the 7x7 satellite tile limit; subdivide it", coverage)
    return (x_min, y_min, x_max, y_max), coverage
