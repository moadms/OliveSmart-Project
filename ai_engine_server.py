import json
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

from detect_any_polygon import detect_trees_in_polygon
from drone_media_analyzer import analyze_drone_image, VIDEO_TRACKER_MANAGER

PORT = 8000


class OliveDetectionHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # Garde des logs concis sans saturer stdout pendant le tracking vidéo
        if self.path != "/api/v1/track-video-frame":
            super().log_message(format, *args)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {
                "status": "UP",
                "model": "YOLO11s_Atlas_Oliva_v3",
                "capabilities": ["satellite_sahi", "drone_image", "drone_video_botsort", "dual_uncertainty"]
            })
        elif self.path in ["/v1/models", "/models"]:
            self._send_json(200, {
                "data": [
                    {"id": "best_yolo11s_satellite.pt", "object": "model"},
                    {"id": "best_yolo11s_drone.pt", "object": "model"},
                    {"id": "best_yolo11s_health.pt", "object": "model"}
                ]
            })
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        content_length = int(self.headers.get("content-length", self.headers.get("Content-Length", 0)))
        raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"

        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception as json_err:
            self._send_json(400, {"error": f"Invalid JSON: {json_err}"})
            return

        if self.path in ["/api/v1/analyze-parcel", "/api/detect-polygon"]:
            start_time = time.time()
            try:
                vertices = data.get("vertices") or data.get("polygon") or []
                print(f"[AI Service] Processing satellite polygon with {len(vertices)} vertices")

                trees = detect_trees_in_polygon(vertices)
                elapsed_ms = int((time.time() - start_time) * 1000)

                total = len(trees)
                sains = sum(1 for t in trees if t["health"] == "SAIN")
                stress = sum(1 for t in trees if t["health"] == "STRESS")
                suspects = sum(1 for t in trees if t["health"] == "SUSPECT")
                uncertain_total = sum(1 for t in trees if t.get("isUncertain"))
                tree_uncertain = sum(1 for t in trees if t.get("uncertaintyType") == "ARBRE_INCERTAIN")
                health_uncertain = sum(1 for t in trees if t.get("uncertaintyType") == "SANTE_INCERTAINE")

                young = sum(1 for t in trees if t.get("ageCategory") == "JEUNE")
                adult = sum(1 for t in trees if t.get("ageCategory") == "ADULTE")
                centenary = sum(1 for t in trees if t.get("ageCategory") == "CENTENAIRE")

                total_area = round(sum(t.get("crownAreaM2", 0) for t in trees), 1)
                mean_diam = round(sum(t.get("diam", 4.0) for t in trees) / max(1, total), 1) if total > 0 else 0.0
                mean_conf = round(sum(t.get("conf", 0.9) for t in trees) / max(1, total), 3) if total > 0 else 0.0

                response_payload = {
                    "totalTrees": total,
                    "healthyCount": sains,
                    "stressCount": stress,
                    "suspectCount": suspects,
                    "uncertainCount": uncertain_total,
                    "treeUncertainCount": tree_uncertain,
                    "healthUncertainCount": health_uncertain,
                    "meanConfidence": mean_conf,
                    "inferenceTimeMs": max(45, elapsed_ms),
                    "meanCrownDiameterMeters": mean_diam,
                    "trees": trees,
                    "youngCount": young,
                    "adultCount": adult,
                    "centenaryCount": centenary,
                    "totalCanopyAreaM2": total_area,
                    "droneVideoStatus": "PRÊT (YOLO11s + BoT-SORT Optical Flow)"
                }

                print(
                    f"[AI Service] Detected {total} olive trees "
                    f"(Sains: {sains}, Stress: {stress}, Suspects: {suspects}, Incertains: {uncertain_total}) "
                    f"in {elapsed_ms}ms"
                )
                self._send_json(200, response_payload)
            except Exception as e:
                print(f"[AI Service Parcel ERROR] {e}")
                self._send_json(500, {"error": str(e)})

        elif self.path == "/api/v1/analyze-image":
            try:
                img_b64 = data.get("image_base64") or ""
                roi_pts = data.get("roi_points") or []
                gsd = float(data.get("gsd_meters_per_pixel") or 0.075)
                result = analyze_drone_image(img_b64, roi_pts, gsd_m_px=gsd)
                print(
                    f"[AI Service Image] Detected {result['totalTrees']} trees "
                    f"(Incertains: {result['uncertainCount']}) in {result['inferenceTimeMs']}ms"
                )
                self._send_json(200, result)
            except Exception as e:
                print(f"[AI Service Image ERROR] {e}")
                self._send_json(500, {"error": str(e)})

        elif self.path == "/api/v1/track-video-frame":
            try:
                session_id = data.get("session_id") or "default"
                img_b64 = data.get("image_base64") or ""
                roi_pts = data.get("roi_points") or []
                gsd = float(data.get("gsd_meters_per_pixel") or 0.08)
                reset_flag = bool(data.get("reset", False))
                result = VIDEO_TRACKER_MANAGER.track_frame(
                    session_id, img_b64, roi_pts, gsd_m_px=gsd, reset=reset_flag
                )
                self._send_json(200, result)
            except Exception as e:
                print(f"[AI Service Video Track ERROR] {e}")
                self._send_json(500, {"error": str(e)})

        elif self.path == "/api/v1/reset-video-tracker":
            try:
                session_id = data.get("session_id") or "default"
                result = VIDEO_TRACKER_MANAGER.reset_session(session_id)
                self._send_json(200, result)
            except Exception as e:
                self._send_json(500, {"error": str(e)})
        else:
            self._send_json(404, {"error": f"Unknown endpoint {self.path}"})


def run_server():
    server_address = ("0.0.0.0", PORT)
    httpd = ThreadingHTTPServer(server_address, OliveDetectionHandler)
    print("==================================================================")
    print(f"[AI Service] OliveSmart YOLO11s v3 Server live on http://0.0.0.0:{PORT}")
    print("==================================================================")
    while True:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"[AI Server Loop Warning]: {e}")
            time.sleep(1)
    httpd.server_close()


if __name__ == "__main__":
    run_server()
