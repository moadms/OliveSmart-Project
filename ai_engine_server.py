import gzip
import json
import os
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import grpc_ai_service
from ai_payload_utils import (
    build_model_metrics_payload,
    build_parcel_summary,
    enrich_drone_image_result,
    enrich_video_frame_result,
)
from detect_any_polygon import analyze_satellite_polygon
from drone_media_analyzer import analyze_drone_image, VIDEO_TRACKER_MANAGER
from experimental_tree_detector import detect_experimental_trees
from experimental_olive_detector import detect_experimental_drone_v2, detect_experimental_olives
from model_registry import (
    experimental_drone_v2_metadata,
    experimental_olive_metadata,
    experimental_tree_metadata,
    model_metadata,
    ModelUnavailableError,
    HEALTH_WARNING,
)
from satellite_coverage import CoverageError

PORT = int(os.environ.get("PORT", "8000"))
GRPC_PORT = int(os.environ.get("OLIVESMART_GRPC_PORT", "50051"))
GRPC_ENABLED = os.environ.get("OLIVESMART_GRPC_ENABLED", "true").lower() not in ("0", "false", "no")
_ACTIVE_GRPC_SERVER = None
_METRICS_START_TIME = time.time()
_METRICS_COUNTS = {"requests_total": 0, "inferences_total": 0, "errors_total": 0}

# Lambdas resolve module globals at call time so each lane stays independently replaceable.
EXPERIMENTAL_MODELS = {
    "/api/v1/experimental/tree-model": ("experimental_tree", lambda: experimental_tree_metadata()),
    "/api/v1/experimental/olive-model": ("experimental_olive", lambda: experimental_olive_metadata()),
    "/api/v1/experimental/drone-v2-model": (
        "experimental_drone_v2", lambda: experimental_drone_v2_metadata()),
}
EXPERIMENTAL_DETECTIONS = {
    "/api/v1/experimental/tree-detection": ("experimental_tree", lambda image: detect_experimental_trees(image)),
    "/api/v1/experimental/olive-detection": ("experimental_olive", lambda image: detect_experimental_olives(image)),
    "/api/v1/experimental/drone-v2-detection": (
        "experimental_drone_v2", lambda image: detect_experimental_drone_v2(image)),
}


class OliveDetectionHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        accept_enc = (self.headers.get("Accept-Encoding") or "").lower()
        use_gzip = "gzip" in accept_enc and len(body) >= 1024
        if use_gzip:
            body = gzip.compress(body, compresslevel=5)
        req_t0 = getattr(self, "_req_t0", None)
        dur_ms = ((time.perf_counter() - req_t0) * 1000.0) if req_t0 is not None else 0.0
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Vary", "Accept-Encoding")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Server-Timing", f"ai-engine;dur={dur_ms:.1f}")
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
        self.send_header("Content-Length", "0")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        self._req_t0 = time.perf_counter()
        _METRICS_COUNTS["requests_total"] += 1
        if self.path == "/metrics":
            uptime = max(0.0, time.time() - _METRICS_START_TIME)
            lines = [
                "# HELP olivesmart_ai_uptime_seconds AI Engine process uptime in seconds",
                "# TYPE olivesmart_ai_uptime_seconds gauge",
                f"olivesmart_ai_uptime_seconds {uptime:.2f}",
                "# HELP olivesmart_ai_requests_total Total HTTP requests handled by AI Engine",
                "# TYPE olivesmart_ai_requests_total counter",
                f"olivesmart_ai_requests_total {_METRICS_COUNTS['requests_total']}",
                "# HELP olivesmart_ai_inferences_total Total inference POST requests handled",
                "# TYPE olivesmart_ai_inferences_total counter",
                f"olivesmart_ai_inferences_total {_METRICS_COUNTS['inferences_total']}",
                "# HELP olivesmart_ai_errors_total Total inference errors",
                "# TYPE olivesmart_ai_errors_total counter",
                f"olivesmart_ai_errors_total {_METRICS_COUNTS['errors_total']}",
                "# HELP olivesmart_ai_grpc_enabled Whether gRPC server is active (1=yes, 0=no)",
                "# TYPE olivesmart_ai_grpc_enabled gauge",
                f"olivesmart_ai_grpc_enabled {1 if _ACTIVE_GRPC_SERVER is not None else 0}",
            ]
            body = ("\n".join(lines) + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            self._send_json(200, {
                "status": "UP",
                "modelStatus": "See /api/v1/model-metrics; server UP does not imply model readiness",
                "grpc": {
                    "enabled": _ACTIVE_GRPC_SERVER is not None,
                    "port": GRPC_PORT if _ACTIVE_GRPC_SERVER is not None else None,
                },
                "capabilities": ["satellite_sahi", "drone_image", "drone_video_optical_flow",
                                 "experimental_tree_image", "experimental_olive_image",
                                 "experimental_drone_v2_image", "dual_uncertainty", "grpc_protobuf"]
            })
        elif self.path in ["/api/v1/model-metrics", "/v1/models", "/models"]:
            available, models = build_model_metrics_payload(
                include_experimental=False,
                model_metadata_fn=model_metadata,
            )
            self._send_json(200 if available else 503, models)
        elif self.path in EXPERIMENTAL_MODELS:
            domain, metadata = EXPERIMENTAL_MODELS[self.path]
            try:
                self._send_json(200, metadata())
            except ModelUnavailableError as exc:
                self._send_json(503, {
                    "status": "MODEL_UNAVAILABLE", "code": "MODEL_UNAVAILABLE",
                    "domain": domain, "analysisStatus": "NOT_ANALYZED", "error": str(exc),
                })
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        self._req_t0 = time.perf_counter()
        _METRICS_COUNTS["requests_total"] += 1
        _METRICS_COUNTS["inferences_total"] += 1
        content_length = int(self.headers.get("content-length", self.headers.get("Content-Length", 0)))
        raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"

        try:
            data = json.loads(raw_body.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as json_err:
            self._send_json(400, {"error": f"Invalid JSON: {json_err}", "analysisStatus": "NOT_ANALYZED"})
            return
        if not isinstance(data, dict):
            self._send_json(400, {"error": "Expected a JSON object", "analysisStatus": "NOT_ANALYZED"})
            return

        if self.path in EXPERIMENTAL_DETECTIONS:
            domain, detect = EXPERIMENTAL_DETECTIONS[self.path]
            try:
                image_base64 = data.get("image_base64")
                if not isinstance(image_base64, str) or not image_base64.strip():
                    raise ValueError("image_base64 must be a non-empty string")
                result = detect(image_base64)
                self._send_json(200, result)
            except ModelUnavailableError as exc:
                self._send_json(503, {
                    "error": str(exc),
                    "code": "MODEL_UNAVAILABLE",
                    "domain": domain,
                    "analysisStatus": "NOT_ANALYZED",
                })
            except ValueError as exc:
                self._send_json(400, {"error": str(exc), "analysisStatus": "NOT_ANALYZED"})
            except Exception as exc:
                print(f"[Experimental {domain} detection ERROR] {exc}")
                self._send_json(500, {"error": str(exc), "analysisStatus": "NOT_ANALYZED"})

        elif self.path in ["/api/v1/analyze-parcel", "/api/detect-polygon"]:
            start_time = time.time()
            try:
                vertices = data.get("vertices") or data.get("polygon") or []
                print(f"[AI Service] Processing satellite polygon with {len(vertices)} vertices")

                analysis = analyze_satellite_polygon(vertices)
                elapsed_ms = int((time.time() - start_time) * 1000)
                response_payload = build_parcel_summary(
                    analysis,
                    elapsed_ms=elapsed_ms,
                    satellite_model=model_metadata("satellite"),
                )

                print(
                    f"[AI Service] Detected {response_payload['totalTrees']} olive trees "
                    f"(Sains: {response_payload['healthyCount']}, Stress: {response_payload['stressCount']}, "
                    f"Suspects: {response_payload['suspectCount']}, Incertains: {response_payload['uncertainCount']}) "
                    f"in {elapsed_ms}ms"
                )
                self._send_json(200, response_payload)
            except CoverageError as e:
                self._send_json(422, {"error": str(e), "analysisStatus": "NOT_ANALYZED", "coverage": e.coverage})
            except ModelUnavailableError as e:
                self._send_json(503, {"error": str(e), "code": "MODEL_UNAVAILABLE",
                                      "domain": "satellite", "analysisStatus": "NOT_ANALYZED"})
            except ValueError as e:
                self._send_json(400, {"error": str(e), "analysisStatus": "NOT_ANALYZED"})
            except Exception as e:
                print(f"[AI Service Parcel ERROR] {e}")
                self._send_json(500, {"error": str(e)})

        elif self.path == "/api/v1/analyze-image":
            try:
                img_b64 = data.get("image_base64") or ""
                roi_pts = data.get("roi_points") or []
                gsd = float(data.get("gsd_meters_per_pixel") or 0.075)
                detector = data.get("detector", "standard")
                if detector not in ("standard", "experimental_v2", "kaggle_otd", "kaggle_olive_v1"):
                    raise ValueError("Unknown image detector")
                raw_result = analyze_drone_image(img_b64, roi_pts, gsd_m_px=gsd, detector=detector)
                result = enrich_drone_image_result(raw_result, detector=detector, model_metadata_fn=model_metadata)
                print(
                    f"[AI Service Image] Detected {result['totalTrees']} trees ({detector}, "
                    f"Incertains: {result['uncertainCount']}) in {result['inferenceTimeMs']}ms"
                )
                self._send_json(200, result)
            except ModelUnavailableError as e:
                domain_map = {
                    "experimental_v2": "experimental_drone_v2",
                    "kaggle_otd": "experimental_tree",
                    "kaggle_olive_v1": "experimental_olive",
                }
                domain = domain_map.get(data.get("detector"), "drone")
                self._send_json(503, {"error": str(e), "code": "MODEL_UNAVAILABLE",
                                      "domain": domain, "analysisStatus": "NOT_ANALYZED"})
            except ValueError as e:
                self._send_json(400, {"error": str(e), "analysisStatus": "NOT_ANALYZED"})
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
                detector = data.get("detector", "standard")
                if detector not in ("standard", "experimental_v2"):
                    raise ValueError("Unknown video detector")
                raw_result = VIDEO_TRACKER_MANAGER.track_frame(
                    session_id, img_b64, roi_pts, gsd_m_px=gsd, reset=reset_flag, detector=detector
                )
                result = enrich_video_frame_result(raw_result, detector=detector, model_metadata_fn=model_metadata)
                self._send_json(200, result)
            except ModelUnavailableError as e:
                self._send_json(503, {"error": str(e), "code": "MODEL_UNAVAILABLE",
                                      "domain": "experimental_drone_v2" if data.get("detector") == "experimental_v2" else "drone",
                                      "analysisStatus": "NOT_ANALYZED"})
            except ValueError as e:
                self._send_json(400, {"error": str(e), "analysisStatus": "NOT_ANALYZED"})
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


def _configure_cpu_and_warmup_async():
    import os
    import threading
    import numpy as np
    import torch

    env_threads = os.environ.get("OLIVESMART_TORCH_THREADS")
    if env_threads and env_threads.isdigit():
        torch.set_num_threads(max(1, int(env_threads)))
    else:
        logical_cpus = os.cpu_count() or 2
        if logical_cpus >= 4:
            # Avoid hyper-threading contention during synchronous CPU conv inference
            torch.set_num_threads(max(1, min(4, logical_cpus // 2)))

    def _warmup():
        try:
            from detect_any_polygon import get_yolo_model, get_drone_model

            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            warmed = []
            sat_m = get_yolo_model()
            if sat_m is not None:
                sat_m.predict(dummy, imgsz=640, conf=0.25, verbose=False)
                warmed.append("satellite")
            try:
                from model_registry import load_drone_video_detector

                video_m = load_drone_video_detector()
                if video_m is not None:
                    video_m.predict(np.zeros((416, 416, 3), dtype=np.uint8), imgsz=416, conf=0.35, verbose=False)
                    warmed.append("drone-video")
                drone_m = get_drone_model()
                if drone_m is not None:
                    drone_m.predict(dummy, imgsz=640, conf=0.30, verbose=False)
                    warmed.append("drone")
            except Exception as drone_exc:
                print(f"[AI Service] Drone warmup skipped: {drone_exc}")
            print(f"[AI Service] CPU warmup complete ({', '.join(warmed) or 'none'}, torch threads={torch.get_num_threads()})")
        except Exception as exc:
            print(f"[AI Service] Warmup skipped: {exc}")

    threading.Thread(target=_warmup, name="olivesmart-cpu-warmup", daemon=True).start()


def run_server():
    global _ACTIVE_GRPC_SERVER
    _configure_cpu_and_warmup_async()
    if GRPC_ENABLED and grpc_ai_service.grpc_available():
        try:
            _ACTIVE_GRPC_SERVER = grpc_ai_service.start_grpc_server(port=GRPC_PORT)
        except Exception as exc:  # noqa: BLE001
            print(f"[AI Service gRPC Warning]: {exc}")

    server_address = ("0.0.0.0", PORT)
    httpd = ThreadingHTTPServer(server_address, OliveDetectionHandler)
    print("==================================================================")
    print(f"[AI Service] OliveSmart HTTP Server listening on port {PORT}")
    if _ACTIVE_GRPC_SERVER is not None:
        print(f"[AI Service] OliveSmart gRPC Server listening on port {GRPC_PORT}")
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
    if _ACTIVE_GRPC_SERVER is not None:
        _ACTIVE_GRPC_SERVER.stop(2)


if __name__ == "__main__":
    run_server()
