import json
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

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

PORT = 8000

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
                "modelStatus": "See /api/v1/model-metrics; server UP does not imply model readiness",
                "capabilities": ["satellite_sahi", "drone_image", "drone_video_optical_flow",
                                 "experimental_tree_image", "experimental_olive_image",
                                 "experimental_drone_v2_image", "dual_uncertainty"]
            })
        elif self.path in ["/api/v1/model-metrics", "/v1/models", "/models"]:
            models = {}
            available = False
            for domain in ("satellite", "drone"):
                try:
                    models[domain] = model_metadata(domain)
                    available = True
                except ModelUnavailableError as exc:
                    models[domain] = {"status": "MODEL_UNAVAILABLE", "error": str(exc)}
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
                trees, coverage = analysis["trees"], analysis["coverage"]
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
                    "inferenceTimeMs": elapsed_ms,
                    "analysisStatus": "COMPLETE",
                    "coverage": coverage,
                    "model": model_metadata("satellite"),
                    "healthWarning": HEALTH_WARNING,
                    "meanCrownDiameterMeters": mean_diam,
                    "trees": trees,
                    "youngCount": young,
                    "adultCount": adult,
                    "centenaryCount": centenary,
                    "totalCanopyAreaM2": total_area,
                    "droneVideoStatus": "Voir /api/v1/track-video-frame (RANSAC Optical Flow + IoU)"
                }

                print(
                    f"[AI Service] Detected {total} olive trees "
                    f"(Sains: {sains}, Stress: {stress}, Suspects: {suspects}, Incertains: {uncertain_total}) "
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
                result = analyze_drone_image(img_b64, roi_pts, gsd_m_px=gsd, detector=detector)
                if detector == "experimental_v2":
                    model = {
                        **experimental_drone_v2_metadata(),
                        "imageWarning": "Modèle Kaggle Drone v2 (tuiles 1440 px) validé en intra-ferme à Meknès ; résultats externes à vérifier.",
                    }
                elif detector == "kaggle_otd":
                    model = {
                        **experimental_tree_metadata(),
                        "imageWarning": "Modèle Kaggle OTD (olivesmart-experiments-gpu, n640_flight) ; classe générique tree, santé = proxy RGB.",
                    }
                elif detector == "kaggle_olive_v1":
                    model = {
                        **experimental_olive_metadata(),
                        "imageWarning": "Modèle Kaggle Meknès v1 (tuiles 960 px) validé intra-ferme à Meknès ; résultats externes à vérifier.",
                    }
                else:
                    model = {
                        **model_metadata("drone"),
                        "imageWarning": "Modèle Kaggle V3 Unifié (YOLO11s OTD + Meknès + vidéo) ; tuilage 1440 px sur orthophotos et passe 640 px sur OTD.",
                    }
                result.update(model=model, healthWarning=HEALTH_WARNING,
                              analysisStatus="COMPLETE")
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
                result = VIDEO_TRACKER_MANAGER.track_frame(
                    session_id, img_b64, roi_pts, gsd_m_px=gsd, reset=reset_flag, detector=detector
                )
                model = (experimental_drone_v2_metadata() if detector == "experimental_v2"
                         else model_metadata("drone"))
                if detector == "experimental_v2":
                    model = {**model, "videoInference": {"mode": "whole_frame", "imgsz": 640,
                             "confidence": 0.45, "iou": 0.5},
                             "videoWarning": "Expérimental : seuil choisi sur images simulées, non validé sur vidéo réelle."}
                else:
                    model = {**model, "videoInference": {"mode": "whole_frame", "imgsz": 416,
                             "maxDim": 480, "confidence": 0.35, "iou": 0.5},
                             "videoWarning": "Kaggle V3 Unifié (OTD + Meknès + augmentations vidéo/obliques, AP50 0.960 sur frames simulées)."}
                result.update(model=model, healthWarning=HEALTH_WARNING,
                              countingWarning="Track IDs may fragment during drone motion; unique count is not field-validated")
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
            from drone_media_analyzer import get_drone_model, get_health_model

            drone_m = get_drone_model()
            if drone_m is not None:
                drone_m.predict(np.zeros((416, 416, 3), dtype=np.uint8), imgsz=416, conf=0.35, verbose=False)
            health_m = get_health_model()
            if health_m is not None:
                health_m.predict(np.zeros((128, 128, 3), dtype=np.uint8), imgsz=128, verbose=False)
            print(f"[AI Service] CPU warmup complete (torch threads={torch.get_num_threads()})")
        except Exception as exc:
            print(f"[AI Service] Warmup skipped: {exc}")

    threading.Thread(target=_warmup, name="olivesmart-cpu-warmup", daemon=True).start()


def run_server():
    _configure_cpu_and_warmup_async()
    server_address = ("0.0.0.0", PORT)
    httpd = ThreadingHTTPServer(server_address, OliveDetectionHandler)
    print("==================================================================")
    print(f"[AI Service] OliveSmart Server listening on port {PORT}")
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
