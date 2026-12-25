"""Serveur gRPC haute performance pour l'inference AI OliveSmart.

Remplace les echanges REST+JSON+Base64 par HTTP/2 + Protobuf binaire
entre la passerelle Spring Boot (:8080) et le moteur IA Python (:50051).
"""

from __future__ import annotations

import base64
from concurrent import futures
import importlib
import importlib.util
import json
import os
import time
from typing import Any, Iterable

from ai_payload_utils import build_model_metrics_payload, build_parcel_summary
from detect_any_polygon import analyze_satellite_polygon
from drone_media_analyzer import VIDEO_TRACKER_MANAGER, analyze_drone_image
from model_registry import (
    ModelUnavailableError,
    experimental_drone_v2_metadata,
    experimental_olive_metadata,
    experimental_tree_metadata,
    model_metadata,
)
from satellite_coverage import CoverageError

DEFAULT_GRPC_PORT = int(os.environ.get("OLIVESMART_GRPC_PORT", "50051"))
MAX_MESSAGE_BYTES = 32 * 1024 * 1024


def grpc_available() -> bool:
    """Retourne True si grpcio est installe dans l'environnement Python."""
    return importlib.util.find_spec("grpc") is not None


def _normalize_vertices(vertices: Iterable[Any]) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for v in vertices or []:
        if isinstance(v, dict):
            out.append({"lat": float(v["lat"]), "lng": float(v["lng"])})
        else:
            out.append({"lat": float(v.lat), "lng": float(v.lng)})
    return out


def _normalize_roi(roi_points: Iterable[Any] | None) -> list[dict[str, float]] | None:
    if not roi_points:
        return None
    out: list[dict[str, float]] = []
    for pt in roi_points:
        if isinstance(pt, dict):
            out.append({"x": float(pt["x"]), "y": float(pt["y"])})
        elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
            out.append({"x": float(pt[0]), "y": float(pt[1])})
        else:
            out.append({"x": float(pt.x), "y": float(pt.y)})
    return out or None


def _bytes_to_b64(raw_bytes: bytes) -> str:
    if not raw_bytes:
        raise ValueError("Charge binaire image vide.")
    return base64.b64encode(raw_bytes).decode("ascii")


def _count_health(items: list[dict[str, Any]]) -> tuple[int, int, int]:
    sain = sum(1 for t in items if str(t.get("health", "")).upper() == "SAIN")
    stress = sum(1 for t in items if str(t.get("health", "")).upper() == "STRESS")
    suspect = sum(1 for t in items if str(t.get("health", "")).upper() == "SUSPECT")
    return sain, stress, suspect


class OliveInferenceServicer:
    """Implementation metier compatible gRPC et appels internes directs."""

    def analyze_satellite_parcel(
        self, vertices: Iterable[Any], parcel_id: str = "default"
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        norm_vertices = _normalize_vertices(vertices)
        result = analyze_satellite_polygon(norm_vertices)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        payload = build_parcel_summary(result, elapsed_ms=elapsed_ms)
        trees = payload["trees"]
        sain, stress, suspect = _count_health(trees)
        return {
            "parcel_id": parcel_id,
            "total_trees": len(trees),
            "sain_count": sain,
            "stress_count": stress,
            "suspect_count": suspect,
            "trees": trees,
            "coverage": payload["coverage"],
            "payload": payload,
        }

    def analyze_drone_image_bytes(
        self,
        image_bytes: bytes,
        roi_points: Iterable[Any] | None = None,
        gsd_m_px: float = 0.075,
        detector: str = "kaggle_otd",
        request_id: str = "",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        image_b64 = _bytes_to_b64(image_bytes)
        res = analyze_drone_image(
            image_b64,
            roi_points=_normalize_roi(roi_points),
            gsd_m_px=float(gsd_m_px or 0.075),
            detector=detector or "kaggle_otd",
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trees = res.get("trees", [])
        return {
            "request_id": request_id,
            "total_trees": len(trees),
            "inference_ms": res.get("inferenceMs", elapsed_ms),
            "model_version": str(res.get("modelVersion", res.get("detector", detector))),
            "trees": trees,
            "summary": res,
        }

    def track_video_frame_bytes(
        self,
        session_id: str,
        frame_bytes: bytes,
        roi_points: Iterable[Any] | None = None,
        gsd_m_px: float = 0.08,
        reset: bool = False,
        detector: str = "experimental_v2",
        frame_index: int = 0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        frame_b64 = _bytes_to_b64(frame_bytes)
        res = VIDEO_TRACKER_MANAGER.track_frame(
            session_id=session_id or "default-stream",
            image_b64=frame_b64,
            roi_points=_normalize_roi(roi_points),
            gsd_m_px=float(gsd_m_px or 0.08),
            reset=bool(reset),
            detector=detector or "experimental_v2",
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tracks = res.get("tracks", res.get("trees", []))
        sain, stress, suspect = _count_health(tracks)
        return {
            "session_id": session_id,
            "frame_index": int(frame_index),
            "in_frame_count": int(res.get("inFrameCount", len(tracks))),
            "unique_tracks_total": int(res.get("uniqueCount", res.get("totalUniqueTrees", len(tracks)))),
            "sain_count": sain,
            "stress_count": stress,
            "suspect_count": suspect,
            "inference_ms": res.get("inferenceMs", elapsed_ms),
            "tracks": tracks,
            "payload": res,
        }

    def get_model_metrics(self, domain: str = "", include_experimental: bool = True) -> dict[str, Any]:
        available, meta = build_model_metrics_payload(
            domain=domain,
            include_experimental=include_experimental,
            model_metadata_fn=model_metadata,
        )
        if not available and not domain:
            raise ModelUnavailableError("Aucun modele verifiable disponible dans le registre")
        return meta


def _tree_to_proto(pb2: Any, tree: dict[str, Any]) -> Any:
    lat = tree.get("lat")
    lng = tree.get("lng")
    x_val = float(tree.get("x") if tree.get("x") is not None else (lng or 0.0))
    y_val = float(tree.get("y") if tree.get("y") is not None else (lat or 0.0))
    raw_box = tree.get("box") or tree.get("bbox") or []
    bbox = [float(v) for v in raw_box[:4]]
    return pb2.TreeDetection(
        id=int(tree.get("id") or 0),
        health=str(tree.get("health") or tree.get("healthStatus") or "SAIN"),
        species=str(tree.get("species") or "Olive_Tree"),
        confidence=float(tree.get("confidence") or tree.get("conf") or 0.0),
        x=x_val,
        y=y_val,
        radius=float(tree.get("crownDiameterMeters") or tree.get("diam") or 0.0) / 2.0,
        uncertain=bool(tree.get("isUncertain") or (tree.get("uncertaintyType") == "ARBRE_INCERTAIN")),
        health_uncertain=bool(tree.get("uncertaintyType") == "SANTE_INCERTAINE"),
        bbox=bbox,
        track_id=int(tree.get("trackId") or tree.get("track_id") or 0),
    )


def _abort_with_domain_error(context: Any, grpc: Any, exc: Exception, domain: str = "satellite") -> None:
    if isinstance(exc, CoverageError):
        payload = {"error": str(exc), "analysisStatus": "NOT_ANALYZED", "coverage": exc.coverage}
        context.abort(grpc.StatusCode.FAILED_PRECONDITION, json.dumps(payload, ensure_ascii=False))
    if isinstance(exc, ModelUnavailableError):
        payload = {
            "error": str(exc),
            "code": "MODEL_UNAVAILABLE",
            "domain": domain,
            "analysisStatus": "NOT_ANALYZED",
        }
        context.abort(grpc.StatusCode.UNAVAILABLE, json.dumps(payload, ensure_ascii=False))
    if isinstance(exc, ValueError):
        payload = {"error": str(exc), "analysisStatus": "NOT_ANALYZED"}
        context.abort(grpc.StatusCode.INVALID_ARGUMENT, json.dumps(payload, ensure_ascii=False))
    payload = {"error": str(exc), "analysisStatus": "NOT_ANALYZED"}
    context.abort(grpc.StatusCode.INTERNAL, json.dumps(payload, ensure_ascii=False))


def start_grpc_server(port: int = DEFAULT_GRPC_PORT, max_workers: int = 4, host: str = "[::]") -> Any:
    """Cree, demarre et retourne le serveur gRPC sur port HTTP/2 sans bloquer l'appelant."""
    if not grpc_available():
        raise RuntimeError(
            "Le package 'grpcio' est requis pour lancer le serveur gRPC (:50051)."
        )
    grpc = importlib.import_module("grpc")
    try:
        pb2 = importlib.import_module("olive_inference_pb2")
        pb2_grpc = importlib.import_module("olive_inference_pb2_grpc")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Stubs gRPC absents. Generez-les avec: "
            "python -m grpc_tools.protoc -I proto --python_out=. --grpc_python_out=. proto/olive_inference.proto"
        ) from exc

    core = OliveInferenceServicer()

    class _ProtoAdapter(pb2_grpc.OliveInferenceServiceServicer):
        def AnalyzeSatelliteParcel(self, request: Any, context: Any) -> Any:
            try:
                out = core.analyze_satellite_parcel(request.vertices, parcel_id=request.parcel_id)
                trees_proto = [_tree_to_proto(pb2, t) for t in out["trees"]]
                return pb2.SatelliteParcelResponse(
                    parcel_id=out["parcel_id"],
                    total_trees=out["total_trees"],
                    sain_count=out["sain_count"],
                    stress_count=out["stress_count"],
                    suspect_count=out["suspect_count"],
                    trees=trees_proto,
                    coverage_json=json.dumps(out["coverage"], ensure_ascii=False),
                    payload_json=json.dumps(out["payload"], ensure_ascii=False),
                )
            except Exception as exc:  # noqa: BLE001
                _abort_with_domain_error(context, grpc, exc, domain="satellite")

        def AnalyzeDroneImage(self, request: Any, context: Any) -> Any:
            try:
                out = core.analyze_drone_image_bytes(
                    request.image_bytes,
                    roi_points=request.roi_points,
                    gsd_m_px=request.gsd_m_px or 0.075,
                    detector=request.detector or "standard",
                    request_id=request.request_id,
                )
                trees_proto = [_tree_to_proto(pb2, t) for t in out["trees"]]
                return pb2.DroneImageResponse(
                    request_id=out["request_id"],
                    total_trees=out["total_trees"],
                    inference_ms=float(out["inference_ms"]),
                    model_version=out["model_version"],
                    trees=trees_proto,
                    summary_json=json.dumps(out["summary"], ensure_ascii=False),
                )
            except Exception as exc:  # noqa: BLE001
                _abort_with_domain_error(context, grpc, exc, domain="drone")

        def StreamVideoTracking(self, request_iterator: Any, context: Any) -> Any:
            for req in request_iterator:
                out = core.track_video_frame_bytes(
                    session_id=req.session_id,
                    frame_bytes=req.frame_bytes,
                    roi_points=req.roi_points,
                    gsd_m_px=req.gsd_m_px or 0.08,
                    reset=req.reset,
                    detector=req.detector or "standard",
                    frame_index=req.frame_index,
                )
                trees_proto = [_tree_to_proto(pb2, t) for t in out["tracks"]]
                yield pb2.VideoFrameResponse(
                    session_id=out["session_id"],
                    frame_index=out["frame_index"],
                    in_frame_count=out["in_frame_count"],
                    unique_tracks_total=out["unique_tracks_total"],
                    sain_count=out["sain_count"],
                    stress_count=out["stress_count"],
                    suspect_count=out["suspect_count"],
                    inference_ms=float(out["inference_ms"]),
                    tracks=trees_proto,
                    payload_json=json.dumps(out["payload"], ensure_ascii=False),
                )

        def GetModelMetrics(self, request: Any, context: Any) -> Any:
            try:
                meta = core.get_model_metrics(request.domain, include_experimental=False)
                return pb2.ModelMetricsResponse(metadata_json=json.dumps(meta, ensure_ascii=False))
            except Exception as exc:  # noqa: BLE001
                _abort_with_domain_error(context, grpc, exc, domain=request.domain or "satellite")

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        options=[
            ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
        ],
    )
    pb2_grpc.add_OliveInferenceServiceServicer_to_server(_ProtoAdapter(), server)
    bound_port = server.add_insecure_port(f"{host}:{port}")
    server.bound_port = bound_port
    server.start()
    print(f"[AI Service gRPC] Listening on port {bound_port}")
    return server


def serve(port: int = DEFAULT_GRPC_PORT, max_workers: int = 4) -> None:
    """Demarre le serveur gRPC sur port HTTP/2 et attend son arret."""
    server = start_grpc_server(port=port, max_workers=max_workers)
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
