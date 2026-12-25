"""Shared payload builders and metadata formatters for HTTP, gRPC, and AMQP endpoints."""

from __future__ import annotations

from typing import Any

from model_registry import (
    HEALTH_WARNING,
    ModelUnavailableError,
    experimental_drone_v2_metadata,
    experimental_olive_metadata,
    experimental_tree_metadata,
    model_metadata,
)


def build_parcel_summary(
    analysis: dict[str, Any],
    elapsed_ms: int = 0,
    satellite_model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the canonical OliveSmart satellite parcel response dictionary."""
    trees = list(analysis.get("trees") or [])
    coverage = dict(analysis.get("coverage") or {})
    total = len(trees)

    def _health(tree: dict[str, Any]) -> str:
        return str(tree.get("health") or tree.get("healthStatus") or "").upper()

    sains = sum(1 for t in trees if _health(t) == "SAIN")
    stress = sum(1 for t in trees if _health(t) == "STRESS")
    suspects = sum(1 for t in trees if _health(t) == "SUSPECT")
    uncertain_total = sum(1 for t in trees if t.get("isUncertain"))
    tree_uncertain = sum(1 for t in trees if t.get("uncertaintyType") == "ARBRE_INCERTAIN")
    health_uncertain = sum(1 for t in trees if t.get("uncertaintyType") == "SANTE_INCERTAINE")

    young = sum(1 for t in trees if t.get("ageCategory") == "JEUNE")
    adult = sum(1 for t in trees if t.get("ageCategory") == "ADULTE")
    centenary = sum(1 for t in trees if t.get("ageCategory") == "CENTENAIRE")

    total_area = round(sum(float(t.get("crownAreaM2", 0.0) or 0.0) for t in trees), 1)
    mean_diam = round(sum(float(t.get("diam", t.get("crownDiameterMeters", 4.0)) or 4.0) for t in trees) / total, 1) if total > 0 else 0.0
    mean_conf = round(sum(float(t.get("conf", t.get("confidence", 0.9)) or 0.9) for t in trees) / total, 3) if total > 0 else 0.0

    if satellite_model is None:
        try:
            satellite_model = model_metadata("satellite")
        except ModelUnavailableError:
            satellite_model = {"domain": "satellite", "status": "MODEL_UNAVAILABLE"}

    return {
        "totalTrees": total,
        "healthyCount": sains,
        "stressCount": stress,
        "suspectCount": suspects,
        "uncertainCount": uncertain_total,
        "treeUncertainCount": tree_uncertain,
        "healthUncertainCount": health_uncertain,
        "meanConfidence": mean_conf,
        "inferenceTimeMs": int(elapsed_ms),
        "analysisStatus": "COMPLETE",
        "coverage": coverage,
        "model": satellite_model,
        "healthWarning": HEALTH_WARNING,
        "meanCrownDiameterMeters": mean_diam,
        "trees": trees,
        "youngCount": young,
        "adultCount": adult,
        "centenaryCount": centenary,
        "totalCanopyAreaM2": total_area,
        "droneVideoStatus": "Voir /api/v1/track-video-frame (RANSAC Optical Flow + IoU)",
    }


def enrich_drone_image_result(
    result: dict[str, Any],
    detector: str,
    model_metadata_fn: Any = model_metadata,
) -> dict[str, Any]:
    """Attach verified model metadata and warnings to a drone image result."""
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
            **model_metadata_fn("drone"),
            "imageWarning": "Modèle Kaggle V3 Unifié (YOLO11s OTD + Meknès + vidéo) ; tuilage 1440 px sur orthophotos et passe 640 px sur OTD.",
        }
    enriched = dict(result)
    enriched.update(model=model, healthWarning=HEALTH_WARNING, analysisStatus="COMPLETE")
    return enriched


def enrich_video_frame_result(
    result: dict[str, Any],
    detector: str,
    model_metadata_fn: Any = model_metadata,
) -> dict[str, Any]:
    """Attach verified video inference metadata and warnings to a tracking frame result."""
    if detector == "experimental_v2":
        model = {
            **experimental_drone_v2_metadata(),
            "videoInference": {"mode": "whole_frame", "imgsz": 640, "confidence": 0.45, "iou": 0.5},
            "videoWarning": "Expérimental : seuil choisi sur images simulées, non validé sur vidéo réelle.",
        }
    else:
        model = {
            **model_metadata_fn("drone"),
            "videoInference": {"mode": "whole_frame", "imgsz": 416, "maxDim": 480, "confidence": 0.35, "iou": 0.5},
            "videoWarning": "Kaggle V3 Unifié (OTD + Meknès + augmentations vidéo/obliques, AP50 0.960 sur frames simulées).",
        }
    enriched = dict(result)
    enriched.update(
        model=model,
        healthWarning=HEALTH_WARNING,
        countingWarning="Track IDs may fragment during drone motion; unique count is not field-validated",
    )
    return enriched


def build_model_metrics_payload(
    domain: str = "",
    include_experimental: bool = False,
    model_metadata_fn: Any = model_metadata,
) -> tuple[bool, dict[str, Any]]:
    """Collect active model metadata for REST and gRPC responses."""
    if domain == "experimental_drone_v2":
        return True, experimental_drone_v2_metadata()
    if domain == "experimental_olive":
        return True, experimental_olive_metadata()
    if domain == "experimental_tree":
        return True, experimental_tree_metadata()
    if domain:
        return True, model_metadata_fn(domain)

    models: dict[str, Any] = {}
    available = False
    for name in ("satellite", "drone"):
        try:
            models[name] = model_metadata_fn(name)
            available = True
        except ModelUnavailableError as exc:
            models[name] = {"status": "MODEL_UNAVAILABLE", "error": str(exc)}

    if include_experimental:
        for key, fn in (
            ("experimental_drone_v2", experimental_drone_v2_metadata),
            ("experimental_olive", experimental_olive_metadata),
            ("experimental_tree", experimental_tree_metadata),
        ):
            try:
                models[key] = fn()
            except ModelUnavailableError as exc:
                models[key] = {"status": "MODEL_UNAVAILABLE", "error": str(exc)}

    return available, models
