"""Worker RabbitMQ (AMQP 0-9-1) pour le traitement asynchrone OliveSmart.

Decouple la passerelle Spring Boot (:8080) des traitements lourds (tuiles Z19,
images haute resolution 5472x3648, suivi video) via un Direct Exchange,
des files durables et une Dead-Letter Queue (dlq.errors).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import time
from typing import Any

from ai_payload_utils import build_parcel_summary, enrich_drone_image_result, enrich_video_frame_result
from detect_any_polygon import analyze_satellite_polygon
from drone_media_analyzer import VIDEO_TRACKER_MANAGER, analyze_drone_image
from model_registry import ModelUnavailableError
from satellite_coverage import CoverageError

EXCHANGE_NAME = "olive.analysis.exchange"
DLX_NAME = "olive.dlx"
DLQ_NAME = "dlq.errors"
EVENTS_ROUTING_KEY = "olive.analysis.completed"
EVENTS_QUEUE = "analysis.events.q"

ROUTING_QUEUES = {
    "olive.satellite.parcel": "satellite.parcel.q",
    "olive.drone.image": "drone.image.q",
    "olive.drone.video": "drone.video.q",
}


def pika_available() -> bool:
    """Retourne True si pika est installe dans l'environnement."""
    return importlib.util.find_spec("pika") is not None


def declare_topology(channel: Any) -> None:
    """Declare l'exchange, la Dead-Letter Queue, les files metier et la file d'evenements."""
    channel.exchange_declare(exchange=DLX_NAME, exchange_type="direct", durable=True)
    channel.queue_declare(queue=DLQ_NAME, durable=True)
    channel.queue_bind(queue=DLQ_NAME, exchange=DLX_NAME, routing_key=DLQ_NAME)

    channel.exchange_declare(exchange=EXCHANGE_NAME, exchange_type="direct", durable=True)
    for routing_key, queue_name in ROUTING_QUEUES.items():
        channel.queue_declare(
            queue=queue_name,
            durable=True,
            arguments={
                "x-dead-letter-exchange": DLX_NAME,
                "x-dead-letter-routing-key": DLQ_NAME,
            },
        )
        channel.queue_bind(queue=queue_name, exchange=EXCHANGE_NAME, routing_key=routing_key)

    channel.queue_declare(queue=EVENTS_QUEUE, durable=True)
    channel.queue_bind(queue=EVENTS_QUEUE, exchange=EXCHANGE_NAME, routing_key=EVENTS_ROUTING_KEY)


def process_analysis_message(routing_key: str, payload_bytes: bytes | str) -> dict[str, Any]:
    """Execute de facon pure la logique metier d'un message AMQP entrant."""
    t0 = time.perf_counter()
    raw = payload_bytes.decode("utf-8") if isinstance(payload_bytes, (bytes, bytearray)) else str(payload_bytes)
    body = json.loads(raw)
    if not isinstance(body, dict):
        raise ValueError("Payload JSON doit etre un objet.")

    if routing_key == "olive.satellite.parcel":
        vertices = body.get("vertices")
        if not vertices:
            raise ValueError("Champ 'vertices' manquant pour olive.satellite.parcel.")
        analysis = analyze_satellite_polygon(vertices)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return build_parcel_summary(analysis, elapsed_ms=elapsed_ms)

    if routing_key == "olive.drone.image":
        image_b64 = body.get("image") or body.get("imageBase64") or body.get("image_base64")
        if not image_b64:
            raise ValueError("Champ 'image' manquant pour olive.drone.image.")
        detector = str(body.get("detector", "standard"))
        raw_res = analyze_drone_image(
            image_b64,
            roi_points=body.get("roi") or body.get("roi_points"),
            gsd_m_px=float(body.get("gsdMPerPx", body.get("gsd_meters_per_pixel", 0.075))),
            detector=detector,
        )
        return enrich_drone_image_result(raw_res, detector=detector)

    if routing_key == "olive.drone.video":
        image_b64 = body.get("image") or body.get("frameBase64") or body.get("image_base64")
        if not image_b64:
            raise ValueError("Champ 'image' manquant pour olive.drone.video.")
        detector = str(body.get("detector", "standard"))
        raw_res = VIDEO_TRACKER_MANAGER.track_frame(
            session_id=str(body.get("sessionId", body.get("session_id", "amqp-default"))),
            image_b64=image_b64,
            roi_points=body.get("roi") or body.get("roi_points"),
            gsd_m_px=float(body.get("gsdMPerPx", body.get("gsd_meters_per_pixel", 0.08))),
            reset=bool(body.get("reset", False)),
            detector=detector,
        )
        return enrich_video_frame_result(raw_res, detector=detector)

    raise ValueError(f"Routing key inconnue: {routing_key}")


def _error_payload(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, CoverageError):
        return {"error": str(exc), "analysisStatus": "NOT_ANALYZED", "coverage": exc.coverage}
    if isinstance(exc, ModelUnavailableError):
        return {"error": str(exc), "code": "MODEL_UNAVAILABLE", "analysisStatus": "NOT_ANALYZED"}
    return {"error": str(exc), "analysisStatus": "NOT_ANALYZED"}


def run_worker(amqp_url: str | None = None) -> None:
    """Demarre la boucle de consommation RabbitMQ (prefetch_count=1)."""
    if not pika_available():
        raise RuntimeError("Le package 'pika' est requis pour lancer le worker RabbitMQ.")
    pika = importlib.import_module("pika")
    url = amqp_url or os.environ.get("RABBITMQ_URL", "amqp://olivesmart:olivesmart@127.0.0.1:5672/%2F")
    params = pika.URLParameters(url)
    connection = pika.BlockingConnection(params)
    channel = connection.channel()
    declare_topology(channel)
    channel.basic_qos(prefetch_count=1)
    print(f"[RabbitMQ Worker] Connected and consuming queues: {list(ROUTING_QUEUES.values())}")

    def _on_message(ch: Any, method: Any, properties: Any, body: bytes) -> None:
        try:
            result = process_analysis_message(method.routing_key, body)
            if getattr(properties, "reply_to", None):
                ch.basic_publish(
                    exchange="",
                    routing_key=properties.reply_to,
                    properties=pika.BasicProperties(
                        correlation_id=getattr(properties, "correlation_id", None),
                        content_type="application/json",
                    ),
                    body=json.dumps(result, ensure_ascii=False).encode("utf-8"),
                )
            ch.basic_ack(delivery_tag=method.delivery_tag)
            print(f"[RabbitMQ Worker] Processed {method.routing_key} (trees={result.get('totalTrees', 0)})")
        except Exception as exc:  # noqa: BLE001
            print(f"[RabbitMQ Worker ERROR] {method.routing_key}: {exc}")
            if getattr(properties, "reply_to", None):
                ch.basic_publish(
                    exchange="",
                    routing_key=properties.reply_to,
                    properties=pika.BasicProperties(
                        correlation_id=getattr(properties, "correlation_id", None),
                        content_type="application/json",
                    ),
                    body=json.dumps(_error_payload(exc), ensure_ascii=False).encode("utf-8"),
                )
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

    for queue_name in ROUTING_QUEUES.values():
        channel.basic_consume(queue=queue_name, on_message_callback=_on_message, auto_ack=False)
    channel.start_consuming()


if __name__ == "__main__":
    run_worker()
