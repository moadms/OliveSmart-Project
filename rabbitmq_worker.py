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
from typing import Any

from detect_any_polygon import analyze_satellite_polygon
from drone_media_analyzer import VIDEO_TRACKER_MANAGER, analyze_drone_image

EXCHANGE_NAME = "olive.analysis.exchange"
DLX_NAME = "olive.dlx"
DLQ_NAME = "dlq.errors"

ROUTING_QUEUES = {
    "olive.satellite.parcel": "satellite.parcel.q",
    "olive.drone.image": "drone.image.q",
    "olive.drone.video": "drone.video.q",
}


def pika_available() -> bool:
    """Retourne True si pika est installe dans l'environnement."""
    return importlib.util.find_spec("pika") is not None


def declare_topology(channel: Any) -> None:
    """Declare l'exchange, la Dead-Letter Queue et les files metier durables."""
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


def process_analysis_message(routing_key: str, payload_bytes: bytes | str) -> dict[str, Any]:
    """Execute de facon pure la logique metier d'un message AMQP entrant."""
    raw = payload_bytes.decode("utf-8") if isinstance(payload_bytes, (bytes, bytearray)) else str(payload_bytes)
    body = json.loads(raw)
    if not isinstance(body, dict):
        raise ValueError("Payload JSON doit etre un objet.")

    if routing_key == "olive.satellite.parcel":
        vertices = body.get("vertices")
        if not vertices:
            raise ValueError("Champ 'vertices' manquant pour olive.satellite.parcel.")
        return analyze_satellite_polygon(vertices)

    if routing_key == "olive.drone.image":
        image_b64 = body.get("image") or body.get("imageBase64")
        if not image_b64:
            raise ValueError("Champ 'image' manquant pour olive.drone.image.")
        return analyze_drone_image(
            image_b64,
            roi_points=body.get("roi"),
            gsd_m_px=float(body.get("gsdMPerPx", 0.075)),
            detector=str(body.get("detector", "kaggle_otd")),
        )

    if routing_key == "olive.drone.video":
        image_b64 = body.get("image") or body.get("frameBase64")
        if not image_b64:
            raise ValueError("Champ 'image' manquant pour olive.drone.video.")
        return VIDEO_TRACKER_MANAGER.track_frame(
            session_id=str(body.get("sessionId", "amqp-default")),
            image_b64=image_b64,
            roi_points=body.get("roi"),
            gsd_m_px=float(body.get("gsdMPerPx", 0.08)),
            reset=bool(body.get("reset", False)),
            detector=str(body.get("detector", "experimental_v2")),
        )

    raise ValueError(f"Routing key inconnue: {routing_key}")


def run_worker(amqp_url: str | None = None) -> None:
    """Demarre la boucle de consommation RabbitMQ (prefetch_count=1)."""
    if not pika_available():
        raise RuntimeError("Le package 'pika' est requis pour lancer le worker RabbitMQ.")
    pika = importlib.import_module("pika")
    url = amqp_url or os.environ.get("RABBITMQ_URL", "amqp://olivesmart:olivesmart@rabbitmq:5672/%2F")
    params = pika.URLParameters(url)
    connection = pika.BlockingConnection(params)
    channel = connection.channel()
    declare_topology(channel)
    channel.basic_qos(prefetch_count=1)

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
                    body=json.dumps(result).encode("utf-8"),
                )
            ch.basic_ack(delivery_tag=method.delivery_tag)
        except Exception as exc:  # noqa: BLE001
            if getattr(properties, "reply_to", None):
                ch.basic_publish(
                    exchange="",
                    routing_key=properties.reply_to,
                    properties=pika.BasicProperties(
                        correlation_id=getattr(properties, "correlation_id", None),
                        content_type="application/json",
                    ),
                    body=json.dumps({"error": str(exc)}).encode("utf-8"),
                )
            ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

    for queue_name in ROUTING_QUEUES.values():
        channel.basic_consume(queue=queue_name, on_message_callback=_on_message, auto_ack=False)
    channel.start_consuming()


if __name__ == "__main__":
    run_worker()
