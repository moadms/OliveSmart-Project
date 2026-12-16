import time
from threading import Lock

import torch

from drone_media_analyzer import _decode_base64_image
from model_registry import (
    experimental_tree_metadata,
    load_experimental_tree_detector,
)

_INFERENCE_LOCK = Lock()


def _detect_experimental_tree_boxes(image):
    height, width = image.shape[:2]
    metadata = experimental_tree_metadata()
    inference = metadata["inference"]
    started = time.perf_counter()
    # Ultralytics keeps mutable predictor state on the cached model.
    with _INFERENCE_LOCK, torch.inference_mode():
        model = load_experimental_tree_detector()
        results = model.predict(
            image,
            imgsz=inference["imgsz"],
            conf=inference["confidence"],
            iou=inference["iou"],
            max_det=inference["max_det"],
            verbose=False,
        )
    elapsed_ms = int(round((time.perf_counter() - started) * 1000))

    kept = []
    boxes = results[0].boxes
    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
            confidence = float(box.conf[0].item())
            class_id = int(box.cls[0].item())
            if class_id != 0 or confidence < inference["confidence"]:
                continue
            x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
            y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            kept.append((x1, y1, x2, y2, confidence))
    return kept, metadata, elapsed_ms


def detect_experimental_trees(image_base64):
    image = _decode_base64_image(image_base64)
    height, width = image.shape[:2]
    kept, metadata, elapsed_ms = _detect_experimental_tree_boxes(image)

    detections = []
    for x1, y1, x2, y2, confidence in kept:
        detections.append({
            "id": len(detections) + 1,
            "class_id": 0,
            "class_name": metadata["class_name"],
            "confidence": round(confidence, 5),
            "x": round(max(0.0, min(1.0, x1 / width)), 6),
            "y": round(max(0.0, min(1.0, y1 / height)), 6),
            "w": round(max(0.0, min(1.0, (x2 - x1) / width)), 6),
            "h": round(max(0.0, min(1.0, (y2 - y1) / height)), 6),
        })

    return {
        "analysisStatus": "EXPERIMENTAL_ONLY",
        "label": metadata["class_name"],
        "totalDetections": len(detections),
        "imageWidth": width,
        "imageHeight": height,
        "inferenceTimeMs": elapsed_ms,
        "detections": detections,
        "model": metadata,
        "warning": (
            "Generic tree detections only. This experimental checkpoint does not verify olive species, "
            "parcel/flight-independent performance, or false positives on verified negative scenes. "
            "Do not use it as an olive count, health, age, or treatment result."
        ),
    }
