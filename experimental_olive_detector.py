import time
from threading import Lock

import torch
from torchvision.ops import nms

from drone_media_analyzer import _decode_base64_image
from model_registry import (
    experimental_drone_v2_metadata,
    experimental_olive_metadata,
    load_experimental_drone_v2_detector,
    load_experimental_olive_detector,
)

_INFERENCE_LOCK = Lock()


def tile_starts(length, size, stride):
    # Same windows as notebooks/olive_colab_pipeline.starts used during the Kaggle evaluation.
    return [0] if length <= size else sorted(set(range(0, length - size + 1, stride)) | {length - size})


def detect_experimental_olives(image_base64):
    return _detect_experimental_olive_model(
        image_base64, experimental_olive_metadata, load_experimental_olive_detector)


def detect_experimental_drone_v2(image_base64):
    return _detect_experimental_olive_model(
        image_base64, experimental_drone_v2_metadata, load_experimental_drone_v2_detector)


def _detect_experimental_olive_boxes(image, metadata, model_provider):
    height, width = image.shape[:2]
    inference = metadata["inference"]
    size, stride = inference["tile_size"], inference["tile_stride"]
    windows = [(x, y) for y in tile_starts(height, size, stride) for x in tile_starts(width, size, stride)]
    boxes = []
    started = time.perf_counter()
    with _INFERENCE_LOCK, torch.inference_mode():
        model = model_provider()
        for x, y in windows:
            tile = image[y:min(height, y + size), x:min(width, x + size)]
            result = model.predict(
                tile,
                imgsz=inference["imgsz"],
                conf=inference["prediction_floor"],
                iou=inference["iou"],
                max_det=inference["max_det"],
                verbose=False,
            )[0]
            if result.boxes is None or len(result.boxes) == 0:
                continue
            if any(int(cls) != 0 for cls in result.boxes.cls.tolist()):
                raise ValueError("Unexpected predicted class from Olive_Tree checkpoint")
            boxes.extend([a + x, b + y, c + x, d + y, score]
                         for (a, b, c, d), score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()))
        if boxes:
            tensor = torch.tensor(boxes, dtype=torch.float32)
            if not torch.isfinite(tensor).all():
                raise ValueError("Non-finite model predictions")
            boxes = tensor[nms(tensor[:, :4], tensor[:, 4], inference["iou"])].tolist()
    elapsed_ms = int(round((time.perf_counter() - started) * 1000))

    kept = []
    for x1, y1, x2, y2, confidence in sorted(boxes, key=lambda box: -box[4]):
        if confidence < inference["confidence"]:
            continue
        x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
        y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        kept.append((x1, y1, x2, y2, float(confidence)))
    return kept, len(windows), elapsed_ms


def _detect_experimental_olive_model(image_base64, metadata_provider, model_provider):
    image = _decode_base64_image(image_base64)
    height, width = image.shape[:2]
    metadata = metadata_provider()
    kept, tile_count, elapsed_ms = _detect_experimental_olive_boxes(image, metadata, model_provider)

    detections = []
    for x1, y1, x2, y2, confidence in kept:
        detections.append({
            "id": len(detections) + 1,
            "class_id": 0,
            "class_name": "Olive_Tree",
            "confidence": round(confidence, 5),
            "x": round(x1 / width, 6),
            "y": round(y1 / height, 6),
            "w": round((x2 - x1) / width, 6),
            "h": round((y2 - y1) / height, 6),
        })

    return {
        "analysisStatus": "EXPERIMENTAL_ONLY",
        "label": "Olive_Tree",
        "totalDetections": len(detections),
        "imageWidth": width,
        "imageHeight": height,
        "tiles": tile_count,
        "inferenceTimeMs": elapsed_ms,
        "detections": detections,
        "model": metadata,
        "warning": metadata["warning"],
    }
