import hashlib
import importlib.util
import json
import math
import os
from functools import lru_cache
from pathlib import Path
import numpy as np


class ModelUnavailableError(RuntimeError):
    pass


HEALTH_WARNING = ("ExG/GCC and legacy health categories are RGB proxies, not field measurements "
                  "or a diagnosis. Verify crowns with an agronomist; no disease probability is established.")
_MODELS = {}


def model_config(domain):
    config_path = Path(os.environ.get("OLIVESMART_MODEL_CONFIG", "models/config.json")).resolve()
    if not config_path.is_file():
        raise ModelUnavailableError("Missing OLIVESMART_MODEL_CONFIG; deploy verified domain checkpoints")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        entry = dict(config[domain])
        for key in ("weights", "metrics"):
            path = Path(entry[key])
            entry[key] = path if path.is_absolute() else config_path.parent / path
            if not entry[key].is_file():
                raise ModelUnavailableError(f"{domain}: missing {key} file")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ModelUnavailableError(f"{domain}: invalid or missing model configuration") from exc
    if entry.get("domain") != domain or entry.get("classes") != ["Olive_Tree"] or not entry.get("version"):
        raise ModelUnavailableError(f"{domain}: expected domain and classes ['Olive_Tree']")
    return entry


def _file_version(path):
    stat = path.stat()
    return (path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=8)
def _cached_weights_sha256(weights_version):
    with weights_version[0].open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _artifact_matches_sha256(fver, expected_digest: str) -> bool:
    if _cached_weights_sha256(fver) == expected_digest:
        return True
    fpath = fver[0]
    if fpath.suffix.lower() in {".xml", ".yaml", ".yml", ".json"} and fver[1] <= 4 * 1024 * 1024:
        raw = fpath.read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        if hashlib.sha256(lf).hexdigest() == expected_digest:
            return True
        if hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest() == expected_digest:
            return True
    return False


def _verified_export(weights_version, metrics_version):
    return _cached_weights_sha256(weights_version), json.loads(metrics_version[0].read_text(encoding="utf-8"))


def _metadata(domain, entry):
    try:
        weights_version = _file_version(entry["weights"])
        digest, metrics = _verified_export(weights_version, _file_version(entry["metrics"]))
    except (ValueError, OSError) as exc:
        raise ModelUnavailableError(f"{domain}: unreadable checkpoint or metrics export") from exc
    if not isinstance(metrics, dict):
        raise ModelUnavailableError(f"{domain}: expected a JSON metrics object")
    if metrics.get("domain") != domain or metrics.get("version") != entry.get("version"):
        raise ModelUnavailableError(f"{domain}: metadata domain/version mismatch")
    if metrics.get("weights_sha256") != digest:
        raise ModelUnavailableError(f"{domain}: checkpoint does not match evaluated weights")
    return weights_version, metrics


def model_metadata(domain):
    return _metadata(domain, model_config(domain))[1]


def _resolve_runtime_target(domain, entry, metrics, runtime_key=None):
    """Verify and select optional accelerated runtime artifacts (OpenVINO) paired with best.pt."""
    if runtime_key:
        variants = metrics.get("runtime_variants")
        runtime = variants.get(runtime_key) if isinstance(variants, dict) else None
    else:
        runtime = metrics.get("runtime")
    if not isinstance(runtime, dict):
        return entry["weights"], None, None, None
    fmt = runtime.get("format")
    rel_path = runtime.get("path")
    hashes = runtime.get("artifacts_sha256")
    if fmt != "openvino" or not isinstance(rel_path, str) or not rel_path.strip() or not isinstance(hashes, dict) or not hashes:
        raise ModelUnavailableError(f"{domain}: invalid accelerated runtime declaration")
    if runtime.get("source_weights_sha256") != metrics.get("weights_sha256"):
        raise ModelUnavailableError(f"{domain}: runtime does not match evaluated PyTorch checkpoint")
    base = entry["weights"].parent.resolve()
    candidate = Path(rel_path)
    resolved = (candidate if candidate.is_absolute() else base / candidate).resolve()
    if not resolved.is_relative_to(base):
        raise ModelUnavailableError(f"{domain}: invalid runtime directory")
    if not resolved.is_dir():
        if runtime.get("optional", True):
            return entry["weights"], None, None, None
        raise ModelUnavailableError(f"{domain}: missing runtime directory")
    artifact_versions = []
    for fname, expected_digest in sorted(hashes.items()):
        fpath = (resolved / fname).resolve()
        if not fpath.is_relative_to(resolved) or not fpath.is_file():
            raise ModelUnavailableError(f"{domain}: missing runtime artifact {fname}")
        fver = _file_version(fpath)
        if not _artifact_matches_sha256(fver, expected_digest):
            raise ModelUnavailableError(f"{domain}: runtime artifact {fname} hash mismatch")
        artifact_versions.append(fver)
    if importlib.util.find_spec("openvino") is None:
        if runtime.get("optional", True):
            return entry["weights"], None, None, None
        raise ModelUnavailableError(f"{domain}: openvino runtime package not installed")
    try:
        batch = int(runtime.get("batch", 1))
    except (TypeError, ValueError) as exc:
        raise ModelUnavailableError(f"{domain}: invalid runtime batch") from exc
    return resolved, tuple(artifact_versions), fmt, max(1, batch)


class _OpenVinoArray:
    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self._arr

    def tolist(self):
        return self._arr.tolist()

    def __float__(self):
        return float(self._arr.reshape(-1)[0])

    def __getitem__(self, idx):
        val = self._arr[idx]
        return _OpenVinoArray(val) if isinstance(val, np.ndarray) else float(val)


class _OpenVinoBoxes:
    def __init__(self, xyxy, conf):
        self.xyxy = _OpenVinoArray(xyxy)
        self.conf = _OpenVinoArray(conf)

    def __len__(self):
        return len(self.xyxy._arr)

    def __iter__(self):
        for b, c in zip(self.xyxy._arr, self.conf._arr):
            yield type(
                "_OVBoxItem",
                (),
                {"xyxy": _OpenVinoArray(b[None, :]), "conf": _OpenVinoArray([c])},
            )()


class _FastOpenVinoYoloDetector:
    """Direct OpenVINO InferRequest YOLO wrapper eliminating PyTorch/Ultralytics per-frame overhead."""

    def __init__(self, runtime_dir: Path, imgsz: int, class_names: list[str], batch: int = 1):
        import threading
        import cv2  # noqa: F401
        import openvino as ov

        self.task = "detect"
        self.imgsz = int(imgsz)
        self.names = dict(enumerate(class_names))
        self.model = type("_OVMetaModel", (), {"names": dict(self.names)})()
        self._olivesmart_batch = batch
        self._olivesmart_runtime = "openvino-direct"
        self._lock = threading.Lock()
        core = ov.Core()
        compiled = core.compile_model(str(runtime_dir / "best.xml"), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        self._output_port = compiled.output(0)
        self._infer_req = compiled.create_infer_request()

    def predict(self, source, imgsz=None, conf=0.35, iou=0.50, max_det=3000, batch=1, verbose=False, **_):
        import cv2
        import numpy as np

        frames = source if isinstance(source, (list, tuple)) else [source]
        size = self.imgsz
        results = []
        for bgr in frames:
            ih, iw = bgr.shape[:2]
            scale = min(size / ih, size / iw)
            nw, nh = int(round(iw * scale)), int(round(ih * scale))
            dw, dh = (size - nw) / 2.0, (size - nh) / 2.0
            resized = bgr if (iw == nw and ih == nh) else cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
            left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
            if top or bottom or left or right:
                padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                            cv2.BORDER_CONSTANT, value=(114, 114, 114))
            else:
                padded = resized
            blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
            inp = np.ascontiguousarray(blob[None, ...])
            with self._lock:
                raw_out = self._infer_req.infer({0: inp})[self._output_port][0]
            preds = raw_out.T
            scores = preds[:, 4]
            mask = scores >= float(conf)
            if not np.any(mask):
                results.append(type("_OVResult", (), {"boxes": _OpenVinoBoxes(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))})())
                continue
            filt = preds[mask]
            sc_f = scores[mask].astype(np.float32)
            cx, cy, bw, bh = filt[:, 0], filt[:, 1], filt[:, 2], filt[:, 3]
            x1 = np.clip((cx - bw * 0.5 - left) / scale, 0.0, float(iw))
            y1 = np.clip((cy - bh * 0.5 - top) / scale, 0.0, float(ih))
            x2 = np.clip((cx + bw * 0.5 - left) / scale, 0.0, float(iw))
            y2 = np.clip((cy + bh * 0.5 - top) / scale, 0.0, float(ih))
            nms_boxes = np.column_stack([x1, y1, x2 - x1, y2 - y1]).tolist()
            idxs = cv2.dnn.NMSBoxes(nms_boxes, sc_f.tolist(), float(conf), float(iou))
            if len(idxs) == 0:
                results.append(type("_OVResult", (), {"boxes": _OpenVinoBoxes(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))})())
                continue
            kept_idx = np.asarray(idxs).reshape(-1)[:int(max_det)]
            xyxy = np.column_stack([x1[kept_idx], y1[kept_idx], x2[kept_idx], y2[kept_idx]]).astype(np.float32)
            results.append(type("_OVResult", (), {"boxes": _OpenVinoBoxes(xyxy, sc_f[kept_idx])})())
        return results


def load_drone_video_detector():
    """Return fast OpenVINO direct 416px detector for drone video frames, falling back to PyTorch."""
    entry = model_config("drone")
    weights_version, metrics = _metadata("drone", entry)
    runtime_path, runtime_version, runtime_fmt, runtime_batch = _resolve_runtime_target(
        "drone", entry, metrics, runtime_key="video_416"
    )
    if runtime_fmt != "openvino":
        return load_detector("drone")
    key = (weights_version, runtime_version, "video_416")
    cache_key = ("drone", "video_416")
    previous_key, previous_model = _MODELS.get(cache_key, (None, None))
    if previous_key == key:
        return previous_model
    import numpy as np  # noqa: F401
    variant_meta = metrics["runtime_variants"]["video_416"]
    imgsz = int(variant_meta.get("imgsz", 416))
    expected_classes = entry["classes"]
    checkpoint_classes = entry.get("checkpoint_classes", expected_classes)
    if not isinstance(checkpoint_classes, list) or len(checkpoint_classes) != len(expected_classes):
        raise ModelUnavailableError("drone: invalid checkpoint class mapping")
    model = _FastOpenVinoYoloDetector(runtime_path, imgsz=imgsz, class_names=expected_classes, batch=runtime_batch)
    _MODELS[cache_key] = (key, model)
    return model


def load_detector(domain):
    entry = model_config(domain)
    weights_version, metrics = _metadata(domain, entry)
    runtime_path, runtime_version, runtime_fmt, runtime_batch = _resolve_runtime_target(domain, entry, metrics)
    key = (weights_version, runtime_version, entry.get("architecture"))
    previous_key, previous_model = _MODELS.get(domain, (None, None))
    if previous_key != key:
        from ultralytics import YOLO, RTDETR
        if runtime_fmt:
            model = YOLO(str(runtime_path), task="detect")
            model._olivesmart_batch = runtime_batch
            model._olivesmart_runtime = runtime_fmt
        else:
            factory = RTDETR if entry.get("architecture") == "rtdetr-l" else YOLO
            model = factory(str(entry["weights"]))
        names = model.names
        classes = list(names.values()) if isinstance(names, dict) else list(names)
        expected_classes = entry["classes"]
        checkpoint_classes = entry.get("checkpoint_classes", expected_classes)
        if (not isinstance(checkpoint_classes, list)
                or len(checkpoint_classes) != len(expected_classes)
                or not all(isinstance(name, str) and name for name in checkpoint_classes)):
            raise ModelUnavailableError(f"{domain}: invalid checkpoint class mapping")
        if model.task != "detect" or classes != checkpoint_classes:
            raise ModelUnavailableError(f"{domain}: checkpoint is not a monoclass olive detector")
        if checkpoint_classes != expected_classes and hasattr(getattr(model, "model", None), "names"):
            model.model.names = dict(enumerate(expected_classes))
        _MODELS[domain] = (key, model)
        return model
    return previous_model


def _experiment_evaluation(card, split_report):
    sizes = split_report["sizes"]
    assignments = split_report["assignment"]
    flights = split_report["flights"]
    if (set(sizes) != {"train", "valid", "test"}
            or set(assignments) != set(flights)
            or not assignments
            or not isinstance(split_report.get("evidence"), str)):
        raise ModelUnavailableError("experimental_tree: invalid flight split report")
    splits = {}
    for split, size in sizes.items():
        groups = [group for group, assigned in assignments.items() if assigned == split]
        if (type(size) is not int or size < 1 or not groups
                or any(type(flights[group]) is not int or flights[group] < 1 for group in groups)
                or sum(flights[group] for group in groups) != size):
            raise ModelUnavailableError("experimental_tree: inconsistent flight split sizes")
        splits[split] = {"images": size, "groups": len(groups)}
    if any(split not in sizes for split in assignments.values()):
        raise ModelUnavailableError("experimental_tree: unknown flight assignment")

    for split in ("valid", "test"):
        scores = card[split]
        if not isinstance(scores, dict) or scores.get("scenes") != sizes[split]:
            raise ModelUnavailableError("experimental_tree: metrics and split report disagree")
        for metric in ("AP50", "mAP50-95", "precision", "recall", "F1"):
            value = scores.get(metric)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ModelUnavailableError(f"experimental_tree: invalid {split} metric {metric}")
        mae = scores.get("count_MAE")
        if (type(mae) not in (int, float) or not math.isfinite(mae) or mae < 0
                or type(scores.get("objects")) is not int or scores["objects"] < 1
                or scores.get("confidence") != card["confidence_chosen_on_valid"]):
            raise ModelUnavailableError("experimental_tree: invalid counting evaluation")
        splits[split]["boxes"] = scores["objects"]

    return {
        "validation": card["valid"],
        "test": card["test"],
        "count_MAE_per_image": {"val": card["valid"]["count_MAE"], "test": card["test"]["count_MAE"]},
        "dataset": {
            "independent": False,
            "splits": splits,
            "split_evidence": split_report["evidence"],
            "verified_negative_images": None,
        },
        "false_positives_on_verified_negatives": None,
        "evaluation_protocol": "101-point AP over images; not the full COCO area/maxDet protocol",
        "warning": card["warning"],
    }


def experimental_tree_config():
    config_path = Path(os.environ.get(
        "OLIVESMART_EXPERIMENTAL_TREE_CONFIG",
        Path(__file__).resolve().parent / "models" / "experimental_tree" / "config.json",
    )).resolve()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        base = config_path.parent.resolve()

        def artifact_path(key):
            candidate = Path(config[key])
            resolved = (candidate if candidate.is_absolute() else base / candidate).resolve()
            if not resolved.is_relative_to(base) or not resolved.is_file():
                raise ModelUnavailableError(f"experimental_tree: missing or invalid {key} file")
            return resolved

        weights = artifact_path("weights")
        is_experiment = "model_card" in config
        card_path = artifact_path("model_card" if is_experiment else "smoke_card")
        digest, card = _verified_export(_file_version(weights), _file_version(card_path))
        if (not isinstance(card, dict)
                or config.get("domain") != "experimental_tree"
                or config.get("version") != card.get("run")
                or config.get("architecture") not in ("yolo11n", "yolo11s", "yolo11m")
                or config.get("class_name") != "tree"
                or not isinstance(config.get("source"), str)
                or not config["source"].strip()
                or config.get("weights_sha256") != digest
                or card.get("independent_evaluation") is not False
                or card.get("deployed_to_application") is not False
                or not isinstance(card.get("warning"), str)
                or not card["warning"].strip()):
            raise ModelUnavailableError("experimental_tree: checkpoint metadata or hash mismatch")

        inference = config.get("inference")
        if (not isinstance(inference, dict)
                or type(inference.get("imgsz")) is not int
                or inference["imgsz"] < 32 or inference["imgsz"] % 32
                or type(inference.get("confidence")) not in (int, float)
                or not math.isfinite(inference["confidence"])
                or not 0 < inference["confidence"] < 1
                or type(inference.get("iou")) not in (int, float)
                or not math.isfinite(inference["iou"])
                or not 0 < inference["iou"] < 1
                or type(inference.get("max_det")) is not int
                or inference["max_det"] < 1):
            raise ModelUnavailableError("experimental_tree: invalid inference settings")
        if is_experiment:
            if (card.get("weights_sha256") != digest
                    or card.get("class_name") != "tree"
                    or card.get("class_is_verified_olive") is not False
                    or card.get("architecture") != config["architecture"] + ".pt"
                    or card.get("imgsz") != inference["imgsz"]
                    or card.get("confidence_chosen_on_valid") != inference["confidence"]
                    or inference["iou"] != 0.5 or inference["max_det"] != 3000):
                raise ModelUnavailableError("experimental_tree: inference differs from evaluated checkpoint")
            split_report = json.loads(artifact_path("split_report").read_text(encoding="utf-8"))
            evaluation = _experiment_evaluation(card, split_report)
        else:
            evaluation = {
                "validation": card["detection_metrics"]["val"],
                "test": card["detection_metrics"]["test"],
                "count_MAE_per_image": card["count_MAE_per_image"],
                "dataset": {
                    "independent": card["dataset"]["independent"],
                    "splits": {
                        split: {key: values[key] for key in ("images", "boxes")}
                        for split, values in card["dataset"]["splits"].items()
                    },
                    "verified_negative_images": card["dataset"]["verified_negative_images"],
                },
                "false_positives_on_verified_negatives": None,
                "warning": card["warning"],
            }
    except ModelUnavailableError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ModelUnavailableError("experimental_tree: invalid or missing model configuration") from exc

    return {
        "domain": "experimental_tree",
        "version": config["version"],
        "architecture": config["architecture"],
        "class_name": config["class_name"],
        "source": config["source"],
        "weights": weights,
        "weights_sha256": digest,
        "inference": inference,
        "evaluation": evaluation,
    }


def experimental_tree_metadata():
    entry = experimental_tree_config()
    return {
        "status": "EXPERIMENTAL",
        "domain": entry["domain"],
        "version": entry["version"],
        "architecture": entry["architecture"],
        "class_name": entry["class_name"],
        "class_is_verified_olive": False,
        "weights_sha256": entry["weights_sha256"],
        "inference": entry["inference"],
        "source": entry["source"],
        "deployment_scope": "experimental_drone_image",
        **entry["evaluation"],
    }


def load_experimental_tree_detector():
    entry = experimental_tree_config()
    key = (_file_version(entry["weights"]), entry["architecture"])
    previous_key, previous_model = _MODELS.get("experimental_tree", (None, None))
    if previous_key == key:
        return previous_model

    from ultralytics import YOLO
    model = YOLO(str(entry["weights"]))
    names = model.names
    classes = list(names.values()) if isinstance(names, dict) else list(names)
    if model.task != "detect" or classes != [entry["class_name"]]:
        raise ModelUnavailableError("experimental_tree: expected a single-class generic tree detector")
    _MODELS["experimental_tree"] = (key, model)
    return model


def _finite(value, low=0.0, high=None):
    return (type(value) in (int, float) and math.isfinite(value) and value >= low
            and (high is None or value <= high))


def experimental_olive_config():
    """Meknès fine-tuned Olive_Tree checkpoint, served only with its evaluated tiling protocol."""
    config_path = Path(os.environ.get(
        "OLIVESMART_EXPERIMENTAL_OLIVE_CONFIG",
        Path(__file__).resolve().parent / "models" / "experimental_olive" / "config.json",
    )).resolve()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        base = config_path.parent.resolve()

        def artifact_path(key):
            candidate = Path(config[key])
            resolved = (candidate if candidate.is_absolute() else base / candidate).resolve()
            if not resolved.is_relative_to(base) or not resolved.is_file():
                raise ModelUnavailableError(f"experimental_olive: missing or invalid {key} file")
            return resolved

        weights = artifact_path("weights")
        digest, card = _verified_export(_file_version(weights), _file_version(artifact_path("model_card")))
        selected, policy, split = card["selected"], card["policy"], card["split"]
        inference = config["inference"]
        if (config.get("domain") != "experimental_olive"
                or not isinstance(config.get("version"), str) or not config["version"].strip()
                or config.get("architecture") not in ("yolo11n", "yolo11s", "yolo11m")
                or config.get("class_name") != "Olive_Tree"
                or not isinstance(config.get("source"), str) or not config["source"].strip()
                or config.get("weights_sha256") != digest
                or card.get("sha256") != digest or selected.get("weights_sha256") != digest
                or selected.get("tag") != config.get("run")
                or not str(selected["tag"]).startswith(f"{config['architecture'][-1]}{policy['imgsz']}_")
                or selected.get("class") != "Olive_Tree" or selected.get("adapted") is not True
                or card.get("status") != "EXPERIMENTAL_WITHIN_FARM_ONLY"
                or card.get("independent_evaluation") is not False
                or selected.get("independent_evaluation") is not False
                or split.get("independent_evaluation") is not False
                or card.get("test") is not None or selected.get("test") is not None
                or card.get("deployed_to_application") is not False):
            raise ModelUnavailableError("experimental_olive: checkpoint metadata or hash mismatch")

        if not isinstance(inference, dict):
            raise ModelUnavailableError("experimental_olive: invalid inference settings")
        tile_size, tile_stride = inference.get("tile_size"), inference.get("tile_stride")
        if (inference.get("mode") != "tile960" or selected.get("mode") != "tile960"
                or type(tile_size) is not int or tile_size != policy.get("tile_size")
                or type(tile_stride) is not int or tile_stride != policy.get("tile_stride")
                or tile_stride != max(1, tile_size * 3 // 4)
                or type(inference.get("imgsz")) is not int or inference["imgsz"] != policy.get("imgsz")
                or inference["imgsz"] < 32 or inference["imgsz"] % 32
                or not _finite(inference.get("prediction_floor"), 0, 1)
                or inference["prediction_floor"] != policy.get("prediction_floor")
                or not _finite(inference.get("confidence"), 0, 1)
                or inference["confidence"] != selected.get("confidence")
                or not _finite(inference.get("iou"), 0, 1) or inference["iou"] != policy.get("nms_iou")
                or inference.get("max_det") != 3000):
            raise ModelUnavailableError("experimental_olive: inference differs from evaluated checkpoint")

        validation = selected["validation"]
        sizes = split["sizes"]
        negatives = selected["negatives"]
        if (any(not _finite(validation.get(m), 0, 1)
                for m in ("AP50", "mAP50-95", "precision", "recall", "F1"))
                or not _finite(validation.get("count_MAE"))
                or validation.get("confidence") != inference["confidence"]
                or validation.get("scenes") != len(selected["scene_ids"])
                or validation.get("scenes") != sizes["val"]["original_images"]
                or validation.get("objects") != sizes["val"]["annotation_instances"]
                or any(type(sizes[s][k]) is not int or sizes[s][k] < 1
                       for s in ("train", "val")
                       for k in ("original_images", "annotation_instances", "source_groups"))
                or type(negatives.get("publisher_negative_crops")) is not int
                or type(negatives.get("FP_total")) is not int
                or negatives.get("independent_negative_scenes") != 0
                or not isinstance(card.get("limitations"), list) or not card["limitations"]):
            raise ModelUnavailableError("experimental_olive: invalid validation evidence")
    except ModelUnavailableError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ModelUnavailableError("experimental_olive: invalid or missing model configuration") from exc

    metrics = ("AP50", "mAP50-95", "precision", "recall", "F1", "count_MAE", "count_bias",
               "scenes", "objects", "confidence")
    return {
        "domain": "experimental_olive",
        "version": config["version"],
        "architecture": config["architecture"],
        "class_name": "Olive_Tree",
        "source": config["source"],
        "weights": weights,
        "weights_sha256": digest,
        "inference": dict(inference),
        "evaluation": {
            "validation": {m: validation[m] for m in metrics if m in validation},
            "test": None,
            "count_MAE_per_image": {"val": validation["count_MAE"], "test": None},
            "dataset": {
                "independent": False,
                "splits": {
                    s: {"images": sizes[s]["original_images"], "boxes": sizes[s]["annotation_instances"],
                        "groups": sizes[s]["source_groups"]}
                    for s in ("train", "val")
                },
                "split_evidence": (f"{split['protocol']}: one farm/mission; validation = "
                                   f"{', '.join(selected['scene_ids'])}; overlapping footprints excluded "
                                   f"({len(split['excluded_overlapping_images'])} photos)"),
                "verified_negative_images": None,
            },
            "false_positives_on_verified_negatives": None,
            "publisher_negative_crops": {
                "crops": negatives["publisher_negative_crops"],
                "false_positives": negatives["FP_total"],
                "note": negatives["note"],
            },
            "evaluation_protocol": ("101-point AP at IoU .50:.95 on 3 same-farm validation photos after "
                                    "960 px tiling and global NMS; not the full COCO protocol"),
            "warning": ("Olive_Tree labels come from one Meknès farm. " + " ".join(card["limitations"])),
        },
    }


def experimental_drone_v2_config():
    """Verified Kaggle v2 export; kept separate from the existing Meknès experiment and active model."""
    config_path = Path(os.environ.get(
        "OLIVESMART_EXPERIMENTAL_DRONE_V2_CONFIG",
        Path(__file__).resolve().parent / "models" / "experimental_drone_v2" / "config.json",
    )).resolve()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        base = config_path.parent.resolve()

        def artifact_path(key):
            candidate = Path(config[key])
            resolved = (candidate if candidate.is_absolute() else base / candidate).resolve()
            if not resolved.is_relative_to(base) or not resolved.is_file():
                raise ModelUnavailableError(f"experimental_drone_v2: missing or invalid {key} file")
            return resolved

        weights = artifact_path("weights")
        digest, card = _verified_export(_file_version(weights), _file_version(artifact_path("model_card")))
        selected = card["selected"]
        inference = config["inference"]
        if (config.get("domain") != "experimental_drone_v2"
                or config.get("version") != card.get("version")
                or config.get("run") != selected.get("tag")
                or config.get("architecture") != selected.get("architecture")
                or config.get("architecture") not in ("yolo11n", "yolo11s")
                or config.get("class_name") != "Olive_Tree"
                or not isinstance(config.get("source"), str) or not config["source"].strip()
                or config.get("weights_sha256") != digest
                or selected.get("weights_sha256") != digest
                or selected.get("class") != "Olive_Tree"
                or selected.get("independent_evaluation") is not False
                or card.get("status") != "EXPERIMENTAL_NOT_DEPLOYED"
                or card.get("deployed_to_application") is not False
                or card.get("split", {}).get("independent_evaluation") is not False
                or card.get("split", {}).get("test") is not None):
            raise ModelUnavailableError("experimental_drone_v2: checkpoint metadata or hash mismatch")

        policy = card["policy"]
        tile_size, tile_stride = inference.get("tile_size"), inference.get("tile_stride")
        if (not isinstance(inference, dict)
                or inference.get("mode") != "tile1440"
                or type(tile_size) is not int or tile_size != 1440
                or type(tile_stride) is not int or tile_stride != 1080
                or type(inference.get("imgsz")) is not int or inference["imgsz"] != policy["imgsz"]
                or inference["imgsz"] < 32 or inference["imgsz"] % 32
                or not _finite(inference.get("prediction_floor"), 0, 1)
                or inference["prediction_floor"] != policy["prediction_floor"]
                or not _finite(inference.get("confidence"), 0, 1)
                or inference["confidence"] != card["validation"].get("confidence")
                or not _finite(inference.get("iou"), 0, 1)
                or inference["iou"] != policy["nms_iou"]
                or inference.get("max_det") != policy["max_det"]):
            raise ModelUnavailableError("experimental_drone_v2: inference differs from evaluated checkpoint")

        split = card["split"]
        sizes = split["sizes"]
        validation = card["validation"]
        if (split.get("protocol") != "meknes_exploratory_spatial_holdout_v1"
                or any(not _finite(validation.get(metric), 0, 1)
                       for metric in ("AP50", "mAP50-95", "precision", "recall", "F1"))
                or not _finite(validation.get("count_MAE"))
                or not _finite(validation.get("count_bias"))
                or validation.get("scenes") != sizes["val"]["original_images"]
                or validation.get("objects") != sizes["val"]["annotation_instances"]
                or any(type(sizes[part].get(key)) is not int or sizes[part][key] < 1
                       for part in ("train", "val")
                       for key in ("original_images", "annotation_instances", "source_groups"))):
            raise ModelUnavailableError("experimental_drone_v2: invalid internal validation evidence")

        external = card["external_holdout"]
        external_metrics = external["tile1440"]
        if (external.get("source") != "SPADE OC2, Zenodo record 21510492, CC BY 4.0"
                or external.get("species_verified") is not False
                or external.get("independent_site_count") != 1
                or external.get("independent_flight_count") != 1
                or external.get("used_for_model_selection") is not False
                or external.get("verified_negative_scenes") != 0
                or external_metrics.get("scenes") != external.get("tiles")
                or external_metrics.get("objects") != external.get("objects")
                or external_metrics.get("confidence") != inference["confidence"]
                or any(not _finite(external_metrics.get(metric), 0, 1)
                       for metric in ("AP50", "mAP50-95", "precision", "recall", "F1"))
                or not _finite(external_metrics.get("count_MAE"))
                or not isinstance(card.get("limitations"), list) or not card["limitations"]):
            raise ModelUnavailableError("experimental_drone_v2: invalid external holdout evidence")
    except ModelUnavailableError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ModelUnavailableError("experimental_drone_v2: invalid or missing model configuration") from exc

    return {
        "domain": "experimental_drone_v2",
        "version": config["version"],
        "architecture": config["architecture"],
        "class_name": "Olive_Tree",
        "source": config["source"],
        "weights": weights,
        "weights_sha256": digest,
        "inference": dict(inference),
        "validation": dict(validation),
        "split": split,
        "external_holdout": external,
        "limitations": list(card["limitations"]),
    }


def experimental_olive_metadata():
    entry = experimental_olive_config()
    return {
        "status": "EXPERIMENTAL",
        "domain": entry["domain"],
        "version": entry["version"],
        "architecture": entry["architecture"],
        "class_name": entry["class_name"],
        "class_is_verified_olive": False,
        "weights_sha256": entry["weights_sha256"],
        "inference": entry["inference"],
        "source": entry["source"],
        "deployment_scope": "experimental_drone_image",
        **entry["evaluation"],
    }


def load_experimental_olive_detector():
    entry = experimental_olive_config()
    key = (_file_version(entry["weights"]), entry["architecture"])
    previous_key, previous_model = _MODELS.get("experimental_olive", (None, None))
    if previous_key == key:
        return previous_model

    from ultralytics import YOLO
    model = YOLO(str(entry["weights"]))
    names = model.names
    classes = list(names.values()) if isinstance(names, dict) else list(names)
    if model.task != "detect" or classes != ["Olive_Tree"]:
        raise ModelUnavailableError("experimental_olive: expected the single-class Olive_Tree checkpoint")
    _MODELS["experimental_olive"] = (key, model)
    return model


def experimental_drone_v2_metadata():
    entry = experimental_drone_v2_config()
    sizes = entry["split"]["sizes"]
    external = entry["external_holdout"]
    return {
        "status": "EXPERIMENTAL",
        "domain": entry["domain"],
        "version": entry["version"],
        "architecture": entry["architecture"],
        "class_name": entry["class_name"],
        "class_is_verified_olive": False,
        "weights_sha256": entry["weights_sha256"],
        "inference": entry["inference"],
        "source": entry["source"],
        "deployment_scope": "experimental_drone_image",
        "validation": entry["validation"],
        "test": None,
        "count_MAE_per_image": {"val": entry["validation"]["count_MAE"], "test": None},
        "dataset": {
            "independent": False,
            "splits": {
                part: {"images": sizes[part]["original_images"],
                       "boxes": sizes[part]["annotation_instances"],
                       "groups": sizes[part]["source_groups"]}
                for part in ("train", "val")
            },
            "split_evidence": (
                "Meknès spatial split: one farm/flight; 15 train and 3 validation photos; "
                "28 overlapping source photos excluded. Not an independent evaluation."),
        },
        "external_holdout": external,
        "false_positives_on_verified_negatives": None,
        "publisher_negative_crops": {
            "crops": 2,
            "false_positives": 0,
            "note": "Two same-farm Meknès crops only; no independent negative scenes.",
        },
        "evaluation_protocol": (
            "Meknès validation: 101-point AP at IoU .50:.95 using 1440 px tiles and global NMS; "
            "SPADE metrics are descriptive on one external site with publisher labels 'plant', "
            "not verified olive species. No independent negative scenes."),
        "warning": " ".join(entry["limitations"]),
    }


def load_experimental_drone_v2_detector():
    entry = experimental_drone_v2_config()
    key = (_file_version(entry["weights"]), entry["architecture"])
    previous_key, previous_model = _MODELS.get("experimental_drone_v2", (None, None))
    if previous_key == key:
        return previous_model

    from ultralytics import YOLO
    model = YOLO(str(entry["weights"]))
    names = model.names
    classes = list(names.values()) if isinstance(names, dict) else list(names)
    if model.task != "detect" or classes != ["Olive_Tree"]:
        raise ModelUnavailableError("experimental_drone_v2: expected the single-class Olive_Tree checkpoint")
    _MODELS["experimental_drone_v2"] = (key, model)
    return model
