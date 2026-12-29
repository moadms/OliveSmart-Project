import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from model_registry import load_detector, model_metadata, ModelUnavailableError, _MODELS
from satellite_coverage import tile_bounds, CoverageError
from notebooks.olive_colab_pipeline import grouped_split, split_sizes, scene_metrics, nms, sha256, read_manifest, benchmark


class CoverageTests(unittest.TestCase):
    def test_complete_and_oversize_are_distinct(self):
        points = [{"lat": 31.634, "lng": -7.965}, {"lat": 31.634, "lng": -7.964},
                  {"lat": 31.633, "lng": -7.964}, {"lat": 31.633, "lng": -7.965}]
        _, coverage = tile_bounds(points)
        self.assertEqual(coverage["status"], "COMPLETE")
        points[1]["lng"] += .03
        with self.assertRaises(CoverageError) as caught:
            tile_bounds(points)
        self.assertEqual(caught.exception.coverage["status"], "NOT_ANALYZED")
        self.assertGreater(caught.exception.coverage["columns"], 7)

    def test_invalid_and_degenerate_polygons(self):
        for points in ([], [{"lat": float("nan"), "lng": 0}]*3, [{"lat": 1, "lng": 2}]*3):
            with self.assertRaises(ValueError):
                tile_bounds(points)


class CheckpointTests(unittest.TestCase):
    def test_missing_config_does_not_search_generic_weights(self):
        with patch.dict(os.environ, {"OLIVESMART_MODEL_CONFIG": "missing-config.json"}):
            with self.assertRaises(ModelUnavailableError):
                load_detector("satellite")

    def test_checkpoint_hash_and_species_are_enforced(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root/"best.pt"
            weights.write_bytes(b"test checkpoint fixture, not a real model")
            (root/"metrics.json").write_text(json.dumps({"domain": "satellite", "version": "test",
                                                        "weights_sha256": sha256(weights)}))
            config = root/"config.json"
            config.write_text(json.dumps({"satellite": {"domain": "satellite", "version": "test",
                                                        "classes": ["Olive_Tree"], "weights": "best.pt",
                                                        "metrics": "metrics.json"}}))
            with patch.dict(os.environ, {"OLIVESMART_MODEL_CONFIG": str(config)}):
                self.assertEqual(model_metadata("satellite")["version"], "test")
                _MODELS.clear()
                fake = SimpleNamespace(YOLO=lambda _: SimpleNamespace(task="detect", names={0: "person"}),
                                       RTDETR=lambda _: None)
                with patch.dict(sys.modules, {"ultralytics": fake}):
                    with self.assertRaisesRegex(ModelUnavailableError, "monoclass"):
                        load_detector("satellite")
                weights.write_bytes(b"modified")
                with self.assertRaisesRegex(ModelUnavailableError, "match"):
                    model_metadata("satellite")

    def test_declared_dataset_class_is_mapped_to_olive_tree(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root/"best.pt"
            weights.write_bytes(b"test checkpoint fixture")
            (root/"metrics.json").write_text(json.dumps({
                "domain": "drone", "version": "test", "weights_sha256": sha256(weights)
            }))
            config = root/"config.json"
            config.write_text(json.dumps({"drone": {
                "domain": "drone", "version": "test", "classes": ["Olive_Tree"],
                "checkpoint_classes": ["item"], "weights": "best.pt", "metrics": "metrics.json"
            }}))
            fake_model = SimpleNamespace(
                task="detect", names={0: "item"}, model=SimpleNamespace(names={0: "item"})
            )
            fake = SimpleNamespace(YOLO=lambda _: fake_model, RTDETR=lambda _: None)
            _MODELS.clear()
            with patch.dict(os.environ, {"OLIVESMART_MODEL_CONFIG": str(config)}):
                with patch.dict(sys.modules, {"ultralytics": fake}):
                    self.assertIs(load_detector("drone"), fake_model)
            self.assertEqual(fake_model.model.names, {0: "Olive_Tree"})

    def test_experimental_tree_checkpoint_stays_separate_from_olive_detector(self):
        from model_registry import experimental_tree_metadata, load_experimental_tree_detector

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root/"tree.pt"
            weights.write_bytes(b"fixture generic tree weights")
            card = root/"smoke_card.json"
            card.write_text(json.dumps({
                "run": "tree-smoke",
                "independent_evaluation": False,
                "deployed_to_application": False,
                "detection_metrics": {"val": {}, "test": {}},
                "count_MAE_per_image": {"val": 1.0, "test": 1.0},
                "dataset": {
                    "independent": False,
                    "splits": {
                        "train": {"images": 10, "boxes": 20},
                        "val": {"images": 3, "boxes": 4},
                        "test": {"images": 2, "boxes": 3},
                    },
                    "verified_negative_images": 0,
                },
                "warning": "Generic tree labels; not an olive benchmark.",
            }))
            config = root/"config.json"
            config.write_text(json.dumps({
                "domain": "experimental_tree",
                "version": "tree-smoke",
                "architecture": "yolo11s",
                "class_name": "tree",
                "source": "fixture",
                "weights": "tree.pt",
                "smoke_card": "smoke_card.json",
                "weights_sha256": sha256(weights),
                "inference": {"imgsz": 960, "confidence": 0.6, "iou": 0.5, "max_det": 3000},
            }))
            with patch.dict(os.environ, {"OLIVESMART_EXPERIMENTAL_TREE_CONFIG": str(config)}):
                _MODELS.pop("experimental_tree", None)
                metadata = experimental_tree_metadata()
                self.assertEqual(metadata["class_name"], "tree")
                self.assertFalse(metadata["class_is_verified_olive"])
                fake_model = SimpleNamespace(task="detect", names={0: "tree"})
                fake = SimpleNamespace(YOLO=lambda _: fake_model)
                with patch.dict(sys.modules, {"ultralytics": fake}):
                    self.assertIs(load_experimental_tree_detector(), fake_model)
                _MODELS.pop("experimental_tree", None)

                config_data = json.loads(config.read_text())
                config_data["weights_sha256"] = "0" * 64
                config.write_text(json.dumps(config_data))
                with self.assertRaisesRegex(ModelUnavailableError, "metadata or hash"):
                    experimental_tree_metadata()

    def test_kaggle_export_requires_matching_model_settings_and_flight_evidence(self):
        from model_registry import experimental_tree_metadata, load_experimental_tree_detector

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root/"best.pt"
            weights.write_bytes(b"fixture Kaggle checkpoint")
            scores = {"AP50": 0.8, "mAP50-95": 0.6, "precision": 0.8, "recall": 0.8,
                      "F1": 0.8, "count_MAE": 0.5, "objects": 4, "confidence": 0.4}
            card = {
                "run": "fixture-flight", "architecture": "yolo11n.pt", "imgsz": 640,
                "class_name": "tree", "class_is_verified_olive": False,
                "weights_sha256": sha256(weights), "confidence_chosen_on_valid": 0.4,
                "independent_evaluation": False, "deployed_to_application": False,
                "valid": {**scores, "scenes": 2}, "test": {**scores, "scenes": 3},
                "warning": "Fixture; not an olive or health evaluation.",
            }
            report = {"sizes": {"train": 4, "valid": 2, "test": 3},
                      "flights": {"a": 4, "b": 2, "c": 3},
                      "assignment": {"a": "train", "b": "valid", "c": "test"},
                      "evidence": "Fixture flights; no spatial independence."}
            config = {
                "domain": "experimental_tree", "version": card["run"], "architecture": "yolo11n",
                "class_name": "tree", "source": "fixture", "weights": "best.pt",
                "model_card": "model_card.json", "split_report": "split_report.json",
                "weights_sha256": sha256(weights),
                "inference": {"imgsz": 640, "confidence": 0.4, "iou": 0.5, "max_det": 3000},
            }
            files = {"config.json": config, "model_card.json": card, "split_report.json": report}
            for name, value in files.items():
                (root/name).write_text(json.dumps(value))
            with patch.dict(os.environ, {"OLIVESMART_EXPERIMENTAL_TREE_CONFIG": str(root/"config.json")}):
                result = experimental_tree_metadata()
                self.assertEqual(result["architecture"], "yolo11n")
                self.assertEqual(result["inference"]["imgsz"], 640)
                self.assertEqual(result["dataset"]["splits"]["test"], {"images": 3, "groups": 1, "boxes": 4})
                self.assertFalse(result["class_is_verified_olive"])
                self.assertIsNone(result["false_positives_on_verified_negatives"])
                mutations = [
                    ("config.json", lambda d: d["inference"].update(confidence=0.6)),
                    ("config.json", lambda d: d["inference"].update(imgsz=960)),
                    ("config.json", lambda d: d["inference"].update(confidence=float("nan"))),
                    ("model_card.json", lambda d: d.update(weights_sha256="0" * 64)),
                    ("model_card.json", lambda d: d.update(class_is_verified_olive=True)),
                    ("model_card.json", lambda d: d["test"].update(AP50=float("nan"))),
                    ("split_report.json", lambda d: d["assignment"].update(c="train")),
                ]
                for name, mutate in mutations:
                    with self.subTest(file=name, mutation=mutate):
                        value = json.loads(json.dumps(files[name]))
                        mutate(value)
                        (root/name).write_text(json.dumps(value))
                        with self.assertRaises(ModelUnavailableError):
                            experimental_tree_metadata()
                        (root/name).write_text(json.dumps(files[name]))
                _MODELS.pop("experimental_tree", None)
                fake = SimpleNamespace(YOLO=lambda _: SimpleNamespace(task="detect", names={0: "person"}))
                with patch.dict(sys.modules, {"ultralytics": fake}):
                    with self.assertRaisesRegex(ModelUnavailableError, "single-class generic tree"):
                        load_experimental_tree_detector()

    def test_experimental_inference_preserves_evaluated_settings_and_has_no_health_output(self):
        import numpy as np
        import torch
        import experimental_tree_detector as detector
        from unittest.mock import Mock

        boxes = [
            SimpleNamespace(xyxy=torch.tensor([[-10, 10, 120, 90]]),
                            conf=torch.tensor([0.8]), cls=torch.tensor([0])),
            SimpleNamespace(xyxy=torch.tensor([[10, 10, 20, 20]]),
                            conf=torch.tensor([0.9]), cls=torch.tensor([1])),
        ]
        model = Mock()
        model.predict.return_value = [SimpleNamespace(boxes=boxes)]
        metadata = {"class_name": "tree", "class_is_verified_olive": False,
                    "inference": {"imgsz": 640, "confidence": 0.4, "iou": 0.5, "max_det": 3000}}
        with patch.object(detector, "_decode_base64_image", return_value=np.zeros((100, 100, 3), dtype=np.uint8)):
            with patch.object(detector, "experimental_tree_metadata", return_value=metadata):
                with patch.object(detector, "load_experimental_tree_detector", return_value=model):
                    result = detector.detect_experimental_trees("fixture")
        self.assertEqual(model.predict.call_args.kwargs,
                         {"imgsz": 640, "conf": 0.4, "iou": 0.5, "max_det": 3000, "verbose": False})
        self.assertEqual(result["totalDetections"], 1)
        self.assertEqual(result["detections"][0]["x"], 0)
        self.assertEqual(result["detections"][0]["w"], 1)
        self.assertNotIn("health", result["detections"][0])
        self.assertNotIn("totalOliveTrees", result)

    def _olive_fixture(self, root):
        weights = root/"best.pt"
        weights.write_bytes(b"fixture Meknes checkpoint")
        digest = sha256(weights)
        card = {
            "status": "EXPERIMENTAL_WITHIN_FARM_ONLY", "deployed_to_application": False,
            "independent_evaluation": False, "test": None, "sha256": digest,
            "limitations": ["One farm, fixture only."],
            "selected": {
                "tag": "n640_fixture", "mode": "tile960", "adapted": True, "weights_sha256": digest,
                "class": "Olive_Tree", "confidence": 0.75, "independent_evaluation": False, "test": None,
                "scene_ids": ["a", "b"],
                "validation": {"AP50": 0.9, "mAP50-95": 0.5, "precision": 0.9, "recall": 0.8, "F1": 0.85,
                               "count_MAE": 2.0, "count_bias": -2.0, "scenes": 2, "objects": 10,
                               "confidence": 0.75},
                "negatives": {"publisher_negative_crops": 2, "FP_total": 0,
                              "independent_negative_scenes": 0, "note": "same farm"},
            },
            "policy": {"tile_size": 960, "tile_stride": 720, "imgsz": 640,
                       "prediction_floor": 0.001, "nms_iou": 0.5},
            "split": {"protocol": "fixture", "independent_evaluation": False,
                      "excluded_overlapping_images": ["c"],
                      "sizes": {"train": {"original_images": 5, "annotation_instances": 50, "source_groups": 1},
                                "val": {"original_images": 2, "annotation_instances": 10, "source_groups": 1}}},
        }
        config = {
            "domain": "experimental_olive", "version": "fixture", "run": "n640_fixture",
            "architecture": "yolo11n", "class_name": "Olive_Tree", "source": "fixture",
            "weights": "best.pt", "model_card": "model_card.json", "weights_sha256": digest,
            "inference": {"mode": "tile960", "tile_size": 960, "tile_stride": 720, "imgsz": 640,
                          "prediction_floor": 0.001, "confidence": 0.75, "iou": 0.5, "max_det": 3000},
        }
        files = {"config.json": config, "model_card.json": card}
        for name, value in files.items():
            (root/name).write_text(json.dumps(value))
        return files

    def test_meknes_olive_lane_requires_its_evaluated_tiling_and_within_farm_evidence(self):
        from model_registry import experimental_olive_metadata, load_experimental_olive_detector

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = self._olive_fixture(root)
            with patch.dict(os.environ, {"OLIVESMART_EXPERIMENTAL_OLIVE_CONFIG": str(root/"config.json")}):
                result = experimental_olive_metadata()
                self.assertEqual(result["class_name"], "Olive_Tree")
                self.assertFalse(result["class_is_verified_olive"])
                self.assertIsNone(result["test"])
                self.assertFalse(result["dataset"]["independent"])
                self.assertEqual(result["dataset"]["splits"]["val"], {"images": 2, "boxes": 10, "groups": 1})
                self.assertEqual(result["publisher_negative_crops"]["false_positives"], 0)
                self.assertIsNone(result["false_positives_on_verified_negatives"])
                mutations = [
                    ("config.json", lambda d: d["inference"].update(confidence=0.7)),
                    ("config.json", lambda d: d["inference"].update(tile_stride=480)),
                    ("config.json", lambda d: d["inference"].update(mode="full")),
                    ("config.json", lambda d: d.update(class_name="tree")),
                    ("config.json", lambda d: d.update(architecture="yolo11s")),
                    ("model_card.json", lambda d: d["selected"].update(test={"AP50": 0.9})),
                    ("model_card.json", lambda d: d.update(independent_evaluation=True)),
                    ("model_card.json", lambda d: d["selected"]["validation"].update(objects=11)),
                    ("model_card.json", lambda d: d["selected"].update(weights_sha256="0" * 64)),
                ]
                for name, mutate in mutations:
                    with self.subTest(file=name, mutation=mutate):
                        value = json.loads(json.dumps(files[name]))
                        mutate(value)
                        (root/name).write_text(json.dumps(value))
                        with self.assertRaises(ModelUnavailableError):
                            experimental_olive_metadata()
                        (root/name).write_text(json.dumps(files[name]))
                _MODELS.pop("experimental_olive", None)
                fake = SimpleNamespace(YOLO=lambda _: SimpleNamespace(task="detect", names={0: "tree"}))
                with patch.dict(sys.modules, {"ultralytics": fake}):
                    with self.assertRaisesRegex(ModelUnavailableError, "Olive_Tree checkpoint"):
                        load_experimental_olive_detector()
                _MODELS.pop("experimental_olive", None)

    def test_meknes_olive_inference_tiles_globally_suppresses_and_thresholds_after_nms(self):
        import numpy as np
        import torch
        import experimental_olive_detector as detector

        class Boxes:
            def __init__(self, rows, cls=0):
                self.xyxy = torch.tensor([row[:4] for row in rows], dtype=torch.float32)
                self.conf = torch.tensor([row[4] for row in rows], dtype=torch.float32)
                self.cls = torch.tensor([cls] * len(rows), dtype=torch.float32)

            def __len__(self):
                return len(self.conf)

        calls = []
        scores = iter([0.95, 0.9, 0.85, 0.8])

        class Model:
            def predict(self, tile, **kwargs):
                calls.append((tile.shape[:2], kwargs))
                return [SimpleNamespace(boxes=Boxes([[100, 100, 300, 300, next(scores)],
                                                     [500, 500, 520, 520, 0.5]]))]

        metadata = {"inference": {"mode": "tile960", "tile_size": 960, "tile_stride": 720, "imgsz": 640,
                                  "prediction_floor": 0.001, "confidence": 0.75, "iou": 0.5,
                                  "max_det": 3000}, "warning": "Within-farm fixture only."}
        image = np.zeros((1000, 1000, 3), dtype=np.uint8)
        with patch.object(detector, "_decode_base64_image", return_value=image):
            with patch.object(detector, "experimental_olive_metadata", return_value=metadata):
                with patch.object(detector, "load_experimental_olive_detector", return_value=Model()):
                    result = detector.detect_experimental_olives("fixture")
        self.assertEqual(detector.tile_starts(1000, 960, 720), [0, 40])
        self.assertEqual(result["tiles"], 4)
        self.assertEqual([shape for shape, _ in calls], [(960, 960)] * 4)
        self.assertEqual(calls[0][1], {"imgsz": 640, "conf": 0.001, "iou": 0.5, "max_det": 3000,
                                       "verbose": False})
        # Tiles offset by (40, 0) and (0, 40) overlap the first box at IoU .67 and are suppressed;
        # the (40, 40) copy (IoU .47) survives; 0.5 boxes are removed only after global NMS.
        self.assertEqual([d["confidence"] for d in result["detections"]], [0.95, 0.8])
        self.assertEqual(result["detections"][1]["x"], 0.14)
        self.assertEqual(result["detections"][1]["w"], 0.2)
        self.assertEqual(result["label"], "Olive_Tree")
        self.assertNotIn("health", result["detections"][0])

        class WrongClassModel:
            def predict(self, tile, **kwargs):
                return [SimpleNamespace(boxes=Boxes([[1, 1, 5, 5, 0.9]], cls=1))]

        with patch.object(detector, "_decode_base64_image", return_value=image):
            with patch.object(detector, "experimental_olive_metadata", return_value=metadata):
                with patch.object(detector, "load_experimental_olive_detector", return_value=WrongClassModel()):
                    with self.assertRaisesRegex(ValueError, "Unexpected predicted class"):
                        detector.detect_experimental_olives("fixture")

    def test_drone_v2_registry_binds_evaluated_checkpoint_and_tiling(self):
        from model_registry import experimental_drone_v2_metadata

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root / "best.pt"
            weights.write_bytes(b"fixture Kaggle drone v2 checkpoint")
            digest = sha256(weights)
            validation = {
                "AP50": 0.9476, "mAP50-95": 0.5744, "precision": 0.8945,
                "recall": 0.922, "F1": 0.908, "count_MAE": 3.67,
                "count_bias": 3.67, "scenes": 3, "objects": 359, "confidence": 0.65,
            }
            external_metrics = {
                "AP50": 0.0111, "mAP50-95": 0.0035, "precision": 0.0, "recall": 0.0,
                "F1": 0.0, "count_MAE": 25.26, "count_bias": -25.26,
                "scenes": 19, "objects": 482, "confidence": 0.65,
            }
            card = {
                "domain": "experimental_drone_v2", "version": "fixture",
                "status": "EXPERIMENTAL_NOT_DEPLOYED", "deployed_to_application": False,
                "selected": {"tag": "v2_n_multires", "architecture": "yolo11n",
                             "class": "Olive_Tree", "weights_sha256": digest,
                             "independent_evaluation": False},
                "policy": {"imgsz": 640, "prediction_floor": 0.001, "nms_iou": 0.5, "max_det": 3000},
                "validation": validation,
                "split": {
                    "protocol": "meknes_exploratory_spatial_holdout_v1",
                    "independent_evaluation": False, "test": None,
                    "sizes": {
                        "train": {"original_images": 15, "annotation_instances": 2057, "source_groups": 1},
                        "val": {"original_images": 3, "annotation_instances": 359, "source_groups": 1},
                    },
                },
                "external_holdout": {
                    "source": "SPADE OC2, Zenodo record 21510492, CC BY 4.0",
                    "species_verified": False, "independent_site_count": 1,
                    "independent_flight_count": 1, "tiles": 19, "objects": 482,
                    "verified_negative_scenes": 0, "used_for_model_selection": False,
                    "tile1440": external_metrics,
                },
                "limitations": ["Fixture only; Meknès validation is not independent."],
            }
            config = {
                "domain": "experimental_drone_v2", "version": "fixture",
                "run": "v2_n_multires", "architecture": "yolo11n", "class_name": "Olive_Tree",
                "source": "fixture", "weights": "best.pt", "model_card": "model_card.json",
                "weights_sha256": digest,
                "inference": {
                    "mode": "tile1440", "tile_size": 1440, "tile_stride": 1080, "imgsz": 640,
                    "prediction_floor": 0.001, "confidence": 0.65, "iou": 0.5, "max_det": 3000,
                },
            }
            (root / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with patch.dict(os.environ, {"OLIVESMART_EXPERIMENTAL_DRONE_V2_CONFIG": str(config_path)}):
                result = experimental_drone_v2_metadata()
                self.assertEqual(result["domain"], "experimental_drone_v2")
                self.assertEqual(result["inference"]["tile_size"], 1440)
                self.assertFalse(result["dataset"]["independent"])
                self.assertEqual(result["external_holdout"]["tiles"], 19)
                self.assertEqual(result["external_holdout"]["tile1440"]["F1"], 0.0)

                config["inference"]["tile_stride"] = 720
                config_path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaisesRegex(ModelUnavailableError, "inference"):
                    experimental_drone_v2_metadata()

    def test_drone_v2_detection_uses_the_evaluated_1440_px_windows(self):
        import numpy as np
        import experimental_olive_detector as detector

        calls = []

        class Model:
            def predict(self, tile, **kwargs):
                calls.append((tile.shape[:2], kwargs))
                return [SimpleNamespace(boxes=None)]

        metadata = {
            "inference": {"mode": "tile1440", "tile_size": 1440, "tile_stride": 1080,
                          "imgsz": 640, "prediction_floor": 0.001, "confidence": 0.65,
                          "iou": 0.5, "max_det": 3000},
            "warning": "External holdout performance is weak.",
        }
        image = np.zeros((1500, 1500, 3), dtype=np.uint8)
        with patch.object(detector, "_decode_base64_image", return_value=image):
            with patch.object(detector, "experimental_drone_v2_metadata", return_value=metadata):
                with patch.object(detector, "load_experimental_drone_v2_detector", return_value=Model()):
                    result = detector.detect_experimental_drone_v2("fixture")
        self.assertEqual(result["tiles"], 4)
        self.assertEqual([shape for shape, _ in calls], [(1440, 1440)] * 4)
        self.assertEqual(calls[0][1], {"imgsz": 640, "conf": 0.001, "iou": 0.5,
                                       "max_det": 3000, "verbose": False})
        self.assertEqual(result["warning"], metadata["warning"])

    def test_accelerated_openvino_runtime_hash_and_fallback_are_enforced(self):
        import importlib.util
        import numpy as np
        import satellite_inference as inference

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root / "best.pt"
            weights.write_bytes(b"fixture pytorch weights")
            w_sha = sha256(weights)
            ov_dir = root / "best_openvino_model"
            ov_dir.mkdir()
            (ov_dir / "best.xml").write_bytes(b"<net/>")
            (ov_dir / "best.bin").write_bytes(b"openvino weights")
            (ov_dir / "metadata.yaml").write_bytes(b"batch: 1\n")
            ov_hashes = {p.name: sha256(p) for p in ov_dir.iterdir()}
            (root / "metrics.json").write_text(json.dumps({
                "domain": "satellite", "version": "ov-test", "weights_sha256": w_sha,
                "runtime": {
                    "format": "openvino", "path": "best_openvino_model",
                    "batch": 1, "optional": True,
                    "source_weights_sha256": w_sha, "artifacts_sha256": ov_hashes,
                },
            }))
            config = root / "config.json"
            config.write_text(json.dumps({"satellite": {
                "domain": "satellite", "version": "ov-test",
                "classes": ["Olive_Tree"], "weights": "best.pt", "metrics": "metrics.json",
            }}))
            loaded_calls = []

            def fake_yolo(path, task=None):
                loaded_calls.append((Path(path), task))
                return SimpleNamespace(task="detect", names={0: "Olive_Tree"})

            fake = SimpleNamespace(YOLO=fake_yolo, RTDETR=lambda _: None)
            with patch.dict(os.environ, {"OLIVESMART_MODEL_CONFIG": str(config)}):
                with patch.dict(sys.modules, {"ultralytics": fake}):
                    _MODELS.clear()
                    with patch.object(importlib.util, "find_spec", return_value=object()):
                        ov_model = load_detector("satellite")
                    self.assertEqual(loaded_calls[-1], (ov_dir, "detect"))
                    self.assertEqual(getattr(ov_model, "_olivesmart_batch"), 1)
                    self.assertEqual(getattr(ov_model, "_olivesmart_runtime"), "openvino")

                    # Verify detect_crowns honors batch=1 on _olivesmart_batch models
                    seen_batches = []
                    class FakeOvModel:
                        _olivesmart_batch = 1
                        def predict(self, tiles, **_):
                            seen_batches.append(len(tiles))
                            return [SimpleNamespace(boxes=None) for _ in tiles]
                    inference.detect_crowns(FakeOvModel(), np.zeros((450, 450, 3), np.uint8), gsd_m=0.25, conf=0.2)
                    self.assertTrue(seen_batches and all(b == 1 for b in seen_batches))

                    # Missing openvino falls back to verified .pt
                    _MODELS.clear()
                    with patch.object(importlib.util, "find_spec", return_value=None):
                        pt_model = load_detector("satellite")
                    self.assertEqual(loaded_calls[-1], (weights, None))
                    self.assertIsNone(getattr(pt_model, "_olivesmart_runtime", None))

                    # Git LF vs CRLF line endings on best.xml / metadata.yaml must remain valid, while tampered XML fails closed
                    orig_xml = (ov_dir / "best.xml").read_bytes()
                    (ov_dir / "best.xml").write_bytes(b"<net>\r\n<layers/>\r\n</net>\r\n")
                    crlf_sha = sha256(ov_dir / "best.xml")
                    m_data = json.loads((root / "metrics.json").read_text())
                    m_data["runtime"]["artifacts_sha256"]["best.xml"] = crlf_sha
                    (root / "metrics.json").write_text(json.dumps(m_data))
                    (ov_dir / "best.xml").write_bytes(b"<net>\n<layers/>\n</net>\n")
                    _MODELS.clear()
                    with patch.object(importlib.util, "find_spec", return_value=object()):
                        ov_lf_model = load_detector("satellite")
                    self.assertEqual(getattr(ov_lf_model, "_olivesmart_runtime"), "openvino")
                    (ov_dir / "best.xml").write_bytes(b"<net>\n<tampered/>\n</net>\n")
                    _MODELS.clear()
                    with self.assertRaisesRegex(ModelUnavailableError, "hash mismatch"):
                        load_detector("satellite")
                    (ov_dir / "best.xml").write_bytes(orig_xml)

                    # Corrupted runtime artifact must fail closed
                    (ov_dir / "best.bin").write_bytes(b"tampered")
                    _MODELS.clear()
                    with self.assertRaisesRegex(ModelUnavailableError, "hash mismatch"):
                        load_detector("satellite")
                _MODELS.clear()

    def test_drone_video_416_runtime_uses_fast_openvino_and_falls_back_cleanly(self):
        import importlib.util
        import numpy as np
        from model_registry import load_drone_video_detector

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root / "drone_best.pt"
            weights.write_bytes(b"fixture drone weights")
            w_sha = sha256(weights)
            ov_dir = root / "best_openvino_model_416"
            ov_dir.mkdir()
            (ov_dir / "best.xml").write_bytes(b"<net/>")
            (ov_dir / "best.bin").write_bytes(b"ov416")
            (ov_dir / "metadata.yaml").write_bytes(b"names: {0: Olive_Tree}")
            metrics = {
                "domain": "drone",
                "version": "kaggle-v3-fixture",
                "weights_sha256": w_sha,
                "runtime_variants": {
                    "video_416": {
                        "format": "openvino", "path": "best_openvino_model_416",
                        "batch": 1, "imgsz": 416, "optional": True,
                        "source_weights_sha256": w_sha,
                        "artifacts_sha256": {
                            "best.bin": sha256(ov_dir / "best.bin"),
                            "best.xml": sha256(ov_dir / "best.xml"),
                            "metadata.yaml": sha256(ov_dir / "metadata.yaml"),
                        },
                    }
                },
            }
            metrics_path = root / "drone_metrics.json"
            metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
            config = root / "config.json"
            config.write_text(json.dumps({
                "drone": {
                    "domain": "drone", "version": "kaggle-v3-fixture",
                    "architecture": "yolo11s", "classes": ["Olive_Tree"],
                    "weights": str(weights), "metrics": str(metrics_path),
                }
            }), encoding="utf-8")

            raw_out = np.zeros((1, 5, 2), dtype=np.float32)
            raw_out[0, :, 0] = [208.0, 208.0, 40.0, 40.0, 0.85]
            raw_out[0, :, 1] = [100.0, 100.0, 30.0, 30.0, 0.10]

            class FakeInferReq:
                def infer(self, _):
                    return {"out": raw_out}

            class FakeCompiled:
                def output(self, _):
                    return "out"
                def create_infer_request(self):
                    return FakeInferReq()

            class FakeCore:
                def compile_model(self, *_args, **_kwargs):
                    return FakeCompiled()

            fake_ov = SimpleNamespace(Core=FakeCore)
            fake_ultra = SimpleNamespace(YOLO=lambda p: SimpleNamespace(task="detect", names={0: "Olive_Tree"}), RTDETR=lambda _: None)
            with patch.dict(os.environ, {"OLIVESMART_MODEL_CONFIG": str(config)}):
                with patch.dict(sys.modules, {"openvino": fake_ov, "ultralytics": fake_ultra}):
                    _MODELS.clear()
                    with patch.object(importlib.util, "find_spec", return_value=object()):
                        fast_m = load_drone_video_detector()
                    self.assertEqual(getattr(fast_m, "_olivesmart_runtime"), "openvino-direct")
                    preds = fast_m.predict(np.zeros((320, 480, 3), dtype=np.uint8), imgsz=416, conf=0.35, iou=0.50)
                    self.assertEqual(len(preds[0].boxes), 1)
                    self.assertGreater(float(preds[0].boxes.conf.numpy()[0]), 0.80)
                    iterated = list(preds[0].boxes)
                    self.assertEqual(len(iterated), 1)
                    self.assertEqual(len(iterated[0].xyxy[0].tolist()), 4)
                    self.assertGreater(float(iterated[0].conf[0]), 0.80)

                    # Missing openvino falls back transparently to load_detector("drone")
                    _MODELS.clear()
                    with patch.object(importlib.util, "find_spec", return_value=None):
                        fallback_m = load_drone_video_detector()
                    self.assertIsNone(getattr(fallback_m, "_olivesmart_runtime", None))
                _MODELS.clear()


class EvaluationTests(unittest.TestCase):
    def test_groups_are_global_across_sensors_before_tiling(self):
        rows = [{"scene_id": f"{g}-{d}-{kind}", "group_id": str(g), "sensor": d,
                 "boxes": [[0, 0, 10, 10]] if kind else []}
                for g in range(12) for d in ("satellite", "drone") for kind in (0, 1)]
        split = grouped_split(rows)
        groups = [{r["group_id"] for r in split[p]} for p in ("train", "val", "test")]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual(grouped_split(rows), split)

    def test_drone_only_split_keeps_group_and_negative_requirements(self):
        rows = [{"scene_id": f"{g}-drone-{negative}", "group_id": str(g), "sensor": "drone",
                 "boxes": [] if negative else [[0, 0, 10, 10]]}
                for g in range(12) for negative in (False, True)]
        split = grouped_split(rows)
        groups = [{r["group_id"] for r in split[p]} for p in ("train", "val", "test")]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        sizes = split_sizes(split)
        self.assertEqual(set(sizes["train"]), {"drone"})
        self.assertEqual(sizes["test"]["drone"]["negative_scenes"], len(groups[2]))
        with self.assertRaisesRegex(ValueError, "negative scenes"):
            grouped_split([r for r in rows if r["boxes"]])

    def test_scene_counts_and_negative_fp_are_computed(self):
        rows = [{"scene_id": "positive", "group_id": "a", "boxes": [[0, 0, 10, 10]], "area_ha": 1},
                {"scene_id": "negative", "group_id": "b", "boxes": [], "area_ha": 2}]
        predictions = {"positive": {"boxes": nms([[0, 0, 10, 10, .9], [0, 0, 10, 10, .8]]), "latency_ms": 2},
                       "negative": {"boxes": [[20, 20, 30, 30, .7]], "latency_ms": 4}}
        metrics = scene_metrics(rows, predictions)
        self.assertEqual(metrics["AP50"], 1)
        self.assertEqual(metrics["count_MAE_per_scene"], .5)
        self.assertEqual(metrics["precision"], .5)
        self.assertEqual(metrics["negative_FP_per_ha"], .5)
        predictions["positive"]["boxes"] = []
        metrics = scene_metrics(rows, predictions)
        self.assertEqual(metrics["AP50"], 0)
        self.assertEqual(metrics["count_MAE_per_scene"], 1)
        rows[1]["area_ha"] = 0
        self.assertIsNone(scene_metrics(rows, predictions)["negative_FP_per_ha"])

    def test_manifest_clipping_is_audited_and_groups_required(self):
        from PIL import Image
        import csv
        fields = ["scene_id", "group_id", "group_evidence", "sensor", "image", "label",
                  "source", "licence", "species_verified", "negative_verified", "is_full_scene"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (100, 100)).save(root/"scene.png")
            (root/"scene.txt").write_text("0 .95 .5 .2 .2")
            manifest = root/"manifest.csv"
            row = dict(zip(fields, ["scene", "parcel-a", "flight-log", "drone", "scene.png", "scene.txt",
                                    "olive-test-fixture", "fixture", "true", "false", "true"]))
            def write():
                with manifest.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerow(row)
            write()
            with self.assertRaisesRegex(ValueError, "1 boxes cross"):
                read_manifest(manifest, root)
            rows, audit = read_manifest(manifest, root, clip_boxes=True)
            self.assertEqual(audit["clipped_boxes"], 1)
            self.assertEqual(rows[0]["boxes"][0][2], 100)
            row["group_id"] = ""
            write()
            with self.assertRaisesRegex(ValueError, "group_id"):
                read_manifest(manifest, root)

    def test_manifest_accepts_verified_negative_without_olive_species_claim(self):
        from PIL import Image
        import csv
        fields = ["scene_id", "group_id", "group_evidence", "sensor", "image", "label",
                  "source", "licence", "species_verified", "negative_verified", "is_full_scene"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (100, 100)).save(root/"negative.png")
            (root/"negative.txt").write_text("")
            manifest = root/"manifest.csv"
            row = dict(zip(fields, ["negative", "parcel-a", "survey-log", "drone", "negative.png",
                                    "negative.txt", "verified-survey", "fixture", "false", "true", "true"]))
            with manifest.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow(row)
            rows, _ = read_manifest(manifest, root)
            self.assertEqual(rows[0]["boxes"], [])

    def test_benchmark_selects_on_validation_and_exports_test_without_tuning(self):
        calls = []
        split = {p: [dict(scene_id=f"{p}-{d}-{negative}", group_id=p, group_evidence="fixture",
                         sensor=d, source="test-fixture", licence="fixture", image_sha256="fixture",
                         label_sha256="fixture", split=p, area_ha=1,
                         boxes=[] if negative else [[0, 0, 10, 10]])
                     for d in ("satellite", "drone") for negative in (False, True)]
                 for p in ("train", "val", "test")}
        class FakeModel:
            names = {0: "Olive_Tree"}
            def __init__(self, path):
                checkpoint = Path(path)
                self.architecture = checkpoint.read_text() if checkpoint.is_absolute() else checkpoint.stem
            def train(self, **args):
                path = Path(args["project"])/args["name"]/"weights"/"best.pt"
                path.parent.mkdir(parents=True)
                path.write_text(self.architecture)
            def predict(self, *args, **kwargs):
                return []
        def predict(model, rows, mode):
            partition = rows[0]["split"]
            calls.append((partition, model.architecture))
            # Better model on validation, bad on test: test must not change the choice.
            correct = partition == "val" and model.architecture == "yolo11m"
            return {r["scene_id"]: {"boxes": [[0, 0, 10, 10, .95]] if correct and r["boxes"] else [],
                                    "latency_ms": 1} for r in rows}
        fake_torch = SimpleNamespace(__version__="fixture", cuda=SimpleNamespace(empty_cache=lambda: None,
                                                                                get_device_name=lambda _: "test-only"))
        fake_ultra = SimpleNamespace(__version__="fixture", YOLO=FakeModel, RTDETR=FakeModel)
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(sys.modules, {"torch": fake_torch, "ultralytics": fake_ultra}), \
                patch("notebooks.olive_colab_pipeline.predict_scenes", side_effect=predict):
            output = Path(temp)/"results"
            comparisons, winners = benchmark(split, Path(temp)/"data", output, ["yolo11s", "yolo11m"], epochs=1)
            self.assertEqual(len(comparisons), 12)
            self.assertEqual([arch for p, arch in calls if p == "test"], ["yolo11m", "yolo11m"])
            for domain in ("satellite", "drone"):
                self.assertEqual(winners[domain]["architecture"], "yolo11m")
                self.assertEqual(winners[domain]["AP50"], 0)
                self.assertFalse(winners[domain]["application_pipeline_evaluated"])
                config = json.loads((output/"models/config.json").read_text())[domain]
                self.assertEqual(config["classes"], ["Olive_Tree"])
                self.assertTrue((output/"models"/config["weights"]).is_file())

    def test_benchmark_exports_drone_without_requiring_satellite(self):
        split = {
            partition: [
                {"scene_id": f"{partition}-positive", "group_id": f"{partition}-group",
                 "group_evidence": "verified flight log", "sensor": "drone", "source": "fixture",
                 "licence": "fixture", "image_sha256": "image", "label_sha256": "label",
                 "split": partition, "area_ha": 1, "boxes": [[0, 0, 10, 10]]},
                {"scene_id": f"{partition}-negative", "group_id": f"{partition}-group",
                 "group_evidence": "verified flight log", "sensor": "drone", "source": "fixture",
                 "licence": "fixture", "image_sha256": "image", "label_sha256": "label",
                 "split": partition, "area_ha": 1, "boxes": []},
            ] for partition in ("train", "val", "test")
        }

        class FakeModel:
            names = {0: "Olive_Tree"}
            def __init__(self, path):
                self.architecture = Path(path).stem
            def train(self, **args):
                best = Path(args["project"])/args["name"]/"weights"/"best.pt"
                best.parent.mkdir(parents=True)
                best.write_text(self.architecture)
            def predict(self, *args, **kwargs):
                return []

        fake_torch = SimpleNamespace(__version__="fixture", cuda=SimpleNamespace(
            empty_cache=lambda: None, get_device_name=lambda _: "test-only"))
        fake_ultra = SimpleNamespace(__version__="fixture", YOLO=FakeModel, RTDETR=FakeModel)
        def predictions(_model, rows, _mode):
            return {r["scene_id"]: {"boxes": [[0, 0, 10, 10, .9]] if r["boxes"] else [],
                                    "latency_ms": 1} for r in rows}

        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(sys.modules, {"torch": fake_torch, "ultralytics": fake_ultra}), \
                patch("notebooks.olive_colab_pipeline.predict_scenes", side_effect=predictions):
            output = Path(temp)/"results"
            comparisons, winners = benchmark(split, Path(temp)/"data", output, ["yolo11s"], epochs=1)
            config = json.loads((output/"models/config.json").read_text())
            self.assertEqual(set(winners), {"drone"})
            self.assertEqual(len(comparisons), 3)
            self.assertEqual(set(config), {"drone"})
            self.assertTrue((output/"models/drone/best.pt").is_file())


class NotebookTests(unittest.TestCase):
    def test_notebook_download_rejects_corrupt_archive(self):
        import ast
        import hashlib
        import shutil
        import subprocess

        nb = json.loads(Path("notebooks/OliveSmart_reliable_colab.ipynb").read_text(encoding="utf-8"))
        source = next("".join(c["source"]) for c in nb["cells"]
                      if c["cell_type"] == "code" and "def download(" in "".join(c["source"]))
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == "download")
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            target = cache / "original.zip"
            target.write_bytes(b"verified archive bytes")
            expected = hashlib.md5(target.read_bytes()).hexdigest()
            namespace = {"CACHE": cache, "shutil": shutil, "subprocess": subprocess,
                         "hashlib": hashlib}
            exec(compile(ast.Module(body=[function], type_ignores=[]),
                         "<notebook-download>", "exec"), namespace)
            with patch.object(subprocess, "run"):
                namespace["download"]("https://example.com/original.zip", "original.zip", 0, expected)
                with self.assertRaisesRegex(RuntimeError, "Checksum failed"):
                    namespace["download"]("https://example.com/original.zip", "original.zip", 0, "0" * 32)

    def test_notebook_is_standalone_and_not_executed(self):
        nb = json.loads(Path("notebooks/OliveSmart_reliable_colab.ipynb").read_text(encoding="utf-8"))
        helper = Path("notebooks/olive_colab_pipeline.py").read_text()
        self.assertIn(helper, ["".join(c["source"]) for c in nb["cells"]])
        collection = next("".join(c["source"]) for c in nb["cells"]
                          if c["cell_type"] == "code" and "DOWNLOAD_OTD" in "".join(c["source"]))
        self.assertIn("DOWNLOAD_OTD = True", collection)
        install = "".join(next(c for c in nb["cells"] if c["cell_type"] == "code")["source"])
        self.assertNotIn("huggingface-hub==", install)
        self.assertNotIn("raise", install)
        training = next("".join(c["source"]) for c in nb["cells"]
                        if c["cell_type"] == "code" and "comparison, winners = benchmark(" in "".join(c["source"]))
        self.assertTrue(training.startswith("if not torch.cuda.is_available():\n    raise RuntimeError"))
        config = next("".join(c["source"]) for c in nb["cells"]
                      if c["cell_type"] == "code" and "RUN_ID = " in "".join(c["source"]))
        self.assertLess(config.index("drive.mount("), config.index("OUT.mkdir("))
        collector = Path("notebooks/olive_data_preparation.py").read_text(encoding="utf-8")
        self.assertIn(collector, ["".join(c["source"]) for c in nb["cells"]])
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
                source = "".join(cell["source"])
                if not source.startswith("%"):
                    compile(source, "<notebook-cell>", "exec")


class PythonApiTests(unittest.TestCase):
    def test_http_coverage_failure_and_complete_zero_without_model_runtime(self):
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer
        fake_detect = SimpleNamespace(analyze_satellite_polygon=lambda v: {"trees": [], "coverage": tile_bounds(v)[1]})
        fake_drone = SimpleNamespace(analyze_drone_image=lambda *a, **kw: {}, VIDEO_TRACKER_MANAGER=None)
        fake_experimental = SimpleNamespace(detect_experimental_trees=lambda _: {
            "analysisStatus": "EXPERIMENTAL_ONLY",
            "label": "tree",
            "totalDetections": 1,
            "detections": [{"id": 1, "class_id": 0, "class_name": "tree", "confidence": 0.9,
                            "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}],
            "warning": "Not an olive count.",
        })
        fake_olive = SimpleNamespace(detect_experimental_olives=lambda _: {},
                                     detect_experimental_drone_v2=lambda _: {})
        spec = importlib.util.spec_from_file_location("test_ai_server", "ai_engine_server.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"detect_any_polygon": fake_detect, "drone_media_analyzer": fake_drone,
                                      "experimental_tree_detector": fake_experimental,
                                      "experimental_olive_detector": fake_olive}):
            spec.loader.exec_module(module)
        with patch.object(module, "model_metadata", return_value={"domain": "satellite", "version": "fixture"}) as metadata:
            server = ThreadingHTTPServer(("127.0.0.1", 0), module.OliveDetectionHandler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                def post(vertices):
                    req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/api/v1/analyze-parcel",
                                                 data=json.dumps({"vertices": vertices}).encode(),
                                                 headers={"Content-Type": "application/json"})
                    return urllib.request.urlopen(req)
                small = [{"lat": 31.634, "lng": -7.965}, {"lat": 31.634, "lng": -7.964},
                         {"lat": 31.633, "lng": -7.964}]
                with post(small) as response:
                    result = json.load(response)
                    self.assertEqual(response.status, 200)
                    self.assertEqual(result["analysisStatus"], "COMPLETE")
                    self.assertEqual(result["totalTrees"], 0)
                    self.assertIn("not field", result["healthWarning"])
                large = [dict(v) for v in small]
                large[1]["lng"] += .03
                with self.assertRaises(urllib.error.HTTPError) as error:
                    post(large)
                self.assertEqual(error.exception.code, 422)
                self.assertEqual(json.load(error.exception)["coverage"]["status"], "NOT_ANALYZED")

                def drone_only(domain):
                   if domain == "satellite":
                       raise ModelUnavailableError("No satellite model configured")
                   return {"domain": "drone", "version": "fixture", "AP50": 0.94}

                metrics_url = f"http://127.0.0.1:{server.server_port}/api/v1/model-metrics"
                metadata.side_effect = drone_only
                with self.assertRaises(urllib.error.HTTPError) as error:
                    post(small)
                failure = json.load(error.exception)
                self.assertEqual(error.exception.code, 503)
                self.assertEqual(failure["code"], "MODEL_UNAVAILABLE")
                self.assertEqual(failure["domain"], "satellite")
                with urllib.request.urlopen(metrics_url) as response:
                   result = json.load(response)
                   self.assertEqual(response.status, 200)
                   self.assertEqual(result["drone"]["AP50"], 0.94)
                   self.assertEqual(result["satellite"]["status"], "MODEL_UNAVAILABLE")
                metadata.side_effect = ModelUnavailableError("No model configured")
                with self.assertRaises(urllib.error.HTTPError) as error:
                   urllib.request.urlopen(metrics_url)
                self.assertEqual(error.exception.code, 503)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_experimental_tree_endpoint_keeps_generic_class_label(self):
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer

        payload = {
            "analysisStatus": "EXPERIMENTAL_ONLY",
            "label": "tree",
            "totalDetections": 1,
            "detections": [{"id": 1, "class_id": 0, "class_name": "tree", "confidence": 0.9,
                            "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}],
            "warning": "Not an olive count.",
        }
        fake_detect = SimpleNamespace(analyze_satellite_polygon=lambda v: {"trees": [], "coverage": tile_bounds(v)[1]})
        fake_drone = SimpleNamespace(analyze_drone_image=lambda *a, **kw: {}, VIDEO_TRACKER_MANAGER=None)
        fake_experimental = SimpleNamespace(detect_experimental_trees=lambda _: payload)
        olive_payload = {**payload, "label": "Olive_Tree",
                         "detections": [{**payload["detections"][0], "class_name": "Olive_Tree"}]}
        fake_olive = SimpleNamespace(detect_experimental_olives=lambda _: olive_payload,
                                     detect_experimental_drone_v2=lambda _: olive_payload)
        spec = importlib.util.spec_from_file_location("test_ai_server_experimental", "ai_engine_server.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"detect_any_polygon": fake_detect, "drone_media_analyzer": fake_drone,
                                      "experimental_tree_detector": fake_experimental,
                                      "experimental_olive_detector": fake_olive}):
            spec.loader.exec_module(module)
        server = ThreadingHTTPServer(("127.0.0.1", 0), module.OliveDetectionHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}/api/v1/experimental/tree-detection",
                data=json.dumps({"image_base64": "fixture"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request) as response:
                result = json.load(response)
            self.assertEqual(result["analysisStatus"], "EXPERIMENTAL_ONLY")
            self.assertEqual(result["label"], "tree")
            self.assertNotIn("totalOliveTrees", result)
            self.assertEqual(result["detections"][0]["class_name"], "tree")
            invalid = urllib.request.Request(request.full_url, data=b'[]',
                                             headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(invalid)
            self.assertEqual(error.exception.code, 400)
            self.assertEqual(json.load(error.exception)["analysisStatus"], "NOT_ANALYZED")
            with patch.object(module, "experimental_tree_metadata", side_effect=ModelUnavailableError("missing export")):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/v1/experimental/tree-model")
                self.assertEqual(error.exception.code, 503)
                self.assertEqual(json.load(error.exception)["domain"], "experimental_tree")
            olive = urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}/api/v1/experimental/olive-detection",
                data=json.dumps({"image_base64": "fixture"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(olive) as response:
                result = json.load(response)
            self.assertEqual(result["label"], "Olive_Tree")
            self.assertEqual(result["detections"][0]["class_name"], "Olive_Tree")
            with patch.object(module, "experimental_olive_metadata", side_effect=ModelUnavailableError("missing")):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/v1/experimental/olive-model")
                self.assertEqual(error.exception.code, 503)
                self.assertEqual(json.load(error.exception)["domain"], "experimental_olive")
            with patch.object(module, "detect_experimental_olives", side_effect=ModelUnavailableError("missing")):
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(olive)
                self.assertEqual(error.exception.code, 503)
                self.assertEqual(json.load(error.exception)["domain"], "experimental_olive")
            v2_url = f"http://127.0.0.1:{server.server_port}/api/v1/experimental/drone-v2-detection"
            v2_request = urllib.request.Request(
                v2_url, data=json.dumps({"image_base64": "fixture"}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(v2_request) as response:
                result = json.load(response)
            self.assertEqual(result["label"], "Olive_Tree")
            with patch.object(module, "experimental_drone_v2_metadata", return_value={
                "status": "EXPERIMENTAL", "domain": "experimental_drone_v2"}):
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{server.server_port}/api/v1/experimental/drone-v2-model") as response:
                    self.assertEqual(json.load(response)["domain"], "experimental_drone_v2")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
