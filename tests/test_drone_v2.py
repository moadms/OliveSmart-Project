import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from notebooks import olive_drone_v2 as v2
from drone_media_analyzer import _classify_crops_hybrid, _detect_video_v2, _gray_world, analyze_drone_image, DroneVideoTrackerManager


class DroneV2Tests(unittest.TestCase):
    def test_video_v2_filters_by_roi_and_preserves_coordinates(self):
        boxes = [
            SimpleNamespace(cls=[0], xyxy=[np.array([10, 10, 30, 30])], conf=[0.8]),
            SimpleNamespace(cls=[0], xyxy=[np.array([70, 70, 90, 90])], conf=[0.9]),
        ]
        model = SimpleNamespace(predict=lambda *a, **kw: [SimpleNamespace(boxes=boxes)])
        roi = np.array([[0, 0], [50, 0], [50, 50], [0, 50]], dtype=np.int32)
        with patch("model_registry.load_experimental_drone_v2_detector", return_value=model):
            self.assertEqual(_detect_video_v2(np.zeros((100, 100, 3), np.uint8), roi),
                             [(10., 10., 30., 30., 0.8)])

    def test_switching_video_detector_clears_previous_tracker_ids(self):
        manager = DroneVideoTrackerManager()
        frame = np.ones((100, 100, 3), dtype=np.uint8) * 100
        detection = [(10., 10., 30., 30., 0.8)]
        health = [("SAIN", .8, 0., 0., .8, .1, .1, 0., 0.)]
        with patch("drone_media_analyzer._decode_base64_image", return_value=frame), \
             patch("drone_media_analyzer._detect_uav_trees", return_value=detection), \
             patch("drone_media_analyzer._detect_video_v2", return_value=detection), \
             patch("drone_media_analyzer._classify_crops_hybrid", return_value=health):
            manager.track_frame("test", "image")
            second = manager.track_frame("test", "image")
            changed = manager.track_frame("test", "image", detector="experimental_v2")
        self.assertEqual(second["frameIndex"], 2)
        self.assertEqual(changed["frameIndex"], 1)
        self.assertEqual(changed["cumulativeUniqueTrees"], 1)

    def test_unknown_video_detector_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown video detector"):
            DroneVideoTrackerManager().track_frame("test", "image", detector="other")

    def test_window_starts_cover_end_without_gaps(self):
        self.assertEqual(v2.window_starts(600, 960, 0.25), [0])
        starts = v2.window_starts(2500, 960, 0.25)
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1] + 960, 2500)
        self.assertTrue(all(b - a <= 720 for a, b in zip(starts, starts[1:])))

    def test_video_degradation_is_deterministic(self):
        image = Image.new("RGB", (240, 160), (60, 130, 40))
        first = v2.video_degrade(image, v2._rng("scene-1", 42))
        second = v2.video_degrade(image, v2._rng("scene-1", 42))
        self.assertEqual(first.size, image.size)
        self.assertEqual(first.tobytes(), second.tobytes())

    def test_video_augmentation_is_train_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "scene.jpg"
            Image.new("RGB", (64, 64), (60, 130, 40)).save(image)
            row = {"scene_id": "scene", "image": str(image), "boxes": [[16, 16, 32, 32]]}
            policy = dict(v2.POLICY, imgsz=64, train_windows=[64], video_variant_windows=[64])
            counts = v2.build_training_tiles({"train": [row], "val": [row]}, root / "tiles", policy)
            self.assertEqual(counts["train"]["video_variants"], 1)
            self.assertEqual(counts["val"]["video_variants"], 0)
            self.assertEqual(len(list((root / "tiles" / "images" / "val").glob("*.jpg"))), 1)

    def test_crop_boxes_separates_visible_and_ignored_crowns(self):
        boxes, ignored = v2.crop_boxes(
            [[0, 0, 10, 10], [90, 90, 110, 110]], 0, 0, 100, 100, 0.5, 0.6)
        self.assertEqual(boxes, [[0.0, 0.0, 5.0, 5.0]])
        self.assertEqual(ignored, [[45.0, 45.0, 50.0, 50.0]])

    def test_spade_reader_never_turns_unlabelled_or_empty_tiles_into_negatives(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (20, 20)).save(root / "tile_a.tif")
            Image.new("RGB", (20, 20)).save(root / "tile_b.tif")
            Image.new("RGB", (20, 20)).save(root / "tile_c.tif")
            (root / "tile_a.json").write_text(json.dumps({
                "shapes": [{"label": "plant", "points": [[2, 3], [8, 3], [8, 9], [2, 9]]}]}))
            (root / "tile_b.json").write_text(json.dumps({"shapes": []}))
            rows, audit = v2.read_spade_rows(root)
            self.assertEqual([row["scene_id"] for row in rows], ["tile_a"])
            self.assertEqual(rows[0]["boxes"], [[2.0, 3.0, 8.0, 9.0]])
            self.assertEqual(audit["audit"]["tiffs"], 3)
            self.assertEqual(audit["audit"]["annotated_tiles"], 1)
            self.assertEqual(audit["negative_scenes_verified"], 0)
            self.assertEqual(len(audit["skipped"]), 2)

    def test_spade_reader_rejects_unexpected_class(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (20, 20)).save(root / "tile.tif")
            (root / "tile.json").write_text(json.dumps({
                "shapes": [{"label": "tree", "points": [[2, 3], [8, 3], [8, 9]]}]}))
            with self.assertRaisesRegex(ValueError, "unrecognized label"):
                v2.read_spade_rows(root)

    def test_spade_rgb_uses_only_the_three_color_channels(self):
        bands = np.zeros((8, 8, 7), dtype=np.uint16)
        bands[:, :, 0] = 1000
        bands[:, :, 1] = 2000
        bands[:, :, 2] = 3000
        image = v2._spade_rgb(bands)
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (8, 8))
        with self.assertRaisesRegex(ValueError, "seven-channel"):
            v2._spade_rgb(bands[:, :, :4])

    def test_gray_world_lut_balances_high_res_frame_ignoring_sky(self):
        img = np.zeros((720, 960, 3), dtype=np.uint8)
        img[180:, :, :] = (55, 95, 130)
        img[:180, :, :] = (230, 150, 90)
        img[300:360, 200:260, :] = (35, 155, 55)
        balanced = _gray_world(img)
        self.assertEqual(balanced.shape, img.shape)
        self.assertEqual(balanced.dtype, np.uint8)
        mean_bgr = balanced[200:260, 400:460, :].mean(axis=(0, 1))
        self.assertLess(abs(mean_bgr[0] - mean_bgr[2]), 12.0)
        with patch("drone_media_analyzer.get_health_model", return_value=None):
            out = _classify_crops_hybrid(img, balanced, [(200.0, 300.0, 260.0, 360.0)])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][0], "SAIN")

    def test_green_meadow_does_not_flip_healthy_olive_to_suspect(self):
        meadow = np.zeros((368, 480, 3), dtype=np.uint8)
        meadow[30:338, :, :] = (40, 185, 50)
        meadow[120:200, 180:260, :] = (96, 155, 117)
        balanced = _gray_world(meadow)
        with patch("drone_media_analyzer.get_health_model", return_value=None):
            out = _classify_crops_hybrid(meadow, balanced, [(180.0, 120.0, 260.0, 200.0)])
        self.assertEqual(out[0][0], "SAIN")

    def test_unknown_image_detector_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown image detector"):
            analyze_drone_image("unused", detector="unknown")

    def test_image_v2_filters_by_roi_and_numbers_crowns(self):
        import base64
        import io
        arr = np.zeros((100, 100, 3), dtype=np.uint8)
        arr[10:35, 10:35, :] = (45, 170, 60)
        arr[12:32:2, 12:32:2, :] = (25, 130, 35)
        arr[65:90, 65:90, :] = (45, 170, 60)
        arr[67:87:2, 67:87:2, :] = (25, 130, 35)
        buf = io.BytesIO()
        Image.fromarray(arr[:, :, ::-1]).save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode()

        class _FakeBoxes:
            cls = np.array([0, 0])
            xyxy = SimpleNamespace(tolist=lambda: [[10, 10, 35, 35], [65, 65, 90, 90]])
            conf = SimpleNamespace(tolist=lambda: [0.88, 0.92])
            def __len__(self):
                return 2
            def __iter__(self):
                return iter([
                    SimpleNamespace(cls=[np.int64(0)], xyxy=[np.array([10, 10, 35, 35])], conf=[np.float32(0.88)]),
                    SimpleNamespace(cls=[np.int64(0)], xyxy=[np.array([65, 65, 90, 90])], conf=[np.float32(0.92)]),
                ])

        model = SimpleNamespace(predict=lambda *a, **kw: [SimpleNamespace(boxes=_FakeBoxes())])
        roi = [{"x": 0.0, "y": 0.0}, {"x": 0.5, "y": 0.0}, {"x": 0.5, "y": 0.5}, {"x": 0.0, "y": 0.5}]

        with patch("drone_media_analyzer.get_drone_model", return_value=model), \
             patch("drone_media_analyzer.get_health_model", return_value=None):
            out_std = analyze_drone_image(b64, roi_points=roi, detector="standard")
        self.assertEqual(out_std["totalTrees"], 1)
        self.assertEqual(out_std["trees"][0]["id"], 1)
        self.assertEqual(out_std["trees"][0]["health"], "SAIN")

        tiled_meta_v2 = {"inference": {"tile_size": 1440, "tile_stride": 1080, "imgsz": 640, "prediction_floor": 0.25, "confidence": 0.45, "iou": 0.5, "max_det": 3000}}
        tree_meta = {"inference": {"imgsz": 640, "confidence": 0.4, "iou": 0.5, "max_det": 3000}}
        olive_meta_v1 = {"inference": {"tile_size": 960, "tile_stride": 720, "imgsz": 640, "prediction_floor": 0.25, "confidence": 0.75, "iou": 0.5, "max_det": 3000}}

        with patch("model_registry.experimental_drone_v2_metadata", return_value=tiled_meta_v2), \
             patch("model_registry.load_experimental_drone_v2_detector", return_value=model), \
             patch("drone_media_analyzer.get_health_model", return_value=None):
            out = analyze_drone_image(b64, roi_points=roi, detector="experimental_v2")
        self.assertEqual(out["totalTrees"], 1)
        self.assertEqual(out["trees"][0]["id"], 1)
        self.assertEqual(out["trees"][0]["health"], "SAIN")

        with patch("experimental_tree_detector.experimental_tree_metadata", return_value=tree_meta), \
             patch("experimental_tree_detector.load_experimental_tree_detector", return_value=model), \
             patch("drone_media_analyzer.get_health_model", return_value=None):
            out_otd = analyze_drone_image(b64, roi_points=roi, detector="kaggle_otd")
        self.assertEqual(out_otd["totalTrees"], 1)

        with patch("model_registry.experimental_olive_metadata", return_value=olive_meta_v1), \
             patch("model_registry.load_experimental_olive_detector", return_value=model), \
             patch("drone_media_analyzer.get_health_model", return_value=None):
            out_v1 = analyze_drone_image(b64, roi_points=roi, detector="kaggle_olive_v1")
        self.assertEqual(out_v1["totalTrees"], 1)

    def test_unified_kaggle_v3_standard_detector_uses_1440_tiles_above_1800px(self):
        from drone_media_analyzer import _detect_uav_trees
        rng = np.random.default_rng(42)
        big = rng.integers(35, 180, size=(1900, 2000, 3), dtype=np.uint8)
        big[:, :, 1] = np.clip(big[:, :, 1].astype(np.int16) + 50, 0, 255).astype(np.uint8)
        calls = []

        class _FakeBoxes:
            xyxy = SimpleNamespace(tolist=lambda: [[100.0, 100.0, 160.0, 160.0]])
            conf = SimpleNamespace(tolist=lambda: [0.82])
            def __len__(self):
                return 1

        class _FakeModel:
            def predict(self, img, **kw):
                calls.append((img.shape[1], img.shape[0], kw.get("imgsz"), kw.get("iou")))
                return [SimpleNamespace(boxes=_FakeBoxes())]

        with patch("drone_media_analyzer.get_drone_model", return_value=_FakeModel()):
            det = _detect_uav_trees(big, big, imgsz=640, conf=0.30, allow_sahi=True)
        self.assertGreaterEqual(len(calls), 4)
        self.assertTrue(all(w == 1440 and h == 1440 and imgsz == 640 for w, h, imgsz, _ in calls))
        self.assertGreaterEqual(len(det), 1)

    def test_standard_detector_keeps_large_and_edge_stressed_crowns(self):
        from drone_media_analyzer import _detect_uav_trees
        img = np.random.default_rng(7).integers(40, 170, size=(640, 960, 3), dtype=np.uint8)
        img[:, :, 1] = np.clip(img[:, :, 1].astype(np.int16) + 25, 0, 255).astype(np.uint8)

        class _FakeBoxes:
            xyxy = SimpleNamespace(tolist=lambda: [[200.0, 120.0, 596.0, 445.0], [10.0, 150.0, 74.0, 366.0]])
            conf = SimpleNamespace(tolist=lambda: [0.58, 0.31])
            def __iter__(self):
                return iter([
                    SimpleNamespace(xyxy=[np.array([200.0, 120.0, 596.0, 445.0])], conf=[np.float32(0.58)]),
                    SimpleNamespace(xyxy=[np.array([10.0, 150.0, 74.0, 366.0])], conf=[np.float32(0.31)]),
                ])

        model = SimpleNamespace(predict=lambda *a, **kw: [SimpleNamespace(boxes=_FakeBoxes())])
        with patch("drone_media_analyzer.get_drone_model", return_value=model):
            det = _detect_uav_trees(img, img, imgsz=640, conf=0.30, allow_sahi=True)
        self.assertEqual(len(det), 2)

    def test_video_tracker_uses_optical_flow_between_yolo_keyframes(self):
        import cv2
        rng = np.random.default_rng(11)
        scene = rng.integers(35, 160, size=(200, 260, 3), dtype=np.uint8)
        for cx, cy in ((80, 90), (160, 95)):
            cv2.circle(scene, (cx, cy), 14, (28, 82, 32), -1)

        # Pan camera right by 6 px per frame across 5 textured frames
        frames = [scene[:, 0:220], scene[:, 6:226], scene[:, 12:232], scene[:, 18:238], scene[:, 24:244]]
        det_calls = []

        def fake_detect(bgr, *_a, **_kw):
            idx = len(det_calls)
            det_calls.append(idx)
            shift = idx * 6
            return [(66.0 - shift, 76.0, 94.0 - shift, 104.0, 0.85),
                    (146.0 - shift, 81.0, 174.0 - shift, 109.0, 0.83)]

        health = [("SAIN", .85, .4, .85, .85, .10, .05, 15., 0.),
                  ("SAIN", .85, .4, .85, .85, .10, .05, 15., 0.)]
        mgr = DroneVideoTrackerManager()
        with patch("drone_media_analyzer._decode_base64_image", side_effect=frames), \
             patch("drone_media_analyzer._detect_uav_trees", side_effect=fake_detect), \
             patch("drone_media_analyzer._classify_crops_hybrid", return_value=health):
            r1 = mgr.track_frame("flow-test", "f1", reset=True)
            r2 = mgr.track_frame("flow-test", "f2")
            r3 = mgr.track_frame("flow-test", "f3")
            r4 = mgr.track_frame("flow-test", "f4")
            r5 = mgr.track_frame("flow-test", "f5")

        # Frame 1 & Frame 5 invoke YOLO keyframe; Frames 2..4 propagate via optical flow only!
        self.assertEqual(len(det_calls), 2)
        self.assertEqual((r1["inFrameCount"], r2["inFrameCount"], r3["inFrameCount"],
                          r4["inFrameCount"], r5["inFrameCount"]), (2, 2, 2, 2, 2))
        self.assertLess(r2["tracks"][0]["cx"], r1["tracks"][0]["cx"])
        self.assertLess(r3["tracks"][0]["cx"], r2["tracks"][0]["cx"])
        self.assertLess(r4["tracks"][0]["cx"], r3["tracks"][0]["cx"])



if __name__ == "__main__":
    unittest.main()
