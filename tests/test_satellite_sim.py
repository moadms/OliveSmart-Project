import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from notebooks import olive_satellite_eval as ev
from notebooks import olive_satellite_sim as sim
import satellite_inference as inference


def _orchard(root, name, size=(480, 320), step=40, crown=24):
    images, labels = root / "images", root / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    w, h = size
    img = np.full((h, w, 3), (90, 140, 170), np.uint8)
    lines = []
    for y in range(step // 2, h - crown, step):
        for x in range(step // 2, w - crown, step):
            cv2.circle(img, (x + crown // 2, y + crown // 2), crown // 2, (40, 90, 50), -1)
            lines.append(f"0 {(x + crown / 2) / w} {(y + crown / 2) / h} {crown / w} {crown / h}")
    cv2.imwrite(str(images / f"{name}.jpg"), img)
    (labels / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
    return images / f"{name}.jpg", labels / f"{name}.txt"


class SatelliteSimTests(unittest.TestCase):
    def test_inference_upsample_factor_targets_canonical_gsd(self):
        self.assertEqual(sim.inference_upsample_factor(0.4957), 4)
        self.assertEqual(sim.inference_upsample_factor(0.254), 2)
        with self.assertRaises(ValueError):
            sim.inference_upsample_factor(0)

    def test_sampled_tile_crowns_stay_in_realistic_range(self):
        rng = np.random.default_rng(3)
        for _ in range(500):
            crown, factor = sim.sample_geometry(rng)
            self.assertGreaterEqual(crown, sim.NATIVE_CROWN_PX[0] - 1e-6)
            self.assertLessEqual(crown, sim.NATIVE_CROWN_PX[1] + 1e-6)
            self.assertGreaterEqual(crown * factor, sim.TILE_CROWN_PX[0] - 1e-6)
            self.assertLessEqual(crown * factor, sim.TILE_CROWN_PX[1] + 1e-6)

    def test_tiles_keep_only_mostly_visible_boxes_and_never_pad_black(self):
        image = np.full((700, 700, 3), 120, np.uint8)
        boxes = np.array([[10, 10, 40, 40], [620, 100, 660, 140], [300, 300, 330, 330]], np.float32)
        tiles = sim.tile_scene(image, boxes, tile=640, stride=512)
        first = next(t for t in tiles if t[2] == (0, 0))
        self.assertEqual(len(first[1]), 2)
        small = sim.tile_scene(np.full((200, 300, 3), 120, np.uint8), np.zeros((0, 4), np.float32))
        self.assertEqual(small[0][0].shape, (640, 640, 3))
        self.assertGreater(small[0][0][600:, 600:].mean(), 60)

    def test_variant_build_is_deterministic_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i in range(3):
                _orchard(root / "otd" / "train", f"t{i}")
            _orchard(root / "otd" / "val", "v0")
            photo = _orchard(root / "meknes", "DJI_0383", size=(600, 400))
            first = sim.build_variant(root / "A", [root / "otd" / "train"], [root / "otd" / "val"], [photo],
                                      seed=1, otd_passes=1, meknes_passes=1)
            second = sim.build_variant(root / "B", [root / "otd" / "train"], [root / "otd" / "val"], [photo],
                                       seed=1, otd_passes=1, meknes_passes=1)
            self.assertFalse(first["esri_used_for_training"])
            self.assertEqual(first["meknes_photos"], ["DJI_0383.jpg"])
            self.assertGreater(first["train_otd"]["boxes"], 0)
            self.assertEqual(sorted(p.name for p in (root / "A" / "train" / "images").iterdir()),
                             sorted(p.name for p in (root / "B" / "train" / "images").iterdir()))
            label = next((root / "A" / "train" / "labels").glob("*.txt")).read_text().split()
            self.assertEqual(label[0], "0")
            self.assertTrue(all(0 <= float(v) <= 1 for v in label[1:5]))
            self.assertIn("names: ['Olive_Tree']", (root / "A" / "data.yaml").read_text())
            with self.assertRaises(ValueError):
                sim.build_variant(root / "A", [root / "otd" / "train"], [root / "otd" / "val"], [], seed=1)


class _Arr:
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, xyxy):
        self.xyxy = _Arr(xyxy)
        self.conf = _Arr(np.full(len(xyxy), 0.9, np.float32))

    def __len__(self):
        return len(self.xyxy.a)


class _DarkBlobModel:
    """Stand-in detector returning the bounding box of every dark blob in each tile."""

    def predict(self, tiles, **_):
        out = []
        for tile in tiles:
            mask = (cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY) < 60).astype(np.uint8)
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            boxes = np.array([[x, y, x + w, y + h] for x, y, w, h, _ in stats[1:]], np.float32).reshape(-1, 4)
            out.append(type("R", (), {"boxes": _Boxes(boxes)})())
        return out


class SatelliteInferenceAndEvalTests(unittest.TestCase):
    def test_tiled_inference_returns_each_crown_once_in_native_pixels(self):
        image = np.full((420, 420, 3), 200, np.uint8)
        centers = [(x, y) for y in range(20, 420, 40) for x in range(20, 420, 40)]
        for x, y in centers:
            cv2.rectangle(image, (x - 5, y - 5), (x + 5, y + 5), (20, 20, 20), -1)
        boxes = inference.detect_crowns(_DarkBlobModel(), image, gsd_m=0.5, conf=0.1)
        self.assertEqual(inference.upsample_factor(0.5), 4)
        self.assertEqual(len(boxes), len(centers))
        found = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
        nearest = [np.min(np.hypot(found[:, 0] - x, found[:, 1] - y)) for x, y in centers]
        self.assertLess(max(nearest), 1.0)

    def test_polygon_analysis_falls_back_to_zoom_18_and_reports_coverage(self):
        from unittest.mock import patch
        import detect_any_polygon as dap
        from satellite_coverage import CoverageError

        def fake_tile(x, y, zoom=19):
            if zoom == 19:
                raise CoverageError("placeholder", {"status": "NOT_COVERED", "reason": "PLACEHOLDER",
                                                    "tile": [zoom, y, x]})
            tile = np.full((256, 256, 3), (90, 150, 170), np.uint8)
            for cy in range(8, 256, 16):
                for cx in range(8, 256, 16):
                    cv2.circle(tile, (cx, cy), 3, (20, 40, 25), -1)
            return tile

        polygon = [{"lat": 33.8830, "lng": -5.5435}, {"lat": 33.8830, "lng": -5.5425},
                   {"lat": 33.8822, "lng": -5.5425}, {"lat": 33.8822, "lng": -5.5435}]
        policy = {"version": "fixture", "inference": {"conf": 0.25, "target_gsd_m": 0.125}}
        with patch.object(dap, "fetch_tile", fake_tile), \
                patch.object(dap, "get_yolo_model", return_value=_DarkBlobModel()), \
                patch.object(dap, "model_metadata", return_value=policy):
            result = dap.analyze_satellite_polygon(polygon)
        coverage = result["coverage"]
        self.assertEqual((coverage["zoom"], coverage["requestedZoom"], coverage["fallbackFromZoom"]), (18, 19, 19))
        self.assertEqual(coverage["status"], "COMPLETE")
        self.assertEqual(coverage["upsampleFactor"], 4)
        self.assertTrue(coverage["limitedTo7x7"])
        self.assertGreater(len(result["trees"]), 20)
        for tree in result["trees"]:
            self.assertTrue(33.8822 <= tree["lat"] <= 33.8830 and -5.5435 <= tree["lng"] <= -5.5425)
            self.assertIsNone(tree["healthConfidence"])
            self.assertEqual(tree["healthBasis"], "PROXY_EXG_RELATIVE_TO_PARCEL")
        with patch.object(dap, "fetch_tile", fake_tile), \
                patch.object(dap, "get_yolo_model", return_value=_DarkBlobModel()), \
                patch.object(dap, "model_metadata", return_value={"version": "fixture"}):
            with self.assertRaises(Exception) as error:
                dap.analyze_satellite_polygon(polygon)
            self.assertIn("inference policy", str(error.exception))

    def test_large_parcel_above_7x7_auto_subdivides_and_deduplicates(self):
        from unittest.mock import patch
        import detect_any_polygon as dap

        def fake_tile(x, y, zoom=19):
            tile = np.full((256, 256, 3), (90, 150, 170), np.uint8)
            for cy in range(32, 256, 64):
                for cx in range(32, 256, 64):
                    cv2.circle(tile, (cx, cy), 4, (20, 40, 25), -1)
            return tile

        # ~10x10 z19 tiles (> 7x7, well within MAX_SUBDIV_AXIS=28)
        large_poly = [
            {"lat": 31.6370, "lng": -7.9685},
            {"lat": 31.6370, "lng": -7.9615},
            {"lat": 31.6310, "lng": -7.9615},
            {"lat": 31.6310, "lng": -7.9685},
        ]
        policy = {"version": "fixture-subdiv", "inference": {"conf": 0.25, "target_gsd_m": 0.25}}
        with patch.object(dap, "fetch_tile", fake_tile), \
                patch.object(dap, "get_yolo_model", return_value=_DarkBlobModel()), \
                patch.object(dap, "model_metadata", return_value=policy):
            result = dap.analyze_satellite_polygon(large_poly)
        cov = result["coverage"]
        self.assertEqual(cov["status"], "COMPLETE")
        self.assertTrue(cov["subdivided"])
        self.assertFalse(cov["limitedTo7x7"])
        self.assertGreater(cov["columns"], 7)
        self.assertGreater(cov["rows"], 7)
        self.assertGreaterEqual(cov["blocksProcessed"], 4)
        self.assertGreater(len(result["trees"]), 20)

    def test_evaluation_counts_duplicates_and_far_false_positives(self):
        region = np.ones((200, 200), bool)
        gt = np.array([[10, 10, 16, 16], [50, 50, 56, 56]], np.float32)
        pred = np.array([[10, 10, 16, 16, 0.9], [11, 11, 17, 17, 0.8], [150, 150, 156, 156, 0.7]], np.float32)
        result = ev.evaluate(pred, gt, region, m_per_px=0.5, conf=0.5)
        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["predictions"], 3)
        self.assertEqual(result["false_positives_far_from_any_tree"], 1)
        self.assertAlmostEqual(result["recall"], 0.5)
        perfect = ev.evaluate(np.column_stack([gt, [0.9, 0.8]]), gt, region, 0.5, 0.5)
        self.assertAlmostEqual(perfect["AP_center_1_5m"], 1.0)
        self.assertAlmostEqual(perfect["AP50_iou"], 1.0)
        outside = ev.evaluate(pred, gt, np.zeros((200, 200), bool), 0.5, 0.5)
        self.assertEqual(outside["labelled_trees"], 0)


if __name__ == "__main__":
    unittest.main()
