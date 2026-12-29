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

    def test_z19_filters_giant_roofs_elongated_walls_and_enclosing_superboxes(self):
        from unittest.mock import patch
        import detect_any_polygon as dap

        # GSD at lat ~31.63, z19 is ~0.254 m/px. Build synthetic boxes in tile pixels (~4 px = 1m).
        seen_conf = []

        def fake_detect_crowns(_model, image, gsd_m, conf, **_):
            seen_conf.append(conf)
            h, w = image.shape[:2]
            cx, cy = w / 2.0, h / 2.0
            # Two valid ~5m crowns, one 18m building/field, one 1.2m speck, one elongated wall,
            # one 11m enclosing super-box wrapping both crowns.
            raw = np.array([
                [cx - 28, cy - 10, cx - 8, cy + 10, 0.82],   # crown 1 (~5.1m)
                [cx + 6, cy - 10, cx + 26, cy + 10, 0.22],   # crown 2 (~5.1m, borderline z19)
                [cx - 40, cy - 35, cx + 40, cy + 35, 0.70],  # ~20m roof/field -> rejected
                [cx - 32, cy - 14, cx + 30, cy + 14, 0.45],  # encloses both crowns -> rejected
                [cx - 2, cy + 20, cx + 2, cy + 24, 0.90],    # ~1.0m speck -> rejected
                [cx - 20, cy + 25, cx + 20, cy + 33, 0.85],  # 10m x 2m wall (aspect 5) -> rejected
            ], dtype=np.float32)
            return raw[raw[:, 4] >= conf]

        tile_blank = np.full((256, 256, 3), (90, 140, 120), np.uint8)
        polygon = [
            {"lat": 31.6344, "lng": -7.9655},
            {"lat": 31.6344, "lng": -7.9647},
            {"lat": 31.6335, "lng": -7.9647},
            {"lat": 31.6335, "lng": -7.9655},
        ]
        policy = {"version": "fixture-z19", "inference": {"conf": 0.01, "target_gsd_m": 0.16524}}
        with patch.object(dap, "fetch_tile", return_value=tile_blank), \
                patch.object(dap, "detect_crowns", side_effect=fake_detect_crowns), \
                patch.object(dap, "get_yolo_model", return_value=_DarkBlobModel()), \
                patch.object(dap, "model_metadata", return_value=policy):
            result = dap.analyze_satellite_polygon(polygon)

        self.assertGreaterEqual(seen_conf[0], 0.16)
        self.assertGreaterEqual(result["coverage"]["effectiveConfidence"], 0.16)
        trees = result["trees"]
        self.assertEqual(len(trees), 2)
        confs = sorted(t["conf"] for t in trees)
        self.assertEqual(confs, [0.22, 0.82])
        self.assertEqual(sum(1 for t in trees if t["isUncertain"]), 1)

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

    def test_subdivided_parcel_processes_all_blocks_and_deduplicates_seams(self):
        from unittest.mock import patch
        import math
        import detect_any_polygon as dap
        from satellite_coverage import _validate_and_raw_bounds

        seen_coords = set()

        def fake_tile(x, y, zoom=19):
            seen_coords.add((int(x), int(y), int(zoom)))
            tile = np.full((256, 256, 3), (90, 150, 170), np.uint8)
            for cy in range(32, 256, 64):
                for cx in range(32, 256, 64):
                    cv2.circle(tile, (cx, cy), 4, (20, 48, 22), -1)
            return tile

        large_poly = [
            {"lat": 31.6370, "lng": -7.9685},
            {"lat": 31.6370, "lng": -7.9615},
            {"lat": 31.6310, "lng": -7.9615},
            {"lat": 31.6310, "lng": -7.9685},
        ]
        x_min, y_min, x_max, y_max = _validate_and_raw_bounds(large_poly, 19)
        policy = {"version": "fixture-subdiv-all", "inference": {"conf": 0.25, "target_gsd_m": 0.25}}
        with patch.object(dap, "fetch_tile", fake_tile), \
                patch.object(dap, "get_yolo_model", return_value=_DarkBlobModel()), \
                patch.object(dap, "model_metadata", return_value=policy):
            result = dap.analyze_satellite_polygon(large_poly)

        cov = result["coverage"]
        self.assertEqual(cov["blocksProcessed"], cov["blocksTotal"])
        self.assertGreaterEqual(cov["blocksProcessed"], 4)
        self.assertIn((x_min, y_min, 19), seen_coords)
        self.assertIn((x_max, y_max, 19), seen_coords)
        trees = result["trees"]
        self.assertGreater(len(trees), 50)
        # Verify seam deduplication keeps pairwise centers separated by >= 1.2m
        for i in range(len(trees)):
            ti = trees[i]
            cos_lat = math.cos(math.radians(ti["lat"]))
            for j in range(i + 1, min(len(trees), i + 40)):
                tj = trees[j]
                dist_m = math.hypot((ti["lat"] - tj["lat"]) * 111320.0,
                                    (ti["lng"] - tj["lng"]) * 111320.0 * cos_lat)
                self.assertGreaterEqual(dist_m, 1.15)

    def test_giant_parcel_above_19x19_z19_auto_adapts_to_z18(self):
        from unittest.mock import patch
        import detect_any_polygon as dap

        seen_zooms = set()

        def fake_tile(x, y, zoom=19):
            seen_zooms.add(int(zoom))
            tile = np.full((256, 256, 3), (95, 145, 165), np.uint8)
            for cy in range(64, 256, 96):
                for cx in range(64, 256, 96):
                    cv2.circle(tile, (cx, cy), 4, (22, 52, 24), -1)
            return tile

        # ~22x22 z19 tiles -> should seamlessly adapt to z18 (~11x11 tiles, 4 blocks)
        giant_poly = [
            {"lat": 31.6440, "lng": -7.9730},
            {"lat": 31.6440, "lng": -7.9560},
            {"lat": 31.6290, "lng": -7.9560},
            {"lat": 31.6290, "lng": -7.9730},
        ]
        policy = {"version": "fixture-giant", "inference": {"conf": 0.25, "target_gsd_m": 0.25}}
        with patch.object(dap, "fetch_tile", fake_tile), \
                patch.object(dap, "get_yolo_model", return_value=_DarkBlobModel()), \
                patch.object(dap, "model_metadata", return_value=policy):
            result = dap.analyze_satellite_polygon(giant_poly)

        cov = result["coverage"]
        self.assertEqual(cov["status"], "COMPLETE")
        self.assertEqual(cov["zoom"], 18)
        self.assertEqual(cov["fallbackFromZoom"], 19)
        self.assertTrue(cov["autoZoomForArea"])
        self.assertEqual(seen_zooms, {18})
        self.assertGreater(len(result["trees"]), 20)

    def test_spectral_gate_drops_neutral_roofs_and_cars_while_keeping_olive_crowns(self):
        from unittest.mock import patch
        import detect_any_polygon as dap

        def ochre_tile(x, y, zoom=19):
            return np.full((256, 256, 3), (95, 130, 155), np.uint8)

        poly = [
            {"lat": 31.6340, "lng": -7.9655},
            {"lat": 31.6340, "lng": -7.9648},
            {"lat": 31.6334, "lng": -7.9648},
            {"lat": 31.6334, "lng": -7.9655},
        ]
        policy = {
            "version": "fixture-gate",
            "inference": {
                "conf": 0.07,
                "z19_conf_floor": 0.07,
                "target_gsd_m": 0.10,
                "spectral_gate": True,
            },
        }

        def fake_detect(model, roi, gsd, conf=0.07, upsample=3, iou=0.5, polygon=None):
            h, w = roi.shape[:2]
            cx_a, cy_a = int(w * 0.35), int(h * 0.45)  # real green dark canopy
            cx_b, cy_b = int(w * 0.55), int(h * 0.45)  # neutral dark car/tarmac
            cx_c, cy_c = int(w * 0.45), int(h * 0.65)  # bright concrete roof
            roi[cy_a - 6:cy_a + 6, cx_a - 6:cx_a + 6] = (25, 65, 35)
            roi[cy_b - 6:cy_b + 6, cx_b - 6:cx_b + 6] = (50, 50, 50)
            roi[cy_c - 6:cy_c + 6, cx_c - 6:cx_c + 6] = (235, 240, 238)
            return np.array([
                [cx_a - 6, cy_a - 6, cx_a + 6, cy_a + 6, 0.10],
                [cx_b - 6, cy_b - 6, cx_b + 6, cy_b + 6, 0.10],
                [cx_c - 6, cy_c - 6, cx_c + 6, cy_c + 6, 0.10],
            ], dtype=np.float32)

        with patch.object(dap, "fetch_tile", ochre_tile), \
                patch.object(dap, "get_yolo_model", return_value=object()), \
                patch.object(dap, "model_metadata", return_value=policy), \
                patch.object(dap, "detect_crowns", side_effect=fake_detect):
            result = dap.analyze_satellite_polygon(poly)

        self.assertEqual(len(result["trees"]), 1)
        self.assertAlmostEqual(result["trees"][0]["conf"], 0.10, places=3)

    def test_bare_soil_basin_and_achromatic_surface_rejected_while_real_dark_tree_kept(self):
        from unittest.mock import patch
        import detect_any_polygon as dap

        def warm_soil_tile(x, y, zoom=19):
            return np.full((256, 256, 3), (95, 130, 155), np.uint8)

        poly = [
            {"lat": 31.6340, "lng": -7.9655},
            {"lat": 31.6340, "lng": -7.9648},
            {"lat": 31.6334, "lng": -7.9648},
            {"lat": 31.6334, "lng": -7.9655},
        ]
        policy = {
            "version": "fixture-pits",
            "inference": {
                "conf": 0.07,
                "z19_conf_floor": 0.07,
                "target_gsd_m": 0.10,
                "spectral_gate": True,
            },
        }

        def fake_detect(model, roi, gsd, conf=0.07, upsample=3, iou=0.5, polygon=None):
            h, w = roi.shape[:2]
            cx_real, cy_real = int(w * 0.30), int(h * 0.45)  # shaded real bronze/green olive (conf=0.72)
            cx_pit, cy_pit = int(w * 0.50), int(h * 0.45)    # bare reddish dirt basin (conf=0.22)
            cx_tar, cy_tar = int(w * 0.68), int(h * 0.45)    # high-conf dark neutral tarmac patch (conf=0.45)
            roi[cy_real - 6:cy_real + 6, cx_real - 6:cx_real + 6] = (28, 44, 46)
            roi[cy_pit - 6:cy_pit + 6, cx_pit - 6:cx_pit + 6] = (35, 52, 60)
            roi[cy_tar - 6:cy_tar + 6, cx_tar - 6:cx_tar + 6] = (48, 48, 48)
            return np.array([
                [cx_real - 6, cy_real - 6, cx_real + 6, cy_real + 6, 0.72],
                [cx_pit - 6, cy_pit - 6, cx_pit + 6, cy_pit + 6, 0.22],
                [cx_tar - 6, cy_tar - 6, cx_tar + 6, cy_tar + 6, 0.45],
            ], dtype=np.float32)

        with patch.object(dap, "fetch_tile", warm_soil_tile), \
                patch.object(dap, "get_yolo_model", return_value=object()), \
                patch.object(dap, "model_metadata", return_value=policy), \
                patch.object(dap, "detect_crowns", side_effect=fake_detect):
            result = dap.analyze_satellite_polygon(poly)

        self.assertEqual(len(result["trees"]), 1)
        self.assertAlmostEqual(result["trees"][0]["conf"], 0.72, places=3)

    def test_openvino_subdivided_estate_enables_multicontrast_and_spatial_health_blend(self):
        from unittest.mock import patch
        import detect_any_polygon as dap

        class FakeOpenVinoModel:
            _olivesmart_runtime = "openvino"

        calls = []

        def fake_block_det(model, mosaic, ox, oy, z, verts, pol,
                           allow_multi_contrast=True, allow_multi_scale=True,
                           max_upsample=None, allow_dark_recovery=False):
            calls.append((allow_multi_contrast, allow_multi_scale, allow_dark_recovery))
            return [], 0.25, 2, 0.07

        large_poly = [
            {"lat": 31.6352, "lng": -7.9678},
            {"lat": 31.6352, "lng": -7.9628},
            {"lat": 31.6312, "lng": -7.9628},
            {"lat": 31.6312, "lng": -7.9678},
        ]
        wider_poly = [
            {"lat": 31.6355, "lng": -7.9680},
            {"lat": 31.6355, "lng": -7.9625},
            {"lat": 31.6312, "lng": -7.9625},
            {"lat": 31.6312, "lng": -7.9680},
        ]
        policy = {"version": "fixture-ov-subdiv", "inference": {"conf": 0.07, "target_gsd_m": 0.165}}
        with patch.object(dap, "_load_box_imagery", return_value=(np.zeros((256, 256, 3), np.uint8), (0, 0), 19, False)), \
                patch.object(dap, "_detect_block_georeferenced", side_effect=fake_block_det), \
                patch.object(dap, "get_yolo_model", return_value=FakeOpenVinoModel()), \
                patch.object(dap, "model_metadata", return_value=policy):
            dap.analyze_satellite_polygon(large_poly)
            two_block_calls = list(calls)
            calls.clear()
            dap.analyze_satellite_polygon(wider_poly)
            four_block_calls = list(calls)

        self.assertEqual(len(two_block_calls), 2)
        self.assertTrue(all(mc and ms and dl for mc, ms, dl in two_block_calls))
        self.assertEqual(len(four_block_calls), 4)
        self.assertTrue(all(mc and not ms and not dl for mc, ms, dl in four_block_calls))

        # Spatial blend keeps healthy dry-soil sector (~23.5 ExG) healthy next to lush green irrigated plot (~36 ExG)
        items = []
        for idx in range(70):
            items.append({
                "lat": 31.6330 + (idx // 10) * 0.0001, "lng": -7.9672 + (idx % 10) * 0.0001,
                "lat_min": 31.633, "lat_max": 31.6331, "lng_min": -7.967, "lng_max": -7.9669,
                "cx": 10.0, "cy": 10.0, "crown_px": 14.0, "diam_m": 3.5, "width_m": 3.5, "height_m": 3.5,
                "det_conf": 0.8, "exg": 36.0, "health_score": 38.0,
            })
        for idx in range(70):
            items.append({
                "lat": 31.6330 + (idx // 10) * 0.0001, "lng": -7.9635 + (idx % 10) * 0.0001,
                "lat_min": 31.633, "lat_max": 31.6331, "lng_min": -7.9635, "lng_max": -7.9634,
                "cx": 10.0, "cy": 10.0, "crown_px": 14.0, "diam_m": 3.5, "width_m": 3.5, "height_m": 3.5,
                "det_conf": 0.8, "exg": 12.0 if idx == 0 else 23.5, "health_score": 13.0 if idx == 0 else 25.0,
            })
        vals, refs, _, spread = dap._compute_spatial_health_references(items)
        recs = [
            dap._build_satellite_tree_record(i + 1, it, 0.07, ref, spread, "v", health_metric=val)
            for i, (it, val, ref) in enumerate(zip(items, vals, refs))
        ]
        right_dry_healthy = recs[-1]
        right_dry_stressed = recs[70]
        self.assertEqual(right_dry_healthy["health"], "SAIN")
        self.assertEqual(right_dry_healthy["healthBasis"], "PROXY_EXG_RELATIVE_TO_PARCEL")
        self.assertIn(right_dry_stressed["health"], ("STRESS", "SUSPECT"))

    def test_grouped_canopy_splitter_splits_twin_peaks_and_preserves_single_centenary_crown(self):
        import detect_any_polygon as dap

        roi = np.full((120, 140, 3), (95, 130, 155), np.uint8)
        # Confirmed orchard context: 3 existing normal trees + 1 wide merged twin-tree box + 1 uniform centenary box
        cv2.circle(roi, (20, 20), 6, (25, 65, 30), -1)
        cv2.circle(roi, (120, 20), 6, (25, 65, 30), -1)
        cv2.circle(roi, (20, 100), 6, (25, 65, 30), -1)

        # Twin fused trees spaced 14 px (~3.5m at gsd=0.25) with lighter sunlit gap between them
        cv2.circle(roi, (48, 60), 7, (22, 68, 28), -1)
        cv2.circle(roi, (64, 60), 7, (22, 68, 28), -1)
        # Single uniform centenary crown (14 px radius -> ~7m diameter, no internal valley)
        cv2.circle(roi, (105, 85), 13, (22, 68, 28), -1)

        boxes = [
            [14, 14, 26, 26, 0.85],
            [114, 14, 126, 26, 0.85],
            [14, 94, 26, 106, 0.85],
            [40, 51, 72, 69, 0.78],   # 8.0m x 4.5m twin fused box -> must split to 2
            [91, 71, 119, 99, 0.82],  # 7.0m x 7.0m single dome -> must stay 1
        ]
        out = dap._split_grouped_canopies(roi, boxes, gsd=0.25)
        self.assertEqual(len(out), 6)
        twin_centers = sorted(round((b[0] + b[2]) / 2.0, 1) for b in out if 50 < (b[1] + b[3]) / 2.0 < 70)
        self.assertEqual(len(twin_centers), 2)
        self.assertGreater(twin_centers[1] - twin_centers[0], 9.0)


if __name__ == "__main__":
    unittest.main()
