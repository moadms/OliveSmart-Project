import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
import olive_experiments as ex  # noqa: E402
from notebooks import olive_meknes_adaptation as meknes
from notebooks.olive_colab_pipeline import grouped_split, tile_dataset


def names(stamps_counters):
    return [f"DJI_{stamp}_{counter:04d}.jpg" for stamp, counter in stamps_counters]


class FlightSplitTests(unittest.TestCase):
    def test_counter_reset_and_time_gap_start_new_flights(self):
        files = names([("20240525100000", 1), ("20240525100003", 2), ("20240525100006", 3),
                       ("20240525100100", 1), ("20240525100103", 2),
                       ("20240525130000", 3)])
        flights = ex.infer_flights(files)
        self.assertEqual([flights[f] for f in files], [0, 0, 0, 1, 1, 2])

    def test_group_split_keeps_flights_whole_and_fills_every_split(self):
        assignment, filled = ex.group_split({0: 572, 1: 426, 2: 315, 3: 218, 4: 141, 5: 95, 6: 88, 7: 70})
        self.assertEqual(sum(filled.values()), 1925)
        self.assertTrue(all(filled.values()))
        self.assertEqual(set(assignment.values()), {"train", "valid", "test"})
        self.assertEqual(ex.group_split({0: 572, 1: 426, 2: 315, 3: 218, 4: 141, 5: 95, 6: 88, 7: 70})[0], assignment)
        with self.assertRaises(ValueError):
            ex.group_split({0: 10, 1: 10})

    def test_leakage_is_high_for_random_split_and_zero_for_flight_split(self):
        files = names([(f"20240525{10:02d}{i * 2 // 60:02d}{i * 2 % 60:02d}", i + 1) for i in range(40)])
        random_split = {f: ("test" if i % 5 == 2 else "train") for i, f in enumerate(files)}
        flight_split = {f: ("test" if i >= 30 else "train") for i, f in enumerate(files)}
        flight_split[files[29]] = "train"
        self.assertGreater(ex.leakage_diagnostic(files, random_split)["adjacent_to_reference_share"], 0.9)
        # contiguous test flight touches train only at its first frame
        flight = ex.leakage_diagnostic(files, flight_split)
        self.assertEqual(flight["held_out_frames"], 10)
        self.assertAlmostEqual(flight["adjacent_to_reference_share"], 0.1)


class StatisticsTests(unittest.TestCase):
    def test_paired_bootstrap_detects_consistent_difference_only(self):
        better = np.full(50, 1.0)
        worse = better + np.linspace(0.5, 1.5, 50)
        self.assertTrue(ex.paired_bootstrap(worse, better)["ci_excludes_zero"])
        noise = np.random.default_rng(0).normal(0, 1, 50)
        self.assertFalse(ex.paired_bootstrap(noise, np.full(50, noise.mean()))["ci_excludes_zero"])
        with self.assertRaises(ValueError):
            ex.paired_bootstrap([1, 2], [1])

    def test_paired_f1_bootstrap_flags_a_clear_difference(self):
        good = {"tp": [9] * 30, "fp": [0] * 30, "fn": [1] * 30}
        bad = {"tp": [6] * 30, "fp": [3] * 30, "fn": [4] * 30}
        self.assertTrue(ex.paired_bootstrap_f1(good, bad)["ci_excludes_zero"])
        self.assertFalse(ex.paired_bootstrap_f1(good, good)["ci_excludes_zero"])
        with self.assertRaises(ValueError):
            ex.paired_bootstrap_f1(good, {"tp": [1], "fp": [0], "fn": [0]})

    def test_pareto_front_drops_dominated_models(self):
        front = ex.pareto_front({"n": (0.30, 5), "s": (0.20, 9), "m": (0.19, 20), "bad": (0.25, 12)})
        self.assertEqual(front, ["m", "n", "s"])


class EvaluationTests(unittest.TestCase):
    def rows(self):
        return [{"scene_id": "a", "boxes": [[0, 0, 10, 10], [20, 20, 30, 30]]},
                {"scene_id": "b", "boxes": [[5, 5, 15, 15]]}]

    def test_perfect_and_imperfect_predictions_are_scored_exactly(self):
        rows = self.rows()
        perfect = {"a": {"boxes": [[0, 0, 10, 10, .9], [20, 20, 30, 30, .8]]}, "b": {"boxes": [[5, 5, 15, 15, .7]]}}
        report = ex.evaluate_scenes(rows, perfect, 0.5)
        self.assertEqual((report["AP50"], report["F1"], report["count_MAE"]), (1.0, 1.0, 0.0))
        noisy = {"a": {"boxes": [[0, 0, 10, 10, .9], [50, 50, 60, 60, .6]]}, "b": {"boxes": []}}
        report = ex.evaluate_scenes(rows, noisy, 0.5)
        self.assertEqual((report["per_image"]["tp"], report["per_image"]["fp"], report["per_image"]["fn"]),
                         ([1, 0], [1, 0], [1, 1]))
        self.assertAlmostEqual(report["count_MAE"], 0.5)
        self.assertAlmostEqual(report["count_bias"], -0.5)
        with self.assertRaises(ValueError):
            ex.evaluate_scenes([{"scene_id": "x", "boxes": []}], {"x": {"boxes": []}}, 0.5)

    def test_confidence_choice_rejects_low_score_false_positives(self):
        rows = self.rows()
        preds = {"a": {"boxes": [[0, 0, 10, 10, .9], [20, 20, 30, 30, .8], [70, 70, 80, 80, .2]]},
                 "b": {"boxes": [[5, 5, 15, 15, .7], [90, 90, 99, 99, .25]]}}
        self.assertGreaterEqual(ex.choose_confidence(rows, preds, [0.1, 0.3, 0.5]), 0.3)


class MaterializeTests(unittest.TestCase):
    def test_materialize_writes_yolo_tree_and_requires_train_and_valid(self):
        import tempfile
        import cv2
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rows = []
            for name, split in (("a", "train"), ("b", "valid"), ("c", "test")):
                cv2.imwrite(str(tmp / f"{name}.jpg"), np.zeros((40, 80, 3), np.uint8))
                (tmp / f"{name}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
                rows.append({"name": name, "image": tmp / f"{name}.jpg", "label": tmp / f"{name}.txt", "split": split})
            yaml = ex.materialize_yolo(rows, tmp / "out", transform=lambda im: cv2.resize(im, (40, 20)))
            text = yaml.read_text()
            self.assertIn("val: images/valid", text)
            self.assertIn("test: images/test", text)
            self.assertEqual(cv2.imread(str(tmp / "out/images/train/a.jpg")).shape[:2], (20, 40))
            self.assertTrue((tmp / "out/labels/valid/b.txt").is_file())
            with self.assertRaises(ValueError):
                ex.materialize_yolo(rows[:1], tmp / "bad")
            self.assertEqual(ex.read_yolo_labels(tmp / "a.txt", 80, 40), [[32.0, 16.0, 48.0, 24.0]])
            reread = ex.rows_from_yolo_dir(tmp / "out", "train")
            self.assertEqual(len(reread), 1)
            self.assertEqual(reread[0]["boxes"], [[16.0, 8.0, 24.0, 12.0]])
            self.assertAlmostEqual(ex.median_box_px(reread), math.sqrt(8 * 4))
            self.assertIsNone(ex.median_box_px([{"boxes": []}]))

    def test_bland_altman_reports_bias_and_limits(self):
        report = ex.bland_altman([10, 12, 9, 11], [10, 10, 10, 10])
        self.assertAlmostEqual(report["bias"], 0.5)
        self.assertLess(report["lower_limit"], report["bias"])
        self.assertGreater(report["upper_limit"], report["bias"])


class DegradationTests(unittest.TestCase):
    def test_degrade_reduces_size_and_detail(self):
        image = np.random.default_rng(1).integers(0, 255, (120, 160, 3), dtype=np.uint8)
        out = ex.degrade_to_gsd(image, 4)
        self.assertEqual(out.shape[:2], (30, 40))
        with self.assertRaises(ValueError):
            ex.degrade_to_gsd(image, 0.5)


class TrackingTests(unittest.TestCase):
    def test_simulated_flight_keeps_identities_and_perfect_tracker_scores_one(self):
        image = np.zeros((320, 960, 3), np.uint8)
        boxes = [(40 + 90 * i, 100, 80 + 90 * i, 140) for i in range(10)]
        frames, truth = ex.simulate_flight(image, boxes, window=(480, 320), frames=40, step=(8, 0), jitter=0)
        self.assertEqual(len(frames), 40)
        self.assertTrue(any(truth[0]) and any(truth[-1]))
        self.assertNotEqual({t[0] for t in truth[0]}, {t[0] for t in truth[-1]})
        metrics = ex.mot_metrics(truth, truth)
        self.assertEqual((metrics["MOTA"], metrics["IDF1"], metrics["ID_switches"]), (1.0, 1.0, 0))

    def test_id_switch_and_inflation_are_measured(self):
        box = (10, 10, 50, 50)
        truth = [[(1, *box)] for _ in range(6)]
        predictions = [[(7, *box)] if f < 3 else [(9, *box)] for f in range(6)]
        metrics = ex.mot_metrics(truth, predictions)
        self.assertEqual(metrics["ID_switches"], 1)
        self.assertEqual(metrics["predicted_identities"], 2)
        self.assertAlmostEqual(metrics["IDF1"], 0.5)
        self.assertAlmostEqual(metrics["MOTA"], 1 - 1 / 6)


class MeknesAdaptationTests(unittest.TestCase):
    def row(self, index, east):
        return {
            "scene_id": f"scene_{index:02d}", "group_id": "same_farm", "sensor": "drone",
            "width": 100, "height": 100, "boxes": [[1, 1, 5, 5]],
            "camera": {"latitude": 0, "longitude": math.degrees(east / 6371000),
                       "absolute_altitude": 100, "focal_px": 100, "cx": 50, "cy": 50, "yaw": 0},
        }

    def test_spatial_holdout_excludes_overlapping_originals_without_inventing_groups(self):
        rows = [self.row(i, x) for i, x in enumerate([-1000, -990, -980, -970] + list(range(0, 100, 10)))]
        split, report = meknes.spatial_holdout(rows, terrain_min=20)
        self.assertEqual((len(split["train"]), len(split["val"])), (10, 3))
        self.assertEqual(report["excluded_overlapping_images"], ["scene_03"])
        self.assertEqual(report["source_groups_total"], 1)
        self.assertFalse(report["source_groups_disjoint"])
        self.assertFalse(report["independent_evaluation"])
        self.assertIsNone(report["test"])
        for train in split["train"]:
            for valid in split["val"]:
                self.assertFalse(meknes.polygons_overlap(
                    report["geometry"][train["scene_id"]]["footprint_m"],
                    report["geometry"][valid["scene_id"]]["footprint_m"]))
        with self.assertRaisesRegex(ValueError, "at least five independent"):
            grouped_split(rows)
        with self.assertRaisesRegex(ValueError, "too few training"):
            meknes.spatial_holdout([self.row(i, i) for i in range(14)], terrain_min=20)

    def test_rotated_footprints_and_touching_edges_are_not_ignored(self):
        row = self.row(0, 0)
        row["width"] = 200
        row["camera"].update(cx=100, yaw=90)
        polygon = meknes.footprint(row, [0, 0], height=100, margin=10)
        np.testing.assert_allclose(np.ptp(polygon, axis=0), [120, 220])
        square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
        self.assertTrue(meknes.polygons_overlap(square, square + [10, 0]))
        self.assertFalse(meknes.polygons_overlap(square, square + [10.01, 0]))

    def test_missing_camera_metadata_and_false_negative_crops_fail_explicitly(self):
        import tempfile
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "original.png"
            crop = root / "crop.png"
            Image.new("RGB", (9, 9), "red").save(image)
            with self.assertRaisesRegex(ValueError, "missing calibrated DJI/RTK"):
                meknes.camera_metadata(image)
            Image.new("RGB", (3, 3), "red").save(crop)
            parent = {"image": image, "width": 9, "height": 9, "boxes": [[5, 5, 8, 8]]}
            self.assertEqual(meknes.verify_negative_crop(parent, crop), 0)
            parent["boxes"].append([1, 1, 2, 2])
            with self.assertRaisesRegex(ValueError, "intersects"):
                meknes.verify_negative_crop(parent, crop)
            parent["boxes"] = []
            Image.new("RGB", (3, 3), "blue").save(crop)
            with self.assertRaisesRegex(ValueError, "cannot verify crop"):
                meknes.verify_negative_crop(parent, crop)

    def test_tiles_obey_explicit_stride_and_do_not_mix_partitions(self):
        import tempfile
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "source.png"
            Image.new("RGB", (20, 20), "green").save(image)
            row = {"scene_id": "a", "sensor": "drone", "image": image, "width": 20,
                   "height": 20, "boxes": [[0, 0, 20, 20]]}
            split = {"train": [row], "val": [{**row, "scene_id": "b"}]}
            tile_dataset(split, root / "tiles", size=12, stride=8)
            self.assertEqual(len(list((root / "tiles/drone/images/train").glob("*.jpg"))), 4)
            self.assertEqual(len(list((root / "tiles/drone/images/val").glob("*.jpg"))), 4)
            self.assertTrue(all(path.name.startswith("a_")
                                for path in (root / "tiles/drone/images/train").iterdir()))
            self.assertNotIn("test:", (root / "tiles/drone/data.yaml").read_text())
            with self.assertRaisesRegex(ValueError, "no uncovered gaps"):
                tile_dataset(split, root / "bad", size=12, stride=13)

    def test_tiled_predictions_merge_in_original_coordinates_and_reject_wrong_classes(self):
        import tempfile
        import torch
        from PIL import Image
        from types import SimpleNamespace
        class FakeDetector:
            task = "detect"
            names = {0: "Olive_Tree"}

            def __init__(self):
                self.calls = 0

            def predict(self, _image, **_kwargs):
                offset = 240 if self.calls else 0
                score = .8 if self.calls else .9
                self.calls += 1
                return [SimpleNamespace(boxes=SimpleNamespace(
                    xyxy=torch.tensor([[400 - offset, 200, 500 - offset, 300]], dtype=torch.float32),
                    conf=torch.tensor([score]), cls=torch.tensor([0.0])))]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "scene.jpg"
            Image.new("RGB", (1200, 960), "green").save(path)
            detector = FakeDetector()
            result = meknes.predict(detector, [{"scene_id": "s", "image": path}],
                                    "tile960", "Olive_Tree", device="cpu")
            self.assertEqual(detector.calls, 2)
            self.assertEqual(len(result["s"]["boxes"]), 1)
            self.assertEqual(result["s"]["boxes"][0][:4], [400, 200, 500, 300])
            detector.names = {0: "person"}
            with self.assertRaisesRegex(ValueError, "Unexpected checkpoint"):
                meknes.predict(detector, [], "full", "Olive_Tree", device="cpu")
            self.assertEqual(detector.calls, 2)

    def test_negative_counts_and_selection_never_claim_independent_performance(self):
        negatives = [{"scene_id": "a"}, {"scene_id": "b"}]
        predictions = {"a": {"boxes": [[0, 0, 2, 2, .8], [3, 3, 4, 4, .3]]}, "b": {"boxes": []}}
        report = meknes.negative_crop_metrics(negatives, predictions, .5)
        self.assertEqual((report["FP_total"], report["FP_per_crop"]), (1, .5))
        self.assertIsNone(report["FP_per_independent_scene"])
        baseline = {"tag": "baseline", "mode": "full", "adapted": False, "validation": {"F1": .99}}
        slow = {"tag": "slow", "mode": "tile960", "adapted": True,
                "validation": {"F1": .81, "count_MAE": 2}, "latency_ms_median_gpu_pipeline": 200}
        fast = {"tag": "fast", "mode": "full", "adapted": True,
                "validation": {"F1": .808, "count_MAE": 3}, "latency_ms_median_gpu_pipeline": 100}
        self.assertIs(meknes.select_candidate([baseline, slow, fast]), fast)
        fast["validation"]["F1"] = .70
        self.assertIs(meknes.select_candidate([baseline, slow, fast]), slow)
        with self.assertRaisesRegex(ValueError, "No completed adapted"):
            meknes.select_candidate([baseline])

    def test_public_bundle_extracts_only_pinned_files_and_preserves_changed_sources(self):
        import hashlib
        import tempfile
        import zipfile
        from unittest.mock import patch
        def entry(name, content):
            return {"name": name, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
        image, terrain = b"public image", b"public terrain"
        manifest = {"files": {"images": [entry("scene.JPG", image)], "labels": []}}
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(meknes, "MANIFEST_SHA256", meknes.digest_json(manifest)), \
                patch.object(meknes, "DEM", entry("terrain.txt", terrain)), \
                patch.object(meknes, "PUBLISHER_NEGATIVES", []):
            root = Path(temp)
            archive = root / "source.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("source/images/scene.JPG", image)
                stream.writestr("source/geo/terrain.txt", terrain)
                stream.writestr("../unexpected.txt", b"not selected")
            output = meknes.extract_public_sources(archive, root / "out", manifest)
            self.assertEqual((output / "images/scene.JPG").read_bytes(), image)
            self.assertFalse((root / "unexpected.txt").exists())
            (output / "images/scene.JPG").write_bytes(b"existing changed file")
            with self.assertRaisesRegex(ValueError, "Missing/changed public source"):
                meknes.extract_public_sources(archive, output, manifest)
            self.assertEqual((output / "images/scene.JPG").read_bytes(), b"existing changed file")
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("source/images/scene.JPG", b"x" * len(image))
                stream.writestr("source/geo/terrain.txt", terrain)
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                meknes.extract_public_sources(archive, root / "corrupt", manifest)
            self.assertFalse((root / "corrupt/images/scene.JPG").exists())


class NotebookTests(unittest.TestCase):
    def test_meknes_notebook_embeds_current_helpers_and_contains_no_executed_outputs(self):
        import ast
        import json
        root = Path(__file__).resolve().parents[1]
        notebook = json.loads((root / "notebooks/OliveSmart_meknes_adaptation_kaggle.ipynb").read_text(encoding="utf-8"))
        embedded = None
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))
            parsed = ast.parse("".join(cell["source"]).replace("%pip", "#%pip"))
            for node in parsed.body:
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "MODULES":
                    embedded = ast.literal_eval(node.value)
        self.assertIsNotNone(embedded)
        for name, source in embedded.items():
            self.assertEqual(source, (root / "notebooks" / name).read_text(encoding="utf-8"))
        self.assertEqual(len({c["id"] for c in notebook["cells"]}), len(notebook["cells"]))

    def test_experiment_notebook_is_importable_unexecuted_and_gpu_guarded(self):
        import ast
        import json
        path = Path(__file__).resolve().parents[1] / "notebooks" / "OliveSmart_experiments_colab.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        for cell in code:
            self.assertEqual((cell["outputs"], cell["execution_count"]), ([], None))
            ast.parse("".join(cell["source"]).replace("%pip", "#%pip"))
        joined = "\n".join("".join(c["source"]) for c in code)
        self.assertIn("GPU REQUIS", joined)
        self.assertIn("def infer_flights", joined)
        self.assertIn("'deployed_to_application': False", joined)
        self.assertNotIn("drive.mount", joined)
        self.assertTrue(path.read_text(encoding="utf-8").count('"id": "exp-') == len(notebook["cells"]))


if __name__ == "__main__":
    unittest.main()
