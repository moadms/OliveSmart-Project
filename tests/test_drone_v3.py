"""Tests for notebooks.olive_drone_v3 multi-site multi-altitude Kaggle helpers."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from notebooks import olive_drone_v3 as v3


class DroneV3Tests(unittest.TestCase):
    def test_oblique_warp_preserves_valid_center_boxes_and_bounds(self):
        img = Image.new("RGB", (640, 640), (70, 130, 50))
        boxes = [[240.0, 240.0, 320.0, 320.0], [10.0, 10.0, 30.0, 30.0]]
        warped, out_boxes = v3.oblique_warp_sample(img, boxes, v3.stable_rng("warp-1", 42))
        self.assertEqual(warped.size, (640, 640))
        self.assertGreaterEqual(len(out_boxes), 1)
        for x1, y1, x2, y2 in out_boxes:
            self.assertGreaterEqual(x1, 0.0)
            self.assertGreaterEqual(y1, 0.0)
            self.assertLessEqual(x2, 640.0)
            self.assertLessEqual(y2, 640.0)
            self.assertGreater(x2 - x1, 4.0)
            self.assertGreater(y2 - y1, 4.0)

    def test_video_stream_degrade_is_deterministic(self):
        img = Image.new("RGB", (320, 240), (50, 125, 45))
        a = v3.video_stream_degrade(img, v3.stable_rng("vid-a", 42))
        b = v3.video_stream_degrade(img, v3.stable_rng("vid-a", 42))
        self.assertEqual(a.size, img.size)
        self.assertEqual(a.tobytes(), b.tobytes())

    def test_split_otd_by_flight_isolates_flights(self):
        rows = [
            {"scene_id": f"s{i}", "image": f"DJI_20240101120000_{i:04d}.jpg", "boxes": [[10, 10, 40, 40]]}
            for i in range(1, 5)
        ] + [
            {"scene_id": f"f2_{i}", "image": f"DJI_20240102120000_{i:04d}.jpg", "boxes": [[10, 10, 40, 40]]}
            for i in range(1, 5)
        ] + [
            {"scene_id": f"f3_{i}", "image": f"DJI_20240103120000_{i:04d}.jpg", "boxes": [[10, 10, 40, 40]]}
            for i in range(1, 5)
        ]
        splits = v3.split_otd_by_flight(rows, seed=42)
        seen = {}
        for part, items in splits.items():
            for item in items:
                day = item["image"].split("_")[1]
                if day in seen:
                    self.assertEqual(seen[day], part)
                seen[day] = part
        self.assertEqual(set(splits.keys()), {"train", "val", "test"})

    def test_build_multisite_dataset_writes_yaml_and_train_only_augs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mk_img = root / "mk.jpg"
            otd_img = root / "otd.jpg"
            neg_img = root / "neg.jpg"
            Image.new("RGB", (128, 128), (60, 140, 50)).save(mk_img)
            Image.new("RGB", (128, 128), (70, 130, 55)).save(otd_img)
            Image.new("RGB", (128, 128), (110, 100, 90)).save(neg_img)

            mk_row = {"scene_id": "DJI_0001", "image": str(mk_img), "boxes": [[32.0, 32.0, 64.0, 64.0]]}
            otd_row = {"scene_id": "otd_1", "image": str(otd_img), "boxes": [[24.0, 24.0, 56.0, 56.0]]}
            policy = dict(
                v3.POLICY,
                imgsz=64,
                meknes_train_windows=[128],
                meknes_val_window=128,
                oblique_prob=1.0,
                otd_video_aug_prob=1.0,
            )
            counts = v3.build_multisite_dataset(
                {"train": [mk_row], "val": [mk_row], "test": [mk_row]},
                {"train": [otd_row], "val": [otd_row], "test": [otd_row]},
                [neg_img, neg_img],
                root / "yolo_v3",
                policy=policy,
            )
            self.assertGreaterEqual(counts["train"]["aug_tiles"], 2)
            self.assertEqual(counts["val"]["aug_tiles"], 0)
            self.assertEqual(counts["test"]["aug_tiles"], 0)
            self.assertTrue((root / "yolo_v3" / "data.yaml").is_file())
            lbl = (root / "yolo_v3" / "labels" / "val" / "neg_val_0_neg.txt").read_text(encoding="utf-8")
            self.assertEqual(lbl.strip(), "")

    def test_closeup_crop_sample_anchors_visible_boxes(self):
        img = Image.new("RGB", (640, 640), (75, 135, 55))
        boxes = [[280.0, 280.0, 340.0, 340.0]]
        cropped, c_boxes = v3.closeup_crop_sample(img, boxes, v3.stable_rng("zoom-1", 42), scale_frac=0.55)
        self.assertEqual(cropped.size, (352, 352))
        self.assertEqual(len(c_boxes), 1)
        x1, y1, x2, y2 = c_boxes[0]
        self.assertGreater(x2 - x1, 50.0)


if __name__ == "__main__":
    unittest.main()
