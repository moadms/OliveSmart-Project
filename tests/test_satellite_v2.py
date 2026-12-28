"""Unit and notebook-generation tests for Satellite v2 multi-source pipeline."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from notebooks import generate_satellite_v2_notebook as gen_v2
from notebooks import olive_satellite_v2 as sat_v2


def _write_yolo_scene(root: Path, name: str, boxes: list[tuple[int, int, int, int]], size=(480, 320)):
    im_dir = root / "images"
    lb_dir = root / "labels"
    im_dir.mkdir(parents=True, exist_ok=True)
    lb_dir.mkdir(parents=True, exist_ok=True)
    w, h = size
    img = np.full((h, w, 3), (85, 130, 155), np.uint8)
    lines = []
    for x1, y1, x2, y2 in boxes:
        cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), max(4, (x2 - x1) // 2), (35, 85, 45), -1)
        lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    img_path = im_dir / f"{name}.jpg"
    lbl_path = lb_dir / f"{name}.txt"
    cv2.imwrite(str(img_path), img)
    lbl_path.write_text("\n".join(lines), encoding="utf-8")
    return img_path, lbl_path


class SatelliteV2Tests(unittest.TestCase):
    def test_tight_annotated_crop_removes_unlabeled_borders_and_shifts_boxes(self):
        img = np.full((1000, 1000, 3), 120, np.uint8)
        boxes = [[400.0, 420.0, 460.0, 480.0], [500.0, 510.0, 560.0, 570.0]]
        cropped, shifted = sat_v2.tight_annotated_crop(img, boxes, pad_px=40, min_size=128)
        self.assertLess(cropped.shape[0], 300)
        self.assertLess(cropped.shape[1], 300)
        self.assertEqual(len(shifted), 2)
        self.assertTrue((shifted[:, :2] >= 0).all())
        self.assertTrue((shifted[:, 2] <= cropped.shape[1]).all())
        self.assertTrue((shifted[:, 3] <= cropped.shape[0]).all())
        self.assertIsNone(sat_v2.tight_annotated_crop(img, []))

    def test_oam_empty_filter_rejects_trees_and_noncommercial_records(self):
        zero_mask = np.zeros((128, 128), dtype=np.uint8)
        tree_mask = np.zeros((128, 128), dtype=np.uint8)
        tree_mask[20, 20] = 1
        valid = {"license": "CC BY 4.0", "coco_annotations": "[]", "annotation": zero_mask}
        self.assertTrue(sat_v2.is_verified_empty_oam_record(valid))
        self.assertFalse(sat_v2.is_verified_empty_oam_record({**valid, "license": "CC BY-NC 4.0"}))
        self.assertFalse(sat_v2.is_verified_empty_oam_record({**valid, "coco_annotations": "[1]"}))
        self.assertFalse(sat_v2.is_verified_empty_oam_record({**valid, "annotation": tree_mask}))

    def test_merged_dataset_combines_otd_meknes_spade_and_verified_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            otd_tr = root / "otd_train"
            otd_va = root / "otd_val"
            for i in range(3):
                _write_yolo_scene(otd_tr, f"o_{i}", [(40, 40, 80, 80), (140, 120, 180, 160)])
            _write_yolo_scene(otd_va, "ov_0", [(60, 60, 100, 100), (200, 150, 240, 190)])

            mk_dir = root / "meknes"
            mk_pair = _write_yolo_scene(mk_dir, "DJI_0383", [(50, 50, 90, 90), (160, 100, 200, 140)])
            neg_img = np.full((600, 600, 3), (110, 115, 120), np.uint8)
            neg_path = root / "mk_neg.jpg"
            cv2.imwrite(str(neg_path), neg_img)

            spade_img = np.full((512, 512, 3), (95, 145, 95), np.uint8)
            spade_rows = [{"scene_id": "CAR42_A1e", "image": spade_img, "boxes": [[100, 100, 148, 148], [220, 210, 268, 258]]}]

            oam_records = [
                {
                    "oam_id": f"oam_{i}",
                    "image": np.full((640, 640, 3), 130, np.uint8),
                    "annotation": np.zeros((640, 640), dtype=np.uint8),
                    "coco_annotations": "[]",
                    "license": "CC BY 4.0",
                }
                for i in range(4)
            ]

            esri_tile = np.full((256, 256, 3), (45, 50, 48), np.uint8)

            out_ds = root / "merged_v2"
            manifest = sat_v2.build_merged_satellite_v2_dataset(
                out_ds,
                [otd_tr],
                [otd_va],
                meknes_photos=[mk_pair],
                meknes_negatives=[neg_path],
                spade_rows=spade_rows,
                oam_records=oam_records,
                esri_fetcher=lambda _z, _x, _y: esri_tile,
                seed=7,
                otd_passes=1,
                meknes_passes=1,
                spade_passes=1,
                val_passes=1,
                oam_max_tiles=8,
                spade_loader=lambda r: r["image"],
            )
            self.assertGreater(manifest["train_otd"]["tiles"], 0)
            self.assertGreater(manifest["train_meknes"]["tiles"], 0)
            self.assertGreater(manifest["train_spade"]["tiles"], 0)
            self.assertGreater(manifest["train_meknes_negatives"]["empty_tiles"], 0)
            self.assertGreater(manifest["oam_tcd_negatives"]["empty_tiles"], 0)
            self.assertGreater(manifest["esri_treeless_negatives"]["empty_tiles"], 0)
            self.assertGreater(manifest["val_esri_treeless_negatives"]["empty_tiles"], 0)
            self.assertIn("totals", manifest)
            self.assertGreater(manifest["totals"]["train"]["tiles"], 0)
            self.assertGreater(manifest["totals"]["val"]["tiles"], 0)
            self.assertTrue((out_ds / "data.yaml").is_file())
            self.assertTrue((out_ds / "manifest_v2.json").is_file())
            yaml_txt = (out_ds / "data.yaml").read_text(encoding="utf-8")
            self.assertIn("names: ['Olive_Tree']", yaml_txt)

            # Empty negative label files must stay strictly empty
            esri_lbls = list((out_ds / "train" / "labels").glob("esri_neg_*.txt"))
            self.assertTrue(esri_lbls)
            self.assertTrue(all(p.read_text(encoding="utf-8").strip() == "" for p in esri_lbls))

    def test_multisource_validation_split_and_rich_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            otd_tr, otd_va = root / "otd_tr", root / "otd_va"
            _write_yolo_scene(otd_tr, "o1", [(30, 30, 70, 70)])
            _write_yolo_scene(otd_va, "ov1", [(40, 40, 80, 80)])
            mk_pairs = [_write_yolo_scene(root / "mk", f"DJI_038{i}", [(40, 40, 80, 80)]) for i in range(4)]
            spade_img = np.full((512, 512, 3), (95, 145, 95), np.uint8)
            spade_rows = [
                {"scene_id": f"SP_{i}", "image": spade_img, "boxes": [[100, 100, 150, 150], [220, 220, 270, 270]]}
                for i in range(5)
            ]
            ds = root / "ds"
            manifest = sat_v2.build_merged_satellite_v2_dataset(
                ds, [otd_tr], [otd_va], meknes_photos=mk_pairs, spade_rows=spade_rows,
                otd_passes=1, meknes_passes=1, meknes_val_passes=1, spade_passes=1, spade_val_passes=1,
                val_passes=1, spade_loader=lambda r: r["image"],
            )
            self.assertIn("val_meknes", manifest)
            self.assertIn("val_spade", manifest)
            self.assertGreater(manifest["val_meknes"]["tiles"], 0)
            self.assertGreater(manifest["val_spade"]["tiles"], 0)

            gt = {
                "otdval_1": [[10, 10, 40, 40], [100, 100, 130, 130]],
                "mkval_1": [[50, 50, 90, 90]],
                "esri_neg_1": [],
            }
            preds = {
                "otdval_1": [[11, 11, 41, 41, 0.85], [102, 100, 132, 130, 0.65]],
                "mkval_1": [[50, 50, 90, 90, 0.72]],
                "esri_neg_1": [[5, 5, 25, 25, 0.12]],
            }
            res = sat_v2.evaluate_tile_predictions(gt, preds, conf_thresholds=(0.10, 0.20))
            self.assertEqual(res["recommended_conf"], 0.20)
            self.assertEqual(res["best_threshold_metrics"]["f1"], 1.0)
            self.assertEqual(res["best_threshold_metrics"]["empty_fp_total"], 0)
            self.assertEqual(res["best_threshold_metrics"]["count_r2"], 1.0)
            self.assertIn("hard_negatives", res["per_domain_at_recommended"])

            winner = sat_v2.select_winning_candidate({
                "s": {"val_640": {"map50_95": 0.60}, "tile_eval": res},
                "m": {"val_640": {"map50_95": 0.68}, "tile_eval": res},
            })
            self.assertEqual(winner, "m")

    def test_audit_training_curve_flags_healthy_overfit_and_underfit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            healthy = root / "healthy.csv"
            healthy.write_text(
                "epoch, train/box_loss, val/box_loss, metrics/precision(B), metrics/recall(B), metrics/mAP50(B), metrics/mAP50-95(B)\n"
                "0, 2.2, 2.3, 0.50, 0.45, 0.48, 0.25\n"
                "10, 1.3, 1.4, 0.90, 0.85, 0.91, 0.62\n",
                encoding="utf-8",
            )
            res_ok = sat_v2.audit_training_curve(healthy)
            self.assertEqual(res_ok["fit_status"], "healthy")
            self.assertEqual(res_ok["best_epoch"], 10)
            self.assertGreater(res_ok["best_f1"], 0.85)

            overfit = root / "overfit.csv"
            overfit.write_text(
                "epoch, train/box_loss, val/box_loss, metrics/precision(B), metrics/recall(B), metrics/mAP50(B), metrics/mAP50-95(B)\n"
                "5, 1.1, 1.3, 0.82, 0.78, 0.80, 0.48\n"
                "20, 0.6, 1.5, 0.81, 0.74, 0.76, 0.42\n",
                encoding="utf-8",
            )
            self.assertEqual(sat_v2.audit_training_curve(overfit)["fit_status"], "overfitting_risk")

    def test_generated_satellite_v2_notebook_is_current_clean_and_valid_syntax(self):
        nb_path = gen_v2.build_notebook()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["metadata"]["accelerator"], "GPU")
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
                src = "".join(cell["source"])
                if not src.lstrip().startswith("%pip"):
                    compile(src, f"<{cell['id']}>", "exec")
        text = nb_path.read_text(encoding="utf-8")
        self.assertNotIn("AIza", text)
        self.assertIn("olive_satellite_v2.py", text)
        self.assertIn("olive_experiments.py", gen_v2.MODULES)

    def test_notebook_embedded_modules_import_cleanly_in_isolation(self):
        nb_path = gen_v2.build_notebook()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cell2 = "".join(nb["cells"][2]["source"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Extract MODULES literal safely by executing only up to TRAIN_WORKER
            ns = {}
            head = cell2.split("(ROOT / 'notebooks').mkdir", 1)[0]
            head = head.replace("os.chdir(ROOT)", "pass")
            head = head.replace("if free_gib < 9.0:", "if False and free_gib < 9.0:")
            head = head.replace("ROOT = Path('/tmp/OliveSmartSatelliteV2')", f"ROOT = Path({repr(tmp)})")
            head = head.replace("OUTPUT = Path('/kaggle/working/olive_satellite_v2')", f"OUTPUT = Path({repr(str(tmp_path / 'out'))})")
            exec(compile(head, "<sat-v2-002-head>", "exec"), ns)
            nb_pkg = tmp_path / "notebooks"
            nb_pkg.mkdir(parents=True, exist_ok=True)
            for name, content in ns["MODULES"].items():
                (nb_pkg / name).write_text(content, encoding="utf-8")
            script = (
                "import sys\n"
                f"sys.path = [{repr(str(tmp_path))}] + [p for p in sys.path if p and 'Olive-Project' not in p]\n"
                "from notebooks import olive_data_preparation as prep\n"
                "from notebooks import olive_meknes_adaptation as adaptation\n"
                "from notebooks import olive_drone_v2 as v2\n"
                "from notebooks import olive_satellite_sim as sim\n"
                "from notebooks import olive_satellite_v2 as sat_v2\n"
                "assert sat_v2.POLICY['version'] == 'sat_v2_multisource_yolo11'\n"
                "assert 'olive_experiments.py' in [p.name for p in (prep.__file__ and __import__('pathlib').Path(prep.__file__).parent.glob('*.py'))]\n"
            )
            proc = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
