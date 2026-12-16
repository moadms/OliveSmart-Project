import csv
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from notebooks.olive_data_preparation import (
    _curl_download,
    append_meknes_candidates,
    audit_candidates,
    build_otd_smoke_dataset,
    download_mendeley_1x1,
    download_otd_originals,
    extract_source_archive,
    file_digest,
)
from notebooks.olive_colab_pipeline import read_manifest


class DataPreparationTests(unittest.TestCase):
    def test_otd_smoke_dataset_uses_publisher_splits_and_flags_non_independence(self):
        with tempfile.TemporaryDirectory() as temp:
            otd = Path(temp) / "OTD"
            for stem, part in (("train_original", "train"), ("valid", "valid"), ("test", "test")):
                images, labels = otd / stem / part / "images", otd / stem / part / "labels"
                images.mkdir(parents=True)
                labels.mkdir(parents=True)
                for index in range(2):
                    Image.new("RGB", (20, 20), (len(stem) * 15, index * 100, 0)).save(images / f"DJI_{index}.jpg")
                    (labels / f"DJI_{index}.txt").write_text("0 .5 .5 .2 .2\n0 .2 .2 .1 .1\n")
            Image.new("RGB", (20, 20), (len("valid") * 15, 0, 0)).save(otd / "test/test/images/DJI_0.jpg")

            result = build_otd_smoke_dataset(otd, Path(temp) / "smoke")
            self.assertFalse(result["independent"])
            self.assertEqual(result["verified_negative_images"], 0)
            self.assertEqual(result["splits"]["train"], {"images": 2, "boxes": 4,
                                                          "path": str((otd / "train_original/train/images").resolve())})
            self.assertEqual(result["identical_images_across_splits"], 1)
            yaml_text = Path(result["data_yaml"]).read_text(encoding="utf-8")
            self.assertIn("test: ", yaml_text)
            self.assertIn("names:\n  0: tree\n", yaml_text)

            (otd / "valid/valid/labels/DJI_1.txt").unlink()
            with self.assertRaisesRegex(ValueError, "missing label .* not treated as a negative"):
                build_otd_smoke_dataset(otd, Path(temp) / "smoke")
            (otd / "valid/valid/labels/DJI_1.txt").write_text("0 .5 .5 .2 .2\n")
            Image.new("RGB", (20, 20)).save(otd / "train_original/train/images/DJI_0_aug_0.jpg")
            with self.assertRaisesRegex(ValueError, "augmented image"):
                build_otd_smoke_dataset(otd, Path(temp) / "smoke")

    def test_mendeley_download_uses_dataset_page_headers(self):
        with patch("notebooks.olive_data_preparation.shutil.which", return_value="curl"), \
                patch("notebooks.olive_data_preparation.subprocess.run") as run:
            _curl_download("https://data.mendeley.com/public-files/example", Path("fixture"))
        args = run.call_args.args[0]
        self.assertIn("--referer", args)
        self.assertIn("https://data.mendeley.com/datasets/xym8rd2srf/3", args)
        self.assertIn("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36", args)
        self.assertTrue(run.call_args.kwargs["check"])

    def test_mendeley_download_pins_v3_and_checks_each_file_hash(self):
        image_bytes, label_bytes = b"fixture image", b"0 .5 .5 .2 .2\n"
        files = {
            "images": [{"name": f"DJI_{i:04d}.JPG", "id": f"image-{i}",
                        "size": len(image_bytes), "sha256": hashlib.sha256(image_bytes).hexdigest(),
                        "url": f"https://data.mendeley.com/public-files/datasets/xym8rd2srf/files/{i}/image"}
                       for i in range(46)],
            "labels": [{"name": f"DJI_{i:04d}.txt", "id": f"label-{i}",
                        "size": len(label_bytes), "sha256": hashlib.sha256(label_bytes).hexdigest(),
                        "url": f"https://data.mendeley.com/public-files/datasets/xym8rd2srf/files/{i}/label"}
                       for i in range(46)],
        }
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "meknes"
            payloads = {entry["url"]: image_bytes if kind == "images" else label_bytes
                        for kind, entries in files.items() for entry in entries}
            def fake_download(url, path):
                Path(path).write_bytes(payloads[url])

            with patch("notebooks.olive_data_preparation._read_mendeley_listing",
                       side_effect=lambda kind, _folder, _work: files[kind]), \
                    patch("notebooks.olive_data_preparation._curl_download", side_effect=fake_download), \
                    patch("notebooks.olive_data_preparation.shutil.disk_usage",
                          return_value=SimpleNamespace(free=500 * 2**20)):
                manifest = download_mendeley_1x1(target)
            self.assertEqual(manifest["version"], 3)
            self.assertEqual(manifest["license"], "CC BY 4.0")
            self.assertEqual(len(list((target / "images").glob("*.JPG"))), 46)
            self.assertEqual(len(list((target / "labels").glob("*.txt"))), 46)
            self.assertEqual(file_digest(target / "images" / "DJI_0000.JPG"),
                             hashlib.sha256(image_bytes).hexdigest())

            payloads[files["images"][0]["url"]] = b"corrupted"
            (target / "images" / "DJI_0000.JPG").unlink()
            with patch("notebooks.olive_data_preparation._read_mendeley_listing",
                       side_effect=lambda kind, _folder, _work: files[kind]), \
                    patch("notebooks.olive_data_preparation._curl_download", side_effect=fake_download), \
                    patch("notebooks.olive_data_preparation.shutil.disk_usage",
                          return_value=SimpleNamespace(free=500 * 2**20)):
                with self.assertRaisesRegex(ValueError, "SHA-256/size mismatch"):
                    download_mendeley_1x1(target)
            self.assertFalse((target / "images" / "DJI_0000.JPG").exists())

    def test_meknes_candidates_append_without_fabricating_groups(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            initial_images, initial_labels = root / "initial/images", root / "initial/labels"
            initial_images.mkdir(parents=True)
            initial_labels.mkdir(parents=True)
            Image.new("RGB", (20, 20), "black").save(initial_images / "scene.jpg")
            (initial_labels / "scene.txt").write_text("0 .5 .5 .2 .2\n")
            audit_candidates(root, [{
                "folder": "initial", "dataset": "existing", "source": "fixture",
                "licence": "fixture", "sensor": "drone",
            }], root / "candidates.csv")
            (root / "audit.json").write_text(json.dumps({
                "training_ready": False, "sources": {"existing": {"images": 1}},
                "domains": {"drone": {"images": 1, "boxes": 1}},
            }))

            meknes = root / "Meknes_1x1"
            images, labels = meknes / "images", meknes / "labels"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            source_files = {"images": [], "labels": []}
            for index in range(46):
                image_name, label_name = f"DJI_{index:04d}.JPG", f"DJI_{index:04d}.txt"
                Image.new("RGB", (20, 20), (index, 0, 0)).save(images / image_name)
                (labels / label_name).write_text("0 .5 .5 .2 .2\n")
                for kind, name in (("images", image_name), ("labels", label_name)):
                    path = meknes / kind / name
                    source_files[kind].append({
                        "name": name, "size": path.stat().st_size,
                        "sha256": file_digest(path),
                    })
            (meknes / "source_manifest.json").write_text(json.dumps({
                "dataset": "OliveTreeCrownsDb", "version": 3, "license": "CC BY 4.0",
                "doi": "10.17632/xym8rd2srf.3", "source": "https://data.mendeley.com/datasets/xym8rd2srf/3",
                "files": source_files,
            }))

            result = append_meknes_candidates(root, meknes)
            self.assertFalse(result["training_ready"])
            self.assertEqual(result["meknes_source"]["original_images"], 46)
            self.assertEqual(result["meknes_source"]["independent_groups_verified"], 0)
            with (root / "candidates.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            meknes_rows = [row for row in rows if row["dataset"] == "meknes_1x1"]
            self.assertEqual(len(rows), 47)
            self.assertEqual(len(meknes_rows), 46)
            self.assertTrue(all(not row["group_id"] for row in meknes_rows))
            self.assertTrue(all(row["negative_verified"] == "false" for row in meknes_rows))
            snapshot = (root / "candidates.csv").read_bytes()
            with self.assertRaisesRegex(ValueError, "already exist"):
                append_meknes_candidates(root, meknes)
            self.assertEqual((root / "candidates.csv").read_bytes(), snapshot)

    def test_download_checksum_blocks_corrupt_data_and_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as temp:
            expected = hashlib.md5(b"verified fixture archive").hexdigest()
            with patch("notebooks.olive_data_preparation.OTD_ARCHIVES", {"test.zip": expected}), \
                    patch("urllib.request.urlopen", return_value=io.BytesIO(b"corrupt response")):
                with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                    download_otd_originals(temp)
                self.assertFalse((Path(temp) / "test.zip").exists())
            target = Path(temp) / "test.zip"
            target.write_bytes(b"existing unverified data")
            with patch("notebooks.olive_data_preparation.OTD_ARCHIVES", {"test.zip": expected}), \
                    patch("urllib.request.urlopen") as request:
                with self.assertRaisesRegex(ValueError, "existing file preserved"):
                    download_otd_originals(temp)
                request.assert_not_called()
            self.assertEqual(target.read_bytes(), b"existing unverified data")

    def test_candidates_audit_edges_duplicates_and_missing_labels_without_inventing_groups(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images, labels = root / "uav/images", root / "uav/labels"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            image = Image.new("RGB", (20, 20), "green")
            image.save(images / "a.png")
            image.save(images / "b.png", compress_level=0)
            Image.new("RGB", (20, 20), "blue").save(images / "c.png")
            Image.new("RGB", (20, 20), "red").save(images / "d.png")
            (labels / "a.txt").write_text("0 .95 .5 .2 .2\n")
            (labels / "b.txt").write_text("0 .5 .5 .2 .2\n")
            (labels / "c.txt").write_text("")
            sources = [{"folder": "uav", "dataset": "fixture", "sensor": "drone",
                        "source": "test", "licence": "fixture"}]
            output = root / "candidates.csv"
            audit = audit_candidates(root, sources, output)
            stats = audit["domains"]["drone"]
            self.assertEqual(stats["duplicate_images"], 1)
            self.assertEqual(stats["boxes_outside_image"], 1)
            self.assertEqual(stats["missing_labels"], 1)
            self.assertEqual(stats["empty_labels"], 1)
            self.assertFalse(audit["training_ready"])
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(r["group_id"] == "" and r["negative_verified"] == "false" for r in rows))
            self.assertEqual(rows[1]["duplicate_of"], rows[0]["scene_id"])
            with self.assertRaisesRegex(ValueError, "group_id"):
                read_manifest(output, root)
            before = output.read_bytes()
            with self.assertRaisesRegex(ValueError, "preserve"):
                audit_candidates(root, sources, output)
            self.assertEqual(output.read_bytes(), before)

    def test_extraction_rejects_traversal_and_changed_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive, destination = root / "source.zip", root / "data"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("../escape.txt", "not allowed")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                extract_source_archive(archive, destination)
            self.assertFalse((root / "escape.txt").exists())
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("labels/scene.txt", "")
            extract_source_archive(archive, destination)
            extract_source_archive(archive, destination)
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("labels/scene.txt", "changed")
            with self.assertRaisesRegex(ValueError, "already exists"):
                extract_source_archive(archive, destination)


if __name__ == "__main__":
    unittest.main()
