"""Collect original datasets and audit candidates without inventing provenance."""
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse


OTD_SOURCE = "https://zenodo.org/records/13121962"
OTD_ARCHIVES = {
    "train_original.zip": "e711f261abdd6f8f93e28cf13c0590ff",
    "valid.zip": "492b5c57762d6e526c9f2f15f7582028",
    "test.zip": "e4b68cd806f478476b157195c7b58b96",
}
MENDELEY_VERSION = 3
MENDELEY_API = "https://data.mendeley.com/public-api/datasets/xym8rd2srf/files"
MENDELEY_FOLDERS = {
    "images": "b162deb5-11ea-4018-9663-58c925f3d3f2",
    "labels": "3be482a7-764e-48c6-b0eb-601bd75b246c",
}


def _curl_download(url, target):
    executable = shutil.which("curl.exe") or shutil.which("curl")
    if not executable:
        raise RuntimeError("curl is required for resumable, checksum-verified Mendeley downloads")
    subprocess.run([
        executable, "--fail", "--location", "--silent", "--show-error",
        "--retry", "3", "--retry-all-errors", "--connect-timeout", "30",
        "--max-time", "600", "--continue-at", "-",
        "--referer", "https://data.mendeley.com/datasets/xym8rd2srf/3",
        "--user-agent",
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "--output", str(target), url,
    ], check=True)


def _read_mendeley_listing(kind, folder_id, work):
    url = (f"{MENDELEY_API}?folder_id={folder_id}&version={MENDELEY_VERSION}"
           "&$start=0&$limit=1000")
    target = Path(work) / f"{kind}.json"
    _curl_download(url, target)
    entries = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or len(entries) != 46:
        raise ValueError(f"Mendeley v{MENDELEY_VERSION} {kind}: expected 46 files")
    suffix = ".JPG" if kind == "images" else ".txt"
    normalized = []
    for entry in entries:
        details = entry.get("content_details") or {}
        name, file_url = entry.get("filename"), details.get("download_url", "")
        if (not isinstance(name, str) or not name.endswith(suffix)
                or not re.fullmatch(r"DJI_\d{4}" + re.escape(suffix), name)
                or not isinstance(details.get("size"), int)
                or not re.fullmatch(r"[0-9a-f]{64}", details.get("sha256_hash", ""))
                or urlparse(file_url).hostname != "data.mendeley.com"
                or not urlparse(file_url).path.startswith("/public-files/datasets/xym8rd2srf/files/")):
            raise ValueError(f"Invalid Mendeley source entry: {name}")
        normalized.append({
            "name": name, "id": entry.get("id"), "size": details["size"],
            "sha256": details["sha256_hash"], "url": file_url,
        })
    if len({item["name"] for item in normalized}) != 46:
        raise ValueError(f"Duplicate Mendeley {kind} filenames")
    return sorted(normalized, key=lambda item: item["name"])


def download_mendeley_file(destination, entry):
    """Keep an existing verified file, or download and verify before publishing it."""
    folder = Path(destination)
    if Path(entry["name"]).name != entry["name"]:
        raise ValueError("Mendeley filename must not contain a directory")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / entry["name"]
    if target.is_file():
        if target.stat().st_size != entry["size"] or file_digest(target) != entry["sha256"]:
            raise ValueError(f"Existing source file differs; preserved: {target}")
    else:
        partial = target.with_name(target.name + ".part")
        _curl_download(entry["url"], partial)
        if partial.stat().st_size != entry["size"] or file_digest(partial) != entry["sha256"]:
            raise ValueError(f"Mendeley SHA-256/size mismatch; partial preserved for inspection: {partial}")
        partial.replace(target)
    return target


def download_mendeley_1x1(destination):
    """Fetch only the 46 original Meknes 1x1 photos and paired YOLO labels."""
    destination = Path(destination).resolve()
    if not shutil.which("curl.exe") and not shutil.which("curl"):
        raise RuntimeError("curl is required for resumable Mendeley downloads")
    destination.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination).free < 450 * 2**20:
        raise RuntimeError("Need at least 450 MiB free for Meknes 1x1 images, labels and downloads")
    with tempfile.TemporaryDirectory(prefix="mendeley-listing-") as work:
        files = {
            kind: _read_mendeley_listing(kind, folder, work)
            for kind, folder in MENDELEY_FOLDERS.items()
        }
    image_stems = {Path(item["name"]).stem for item in files["images"]}
    label_stems = {Path(item["name"]).stem for item in files["labels"]}
    if image_stems != label_stems:
        raise ValueError("Mendeley original images do not have a one-to-one label set")

    manifest = {
        "dataset": "OliveTreeCrownsDb",
        "version": MENDELEY_VERSION,
        "doi": "10.17632/xym8rd2srf.3",
        "license": "CC BY 4.0",
        "source": "https://data.mendeley.com/datasets/xym8rd2srf/3",
        "folder": "OliveTreeCrownsDb/1x1",
        "description": "46 original DJI Phantom 4 RTK photos and paired YOLO labels from one Meknes farm",
        "files": files,
    }
    manifest_path = destination / "source_manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(f"Existing Mendeley manifest differs; preserved: {manifest_path}")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for kind, entries in files.items():
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(download_mendeley_file, destination / kind, entry) for entry in entries]
            for index, future in enumerate(as_completed(futures), start=1):
                future.result()
            if index % 10 == 0 or index == len(entries):
                print(f"Mendeley {kind}: verified {index}/{len(entries)}", flush=True)
    return manifest


def append_meknes_candidates(training_root, meknes_root):
    """Add reviewed-source metadata as candidates while preserving empty groups."""
    root, meknes_root = Path(training_root).resolve(), Path(meknes_root).resolve()
    manifest = json.loads((meknes_root / "source_manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("dataset") != "OliveTreeCrownsDb" or manifest.get("version") != 3
            or manifest.get("license") != "CC BY 4.0"):
        raise ValueError("Unexpected Mendeley dataset identity, version or license")
    for kind, entries in manifest["files"].items():
        if kind not in ("images", "labels") or len(entries) != 46:
            raise ValueError("Expected only the 46 original 1x1 images and YOLO labels")
        for entry in entries:
            path = meknes_root / kind / entry["name"]
            if not path.is_file() or path.stat().st_size != entry["size"] \
                    or file_digest(path) != entry["sha256"]:
                raise ValueError(f"Mendeley source file missing or changed: {path}")

    candidate_path, audit_path = root / "candidates.csv", root / "audit.json"
    if not candidate_path.is_file() or not audit_path.is_file():
        raise ValueError("The original candidate inventory is missing; refusing to replace it")
    fields = None
    with candidate_path.open(encoding="utf-8", newline="") as stream:
        old_reader = csv.DictReader(stream)
        fields = old_reader.fieldnames
        original_rows = list(old_reader)
    with tempfile.TemporaryDirectory(prefix=".meknes-candidates-", dir=root) as work:
        generated = Path(work) / "meknes.csv"
        meknes_relative = meknes_root.relative_to(root).as_posix()
        new_summary = audit_candidates(root, [{
            "folder": meknes_relative,
            "dataset": "meknes_1x1",
            "source": manifest["source"],
            "licence": manifest["license"],
            "sensor": "drone",
        }], generated)
        with generated.open(encoding="utf-8", newline="") as stream:
            new_rows = list(csv.DictReader(stream))
        existing_ids = {row["scene_id"] for row in original_rows}
        duplicate_ids = existing_ids.intersection(row["scene_id"] for row in new_rows)
        if duplicate_ids:
            raise ValueError("Meknes candidate IDs already exist; original inventory preserved")
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=root,
                prefix=".candidates-", suffix=".tmp", delete=False) as stream:
            temp_candidates = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
            writer.writeheader()
            writer.writerows(original_rows)
            writer.writerows(new_rows)

        old_audit = json.loads(audit_path.read_text(encoding="utf-8"))
        for key in ("sources", "domains"):
            for name, stats in new_summary[key].items():
                target_stats = old_audit[key].setdefault(name, {})
                for metric, count in stats.items():
                    target_stats[metric] = target_stats.get(metric, 0) + count
        old_audit["training_ready"] = False
        old_audit["meknes_source"] = {
            "doi": manifest["doi"],
            "version": manifest["version"],
            "license": manifest["license"],
            "original_images": len(manifest["files"]["images"]),
            "downloaded_boxes": sum(int(row["box_count"]) for row in new_rows),
            "independent_groups_verified": 0,
            "verified_negative_scenes": sum(
                row["negative_verified"] == "true" for row in new_rows
            ),
            "warning": "46 originals from one farm; flight/parcel grouping and negative scenes remain unverified.",
        }
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=root,
                prefix=".audit-", suffix=".tmp", delete=False) as stream:
            temp_audit = Path(stream.name)
            json.dump(old_audit, stream, indent=2)
        os.replace(temp_candidates, candidate_path)
        os.replace(temp_audit, audit_path)
    return old_audit


def file_digest(path, algorithm="sha256"):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def download_otd_originals(cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    archives = []
    for name, expected in OTD_ARCHIVES.items():
        target = cache / name
        if not target.exists():
            if shutil.disk_usage(cache).free < 2 * 2**30:
                raise RuntimeError("Need 2 GiB free for original OTD archives and extraction")
            print("Downloading original OTD archive:", name, flush=True)
            partial = target.with_suffix(".zip.part")
            with urllib.request.urlopen(f"{OTD_SOURCE}/files/{name}?download=1", timeout=60) as response:
                with partial.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            if file_digest(partial, "md5") != expected:
                raise ValueError(f"Checksum mismatch: {partial}; not extracted")
            partial.rename(target)
        elif file_digest(target, "md5") != expected:
            raise ValueError(f"Checksum mismatch: {target}; existing file preserved")
        archives.append(target)
    return archives


def extract_source_archive(archive, destination):
    destination = Path(destination).resolve()
    digest = file_digest(archive)
    marker = destination / ".source-sha256"
    if destination.exists():
        if marker.is_file() and marker.read_text().strip() == digest:
            return
        raise ValueError(f"Extraction destination already exists without matching audit: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        if shutil.disk_usage(destination.parent).free < sum(i.file_size for i in source.infolist()) + 256 * 2**20:
            raise RuntimeError("Insufficient disk for extracted source")
        seen = set()
        for item in source.infolist():
            target = (destination / item.filename).resolve()
            key = str(target).casefold()
            if (not target.is_relative_to(destination) or key in seen
                    or (item.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f"Unsafe or duplicate archive entry: {item.filename}")
            seen.add(key)
        source.extractall(destination)
    marker.write_text(digest, encoding="utf-8")


def audit_candidates(root, sources, output):
    """Sources specify folders and declared domains; all human verification stays unset."""
    from PIL import Image
    root, output = Path(root).resolve(), Path(output)
    if output.exists():
        raise ValueError(f"Candidate manifest exists; preserve reviewed data: {output}")
    fields = ["scene_id", "group_id", "group_evidence", "sensor", "image", "label",
              "source", "licence", "species_verified", "negative_verified", "is_full_scene",
              "dataset", "publisher_partition", "width", "height", "box_count",
              "boxes_outside_image", "invalid_boxes", "image_sha256", "label_sha256",
              "pixels_sha256", "duplicate_of", "review_required"]
    rows, seen = [], {}
    summary = {"training_ready": False, "sources": {}, "domains": {},
               "verified_groups": 0, "verified_negative_scenes": 0,
               "warning": "Candidates only. Recover parcel/flight groups and full-scene provenance; "
                          "verify species, negatives and edge boxes before grouped splitting. "
                          "Publisher partitions are recorded, NOT used as independent groups."}
    for source in sources:
        folder = (root / source["folder"]).resolve()
        if not folder.is_relative_to(root) or not folder.is_dir():
            raise ValueError(f"Invalid source folder: {folder}")
        images = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
        if not images:
            raise ValueError(f"No source images found: {folder}")
        for image in images:
            relative = image.relative_to(root)
            parts = list(relative.parts)
            image_dirs = [i for i, part in enumerate(parts[:-1]) if part.lower() == "images"]
            if image_dirs:
                parts[image_dirs[-1]] = "labels"
            label = (root.joinpath(*parts)).with_suffix(".txt")
            sensor = source.get("sensor") or image.stem.split("_", 1)[0]
            if sensor not in ("satellite", "sat", "drone"):
                raise ValueError(f"Unknown declared domain for {image.name}")
            sensor = "satellite" if sensor == "sat" else sensor
            scene_id = source["dataset"] + "_" + hashlib.sha256(relative.as_posix().encode()).hexdigest()[:16]
            with Image.open(image) as decoded:
                rgb = decoded.convert("RGB")
                width, height = rgb.size
                pixels = hashlib.sha256(f"{width}x{height}:".encode() + rgb.tobytes()).hexdigest()
            duplicate = seen.setdefault(pixels, scene_id)
            count = outside = invalid = 0
            issues = ["group_and_parcel_evidence", "full_scene_provenance", "species_review"]
            if not label.is_file():
                issues.append("missing_label_not_a_negative")
            else:
                for line in label.read_text(encoding="utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    count += 1
                    try:
                        cls, cx, cy, w, h = map(float, line.split())
                    except ValueError:
                        invalid += 1
                        continue
                    if cls != 0 or not all(math.isfinite(x) for x in (cx, cy, w, h)) or w <= 0 or h <= 0:
                        invalid += 1
                        continue
                    x1, y1, x2, y2 = cx-w/2, cy-h/2, cx+w/2, cy+h/2
                    outside += int(min(x1, y1) < 0 or max(x2, y2) > 1)
                    invalid += int(x2 <= 0 or y2 <= 0 or x1 >= 1 or y1 >= 1)
                if count == 0:
                    issues.append("empty_label_verify_negative")
            if outside:
                issues.append("inspect_edge_boxes_before_clipping")
            if invalid:
                issues.append("invalid_boxes")
            if duplicate != scene_id:
                issues.append("duplicate_pixels_do_not_split_or_count_twice")
            row = dict.fromkeys(fields, "")
            row.update(scene_id=scene_id, sensor=sensor, image=relative.as_posix(),
                       label=label.relative_to(root).as_posix(), source=source["source"],
                       licence=source.get("licence", ""), species_verified="false",
                       negative_verified="false", is_full_scene="false", dataset=source["dataset"],
                       publisher_partition=next((p for p in relative.parts if p in ("train_original", "valid", "val", "test", "train")), ""),
                       width=width, height=height, box_count=count, boxes_outside_image=outside,
                       invalid_boxes=invalid, image_sha256=file_digest(image),
                       label_sha256=file_digest(label) if label.is_file() else "", pixels_sha256=pixels,
                       duplicate_of=duplicate if duplicate != scene_id else "",
                       review_required=";".join(issues))
            rows.append(row)
            for key, value in (("sources", source["dataset"]), ("domains", sensor)):
                stats = summary[key].setdefault(value, dict(images=0, boxes=0, empty_labels=0,
                    missing_labels=0, boxes_outside_image=0, invalid_boxes=0, duplicate_images=0))
                for name, amount in dict(images=1, boxes=count, empty_labels=int(label.is_file() and count == 0),
                        missing_labels=int(not label.is_file()), boxes_outside_image=outside,
                        invalid_boxes=invalid, duplicate_images=int(duplicate != scene_id)).items():
                    stats[name] += amount
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return summary


def build_otd_smoke_dataset(otd_root, output_dir):
    """Write a YOLO data.yaml for a NON-independent smoke run on the OTD publisher splits."""
    otd_root, output_dir = Path(otd_root).resolve(), Path(output_dir)
    splits, owners = {}, {}
    for key, stem in (("train", "train_original"), ("val", "valid"), ("test", "test")):
        folders = [p for p in (otd_root / stem).rglob("images")
                   if p.is_dir() and (p.parent / "labels").is_dir()]
        if len(folders) != 1:
            raise ValueError(f"OTD {stem}: expected one images/labels pair, found {len(folders)}")
        images = sorted(p for p in folders[0].iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not images:
            raise ValueError(f"OTD {stem}: no images")
        boxes = 0
        for image in images:
            if "_aug_" in image.stem:
                raise ValueError(f"OTD {stem}: augmented image {image.name} must not be used")
            label = folders[0].parent / "labels" / (image.stem + ".txt")
            if not label.is_file():
                raise ValueError(f"OTD {stem}: missing label for {image.name}; not treated as a negative")
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                values = line.split()
                if (len(values) != 5 or float(values[0]) != 0
                        or not all(math.isfinite(float(v)) for v in values[1:])):
                    raise ValueError(f"OTD {stem}: unexpected YOLO line in {label.name}")
                boxes += 1
            owners.setdefault(file_digest(image), set()).add(key)
        splits[key] = {"images": len(images), "boxes": boxes, "path": str(folders[0])}
    output_dir.mkdir(parents=True, exist_ok=True)
    data_yaml = output_dir / "otd_smoke.yaml"
    data_yaml.write_text("".join(f"{key}: {json.dumps(info['path'])}\n" for key, info in splits.items())
                         + "names:\n  0: tree\n", encoding="utf-8")
    return {
        "data_yaml": str(data_yaml), "splits": splits, "independent": False,
        "identical_images_across_splits": sum(1 for keys in owners.values() if len(keys) > 1),
        "verified_negative_images": 0,
        "warning": "SMOKE RUN ONLY: publisher splits share capture days/flights, the source names the "
                   "class 'tree' without stating the species, and there are no verified negatives. "
                   "Metrics are optimistic and must not be reported as an independent olive benchmark.",
    }


def collect_training_candidates(destination, project_archive=None, include_otd=True):
    root = Path(destination).resolve()
    output = root / "candidates.csv"
    if output.exists() or (root / "audit.json").exists():
        raise ValueError("Collection audit exists; use a new destination, never overwrite reviewed provenance")
    sources = []
    if project_archive:
        extract_source_archive(project_archive, root / "project")
        sources.append({"folder": "project", "dataset": "project", "source": Path(project_archive).name})
    if include_otd:
        for archive in download_otd_originals(root / "_archives"):
            extract_source_archive(archive, root / "OTD" / archive.stem)
        sources.append({"folder": "OTD", "dataset": "otd", "source": OTD_SOURCE,
                        "sensor": "drone", "licence": "CC BY 4.0"})
    if not sources:
        raise ValueError("Select at least one source")
    summary = audit_candidates(root, sources, output)
    (root / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary
