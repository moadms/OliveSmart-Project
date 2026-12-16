"""Build self-contained Kaggle GPU notebook notebooks/OliveSmart_drone_v3_kaggle.ipynb."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def _code_cell(cell_id: str, text: str) -> dict:
    lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
    return {"cell_type": "code", "execution_count": None, "id": cell_id, "metadata": {}, "outputs": [], "source": lines}


def _md_cell(cell_id: str, text: str) -> dict:
    lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": lines}


def build_notebook() -> Path:
    module_names = [
        "olive_colab_pipeline.py",
        "olive_data_preparation.py",
        "olive_experiments.py",
        "olive_meknes_adaptation.py",
        "olive_drone_v2.py",
        "olive_drone_v3.py",
    ]
    modules_dict = {name: (NB_DIR / name).read_text(encoding="utf-8") for name in module_names}
    modules_dict["__init__.py"] = '"""OliveSmart notebook helper package."""\n'
    manifest_text = (NB_DIR / "meknes_source_manifest.json").read_text(encoding="utf-8")

    cells = [
        _md_cell("drone-v3-000", """# OliveSmart — Drone Image & Video v3 Multi-Site / Multi-Altitude (Kaggle GPU)

Notebook autonome conçu pour corriger le sur-apprentissage mono-ferme (v1/v2) et l'échec multi-altitude vidéo du modèle OTD initial :
- **Fusion multi-sites vérifiée** :
  1. **ICAERUS / OTD (`Zenodo 13121962`)** : 1 925 images UAV réelles groupées strictement par vol (`infer_flights`) sans fuite entre `train` / `val` / `test`.
  2. **OliveTreeCrownsDb v3 Meknès (`Mendeley xym8rd2srf/3`)** : 46 photos `5472×3648` avec séparation spatiale stricte et fenêtres multi-altitudes (`640`, `960`, `1440`, `2240`, `3240` px redimensionnées en `640`) + crops négatifs vérifiés.
- **Augmentations réalistes vidéo & caméras obliques (train uniquement)** : déformation perspective de tangage (`oblique_warp_sample`), flou de mouvement directionnel + compression JPEG basse bande passante (`video_stream_degrade`).
- **Validation externe sans fuite** : **SPADE OC2 (`Zenodo 21510492`)** réservé exclusivement à l'évaluation inter-sites après gel du modèle et des seuils."""),
        _code_cell("drone-v3-001", """%pip install -q ultralytics==8.3.235 pillow==11.3.0 scipy matplotlib pandas tifffile==2026.12.12
import torch, torchvision, ultralytics
if not torch.cuda.is_available():
    raise RuntimeError('GPU Kaggle requis : activer GPU T4 / P100 dans Settings.')
print('CUDA_VERIFIED', '| GPU', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| ultralytics', ultralytics.__version__, flush=True)"""),
        _code_cell("drone-v3-002", f"""import hashlib, json, os, shutil, sys, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path('/tmp/OliveSmartDroneV3')
OUTPUT = Path('/kaggle/working/olive_drone_v3')
ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
if shutil.disk_usage(ROOT).free < 8 * 2**30:
    raise RuntimeError('Au moins 8 GiB libres requis sur /tmp.')

MODULES = {repr(modules_dict)}
(ROOT / 'notebooks').mkdir(exist_ok=True)
for name, content in MODULES.items():
    (ROOT / 'notebooks' / name).write_text(content, encoding='utf-8')
PUBLIC_MANIFEST = json.loads({repr(manifest_text)})
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks import olive_colab_pipeline as pipeline
from notebooks import olive_data_preparation as prep
from notebooks import olive_experiments as exp
from notebooks import olive_meknes_adaptation as adaptation
from notebooks import olive_drone_v2 as v2
from notebooks import olive_drone_v3 as v3
print('MODULES_LOADED', v3.POLICY['version'], flush=True)"""),
        _code_cell("drone-v3-003", """# 1) Meknes OliveTreeCrownsDb v3 (from /kaggle/input bundle if attached, else checksum-verified Mendeley download)
meknes_dir = ROOT / 'Meknes_1x1'
bundles = list(Path('/kaggle/input').rglob('Meknes_1x1_public_v3.zip'))
if len(bundles) == 1:
    adaptation.extract_public_sources(bundles[0], meknes_dir, PUBLIC_MANIFEST)
else:
    adaptation.download_public_archive(meknes_dir, PUBLIC_MANIFEST)
meknes_split, negatives, meknes_report = adaptation.prepare_meknes(meknes_dir, OUTPUT / 'audit_meknes', download=False, clip_boxes=True)
print('MEKNES_SPLIT', json.dumps(meknes_report['sizes']), flush=True)

# 2) OTD / ICAERUS Olive UAV (Zenodo 13121962, MD5 verified, flight-disjoint split)
otd_cache = ROOT / 'otd_cache'
otd_extracted = ROOT / 'OTD'
prep.download_otd_originals(otd_cache)
for arch_name in prep.OTD_ARCHIVES:
    part_name = Path(arch_name).stem
    if not (otd_extracted / part_name).exists():
        prep.extract_source_archive(otd_cache / arch_name, otd_extracted / part_name)

otd_rows = []
for img_path in sorted(otd_extracted.rglob('*.jpg')):
    lbl_path = img_path.parent.parent / 'labels' / (img_path.stem + '.txt')
    if not lbl_path.is_file():
        continue
    with Image.open(img_path) as im:
        w, h = im.size
    boxes = exp.read_yolo_labels(lbl_path, w, h)
    otd_rows.append({'scene_id': img_path.stem, 'image': str(img_path), 'boxes': boxes, 'width': w, 'height': h})
otd_splits = v3.split_otd_by_flight(otd_rows, val_frac=0.15, test_frac=0.15, seed=v3.POLICY['seed'])
print('OTD_FLIGHT_SPLITS', {k: len(v) for k, v in otd_splits.items()}, flush=True)"""),
        _code_cell("drone-v3-004", """dataset_dir = ROOT / 'dataset_v3'
neg_paths = [Path(n['image']) for n in negatives]
counts = v3.build_multisite_dataset(meknes_split, otd_splits, neg_paths, dataset_dir, v3.POLICY)
pipeline.write_json(OUTPUT / 'dataset_counts.json', counts)
print('DATASET_V3_COUNTS', json.dumps(counts), flush=True)"""),
        _code_cell("drone-v3-005", """from ultralytics import YOLO
run_dir = OUTPUT / 'runs' / v3.POLICY['version']
best_pt = run_dir / 'weights' / 'best.pt'
last_pt = run_dir / 'weights' / 'last.pt'
t0 = time.perf_counter()
if last_pt.exists() and not best_pt.exists():
    YOLO(str(last_pt)).train(resume=True, device=0)
elif not best_pt.exists():
    YOLO(v3.POLICY['base_model']).train(
        data=str(dataset_dir / 'data.yaml'),
        epochs=v3.POLICY['epochs'],
        patience=v3.POLICY['patience'],
        imgsz=v3.POLICY['imgsz'],
        batch=v3.POLICY['batch'],
        optimizer='AdamW',
        lr0=v3.POLICY['lr0'],
        lrf=0.01,
        cos_lr=v3.POLICY['cos_lr'],
        weight_decay=0.0005,
        warmup_epochs=3,
        scale=0.60,
        perspective=0.0005,
        degrees=45.0,
        fliplr=0.5,
        flipud=0.5,
        mosaic=0.8,
        mixup=0.1,
        hsv_h=0.02,
        hsv_s=0.6,
        hsv_v=0.4,
        seed=v3.POLICY['seed'],
        deterministic=True,
        workers=2,
        project=str(OUTPUT / 'runs'),
        name=v3.POLICY['version'],
        exist_ok=True,
        device=0,
        save=True,
        save_period=10,
        plots=True,
    )
train_sec = time.perf_counter() - t0
model = YOLO(str(best_pt))
if list(model.names.values()) != ['Olive_Tree']:
    raise RuntimeError(f'Unexpected classes: {model.names}')
print('TRAINED_V3', pipeline.sha256(best_pt), '| seconds:', round(train_sec, 1), flush=True)"""),
        _code_cell("drone-v3-006", """# Validation threshold search across OTD flights, Meknes spatial holdout, and simulated video frames (zero test leakage)
mk_val_preds = v2.predict_tiled(model, meknes_split['val'], 1440, v2.POLICY, device=0)
mk_val_960 = v2.predict_tiled(model, meknes_split['val'], 960, v2.POLICY, device=0)
otd_val_preds = exp.detect_scenes(model, otd_splits['val'], imgsz=640, floor=0.05, iou=0.5, device=0)
sim_frames = v2.frame_set(meknes_split['val'], v2.POLICY)
sim_frame_preds = v2.predict_whole(model, sim_frames, v2.POLICY, device=0)
neg_rows_eval = [{'scene_id': Path(p).stem, 'image': str(p), 'boxes': []} for p in neg_paths]
neg_preds = v2.predict_tiled(model, neg_rows_eval, 1440, v2.POLICY, device=0)

candidates = []
for conf in v3.POLICY['confidence_grid']:
    mk_m = exp.evaluate_scenes(meknes_split['val'], mk_val_preds, conf, with_ap=True)
    otd_m = exp.evaluate_scenes(otd_splits['val'], otd_val_preds, conf, with_ap=True)
    frm_m = exp.evaluate_scenes(sim_frames, sim_frame_preds, conf, with_ap=True)
    neg_fp = sum(sum(b[4] >= conf for b in neg_preds[r['scene_id']]['boxes']) for r in neg_rows_eval)
    mk_m['negative_FP_total'] = neg_fp
    base_score = v3.balanced_selection_score(mk_m, otd_m)
    combo_score = (round(0.4 * float(mk_m['F1']) + 0.4 * float(otd_m['F1']) + 0.2 * float(frm_m['F1']), 6), *base_score)
    candidates.append((combo_score, conf, mk_m, otd_m, frm_m, neg_fp))

best_score, best_conf, mk_val_m, otd_val_m, frm_val_m, neg_fp = max(candidates, key=lambda x: x[0])

# Final frozen evaluations on held-out OTD flights + unseen SPADE Greece tiles (with Zenodo retry fallback)
otd_test_preds = exp.detect_scenes(model, otd_splits['test'], imgsz=640, floor=0.05, iou=0.5, device=0)
otd_test_m = exp.evaluate_scenes(otd_splits['test'], otd_test_preds, best_conf, with_ap=True)
spade_m_1440 = None
spade_m_960 = None
spade_error = None
try:
    for _spade_try in range(4):
        try:
            spade_root = v2.download_spade_tiles(ROOT / 'SPADE_OC2')
            break
        except Exception:
            if _spade_try == 3:
                raise
            time.sleep(10 * (_spade_try + 1))
    spade_rows, spade_audit = v2.read_spade_rows(spade_root, ROOT / 'SPADE_RGB')
    spade_preds_1440 = v2.predict_tiled(model, spade_rows, 1440, v2.POLICY, device=0)
    spade_m_1440 = {k: v for k, v in exp.evaluate_scenes(spade_rows, spade_preds_1440, best_conf, with_ap=True).items() if k != 'per_image'}
    spade_preds_960 = v2.predict_tiled(model, spade_rows, 960, v2.POLICY, device=0)
    spade_m_960 = {k: v for k, v in exp.evaluate_scenes(spade_rows, spade_preds_960, best_conf, with_ap=True).items() if k != 'per_image'}
except Exception as exc:
    spade_error = f'{type(exc).__name__}: {exc}'
    print('SPADE_HOLDOUT_WARNING', spade_error, flush=True)

summary = {
    'version': v3.POLICY['version'],
    'weights_sha256': pipeline.sha256(best_pt),
    'selected_confidence': best_conf,
    'selection_score': best_score,
    'meknes_val_tile1440': {k: v for k, v in mk_val_m.items() if k != 'per_image'},
    'meknes_val_tile960': {k: v for k, v in exp.evaluate_scenes(meknes_split['val'], mk_val_960, best_conf).items() if k != 'per_image'},
    'meknes_sim_video_frames': {k: v for k, v in frm_val_m.items() if k != 'per_image'},
    'meknes_negative_fp_total': neg_fp,
    'otd_val': {k: v for k, v in otd_val_m.items() if k != 'per_image'},
    'otd_heldout_test': {k: v for k, v in otd_test_m.items() if k != 'per_image'},
    'spade_external_tile1440': spade_m_1440,
    'spade_external_tile960': spade_m_960,
    'spade_error': spade_error,
    'dataset_counts': counts,
}
shutil.copy2(best_pt, OUTPUT / 'best.pt')
pipeline.write_json(OUTPUT / 'model_card_v3.json', summary)
zip_path = shutil.make_archive('/kaggle/working/olive_drone_v3_results', 'zip', OUTPUT)
print('V3_RESULTS_SUMMARY', json.dumps(summary, indent=2), flush=True)
print('EXPORT_ZIP', zip_path, flush=True)"""),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path = NB_DIR / "OliveSmart_drone_v3_kaggle.ipynb"
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p = build_notebook()
    print("Generated:", p)
