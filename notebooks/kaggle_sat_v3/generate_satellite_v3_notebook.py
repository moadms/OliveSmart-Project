"""Generate self-contained Kaggle GPU notebook notebooks/kaggle_sat_v3/OliveSmart_satellite_v3_kaggle.ipynb."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NB_DIR = ROOT / "notebooks"

TRAIN_PHOTOS = ("DJI_0383", "DJI_0384", "DJI_0388", "DJI_0389", "DJI_0390", "DJI_0391", "DJI_0392", "DJI_0393")

EXISTING_MODULES = (
    "olive_colab_pipeline.py",
    "olive_data_preparation.py",
    "olive_experiments.py",
    "olive_meknes_adaptation.py",
    "olive_drone_v2.py",
    "olive_satellite_sim.py",
    "olive_satellite_v2.py",
)

TRAIN_WORKER = r'''
import json, sys, time
from pathlib import Path
import torch
from ultralytics import YOLO
from notebooks.olive_satellite_v3 import ARCHITECTURE_SPECS, POLICY

arch, tag, data_yaml, yaml_path, weights_dir_str, out_dir_str, max_hours_str = sys.argv[1:8]
out_dir = Path(out_dir_str)
weights_dir = Path(weights_dir_str)
max_hours = float(max_hours_str)
spec = ARCHITECTURE_SPECS[arch]

gpus = torch.cuda.device_count()
device = "0,1" if gpus >= 2 else 0
batch = spec["batch"] if gpus >= 2 else spec["batch_single_gpu"]

run_dir = out_dir / "runs" / tag
last_pt = run_dir / "weights" / "last.pt"
t0 = time.perf_counter()

if last_pt.exists():
    YOLO(str(last_pt)).train(resume=True, device=device)
else:
    pretrained_path = weights_dir / spec["pretrained"]
    model = YOLO(str(yaml_path)).load(str(pretrained_path))
    train_kwargs = dict(
        data=data_yaml,
        epochs=POLICY["epochs"],
        patience=POLICY["patience"],
        batch=batch,
        nbs=POLICY["nbs"],
        imgsz=POLICY["imgsz"],
        seed=POLICY["seed"],
        deterministic=True,
        project=str(out_dir / "runs"),
        name=tag,
        exist_ok=True,
        device=device,
        workers=2,
        optimizer=POLICY["optimizer"],
        lr0=spec["lr0"],
        lrf=POLICY["lrf"],
        weight_decay=POLICY["weight_decay"],
        cos_lr=POLICY["cos_lr"],
        warmup_epochs=POLICY["warmup_epochs"],
        close_mosaic=POLICY["close_mosaic"],
        mosaic=POLICY["mosaic"],
        mixup=POLICY["mixup"],
        copy_paste=POLICY["copy_paste"],
        scale=POLICY["scale"],
        degrees=POLICY["degrees"],
        erasing=POLICY["erasing"],
        cls=POLICY["cls"],
        box=POLICY["box"],
        dfl=POLICY["dfl"],
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.02,
        hsv_s=0.60,
        hsv_v=0.45,
        max_det=POLICY["max_det"],
        cache=False,
        amp=True,
        plots=True,
        save=True,
        save_period=25,
    )
    if max_hours > 0:
        train_kwargs["time"] = max_hours
    model.train(**train_kwargs)

best_pt = run_dir / "weights" / "best.pt"
checked = YOLO(str(best_pt))
if list(checked.names.values()) != ["Olive_Tree"]:
    raise SystemExit(f"{tag}: unexpected classes {checked.names}")
(run_dir / "done.json").write_text(json.dumps({"seconds": round(time.perf_counter() - t0, 1)}), encoding="utf-8")
'''


def _code_cell(cell_id: str, text: str) -> dict:
    lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
    return {"cell_type": "code", "execution_count": None, "id": cell_id, "metadata": {}, "outputs": [], "source": lines}


def _md_cell(cell_id: str, text: str) -> dict:
    lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": lines}


def build_notebook() -> Path:
    modules_dict = {name: (NB_DIR / name).read_text(encoding="utf-8") for name in EXISTING_MODULES}
    modules_dict["olive_satellite_v3.py"] = (HERE / "olive_satellite_v3.py").read_text(encoding="utf-8")
    modules_dict["__init__.py"] = '"""OliveSmart notebook helper package."""\n'
    manifest_text = (NB_DIR / "meknes_source_manifest.json").read_text(encoding="utf-8")

    cells = [
        _md_cell("sat-v3-000", """# OliveSmart — Modèle Satellite v3 Haute Précision & Couronnes Regroupées (Kaggle GPU)

Entraînement **dédié au domaine satellite** (sans modifier aucun fichier du projet principal) :

1. **Architecture améliorée (`YOLO11-P2P4-BiFPN + C2PSA`)** :
   - Ajout d'une tête haute résolution **`P2/4` (`160×160`, stride 4 px)** + suppression de la tête redondante `P5/32` tout en gardant le contexte global `SPPF + C2PSA` du backbone (`P5`) et une attention spatiale `C2PSA` sur `P4`.
   - Connexions **BiFPN multi-échelles** (`backbone P3/P4 -> head P3/P4`) et blocs `C3k2` (`c3k=True`) pour séparer nettement les **couronnes d'oliviers regroupées / jointives** et resserrer l'IoU (`box=8.5`, `dfl=2.0`, `mAP50-95` / `mAP75`).
   - Comparaison contrôlée de deux variantes pré-entraînées COCO (`yolo11s_p2_bifpn` vs `yolo11m_p2_bifpn`) en **DDP multi-GPU** (`2× Tesla T4`), **170 époques** (`patience=35`, `close_mosaic=25`, `AdamW + Cosine LR + Warmup`).
2. **Données & Domaines propres** :
   - **OTD (`Zenodo 13121962`, CC BY 4.0)** + passe dédiée **vergers denses / regroupés** (`dense_only=True`).
   - **OliveTreeCrownsDb v3 Meknès (`Mendeley xym8rd2srf/3`)** : 8 photos de la zone train uniquement + augmentation `75` passes.
   - **SPADE OC2 (`Zenodo 21510492`)** : couronnes méditerranéennes matures, `24` passes.
   - **Rendu satellite réaliste v3** : flou couplé à l'échelle (préservant les vallées entre arbres regroupés), ombres portées directionnelles, palette sol ocre/olivier poussiéreux, pan-sharpening Esri et CLAHE léger.
   - **Négatifs durs strictement filtrés** : filtrage spectral (`ExG / GCC`) des tuiles OAM-TCD vides pour éliminer toute scène contenant des arbres non annotés + négatifs Meknès + pistes Esri Menara + distracteurs synthétiques (toits, routes, sillons)."""),

        _code_cell("sat-v3-001", """%pip install -q ultralytics==8.3.235 tifffile "cloudpickle>=3.1.1"
import torch, ultralytics, pyarrow.parquet
if not torch.cuda.is_available():
    raise RuntimeError('Accélérateur GPU Kaggle requis (T4 / P100 / T4x2). Aucun repli CPU.')
GPUS = torch.cuda.device_count()
print('CUDA_VERIFIED | GPUs', GPUS, '|', [torch.cuda.get_device_name(i) for i in range(GPUS)],
      '| VRAM_GB', [round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1) for i in range(GPUS)],
      '| torch', torch.__version__, '| ultralytics', ultralytics.__version__, flush=True)"""),

        _code_cell("sat-v3-002", f"""import json, os, shutil, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

NOTEBOOK_START = time.monotonic()
ROOT = Path('/tmp/OliveSmartSatelliteV3')
OUTPUT = Path('/kaggle/working/olive_satellite_v3')
ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
free_gib = shutil.disk_usage(ROOT).free / 2**30
print('TMP_FREE_GIB', round(free_gib, 1), flush=True)
if free_gib < 9.0:
    raise RuntimeError(f'Au moins 9 GiB libres requis sur /tmp ({{free_gib:.1f}} GiB disponibles).')

MODULES = {repr(modules_dict)}
PUBLIC_MANIFEST = json.loads({repr(manifest_text)})
TRAIN_PHOTOS = {repr(TRAIN_PHOTOS)}
TRAIN_WORKER = {repr(TRAIN_WORKER)}

(ROOT / 'notebooks').mkdir(exist_ok=True)
for name, content in MODULES.items():
    (ROOT / 'notebooks' / name).write_text(content, encoding='utf-8')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks import olive_data_preparation as prep
from notebooks import olive_meknes_adaptation as adaptation
from notebooks import olive_drone_v2 as v2
from notebooks import olive_satellite_sim as sim
from notebooks import olive_satellite_v2 as sat_v2
from notebooks import olive_satellite_v3 as sat_v3

arch_dir = ROOT / 'arch_yamls'
arch_dir.mkdir(exist_ok=True)
for arch_key, spec in sat_v3.ARCHITECTURE_SPECS.items():
    (arch_dir / spec['yaml_name']).write_text(spec['yaml_text'], encoding='utf-8')

print('SAT_V3_POLICY', json.dumps(sat_v3.POLICY), flush=True)"""),

        _code_cell("sat-v3-003", """# 1) OTD (Zenodo 13121962, CC BY 4.0)
otd_dir = ROOT / 'OTD'
otd_cache = ROOT / 'otd_cache'
for arch in prep.download_otd_originals(otd_cache):
    prep.extract_source_archive(arch, otd_dir / arch.stem)
shutil.rmtree(otd_cache, ignore_errors=True)
otd_train = [otd_dir / 'train_original', otd_dir / 'valid']
otd_val = [otd_dir / 'test']

# 2) OliveTreeCrownsDb v3 Meknes (train zone only; keep Esri val/test zones unseen)
meknes_dir = ROOT / 'Meknes_1x1'
meknes_photos, meknes_negs = [], []
bundles = list(Path('/kaggle/input').rglob('Meknes_1x1_public_v3.zip'))
try:
    if len(bundles) == 1:
        adaptation.extract_public_sources(bundles[0], meknes_dir, PUBLIC_MANIFEST)
    else:
        adaptation.download_public_archive(meknes_dir, PUBLIC_MANIFEST)
    for pname in TRAIN_PHOTOS:
        im, lb = meknes_dir / 'images' / f'{pname}.JPG', meknes_dir / 'labels' / f'{pname}.txt'
        if im.is_file() and lb.is_file():
            meknes_photos.append((im, lb))
    meknes_negs = sorted((meknes_dir / 'negatives').glob('*.jpg'))
except Exception as exc:
    print('MEKNES_SOURCE_WARNING (continuing with remaining sources):', exc, flush=True)

# 3) SPADE OC2 (Zenodo 21510492, CC BY 4.0)
spade_rows = []
spade_dir = ROOT / 'SPADE_OC2'
try:
    extracted = v2.download_spade_tiles(spade_dir)
    spade_rows, spade_audit = v2.read_spade_rows(extracted, ROOT / 'SPADE_RGB')
    (spade_dir / 'Ortho_tiles.zip').unlink(missing_ok=True)
    shutil.rmtree(extracted, ignore_errors=True)
    print('SPADE_VERIFIED', json.dumps(spade_audit['audit']), flush=True)
except Exception as exc:
    print('SPADE_DOWNLOAD_WARNING:', exc, flush=True)

# 4) OAM-TCD empty hard negatives with strict spectral vegetation rejection
import pyarrow.parquet as pq
oam_empty_records = []
oam_cache = ROOT / 'oam_parquet'
oam_cache.mkdir(parents=True, exist_ok=True)
parquet_urls = [
    ('test-00000.parquet', 'https://huggingface.co/datasets/restor/tcd/resolve/main/data/test-00000-of-00001.parquet'),
    ('train-00000.parquet', 'https://huggingface.co/datasets/restor/tcd/resolve/main/data/train-00000-of-00007.parquet'),
    ('train-00001.parquet', 'https://huggingface.co/datasets/restor/tcd/resolve/main/data/train-00001-of-00007.parquet'),
    ('train-00002.parquet', 'https://huggingface.co/datasets/restor/tcd/resolve/main/data/train-00002-of-00007.parquet'),
]
for fname, purl in parquet_urls:
    if len(oam_empty_records) >= 200:
        break
    pfile = oam_cache / fname
    try:
        req = urllib.request.Request(purl, headers={'User-Agent': 'OliveSmart-SatV3/1.0'})
        with urllib.request.urlopen(req, timeout=180) as resp, pfile.open('wb') as out:
            shutil.copyfileobj(resp, out, 1024 * 1024)
        pf = pq.ParquetFile(pfile)
        for batch in pf.iter_batches(batch_size=32, columns=['image', 'annotation', 'coco_annotations', 'oam_id', 'image_id', 'license']):
            for row in batch.to_pylist():
                if sat_v2.is_verified_empty_oam_record(row):
                    bgr = sat_v2._decode_pil_or_bgr(row['image'])
                    if sat_v3.is_strictly_treeless_bgr(bgr):
                        oam_empty_records.append(row)
                        if len(oam_empty_records) >= 200:
                            break
            if len(oam_empty_records) >= 200:
                break
        print('OAM_PARQUET', fname, '-> clean_treeless_cumul:', len(oam_empty_records), flush=True)
    except Exception as exc:
        print('OAM_PARQUET_WARNING', fname, exc, flush=True)
    finally:
        pfile.unlink(missing_ok=True)
shutil.rmtree(oam_cache, ignore_errors=True)
print('ALL_SOURCES_READY', {'otd_train': len(sim.otd_items(otd_train)), 'meknes': len(meknes_photos), 'spade': len(spade_rows), 'oam_clean_empty': len(oam_empty_records)}, flush=True)"""),

        _code_cell("sat-v3-004", """dataset_dir = ROOT / 'ds_sat_v3'
t0 = time.perf_counter()
manifest = sat_v3.build_merged_satellite_v3_dataset(
    dataset_dir,
    otd_train,
    otd_val,
    meknes_photos=meknes_photos,
    meknes_negatives=meknes_negs,
    spade_rows=spade_rows,
    oam_records=oam_empty_records,
    esri_fetcher=sat_v2.fetch_esri_tile_bgr,
    seed=sat_v3.POLICY['seed'],
    oam_max_tiles=sat_v3.POLICY['oam_max_tiles'],
    synthetic_neg_tiles=sat_v3.POLICY['synthetic_neg_tiles'],
)
for d in (otd_dir, meknes_dir, ROOT / 'SPADE_RGB', spade_dir):
    shutil.rmtree(d, ignore_errors=True)
oam_empty_records.clear()
print('MERGED_DATASET_SECONDS', round(time.perf_counter() - t0, 1), flush=True)
print(json.dumps({k: v for k, v in manifest.items() if k != 'policy'}, indent=2), flush=True)
(OUTPUT / 'manifest_v3.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')"""),

        _code_cell("sat-v3-005", """worker_path = ROOT / 'train_sat_v3_worker.py'
worker_path.write_text(TRAIN_WORKER, encoding='utf-8')

# Pre-download and verify all pretrained weights sequentially to avoid concurrent AMP/cache corruption
from ultralytics import YOLO as _PreYOLO
weights_cache = ROOT / 'weights_cache'
weights_cache.mkdir(parents=True, exist_ok=True)
for _w in ['yolo11n.pt', 'yolo11s.pt', 'yolo11m.pt']:
    _target = weights_cache / _w
    if not _target.is_file():
        _m = _PreYOLO(_w)
        _src = Path(_m.ckpt_path or _w)
        if _src.is_file():
            shutil.copy2(_src, _target)
        del _m
    _ck = torch.load(_target, map_location='cpu', weights_only=False)
    assert isinstance(_ck, dict), f'Invalid weight file {_target}'
    del _ck
print('PRETRAINED_WEIGHTS_VERIFIED', [p.name for p in sorted(weights_cache.glob('*.pt'))], flush=True)

# Train each improved candidate sequentially using multi-GPU DDP (0,1) with Kaggle 8.2h safety guard
completed_tags = []
for arch in sat_v3.POLICY['architectures']:
    tag = f'sat_v3_{arch}'
    yaml_path = arch_dir / sat_v3.ARCHITECTURE_SPECS[arch]['yaml_name']
    elapsed_h = (time.monotonic() - NOTEBOOK_START) / 3600.0
    remaining_h = 8.2 - elapsed_h
    if remaining_h < 1.1:
        print(f'SKIP_{tag}_LOW_TIME_BUDGET remaining_h={remaining_h:.2f}', flush=True)
        continue
    # Reserve 0.55h at the end for multi-IoU evaluation, Esri map sanity check, plots and zip export
    budget_h = round(max(1.0, remaining_h - 0.55), 2)
    work_dir = ROOT / f'work_{tag}'
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(weights_cache / 'yolo11n.pt', work_dir / 'yolo11n.pt')
    log_path = OUTPUT / f'train_{tag}.log'
    env = {**os.environ, 'PYTHONPATH': str(ROOT)}
    print(f'LAUNCH {tag} | GPUs={GPUS} | budget_h={budget_h}', flush=True)
    with log_path.open('w', encoding='utf-8') as log_f:
        proc = subprocess.Popen(
            [sys.executable, str(worker_path), arch, tag, str(dataset_dir / 'data.yaml'), str(yaml_path), str(weights_cache), str(OUTPUT), str(budget_h)],
            stdout=log_f, stderr=subprocess.STDOUT, cwd=work_dir, env=env,
        )
        last_ep_printed = -1
        while proc.poll() is None:
            time.sleep(150)
            csv_p = OUTPUT / 'runs' / tag / 'results.csv'
            if csv_p.exists():
                lines = csv_p.read_text(encoding='utf-8').splitlines()
                if len(lines) > 1 and len(lines) - 1 != last_ep_printed:
                    last_ep_printed = len(lines) - 1
                    print('PROGRESS', tag, f'ep={last_ep_printed}', lines[-1][:170], flush=True)
    if proc.returncode != 0:
        print(log_path.read_text(encoding='utf-8', errors='ignore')[-4000:])
        raise RuntimeError(f'{tag} failed with code {proc.returncode}')
    completed_tags.append((arch, tag))
    print(f'FINISHED {tag} | elapsed_total_h={(time.monotonic() - NOTEBOOK_START)/3600:.2f}', flush=True)"""),

        _code_cell("sat-v3-006", """from ultralytics import YOLO
import csv as _csv
import cv2
import numpy as np
import matplotlib.pyplot as plt

val_imgs = sorted((dataset_dir / 'val' / 'images').glob('*.jpg'))
gt_by_stem = sat_v2.read_yolo_val_ground_truth(dataset_dir / 'val')

results_summary = {}
for arch, tag in completed_tags:
    run_dir = OUTPUT / 'runs' / tag
    best_pt = run_dir / 'weights' / 'best.pt'
    done_meta = json.loads((run_dir / 'done.json').read_text(encoding='utf-8')) if (run_dir / 'done.json').exists() else {}
    curve_audit = sat_v3.audit_training_curve_v3(run_dir / 'results.csv')
    model = YOLO(str(best_pt))

    val_640 = model.val(data=str(dataset_dir / 'data.yaml'), imgsz=640, batch=16, conf=0.001, iou=0.50, max_det=1500, device=0, plots=False, verbose=False)
    val_768 = model.val(data=str(dataset_dir / 'data.yaml'), imgsz=768, batch=12, conf=0.001, iou=0.50, max_det=1500, device=0, plots=False, verbose=False)

    raw_preds = {}
    t_pred0 = time.perf_counter()
    for p in val_imgs:
        res = model.predict(str(p), imgsz=640, conf=0.01, iou=0.50, max_det=1500, device=0, verbose=False)[0]
        if res.boxes is not None and len(res.boxes):
            arr = np.column_stack([res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()])
            raw_preds[p.stem] = arr.tolist()
        else:
            raw_preds[p.stem] = []
    latency_ms = round((time.perf_counter() - t_pred0) * 1000.0 / max(1, len(val_imgs)), 2)
    tile_eval = sat_v3.evaluate_tile_predictions_v3(gt_by_stem, raw_preds, sat_v3.POLICY['conf_sweep'])

    results_summary[tag] = {
        'architecture': arch,
        'train_seconds': done_meta.get('seconds'),
        'inference_ms_per_tile': latency_ms,
        'weights_sha256': sim.sha256(best_pt),
        'curve_audit': curve_audit,
        'val_640': {
            'map50': round(float(val_640.box.map50), 4),
            'map75': round(float(val_640.box.map75), 4),
            'map50_95': round(float(val_640.box.map), 4),
            'precision': round(float(val_640.box.mp), 4),
            'recall': round(float(val_640.box.mr), 4),
        },
        'val_768': {
            'map50': round(float(val_768.box.map50), 4),
            'map75': round(float(val_768.box.map75), 4),
            'map50_95': round(float(val_768.box.map), 4),
            'precision': round(float(val_768.box.mp), 4),
            'recall': round(float(val_768.box.mr), 4),
        },
        'tile_eval': tile_eval,
    }
    print('EVAL_V3', tag, json.dumps({
        'curve': curve_audit,
        'val_640': results_summary[tag]['val_640'],
        'val_768': results_summary[tag]['val_768'],
        'best_iou50': tile_eval['best_threshold_metrics'],
        'strict_iou70': tile_eval['strict_iou70_at_recommended'],
        'grouped_iou50': tile_eval['grouped_clusters_iou50'],
        'per_domain': {d: {'f1': v['f1'], 'p': v['precision'], 'r': v['recall'], 'mae': v['count_mae'], 'fp_tile': v['empty_fp_per_tile']}
                       for d, v in tile_eval['per_domain_at_recommended'].items()},
    }), flush=True)

winner_tag = sat_v3.select_winning_candidate_v3(results_summary)
winner_best = OUTPUT / 'runs' / winner_tag / 'weights' / 'best.pt'
shutil.copy2(winner_best, OUTPUT / 'best.pt')
for arch, tag in completed_tags:
    shutil.copy2(OUTPUT / 'runs' / tag / 'weights' / 'best.pt', OUTPUT / f'{tag}_best.pt')

# Verify ONNX exportability of winning model (ensures OpenVINO compatibility in production)
winner_model = YOLO(str(OUTPUT / 'best.pt'))
try:
    onnx_p = winner_model.export(format='onnx', imgsz=640, simplify=False, opset=17)
    print('ONNX_EXPORT_OK', onnx_p, flush=True)
except Exception as exc:
    print('ONNX_EXPORT_WARNING', exc, flush=True)

# Real Esri World Imagery inference-only sanity check (Haouz orchard + Menara runway negative)
def _latlng_to_tile(lat, lng, z):
    import math
    n = 2.0 ** z
    tx = int((lng + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    ty = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return tx, ty

def _esri_tiled_predict(model, bgr, upsample_f, conf_thr):
    big = cv2.resize(bgr, None, fx=upsample_f, fy=upsample_f, interpolation=cv2.INTER_CUBIC)
    h, w = big.shape[:2]
    pad_h, pad_w = max(0, 640 - h), max(0, 640 - w)
    if pad_h or pad_w:
        big_in = cv2.copyMakeBorder(big, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        big_in = big
    res = model.predict(big_in, imgsz=640, conf=conf_thr, iou=0.50, max_det=1500, device=0, verbose=False)[0]
    out = []
    if res.boxes is not None and len(res.boxes):
        for (bx1, by1, bx2, by2), sc in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
            if cx < w and cy < h:
                out.append([bx1 / upsample_f, by1 / upsample_f, bx2 / upsample_f, by2 / upsample_f, float(sc)])
    return out

esri_check_report = {}
rec_conf = results_summary[winner_tag]['tile_eval']['recommended_conf']
try:
    hx, hy = _latlng_to_tile(31.6340, -7.9650, 19)
    haouz_mosaic = np.vstack([
        np.hstack([sat_v2.fetch_esri_tile_bgr(19, hx + dx, hy + dy) for dx in range(2)])
        for dy in range(2)
    ])
    haouz_boxes = _esri_tiled_predict(winner_model, haouz_mosaic, upsample_f=3, conf_thr=rec_conf)
    runway_tile = sat_v2.fetch_esri_tile_bgr(19, 250440, 213583)
    runway_boxes = _esri_tiled_predict(winner_model, runway_tile, upsample_f=3, conf_thr=rec_conf)
    esri_check_report = {
        'recommended_conf': rec_conf,
        'haouz_z19_2x2_trees': len(haouz_boxes),
        'haouz_mean_conf': round(float(np.mean([b[4] for b in haouz_boxes])), 4) if haouz_boxes else 0.0,
        'menara_runway_z19_fp': len(runway_boxes),
    }
    vis_haouz = haouz_mosaic.copy()
    for x1, y1, x2, y2, sc in haouz_boxes:
        cv2.rectangle(vis_haouz, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
    vis_runway = runway_tile.copy()
    for x1, y1, x2, y2, sc in runway_boxes:
        cv2.rectangle(vis_runway, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
    fig_map, ax_map = plt.subplots(1, 2, figsize=(12, 6))
    ax_map[0].imshow(cv2.cvtColor(vis_haouz, cv2.COLOR_BGR2RGB))
    ax_map[0].set_title(f'Haouz z19 2x2 ({len(haouz_boxes)} trees @ conf>={rec_conf})')
    ax_map[0].axis('off')
    ax_map[1].imshow(cv2.cvtColor(vis_runway, cv2.COLOR_BGR2RGB))
    ax_map[1].set_title(f'Menara Runway z19 (FP={len(runway_boxes)} @ conf>={rec_conf})')
    ax_map[1].axis('off')
    fig_map.tight_layout()
    fig_map.savefig(OUTPUT / 'esri_map_check_v3.png', dpi=150)
    print('ESRI_MAP_CHECK', json.dumps(esri_check_report), flush=True)
except Exception as exc:
    print('ESRI_MAP_CHECK_WARNING', exc, flush=True)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for _, tag in completed_tags:
    with (OUTPUT / 'runs' / tag / 'results.csv').open(encoding='utf-8') as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in _csv.DictReader(f)]
    ep = [int(float(r['epoch'])) for r in rows]
    axes[0, 0].plot(ep, [float(r['train/box_loss']) for r in rows], '--', label=f'{tag} train')
    axes[0, 0].plot(ep, [float(r['val/box_loss']) for r in rows], '-', label=f'{tag} val')
    axes[0, 1].plot(ep, [float(r['metrics/mAP50(B)']) for r in rows], '-', label=f'{tag} mAP50')
    axes[0, 1].plot(ep, [float(r['metrics/mAP50-95(B)']) for r in rows], '--', label=f'{tag} mAP50-95')
    axes[1, 0].plot(ep, [float(r['metrics/precision(B)']) for r in rows], '-', label=f'{tag} Prec')
    axes[1, 0].plot(ep, [float(r['metrics/recall(B)']) for r in rows], '--', label=f'{tag} Rec')
    curve = results_summary[tag]['tile_eval']['threshold_curve']
    confs = sorted(curve, key=float)
    axes[1, 1].plot([float(c) for c in confs], [curve[c]['f1'] for c in confs], '-o', markersize=3, label=f'{tag} F1')
    axes[1, 1].plot([float(c) for c in confs], [curve[c]['precision'] for c in confs], ':', label=f'{tag} Prec')

axes[0, 0].set_title('Box Loss (Train vs Val)'); axes[0, 0].legend(fontsize=8); axes[0, 0].grid(alpha=0.3)
axes[0, 1].set_title('Validation mAP50 & mAP50-95'); axes[0, 1].legend(fontsize=8); axes[0, 1].grid(alpha=0.3)
axes[1, 0].set_title('Precision & Recall over Epochs'); axes[1, 0].legend(fontsize=8); axes[1, 0].grid(alpha=0.3)
axes[1, 1].set_title('F1 & Precision vs Confidence Threshold'); axes[1, 1].legend(fontsize=8); axes[1, 1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT / 'comparison_v3.png', dpi=150)

final_report = {
    'winner': winner_tag,
    'candidates': results_summary,
    'esri_map_check': esri_check_report,
    'policy': sat_v3.POLICY,
}
(OUTPUT / 'summary_v3.json').write_text(json.dumps(final_report, indent=2), encoding='utf-8')

archive = Path('/kaggle/working/olive_satellite_v3_results.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in OUTPUT.rglob('*'):
        if p.is_file() and p.suffix in {'.pt', '.csv', '.json', '.yaml', '.png', '.jpg', '.log'}:
            if p.suffix == '.pt' and p.name not in {'best.pt', 'last.pt'} and not p.name.endswith('_best.pt'):
                continue
            zf.write(p, p.relative_to(OUTPUT))
print('WINNER', winner_tag, '| CONF', results_summary[winner_tag]['tile_eval']['recommended_conf'],
      '| EXPORT', archive, round(archive.stat().st_size / 2**20, 1), 'MiB', flush=True)"""),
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
    out_path = HERE / "OliveSmart_satellite_v3_kaggle.ipynb"
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    print("Generated:", build_notebook())
