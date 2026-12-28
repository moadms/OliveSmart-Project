"""Generate self-contained Kaggle GPU notebook notebooks/OliveSmart_satellite_v2_kaggle.ipynb."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

TRAIN_PHOTOS = ("DJI_0383", "DJI_0384", "DJI_0388", "DJI_0389", "DJI_0390", "DJI_0391", "DJI_0392", "DJI_0393")

MODULES = (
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultralytics import YOLO
from notebooks.olive_satellite_v2 import POLICY

arch, tag, data_yaml, device, out_dir = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), Path(sys.argv[5])
)
run_dir = out_dir / "runs" / tag
last_pt = run_dir / "weights" / "last.pt"
t0 = time.perf_counter()
if last_pt.exists():
    YOLO(str(last_pt)).train(resume=True, device=device)
else:
    YOLO(f"{arch}.pt").train(
        data=data_yaml,
        epochs=POLICY["epochs"],
        patience=POLICY["patience"],
        batch=POLICY["batch_by_arch"][arch],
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
        lr0=POLICY["lr0"],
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
        hsv_s=0.65,
        hsv_v=0.45,
        max_det=POLICY["max_det"],
        cache=False,
        amp=True,
        plots=True,
        save=True,
        save_period=-1,
    )
best_pt = run_dir / "weights" / "best.pt"
model = YOLO(str(best_pt))
if list(model.names.values()) != ["Olive_Tree"]:
    raise SystemExit(f"{tag}: unexpected classes {model.names}")
(run_dir / "done.json").write_text(json.dumps({"seconds": round(time.perf_counter() - t0, 1)}), encoding="utf-8")
'''


def _code_cell(cell_id: str, text: str) -> dict:
    lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
    return {"cell_type": "code", "execution_count": None, "id": cell_id, "metadata": {}, "outputs": [], "source": lines}


def _md_cell(cell_id: str, text: str) -> dict:
    lines = [line + "\n" for line in text.rstrip("\n").split("\n")]
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": lines}


def build_notebook() -> Path:
    modules_dict = {name: (NB_DIR / name).read_text(encoding="utf-8") for name in MODULES}
    modules_dict["__init__.py"] = '"""OliveSmart notebook helper package."""\n'
    manifest_text = (NB_DIR / "meknes_source_manifest.json").read_text(encoding="utf-8")

    cells = [
        _md_cell("sat-v2-000", """# OliveSmart — Modèle Satellite v2 Multi-Sources (Kaggle GPU)

Entraînement **dédié uniquement au domaine satellite** (les modèles drone restent séparés et inchangés).
Toutes les données sont téléchargées **par lien directement sur Kaggle** (`0 Mo` sur le disque local) :

1. **OTD (`Zenodo 13121962`, CC BY 4.0)** : 1 925 scènes olivier dégradées en résolution satellite (z18 ~0,50 m/px & z19 ~0,25 m/px).
2. **OliveTreeCrownsDb v3 Meknès (`Mendeley xym8rd2srf/3`, CC BY 4.0)** : 8 photos de la zone d'entraînement (disjointe des zones val/test Esri) + 2 crops négatifs sans arbres.
3. **SPADE OC2 (`Zenodo 21510492`, CC BY 4.0)** : 21 tuiles d'orthomosaïque d'oliviers matures irrigués, découpées au cœur annoté (`tight_annotated_crop`) puis dégradées au domaine satellite.
4. **Négatifs durs OAM-TCD (`HuggingFace restor/tcd`, CC BY 4.0)** : tuiles strictement sans arbres (`coco_annotations == []` et masque nul : toits, routes asphaltées, sols nus) pour supprimer les hallucinations hors verger sans introduire d'espèces non-olivier.
5. **Négatifs réels Esri World Imagery (piste bitumée Menara vérifiée)** : tuiles z18/z19 sans arbres pour apprendre la texture et compression Esri exacte des surfaces non arborées.

Comparaison **YOLO11s** vs **YOLO11m** avec early stopping (`patience=20`), cosinus LR, `close_mosaic=15`, audit automatique anti-surapprentissage / sous-apprentissage et mesure des faux positifs sur tuiles vides."""),

        _code_cell("sat-v2-001", """%pip install -q ultralytics==8.3.235 tifffile
import torch, ultralytics, pyarrow.parquet
if not torch.cuda.is_available():
    raise RuntimeError('Accélérateur GPU Kaggle requis (T4 / P100 / T4x2). Aucun repli CPU.')
GPUS = torch.cuda.device_count()
print('CUDA_VERIFIED | GPUs', GPUS, '|', [torch.cuda.get_device_name(i) for i in range(GPUS)],
      '| torch', torch.__version__, '| ultralytics', ultralytics.__version__, flush=True)"""),

        _code_cell("sat-v2-002", f"""import json, os, shutil, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

ROOT = Path('/tmp/OliveSmartSatelliteV2')
OUTPUT = Path('/kaggle/working/olive_satellite_v2')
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
print('SAT_V2_POLICY', json.dumps(sat_v2.POLICY), flush=True)"""),

        _code_cell("sat-v2-003", """# 1) OTD (Zenodo 13121962, CC BY 4.0)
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

# 3) SPADE OC2 (Zenodo 21510492, CC BY 4.0) — download, read RGB tiles, then delete zip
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

# 4) OAM-TCD empty hard negatives (HuggingFace restor/tcd test + train-00000 parquets; stream rows with 0 trees)
import pyarrow.parquet as pq
oam_empty_records = []
oam_cache = ROOT / 'oam_parquet'
oam_cache.mkdir(parents=True, exist_ok=True)
parquet_urls = [
    ('test-00000.parquet', 'https://huggingface.co/datasets/restor/tcd/resolve/main/data/test-00000-of-00001.parquet'),
    ('train-00000.parquet', 'https://huggingface.co/datasets/restor/tcd/resolve/main/data/train-00000-of-00007.parquet'),
    ('train-00001.parquet', 'https://huggingface.co/datasets/restor/tcd/resolve/main/data/train-00001-of-00007.parquet'),
]
for fname, purl in parquet_urls:
    if len(oam_empty_records) >= 150:
        break
    pfile = oam_cache / fname
    try:
        req = urllib.request.Request(purl, headers={'User-Agent': 'OliveSmart-SatV2/1.0'})
        with urllib.request.urlopen(req, timeout=180) as resp, pfile.open('wb') as out:
            shutil.copyfileobj(resp, out, 1024 * 1024)
        pf = pq.ParquetFile(pfile)
        for batch in pf.iter_batches(batch_size=32, columns=['image', 'annotation', 'coco_annotations', 'oam_id', 'image_id', 'license']):
            for row in batch.to_pylist():
                if sat_v2.is_verified_empty_oam_record(row):
                    oam_empty_records.append(row)
                    if len(oam_empty_records) >= 150:
                        break
            if len(oam_empty_records) >= 150:
                break
        print('OAM_PARQUET', fname, '-> empty_records_cumul:', len(oam_empty_records), flush=True)
    except Exception as exc:
        print('OAM_PARQUET_WARNING', fname, exc, flush=True)
    finally:
        pfile.unlink(missing_ok=True)
shutil.rmtree(oam_cache, ignore_errors=True)
print('ALL_SOURCES_READY', {'otd_train': len(sim.otd_items(otd_train)), 'meknes': len(meknes_photos), 'spade': len(spade_rows), 'oam_empty': len(oam_empty_records)}, flush=True)"""),

        _code_cell("sat-v2-004", """dataset_dir = ROOT / 'ds_sat_v2'
t0 = time.perf_counter()
manifest = sat_v2.build_merged_satellite_v2_dataset(
    dataset_dir,
    otd_train,
    otd_val,
    meknes_photos=meknes_photos,
    meknes_negatives=meknes_negs,
    spade_rows=spade_rows,
    oam_records=oam_empty_records,
    esri_fetcher=sat_v2.fetch_esri_tile_bgr,
    seed=sat_v2.POLICY['seed'],
    oam_max_tiles=sat_v2.POLICY['oam_max_tiles'],
)
# Cleanup raw decoded sources once YOLO tiles are serialized
for d in (otd_dir, meknes_dir, ROOT / 'SPADE_RGB', spade_dir):
    shutil.rmtree(d, ignore_errors=True)
oam_empty_records.clear()
print('MERGED_DATASET_SECONDS', round(time.perf_counter() - t0, 1), flush=True)
print(json.dumps({k: v for k, v in manifest.items() if k != 'policy'}, indent=2), flush=True)
(OUTPUT / 'manifest_v2.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')"""),

        _code_cell("sat-v2-005", """worker_path = ROOT / 'train_sat_v2_worker.py'
worker_path.write_text(TRAIN_WORKER, encoding='utf-8')
# Pre-cache weights sequentially to avoid concurrent download races across parallel workers
from ultralytics import YOLO as _PreYOLO
for _w in ['yolo11n.pt', *[f'{a}.pt' for a in sat_v2.POLICY['architectures']]]:
    _PreYOLO(_w)
jobs = [(arch, f'sat_v2_{arch}', str(dataset_dir / 'data.yaml')) for arch in sat_v2.POLICY['architectures']]

def launch(arch, tag, data_yaml, device):
    work_dir = ROOT / f'work_{tag}'
    work_dir.mkdir(parents=True, exist_ok=True)
    log_f = (OUTPUT / f'train_{tag}.log').open('w')
    env = {**os.environ, 'PYTHONPATH': str(ROOT)}
    return subprocess.Popen(
        [sys.executable, str(worker_path), arch, tag, data_yaml, str(device), str(OUTPUT)],
        stdout=log_f, stderr=subprocess.STDOUT, cwd=work_dir, env=env,
    )

t0 = time.perf_counter()
if GPUS >= 2:
    procs = [(job[1], launch(*job, i)) for i, job in enumerate(jobs)]
else:
    procs = []
    for job in jobs:
        p = launch(*job, 0)
        p.wait()
        procs.append((job[1], p))

while any(p.poll() is None for _, p in procs):
    time.sleep(180)
    for tag, _ in procs:
        csv_p = OUTPUT / 'runs' / tag / 'results.csv'
        if csv_p.exists():
            lines = csv_p.read_text(encoding='utf-8').splitlines()
            if len(lines) > 1:
                print('PROGRESS', tag, lines[-1][:160], flush=True)

for tag, p in procs:
    if p.returncode != 0:
        print((OUTPUT / f'train_{tag}.log').read_text(encoding='utf-8', errors='ignore')[-4000:])
        raise RuntimeError(f'{tag} failed with code {p.returncode}')
print('TRAIN_COMPLETED_SECONDS', round(time.perf_counter() - t0, 1), flush=True)"""),

        _code_cell("sat-v2-006", """from ultralytics import YOLO
import csv as _csv
import numpy as np
import matplotlib.pyplot as plt

val_imgs = sorted((dataset_dir / 'val' / 'images').glob('*.jpg'))
gt_by_stem = sat_v2.read_yolo_val_ground_truth(dataset_dir / 'val')

results_summary = {}
for arch in sat_v2.POLICY['architectures']:
    tag = f'sat_v2_{arch}'
    run_dir = OUTPUT / 'runs' / tag
    best_pt = run_dir / 'weights' / 'best.pt'
    done_meta = json.loads((run_dir / 'done.json').read_text(encoding='utf-8')) if (run_dir / 'done.json').exists() else {}
    curve_audit = sat_v2.audit_training_curve(run_dir / 'results.csv')
    model = YOLO(str(best_pt))

    val_640 = model.val(data=str(dataset_dir / 'data.yaml'), imgsz=640, batch=16, conf=0.001, iou=0.5, max_det=1000, device=0, plots=False, verbose=False)
    val_768 = model.val(data=str(dataset_dir / 'data.yaml'), imgsz=768, batch=12, conf=0.001, iou=0.5, max_det=1000, device=0, plots=False, verbose=False)

    raw_preds = {}
    t_pred0 = time.perf_counter()
    for p in val_imgs:
        res = model.predict(str(p), imgsz=640, conf=0.01, iou=0.5, max_det=1000, device=0, verbose=False)[0]
        if res.boxes is not None and len(res.boxes):
            arr = np.column_stack([res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()])
            raw_preds[p.stem] = arr.tolist()
        else:
            raw_preds[p.stem] = []
    latency_ms = round((time.perf_counter() - t_pred0) * 1000.0 / max(1, len(val_imgs)), 2)
    tile_eval = sat_v2.evaluate_tile_predictions(gt_by_stem, raw_preds, sat_v2.POLICY['conf_sweep'], iou_match=0.50)

    results_summary[tag] = {
        'architecture': arch,
        'train_seconds': done_meta.get('seconds'),
        'inference_ms_per_tile': latency_ms,
        'weights_sha256': sim.sha256(best_pt),
        'curve_audit': curve_audit,
        'val_640': {
            'map50': round(float(val_640.box.map50), 4),
            'map50_95': round(float(val_640.box.map), 4),
            'precision': round(float(val_640.box.mp), 4),
            'recall': round(float(val_640.box.mr), 4),
        },
        'val_768': {
            'map50': round(float(val_768.box.map50), 4),
            'map50_95': round(float(val_768.box.map), 4),
            'precision': round(float(val_768.box.mp), 4),
            'recall': round(float(val_768.box.mr), 4),
        },
        'tile_eval': tile_eval,
    }
    print('EVAL_V2', tag, json.dumps({
        'curve': curve_audit,
        'val_640': results_summary[tag]['val_640'],
        'val_768': results_summary[tag]['val_768'],
        'best_tile': tile_eval['best_threshold_metrics'],
        'per_domain': {d: {'f1': v['f1'], 'mae': v['count_mae'], 'fp_tile': v['empty_fp_per_tile']}
                       for d, v in tile_eval['per_domain_at_recommended'].items()},
    }), flush=True)

winner_tag = sat_v2.select_winning_candidate(results_summary)
shutil.copy2(OUTPUT / 'runs' / winner_tag / 'weights' / 'best.pt', OUTPUT / 'best.pt')

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for tag in results_summary:
    with (OUTPUT / 'runs' / tag / 'results.csv').open(encoding='utf-8') as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in _csv.DictReader(f)]
    ep = [int(float(r['epoch'])) for r in rows]
    axes[0, 0].plot(ep, [float(r['train/box_loss']) for r in rows], '--', label=f'{tag} train')
    axes[0, 0].plot(ep, [float(r['val/box_loss']) for r in rows], '-', label=f'{tag} val')
    axes[0, 1].plot(ep, [float(r['train/cls_loss']) for r in rows], '--', label=f'{tag} train')
    axes[0, 1].plot(ep, [float(r['val/cls_loss']) for r in rows], '-', label=f'{tag} val')
    axes[1, 0].plot(ep, [float(r['metrics/mAP50(B)']) for r in rows], '-', label=f'{tag} mAP50')
    axes[1, 0].plot(ep, [float(r['metrics/mAP50-95(B)']) for r in rows], '--', label=f'{tag} mAP50-95')
    curve = results_summary[tag]['tile_eval']['threshold_curve']
    confs = sorted(curve, key=float)
    axes[1, 1].plot([float(c) for c in confs], [curve[c]['f1'] for c in confs], '-o', markersize=3, label=f'{tag} F1')
    axes[1, 1].plot([float(c) for c in confs], [curve[c]['precision'] for c in confs], ':', label=f'{tag} Prec')

axes[0, 0].set_title('Box Loss (Train vs Val)'); axes[0, 0].legend(fontsize=8); axes[0, 0].grid(alpha=0.3)
axes[0, 1].set_title('Classification Loss (Train vs Val)'); axes[0, 1].legend(fontsize=8); axes[0, 1].grid(alpha=0.3)
axes[1, 0].set_title('Validation mAP50 & mAP50-95'); axes[1, 0].legend(fontsize=8); axes[1, 0].grid(alpha=0.3)
axes[1, 1].set_title('F1 & Precision vs Confidence Threshold'); axes[1, 1].legend(fontsize=8); axes[1, 1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT / 'comparison_v2.png', dpi=150)

final_report = {'winner': winner_tag, 'candidates': results_summary, 'policy': sat_v2.POLICY}
(OUTPUT / 'summary_v2.json').write_text(json.dumps(final_report, indent=2), encoding='utf-8')

archive = Path('/kaggle/working/olive_satellite_v2_results.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in OUTPUT.rglob('*'):
        if p.is_file() and p.suffix in {'.pt', '.csv', '.json', '.yaml', '.png', '.jpg', '.log'}:
            if p.suffix == '.pt' and p.name not in {'best.pt', 'last.pt'}:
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
    out_path = NB_DIR / "OliveSmart_satellite_v2_kaggle.ipynb"
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    print("Generated:", build_notebook())
