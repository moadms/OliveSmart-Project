"""Generate the private Kaggle notebook that trains the satellite-resolution olive detector."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODULES = (
    "olive_colab_pipeline.py",
    "olive_data_preparation.py",
    "olive_meknes_adaptation.py",
    "olive_satellite_sim.py",
)
TRAIN_PHOTOS = ("DJI_0383", "DJI_0384", "DJI_0388", "DJI_0389", "DJI_0390", "DJI_0391", "DJI_0392", "DJI_0393")

TRAIN_SCRIPT = r'''
import json, sys, time
from pathlib import Path
from ultralytics import YOLO

tag, data, device, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
run = out / "runs" / tag
last = run / "weights" / "last.pt"
begin = time.perf_counter()
if last.exists():
    YOLO(str(last)).train(resume=True, device=device)
else:
    YOLO("yolo11s.pt").train(
        data=data, epochs=70, imgsz=640, batch=16, patience=20, seed=0, deterministic=True,
        project=str(out / "runs"), name=tag, exist_ok=True, device=device, workers=2,
        optimizer="AdamW", lr0=0.001, lrf=0.01, weight_decay=0.0005, cos_lr=True, warmup_epochs=3,
        close_mosaic=10, mosaic=0.5, scale=0.3, degrees=0.0, translate=0.1, fliplr=0.5, flipud=0.5,
        hsv_h=0.02, hsv_s=0.6, hsv_v=0.45, max_det=1000, cache=False, plots=True, save=True,
        save_period=10)
best = run / "weights" / "best.pt"
model = YOLO(str(best))
if model.names != {0: "Olive_Tree"}:
    raise SystemExit(f"{tag}: unexpected classes {model.names}")
(run / "done.json").write_text(json.dumps({"seconds": time.perf_counter() - begin}), encoding="utf-8")
'''


def sources():
    return {name: (ROOT / "notebooks" / name).read_text(encoding="utf-8") for name in MODULES}


def generate():
    cells = []

    def add(kind, text):
        cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(True),
                "id": f"satellite-{len(cells):03d}"}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    def md(text):
        add("markdown", text)

    def code(text):
        add("code", text)

    md("""# OliveSmart — détecteur satellite d'oliviers (Kaggle GPU)

Notebook **privé**. Accélérateur **GPU** et **Internet** requis ; aucun repli CPU.

## Pourquoi un modèle séparé
Une couronne d'olivier mesure 2–8 m, soit seulement 5–30 px sur Esri World Imagery (z18 ≈ 0,5 m/px,
z19 ≈ 0,25–0,3 m/px). Les modèles drone (couronnes de 100+ px) ne transfèrent pas à cette échelle.

## Données (aucun pixel Esri n'est utilisé pour l'entraînement)
- **OTD** (Zenodo 13121962, CC BY 4.0, boîtes expertes « olive tree » drone) : train_original + valid
  pour l'entraînement, test comme validation *simulée* de suivi uniquement.
- **OliveTreeCrownsDb / Meknès v3** (Mendeley, CC BY 4.0) : seulement 8 photos dont l'emprise est
  entièrement dans la zone d'entraînement Esri (variante B). Les photos couvrant les zones de
  validation/test Esri ne sont jamais lues.
- Simulation satellite : réduction à une couronne native de 4–32 px, couleur/voile, teinte de
  couronne, flou optique, double rééchantillonnage, bruit, JPEG, puis agrandissement bicubique ×2–5
  (le même que celui appliqué par l'application avant inférence, GSD canonique 0,125 m/px).

## Protocole
Deux candidats YOLO11s (A : OTD seul ; B : OTD + Meknès zone d'entraînement), même graine, même
partie OTD. Le choix du candidat, du seuil et du facteur d'agrandissement est fait **hors Kaggle**
sur la zone de validation Esri réelle (étiquettes drone RTK transférées), puis le test Esri est lu
une seule fois. Les métriques affichées ici sont sur données **simulées** et ne mesurent pas la
performance satellite réelle. Aucun chiffre n'est prérempli.
""")
    code("""%pip install -q ultralytics==8.3.235
import torch, ultralytics
if not torch.cuda.is_available():
    raise RuntimeError('GPU requis : choisir un accélérateur GPU Kaggle. Aucun repli CPU.')
GPUS = torch.cuda.device_count()
print('CUDA_VERIFIED | GPUs', GPUS, '|', [torch.cuda.get_device_name(i) for i in range(GPUS)],
      '| torch', torch.__version__, '| ultralytics', ultralytics.__version__, flush=True)
""")
    manifest = json.loads((ROOT / "notebooks" / "meknes_source_manifest.json").read_text(encoding="utf-8"))
    code("MODULES = " + repr(sources()) + "\nPUBLIC_MANIFEST = " + repr(manifest)
         + "\nTRAIN_PHOTOS = " + repr(TRAIN_PHOTOS) + "\nTRAIN_SCRIPT = " + repr(TRAIN_SCRIPT) + """
import json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
ROOT = Path('/tmp/OliveSmartSatellite')
OUTPUT = Path('/kaggle/working/olive_satellite')
ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
if shutil.disk_usage(ROOT).free < 10 * 2**30:
    raise RuntimeError('Au moins 10 Gio libres sont nécessaires.')
helpers = ROOT / 'helpers'
(helpers / 'notebooks').mkdir(parents=True, exist_ok=True)
(helpers / 'notebooks' / '__init__.py').write_text('')
for name, source in MODULES.items():
    (helpers / 'notebooks' / name).write_text(source, encoding='utf-8')
sys.path.insert(0, str(helpers))
from notebooks import olive_data_preparation as prep
from notebooks import olive_meknes_adaptation as adaptation
from notebooks import olive_satellite_sim as sim
""")
    md("""## Sources vérifiées (SHA-256 / MD5)""")
    code("""bundles = list(Path('/kaggle/input').rglob('Meknes_1x1_public_v3.zip'))
if len(bundles) != 1:
    raise RuntimeError(f'Attendu exactement un bundle Meknès versionné, trouvé {len(bundles)}.')
meknes = adaptation.extract_public_sources(bundles[0], ROOT / 'Meknes_1x1', PUBLIC_MANIFEST)
photos = []
for name in TRAIN_PHOTOS:
    image, label = meknes / 'images' / f'{name}.JPG', meknes / 'labels' / f'{name}.txt'
    if not image.is_file() or not label.is_file():
        raise RuntimeError(f'Photo Meknès zone entraînement absente : {name}')
    photos.append((image, label))
otd = ROOT / 'OTD'
for archive in prep.download_otd_originals(ROOT / 'otd_cache'):
    prep.extract_source_archive(archive, otd / archive.stem)
otd_train = [otd / 'train_original', otd / 'valid']
otd_val = [otd / 'test']
print('SOURCES_VERIFIED | meknes photos', len(photos),
      '| OTD train/valid/test images', [len(sim.otd_items([d])) for d in otd_train + otd_val], flush=True)
""")
    md("""## Construire les jeux simulés A et B (partie OTD identique)""")
    code("""start = time.perf_counter()
datasets = {
    'sat_A_otd': sim.build_variant(ROOT / 'ds_A', otd_train, otd_val, [], seed=0),
    'sat_B_otd_meknes': sim.build_variant(ROOT / 'ds_B', otd_train, otd_val, photos, seed=0),
}
for tag, manifest in datasets.items():
    print('DATASET', tag, json.dumps({k: v for k, v in manifest.items() if k.startswith(('train', 'val'))}), flush=True)
(OUTPUT / 'datasets.json').write_text(json.dumps(datasets, indent=2), encoding='utf-8')
print('DATASETS_BUILT_SECONDS', round(time.perf_counter() - start), flush=True)

import cv2, numpy as np
panel = []
for img in sorted((ROOT / 'ds_B' / 'train' / 'images').glob('meknes_*'))[:3] + sorted((ROOT / 'ds_B' / 'train' / 'images').glob('otd_*'))[:3]:
    im = cv2.imread(str(img)); h, w = im.shape[:2]
    for line in (img.parent.parent / 'labels' / f'{img.stem}.txt').read_text().splitlines():
        _, cx, cy, bw, bh = map(float, line.split())
        cv2.rectangle(im, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)), (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), (0, 0, 255), 1)
    panel.append(cv2.resize(im, (400, 400)))
cv2.imwrite(str(OUTPUT / 'simulated_samples.jpg'), np.vstack([np.hstack(panel[:3]), np.hstack(panel[3:6])]))
""")
    md("""## Entraîner les deux candidats YOLO11s (en parallèle si 2 GPU)""")
    code("""script = ROOT / 'train_one.py'
script.write_text(TRAIN_SCRIPT, encoding='utf-8')
jobs = [('sat_A_otd', ROOT / 'ds_A' / 'data.yaml'), ('sat_B_otd_meknes', ROOT / 'ds_B' / 'data.yaml')]
def launch(tag, data, device):
    log = (OUTPUT / f'train_{tag}.log').open('w')
    return subprocess.Popen([sys.executable, str(script), tag, str(data), str(device), str(OUTPUT)],
                            stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
start = time.perf_counter()
if GPUS >= 2:
    procs = [(tag, launch(tag, data, i)) for i, (tag, data) in enumerate(jobs)]
else:
    procs = []
    for tag, data in jobs:
        p = launch(tag, data, 0); p.wait(); procs.append((tag, p))
while any(p.poll() is None for _, p in procs):
    time.sleep(300)
    for tag, _ in procs:
        csv = OUTPUT / 'runs' / tag / 'results.csv'
        if csv.exists():
            print('PROGRESS', tag, csv.read_text().splitlines()[-1][:160], flush=True)
for tag, p in procs:
    if p.returncode != 0:
        print((OUTPUT / f'train_{tag}.log').read_text()[-4000:])
        raise RuntimeError(f'{tag}: entraînement échoué ({p.returncode}).')
print('TRAINED_SECONDS', round(time.perf_counter() - start), flush=True)
""")
    md("""## Validation simulée (OTD test dégradé) et export

Ces chiffres mesurent seulement la cohérence sur données **simulées**. La performance satellite
réelle est mesurée ensuite sur les zones Esri validation/test.
""")
    code("""from ultralytics import YOLO
summary = {}
for tag, data in jobs:
    best = OUTPUT / 'runs' / tag / 'weights' / 'best.pt'
    metrics = YOLO(str(best)).val(data=str(data), imgsz=640, batch=16, conf=0.001, iou=0.6,
                                  max_det=1000, device=0, plots=False, verbose=False)
    summary[tag] = {
        'weights_sha256': sim.sha256(best),
        'simulated_val_map50': float(metrics.box.map50),
        'simulated_val_map50_95': float(metrics.box.map),
        'simulated_val_precision': float(metrics.box.mp),
        'simulated_val_recall': float(metrics.box.mr),
        'note': 'Simulated OTD-test satellite rendering; not a real satellite measurement.',
    }
    print('SIMULATED_VAL', tag, json.dumps(summary[tag]), flush=True)
(OUTPUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
archive = OUTPUT / 'olive_satellite_results.zip'
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zf:
    for path in OUTPUT.rglob('*'):
        if path.is_file() and path != archive and path.suffix in {'.pt', '.csv', '.json', '.yaml', '.png', '.jpg', '.log'}:
            if path.suffix == '.pt' and path.name not in {'best.pt', 'last.pt'}:
                continue
            zf.write(path, path.relative_to(OUTPUT))
print('EXPORTED', archive, round(archive.stat().st_size / 2**20, 1), 'MiB', flush=True)
""")
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    target = ROOT / "notebooks" / "OliveSmart_satellite_kaggle.ipynb"
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    print(generate())
