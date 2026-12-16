"""Generate the private Kaggle notebook for multi-resolution drone model v2."""
import json
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODULES = (
    "olive_colab_pipeline.py",
    "olive_data_preparation.py",
    "olive_experiments.py",
    "olive_meknes_adaptation.py",
    "olive_drone_v2.py",
)


def sources():
    return {name: (ROOT / "notebooks" / name).read_text(encoding="utf-8") for name in MODULES}


def generate():
    cells = []

    def add(kind, text):
        cell = {
            "cell_type": kind,
            "metadata": {},
            "source": text.splitlines(True),
            "id": f"drone-v2-{len(cells):03d}",
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    def md(text):
        add("markdown", text)

    def code(text):
        add("code", text)

    md("""# OliveSmart — détecteur drone v2 multi-résolution (Kaggle GPU)

Notebook **privé**, source et modèles exclusivement accessibles dans votre compte Kaggle. Choisir
**GPU T4** (ou autre GPU disponible) et **Internet activé**, puis « Save Version → Save & Run All ».
Aucune image/vidéo locale ni clé/API privée n'est téléversée. Seuls les jeux publics vérifiés et les
checkpoints Kaggle déjà produits sont lus. L'entraînement refuse tout repli CPU.

## Protocole et jeux de données
- Entraînement supervisé sur **OliveTreeCrownsDb v3 / Meknès**, labels olivier du publisher ;
  séparation spatiale v1 gelée **avant** le tuilage. 15 vues train, 3 vues validation, 28 exclues,
  une ferme/une mission. C'est une validation interne, pas un test indépendant.
- Le holdout externe est **SPADE OC2**, orthomosaïque drone grecque, CC BY 4.0, annotations
  LabelMe « plant » publiées comme oliviers. Ses TIFF ont 7 canaux uint16; l'audit vérifie cette
  forme et utilise les trois premiers canaux comme RGB (le publisher décrit RGB + multispectral
  4 bandes; les 4 canaux restants sont ignorés). Les tags n'énumèrent pas les longueurs d'onde:
  l'interprétation des canaux est consignée comme limite. Les tuiles non annotées/neutres ne sont **jamais**
  considérées comme négatives. Holdout d'un seul site/vol, sans scènes négatives vérifiées.
- OTD générique, fruits d'olivier, OAM-TCD non vérifié par espèce et jeux santé ne sont pas
  réétiquetés comme cimes d'oliviers. Les proxys santé RGB ne sont pas un diagnostic.
- Deux initialisations v1 (YOLO11n/s, checkpoints contrôlés par SHA) sont ajustées sur fenêtres
  natives de 960/1440/2160/3240 px redimensionnées en 640, avec augmentations de résolution,
  JPEG et flou compatibles avec frames vidéo basse résolution.
- Seuil choisi **sur la validation Meknès uniquement**. Le résultat SPADE est lu après gel des
  candidats/seuils : aucun réglage, sélection ou entraînement sur le holdout.
- Rapports : AP50, mAP50–95 (interpolation 101 points, pas protocole COCO complet), F1, MAE/biais
  de comptes par scène, latence GPU et faux positifs sur deux crops négatifs publisher (non indépendants).
  Les frames 480×320 sont simulées depuis les trois photos de validation ; ce n'est pas une vidéo terrain
  ni une évaluation MOT. Aucun chiffre n'est prérempli ou inventé.

Ce résultat reste expérimental, spécifique aux domaines et non déployé automatiquement dans l'application.
Conserver/télécharger toutes les sorties : le disque Kaggle est temporaire. Pas d'entraînement local.
""")
    code("""%pip install -q ultralytics==8.3.235 pillow==11.3.0 scipy matplotlib pandas tifffile==2026.12.12
import torch, torchvision, ultralytics
if not torch.cuda.is_available():
    raise RuntimeError('GPU requis : choisir un accélérateur GPU Kaggle. Aucun repli CPU.')
if not __import__('pathlib').Path('/kaggle/working').is_dir():
    raise RuntimeError('Exécuter ce notebook sur Kaggle.')
try:
    probe = torch.ones(8, device='cuda:0').sum().item()
    torchvision.ops.nms(torch.tensor([[0., 0., 10., 10.]]), torch.tensor([.9]), .5)
except RuntimeError as error:
    raise RuntimeError('GPU/NMS inutilisable : entraînement arrêté.') from error
print('CUDA_VERIFIED', probe, '| GPU', torch.cuda.get_device_name(0),
      '| torch', torch.__version__, '| ultralytics', ultralytics.__version__, flush=True)
""")
    code("""import hashlib, json, os, shutil, sys, time, zipfile
from pathlib import Path
import numpy as np

ROOT = Path('/tmp/OliveSmartDroneV2')
OUTPUT = Path('/kaggle/working/olive_drone_v2')
ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
if shutil.disk_usage(ROOT).free < 8 * 2**30:
    raise RuntimeError('Au moins 8 Gio libres sont nécessaires pour archives et tuiles.')
""")
    manifest = json.loads((ROOT / "notebooks" / "meknes_source_manifest.json").read_text(encoding="utf-8"))
    code("MODULES = " + repr(sources()) + "\nPUBLIC_MANIFEST = " + repr(manifest) + """
helpers = ROOT / 'helpers'
(helpers / 'notebooks').mkdir(parents=True, exist_ok=True)
(helpers / 'notebooks' / '__init__.py').write_text('')
for name, source in MODULES.items():
    (helpers / 'notebooks' / name).write_text(source, encoding='utf-8')
sys.path.insert(0, str(helpers))
from notebooks import olive_colab_pipeline as pipeline
from notebooks import olive_drone_v2 as v2
from notebooks import olive_experiments as metrics
from notebooks import olive_meknes_adaptation as adaptation
from ultralytics import YOLO
POLICY = v2.POLICY
""")
    md("""## Charger les sources vérifiées

Le kernel source précédent fournit l'archive publique Meknès et les modèles v1. Le téléchargement
direct Mendeley est utilisé seulement si le bundle public n'est pas présent. Les SHA des poids n/s
sont comparés au manifeste du notebook avant tout chargement.
""")
    code("""source_bundles = list(Path('/kaggle/input').rglob('Meknes_1x1_public_v3.zip'))
if len(source_bundles) != 1:
    raise RuntimeError(f'Attendu exactement un bundle Meknès versionné, trouvé {len(source_bundles)}.')
source = ROOT / 'Meknes_1x1'
adaptation.extract_public_sources(source_bundles[0], source, PUBLIC_MANIFEST)
split, negatives, split_report = adaptation.prepare_meknes(
    source, OUTPUT / 'audit', download=False, clip_boxes=True)
print('MEKNES_SPLIT', json.dumps(split_report['sizes']), flush=True)
print('MEKNES_OVERLAP_EXCLUSIONS', len(split_report['excluded_overlapping_images']),
      '| INDEPENDENT_TEST', None, flush=True)

v1_archives = list(Path('/kaggle/input').rglob('olive_meknes_adaptation_results.zip'))
if len(v1_archives) != 1:
    raise RuntimeError(f'Attendu exactement une sortie d entraînement v1, trouvé {len(v1_archives)}.')
def extract_v1(archive_path):
    out = {}
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if not info.filename.endswith('.pt') or info.file_size > 100 * 2**20:
                continue
            content = archive.read(info)
            digest = hashlib.sha256(content).hexdigest()
            for name, expected in v2.V1_CHECKPOINTS.items():
                if digest == expected:
                    target = ROOT / f'v1_{name}.pt'
                    target.write_bytes(content)
                    out[name] = target
    if set(out) != set(v2.V1_CHECKPOINTS):
        raise RuntimeError(f'Checkpoints v1 contrôlés incomplets : {sorted(out)}')
    return out
initial = extract_v1(v1_archives[0])
print('V1_CHECKPOINTS_VERIFIED', {k: pipeline.sha256(v) for k, v in initial.items()}, flush=True)

# Download the independent site after checking official Zenodo metadata and archive checksum.
spade_root = v2.download_spade_tiles(ROOT / 'SPADE_OC2')
spade_rows, spade_audit = v2.read_spade_rows(spade_root, ROOT / 'SPADE_RGB')
print('SPADE_EXTERNAL_HOLDOUT', json.dumps({
    **spade_audit, 'evaluated_tiles': len(spade_rows),
    'objects': sum(len(row['boxes']) for row in spade_rows),
    'independent_site_count': 1, 'used_for_training_or_selection': False,
}), flush=True)
""")
    md("""## Préparer des tuiles multi-résolution — splits inchangés

Les partitions Meknès sont lues avant la génération des fenêtres. Les vues de validation sont
uniquement évaluées. Les variantes dégradées sont des augmentations déterministes réservées à
l'entraînement (aucun mélange de fenêtres entre partitions).
""")
    code("""tiles = ROOT / 'tiles_v2'
tile_audit = v2.build_training_tiles(split, tiles, POLICY)
pipeline.write_json(OUTPUT / 'tile_audit.json', {
    'policy': POLICY, 'partition_sizes': split_report['sizes'], 'tiles': tile_audit})
print('MULTISCALE_TILES', json.dumps(tile_audit), flush=True)
frames = v2.frame_set(split['val'], POLICY)
resized = v2.resized_photo_set(split['val'], POLICY)
print('SIMULATED_VALIDATION_FRAMES', len(frames), '| objects', sum(len(f['boxes']) for f in frames),
      '| source photos', len(split['val']), '| real video', False, flush=True)
""")
    md("""## Entraîner deux candidats sur GPU

YOLO11n et YOLO11s partent des checkpoints Meknès v1 vérifiés, pas d'un modèle COCO générique.
Le dossier `last.pt` permet une reprise dans la session courante ; après la fin, exporter le ZIP
vers Kaggle Output pour conserver le meilleur checkpoint et les métriques.
""")
    code("""if not torch.cuda.is_available():
    raise RuntimeError('GPU perdu : entraînement annulé, pas de repli CPU.')
data_yaml = tiles / 'data.yaml'
def train(tag, checkpoint, batch):
    run = OUTPUT / 'runs' / tag
    run.mkdir(parents=True, exist_ok=True)
    request = {'tag': tag, 'initial_sha256': pipeline.sha256(checkpoint),
               'policy_sha256': adaptation.digest_json(POLICY), 'batch': batch}
    request_path = run / 'request.json'
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise RuntimeError(f"{tag}: paramètres différents d'une reprise précédente.")
    pipeline.write_json(request_path, request)
    done = run / 'done.json'
    best = run / 'weights' / 'best.pt'
    if done.exists():
        if not best.is_file() or pipeline.sha256(best) != json.loads(done.read_text())['sha256']:
            raise RuntimeError(f'{tag}: checkpoint final absent ou SHA incorrect.')
        return best
    last = run / 'weights' / 'last.pt'
    begin = time.perf_counter()
    if last.exists():
        YOLO(str(last)).train(resume=True, device=0)
    else:
        YOLO(str(checkpoint)).train(
            data=str(data_yaml), epochs=POLICY['epochs'], imgsz=POLICY['imgsz'], batch=batch,
            patience=POLICY['patience'], seed=POLICY['seed'], deterministic=True,
            project=str(OUTPUT / 'runs'), name=tag, exist_ok=True, device=0, workers=2,
            optimizer='AdamW', lr0=.001, lrf=.01, weight_decay=.0005, cos_lr=True,
            warmup_epochs=3, close_mosaic=10, mosaic=.35, scale=.35, degrees=180,
            fliplr=.5, flipud=.5, hsv_h=.015, hsv_s=.45, hsv_v=.25,
            cache=False, plots=False, save=True, save_period=10)
    if not best.is_file() or YOLO(str(best)).names != {0: 'Olive_Tree'}:
        raise RuntimeError(f'{tag}: checkpoint olivier attendu absent; aucun repli générique.')
    pipeline.write_json(done, {
        'sha256': pipeline.sha256(best), 'policy_sha256': adaptation.digest_json(POLICY),
        'wall_seconds': time.perf_counter() - begin, 'gpu': torch.cuda.get_device_name(0)})
    print('TRAINED', tag, '| sha256', pipeline.sha256(best), '| seconds',
          round(time.perf_counter() - begin), flush=True)
    return best

weights = {
    'v1_n_baseline': initial['n'],
    'v1_s_baseline': initial['s'],
    'v2_n_multires': train('v2_n_multires', initial['n'], 16),
    'v2_s_multires': train('v2_s_multires', initial['s'], 8),
}
""")
    md("""## Validation interne et choix gelé avant l'évaluation externe

Chaque candidat reçoit des seuils choisis séparément pour les photos tuilées et frames simulées,
uniquement sur les 3 vues de validation Meknès. Les prédictions incluent tous les scores au-dessus
du plancher ; les seuils ne sont pas réglés sur SPADE.
""")
    code("""results, predictions = [], {}
for tag, checkpoint in weights.items():
    model = YOLO(str(checkpoint))
    result, preds = v2.evaluate_candidate(model, tag, split['val'], frames, resized, negatives,
                                         POLICY, device=0, expected_class='Olive_Tree')
    result['weights_sha256'] = pipeline.sha256(checkpoint)
    results.append(result)
    predictions[tag] = preds
    pipeline.write_json(OUTPUT / 'results' / f'{tag}_validation.json', result)
    print('INTERNAL_VALIDATION', tag, json.dumps({
        'selection_score': result['selection_score'], 'photo': result['photo'],
        'photo_resized': result['photo_resized'], 'frames': result['frames']['pooled'],
        'frame_by_scale': result['frames']['per_factor'],
    }), flush=True)
    del model
    torch.cuda.empty_cache()

selected = v2.select_candidate(results)
selected_tag = selected['tag']
print('SELECTED_ON_INTERNAL_VALIDATION_ONLY', selected_tag,
      '| score', selected['selection_score'], flush=True)
""")
    md("""## Holdout externe SPADE — résultats descriptifs, jamais de réglage

L'évaluation externe est exécutée seulement après gel du candidat et des seuils internes.
Les 19 tuiles annotées potentielles proviennent d'une unique ferme/orthomosaïque : le nombre
de tuiles ne doit pas être présenté comme un nombre de sites indépendants. Les tuiles sans
annotation sont exclues, pas traitées comme de vrais négatifs.
""")
    code("""external = {}
for tag, checkpoint in weights.items():
    result = next(r for r in results if r['tag'] == tag)
    model = YOLO(str(checkpoint))
    external[tag] = {}
    for mode_name, photo in result['photo'].items():
        window = photo['window']
        preds = v2.predict_tiled(model, spade_rows, window, POLICY, device=0)
        threshold = photo['validation']['confidence']
        report = v2._summary(metrics.evaluate_scenes(spade_rows, preds, threshold))
        external[tag][mode_name] = {
            'threshold_frozen_on_meknes_validation': threshold, 'metrics': report,
            'latency_ms_median_gpu': float(np.median([p['latency_ms'] for p in preds.values()])),
            'independent_site_count': 1, 'independent_flight_count': 1,
            'tiles': len(spade_rows), 'objects': sum(len(r['boxes']) for r in spade_rows),
            'verified_negative_scenes': 0, 'used_for_model_selection': False,
            'predictions': preds,
        }
    pipeline.write_json(OUTPUT / 'external' / f'{tag}_spade.json', external[tag])
    print('EXTERNAL_SPADE_HOLDOUT', tag, json.dumps({
        name: {k: v for k, v in value.items() if k != 'predictions'}
        for name, value in external[tag].items()
    }), flush=True)
    del model
    torch.cuda.empty_cache()
""")
    md("""## Rapport et export du candidat interne

Le modèle exporté est sélectionné sur la validation interne, pas sur SPADE. L'évaluation SPADE
sert uniquement à révéler le transfert entre fermes/capteurs. Une mauvaise performance externe
ne sera pas masquée par un changement post hoc du seuil.
""")
    code("""from PIL import Image, ImageDraw
import pandas as pd

selected = next(r for r in results if r['tag'] == selected_tag)
selected_weights = weights[selected_tag]
selected_policy = v2.inference_policy(selected, POLICY)
report = {
    'status': 'EXPERIMENTAL_NOT_DEPLOYED', 'deployed_to_application': False,
    'selected_by': 'Meknes spatial validation only', 'selected_tag': selected_tag,
    'selected_weights_sha256': pipeline.sha256(selected_weights),
    'selection_score': selected['selection_score'], 'inference_policy': selected_policy,
    'policy': POLICY, 'meknes_split': split_report, 'spade_audit': spade_audit,
    'external_spade': {tag: {
        key: {k: v for k, v in value.items() if k != 'predictions'}
        for key, value in modes.items()} for tag, modes in external.items()},
    'candidates': [{k: v for k, v in item.items() if k not in ('photo_per_image',)}
                   for item in results],
    'environment': {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                    'ultralytics': ultralytics.__version__},
    'limitations': [
        'Meknes internal validation: three views from one farm and one flight; not an independent test.',
        'SPADE external holdout: one site/orthomosaic/flight; annotated positive tiles only.',
        'Unannotated SPADE tiles are not verified negatives; external FP rate is unavailable.',
        'Video frames are simulated from validation photos; no real-video or MOT metric.',
        'No health diagnosis or satellite performance; RGB health proxies are not field labels.',
        'No automatic integration/deployment; review metrics and predictions before changing production.',
    ],
}
OUTPUT.mkdir(parents=True, exist_ok=True)
(OUTPUT / 'external').mkdir(exist_ok=True)
pipeline.write_json(OUTPUT / 'model_card.json', report)
shutil.copy2(selected_weights, OUTPUT / 'best.pt')
comparison = []
for item in results:
    row = {'model': item['tag'], 'selection_score': item['selection_score'],
           'photo_strategy': item['photo_strategy'],
           'frame_F1': item['frames']['pooled']['F1'],
           'frame_MAE': item['frames']['pooled']['count_MAE']}
    row.update({f\"photo_{name}_F1\": value['validation']['F1']
                for name, value in item['photo'].items()})
    row.update({f\"spade_{name}_AP50\": value['metrics']['AP50']
                for name, value in external[item['tag']].items()})
    comparison.append(row)
pd.DataFrame(comparison).to_csv(OUTPUT / 'comparison.csv', index=False)
pipeline.write_json(OUTPUT / 'policy.json', selected_policy)
archive_path = shutil.make_archive('/kaggle/working/olive_drone_v2_results', 'zip', OUTPUT)
print('SELECTED_INTERNAL_CANDIDATE', selected_tag, '| sha256', pipeline.sha256(OUTPUT / 'best.pt'), flush=True)
print('MODEL_DEPLOYED', False, '| EXTERNAL_TEST_USED_FOR_SELECTION', False, flush=True)
print('EXPORT', archive_path, flush=True)
""")

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target = ROOT / "notebooks" / "OliveSmart_drone_v2_kaggle.ipynb"
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return target


def stage_kaggle(destination, notebook_path=None):
    """Create a private Kaggle upload folder; only notebook code and metadata are staged."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    notebook_path = Path(notebook_path or ROOT / "notebooks" / "OliveSmart_drone_v2_kaggle.ipynb")
    filename = notebook_path.name
    shutil.copy2(notebook_path, destination / filename)
    metadata = {
        "id": "moadmoussaoui/olivesmart-drone-v2-gpu",
        "title": "OliveSmart Drone V2 GPU",
        "code_file": filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [
            "moadmoussaoui/olivesmart-meknes-source-check",
            "moadmoussaoui/olivesmart-meknes-adaptation-gpu",
        ],
    }
    (destination / "kernel-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destination


if __name__ == "__main__":
    notebook = generate()
    print(notebook)
    stage = os.environ.get("OLIVESMART_KAGGLE_STAGE")
    if stage:
        print(stage_kaggle(stage, notebook))
