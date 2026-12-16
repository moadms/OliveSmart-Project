"""Generate the self-contained Kaggle notebook from the tested adaptation helpers."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def module_sources():
    return {name: (ROOT / "notebooks" / name).read_text(encoding="utf-8") for name in (
        "olive_colab_pipeline.py", "olive_data_preparation.py", "olive_experiments.py",
        "olive_meknes_adaptation.py",
    )}


def source_manifest():
    from notebooks.olive_meknes_adaptation import MANIFEST_SHA256, digest_json
    value = json.loads((ROOT / "notebooks" / "meknes_source_manifest.json").read_text(encoding="utf-8"))
    if digest_json(value) != MANIFEST_SHA256:
        raise ValueError("The frozen public manifest changed")
    return value


def generate_source_job(destination):
    """Public URLs/hashes and code only; all image downloads happen inside Kaggle."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    script = """import json, shutil, sys
from pathlib import Path
root = Path('/tmp/OliveSmartMeknesSource')
helpers = root / 'helpers'
(helpers / 'notebooks').mkdir(parents=True, exist_ok=True)
(helpers / 'notebooks' / '__init__.py').write_text('')
"""
    script += "MODULES = " + repr(module_sources()) + "\n"
    script += "MANIFEST = " + repr(source_manifest()) + "\n"
    script += """for name, source in MODULES.items():
    (helpers / 'notebooks' / name).write_text(source, encoding='utf-8')
sys.path.insert(0, str(helpers))
from notebooks import olive_meknes_adaptation as adaptation
from notebooks import olive_colab_pipeline as pipeline
source = adaptation.download_public_archive(root / 'Meknes_1x1', MANIFEST)
split, negatives, report = adaptation.prepare_meknes(
    source, Path('/kaggle/working/source_audit'), download=False, clip_boxes=True)
archive = shutil.make_archive('/kaggle/working/Meknes_1x1_public_v3', 'zip', source)
pipeline.write_json('/kaggle/working/source_check.json', {
    'public_sources_only': True, 'local_data_uploaded': False, 'training_started': False,
    'source_manifest_sha256': adaptation.MANIFEST_SHA256,
    'bundle_sha256': pipeline.sha256(archive),
    'sizes': report['sizes'], 'publisher_negative_crops': len(negatives),
})
print('PUBLIC_SOURCE_BUNDLE_VERIFIED', archive, flush=True)
print('SPATIAL_SIZES', json.dumps(report['sizes']), flush=True)
print('TRAINING_STARTED', False, flush=True)
"""
    path = destination / "source_check.py"
    path.write_text(script, encoding="utf-8")
    return path


def generate():
    cells = []

    def cell(kind, text):
        value = {"cell_type": kind, "metadata": {}, "source": text.splitlines(True),
                 "id": f"meknes-{len(cells):03d}"}
        if kind == "code":
            value.update(execution_count=None, outputs=[])
        cells.append(value)

    def md(text):
        cell("markdown", text)

    def code(text):
        cell("code", text)

    md("""# OliveSmart — adaptation drone à Meknès (Kaggle GPU)
**Expérience exploratoire, pas validation indépendante ni déploiement automatique.**
Settings → Accelerator **GPU T4 x2**, Internet **On** ; Save Version → Save & Run All.
Le calcul utilise GPU 0. Aucun entraînement sur CPU, aucun transfert automatique de fichiers locaux.

Source : [OliveTreeCrownsDb v3](https://data.mendeley.com/datasets/xym8rd2srf/3),
Hnida et al., DOI **10.17632/xym8rd2srf.3**, **CC BY 4.0**.
46 originaux, une ferme, une mission. Les 106 boîtes qui dépassent les bords sont
intersectées avec l'image, comptées dans l'audit et jamais supprimées silencieusement.

Protocole fixé avant entraînement :
- Même groupe de provenance pour les 46 photos ; sélection spatiale **avant** tuilage.
  Trois caméras proches de la caméra la plus à l'ouest forment la validation.
  Les empreintes estimées qui la touchent sont exclues de l'entraînement.
- Caméra nadir calibrée ; hauteur conservatrice calculée avec le minimum du terrain
  numérique et 10 m supplémentaires ; marge de 10 m sur chaque bord.
  Les références verticales ne sont **pas** contrôlées par un relevé indépendant.
- Le jeu publié donne 15 originaux d'entraînement, 3 de validation, 28 exclus.
  Les vues d'une même partition répètent des couronnes : les comptes sont **par image**.
- Deux négatifs éditeur 3×3 héritent de leurs parents de validation ; pixels et absence
  d'intersection avec les annotations sont contrôlés. Ce ne sont pas des scènes indépendantes.
- **Pas de test indépendant ni d'intervalle de confiance artificiel sur ces trois vues.**
  La santé, le satellite, le suivi vidéo et la spécificité face aux autres espèces restent non évalués.

Le notebook compare le checkpoint générique `n640_flight` à deux stratégies :
YOLO11n ajusté depuis ce checkpoint et YOLO11s ajusté depuis COCO, uniquement avec les
annotations olivier de Meknès. Les images OTD ne sont pas réétiquetées en oliviers.
Image entière versus tuiles natives 960 px ; fusion NMS dans les coordonnées originales.
Ces stratégies diffèrent aussi par leur initialisation : ce n'est pas une ablation isolant l'architecture.
""")
    code("""%pip install -q ultralytics==8.3.235 pillow==11.3.0 scipy matplotlib pandas
import torch, torchvision, ultralytics
if not torch.cuda.is_available():
    raise RuntimeError('GPU REQUIS : choisir GPU T4 x2 dans Kaggle. Aucun repli CPU.')
try:
    probe = (torch.ones(8, device='cuda:0') * 2).sum().item()
    torchvision.ops.nms(torch.tensor([[0., 0., 10., 10.]]), torch.tensor([.9]), .5)
except RuntimeError as error:
    raise RuntimeError('GPU ou NMS inutilisable avec cette installation ; entraînement arrêté.') from error
print('CUDA_VERIFIED', probe, '| GPU', torch.cuda.get_device_name(0),
      '| torch', torch.__version__, '| ultralytics', ultralytics.__version__, flush=True)
""")
    code("""import hashlib, json, os, shutil, sys, time
from pathlib import Path
import numpy as np

if not Path('/kaggle/working').is_dir():
    raise RuntimeError('Ce notebook doit être exécuté dans Kaggle, pas sur le PC local.')
ROOT = Path('/tmp/OliveSmartMeknes')
OUTPUT = Path('/kaggle/working/olive_meknes_adaptation')
ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
if shutil.disk_usage(ROOT).free < 5 * 2**30:
    raise RuntimeError('Au moins 5 Gio libres sont nécessaires pour les originaux et les tuiles.')

# Optional mounted public-source dataset, never a request to upload private local images.
SOURCE_DATA = None
# Optional previous output folder containing runs/, after interruption.
RESUME_SOURCE = None
""")
    code("MODULES = " + repr(module_sources()) + "\nPUBLIC_MANIFEST = " + repr(source_manifest()) + """
helpers = ROOT / 'helpers'
(helpers / 'notebooks').mkdir(parents=True, exist_ok=True)
(helpers / 'notebooks' / '__init__.py').write_text('')
for name, source in MODULES.items():
    (helpers / 'notebooks' / name).write_text(source, encoding='utf-8')
sys.path.insert(0, str(helpers))
from notebooks import olive_meknes_adaptation as adaptation
from notebooks import olive_colab_pipeline as pipeline
from notebooks import olive_experiments as metrics
from ultralytics import YOLO
POLICY = adaptation.POLICY
""")
    md("""## Sources, audit et séparation spatiale
La préparation CPU `olivesmart-meknes-source-check` télécharge l'archive officielle « Download All »
depuis Kaggle (les téléchargements individuels y renvoient 403), puis n'extrait que les fichiers
aux tailles/SHA-256 vérifiés. Ajouter sa sortie **Meknes_1x1_public_v3.zip** en Input.
Sans cette sortie, le notebook télécharge directement l'archive officielle (~1,96 Go).
En cas d'erreur, il s'arrête explicitement ; aucun fichier n'est transféré depuis votre PC.
Une copie publique approuvée peut aussi être ajoutée comme Input puis désignée dans `SOURCE_DATA`
(dossier contenant `source_manifest.json`, `images`, `labels`, `geo` et `negatives`).
Elle doit correspondre exactement aux empreintes publiées ; aucun autre fichier n'est utilisé.

Ajouter également en Input la sortie du notebook
`moadmoussaoui/olivesmart-experiments-gpu` : le ZIP et le hash du checkpoint sont contrôlés.
""")
    code("""source = Path(SOURCE_DATA) if SOURCE_DATA is not None else ROOT / 'Meknes_1x1'
if SOURCE_DATA is None:
    bundles = list(Path('/kaggle/input').rglob('Meknes_1x1_public_v3.zip'))
    if len(bundles) > 1:
        raise RuntimeError('Plusieurs bundles publics trouvés ; préciser une seule source.')
    if bundles:
        adaptation.extract_public_sources(bundles[0], source, PUBLIC_MANIFEST)
    else:
        adaptation.download_public_archive(source, PUBLIC_MANIFEST)
split, negatives, split_report = adaptation.prepare_meknes(
    source, OUTPUT, download=False, clip_boxes=True)
print('SPATIAL_SPLIT', json.dumps(split_report['sizes']), flush=True)
print('EXCLUDED_OVERLAPPING_IMAGES', len(split_report['excluded_overlapping_images']), flush=True)
print('INDEPENDENT_TEST', None, '| publisher negative crops', len(negatives), flush=True)

archives = list(Path('/kaggle/input').rglob('olive_experiments_results.zip'))
if len(archives) != 1:
    raise RuntimeError('Ajouter exactement la sortie Kaggle précédente contenant olive_experiments_results.zip.')
baseline = adaptation.extract_baseline(archives[0], ROOT / 'baseline_n640_flight.pt')

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 8))
for scene, geometry in split_report['geometry'].items():
    part = split_report['assignment'].get(scene, 'excluded')
    colour = {'train': 'tab:blue', 'val': 'tab:orange', 'excluded': 'grey'}[part]
    polygon = np.asarray(geometry['footprint_m'])
    ax.fill(polygon[:, 0], polygon[:, 1], facecolor=colour, edgecolor=colour,
            alpha=.08 if part == 'excluded' else .18)
    ax.scatter(*geometry['centre_m'], s=12, color=colour)
ax.set(xlabel='Est relatif (m)', ylabel='Nord relatif (m)',
       title='Empreintes estimées : train bleu, validation orange, exclusions grises')
ax.set_aspect('equal')
fig.savefig(OUTPUT / 'spatial_split.png', dpi=140, bbox_inches='tight')
plt.show()
""")
    md("""## Tuilage puis entraînement
Tuiles de 960 px, pas de 720 px, entrée réseau 640 ; annotations locales issues des boîtes
originales validées. Les négatifs éditeur servent au contrôle, pas à l'entraînement.
60 époques maximum, arrêt anticipé sur la validation à 12 époques sans amélioration.
Les pertes/métriques YOLO sur tuiles ne remplacent pas le rapport sur images complètes.

Sauvegarde : `runs/<stratégie>/weights/best.pt` et `last.pt`, plus checkpoints périodiques.
Réexécuter la cellule reprend un `last.pt` avec optimiseur dans la même session.
Après interruption de session, ajouter la sortie précédente comme Input et renseigner
`RESUME_SOURCE` ; la configuration est contrôlée avant reprise, les autres données ne sont pas copiées.
Conserver/télécharger les sorties Kaggle : le disque temporaire n'est pas une sauvegarde externe.
""")
    code("""tiles = ROOT / 'tiles'
if not tiles.exists():
    pipeline.tile_dataset(split, tiles, size=POLICY['tile_size'], stride=POLICY['tile_stride'])
    pipeline.write_json(tiles / 'ready.json', {'policy_sha256': adaptation.digest_json(POLICY)})
elif not (tiles / 'ready.json').is_file() or json.loads((tiles / 'ready.json').read_text()) != {
        'policy_sha256': adaptation.digest_json(POLICY)}:
    raise RuntimeError('Tuiles incomplètes ou configuration différente ; utiliser une nouvelle session propre.')
data_yaml = tiles / 'drone' / 'data.yaml'
if RESUME_SOURCE is not None:
    previous_runs = Path(RESUME_SOURCE) / 'runs'
    if not previous_runs.is_dir() or (OUTPUT / 'runs').exists():
        raise RuntimeError('Reprise ambiguë : runs/ doit être présent dans Input et absent de la sortie courante.')
    shutil.copytree(previous_runs, OUTPUT / 'runs')

def train(tag, initial_weights, batch):
    run = OUTPUT / 'runs' / tag
    run.mkdir(parents=True, exist_ok=True)
    config = {'policy': POLICY, 'assignment': split_report['assignment'],
              'tag': tag, 'initial_weights': str(initial_weights), 'batch': batch}
    request = run / 'request.json'
    if request.exists() and json.loads(request.read_text()) != config:
        raise RuntimeError(f'{tag}: configuration modifiée ; refus de mélanger les entraînements.')
    pipeline.write_json(request, config)
    best, last = run / 'weights' / 'best.pt', run / 'weights' / 'last.pt'
    done = run / 'done.json'
    if done.exists():
        if not best.is_file() or pipeline.sha256(best) != json.loads(done.read_text())['sha256']:
            raise RuntimeError(f'{tag}: checkpoint terminé manquant ou modifié.')
        return best
    if not torch.cuda.is_available():
        raise RuntimeError('GPU REQUIS : aucune reprise sur CPU.')
    begin = time.perf_counter()
    if last.exists():
        checkpoint = torch.load(last, map_location='cpu', weights_only=False)
        if checkpoint.get('optimizer') is None:
            raise RuntimeError(f'{tag}: checkpoint final sans métadonnées de fin ; inspecter avant reprise.')
        del checkpoint
        YOLO(str(last)).train(resume=True, device=0)
    else:
        YOLO(str(initial_weights)).train(
            data=str(data_yaml), epochs=POLICY['epochs'], imgsz=POLICY['imgsz'], batch=batch,
            patience=POLICY['patience'], seed=POLICY['seed'], deterministic=True,
            project=str(OUTPUT / 'runs'), name=tag, exist_ok=True, device=0, workers=2,
            optimizer='AdamW', lr0=.001, lrf=.01, weight_decay=.0005, cos_lr=True,
            warmup_epochs=3, close_mosaic=10, mosaic=.5, scale=.5, degrees=180,
            fliplr=.5, flipud=.5, hsv_h=.015, hsv_s=.5, hsv_v=.3,
            cache=False, plots=False, save=True, save_period=10)
    if not best.is_file() or YOLO(str(best)).names != {0: 'Olive_Tree'}:
        raise RuntimeError(f'{tag}: checkpoint olivier attendu absent ; pas de repli COCO.')
    pipeline.write_json(done, {
        'sha256': pipeline.sha256(best),
        'wall_seconds_this_attempt': time.perf_counter() - begin,
        'policy_sha256': adaptation.digest_json(POLICY),
    })
    return best
""")
    md("""## Comparaison réellement calculée sur les originaux
AP50 et mAP50–95 : interpolation à 101 points, IoU 0,50…0,95, seuil de collecte 0,001 ;
ce n'est pas le protocole COCO complet aire/maxDet. MAE et biais sont calculés **par image originale**,
après fusion des tuiles. Faux positifs : deux crops négatifs éditeur, indépendance non acquise.
Le seuil maximise le F1 de validation (puis MAE en cas d'égalité).

Sélection parmi les modèles ajustés : F1 de validation maximal ; pour un écart inférieur à 0,005,
latence médiane la plus faible. Ni cette sélection ni la validation répétée ne constituent un test final.
""")
    code("""results = []
predictions_by_run = {}

def evaluate(tag, weights, adapted):
    model = YOLO(str(weights))
    expected_class = 'Olive_Tree' if adapted else 'tree'
    if model.task != 'detect' or model.names != {0: expected_class}:
        raise RuntimeError('Classe/tâche du checkpoint inattendue ; aucune inférence générique.')
    model.predict(str(split['val'][0]['image']), imgsz=POLICY['imgsz'], device=0, verbose=False)
    for mode in ('full', 'tile960'):
        predictions = adaptation.predict(model, split['val'], mode, expected_class)
        confidence = metrics.choose_confidence(split['val'], predictions, POLICY['confidence_grid'])
        report = metrics.evaluate_scenes(split['val'], predictions, confidence)
        negative_predictions = adaptation.predict(model, negatives, mode, expected_class)
        result = {
            'tag': tag, 'mode': mode, 'adapted': adapted, 'weights_sha256': pipeline.sha256(weights),
            'weights': str(weights), 'class': expected_class, 'confidence': confidence,
            'validation': report, 'test': None, 'independent_evaluation': False,
            'scene_ids': [r['scene_id'] for r in split['val']],
            'negatives': adaptation.negative_crop_metrics(negatives, negative_predictions, confidence),
            'latency_ms_median_gpu_pipeline': float(np.median([p['latency_ms'] for p in predictions.values()])),
            'validation_curve': [
                {key: value for key, value in metrics.evaluate_scenes(
                    split['val'], predictions, c, with_ap=False).items()
                 if key in ('confidence', 'precision', 'recall', 'F1', 'count_MAE')}
                for c in POLICY['confidence_grid']],
        }
        name = f'{tag}_{mode}'
        pipeline.write_json(OUTPUT / 'results' / f'{name}.json', result)
        pipeline.write_json(OUTPUT / 'predictions' / f'{name}.json', predictions)
        predictions_by_run[name] = predictions
        results.append(result)
        print('VALIDATION_RESULT', name, json.dumps({
            k: report[k] for k in ('AP50', 'mAP50-95', 'F1', 'count_MAE', 'count_bias')
        }), '| FP/publisher crop', result['negatives']['FP_per_crop'], flush=True)
    del model
    torch.cuda.empty_cache()

evaluate('baseline_n640_flight', baseline, False)
""")
    code("""n_best = train('n640_otd_finetune', baseline, 16)
evaluate('n640_otd_finetune', n_best, True)
""")
    code("""s_best = train('s640_coco_finetune', 'yolo11s.pt', 8)
evaluate('s640_coco_finetune', s_best, True)
""")
    md("""## Rapport et export — le modèle déployé reste inchangé
Les sorties ne contiennent aucun résultat inventé : si une étape échoue, l'export final n'existe pas.
Un meilleur F1 interne ne suffit pas pour activer le modèle sur les données satellite, la santé
ou les autres fermes. Il faut des acquisitions externes, des négatifs d'autres espèces et des labels santé terrain.
""")
    code("""import pandas as pd
from PIL import Image, ImageDraw

selected = adaptation.select_candidate(results)
best_baseline = max((r for r in results if not r['adapted']), key=lambda r: r['validation']['F1'])
table = pd.DataFrame([{
    'run': r['tag'], 'mode': r['mode'], 'confidence': r['confidence'],
    'val_AP50': r['validation']['AP50'], 'val_mAP50-95': r['validation']['mAP50-95'],
    'val_F1': r['validation']['F1'], 'val_count_MAE': r['validation']['count_MAE'],
    'val_count_bias': r['validation']['count_bias'],
    'FP_per_publisher_negative_crop': r['negatives']['FP_per_crop'],
    'latency_ms_gpu_pipeline': r['latency_ms_median_gpu_pipeline'],
} for r in results])
table.to_csv(OUTPUT / 'comparison.csv', index=False)
display(table)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
labels = [f"{r['tag']} / {r['mode']}" for r in results]
axes[0].barh(labels, [r['validation']['F1'] for r in results])
axes[0].set(xlabel='F1', title='Validation interne : pas un test indépendant', xlim=(0, 1))
axes[1].barh(labels, [r['validation']['count_MAE'] for r in results])
axes[1].set(xlabel='MAE de comptage par original', title='Comptages après fusion globale')
fig.tight_layout()
fig.savefig(OUTPUT / 'comparison.png', dpi=140, bbox_inches='tight')
plt.show()

selected_predictions = predictions_by_run[f"{selected['tag']}_{selected['mode']}"]
scene = split['val'][0]
with Image.open(scene['image']) as image:
    preview = image.convert('RGB')
    preview.thumbnail((1200, 1200))
scale = preview.width / scene['width']
draw = ImageDraw.Draw(preview)
for box in scene['boxes']:
    draw.rectangle([v * scale for v in box], outline='lime', width=2)
for box in selected_predictions[scene['scene_id']]['boxes']:
    if box[4] >= selected['confidence']:
        draw.rectangle([v * scale for v in box[:4]], outline='cyan', width=2)
preview.save(OUTPUT / 'validation_example_gt_green_prediction_cyan.jpg', quality=95)

shutil.copy2(selected['weights'], OUTPUT / 'best.pt')
card = {
    'status': 'EXPERIMENTAL_WITHIN_FARM_ONLY', 'deployed_to_application': False,
    'selected': selected, 'sha256': pipeline.sha256(OUTPUT / 'best.pt'),
    'validation_F1_gain_vs_best_baseline_strategy': selected['validation']['F1'] - best_baseline['validation']['F1'],
    'policy': POLICY, 'split': split_report, 'test': None,
    'independent_evaluation': False, 'independent_negative_scene_FP': None,
    'species_specificity_outside_source': None, 'health': None, 'satellite': None, 'tracking': None,
    'environment': {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                    'ultralytics': ultralytics.__version__},
    'limitations': [
        'One farm, one mission, only three overlapping validation views; no independent confidence interval.',
        'Estimated buffered footprints, not independently surveyed georegistration.',
        'Different architectures AND initialisations; not an isolated architecture ablation.',
        'Publisher negative crops are not a test of discrimination against other tree species.',
        'No health diagnosis, satellite performance, unique farm count or video tracking claim.',
    ],
}
pipeline.write_json(OUTPUT / 'model_card.json', card)
archive = shutil.make_archive('/kaggle/working/olive_meknes_adaptation_results', 'zip', OUTPUT)
print('SELECTED_INTERNAL_CANDIDATE', selected['tag'], selected['mode'], flush=True)
print('MODEL_DEPLOYED', False, '| INDEPENDENT_TEST', None, flush=True)
print('EXPORT', archive, flush=True)
""")
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}, "accelerator": "GPU"},
        "nbformat": 4, "nbformat_minor": 5,
    }
    target = ROOT / "notebooks" / "OliveSmart_meknes_adaptation_kaggle.ipynb"
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    print(generate())
