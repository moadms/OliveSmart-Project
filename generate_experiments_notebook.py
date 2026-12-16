"""Generate the strategy-comparison Colab notebook from the tested helpers."""
import json
from pathlib import Path


def generate():
    cells = []

    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})

    def code(text):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": text.splitlines(True)})

    md(r'''# OliveSmart — comparaison de stratégies de détection (Colab ou Kaggle, GPU)
**À lancer par vous, dans votre compte.** Colab : Exécution → Modifier le type d'exécution → GPU T4.
Kaggle : Settings → Accelerator « GPU T4 x2 » et Internet « On » (téléphone vérifié requis), puis Save Version → Save & Run All.
Aucun résultat n'est fourni d'avance : tous les chiffres sont calculés ici, sur vos exécutions.

Ce que ce notebook mesure
1. **Fuite de données** : combien d'images de test ont un voisin d'entraînement dans le split éditeur d'OTD, puis un
   split **par vol** (vols déduits des remises à zéro du compteur DJI — spatialement non vérifié).
2. **Architectures et résolution** (YOLO11n/s/m, option RT-DETR-l ; 640 vs 960) avec intervalles bootstrap appariés.
3. **Courbe de dégradation capteur** : même détecteur entraîné sur des images sous-échantillonnées ×2/×3/×4. C'est une
   simulation qui indique la taille minimale de couronne détectable ; ce n'est **pas** un modèle satellite.
4. Sélection par règle fixée à l'avance sur la **validation** ; le test est lu une seule fois pour le modèle retenu.

Limites à garder en tête
- OTD : classe « tree », espèce non déclarée, une seule exploitation et une seule journée, aucun négatif vérifié.
- Les vols sont déduits (compteur DJI) ; deux vols peuvent couvrir la même parcelle.
- La santé n'est pas évaluée ici : aucune étiquette terrain de couronnes n'existe dans ces données.
- Les latences sont celles du GPU Colab, pas celles du CPU de l'application.
Durée indicative sur T4 : 1 h 30 à 2 h (+30 min avec RT-DETR). Les sorties sont sur le disque temporaire de Colab :
la dernière cellule prépare un ZIP à télécharger.''')

    code(r'''%pip install -q ultralytics==8.3.235 pillow==11.3.0 scipy matplotlib pandas
import torch
if torch.cuda.is_available():
    try:
        (torch.ones(8, device='cuda') * 2).sum().item()
        print('GPU:', torch.cuda.get_device_name(0), '| capacité', torch.cuda.get_device_capability(0), '| torch', torch.__version__)
    except RuntimeError as error:
        raise RuntimeError(f'GPU présent mais inutilisable avec ce PyTorch ({error}). Sur Kaggle, choisissez « GPU T4 x2 ».')
else:
    print('AUCUN GPU - Colab : GPU T4 ; Kaggle : Accelerator « GPU T4 x2 ». L\'entraînement refusera de démarrer.')''')

    code(Path("notebooks/olive_experiments.py").read_text(encoding="utf-8"))

    code(r'''import collections, hashlib, json, math, shutil, time, urllib.request, zipfile
from pathlib import Path
import numpy as np

ON_KAGGLE = Path('/kaggle/working').is_dir()
ROOT = Path('/tmp/OliveSmart') if ON_KAGGLE else Path('/content/OliveSmart')
OUTPUT = Path('/kaggle/working') if ON_KAGGLE else ROOT
DATA = ROOT / 'data' / 'OTD'; EXP = ROOT / 'exp'
SEED, EPOCHS, PATIENCE = 42, 30, 10
RUN_RTDETR = False                      # True ajoute ~30 min
CONF_GRID = [round(0.10 + 0.05 * i, 2) for i in range(17)]
OTD_URL = 'https://zenodo.org/records/13121962/files/{}?download=1'
ARCHIVES = {'train_original.zip': 'e711f261abdd6f8f93e28cf13c0590ff',
            'valid.zip': '492b5c57762d6e526c9f2f15f7582028',
            'test.zip': 'e4b68cd806f478476b157195c7b58b96'}
for folder in (DATA, EXP / 'results', EXP / 'runs', EXP / 'data'):
    folder.mkdir(parents=True, exist_ok=True)
if shutil.disk_usage(ROOT).free < 5 * 2**30:
    raise RuntimeError(f'Moins de 5 Gio libres sur {ROOT}.')
print('Plateforme:', 'Kaggle' if ON_KAGGLE else 'Colab/autre', '| travail:', ROOT, '| sorties:', OUTPUT)

def md5(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'md5').hexdigest()

for name, expected in ARCHIVES.items():
    target = DATA / name
    if not target.exists():
        partial = target.with_suffix('.part')
        with urllib.request.urlopen(OTD_URL.format(name), timeout=120) as response, partial.open('wb') as stream:
            shutil.copyfileobj(response, stream)
        if md5(partial) != expected:
            raise ValueError(f'Somme MD5 incorrecte pour {name}; fichier non extrait.')
        partial.rename(target)
    elif md5(target) != expected:
        raise ValueError(f'Somme MD5 incorrecte pour {name}.')
    if not (DATA / target.stem).exists():
        zipfile.ZipFile(target).extractall(DATA / target.stem)
print('OTD prêt dans', DATA)''')

    code(r'''rows = []
for folder, publisher in {'train_original': 'train', 'valid': 'valid', 'test': 'test'}.items():
    for image in sorted((DATA / folder).rglob('*.jpg')):
        if '_aug_' in image.name or image.parent.name != 'images':
            continue
        label = image.parent.parent / 'labels' / (image.stem + '.txt')
        if not label.is_file():
            raise ValueError(f'Étiquette manquante: {image}')
        rows.append({'name': image.name, 'image': image, 'label': label, 'publisher': publisher})
names = [r['name'] for r in rows]
if len(set(names)) != len(names):
    raise ValueError('Noms de fichiers dupliqués entre splits')

flight_of = infer_flights(names)
assignment, filled = group_split(dict(collections.Counter(flight_of.values())))
for r in rows:
    r['flight'] = flight_of[r['name']]
    r['group_split'] = assignment[r['flight']]

print('Vols déduits (compteur DJI remis à zéro ou trou > 300 s) :')
for flight, count in sorted(collections.Counter(flight_of.values()).items()):
    members = [r for r in rows if r['flight'] == flight]
    first, last = min(r['name'] for r in members), max(r['name'] for r in members)
    mix = dict(collections.Counter(r['publisher'] for r in members))
    print(f'  vol {flight}: {count:4d} images | {first[4:18]} -> {last[4:18]} | split éditeur {mix} | split vol: {assignment[flight]}')
print('Tailles du split par vol:', filled)

leak = {'publisher_split': leakage_diagnostic(names, {r['name']: r['publisher'] for r in rows}),
        'flight_split': leakage_diagnostic(names, {r['name']: r['group_split'] for r in rows})}
print(json.dumps(leak, indent=2))
(EXP / 'split_report.json').write_text(json.dumps(
    {'flights': dict(collections.Counter(flight_of.values())), 'assignment': assignment, 'sizes': filled,
     'leakage': leak, 'evidence': 'flights inferred from DJI counter resets/time gaps; spatial independence NOT verified; one farm, one day'},
    indent=2))''')

    code(r'''from ultralytics import YOLO, RTDETR
import pandas as pd

def rows_for(kind):
    return [{**r, 'split': r['publisher'] if kind == 'publisher' else r['group_split']} for r in rows]

def dataset_for(kind, degrade):
    root = EXP / 'data' / f'{kind}_x{degrade}'
    if not (root / 'data.yaml').exists():
        transform = (lambda image: degrade_to_gsd(image, degrade)) if degrade > 1 else None
        materialize_yolo(rows_for(kind), root, 'tree', transform)
    return root

def loader(weights):
    return RTDETR if 'rtdetr' in str(weights) else YOLO

def train(tag, weights, imgsz, batch, root):
    run = EXP / 'runs' / tag
    best, last = run / 'weights' / 'best.pt', run / 'weights' / 'last.pt'
    marker = run / 'done.json'
    if marker.exists():
        return best
    if not torch.cuda.is_available():
        raise RuntimeError('GPU REQUIS : Exécution → Modifier le type d\'exécution → GPU T4, puis relancer.')
    resumable = last.exists() and torch.load(last, map_location='cpu', weights_only=False).get('optimizer') is not None
    begin = time.time()
    if resumable:
        loader(weights)(str(last)).train(resume=True)
    elif best.exists() and last.exists():
        pass
    else:
        loader(weights)(weights).train(data=str(root / 'data.yaml'), epochs=EPOCHS, imgsz=imgsz, batch=batch,
                                       seed=SEED, deterministic=True, patience=PATIENCE, project=str(EXP / 'runs'),
                                       name=tag, exist_ok=True, device=0, workers=2, plots=False)
    marker.write_text(json.dumps({'tag': tag, 'weights': str(weights), 'epochs': EPOCHS, 'seed': SEED,
                                  'train_minutes': round((time.time() - begin) / 60, 1)}))
    return best

def evaluate(tag, weights, best, root, imgsz, kind, degrade):
    out = EXP / 'results' / f'{tag}.json'
    if out.exists():
        return json.loads(out.read_text())
    model = loader(weights)(str(best))
    valid, test = rows_from_yolo_dir(root, 'valid'), rows_from_yolo_dir(root, 'test')
    model.predict(str(valid[0]['image']), imgsz=imgsz, device=0, verbose=False)
    pred_valid, pred_test = detect_scenes(model, valid, imgsz), detect_scenes(model, test, imgsz)
    confidence = choose_confidence(valid, pred_valid, CONF_GRID)
    report_valid, report_test = evaluate_scenes(valid, pred_valid, confidence), evaluate_scenes(test, pred_test, confidence)
    curve = [{k: v for k, v in evaluate_scenes(valid, pred_valid, c, with_ap=False).items()
              if k in ('F1', 'precision', 'recall', 'confidence')} for c in CONF_GRID]
    result = {'tag': tag, 'kind': kind, 'degrade': degrade, 'imgsz': imgsz, 'weights': str(weights),
              'confidence_chosen_on_valid': confidence, 'valid': report_valid, 'test': report_test,
              'valid_curve': curve, 'latency_ms_median_gpu': float(np.median([p['latency_ms'] for p in pred_test.values()])),
              'params_millions': round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2),
              'median_crown_px_test': median_box_px(test), 'valid_scenes': len(valid), 'test_scenes': len(test),
              'train_minutes': json.loads((EXP / 'runs' / tag / 'done.json').read_text())['train_minutes']}
    out.write_text(json.dumps(result, allow_nan=False))
    return result

def experiment(tag, weights, imgsz, batch, kind='flight', degrade=1):
    root = dataset_for(kind, degrade)
    best = train(tag, weights, imgsz, batch, root)
    result = evaluate(tag, weights, best, root, imgsz, kind, degrade)
    t = result['test']
    print(f"{tag:24s} conf(val)={result['confidence_chosen_on_valid']:.2f} | test AP50={t['AP50']:.3f} mAP50-95={t['mAP50-95']:.3f} "
          f"F1={t['F1']:.3f} MAE={t['count_MAE']:.2f} biais={t['count_bias']:+.2f} | {result['latency_ms_median_gpu']:.0f} ms | {result['train_minutes']} min")
    return result''')

    md(r'''## E0 — Audit de fuite : split éditeur vs split par vol
Même modèle (YOLO11s, 640), mêmes hyperparamètres. Les deux jeux de test sont **différents** : la comparaison indique
l'optimisme du split éditeur, elle ne mesure pas la performance terrain.''')
    code(r'''leak_publisher = experiment('s640_publisher', 'yolo11s.pt', 640, 16, 'publisher')
reference = experiment('s640_flight', 'yolo11s.pt', 640, 16, 'flight')''')

    md(r'''## E1/E2 — Architectures et résolution (split par vol)''')
    code(r'''grid = [('n640_flight', 'yolo11n.pt', 640, 16), ('m640_flight', 'yolo11m.pt', 640, 8), ('s960_flight', 'yolo11s.pt', 960, 8)]
if RUN_RTDETR:
    grid.append(('rtdetrl640_flight', 'rtdetr-l.pt', 640, 8))
for tag, weights, imgsz, batch in grid:
    experiment(tag, weights, imgsz, batch, 'flight')''')

    md(r'''## E3 — Courbe de dégradation capteur (simulation)
Chaque facteur sous-échantillonne **toutes** les images (flou + réduction + JPEG) avant entraînement et test.
La médiane de taille de couronne (px) est mesurée sur les étiquettes dégradées ; comparez-la ensuite à vos tuiles satellite.''')
    code(r'''for factor in (2, 3, 4):
    experiment(f's640_flight_x{factor}', 'yolo11s.pt', 640, 16, 'flight', factor)''')

    md(r'''## Rapport : tableau, intervalles, front de Pareto, accord des comptages
Règle de sélection fixée à l'avance : parmi les modèles à résolution native et split par vol, **F1 de validation maximal** ;
si l'écart est < 0,005, le modèle le plus rapide. Le test n'intervient pas dans le choix.''')
    code(r'''import matplotlib.pyplot as plt
results = {p.stem: json.loads(p.read_text()) for p in sorted((EXP / 'results').glob('*.json'))}
table = pd.DataFrame([{
    'run': t, 'split': r['kind'], 'x': r['degrade'], 'imgsz': r['imgsz'], 'params_M': r['params_millions'],
    'conf(val)': r['confidence_chosen_on_valid'], 'crown_px(test)': r['median_crown_px_test'],
    'val_F1': r['valid']['F1'], 'test_AP50': r['test']['AP50'], 'test_mAP50-95': r['test']['mAP50-95'],
    'test_F1': r['test']['F1'], 'test_P': r['test']['precision'], 'test_R': r['test']['recall'],
    'count_MAE': r['test']['count_MAE'], 'count_bias': r['test']['count_bias'], 'count_RMSE': r['test']['count_RMSE'],
    'gpu_ms': r['latency_ms_median_gpu'], 'test_scenes': r['test_scenes'], 'test_objects': r['test']['objects'],
} for t, r in results.items()])
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
display(table.round(3))
table.to_csv(EXP / 'comparison.csv', index=False)

candidates = {t: r for t, r in results.items() if r['kind'] == 'flight' and r['degrade'] == 1}
best_valid = max(r['valid']['F1'] for r in candidates.values())
eligible = {t: r for t, r in candidates.items() if best_valid - r['valid']['F1'] < 0.005}
chosen = min(eligible, key=lambda t: candidates[t]['latency_ms_median_gpu'])
print('Modèle retenu par la règle (validation uniquement):', chosen)

ref = candidates.get('s640_flight')
if ref:
    print('\nDifférences appariées vs s640_flight sur le test (IC bootstrap 95 %) :')
    for t, r in candidates.items():
        if t == 's640_flight':
            continue
        f1 = paired_bootstrap_f1(r['test']['per_image'], ref['test']['per_image'])
        err_a = np.abs(np.array(r['test']['per_image']['predicted']) - np.array(r['test']['per_image']['truth']))
        err_b = np.abs(np.array(ref['test']['per_image']['predicted']) - np.array(ref['test']['per_image']['truth']))
        mae = paired_bootstrap(err_a, err_b)
        print(f"  {t:20s} dF1={f1['mean_diff']:+.4f} IC95={f1['ci95'][0]:+.4f}..{f1['ci95'][1]:+.4f}"
              f"{' (significatif)' if f1['ci_excludes_zero'] else ''} | dMAE={mae['mean_diff']:+.3f} IC95={mae['ci95'][0]:+.3f}..{mae['ci95'][1]:+.3f}"
              f"{' (significatif)' if mae['ci_excludes_zero'] else ''}")

front = pareto_front({t: (1 - r['test']['F1'], r['latency_ms_median_gpu']) for t, r in candidates.items()})
print('\nFront de Pareto (1-F1 test vs latence GPU, descriptif):', front)

if 's640_publisher' in results and ref:
    p, q = results['s640_publisher']['test'], ref['test']
    print(f"\nÉcart split éditeur -> split par vol (tests différents): AP50 {p['AP50']:.3f} -> {q['AP50']:.3f}; "
          f"mAP50-95 {p['mAP50-95']:.3f} -> {q['mAP50-95']:.3f}; F1 {p['F1']:.3f} -> {q['F1']:.3f}; MAE {p['count_MAE']:.2f} -> {q['count_MAE']:.2f}")

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for t, r in candidates.items():
    axes[0].scatter(r['latency_ms_median_gpu'], r['test']['F1'], s=60); axes[0].annotate(t, (r['latency_ms_median_gpu'], r['test']['F1']), fontsize=8)
axes[0].set_xlabel('latence GPU médiane (ms)'); axes[0].set_ylabel('F1 test'); axes[0].set_title('Précision vs vitesse')
decay = sorted((r['median_crown_px_test'], r['test']['AP50'], r['degrade']) for t, r in results.items()
               if r['kind'] == 'flight' and r['imgsz'] == 640 and t.startswith('s640_flight'))
axes[1].plot([d[0] for d in decay], [d[1] for d in decay], 'o-')
for px, ap, x in decay:
    axes[1].annotate(f'x{x}', (px, ap))
axes[1].set_xlabel('taille médiane de couronne (px)'); axes[1].set_ylabel('AP50 test'); axes[1].set_title('Dégradation capteur (simulation)')
pc = candidates[chosen]['test']['per_image']
axes[2].scatter(pc['truth'], pc['predicted'], s=12, alpha=.6)
top = max(pc['truth'] + pc['predicted'])
axes[2].plot([0, top], [0, top], 'k--'); axes[2].set_xlabel('arbres annotés / image'); axes[2].set_ylabel('arbres détectés / image')
ba = bland_altman(pc['predicted'], pc['truth'])
axes[2].set_title(f"{chosen}: biais {ba['bias']:+.2f}, limites {ba['lower_limit']:+.1f}..{ba['upper_limit']:+.1f}")
plt.tight_layout(); plt.savefig(EXP / 'comparison.png', dpi=130); plt.show()''')

    md(r'''## Export du modèle retenu et ZIP à télécharger
Le dossier exporté **n'est pas déployé** : il contient `best.pt`, une carte de modèle avec les limites et les métriques
calculées ci-dessus. Copiez-le vous-même dans `models/` du dépôt ; ne le présentez pas comme détecteur d'oliviers validé.''')
    code(r'''import hashlib, shutil
best_path = EXP / 'runs' / chosen / 'weights' / 'best.pt'
export = EXP / 'export' / chosen
export.mkdir(parents=True, exist_ok=True)
shutil.copy2(best_path, export / 'best.pt')
digest = hashlib.sha256((export / 'best.pt').read_bytes()).hexdigest()
res = results[chosen]
card = {'run': chosen, 'architecture': str(res['weights']), 'imgsz': res['imgsz'], 'class_name': 'tree',
        'class_is_verified_olive': False, 'weights_sha256': digest, 'confidence_chosen_on_valid': res['confidence_chosen_on_valid'],
        'valid': {k: v for k, v in res['valid'].items() if k != 'per_image'},
        'test': {k: v for k, v in res['test'].items() if k != 'per_image'},
        'split': 'flight split inferred from DJI counter resets; one farm, one day; spatial independence NOT verified',
        'independent_evaluation': False, 'deployed_to_application': False,
        'warning': 'OTD labels the class tree without stating the species; no verified negative scenes; detector only; '
                   'GPU latency is not application CPU latency; not a health model.'}
(export / 'model_card.json').write_text(json.dumps(card, indent=2, allow_nan=False))
for extra in ('split_report.json', 'comparison.csv', 'comparison.png'):
    shutil.copy2(EXP / extra, export / extra)
shutil.copytree(EXP / 'results', export / 'results', dirs_exist_ok=True)
archive = shutil.make_archive(str(OUTPUT / 'olive_experiments_results'), 'zip', export)
print('ZIP:', archive, f'({Path(archive).stat().st_size / 2**20:.1f} Mo)')
if ON_KAGGLE:
    print('Kaggle : le ZIP est dans l\'onglet Output du notebook (/kaggle/working).')
else:
    try:
        from google.colab import files
        files.download(archive)
    except ImportError:
        pass''')

    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"}, "colab": {"name": "OliveSmart_experiments_colab.ipynb"},
        "accelerator": "GPU"}, "cells": cells}
    for i, cell in enumerate(cells):
        cell["id"] = f"exp-{i:03}"
    Path("notebooks/OliveSmart_experiments_colab.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    generate()
