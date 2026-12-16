"""Generate an importable, self-contained notebook from the tested helpers."""
import json
from pathlib import Path


def generate():
    cells = []

    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})

    def code(text):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": text.splitlines(True)})

    md("""# OliveSmart — oliviers uniquement, benchmark Colab reproductible
**Aucun entraînement n'a été exécuté pour ce notebook.** Vous seul lancez dans votre compte Google.
1. Colab → Fichier → Importer le notebook. Collecte/audit : un processeur (CPU) suffit.
Entraînement : Exécution → Modifier le type d'exécution → **GPU T4**; la cellule d'entraînement refuse le CPU.
2. Exécuter l'installation. Les archives se téléchargent directement sur le disque temporaire de Colab :
aucune copie volumineuse sur votre PC. Drive n'est monté qu'au moment d'écrire les checkpoints.
3. Configurer les chemins, valider la provenance, puis lancer le benchmark (100 époques configurables).
4. Les checkpoints/plots/résultats sont sauvegardés dans Drive. Après interruption, même RUN_ID et RESUME=True.
5. Copier MANUELLEMENT le dossier `models` exporté dans l'application; aucune connexion/transmission automatique.

Satellite et UAV sont deux domaines réels, jamais deux redimensionnements d'une même photo.
Seuls des oliviers vérifiés servent de positifs. Routes/toits/sol nu contrôlés servent de négatifs.
ExG/GCC ne sont ni un diagnostic ni des étiquettes sanitaires. Aucun score garanti.
Les fichiers locaux privés `best*.pt` ne sont pas nécessaires : initialisation COCO officielle puis ajustement olivier.
Colab peut ne pas attribuer de GPU ou interrompre la session. Ne lancer aucun entraînement local.
""")
    code("""%pip install -q ultralytics==8.3.235 pillow==11.3.0 pyyaml==6.0.3 pandas==2.2.3
import torch
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)
else:
    print('CPU runtime: data collection/audit only. Training needs Runtime > Change runtime type > T4 GPU;'
          ' the training cell refuses CPU.')
""")
    md("""## Sources olivier et volumes (pas des garanties d'indépendance)
| Source | Volume décrit | Usage et limites |
|---|---|---|
| [OTD Zenodo 13121962](https://zenodo.org/records/13121962) | 1 338 originales train, 385 val, 202 test | UAV, CC BY 4.0. Utiliser `train_original.zip`, jamais les 9 513 augmentations pour val/test. Regrouper au niveau **vol**, pas chaque horodatage photo. |
| [OliveTreeCrownsDb Meknès](https://data.mendeley.com/datasets/xym8rd2srf/3) | 46 originaux 1×1 + labels YOLO | UAV Maroc, CC BY 4.0. Une seule ferme; 3×3/6×6/9×9 sont les mêmes scènes, jamais des scènes supplémentaires. |
| [Project-AgML/olive_tree_crown_detection](https://huggingface.co/datasets/Project-AgML/olive_tree_crown_detection) | 5 842 tuiles, 66 950 boîtes | Dérivé Meknès. **Pas de groupe fourni** : récupérer photo source et annotations complètes, sinon refuser évaluation. |
| Archive locale projet | 25 sat + 115 drone selon inventaire | Aucune provenance parcelle/vol et aucun négatif connus : pas un benchmark indépendant. Le notebook exige un manifeste et n'invente pas les groupes. |
| Roboflow/Kaggle fournis par vous | selon projet vérifié | Accepter seulement annotations olivier vérifiées + licence + groupes. Les gros plans de feuilles sont exclus. |
| [Santé UAV Zenodo 8144164](https://zenodo.org/records/8144164) | archive ~4,45 Go | Verticillium Grèce, CC BY 4.0. Vérifier labels terrain au niveau couronne; aucune santé satellite marocaine validée ici. |

Aucun jeu marocain satellite public ni vidéo MOT d'oliviers confirmé dans la recherche. Collecter des scènes marocaines indépendantes avec négatifs.
Le téléchargement Meknès v3 utilise seulement les 46 photos 1×1 et leurs 46 labels appariés (~390 Mo). Il exclut expressément ses dérivés 3×3/6×6/9×9 et les copies AgML.
Ces 46 photos documentent une seule ferme; métadonnées de vol/groupe et négatifs vérifiés manquants empêchent une évaluation indépendante.
Les volumes publiés ne sont pas le nombre de scènes indépendantes. Pas de jeux d'arbres génériques.

Provenance OTD : les auteurs publient les données brutes dans
[partie 1](https://zenodo.org/records/12943015) et
[partie 2](https://zenodo.org/records/12924461), avec un dossier par vol et des fichiers MRK.
Ces archives représentent environ 71,7 Go avant extraction : ne pas tout télécharger aveuglément.
Il faut encore établir la correspondance des photos annotées avec ces vols et regrouper les vols
qui couvrent une même parcelle. La présence de ces liens ne valide pas le découpage publié.
""")
    code(Path("notebooks/olive_data_preparation.py").read_text(encoding="utf-8"))
    code("""from pathlib import Path
import hashlib, shutil, subprocess, zipfile, getpass
DATA_ROOT = Path('/content/OliveSmart/data')
CACHE = Path('/content/OliveSmart/downloads')
CACHE.mkdir(parents=True, exist_ok=True)
DATA_ROOT.mkdir(parents=True, exist_ok=True)
def download(url, filename, required_gb, expected_md5=None):
    free = shutil.disk_usage(CACHE).free / 2**30
    if free < required_gb:
        raise RuntimeError(f"Need {required_gb} GiB free (archive + extraction), have {free:.2f}")
    target = CACHE / filename
    subprocess.run(['wget', '-c', '--https-only', '-O', str(target), url], check=True)
    if expected_md5:
        with target.open('rb') as stream:
            actual_md5 = hashlib.file_digest(stream, 'md5').hexdigest()
        if actual_md5 != expected_md5:
            raise RuntimeError(f"Checksum failed for {filename}; do not extract or train on this archive.")
    return target
# Public original UAV images only; no augmented train.zip and no local-PC download.
# OTD annotated originals only (train_original/valid/test; checks for 2 GiB free), not the ~71.7 GB raw flights.
# Temporary Colab data is lost on runtime deletion.
DOWNLOAD_OTD = True
DOWNLOAD_HF = False
if DOWNLOAD_OTD:
    for archive in download_otd_originals(CACHE):
        extract_source_archive(archive, DATA_ROOT / 'OTD' / archive.stem)
if DOWNLOAD_HF:
    from huggingface_hub import snapshot_download
    snapshot_download('Project-AgML/olive_tree_crown_detection', repo_type='dataset',
                      local_dir=str(DATA_ROOT / 'AgML'))
# Zenodo health/public HF URLs: call download(verified_https_url, filename, required_gb).
KAGGLE_ID = None  # e.g. OWNER/VERIFIED_OLIVE_DATASET (not generic trees or leaf close-ups)
KAGGLE_CREDENTIALS = Path('/content/kaggle.json')  # upload privately in YOUR Colab first
if KAGGLE_ID:
    import os, json
    if shutil.disk_usage(CACHE).free < 12 * 2**30:
        raise RuntimeError('Need 12 GiB free; adjust based on the verified archive size')
    subprocess.run(['pip', 'install', '-q', 'kaggle'], check=True)
    credentials = json.loads(KAGGLE_CREDENTIALS.read_text())
    env = dict(os.environ, KAGGLE_USERNAME=credentials['username'], KAGGLE_KEY=credentials['key'])
    subprocess.run(['kaggle', 'datasets', 'download', '-d', KAGGLE_ID, '-p', str(CACHE)], env=env, check=True)
    del credentials, env
# Do not include credentials in the notebook, manifests, model cards or Git.
ROBOFLOW = None  # e.g. {'workspace':'...', 'project':'olive...', 'version':1}
if ROBOFLOW:
    subprocess.run(['pip', 'install', '-q', 'roboflow'], check=True)
    from roboflow import Roboflow
    rf = Roboflow(api_key=getpass.getpass('Your Roboflow API key (not saved): '))
    rf.workspace(ROBOFLOW['workspace']).project(ROBOFLOW['project']).version(ROBOFLOW['version']).download(
        'yolov8', location=str(DATA_ROOT / 'Roboflow'))
""")
    md("""## Rassembler et auditer les candidats
L'inventaire ci-dessous rassemble les originales OTD et, si vous la fournissez vous-même,
l'archive locale du projet. Il calcule dimensions, nombres de boîtes, débordements,
hashes et doublons de pixels. Les labels manquants ne deviennent **jamais** des négatifs.
`candidates.csv` n'est pas un manifeste validé : les groupes et les vérifications restent vides/fausses.
Compléter la provenance réelle, vérifier espèces/scènes complètes et négatifs, traiter les doublons,
puis enregistrer une copie sous `manifest.csv`. Les splits éditeur ne sont pas des groupes.
Ne pas mélanger AgML avec OliveTreeCrownsDb : ils dérivent des mêmes scènes de Meknès.
La source Meknès décrit une ferme; ses 46 photos ne représentent pas 46 parcelles indépendantes.
""")
    code("""DOWNLOAD_MENDELEY_1X1 = True  # 46 original Meknes photos + labels; ~390 MiB; source hashes verified
meknes_root = DATA_ROOT / 'Meknes_1x1'
try:
    meknes_manifest = download_mendeley_1x1(meknes_root) if DOWNLOAD_MENDELEY_1X1 else None
except subprocess.CalledProcessError as error:
    raise RuntimeError(
        f"Mendeley refused this download (curl exit {error.returncode}); Colab cloud IPs are often blocked. "
        "Set DOWNLOAD_MENDELEY_1X1 = False to audit the other sources, or upload the 46 original "
        "images/labels yourself into DATA_ROOT/'Meknes_1x1'/images and /labels: they are hash-checked, "
        "not re-downloaded.") from error
PROJECT_ARCHIVE = None  # e.g. /content/atlas_oliva_hybrid_dataset.zip, uploaded by YOU
sources = []
if DOWNLOAD_OTD:
    sources.append({'folder': 'OTD', 'dataset': 'otd', 'source': OTD_SOURCE,
                    'sensor': 'drone', 'licence': 'CC BY 4.0'})
if meknes_manifest:
    sources.append({'folder': 'Meknes_1x1', 'dataset': 'meknes_1x1',
                    'source': meknes_manifest['source'], 'licence': meknes_manifest['license'],
                    'sensor': 'drone'})
if PROJECT_ARCHIVE:
    extract_source_archive(PROJECT_ARCHIVE, DATA_ROOT / 'project')
    sources.append({'folder': 'project', 'dataset': 'project', 'source': Path(PROJECT_ARCHIVE).name})
if not sources:
    raise ValueError('No sources selected for the candidate audit')
candidate_csv = DATA_ROOT / 'candidates.csv'
if candidate_csv.exists():
    print('Existing candidates.csv preserved; use a new DATA_ROOT for a new collection.')
else:
    candidate_audit = audit_candidates(DATA_ROOT, sources, candidate_csv)
    (DATA_ROOT / 'candidate_audit.json').write_text(json.dumps(candidate_audit, indent=2))
    print(json.dumps(candidate_audit, indent=2))
print('NOT TRAINING-READY: Meknes is one farm. Verify group/flight provenance and negative scenes, then save manifest.csv.')
""")
    md("""## Manifeste obligatoire AVANT tuilage
Créer `manifest.csv` : une ligne par **photo source complète**, annotations YOLO monoclasses (`0 cx cy w h`).
Colonnes obligatoires :
`scene_id,group_id,group_evidence,sensor,image,label,source,licence,species_verified,negative_verified,is_full_scene`
Option : `area_ha` (empreinte réelle pour FP/ha).
`image/label` sont relatifs à DATA_ROOT, `sensor` = satellite ou drone, booléens = true/false.
Un manifeste drone seul est accepté; le notebook n'entraîne que les domaines effectivement présents.
`group_id` est GLOBAL : même parcelle/scène/vol et toutes ses variantes, même entre capteurs → même groupe.
Si plusieurs vols partagent une parcelle, grouper la parcelle; un timestamp photo distinct n'est pas un vol indépendant.
`group_evidence` désigne la preuve (journal de vol, correspondance photo source, identité parcelle).
`species_verified=true` est requis pour une scène positive; pour une scène négative, `negative_verified=true` suffit.
Un label vide signifie négatif seulement si absence d'oliviers vérifiée et `negative_verified=true`.
Ne jamais convertir des arbres d'espèce inconnue en Olive_Tree ou en négatifs.
Ne pas inventer des groupes d'après le numéro de tuile. Récupérer la provenance avant usage scientifique.
Chaque partition exige des scènes positives, et validation/test exigent aussi des négatifs vérifiés
dans chaque domaine. Sans eux, le notebook s'arrête explicitement au lieu de présenter un score incomplet
comme preuve de précision.

Contrôle des débordements : audit du nombre de boîtes puis échec par défaut. Après inspection,
CLIP_BOXES=True coupe les coordonnées aux bords et conserve la partie visible; boîte sans aire → erreur.
Les débordements doivent être audités, pas ignorés.
""")
    code(Path("notebooks/olive_colab_pipeline.py").read_text(encoding="utf-8"))
    code("""RUN_ID = 'olive-v1'  # change for new data/config; same ID only to resume unchanged training
MANIFEST = DATA_ROOT / 'manifest.csv'
# The small provenance CSV may instead live on Drive; downloaded images stay in /content.
OUT = Path('/content/drive/MyDrive/OliveSmart/results') / RUN_ID
TILES = Path('/content') / (RUN_ID + '-tiles')
EPOCHS = 100
BATCH = 4  # same for all models; reduce for ALL models on T4 if OOM
MODELS = ['yolo11s']  # optional benchmark: add 'yolo11m', 'rtdetr-l' or 'yolo12s' on a new run
SEED = 42
CLIP_BOXES = False
RESUME = False
rows, audit = read_manifest(MANIFEST, DATA_ROOT, CLIP_BOXES)
split = grouped_split(rows, SEED)
sizes = split_sizes(split)
print(json.dumps(sizes, indent=2))
from google.colab import drive
drive.mount('/content/drive')  # YOUR Drive keeps checkpoints/results across runtime resets
OUT.mkdir(parents=True, exist_ok=True)
fingerprint = {'manifest_sha256': sha256(MANIFEST), 'seed': SEED, 'models': MODELS,
               'epochs': EPOCHS, 'batch': BATCH, 'clip': CLIP_BOXES,
               'images': [[r['scene_id'], r['image_sha256'], r['label_sha256']] for r in rows]}
lock = OUT / 'input_lock.json'
if lock.exists() and (not RESUME or json.loads(lock.read_text()) != fingerprint):
    raise RuntimeError("Existing run: use a new RUN_ID or RESUME=True with identical data/config")
write_json(lock, fingerprint)
write_json(OUT / 'label_audit.json', audit)
write_json(OUT / 'split_sizes.json', sizes)
write_json(OUT / 'split_manifest.json', split)
if TILES.exists():
    raise RuntimeError("Local tiles already exist. Use a new tile path or inspect/remove ONLY that generated directory.")
tile_dataset(split, TILES)
""")
    md("""    Les téléchargements publics ne créent pas automatiquement un manifeste fiable.
    Sans provenance parcelle/vol et scènes négatives vérifiées dans chaque domaine évalué,
    la validation s'arrête : aucun AP/mAP/MAE ni « meilleur modèle » n'est inventé. Un entraînement drone
    seul est accepté avec un manifeste complet drone; satellite n'est ni requis ni impliqué.
Les archives et les tuiles dans `/content` disparaissent avec l'environnement Colab :
les retélécharger après interruption et conserver seulement manifeste/checkpoints/exports dans Drive.
""")
    md("""    ## Entraînement et choix calculé, par domaine disponible
YOLO11s est la référence. Si d'autres architectures sont activées, elles utilisent les mêmes
scènes/splits/epochs/batch/seed. Initialisation officielle COCO autorisée, aucun jeu générique ajouté.
Comparaison sur validation : image complète, tuiles 640, deux échelles 640/960.
Seuil choisi sur validation par F1 puis MAE; sélection modèle/mode par mAP50-95 puis MAE/FP/latence.
Le test groupé est évalué **une fois pour le choix validation**. Ne pas retoucher à partir du test.
Les métriques AP50/mAP50-95 sont calculées sur scènes originales après NMS; protocole 101 points explicite,
pas le protocole COCO aire/maxDet. MAE est par scène, pas par tuile. Négatifs contrôlés requis; FP/ha est null si empreinte inconnue.
Courbes/loss Ultralytics dans `runs/*`; elles utilisent des tuiles et ne remplacent pas l'évaluation par scène.
Pas de promesse de gains par nombre d'époques, attention ou multi-échelle.
""")
    code("""if not torch.cuda.is_available():
    raise RuntimeError("GPU REQUIRED for training: Runtime > Change runtime type > T4 GPU, then rerun "
                       "from the install cell. No CPU/local training fallback.")
comparison, winners = benchmark(split, TILES, OUT, MODELS, EPOCHS, BATCH, SEED, RESUME)
import pandas as pd
display(pd.DataFrame(comparison).drop(columns=['weights', 'warning']))
display(pd.DataFrame(winners).T)
print('Export:', OUT / 'models', 'Plots:', OUT / 'runs')
""")
    md("""## Vidéo drone et santé — limites explicites
Vidéo : ByteTrack vs BoT-SORT (GMC sparseOptFlow par défaut) sur clips de test avec groupes exclus du training.
Créer `videos.json` : objets `path,group_id,group_evidence,partition:"test",unique_olive_count` (dernier facultatif).
Sans annotations, seulement IDs/temps mesurés; aucun MAE/HOTA/IDF1 inventé. Un ID fragmenté peut surcompter.
Le tracker RANSAC actuel est un pipeline différent : installer manuellement le code dans Colab et fournir
`APP_CODE_DIR` utilisant les mêmes clips/poids; seuil fixe 0.16 et imgsz 576 pour ce benchmark vidéo.
L'application ajoute des filtres couleur : comparaison de pipelines, pas une ablation des trackers seuls.
Pas de transfert automatique.
L'orthomosaïque géoréférencée reste une alternative pour éviter le recompte lors de mouvements/revisites.

Santé : **non entraînée par défaut**. Les pseudo-étiquettes ExG/GCC sont interdites.
L'étape optionnelle exige un CSV de couronnes de Zenodo 8144164 avec colonnes :
`crown_id,image,class_name,group_id,group_evidence,label_evidence,field_verified,scope,source,licence`.
`scope=crown`, `field_verified=true`; les classes doivent décrire les vraies étiquettes disponibles
(ne pas inventer stress/sain à partir de Verticillium). Groupe global, même partition que le détecteur
pour les groupes partagés; chaque classe dans train/val/test. Elle exporte poids, matrice de confusion,
accuracy/balanced accuracy et provenance. Pas de déploiement clinique automatique.
Aucune classe sain/stress/maladie ne se déduit
d'une photo de feuille ou d'un seuil de vert. Sans ces labels, ne lancer aucun classifieur sanitaire.
""")
    code("""VIDEO_MANIFEST = None  # path to your annotated held-out videos.json
APP_CODE_DIR = None  # manual copy of the 4 corrected application modules, if you want RANSAC comparison
if VIDEO_MANIFEST:
    videos = json.loads(Path(VIDEO_MANIFEST).read_text())
    forbidden = {r['group_id'] for p in ('train', 'val') for r in split[p]}
    if any(v.get('group_id') in forbidden for v in videos):
        raise ValueError('Video group overlaps training/validation')
    ransac = make_ransac_runner(APP_CODE_DIR, OUT/'models/config.json') if APP_CODE_DIR else None
    if not ransac:
        print('RANSAC comparison NOT RUN: corrected application modules not supplied manually.')
    video_results = video_benchmark(VIDEO_MANIFEST, OUT/'models/drone/best.pt', OUT/'video_metrics.json',
                                    ransac_runner=ransac, architecture=winners['drone']['architecture'])
    display(pd.DataFrame(video_results))
else:
    print('Video benchmark NOT RUN: no held-out video manifest; no validated unique count.')
HEALTH_MANIFEST = None  # your verified crown-level CSV; disabled without field evidence
if HEALTH_MANIFEST:
    display(train_health_classifier(HEALTH_MANIFEST, DATA_ROOT, OUT/'supervised_health', split, EPOCHS, SEED))
else:
    print('Health training NOT RUN: no verified crown-level field labels.')
""")
    md("""## Déploiement manuel et vraie portée des résultats
Copier le dossier `models` exporté (poids + metrics.json + model_card + config.json) dans le projet local,
définir `OLIVESMART_MODEL_CONFIG` vers config.json puis redémarrer Python et Spring.
L'application vérifie domaine/classe/hash/version du checkpoint; pas de repli vers COCO, demo ou arbres simulés.
Le panneau de métriques lit les fichiers, sans valeurs fabriquées.
**Ces chiffres évaluent le détecteur Colab, pas les filtres morphologiques ni le tracker custom de l'application.**
Retester le pipeline complet sur scènes indépendantes marocaines avant usage opérationnel.
Latence T4 ≠ latence CPU. Pas de diagnostic santé validé. La limite satellite actuelle est 7×7 tuiles :
parcelle trop grande ou image indisponible → erreur, pas « 0 arbre » réussi.
""")
    md("""## Entraînement de test (smoke run) OTD — NON indépendant
Optionnel et séparé du benchmark ci-dessus. Exige un **GPU T4** et d'avoir exécuté l'installation,
les fonctions de collecte et la cellule des chemins (`DATA_ROOT`, `CACHE`). Télécharge seulement les originaux
annotés OTD (~309 Mo : train_original, valid, test; images 960×640, une classe), jamais `train.zip` augmenté.
Limites : les partitions éditeur partagent les mêmes jours/vols de capture, la source nomme la classe « tree »
sans préciser l'espèce et ne fournit aucun négatif vérifié. AP50, mAP50-95 et MAE seront **optimistes** et ne sont
**pas** une évaluation indépendante d'oliviers; les faux positifs sur négatifs restent `null` (non mesurables).
Le seuil de comptage est choisi sur valid puis appliqué une seule fois au test.
Poids, courbes et `smoke_card.json` vont dans `MyDrive/OliveSmart/smoke/<SMOKE_RUN>`; ils ne sont **pas**
installés dans l'application. Après une interruption, relancer cette cellule avec le même `SMOKE_RUN`.
Si l'autorisation Drive échoue, `SMOKE_SAVE_TO_DRIVE = False` écrit dans `/content/OliveSmart/smoke` :
ce dossier est perdu si Colab supprime l'environnement, copiez-le ensuite vers votre Drive.
""")
    code("""if not torch.cuda.is_available():
    raise RuntimeError("GPU REQUIRED for training: Runtime > Change runtime type > T4 GPU, then rerun "
                       "from the install cell. No CPU/local training fallback.")
import json
from ultralytics import YOLO
SMOKE_RUN = 'otd-smoke-v1'  # same name resumes; use a new name for a new configuration
SMOKE_EPOCHS, SMOKE_IMGSZ, SMOKE_BATCH, SMOKE_SEED = 50, 960, 8, 42
SMOKE_SAVE_TO_DRIVE = True  # False: /content only, lost if Colab deletes the runtime
for archive in download_otd_originals(CACHE):
    extract_source_archive(archive, DATA_ROOT / 'OTD' / archive.stem)
smoke = build_otd_smoke_dataset(DATA_ROOT / 'OTD', DATA_ROOT / 'smoke')
print(json.dumps(smoke, indent=2))
if SMOKE_SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')  # YOUR Drive keeps weights across runtime resets
    SMOKE_OUT = Path('/content/drive/MyDrive/OliveSmart/smoke')
else:
    SMOKE_OUT = Path('/content/OliveSmart/smoke')
    print('WARNING: results stay in', SMOKE_OUT, 'and are lost if Colab deletes the runtime. To keep them, '
          'mount Drive then copy run_dir to /content/drive/MyDrive/OliveSmart/smoke.')
run_dir = SMOKE_OUT / SMOKE_RUN
card_path, last, best = run_dir / 'smoke_card.json', run_dir / 'weights/last.pt', run_dir / 'weights/best.pt'
if card_path.is_file():
    print('Smoke run already finished; card preserved:', card_path)
else:
    if last.is_file() and torch.load(last, map_location='cpu', weights_only=False).get('optimizer') is not None:
        YOLO(str(last)).train(resume=True)
    elif not best.is_file():
        YOLO('yolo11s.pt').train(data=smoke['data_yaml'], epochs=SMOKE_EPOCHS, imgsz=SMOKE_IMGSZ,
                                 batch=SMOKE_BATCH, seed=SMOKE_SEED, deterministic=True, patience=15,
                                 project=str(SMOKE_OUT), name=SMOKE_RUN, exist_ok=True,
                                 save_period=5, plots=True, workers=2)
    model = YOLO(str(best))
    detection = {}
    for part in ('val', 'test'):
        result = model.val(data=smoke['data_yaml'], split=part, imgsz=SMOKE_IMGSZ, batch=SMOKE_BATCH,
                           project=str(run_dir), name='eval_' + part, exist_ok=True)
        detection[part] = {'AP50': float(result.box.map50), 'mAP50_95': float(result.box.map),
                           'precision': float(result.box.mp), 'recall': float(result.box.mr),
                           'images': smoke['splits'][part]['images'], 'boxes': smoke['splits'][part]['boxes']}

    def per_image_confidences(part):
        folder = Path(smoke['splits'][part]['path'])
        rows = []
        for image in sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')):
            label = folder.parent / 'labels' / (image.stem + '.txt')
            truth = sum(1 for line in label.read_text().splitlines() if line.strip())
            found = model.predict(str(image), imgsz=SMOKE_IMGSZ, conf=0.05, verbose=False)[0]
            rows.append((truth, found.boxes.conf.cpu().tolist()))
        return rows

    def count_mae(rows, threshold):
        return sum(abs(truth - sum(c >= threshold for c in confs)) for truth, confs in rows) / len(rows)

    val_rows, test_rows = per_image_confidences('val'), per_image_confidences('test')
    threshold = min((round(0.05 * i, 2) for i in range(1, 20)), key=lambda t: (count_mae(val_rows, t), t))
    card = {'run': SMOKE_RUN, 'weights': str(best), 'gpu': torch.cuda.get_device_name(0),
            'config': {'model': 'yolo11s.pt (COCO init)', 'epochs_requested': SMOKE_EPOCHS,
                       'imgsz': SMOKE_IMGSZ, 'batch': SMOKE_BATCH, 'seed': SMOKE_SEED},
            'dataset': smoke, 'detection_metrics': detection,
            'count_threshold_selected_on_val': threshold,
            'count_MAE_per_image': {'val': count_mae(val_rows, threshold), 'test': count_mae(test_rows, threshold)},
            'false_positives_on_verified_negatives': None, 'independent_evaluation': False,
            'deployed_to_application': False, 'warning': smoke['warning']}
    card_path.write_text(json.dumps(card, indent=2))
print(card_path.read_text())
""")
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"}, "colab": {"name": "OliveSmart_reliable_colab.ipynb"},
        "accelerator": "GPU"}, "cells": cells}
    for i, cell in enumerate(cells):
        cell["id"] = f"olive-{i:03}"
    Path("notebooks/OliveSmart_reliable_colab.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    generate()
