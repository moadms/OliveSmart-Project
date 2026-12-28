# OliveSmart — inventaire d'oliviers satellite et drone

Interface cartographique et détection de couronnes. **La comparaison Kaggle sur
GPU T4 est terminée ; le YOLO11n retenu est intégré comme détecteur expérimental
de la classe générique `tree` sur image drone.** Un détecteur satellite YOLO11s
(entraîné sur Kaggle, évalué sur de vraies tuiles Esri d'une ferme de Meknès)
est actif pour l'analyse de parcelle. Il n'existe pas
de garantie de comptage exact, d'absence de faux positifs ou de diagnostic santé.

## Architecture réellement exécutée

| Composant | Technologie / lancement | Port |
|---|---|---|
| UI | HTML + JavaScript + Leaflet, `node frontend-react\server.js` | 3000 |
| Passerelle | Spring Boot 3.2.4, Java 17+, WebClient | 8080 |
| API IA | Python `http.server.ThreadingHTTPServer`, PyTorch/Ultralytics | 8000 |
| Entraînement | Notebook autonome dans **votre** compte Colab ou Kaggle, GPU requis | Cloud |

Le dossier nommé `frontend-react` ne constitue pas une application React compilée.
L'API Python n'est pas FastAPI. Aucune attention personnalisée ni fusion
Sentinel-2 n'est démontrée dans ce pipeline actif.

Satellite : UI → `/api/v1/parcelles/analyser` → Python `/api/v1/analyze-parcel`.
L'UI peut joindre directement Python si Spring est indisponible, **jamais
remplacer l'analyse par une base statique**. Image drone et vidéo appellent
respectivement `/api/v1/analyze-image` et `/api/v1/track-video-frame` sur Python.
La copie HTML servie par Spring suit les mêmes règles.

Image expérimentale : UI → routes same-origin `/api/v1/experimental/*` →
Spring Boot → API Python → registre de modèles → YOLO11n. Le serveur Node
ne relaie que les deux routes expérimentales autorisées, sans cookies ni
identifiants du navigateur. La copie HTML Spring appelle directement sa
propre passerelle ; il n'y a **aucun repli direct vers Python** pour cette voie.

La détection satellite utilise des tuiles Esri, le checkpoint YOLO11s satellite
`models/satellite/` (agrandissement bicubique puis tuiles 640 px) et un proxy
couleur ExG pour la santé, sans filtre morphologique ni repli heuristique. Le
drone utilise un checkpoint distinct, des filtres et un
tracker custom Optical Flow/RANSAC + IoU/Kalman, **pas BoT-SORT** malgré certains
anciens intitulés. Les identités peuvent fragmenter avec mouvement/revisite :
le cumul d'IDs n'est pas un comptage terrain validé. Une orthomosaïque
géoréférencée constitue une alternative à comparer.

### Échecs explicites, couverture et santé

* Python indisponible / poids non déployés : erreur HTTP, pas d'arbres simulés.
  Le repli `buildRichMoroccanOrchard` et le scénario synthétique `PROF_EXACT_9`
  ne produisent plus de résultat API. Aucun mode démo automatique.
* Satellite : passe simple jusqu'à **7 colonnes × 7 lignes** au zoom z19, avec
  **auto-subdivision jusqu'à 16 × 16 tuiles** (~1,2 × 1,2 km) via `plan_parcel_coverage`.
  Au-delà de 16 × 16, la zone est **refusée**, pas tronquée : HTTP 422, `NOT_ANALYZED`,
  dimensions demandées dans `coverage`. Si Esri ne sert qu'une tuile « Map data not yet
  available » en z19 (cas de Meknès), toute la parcelle est analysée en **z18**
  (~0,50 m/px) et `coverage.fallbackFromZoom`/`fallbackReason` l'indiquent. Une
  tuile absente/inutilisable aux deux zooms donne `NOT_COVERED`.
* Un résultat `COMPLETE` avec zéro détection ne prouve pas l'absence d'oliviers.
  Le zoom ne garantit ni date d'acquisition, ni résolution native, ni précision GPS.
* Les états hérités SAIN/STRESS/SUSPECT sont des **proxies RGB ExG/GCC**.
  Ils ne mesurent ni maladie, ni stress hydrique au sol. Les anciens poids
  sanitaires sans provenance vérifiée ne sont pas chargés. Le score de
  détection est séparé du proxy santé; aucun risque pathologique chiffré n'est affiché.
* Les graphiques/valeurs historiques non vérifiés sont masqués dans l'UI.
  Le panneau « métriques » et l'endpoint Spring lisent les exports réels
  Python; fichiers absents → indisponible, sans valeurs codées en dur.
* Les entrées rapport, synthèse et présentation sont retirées de l'interface.
  Les documents historiques sur disque sont conservés. Le lien Colab télécharge
  désormais le notebook fiable, identique sur les serveurs Node et Spring.
* La disponibilité est affichée **par domaine** au chargement. Sans checkpoint
  satellite, le bouton satellite est désactivé et « Analyser une image drone »
  mène au mode utilisable. Un modèle drone ne remplace jamais le modèle satellite.
  Les erreurs `MODEL_UNAVAILABLE` conservent leur cause dans Spring; elles ne
  déclenchent pas un second appel inutile. Une erreur image efface les anciens
  résultats et affiche « Non analysé », pas « 0 oliviers ».

## Notebook Colab à utiliser

**[`notebooks/OliveSmart_reliable_colab.ipynb`](notebooks/OliveSmart_reliable_colab.ipynb)**,
autonome et sans sorties d'entraînement préremplies. Les anciens notebooks
`olive_tree_*training_colab*.ipynb` restent historiques : ne pas reprendre leurs
splits de tuiles ni leurs pseudo-étiquettes sanitaires pour une validation indépendante.

1. Télécharger ce `.ipynb` puis ouvrir [Google Colab](https://colab.research.google.com).
   Choisir **Fichier → Importer le notebook**. Autre possibilité : déposer
   personnellement le notebook dans Drive puis « Ouvrir avec Google Colaboratory ».
2. Collecte/audit : un runtime **processeur (CPU)** suffit. Entraînement :
   **Exécution → Modifier le type d'exécution → GPU T4**. Sans GPU attribué,
   la cellule d'entraînement s'arrête. Une T4 n'est pas garantie par l'offre gratuite.
3. Exécuter l'installation. **Votre** Drive est monté par la cellule du manifeste,
   juste avant d'écrire les poids et résultats.
   Les archives originales OTD annotées (environ 2 Gio d'espace libre requis, pas les
   ~71,7 Go de vols bruts) sont téléchargées directement par le notebook
   dans `/content/OliveSmart` : **pas de téléchargement volumineux sur le PC**.
   Mendeley (Meknès) peut refuser les IP Colab : le notebook l'indique explicitement ;
   désactiver alors `DOWNLOAD_MENDELEY_1X1` ou déposer vous-même les 46 originaux.
   Les autres sources sont optionnelles. Fournir `manifest.csv` avec la provenance
   réelle et des images satellite/négatives vérifiées avant validation.
   Le manifeste, petit, peut rester sur Drive; les images restent sur le disque Colab.
4. Renseigner le manifeste, vérifier les labels et lancer les cellules dans l'ordre.
   Défaut : **100 époques**, patience 20, seed 42, batch 4,
   YOLO11s (YOLO11m, RT-DETR-l et YOLO12s en option). Même budget/configuration
   de données pour les modèles comparés. En cas de manque de VRAM, réduire le batch
   et utiliser un nouveau RUN_ID. Ne pas considérer plus d'époques comme une garantie.
5. Les runs/poids/courbes sont sauvegardés dans Drive. Après interruption,
   reprendre avec **mêmes données/config/RUN_ID et RESUME=True**; `last.pt`
   reprend un run interrompu, un run terminé est réutilisé. Ne pas modifier
   les données d'un run existant. Le notebook vérifie hashes/configuration.
   Les fichiers temporaires `/content` sont perdus si Colab supprime le runtime :
   relancer les téléchargements puis reconstruire les tuiles avant reprise.
6. Copier le dossier `results/<RUN_ID>/models` dans le projet après entraînement
   et examen des métriques. La présence de `best.pt` ne suffit pas pour conclure
   à une meilleure performance ou valider le pipeline déployé.

### Données : oliviers uniquement, provenance avant volume

| Source | Contenu décrit | Conditions |
|---|---|---|
| [OTD Zenodo 13121962](https://zenodo.org/records/13121962) | UAV : 1 338 originales train + 385 val + 202 test | CC BY 4.0. `train_original.zip`, pas les augmentations en val/test; groupe au niveau vol/parcelle |
| [OliveTreeCrownsDb v3](https://data.mendeley.com/datasets/xym8rd2srf/3) | Meknès : 46 photos originales 1x1 et 46 labels YOLO appariés | CC BY 4.0; EXIF RTK d'une mission sur une seule ferme, aucun site externe |
| [AgML olive_tree_crown_detection](https://huggingface.co/datasets/Project-AgML/olive_tree_crown_detection) | 5 842 tuiles / 66 950 boîtes décrites | Dérivé Meknès; pas de groupe fourni, ne pas inventer l'indépendance |
| `datasets/atlas_oliva_hybrid_dataset.zip` | 25 images satellite et 115 drone; 140 fichiers de labels non vides | Pas de manifeste parcelle/vol ni de scènes négatives identifiées; ne suffit pas pour le benchmark |
| [Zenodo 8144164](https://zenodo.org/records/8144164) | Santé Verticillium UAV olivier, Grèce, environ 4,45 Go | Vérifier étiquettes réelles au niveau couronne; **pas intégré comme classifieur entraîné** |
| [SPADE OC2, Zenodo 21510492](https://zenodo.org/records/21510492) | 21 tuiles d'orthomosaïque UAV, 482 polygones publisher `plant` | CC BY 4.0; un site/vol; TIFF 7 canaux uint16, premier triplet utilisé comme RGB et les autres ignorés (ordre spectral non nommé); holdout drone descriptif, jamais négatif quand non annoté |
| [Puglia olive tree detection](https://github.com/rcilli2/olive_tree_detection_puglia) | Orthophotos aériennes RGB à 0,2 m/px et polygones | Espèce olivier annoncée, mais aucun fichier de licence trouvé; pas une image Esri satellite et pas redistribué/intégré sans clarification des droits |

Roboflow : workspace/projet/version et clé saisie dans votre Colab; Kaggle :
votre `kaggle.json` privé et un jeu **olivier** vérifié; HF/Zenodo/Drive :
sources optionnelles, contrôle d'espace libre et téléchargement reprenable.
Ne pas enregistrer des clés dans le notebook, Git ou les exports. Aucun jeu
générique d'arbres n'est autorisé comme jeu d'entraînement; les checkpoints
officiels COCO servent uniquement d'initialisation avant ajustement olivier.
Les négatifs contrôlés (routes, sol nu, toits) restent indispensables.
Un arbre d'espèce inconnue ne devient ni positif olive ni négatif par supposition.

Aucun jeu marocain satellite public avec labels par couronne, ni jeu vidéo/MOT
d'oliviers, n'a été confirmé. SPADE ne contient pas de séquences vidéo. Le candidat
Puglia est une orthophoto aérienne à résolution plus fine et sa licence est absente;
il ne valide donc pas l'analyse sur tuiles Esri et son utilisation est bloquée en
attendant l'autorisation des auteurs. Collecter des tuiles satellite marocaines
annotées indépendamment; ne pas annoncer une validation marocaine à partir de jeux
grecs ou de tuiles issues de 46 photos.

### Collection locale et préparation Colab

Le collecteur `notebooks/olive_data_preparation.py` rassemble les **originales**
OTD (`train_original`, `valid`, `test`, environ 309 Mo compressés, checksums
éditeur contrôlés) et l'archive du projet. Pas de `train.zip` augmenté, pas de
transfert vers Google et pas d'entraînement local :

```powershell
python -c "from notebooks.olive_data_preparation import collect_training_candidates; collect_training_candidates(r'dataset_extracted\training_sources', r'datasets\atlas_oliva_hybrid_dataset.zip')"
```

Le dossier produit contient les images/labels, `candidates.csv` et `audit.json`.
Il est ignoré par Git. L'audit calcule les boîtes hors image, labels absents,
labels vides et doublons de pixels décodés, même si l'encodage des fichiers diffère.
Les annotations originales ne sont pas modifiées. Un inventaire existant est
préservé : choisir une nouvelle destination pour une nouvelle collecte.

**Les candidats ne sont pas prêts à entraîner.** Compléter les groupes/preuves,
licences manquantes, vérifications d'espèce et de scène complète; contrôler les
négatifs, traiter les doublons et débordements, puis sauvegarder une copie validée
sous `manifest.csv`. Le collecteur ne transforme ni un label absent en négatif,
ni un split éditeur en groupe indépendant. Le notebook embarque le même audit.

Pour enrichir le domaine marocain, privilégier le dossier **1x1** de
OliveTreeCrownsDb, pas ses variantes 3x3/6x6/9x9 ajoutées comme nouvelles scènes.
Pour télécharger les 46 originales v3 (~390 Mo), vérifier leurs SHA-256 publiés
et ajouter leur audit à l'inventaire existant sans l'écraser :

```powershell
python -c "from notebooks.olive_data_preparation import download_mendeley_1x1; download_mendeley_1x1(r'dataset_extracted\training_sources\Meknes_1x1')"
python -c "from notebooks.olive_data_preparation import append_meknes_candidates; append_meknes_candidates(r'dataset_extracted\training_sources', r'dataset_extracted\training_sources\Meknes_1x1')"
```

Le notebook Colab réalise la même collecte dans le compte Google de l'utilisateur.
La source décrit une seule ferme : les 46 photos ne prouvent pas 46 parcelles
indépendantes. Le collecteur ajoute les lignes comme candidats sans remplir de
groupes ni déclarer de négatifs vérifiés. Son dossier « Images Without Crowns » fournit des **candidats
négatifs tuilés à vérifier et rattacher à leurs scènes sources**, pas un test
indépendant automatiquement validé. AgML en est un dérivé : ne pas compter deux
fois les mêmes données. Ces fichiers Meknès ne sont pas téléchargés par le
collecteur OTD.

### Adaptation exploratoire drone Meknès sur Kaggle

Le notebook [OliveSmart_meknes_adaptation_kaggle.ipynb](notebooks/OliveSmart_meknes_adaptation_kaggle.ipynb),
généré par `generate_meknes_notebook.py`, prépare une comparaison YOLO11n
ajusté depuis `n640_flight` / YOLO11s ajusté depuis COCO. Les annotations OTD
génériques ne sont **pas** ajoutées comme vérité olivier. Le modèle de
l'application reste inchangé tant que les résultats n'ont pas été examinés.
L'exécution privée est disponible sur
[Kaggle — adaptation Meknès GPU](https://www.kaggle.com/code/moadmoussaoui/olivesmart-meknes-adaptation-gpu),
avec la [préparation publique CPU](https://www.kaggle.com/code/moadmoussaoui/olivesmart-meknes-source-check)
comme entrée. L'état courant et les résultats calculés sont dans les logs/sorties
Kaggle, pas garantis par la présence du notebook dans le dépôt.

Les originaux publics ont été contrôlés par SHA-256 : **46 images, 6 373
annotations, 106 boîtes dépassant le bord**. L'intersection visible est
conservée et auditée. Les EXIF indiquent une mission du 27 avril 2021,
16:00:07–16:02:46. Le terrain numérique vient de `DEM_Meknas.txt` ;
`DEM_Meknas.tif` est une image RGB, pas un raster de hauteurs.

Le protocole conserve **un seul groupe de provenance**. Des empreintes nadir
estimées à partir des EXIF et du minimum du terrain, avec marges de hauteur
et de bord de 10 m, permettent **15 originaux d'entraînement / 3 de
validation / 28 exclus** avant tuilage. La correspondance des références
verticales n'est pas contrôlée par un relevé indépendant : ce découpage
réduit le risque de recouvrement, mais ne certifie pas l'indépendance.
Les 2 057 et 359 annotations de ces partitions sont des **instances par
image**, pas des nombres d'arbres uniques. Les garde-fous du notebook fiable
à cinq groupes restent inchangés ; ce protocole est volontairement distinct.

Deux crops « Images Without Crowns » sont rattachés aux parents de validation
et contrôlés contre leurs pixels et annotations. Les faux positifs mesurés
sur ces crops ne sont ni un test indépendant ni une évaluation contre toutes
les autres espèces. Le test externe, la santé, le satellite et le suivi vidéo
restent **non évalués**, jamais chiffrés à zéro.

La préparation CPU sur Kaggle utilise le lien officiel « Download All »
(~1,96 Go), car le téléchargement individuel y renvoie HTTP 403. Elle extrait
uniquement les 95 fichiers publics aux tailles/empreintes figées dans
`notebooks/meknes_source_manifest.json` et les constantes de préparation ;
aucune image locale privée n'est téléversée. Sa sortie
`Meknes_1x1_public_v3.zip` et la sortie du précédent notebook Kaggle servent
d'Inputs au notebook GPU. Sans bundle, l'archive officielle est téléchargée
directement depuis Kaggle ; tout échec ou changement d'empreinte arrête le travail.

Choisir **GPU T4 x2**, Internet activé ; une opération CUDA doit réussir
avant l'entraînement (GPU 0 utilisé). Les tuiles natives 960 px / pas 720 px
sont générées après la séparation. Les deux stratégies comparent ensuite
image entière et tuilage avec NMS globale : AP50, mAP50–95, F1, MAE/biais de
comptage par original, faux positifs sur les deux crops et latence mesurée.
La sélection et le seuil utilisent uniquement cette validation interne ;
aucun intervalle de confiance indépendant n'est inventé sur trois vues
qui se chevauchent entre elles. `best.pt`, `last.pt`, rapports et configuration
de reprise sont sauvegardés ; l'export final n'existe qu'après réussite.

**Résultats de la version 1 : exécution terminée en 21 min 34 s sur T4.**
Le [rapport conservé](evaluation/results/meknes_adaptation_v1.json) contient
les six configurations, leurs seuils et les comptes par original. Les métriques
ci-dessous portent sur les **trois mêmes photos de validation**, pas sur un test externe.

| Stratégie | Seuil | AP50 | mAP50–95 | F1 | MAE comptage/original |
|---|---|---|---|---|---|
| Ancien `n640_flight`, image entière | 0,10 | 0,0045 | 0,0011 | 0,0000 | 118,00 |
| Ancien `n640_flight`, tuilage 960 | 0,10 | 0,0176 | 0,0066 | 0,0363 | 74,00 |
| YOLO11n ajusté, tuilage 960 | 0,75 | 0,8992 | 0,5181 | 0,8708 | 9,67 |
| YOLO11s ajusté, tuilage 960 | 0,80 | 0,9325 | 0,5217 | 0,8754 | 9,33 |

Le notebook retient **YOLO11n ajusté + tuilage 960** : l'écart de F1 avec
YOLO11s est inférieur à 0,005, et sa latence médiane mesurée est plus faible
(1 009 contre 1 074 ms sur T4). YOLO11s reste légèrement meilleur en AP/F1 ;
la règle de sélection n'établit pas une supériorité statistique de YOLO11n.
Au seuil retenu, YOLO11n trouve 300 instances correctes, manque 59 annotations
et produit 30 faux positifs sur les photos positives. Les deux crops négatifs
ne déclenchent aucune boîte : cela ne signifie **pas** zéro faux positif partout.

Le checkpoint exporté a été téléchargé, son SHA-256 contrôlé et les métriques
recalculées depuis les prédictions sauvegardées. Sur CPU, `DJI_0385` reproduit
les 99 détections Kaggle pour 110 annotations. **La démo actuelle
`demo_drone_orthophoto.jpg` retourne toujours zéro** avec ce nouveau checkpoint
au seuil 0,75 (score maximal observé 0,0131). Elle n'a pas de vérité terrain
permettant d'interpréter ce zéro comme une absence d'oliviers.
Le problème de cette démo n'est donc pas déclaré corrigé ; le checkpoint
`6748759a4037da43d9c6b1a92d1261e87864b967c3b2c2ceb268229e937e9ea5`
n'a pas remplacé le modèle de l'application. Il est disponible comme **voie
expérimentale séparée** (section « Voie expérimentale `Olive_Tree` Meknès »).

### Contrat du manifeste et évaluation

Une ligne par **scène source complète**, annotations YOLO `0 cx cy w h`
(classe unique `Olive_Tree`). Champs :
`scene_id,group_id,group_evidence,sensor,image,label,source,licence,species_verified,negative_verified,is_full_scene`;
option `area_ha` réellement mesurée. `image/label` relatifs au dossier de données,
capteur `satellite` ou `drone`, booléens `true/false`.
Commencer avec le [modèle vide](notebooks/manifest_template.csv) et suivre la
[checklist du manifeste](notebooks/MANIFEST_CHECKLIST.md); le modèle n'inclut
aucune donnée ou provenance fictive.
Le groupe est **global aux capteurs**, aux vols d'une même parcelle et aux
variantes/redimensionnements. Pas de découpage aléatoire des tuiles.
Sans groupe/preuve : erreur explicite, pas de métrique scientifique.
`species_verified=true` est requis pour chaque scène positive; pour une scène
négative, `negative_verified=true` suffit et `species_verified` peut être
`false`. Un arbre d'espèce inconnue ne devient pas un positif olive.

Les groupes train/val/test sont créés **avant tuilage**, sans chevauchement de
groupes. Un run peut cibler un domaine seul (drone ou satellite); positifs dans
chaque partition et négatifs vérifiés en validation/test sont requis pour chaque
domaine entraîné. Les domaines absents ne sont pas simulés ni exportés.
Les boîtes dépassant l'image sont comptées puis refusées par défaut;
après inspection, `CLIP_BOXES=True` coupe à l'étendue visible, journalise le
nombre et refuse les boîtes sans aire. Ne pas ignorer les débordements connus
de l'archive ni prétendre que tous ses labels sont inutilisables.

Le benchmark compare plein cadre, tuiles 640 et double échelle 640/960.
Seuil de confiance choisi sur validation par F1 puis MAE; modèle/mode choisi
par mAP50-95, puis MAE, faux positifs et latence. Le test ne choisit pas le modèle.
Exports : AP50, mAP50-95, précision, rappel, F1, **MAE par scène** après NMS,
FP sur négatifs (par scène, par hectare si empreinte connue), latence,
tailles/groupes, hashes, versions, prédictions, model card et courbes.
AP = interpolation 101 points sur scènes originales : ce n'est pas le
protocole COCO aire/maxDet complet.

**Attention :** ces résultats évaluent le détecteur Colab, pas les filtres
morphologiques/tracking de l'application. Les exports le déclarent avec
`application_pipeline_evaluated=false`. Une validation terrain indépendante
et un test du pipeline déployé restent nécessaires. Latence T4 ≠ latence CPU.
Le notebook compare ByteTrack/BoT-SORT sur clips fournis; sans vérités d'identité,
pas de HOTA/IDF1. La comparaison au RANSAC actuel nécessite un adaptateur local
et les mêmes clips. La santé reste non entraînée sans labels terrain de couronnes.
Une étape supervisée optionnelle requiert le CSV `crown_id,image,class_name,group_id,
group_evidence,label_evidence,field_verified,scope,source,licence`, des couronnes
vérifiées (`scope=crown`, `field_verified=true`) et chaque classe dans les trois
partitions groupées. Elle exporte poids, matrice de confusion, accuracy/balanced
accuracy et provenance, sans déploiement clinique automatique.

## Installation locale et déploiement

Python **3.11+**, Java 17+ et Maven, Node.js. Les poids existants privés/non suivis
ou génériques ne sont pas présumés fiables, même si des `.pt` sont présents.

```powershell
python -m pip install -r requirements.txt
$env:OLIVESMART_MODEL_CONFIG = "$PWD\models\config.json"
python ai_engine_server.py
```

Le dossier `models` contient les exports et configurations par domaine; voir
`models/config.example.json`. Chemins relatifs au fichier config, domaine,
classes attendues, version et hash de poids évalués sont contrôlés. Pas de
recherche automatique de `yolo11s.pt` COCO ni de checkpoint d'un autre domaine.

### Modèle drone intégré (`otd-yolo11s-66bef53e1372`)

`models/config.json` + `models/drone/` contiennent un YOLO11s entraîné sur GPU T4
Colab (100 époques, imgsz 640, seed 42) sur OTD (Zenodo 13121962, UAV), split
train/valid/test **de l'éditeur** (1 338 / 385 / 202 images). Seuil 0,60 choisi
sur valid; résultats calculés sur test (202 images, 1 951 arbres), détails dans
`models/drone/eval/` :

| Modèle | AP50 | mAP50-95 | P | R | F1 | MAE comptage/image |
|---|---|---|---|---|---|---|
| YOLO11s historique (drone) | 0,985 | 0,844 | 0,959 | 0,953 | 0,956 | 0,59 (TP 1860, FP 79, FN 91) |
| Ancien `best.pt` (sha `c1c08587…`) | 0,002 | 0,001 | 0,007 | 0,012 | 0,008 | 4,51 |

Limites : indépendance parcelle/vol du split éditeur **non vérifiée** (pas de
métadonnées) ; aucune scène négative vérifiée, donc faux positifs sur négatifs
non mesurés ; métriques du détecteur seul (filtres et tracking de l'application
non évalués) ; ce modèle sert uniquement le domaine drone (le satellite a son
propre checkpoint, ci-dessous). L'ancien `best.pt` n'a peut-être pas
été conçu pour ces images UAV : la comparaison ne mesure que ce jeu de test.
Le checkpoint encode sa classe source sous le nom `item`; le mapping explicite
vers `Olive_Tree` dans `models/config.json` est hérité de l'interface et ne change
pas les poids. Il ne prouve pas l'espèce : OTD ne la confirme pas. Les scores du
split éditeur ne sont pas directement comparables à ceux du split par vols
du modèle Kaggle ci-dessous.

Limite observée sur le projet : l'appel réel `/api/v1/analyze-image` sur
`drone_0001.jpg` de l'archive locale, sans ROI, retourne **10 détections pour
101 annotations**. Ce contrôle ponctuel n'est pas un benchmark indépendant;
il confirme que les bons scores OTD ne garantissent pas le comptage local.
Aucun nouveau modèle amélioré n'est déclaré à partir de cette collecte seule.

### Modèle Kaggle intégré : `n640_flight` (expérimental)

Le checkpoint actif est `models/experimental_tree/n640_flight/best.pt`,
issu de la version 1 du notebook
[OliveSmart experiments GPU](https://www.kaggle.com/code/moadmoussaoui/olivesmart-experiments-gpu).
Les huit expériences ont terminé sur Tesla T4 ; la sélection utilise le F1
de validation, puis la latence GPU si l'écart de F1 est inférieur à 0,005.
Le YOLO11n retenu utilise **imgsz 640, confiance 0,40, NMS IoU 0,50,
max_det 3 000**, sans filtres ExG ni SAHI sur cette voie.

| Partition | Images | Vols déduits | AP50 | mAP50-95 | F1 | MAE comptage/image |
|---|---|---|---|---|---|---|
| Validation | 403 | 2 | 0,9567 | 0,7420 | 0,9396 | 0,8362 |
| Test | 359 | 2 | 0,9356 | 0,7759 | 0,9184 | 1,1226 |

L'entraînement utilise 1 163 images de 4 vols déduits. Les groupes sont
inférés des noms/horodatages DJI : **une ferme, une journée, indépendance
spatiale non prouvée**. AP est calculée par interpolation à 101 points,
pas par le protocole COCO complet aire/maxDet. Aucune scène négative vérifiée :
les faux positifs sur négatifs sont **non mesurés**, pas égaux à zéro.
La classe OTD est `tree`, sans confirmation d'espèce ; ces chiffres ne sont
ni une validation d'oliviers, ni un benchmark indépendant multi-sites.
La latence GPU exportée n'est pas celle de l'application locale sur CPU.

Le registre `models/experimental_tree/config.json` vérifie le SHA-256 du
checkpoint contre la configuration **et** la model card, la version, la
classe, les paramètres d'inférence et la cohérence des tailles/groupes.
`OLIVESMART_EXPERIMENTAL_TREE_CONFIG` peut désigner une autre configuration
expérimentale vérifiée. Le smoke run précédent (`best.pt`, `smoke_card.json`)
est conservé, mais n'est plus actif. Les exports Kaggle sont conservés sans
modification : `deployed_to_application: false` dans la card décrit l'état
**au moment de l'export**, pas l'état actuel du service.

Dans l'onglet image drone, **Essai Kaggle « tree » — image entière** affiche
des cadres cyan et les métadonnées/mesures du modèle. L'image entière est
analysée, **sans ROI**, avec redimensionnement par YOLO à 640 px ; un fichier
image importé est transmis sans redimensionnement préalable par l'UI.
Les anciens résultats olivier, santé et âge sont effacés pour éviter tout
mélange. Ce modèle n'est chargé ni par les routes satellite/drone normales,
ni par le suivi vidéo ; il ne rend pas le satellite disponible et ne fournit
aucun diagnostic de santé.

Contrats disponibles sur Spring (8080), Python (8000) et, par proxy, Node :
`GET /api/v1/experimental/tree-model` et
`POST /api/v1/experimental/tree-detection`, corps JSON `{"image_base64":"..."}`.
La réponse contient `EXPERIMENTAL_ONLY`, `label: tree`, des boîtes normalisées,
le hash/version du modèle et les avertissements. Entrée invalide → 400,
modèle/service absent → 503, réponse IA invalide → 502, délai passerelle
dépassé → 504 ; jamais un faux succès ou des arbres simulés.
Node limite le corps à 16 Mio et attend au plus 115 s ; Spring attend
110 s pour l'inférence ; l'UI attend 120 s. L'inférence expérimentale est
sérialisée dans chaque processus Python pour protéger le prédicteur partagé.

### Voie expérimentale `Olive_Tree` Meknès (`meknes_n640_tile960_v1`)

Le YOLO11n ajusté sur Meknès est servi **à côté** de `n640_flight`, sans le
remplacer : `models/experimental_olive/config.json` pointe vers
`meknes_n640_tile960_v1/best.pt` et sa `model_card.json` Kaggle d'origine.
Le registre refuse de charger le checkpoint si le SHA-256, la classe
`Olive_Tree`, le tag d'entraînement, l'absence de test indépendant ou le
protocole d'inférence évalué ne concordent pas. L'inférence reproduit ce
protocole : **tuiles natives de 960 px, pas de 720 px, redimensionnées à
640 px, prédiction à 0,001, NMS globale IoU 0,50 entre tuiles, puis seuil
0,75**. Une image plus petite que 960 px reste une seule tuile.
`OLIVESMART_EXPERIMENTAL_OLIVE_CONFIG` peut désigner une autre configuration.

Contrats (Python, Spring et proxy Node) :
`GET /api/v1/experimental/olive-model` et
`POST /api/v1/experimental/olive-detection`, corps `{"image_base64":"..."}`.
La réponse porte `label: Olive_Tree`, le nombre de tuiles, des boîtes
normalisées, les métriques de **validation intra-ferme** (`test: null`) et
les limites de la card. Spring rejette une réponse dont la classe, le domaine,
le mode de tuilage ou le statut d'indépendance diffère, et la voie `tree`
rejette toujours une classe `Olive_Tree` (pas de mélange de voies).
`class_is_verified_olive` reste `false` : les annotations viennent d'un
verger d'oliviers, mais la distinction avec d'autres espèces n'a pas été testée.

Dans l'onglet image drone, le bouton **Essai Kaggle Meknès « Olive_Tree » —
tuiles 960 px** dessine des cadres vert lime. Le sélecteur **Photo de
validation Meknès** charge `DJI_0385`, `DJI_0384` ou `DJI_0386` via
`/samples/meknes/…`, uniquement si OliveTreeCrownsDb v3 a été téléchargé dans
`dataset_extracted/training_sources/Meknes_1x1/images` (fichiers non suivis
par git ; liste blanche de ces trois noms). Les octets originaux sont envoyés
sans réencodage. Ces photos ont servi à choisir le seuil : les utiliser montre
le fonctionnement de l'intégration, **pas** une performance indépendante.

Vérification réelle locale (CPU, Ultralytics 8.4.51), via Node → Spring →
Python : 99 / 120 / 111 détections sur `DJI_0385` / `DJI_0384` / `DJI_0386`
(40 tuiles chacune, environ 10 s par photo), soit exactement les comptes
Kaggle. La démo `demo_drone_orthophoto.jpg` (640 px, une tuile) donne
toujours **0 détection**. Santé, satellite et suivi vidéo ne passent pas par
cette voie.

Dans deux autres terminaux :

```powershell
mvn -f springboot-microservice-olive\pom.xml spring-boot:run
node frontend-react\server.js
```

Ouvrir `http://localhost:3000` (ou `$env:PORT='3001'` avant Node si 3000 est occupé).
Le proxy Node lit `OLIVESMART_GATEWAY_URL` (défaut `http://127.0.0.1:8080`) ;
Spring lit `olivesmart.ai.service-url` (défaut `http://localhost:8000`).
Pour héberger ces services séparément, configurer leurs adresses côté serveur ;
l'UI expérimentale conserve des URLs relatives.
Le premier chargement du modèle drone sur CPU peut prendre environ une minute;
l'UI borne les requêtes de détection à deux minutes et affiche les erreurs.
`/health` vérifie seulement que le serveur Python
répond; `/api/v1/model-metrics` vérifie les fichiers de modèle/export par domaine.
`/api/v1/experimental/tree-model` vérifie séparément l'export Kaggle ;
la vérification des fichiers n'est pas un test de disponibilité GPU ni une
garantie d'inférence. Aucun entraînement n'est exécuté par les services locaux.
Le panneau « Actualiser les métriques » affiche les résultats disponibles même si
l'autre domaine est indisponible. L'API renvoie 503 si aucun export n'est vérifié.
Ultralytics est AGPL-3.0 : vérifier les obligations applicables à votre déploiement
et les licences de chaque jeu de données.

### Expérience drone v2 multi-résolution (Kaggle)

`notebooks/OliveSmart_drone_v2_kaggle.ipynb` compare deux initialisations
Meknès v1 après entraînement multi-résolution, avec dégradations simulant les
frames vidéo. Les seuils sont choisis uniquement sur la validation spatiale
interne Meknès (3 vues d'une ferme/mission). Le notebook réserve SPADE OC2
(Zenodo 21510492, CC BY 4.0) comme holdout externe d'une seule
orthomosaïque ; les tuiles sans annotations ne sont pas traitées comme
négatives. Les frames 480×320 sont simulées, donc aucune métrique de tracking
sur vidéo réelle n'est revendiquée. Le modèle exporté demeure expérimental et
n'est pas automatiquement activé dans l'application.

Pour régénérer le notebook depuis les helpers testés :

```powershell
py -3 generate_drone_v2_notebook.py
```

Il faut sélectionner un GPU dans Kaggle et lancer « Save Version → Save & Run
All ». Les fichiers locaux (notamment la vidéo utilisateur) ne sont pas
téléversés. Les résultats, le checkpoint et les limites sont enregistrés dans
`olive_drone_v2_results.zip`; garder une copie avant la fin de la session GPU.

Le run Kaggle version 3 a terminé sur Tesla T4. Le checkpoint retenu est
`v2_n_multires` (SHA-256
`413c2e9f425eec6a392ed1fa1ea4f067ad1a9351d7b84922aecb933917488af9`) et il
est enregistré dans `models/experimental_drone_v2/`. L'application le propose
dans l'onglet image drone comme **Essai Kaggle drone v2**; ce chemin est
strictement expérimental et distinct du détecteur actif et de l'ancien essai
Meknès à tuiles 960 px. Le protocole correspondant est 1440 px, stride 1080,
seuil 0.65. Les métadonnées et le SHA sont vérifiés au chargement.

Résultats affichés : sur 3 photos de validation Meknès (359 couronnes),
AP50 0.948, mAP50-95 0.574, F1 0.908, MAE 3.67 arbres/photo. Sur SPADE
(19 tuiles annotées, un site, labels publisher `plant` non vérifiés comme
oliviers), AP50 0.011, F1 0, MAE 25.26 objets/tuile. Ce transfert très faible
interdit de présenter v2 comme détecteur général d'oliviers. Les faux positifs
sur deux crops négatifs viennent de la même ferme; il n'existe pas de jeu de
négatifs indépendants. Les frames simulées ne sont pas une validation vidéo.

Les routes optionnelles sont
`GET /api/v1/experimental/drone-v2-model` et
`POST /api/v1/experimental/drone-v2-detection`; elles ne changent pas le
comportement par défaut. La validation indépendante reste à faire avec des
vidéos réelles annotées, des vols de plusieurs fermes et des négatifs difficiles.
Un passage sur la vidéo locale sans annotations peut servir d'inspection
qualitative seulement, pas de mesure d'exactitude.

En vidéo, le sélecteur **Détecteur vidéo → Drone v2 — expérimental** utilise
ce checkpoint pour chaque image entière, à 640 px et au seuil 0,45 choisi sur
des images vidéo simulées (différent du seuil 0,65 des photos tuilées). Le
mode standard reste disponible et l'API utilise celui-ci par défaut. Sur cinq
images non annotées de la vidéo fournie, le standard a proposé 2, 5, 2, 1 et
3 cadres, contre 8, 17, 19, 22 et 14 pour v2 : ce n'est pas une mesure de
précision. Les cadres sont affichés sur l'image effectivement analysée et non
sur une image ultérieure de la vidéo ; l'aperçu progresse donc par échantillons,
avec un délai de traitement. Le suivi par flux optique/IoU peut fragmenter les
identifiants : leur cumul n'est pas un nombre d'arbres vérifié. V2 ne démontre
ni l'espèce ni la santé, et sa faible performance sur SPADE reste une limite.

### Modèle satellite intégré (`sat-sat_A_otd-yolo11s-766ee95eb151`)

Aucun jeu public d'oliviers annotés sur imagerie Esri n'existe. Le détecteur est
donc un YOLO11s entraîné sur Kaggle (2 × Tesla T4, kernel privé
`olivesmart-satellite-gpu`, 70 époques, 4 424 s) avec des images **drone
dégradées en rendu satellite** (`notebooks/olive_satellite_sim.py` : couronnes
ramenées à 4–32 px, flou, compression, bruit, puis agrandissement ×2–×5).
**Aucun pixel Esri n'est utilisé pour l'entraînement.** Deux candidats :
`sat_A_otd` (OTD train+valid, 2 698 tuiles) et `sat_B_otd_meknes` (+ 1 111 tuiles
de 8 photos Meknès situées dans la zone d'entraînement). Régénérer le notebook :
`python generate_satellite_notebook.py`.

Évaluation sur de **vraies tuiles Esri z18** (0,496 m/px) de la ferme Meknès :
annotations drone RTK 2021 projetées puis recalées, zones validation et test
séparées spatialement. Appariement par distance au centre ≤ 1,5 m. Sélection
(modèle × agrandissement × seuil) sur la validation seule :
`sat_A_otd`, ×3, conf 0,01.

| Zone | Arbres annotés | Surface | P | R | F1 | AP (centre) | MAE/cellule 20 m | FP loin d'un arbre |
|---|---|---|---|---|---|---|---|---|
| Validation | 228 | 1,13 ha | 0,912 | 0,820 | 0,864 | 0,756 | 1,05 | 13 (11,5/ha) |
| Test | 248 | 1,28 ha | 0,792 | 0,613 | 0,691 | 0,502 | 2,95 | 28 (21,8/ha) |
| Référence DoG, test | 248 | 1,28 ha | 0,730 | 0,762 | 0,746 | 0,556 | 1,59 | 54 (42,1/ha) |

Lecture honnête : sur le test, le modèle **sous-compte** (biais −2,3 arbres par
cellule) et la référence DoG (taches couleur) fait mieux en F1, mais elle est
avantagée car le recalage des annotations a utilisé ces mêmes taches. L'AP50 IoU
(0,12 test) est faible car les boîtes 2021 ne correspondent pas à la taille des
couronnes visibles sur Esri ; la distance au centre est la mesure retenue.
La grille de seuils était d'abord tronquée à 0,05 ; elle a été étendue à 0,01
(et ×2 ajouté) **après** une première lecture du test : la sélection reste faite
sur la validation, mais le test a été vu deux fois. Une seule ferme, une seule
mission, date Esri inconnue : **pas un test indépendant multi-sites**. Les
parcelles z19 (Haouz) fonctionnent dans l'application mais **ne sont pas
mesurées**. Faux positifs sur scènes négatives contrôlées : non mesurés.
Validation simulée Kaggle (mAP50 0,932) : rendu synthétique, pas une mesure satellite.

`models/satellite/metrics.json` contient l'ensemble des valeurs, le SHA-256
(vérifié au chargement), le protocole d'inférence et les limites. Vérification
locale réelle via Node → Spring → Python : la zone test de Meknès (2×2 tuiles
z18, repli depuis z19) renvoie 343 détections en environ 3–8 s sur CPU ; la
parcelle par défaut Haouz (2×4 tuiles z19) en renvoie 97. Le tout premier appel
Meknès a renvoyé 358 détections, les suivants 343 : les tuiles servies par Esri
peuvent varier d'un appel à l'autre.

## Vérifications ciblées et maintenance du notebook

```powershell
python -m unittest discover -s tests -p "test_*.py"
node --test tests\test_frontend.js tests\test_frontend_server.js
mvn -f springboot-microservice-olive\pom.xml -Dtest=OliveDetectionServiceTest test
python generate_reliable_colab_notebook.py
```

Les helpers testables sont dans `notebooks/olive_colab_pipeline.py`; le générateur
les **embarque** dans le notebook, qui n'a donc pas besoin de cloner ce dépôt.
Les tests utilisent des données synthétiques uniquement comme fixtures de tests,
jamais comme résultats utilisateur. Ils ne remplacent ni un entraînement GPU
Colab ni une évaluation indépendante sur de vraies scènes.

Projet académique EMSI — Moad Moussaoui, Noussaire Benassou et Ibrahim Aboud, sous la
direction du Pr. Mohamed Lachgar. Documentation technique à jour :
[rapport architecture et latences](RAPPORT_TECHNIQUE_ARCHITECTURE_OLIVESMART.html) et
[manuscrit SoftwareX](articles/OliveSmart_SoftwareX/olivesmart_softwarex.tex).
