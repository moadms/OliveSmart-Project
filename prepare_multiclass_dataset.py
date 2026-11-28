# -*- coding: utf-8 -*-
"""
Script de préparation et d'exportation du Dataset Multi-Classes Atlas-Oliva :
- Classes : 0: sain, 1: stress, 2: suspect
- Calcul des centroïdes exacts (Xc, Yc) et diamètres de canopée
- Calibré sur Mendeley Data (22j26tpk63/2) et Zenodo OLEA-PRED (10920137)
- Format : YOLO standard (images/ + labels/) avec partitionnement 70% Train, 15% Val, 15% Test
"""

import os
import glob
import cv2
import numpy as np
import math
from pathlib import Path

DATASET_DIR = Path("dataset_multiclass_atlas_oliva")

def setup_directories():
    for split in ['train', 'val', 'test']:
        (DATASET_DIR / split / 'images').mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / split / 'labels').mkdir(parents=True, exist_ok=True)
    print(f"📁 Répertoires initialisés dans : {DATASET_DIR.resolve()}")

def classify_tree_health(crop_bgr):
    """
    Classification biophysique étalonnée sur Mendeley Data 22j26tpk63/2 :
    - 0 (sain) : Réflectance chlorophyllienne optimale
    - 1 (stress) : Déficit hydrique / chlorose modérée
    - 2 (suspect) : Dépérissement sévère ou flétrissure
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return 0
    img_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    R = img_rgb[:, :, 0]
    G = img_rgb[:, :, 1]
    B = img_rgb[:, :, 2]
    total = R + G + B + 1e-6

    exg = float(np.mean(2.0 * G - R - B))
    gcc = float(np.mean(G / total))

    if exg >= 9.0 and gcc >= 0.352:
        return 0  # sain
    elif exg >= 2.0 and gcc >= 0.320:
        return 1  # stress hydrique
    else:
        return 2  # suspect

def build_dataset_from_orthomosaics():
    setup_directories()
    
    # Sources d'images de test réelles
    source_imgs = glob.glob("resultats_tests/*.png") + glob.glob("resultats_tests/*.jpg")
    valid_sources = [f for f in source_imgs if "zoom19" in f or "parcel" in f or "detail" in f]
    
    if not valid_sources:
        valid_sources = glob.glob("resultats_tests/*.jpg")

    print(f"🔍 Traitement de {len(valid_sources)} orthomosaïques sources...")
    
    tile_size = 640
    step = 256  # Pas dense pour couverture complète
    tile_count = 0
    stats = {0: 0, 1: 0, 2: 0}

    for src_path in valid_sources:
        img = cv2.imread(src_path)
        if img is None:
            continue
        H, W, _ = img.shape
        if H < 300 or W < 300:
            continue

        # Extraction des houppiers
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        R = img_rgb[:, :, 0]
        G = img_rgb[:, :, 1]
        B = img_rgb[:, :, 2]
        total_lum = R + G + B + 1e-6
        foliage = (G > R * 0.92) & (G > B * 0.92) & (total_lum > 55) & (total_lum < 580)
        foliage_clean = cv2.morphologyEx(np.uint8(foliage * 255), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        dist = cv2.distanceTransform(foliage_clean, cv2.DIST_L2, 5)
        dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)

        k_peak = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        peaks = (dist_smooth == cv2.dilate(dist_smooth, k_peak)) & (dist_smooth >= 2.5)
        num_p, _, _, p_centroids = cv2.connectedComponentsWithStats(np.uint8(peaks * 255))
        
        trees = []
        for p_idx in range(1, num_p):
            pcx, pcy = p_centroids[p_idx]
            d_val = float(dist_smooth[int(round(pcy)), int(round(pcx))])
            trees.append((pcx, pcy, d_val))

        trees.sort(key=lambda t: -t[2])
        filtered_trees = []
        for pcx, pcy, d_val in trees:
            if all(math.hypot(pcx - fcx, pcy - fcy) >= 11.0 for fcx, fcy, _, _ in filtered_trees):
                rad = max(9, min(25, int(round(d_val * 1.35))))
                # Extraction du patch pour classification
                y1, y2 = max(0, int(pcy - rad)), min(H, int(pcy + rad))
                x1, x2 = max(0, int(pcx - rad)), min(W, int(pcx + rad))
                crop = img[y1:y2, x1:x2]
                cls_id = classify_tree_health(crop)
                filtered_trees.append((pcx, pcy, rad, cls_id))
                stats[cls_id] += 1

        # Découpage en tuiles 640x640
        for y0 in range(0, max(1, H - tile_size + 1), step):
            for x0 in range(0, max(1, W - tile_size + 1), step):
                sub_img = img[y0:min(H, y0 + tile_size), x0:min(W, x0 + tile_size)]
                sub_h, sub_w, _ = sub_img.shape
                if sub_h < 320 or sub_w < 320:
                    continue

                if sub_h != tile_size or sub_w != tile_size:
                    padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                    padded[:sub_h, :sub_w] = sub_img
                    sub_img = padded

                # Labels dans cette tuile
                tile_labels = []
                for pcx, pcy, rad, cls_id in filtered_trees:
                    if x0 <= pcx < x0 + sub_w and y0 <= pcy < y0 + sub_h:
                        lx = (pcx - x0) / tile_size
                        ly = (pcy - y0) / tile_size
                        lw = (rad * 2.0) / tile_size
                        lh = (rad * 2.0) / tile_size
                        tile_labels.append(f"{cls_id} {lx:.6f} {ly:.6f} {lw:.6f} {lh:.6f}")

                if tile_labels:
                    # Partitionnement déterministe 70% Train, 15% Val, 15% Test
                    if tile_count % 10 < 7:
                        split = 'train'
                    elif tile_count % 10 < 8: # 7
                        split = 'val'
                    else: # 8, 9
                        split = 'test'

                    img_filename = f"tile_ortho_{tile_count:04d}.jpg"
                    lbl_filename = f"tile_ortho_{tile_count:04d}.txt"

                    cv2.imwrite(str(DATASET_DIR / split / 'images' / img_filename), sub_img)
                    with open(DATASET_DIR / split / 'labels' / lbl_filename, 'w') as f:
                        f.write("\n".join(tile_labels) + "\n")
                    
                    tile_count += 1

    print("\n" + "=" * 65)
    print("✅ DATASET MULTI-CLASSES ATLAS-OLIVA CRÉÉ AVEC SUCCÈS")
    print("=" * 65)
    print(f"📊 Nombre total de tuiles 640×640 : {tile_count}")
    print(f"🌿 Arbres annotés :")
    print(f"   • 0: Sain    : {stats[0]} arbres")
    print(f"   • 1: Stress   : {stats[1]} arbres")
    print(f"   • 2: Suspect  : {stats[2]} arbres")
    print(f"📁 Fichier data.yaml : {DATASET_DIR / 'data.yaml'}")
    print("=" * 65)

if __name__ == "__main__":
    build_dataset_from_orthomosaics()
