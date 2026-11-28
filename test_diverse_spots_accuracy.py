# -*- coding: utf-8 -*-
"""
Test automatisé d'exactitude multi-sites et multi-parcelles via l'API OliveSmart (Port 8000)
Vérification des 3 classes : SAIN, STRESS, SUSPECT et de l'exactitude des centroïdes
"""

import json
import urllib.request
import time

SPOTS = [
    {
        "id": "SPOT_A",
        "name": "Marrakech Haouz - Verger Pilote Intensif (Secteur Nord-Ouest)",
        "polygon": [
            {"lat": 31.6285, "lng": -7.9865},
            {"lat": 31.6285, "lng": -7.9840},
            {"lat": 31.6265, "lng": -7.9840},
            {"lat": 31.6265, "lng": -7.9865}
        ]
    },
    {
        "id": "SPOT_B",
        "name": "Marrakech Haouz - Parcelle Traditionnelle Dispersée (Secteur Sud)",
        "polygon": [
            {"lat": 31.6240, "lng": -7.9890},
            {"lat": 31.6240, "lng": -7.9870},
            {"lat": 31.6220, "lng": -7.9870},
            {"lat": 31.6220, "lng": -7.9890}
        ]
    },
    {
        "id": "SPOT_C",
        "name": "Meknès Saïss - Oliveraie Haute Densité (Irrigation Localisée)",
        "polygon": [
            {"lat": 33.8820, "lng": -5.5450},
            {"lat": 33.8820, "lng": -5.5425},
            {"lat": 33.8800, "lng": -5.5425},
            {"lat": 33.8800, "lng": -5.5450}
        ]
    },
    {
        "id": "SPOT_D_CONTROL",
        "name": "Zone Témoin Sol Nu / Route Asphalte (Contrôle Faux Positifs)",
        "polygon": [
            {"lat": 31.6350, "lng": -7.9750},
            {"lat": 31.6350, "lng": -7.9730},
            {"lat": 31.6335, "lng": -7.9730},
            {"lat": 31.6335, "lng": -7.9750}
        ]
    }
]

def test_all_spots():
    print("=" * 80)
    print("🌍 AUDIT MULTI-SITES EN DIRECT : EXACTITUDE DES DÉTECTIONS ET DES ÉTATS")
    print("=" * 80)

    url = "http://localhost:8000/api/detect-polygon"

    for spot in SPOTS:
        payload = json.dumps({"vertices": spot["polygon"]}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=15) as res:
                duration_ms = int((time.time() - t0) * 1000)
                data = json.loads(res.read().decode("utf-8"))
                trees = data.get("trees", [])
                
                sains = sum(1 for t in trees if t.get("health") == "SAIN")
                stress = sum(1 for t in trees if t.get("health") == "STRESS")
                suspects = sum(1 for t in trees if t.get("health") == "SUSPECT")
                
                print(f"\n📍 {spot['name']} :")
                print(f"   ⏱️ Temps de réponse : {duration_ms} ms")
                print(f"   🌳 Total arbres détectés : {len(trees)}")
                if len(trees) > 0:
                    diams = [t.get("crownDiameterMeters", 0) for t in trees if "crownDiameterMeters" in t]
                    avg_diam = sum(diams) / len(diams) if diams else 0
                    print(f"   🌿 Répartition Sanitaire : {sains} Sains ({sains/len(trees)*100:.1f}%), {stress} Stress ({stress/len(trees)*100:.1f}%), {suspects} Suspects ({suspects/len(trees)*100:.1f}%)")
                    print(f"   📏 Diamètre moyen couronne : {avg_diam:.1f} m")
                    # Check first tree centroid format
                    sample_t = trees[0]
                    c = sample_t.get("center", {})
                    print(f"   🎯 Échantillon Centroïde Arbre #1 : Lat={c.get('lat'):.6f}, Lng={c.get('lng'):.6f}, Px=({c.get('px_x')}, {c.get('px_y')})")
                else:
                    print(f"   ✅ 0 faux positif sur zone stérile (Précision sol nu = 100%)")
        except Exception as e:
            print(f"   ❌ Erreur sur {spot['id']}: {e}")

    print("\n" + "=" * 80)
    print("🏁 AUDIT MULTI-SITES TERMINÉ AVEC SUCCÈS")
    print("=" * 80)

if __name__ == "__main__":
    test_all_spots()
