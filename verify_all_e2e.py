# -*- coding: utf-8 -*-
"""
Vérification End-to-End Complète (Step 5) :
1. Carte Satellite (4 spots via :8080 Spring Boot & :8000 Python IA, numérotation #1..#N, incertitudes, sol nu = 0)
2. Image Drone / Orthophoto réelle (/api/v1/analyze-image + contrôle sol nu = 0)
3. Vidéo Drone en mouvement (/api/v1/track-video-frame avec BoT-SORT + Optical Flow, anti-double comptage)
"""

import base64
import json
import math
import os
import time
import urllib.request
import cv2
import numpy as np

from detect_any_polygon import fetch_tile, lat_lng_to_tile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "resultats_tests")
os.makedirs(OUT_DIR, exist_ok=True)


def http_get_json(url, timeout=15):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_post_json(url, payload, timeout=45):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        elapsed_ms = int((time.time() - t0) * 1000)
        return resp.status, json.loads(resp.read().decode("utf-8")), elapsed_ms


def bgr_to_data_url(bgr, quality=85):
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok, "JPEG encoding failed"
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def verify_satellite_spots():
    print("\n" + "=" * 75)
    print("TEST 1 : CARTE SATELLITE (MULTI-SPOTS VIA :8000 PYTHON & :8080 SPRING BOOT)")
    print("=" * 75)

    spots = [
        (
            "Haouz 1 (Verger Principal 6 pts)",
            [
                {"lat": 31.63443, "lng": -7.96550},
                {"lat": 31.63455, "lng": -7.96510},
                {"lat": 31.63380, "lng": -7.96470},
                {"lat": 31.63300, "lng": -7.96450},
                {"lat": 31.63290, "lng": -7.96500},
                {"lat": 31.63380, "lng": -7.96530},
            ],
            True,
        ),
        (
            "Haouz 3 (Secteur Sud - Précédemment lent)",
            [
                {"lat": 31.63280, "lng": -7.96580},
                {"lat": 31.63290, "lng": -7.96480},
                {"lat": 31.63210, "lng": -7.96460},
                {"lat": 31.63150, "lng": -7.96500},
                {"lat": 31.63160, "lng": -7.96590},
                {"lat": 31.63220, "lng": -7.96620},
            ],
            True,
        ),
        (
            "Spot Personnalisé Arbitraire (5 pts)",
            [
                {"lat": 31.63420, "lng": -7.96545},
                {"lat": 31.63425, "lng": -7.96495},
                {"lat": 31.63355, "lng": -7.96480},
                {"lat": 31.63335, "lng": -7.96515},
                {"lat": 31.63375, "lng": -7.96545},
            ],
            True,
        ),
        (
            "Zone Témoin Tarmac / Sol Nu (Menara Zoom 19)",
            [
                {"lat": 31.60750, "lng": -8.03200},
                {"lat": 31.60750, "lng": -8.03050},
                {"lat": 31.60650, "lng": -8.03050},
                {"lat": 31.60650, "lng": -8.03200},
            ],
            False,
        ),
    ]

    haouz1_trees = None
    for name, vertices, expect_trees in spots:
        # Test via Spring Boot :8080
        st, spring_res, ms_spring = http_post_json(
            "http://localhost:8080/api/v1/parcelles/analyser",
            {"modelType": "YOLO11s", "vertices": vertices, "gsdMetersPerPixel": 0.25},
        )
        assert st == 200, f"Spring status {st}"
        trees = spring_res.get("trees", [])
        tot = spring_res.get("totalTrees", len(trees))
        h = spring_res.get("healthyCount", 0)
        s = spring_res.get("stressCount", 0)
        su = spring_res.get("suspectCount", 0)
        unc = spring_res.get("uncertainCount", 0)

        print(
            f"[Spring :8080] {name}: {tot} oliviers "
            f"(Sain={h}, Stress={s}, Suspect={su}, Incertains={unc}) in {ms_spring} ms"
        )

        if expect_trees:
            assert tot > 0, f"Expected trees on {name}, got 0"
            if name.startswith("Haouz 1"):
                assert tot >= 110, f"Expected >=110 trees on Haouz 1, got {tot}"
                haouz1_trees = trees
            elif name.startswith("Haouz 3"):
                assert tot >= 180, f"Expected >=180 trees on Haouz 3, got {tot}"
            elif name.startswith("Spot Personnalisé"):
                assert tot >= 50, f"Expected >=50 trees on Custom 5-pt, got {tot}"
            ids = [t["id"] for t in trees]
            assert ids == list(range(1, tot + 1)), f"Non-sequential IDs: {ids[:10]}"
            assert h + s + su == tot, "Health counts mismatch total"
            assert ms_spring < 15000, f"Too slow on {name}: {ms_spring} ms"
            sample = trees[0]
            assert "treeConfidence" in sample and "healthConfidence" in sample and "isUncertain" in sample, sample
        else:
            assert tot == 0, f"Bare-soil false positives detected via Spring: {tot}"

    # Verify Haouz 1 also directly on :8000 for exact parity
    st_py, py_res, ms_py = http_post_json(
        "http://localhost:8000/api/v1/analyze-parcel",
        {"vertices": spots[0][1]},
    )
    assert st_py == 200 and py_res["totalTrees"] >= 110, f"Python Haouz1 returned {py_res.get('totalTrees')}"
    assert py_res["totalTrees"] == len(haouz1_trees), f"Parity mismatch :8000={py_res['totalTrees']} vs :8080={len(haouz1_trees)}"
    print(f"[Python :8000] Haouz 1 parity OK: {py_res['totalTrees']} arbres (Incertains={py_res['uncertainCount']}) in {ms_py} ms")

    # Save visual proof of Haouz 1 directly from live HTTP response
    verts = spots[0][1]
    lats = [v["lat"] for v in verts]
    lngs = [v["lng"] for v in verts]
    xm, ym = lat_lng_to_tile(max(lats), min(lngs), 19)
    xM, yM = lat_lng_to_tile(min(lats), max(lngs), 19)
    mos = np.zeros(((yM - ym + 1) * 256, (xM - xm + 1) * 256, 3), dtype=np.uint8)
    for r_i, ty in enumerate(range(ym, yM + 1)):
        for c_i, tx in enumerate(range(xm, xM + 1)):
            mos[r_i * 256:(r_i + 1) * 256, c_i * 256:(c_i + 1) * 256] = fetch_tile(tx, ty, 19)
    n_z = 2.0 ** 19
    poly = np.array(
        [[((v["lng"] + 180.0) / 360.0 * n_z - xm) * 256.0,
          ((1.0 - math.asinh(math.tan(math.radians(v["lat"]))) / math.pi) / 2.0 * n_z - ym) * 256.0]
         for v in verts],
        dtype=np.int32,
    )
    cx1, cy1 = max(0, int(poly[:, 0].min()) - 25), max(0, int(poly[:, 1].min()) - 25)
    cx2, cy2 = min(mos.shape[1], int(poly[:, 0].max()) + 25), min(mos.shape[0], int(poly[:, 1].max()) + 25)
    vis = mos[cy1:cy2, cx1:cx2].copy()
    ps = poly.copy(); ps[:, 0] -= cx1; ps[:, 1] -= cy1
    cv2.polylines(vis, [ps], True, (255, 255, 255), 2)
    for t in py_res["trees"]:
        px = int(round(t["center"]["px_x"] - cx1))
        py = int(round(t["center"]["px_y"] - cy1))
        rad = max(6, min(13, int(round((t["diam"] / 0.25) / 2.0))))
        col = (249, 121, 232) if (t["isUncertain"] and t["uncertaintyType"] == "ARBRE_INCERTAIN") else (
            (0, 230, 118) if t["health"] == "SAIN" else ((0, 179, 255) if t["health"] == "STRESS" else (82, 82, 255))
        )
        cv2.rectangle(vis, (px - rad, py - rad), (px + rad, py + rad), col, 2)
        cv2.circle(vis, (px, py), 2, (255, 255, 255), -1)
        cv2.putText(vis, f"#{t['id']}", (px - rad, max(10, py - rad - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 1, cv2.LINE_AA)
    bot = cv2.resize(vis[int(vis.shape[0] * 0.42):, :], (vis.shape[1], vis.shape[0]))
    out_sat = os.path.join(OUT_DIR, "verified_satellite_haouz1_v4.jpg")
    cv2.imwrite(out_sat, np.hstack([vis, bot]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"[Saved Satellite Proof] {out_sat}")


def verify_drone_image():
    print("\n" + "=" * 75)
    print("TEST 2 : IMAGE DRONE RÉELLE (/api/v1/analyze-image)")
    print("=" * 75)

    img_path = os.path.join(BASE_DIR, "frontend-react", "demo_drone_orthophoto.jpg")
    bgr = cv2.imread(img_path)
    assert bgr is not None, f"Missing {img_path}"
    H, W = bgr.shape[:2]
    b64 = bgr_to_data_url(bgr, quality=90)

    # Full image
    st, res_full, ms_full = http_post_json(
        "http://localhost:8000/api/v1/analyze-image",
        {"image_base64": b64, "roi_points": []},
    )
    assert st == 200
    trees_full = res_full["trees"]
    print(
        f"[Image Full] {img_path}: {res_full['totalTrees']} oliviers "
        f"(Sain={res_full['healthyCount']}, Stress={res_full['stressCount']}, "
        f"Suspect={res_full['suspectCount']}, Incertains={res_full['uncertainCount']}) in {ms_full} ms"
    )
    assert res_full["totalTrees"] >= 24, f"Expected >=24 trees in demo_drone_orthophoto.jpg, got {res_full['totalTrees']}"
    assert [t["id"] for t in trees_full] == list(range(1, len(trees_full) + 1))

    # Draw annotated verification proof
    vis = bgr.copy()
    for t in trees_full:
        x1 = int(round(t["x"] * W))
        y1 = int(round(t["y"] * H))
        x2 = int(round((t["x"] + t["w"]) * W))
        y2 = int(round((t["y"] + t["h"]) * H))
        if t["isUncertain"] and t["uncertaintyType"] == "ARBRE_INCERTAIN":
            col = (249, 121, 232)  # BGR fuchsia
        elif t["health"] == "SUSPECT":
            col = (82, 82, 255)
        elif t["health"] == "STRESS":
            col = (0, 179, 255)
        else:
            col = (118, 230, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        tag = f"#{t['id']}{'?' if t['isUncertain'] else ''}"
        cv2.rectangle(vis, (x1, max(0, y1 - 15)), (x1 + 10 + 9 * len(tag), y1), (15, 23, 42), -1)
        cv2.putText(vis, tag, (x1 + 3, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    out_img_path = os.path.join(OUT_DIR, "verified_drone_image_v3.jpg")
    cv2.imwrite(out_img_path, vis)
    print(f"[Saved Visual Proof] {out_img_path}")

    # ROI sub-polygon
    roi_pts = [
        {"x": 0.20, "y": 0.20},
        {"x": 0.80, "y": 0.20},
        {"x": 0.80, "y": 0.80},
        {"x": 0.20, "y": 0.80},
    ]
    st_roi, res_roi, ms_roi = http_post_json(
        "http://localhost:8000/api/v1/analyze-image",
        {"image_base64": b64, "roi_points": roi_pts},
    )
    assert st_roi == 200 and 8 <= res_roi["totalTrees"] <= res_full["totalTrees"], f"Expected >=8 ROI trees, got {res_roi['totalTrees']}"
    for t in res_roi["trees"]:
        assert 0.19 <= t["cx"] <= 0.81 and 0.19 <= t["cy"] <= 0.81, f"Outside ROI: {t}"
    print(f"[Image ROI] Central ROI detected {res_roi['totalTrees']} trees cleanly in {ms_roi} ms")

    # Bare soil uniform negative image -> 0 trees
    soil = np.full((640, 640, 3), (95, 130, 165), dtype=np.uint8)
    st_soil, res_soil, _ = http_post_json(
        "http://localhost:8000/api/v1/analyze-image",
        {"image_base64": bgr_to_data_url(soil), "roi_points": []},
    )
    assert st_soil == 200 and res_soil["totalTrees"] == 0, f"Bare-soil false positive: {res_soil['totalTrees']}"
    print("[Image Bare Soil Control] 0 faux positifs vérifié !")


def verify_drone_video_tracking():
    print("\n" + "=" * 75)
    print("TEST 3 : VIDÉO DRONE EN MOUVEMENT (/api/v1/track-video-frame - RANSAC Optical Flow)")
    print("=" * 75)

    vid_path = os.path.join(BASE_DIR, "frontend-react", "demo_drone_flight.mp4")
    cap = cv2.VideoCapture(vid_path)
    assert cap.isOpened(), f"Cannot open {vid_path}"
    frames = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(fr)
    cap.release()
    assert len(frames) >= 60

    # A. Cadence rapide (step=3, 8 FPS)
    sid = f"verify_v4_fast_{int(time.time())}"
    http_post_json("http://localhost:8000/api/v1/reset-video-tracker", {"session_id": sid})

    sampled = 0
    in_counts_fast = []
    prev_cum = 0
    track_appearances = {}
    saved_panels = {}
    last_res = None

    for frame_idx in range(0, len(frames), 3):
        frame = frames[frame_idx]
        st, res, _ = http_post_json(
            "http://localhost:8000/api/v1/track-video-frame",
            {"session_id": sid, "image_base64": bgr_to_data_url(frame, quality=80), "roi_points": []},
        )
        assert st == 200
        sampled += 1
        last_res = res
        in_cnt = res["inFrameCount"]
        cum_cnt = res["cumulativeUniqueTrees"]
        assert cum_cnt >= prev_cum, f"Cumulative count dropped: {cum_cnt} < {prev_cum}"
        prev_cum = cum_cnt
        in_counts_fast.append(in_cnt)

        for tr in res["tracks"]:
            tid = tr["trackId"]
            track_appearances[tid] = track_appearances.get(tid, 0) + 1

        if frame_idx in (3, 66, 132):
            vis = frame.copy()
            fh, fw = vis.shape[:2]
            for tr in res["tracks"]:
                x1 = int(round(tr["x"] * fw))
                y1 = int(round(tr["y"] * fh))
                x2 = int(round((tr["x"] + tr["w"]) * fw))
                y2 = int(round((tr["y"] + tr["h"]) * fh))
                col = (249, 121, 232) if (tr["isUncertain"] and tr["uncertaintyType"] == "ARBRE_INCERTAIN") else (
                    (82, 82, 255) if tr["health"] == "SUSPECT" else ((0, 179, 255) if tr["health"] == "STRESS" else (118, 230, 0))
                )
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                cv2.putText(vis, f"#{tr['id']} T{tr['trackId']}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
            cv2.rectangle(vis, (6, 6), (fw - 6, 34), (15, 23, 42), -1)
            cv2.putText(vis, f"Frame {frame_idx} | En vue: {in_cnt} | Uniques: {cum_cnt}", (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 118), 1, cv2.LINE_AA)
            saved_panels[frame_idx] = vis

    sum_in_frame = sum(in_counts_fast)
    mean_fast = sum_in_frame / max(1, len(in_counts_fast))
    persistent_tracks = sum(1 for c in track_appearances.values() if c >= 4)
    print(
        f"[Video Fast 8FPS] Sampled {sampled}/{len(frames)} frames | min={min(in_counts_fast)} mean={mean_fast:.1f} max={max(in_counts_fast)} | "
        f"Sum(InFrame)={sum_in_frame} vs CumulativeUnique={prev_cum} | PersistentTracks(>=4)={persistent_tracks}/{len(track_appearances)}"
    )
    assert min(in_counts_fast) >= 15 and mean_fast >= 20.0, f"Fast video detection collapsed: {in_counts_fast}"
    assert prev_cum > 0 and prev_cum < sum_in_frame * 0.45, "Double-counting detected!"
    assert persistent_tracks >= 12 and last_res is not None

    if len(saved_panels) >= 3:
        strip = np.hstack([saved_panels[k] for k in sorted(saved_panels.keys())])
        out_vid_img = os.path.join(OUT_DIR, "verified_drone_video_tracking_v3.jpg")
        cv2.imwrite(out_vid_img, strip)
        print(f"[Saved Video Proof] {out_vid_img}")

    # B. Cadence lente navigateur CPU (step=15, 1.6 FPS) + test reset: true atomique
    sid_slow = f"verify_v4_slow_{int(time.time())}"
    in_counts_slow = []
    for fi in range(0, len(frames), 15):
        st_s, res_s, _ = http_post_json(
            "http://localhost:8000/api/v1/track-video-frame",
            {"session_id": sid_slow, "image_base64": bgr_to_data_url(frames[fi], quality=80), "roi_points": [], "reset": (fi == 0)},
        )
        assert st_s == 200
        in_counts_slow.append(res_s["inFrameCount"])
    mean_slow = sum(in_counts_slow) / max(1, len(in_counts_slow))
    print(f"[Video Slow 1.6FPS CPU] Steps={len(in_counts_slow)} | min={min(in_counts_slow)} mean={mean_slow:.1f} max={max(in_counts_slow)} | cumUnique={res_s['cumulativeUniqueTrees']}")
    assert min(in_counts_slow) >= 15 and mean_slow >= 20.0, f"Slow CPU video tracking collapsed: {in_counts_slow}"

    # Atomic reset=True on frame 0
    st_r, res_r, _ = http_post_json(
        "http://localhost:8000/api/v1/track-video-frame",
        {"session_id": sid_slow, "image_base64": bgr_to_data_url(frames[0], quality=80), "roi_points": [], "reset": True},
    )
    assert st_r == 200 and res_r["frameIndex"] == 1 and res_r["inFrameCount"] >= 15, f"Atomic reset failed: {res_r}"
    print(f"[Video Atomic Reset] frameIndex={res_r['frameIndex']}, inFrameCount={res_r['inFrameCount']}, cumUnique={res_r['cumulativeUniqueTrees']}")


def main():
    st_h, h_res = http_get_json("http://localhost:8000/health")
    assert st_h == 200, f"AI Health error: {h_res}"
    print(f"[Health :8000] {h_res}")

    st_f, _ = urllib.request.urlopen("http://localhost:3000/index.html", timeout=10).status, None
    print(f"[Frontend :3000] HTTP {st_f}")

    verify_satellite_spots()
    verify_drone_image()
    verify_drone_video_tracking()
    print("\n[SUCCESS] ALL END-TO-END VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
