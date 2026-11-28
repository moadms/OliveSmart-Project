# -*- coding: utf-8 -*-
"""
Vérification End-to-End Complète (Step 5) :
1. Carte Satellite (4 spots via :8080 Spring Boot & :8000 Python IA, numérotation #1..#N, incertitudes, sol nu = 0)
2. Image Drone / Orthophoto réelle (/api/v1/analyze-image + contrôle sol nu = 0)
3. Vidéo Drone en mouvement (/api/v1/track-video-frame avec BoT-SORT + Optical Flow, anti-double comptage)
"""

import base64
import json
import os
import time
import urllib.request
import cv2
import numpy as np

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
            ids = [t["id"] for t in trees]
            assert ids == list(range(1, tot + 1)), f"Non-sequential IDs: {ids[:10]}"
            assert h + s + su == tot, "Health counts mismatch total"
            assert ms_spring < 12000, f"Too slow on {name}: {ms_spring} ms"
            sample = trees[0]
            assert "treeConfidence" in sample and "healthConfidence" in sample and "isUncertain" in sample, sample
        else:
            assert tot == 0, f"Bare-soil false positives detected via Spring: {tot}"

    # Verify Haouz 1 also directly on :8000 for parity
    st_py, py_res, ms_py = http_post_json(
        "http://localhost:8000/api/v1/analyze-parcel",
        {"vertices": spots[0][1]},
    )
    assert st_py == 200 and py_res["totalTrees"] >= 90, f"Python Haouz1 returned {py_res.get('totalTrees')}"
    print(f"[Python :8000] Haouz 1 parity OK: {py_res['totalTrees']} arbres (Incertains={py_res['uncertainCount']}) in {ms_py} ms")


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
    assert res_full["totalTrees"] >= 20, f"Expected >=20 trees in demo_drone_orthophoto.jpg, got {res_full['totalTrees']}"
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
    assert st_roi == 200 and 0 < res_roi["totalTrees"] <= res_full["totalTrees"]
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
    print("TEST 3 : VIDÉO DRONE EN MOUVEMENT (/api/v1/track-video-frame - BoT-SORT)")
    print("=" * 75)

    vid_path = os.path.join(BASE_DIR, "frontend-react", "demo_drone_flight.mp4")
    cap = cv2.VideoCapture(vid_path)
    assert cap.isOpened(), f"Cannot open {vid_path}"

    sid = f"verify_v3_{int(time.time())}"
    http_post_json("http://localhost:8000/api/v1/reset-video-tracker", {"session_id": sid})

    frame_idx = 0
    sampled = 0
    sum_in_frame = 0
    max_in_frame = 0
    prev_cum = 0
    track_appearances = {}
    saved_panels = {}
    last_res = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % 3 == 0:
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
            sum_in_frame += in_cnt
            max_in_frame = max(max_in_frame, in_cnt)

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
                    col = (82, 82, 255) if tr["health"] == "SUSPECT" else ((0, 179, 255) if tr["health"] == "STRESS" else (118, 230, 0))
                    cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(vis, f"#{tr['id']} T{tr['trackId']}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
                cv2.rectangle(vis, (6, 6), (fw - 6, 34), (15, 23, 42), -1)
                cv2.putText(vis, f"Frame {frame_idx} | En vue: {in_cnt} | Uniques: {cum_cnt}", (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 230, 118), 1, cv2.LINE_AA)
                saved_panels[frame_idx] = vis
        frame_idx += 1

    cap.release()

    persistent_tracks = sum(1 for c in track_appearances.values() if c >= 4)
    print(
        f"[Video Tracking] Sampled {sampled}/{frame_idx} frames | "
        f"Sum(InFrame)={sum_in_frame} vs CumulativeUnique={prev_cum} | "
        f"MaxInFrame={max_in_frame} | PersistentTracks(>=4 frames)={persistent_tracks}/{len(track_appearances)}"
    )
    assert prev_cum > 0 and prev_cum < sum_in_frame * 0.45, "Double-counting detected!"
    assert persistent_tracks >= 8, f"Expected persistent tracks across motion, got {persistent_tracks}"
    assert last_res is not None

    if len(saved_panels) >= 3:
        strip = np.hstack([saved_panels[k] for k in sorted(saved_panels.keys())])
        out_vid_img = os.path.join(OUT_DIR, "verified_drone_video_tracking_v3.jpg")
        cv2.imwrite(out_vid_img, strip)
        print(f"[Saved Video Proof] {out_vid_img}")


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
