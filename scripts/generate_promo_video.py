"""Genere la video publicitaire d'introduction OliveSmart AI en MP4 (H.264 + AAC).

Combine :
1. Voix off commerciale francaise (Edge Neural TTS + lit musical d'ambiance discret)
2. Resultats reels de nos derniers modeles Kaggle :
   - Satellite Zoom-19 Marrakech Haouz (models/satellite/best.pt via analyze_satellite_polygon)
   - Orthophotos Drone Meknes DJI_0384 & OTD Stress (models/drone/best.pt via analyze_drone_image)
   - Video Drone en mouvement demo_drone_flight.mp4 (DroneVideoTrackerManager + RANSAC Optical Flow)
3. Encodage H.264 (yuv420p, +faststart) + AAC stereo via imageio-ffmpeg.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT_MP4 = ROOT / "frontend-react" / "olivesmart_promo_intro.mp4"
STATIC_MP4 = (
    ROOT / "springboot-microservice-olive" / "src" / "main" / "resources" / "static" / "olivesmart_promo_intro.mp4"
)
OLD_WEBM_OUT = ROOT / "frontend-react" / "olivesmart_promo_intro.webm"
OLD_WEBM_STATIC = (
    ROOT / "springboot-microservice-olive" / "src" / "main" / "resources" / "static" / "olivesmart_promo_intro.webm"
)

W, H, FPS = 1280, 720, 24
SR = 44100

HAOUZ_VERTICES = [
    {"lat": 31.63443, "lng": -7.96550},
    {"lat": 31.63455, "lng": -7.96510},
    {"lat": 31.63380, "lng": -7.96470},
    {"lat": 31.63300, "lng": -7.96450},
    {"lat": 31.63290, "lng": -7.96500},
    {"lat": 31.63380, "lng": -7.96530},
]

SCENE_SCRIPTS = [
    (
        "scene1_hook",
        "Et si l'intelligence artificielle pouvait compter et ausculter chaque olivier de votre verger en quelques secondes ? Voici OliveSmart Cadastre et IA.",
        0.55,
    ),
    (
        "scene2_satellite",
        "Tracez simplement votre parcelle sur la carte satellite. Notre modèle Kaggle YOLO11 inventorie chaque couronne avec plus de quatre-vingt-onze pour cent de précision et signale les cas incertains.",
        0.55,
    ),
    (
        "scene3_drone",
        "Sur orthophotos drone haute résolution, le modèle unifié atteint quatre-vingt-quinze virgule quatre pour cent d'AP50 sur Meknès, et distingue aussitôt les oliviers sains des arbres en stress.",
        0.55,
    ),
    (
        "scene4_video",
        "En vidéo drone en mouvement, notre suivi par flux optique et RANSAC suit chaque arbre image après image, sans jamais compter deux fois le même olivier.",
        0.55,
    ),
    (
        "scene5_outro",
        "Propulsée par une architecture microservices et nos modèles Kaggle V3, OliveSmart transforme vos images en décisions immédiates. Bienvenue sur la plateforme.",
        0.65,
    ),
]


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _fit_cover(bgr: np.ndarray, w: int, h: int) -> np.ndarray:
    ih, iw = bgr.shape[:2]
    scale = max(w / iw, h / ih)
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    x0 = max(0, (nw - w) // 2)
    y0 = max(0, (nh - h) // 2)
    return resized[y0:y0 + h, x0:x0 + w].copy()


def _fit_crop_transform(src_w: int, src_h: int, dst_w: int, dst_h: int) -> tuple[float, int, int, int, int]:
    """Retourne (scale, resize_w, resize_h, crop_x, crop_y) pour mapper src -> dst."""
    scale = max(dst_w / src_w, dst_h / src_h)
    nw, nh = int(round(src_w * scale)), int(round(src_h * scale))
    x0 = max(0, (nw - dst_w) // 2)
    y0 = max(0, (nh - dst_h) // 2)
    return scale, nw, nh, x0, y0


def _new_canvas(base_bgr: np.ndarray) -> tuple[Image.Image, Image.Image, ImageDraw.ImageDraw]:
    base_rgba = Image.fromarray(cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    return base_rgba, overlay, ImageDraw.Draw(overlay)


def _compose(base_rgba: Image.Image, overlay: Image.Image) -> np.ndarray:
    merged = Image.alpha_composite(base_rgba, overlay).convert("RGB")
    return cv2.cvtColor(np.array(merged), cv2.COLOR_RGB2BGR)


def _health_rgb(health: str, is_uncertain: bool = False) -> tuple[int, int, int]:
    if is_uncertain:
        return (192, 132, 252)
    if health == "STRESS":
        return (245, 158, 11)
    if health == "SUSPECT":
        return (239, 68, 68)
    return (34, 197, 94)


async def _synthesize_edge_clips(work_dir: Path, ffmpeg_exe: str) -> list[np.ndarray]:
    import edge_tts

    voice = "fr-FR-HenriNeural"
    clips: list[np.ndarray] = []
    for key, text, _ in SCENE_SCRIPTS:
        mp3_path = work_dir / f"{key}.mp3"
        wav_path = work_dir / f"{key}.wav"
        comm = edge_tts.Communicate(text, voice, rate="+6%")
        await comm.save(str(mp3_path))
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", str(mp3_path), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        with wave.open(str(wav_path), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        clips.append(pcm)
    return clips


def _synthesize_sapi_fallback(work_dir: Path) -> list[np.ndarray]:
    import win32com.client

    voice = win32com.client.Dispatch("SAPI.SpVoice")
    for token in voice.GetVoices():
        if "French" in token.GetDescription() or "Hortense" in token.GetDescription():
            voice.Voice = token
            break
    voice.Rate = 1
    clips: list[np.ndarray] = []
    for key, text, _ in SCENE_SCRIPTS:
        wav_path = work_dir / f"{key}_sapi.wav"
        stream = win32com.client.Dispatch("SAPI.SpFileStream")
        fmt = win32com.client.Dispatch("SAPI.SpAudioFormat")
        fmt.Type = 34  # SAFT44kHz16BitMono
        stream.Format = fmt
        stream.Open(str(wav_path), 3, False)
        voice.AudioOutputStream = stream
        voice.Speak(text)
        stream.Close()
        with wave.open(str(wav_path), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        clips.append(pcm)
    return clips


def _build_ambient_bed(total_samples: int, transition_times_s: list[float]) -> np.ndarray:
    """Genere un lit musical AgriTech doux (accords chauds + impulsion legere + chimes)."""
    t = np.arange(total_samples, dtype=np.float32) / float(SR)
    # Progression d'accords douce (Am9 -> Fmaj7 -> Cmaj9 -> G6) sur boucle ~8s
    chords = [
        (220.00, 261.63, 329.63, 493.88),
        (174.61, 220.00, 261.63, 329.63),
        (196.00, 246.94, 293.66, 392.00),
        (164.81, 246.94, 329.63, 392.00),
    ]
    pad_l = np.zeros(total_samples, dtype=np.float32)
    pad_r = np.zeros(total_samples, dtype=np.float32)
    seg_len = 2.0
    for idx in range(int(math.ceil((total_samples / SR) / seg_len))):
        t0 = idx * seg_len
        i0 = int(t0 * SR)
        i1 = min(total_samples, int((t0 + seg_len) * SR))
        if i1 <= i0:
            continue
        lt = t[i0:i1] - t0
        env = np.sin(np.pi * np.clip(lt / seg_len, 0.0, 1.0)) ** 0.45
        freqs = chords[idx % len(chords)]
        sig_l = np.zeros(i1 - i0, dtype=np.float32)
        sig_r = np.zeros(i1 - i0, dtype=np.float32)
        for k, f in enumerate(freqs):
            det = 1.0 + (0.002 if k % 2 == 0 else -0.002)
            sig_l += 0.25 * np.sin(2.0 * math.pi * f * lt)
            sig_r += 0.25 * np.sin(2.0 * math.pi * (f * det) * lt + 0.35)
        pulse = 0.5 + 0.5 * np.sin(2.0 * math.pi * 2.0 * lt)
        weight = (0.045 + 0.015 * pulse) * env
        pad_l[i0:i1] += sig_l * weight
        pad_r[i0:i1] += sig_r * weight

    # Doux carillons cristallins aux transitions de scenes
    for ts in transition_times_s:
        i0 = int(ts * SR)
        dur = int(0.9 * SR)
        i1 = min(total_samples, i0 + dur)
        if i1 <= i0:
            continue
        lt = (np.arange(i1 - i0, dtype=np.float32)) / float(SR)
        chime = (
            np.sin(2.0 * math.pi * 587.33 * lt) * 0.55
            + np.sin(2.0 * math.pi * 880.00 * lt) * 0.35
        ) * np.exp(-lt * 4.5) * 0.065
        pad_l[i0:i1] += chime
        pad_r[i0:i1] += chime * 0.9

    fade_in = min(total_samples, int(0.8 * SR))
    fade_out = min(total_samples, int(1.2 * SR))
    if fade_in > 0:
        w = np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        pad_l[:fade_in] *= w
        pad_r[:fade_in] *= w
    if fade_out > 0:
        w = np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
        pad_l[-fade_out:] *= w
        pad_r[-fade_out:] *= w

    return np.stack([pad_l, pad_r], axis=1)


def _prepare_audio_and_timings(work_dir: Path, ffmpeg_exe: str) -> tuple[Path, list[int]]:
    try:
        clips = asyncio.run(_synthesize_edge_clips(work_dir, ffmpeg_exe))
    except Exception as exc:
        print(f"[Promo] Edge-TTS indisponible ({exc}), repli sur Microsoft SAPI...")
        clips = _synthesize_sapi_fallback(work_dir)

    lead_in_samples = int(0.25 * SR)
    scene_frames: list[int] = []
    voice_segments: list[np.ndarray] = [np.zeros(lead_in_samples, dtype=np.float32)]
    transition_times: list[float] = [0.05]

    cursor_samples = lead_in_samples
    for idx, (clip, (_, _, pad_s)) in enumerate(zip(clips, SCENE_SCRIPTS)):
        raw_dur = len(clip) / float(SR)
        pad_samples = int(pad_s * SR)
        total_scene_s = raw_dur + pad_s + (0.25 if idx == 0 else 0.0)
        n_frames = max(36, int(round(total_scene_s * FPS)))
        scene_frames.append(n_frames)

        target_samples = int(round((n_frames / float(FPS)) * SR))
        seg_samples = target_samples - (lead_in_samples if idx == 0 else 0)
        seg = np.zeros(max(len(clip), seg_samples), dtype=np.float32)
        seg[:len(clip)] = clip * 0.92
        voice_segments.append(seg[:seg_samples])
        cursor_samples += seg_samples
        if idx < len(clips) - 1:
            transition_times.append(cursor_samples / float(SR))

    voice_mono = np.concatenate(voice_segments)
    total_samples = int(round((sum(scene_frames) / float(FPS)) * SR))
    if len(voice_mono) < total_samples:
        voice_mono = np.pad(voice_mono, (0, total_samples - len(voice_mono)))
    else:
        voice_mono = voice_mono[:total_samples]

    # Sidechain simple sur la musique lorsque la voix parle
    speech_env = np.convolve(np.abs(voice_mono), np.ones(4410, dtype=np.float32) / 4410.0, mode="same")
    duck = np.clip(1.0 - speech_env * 2.5, 0.35, 1.0)
    bed = _build_ambient_bed(total_samples, transition_times)
    mix = np.stack([voice_mono + bed[:, 0] * duck, voice_mono + bed[:, 1] * duck], axis=1)
    mix = np.clip(mix, -0.96, 0.96)
    pcm16 = (mix * 32767.0).astype(np.int16)

    out_wav = work_dir / "promo_mix.wav"
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())
    return out_wav, scene_frames


def _prepare_real_inference_assets():
    from detect_any_polygon import (
        REQUESTED_ZOOM,
        _load_satellite_imagery,
        analyze_satellite_polygon,
    )
    from drone_media_analyzer import DroneVideoTrackerManager, analyze_drone_image
    from satellite_coverage import tile_bounds

    # 1. Satellite Zoom-19 Marrakech Haouz (modele satellite/best.pt)
    sat_metrics = json.loads((ROOT / "models" / "satellite" / "metrics.json").read_text(encoding="utf-8"))
    drone_metrics = json.loads((ROOT / "models" / "drone" / "metrics.json").read_text(encoding="utf-8"))

    tile_bounds(HAOUZ_VERTICES, REQUESTED_ZOOM)
    sat_mosaic, (x_min, y_min), sat_cov = _load_satellite_imagery(HAOUZ_VERTICES)
    sat_res = analyze_satellite_polygon(HAOUZ_VERTICES)
    zoom = sat_res["coverage"]["zoom"]
    gsd_sat = sat_res["coverage"]["metersPerPixel"]
    n_zoom = 2.0 ** zoom

    def _to_px(lat: float, lng: float) -> tuple[float, float]:
        tile_y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n_zoom
        return ((lng + 180.0) / 360.0 * n_zoom - x_min) * 256.0, (tile_y - y_min) * 256.0

    sat_poly_px = [_to_px(v["lat"], v["lng"]) for v in HAOUZ_VERTICES]
    sat_panel_w, sat_panel_h = 820, H
    mos_h, mos_w = sat_mosaic.shape[:2]

    poly_arr = np.array(sat_poly_px, dtype=np.float32)
    bx0, by0 = float(poly_arr[:, 0].min()), float(poly_arr[:, 1].min())
    bx1, by1 = float(poly_arr[:, 0].max()), float(poly_arr[:, 1].max())
    pcx, pcy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
    s_sat = max(
        sat_panel_w / float(mos_w),
        sat_panel_h / float(mos_h),
        sat_panel_w / max(180.0, (bx1 - bx0) * 1.45),
        sat_panel_h / max(180.0, (by1 - by0) * 1.38),
    )
    snw, snh = int(round(mos_w * s_sat)), int(round(mos_h * s_sat))
    sat_resized = cv2.resize(sat_mosaic, (snw, snh), interpolation=cv2.INTER_CUBIC)
    crop_x0 = int(round(max(0.0, min(snw - sat_panel_w, pcx * s_sat - sat_panel_w * 0.5))))
    crop_y0 = int(round(max(0.0, min(snh - sat_panel_h, pcy * s_sat - sat_panel_h * 0.5))))
    sat_panel_bg = sat_resized[crop_y0:crop_y0 + sat_panel_h, crop_x0:crop_x0 + sat_panel_w].copy()

    def _map_sat_pt(px: float, py: float) -> tuple[float, float]:
        return px * s_sat - crop_x0, py * s_sat - crop_y0

    sat_poly_disp = [_map_sat_pt(px, py) for px, py in sat_poly_px]
    sat_boxes_disp = []
    for t in sat_res["trees"]:
        cx, cy = _map_sat_pt(t["center"]["px_x"], t["center"]["px_y"])
        bw = max(14.0, (t["widthMeters"] / gsd_sat) * s_sat)
        bh = max(14.0, (t["heightMeters"] / gsd_sat) * s_sat)
        sat_boxes_disp.append({
            "id": t["id"],
            "x1": cx - bw / 2.0, "y1": cy - bh / 2.0,
            "x2": cx + bw / 2.0, "y2": cy + bh / 2.0,
            "cx": cx, "cy": cy,
            "health": t["health"],
            "uncertain": t["isUncertain"],
        })

    # 2. Drone Meknes DJI_0384 + OTD Stress 0078 (modele Kaggle V3 drone/best.pt)
    meknes_path = ROOT / "dataset_extracted" / "training_sources" / "Meknes_1x1" / "images" / "DJI_0384.JPG"
    if not meknes_path.exists():
        meknes_path = ROOT / "frontend-react" / "demo_drone_orthophoto.jpg"
    meknes_bgr = cv2.imread(str(meknes_path))
    meknes_res = analyze_drone_image(base64.b64encode(meknes_path.read_bytes()).decode(), detector="standard")

    otd_stress_path = ROOT / "dataset_extracted" / "training_sources" / "OTD" / "test" / "test" / "images" / "DJI_20240525124207_0078.jpg"
    if not otd_stress_path.exists():
        otd_stress_path = ROOT / "frontend-react" / "demo_drone_orthophoto.jpg"
    otd_bgr = cv2.imread(str(otd_stress_path))
    otd_res = analyze_drone_image(base64.b64encode(otd_stress_path.read_bytes()).decode(), detector="standard")

    # 3. Video Drone tracking reel (demo_drone_flight.mp4)
    vid_path = ROOT / "frontend-react" / "demo_drone_flight.mp4"
    mgr = DroneVideoTrackerManager()
    cap = cv2.VideoCapture(str(vid_path))
    tracked_frames = []
    idx = 0
    while len(tracked_frames) < 160:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % 2 == 0:
            _, jpg = cv2.imencode(".jpg", frame)
            res = mgr.track_frame("promo_video", base64.b64encode(jpg.tobytes()).decode(), detector="standard", reset=(idx == 0))
            tracked_frames.append((frame, res))
        idx += 1
    cap.release()

    demo_ortho = cv2.imread(str(ROOT / "frontend-react" / "demo_drone_orthophoto.jpg"))
    if demo_ortho is None:
        demo_ortho = meknes_bgr

    return {
        "sat_metrics": sat_metrics,
        "drone_metrics": drone_metrics,
        "sat_panel_bg": sat_panel_bg,
        "sat_poly_disp": sat_poly_disp,
        "sat_boxes_disp": sat_boxes_disp,
        "sat_res": sat_res,
        "meknes_bgr": meknes_bgr,
        "meknes_res": meknes_res,
        "otd_bgr": otd_bgr,
        "otd_res": otd_res,
        "tracked_frames": tracked_frames,
        "demo_ortho": demo_ortho,
    }


def _draw_top_hud(draw: ImageDraw.ImageDraw, progress: float, chapter: str, subtitle: str, f_tag, f_small) -> None:
    tw = max(360, int(draw.textlength(chapter, font=f_tag)) + 72)
    draw.rounded_rectangle([(32, 22), (32 + tw, 62)], radius=12, fill=(8, 16, 8, 222), outline=(110, 231, 135, 220), width=2)
    draw.ellipse([(48, 35), (62, 49)], fill=(52, 211, 153, 255))
    draw.text((74, 32), chapter, font=f_tag, fill=(236, 253, 245, 255))

    # Pill droite
    rw = int(draw.textlength(subtitle, font=f_small)) + 34
    draw.rounded_rectangle([(W - 32 - rw, 24), (W - 32, 58)], radius=10, fill=(8, 16, 8, 215), outline=(255, 255, 255, 65), width=1)
    draw.text((W - 32 - rw + 17, 32), subtitle, font=f_small, fill=(203, 213, 225, 255))

    # Barre de progression fine en bas
    draw.rounded_rectangle([(32, H - 16), (W - 32, H - 10)], radius=3, fill=(255, 255, 255, 45))
    bw = int((W - 64) * max(0.0, min(1.0, progress)))
    if bw > 6:
        draw.rounded_rectangle([(32, H - 16), (32 + bw, H - 10)], radius=3, fill=(52, 211, 153, 240))


def _draw_drone_annotated_panel(
    src_bgr: np.ndarray,
    det_res: dict,
    panel_w: int,
    panel_h: int,
    reveal_frac: float,
    draw_ids: bool,
    f_tag,
) -> np.ndarray:
    sh, sw = src_bgr.shape[:2]
    scale, nw, nh, x0, y0 = _fit_crop_transform(sw, sh, panel_w, panel_h)
    bg = cv2.resize(src_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)[y0:y0 + panel_h, x0:x0 + panel_w].copy()
    bg_rgba = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)).convert("RGBA")
    ov = Image.new("RGBA", (panel_w, panel_h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)

    scan_x = int(panel_w * reveal_frac)
    if 0.02 < reveal_frac < 0.98:
        dr.rectangle([(0, 0), (scan_x, panel_h)], fill=(56, 189, 248, 16))
        dr.line([(scan_x, 0), (scan_x, panel_h)], fill=(56, 189, 248, 225), width=3)

    for tree in det_res.get("trees", []):
        cx = tree["cx"] * sw * scale - x0
        cy = tree["cy"] * sh * scale - y0
        bw = tree["bw"] * scale
        bh = tree["bh"] * scale
        if cx > scan_x or cx < -bw or cx > panel_w + bw or cy < -bh or cy > panel_h + bh:
            continue
        x1, y1 = max(2, int(round(cx - bw / 2))), max(2, int(round(cy - bh / 2)))
        x2, y2 = min(panel_w - 2, int(round(cx + bw / 2))), min(panel_h - 2, int(round(cy + bh / 2)))
        if x2 <= x1 + 4 or y2 <= y1 + 4:
            continue
        col = _health_rgb(tree["health"], tree.get("isUncertain", False))
        dr.rectangle([(x1, y1), (x2, y2)], outline=col + (245,), width=2 if not draw_ids else 3)
        if draw_ids:
            tag = f"#{tree['id']} {tree['health']}{' ?' if tree.get('isUncertain') else ''}"
            tw = int(dr.textlength(tag, font=f_tag)) + 10
            tx = max(4, min(panel_w - tw - 4, x1))
            ty = max(68, y1 - 22)
            dr.rectangle([(tx, ty), (tx + tw, ty + 20)], fill=col + (235,))
            dr.text((tx + 5, ty + 2), tag, font=f_tag, fill=(10, 18, 9, 255))

    merged = Image.alpha_composite(bg_rgba, ov).convert("RGB")
    return cv2.cvtColor(np.array(merged), cv2.COLOR_RGB2BGR)


def build_promo_video() -> Path:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    if not Path(ffmpeg_exe).exists():
        raise FileNotFoundError(f"FFmpeg introuvable : {ffmpeg_exe}")

    f_hero = _load_font(56, bold=True)
    f_title = _load_font(36, bold=True)
    f_kpi_big = _load_font(44, bold=True)
    f_kpi = _load_font(26, bold=True)
    f_sub = _load_font(23, bold=False)
    f_tag = _load_font(17, bold=True)
    f_small = _load_font(15, bold=False)
    f_micro = _load_font(13, bold=True)

    print("[Promo] Exécution de l'inférence réelle sur Satellite, Drone & Vidéo...")
    assets = _prepare_real_inference_assets()
    print(
        f"[Promo] Résultats réels prêts -> Satellite: {len(assets['sat_res']['trees'])} arbres | "
        f"Meknès DJI_0384: {assets['meknes_res']['totalTrees']} arbres | "
        f"OTD 0078: {assets['otd_res']['totalTrees']} ({assets['otd_res']['stressCount']} stress) | "
        f"Vidéo: {len(assets['tracked_frames'])} frames trackées"
    )

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        print("[Promo] Génération voix off française + lit musical...")
        audio_wav, scene_frames = _prepare_audio_and_timings(work_dir, ffmpeg_exe)
        total_frames = sum(scene_frames)
        print(f"[Promo] Durée totale synchronisée : {total_frames} frames ({total_frames / FPS:.2f}s)")

        hook_bg_full = _fit_cover(assets["demo_ortho"], int(W * 1.14), int(H * 1.14))
        hero_dark = np.full((H, W, 3), (12, 24, 14), dtype=np.uint8)

        sat_metrics = assets["sat_metrics"]["evaluation"]["validation"]
        sat_sim = assets["sat_metrics"]["training"]["simulated_validation"]
        mek_val = assets["drone_metrics"]["meknes_val_tile1440"]
        vid_val = assets["drone_metrics"]["meknes_sim_video_frames"]
        otd_test = assets["drone_metrics"]

        sat_trees = assets["sat_boxes_disp"]
        sat_sain = sum(1 for t in sat_trees if t["health"] == "SAIN")
        sat_stress = sum(1 for t in sat_trees if t["health"] == "STRESS")
        sat_suspect = sum(1 for t in sat_trees if t["health"] == "SUSPECT")
        sat_unc = sum(1 for t in sat_trees if t["uncertain"])

        s1_n, s2_n, s3_n, s4_n, s5_n = scene_frames

        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "-r", str(FPS),
            "-i", "pipe:0",
            "-i", str(audio_wav),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            "-shortest",
            str(OUT_MP4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        global_idx = 0

        def _emit(frame_bgr: np.ndarray) -> None:
            nonlocal global_idx
            ok_jpg, enc_jpg = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok_jpg:
                raise RuntimeError("JPEG encode failed")
            proc.stdin.write(enc_jpg.tobytes())
            global_idx += 1

        # SCENE 1 : Hook publicitaire
        for i in range(s1_n):
            lt = i / float(max(1, s1_n - 1))
            t = _ease_out(min(1.0, lt * 1.35))
            dx = int(70 * lt)
            dy = int(40 * lt)
            bg = cv2.addWeighted(hook_bg_full[dy:dy + H, dx:dx + W], 0.34, hero_dark, 0.66, 0.0)
            base_rgba, overlay, draw = _new_canvas(bg)

            for gx in range(0, W, 64):
                draw.line([(gx, 0), (gx, H)], fill=(52, 211, 153, 20), width=1)
            for gy in range(0, H, 64):
                draw.line([(0, gy), (W, gy)], fill=(52, 211, 153, 20), width=1)

            # Ligne radar
            scan_y = int((H - 80) * ((lt * 1.15) % 1.0)) + 40
            draw.line([(0, scan_y), (W, scan_y)], fill=(52, 211, 153, 95), width=2)

            a_txt = int(255 * t)
            y_off = int(28 * (1.0 - t))

            draw.rounded_rectangle([(340, 146 + y_off), (940, 190 + y_off)], radius=22,
                                   fill=(12, 42, 24, int(a_txt * 0.9)), outline=(52, 211, 153, a_txt), width=2)
            draw.text((W // 2, 168 + y_off), "AGRITECH MAROC • ERIS EMSI & UCA MARRAKECH",
                      font=f_tag, fill=(167, 243, 208, a_txt), anchor="mm")

            draw.text((W // 2, 258 + y_off), "OliveSmart Cadastre & IA",
                      font=f_hero, fill=(255, 255, 255, a_txt), anchor="mm")
            draw.text((W // 2, 326 + y_off), "Comptez, diagnostiquez et suivez chaque olivier avec précision",
                      font=f_sub, fill=(226, 232, 240, a_txt), anchor="mm")

            cards = [
                ("91.2%", "Précision Satellite", (52, 211, 153)),
                ("95.4%", "AP50 Drone Meknès", (56, 189, 248)),
                ("97.6%", "Précision Suivi Vidéo", (250, 204, 21)),
            ]
            for c_idx, (val, lbl, col) in enumerate(cards):
                ct = _ease_out(max(0.0, min(1.0, (lt - 0.15 - c_idx * 0.1) * 2.4)))
                ca = int(255 * ct)
                cx1 = 175 + c_idx * 320
                draw.rounded_rectangle([(cx1, 412), (cx1 + 290, 540)], radius=16,
                                       fill=(10, 20, 12, int(ca * 0.92)), outline=col + (ca,), width=2)
                draw.text((cx1 + 145, 458), val, font=f_kpi_big, fill=col + (ca,), anchor="mm")
                draw.text((cx1 + 145, 508), lbl, font=f_tag, fill=(226, 232, 240, ca), anchor="mm")

            _draw_top_hud(draw, global_idx / float(total_frames - 1), "OLIVESMART IA • PRÉSENTATION", "Voix Off Active", f_tag, f_small)
            _emit(_compose(base_rgba, overlay))

        # SCENE 2 : Satellite Zoom-19 reel Marrakech Haouz
        sat_bg = assets["sat_panel_bg"]
        sat_poly = assets["sat_poly_disp"]
        sat_panel_x = 0
        hud_x = 820
        for i in range(s2_n):
            lt = i / float(max(1, s2_n - 1))
            canvas_bgr = np.full((H, W, 3), (11, 20, 12), dtype=np.uint8)
            canvas_bgr[:, sat_panel_x:sat_panel_x + 820] = sat_bg
            base_rgba, overlay, draw = _new_canvas(canvas_bgr)

            poly_fill = [(round(x), round(y)) for x, y in sat_poly]
            draw.polygon(poly_fill, fill=(34, 197, 94, 34))
            draw.line(poly_fill + [poly_fill[0]], fill=(74, 222, 128, 240), width=3)
            for idx_v, (vx, vy) in enumerate(poly_fill, start=1):
                draw.ellipse([(vx - 7, vy - 7), (vx + 7, vy + 7)], fill=(255, 255, 255, 245), outline=(22, 101, 52, 255), width=2)

            sweep_x = int(820 * _ease_in_out(min(1.0, lt * 1.18)))
            if lt < 0.86:
                draw.rectangle([(0, 0), (sweep_x, H)], fill=(52, 211, 153, 18))
                draw.line([(sweep_x, 0), (sweep_x, H)], fill=(110, 231, 135, 230), width=4)

            shown = 0
            for t in sat_trees:
                if t["cx"] <= sweep_x:
                    shown += 1
                    col = _health_rgb(t["health"], t["uncertain"])
                    draw.rectangle([(round(t["x1"]), round(t["y1"])), (round(t["x2"]), round(t["y2"]))], outline=col + (240,), width=2)
                    draw.ellipse([(round(t["cx"] - 2), round(t["cy"] - 2)), (round(t["cx"] + 2), round(t["cy"] + 2))], fill=(255, 255, 255, 230))

            # HUD droite avec vrais chiffres
            draw.rectangle([(hud_x, 0), (W, H)], fill=(11, 22, 13, 255))
            draw.line([(hud_x, 0), (hud_x, H)], fill=(52, 211, 153, 180), width=3)
            draw.text((hud_x + 28, 92), "PARCELLE HAOUZ • ZOOM 19", font=f_tag, fill=(110, 231, 135, 255))
            draw.text((hud_x + 28, 124), f"{shown:03d} OLIVIERS", font=f_kpi_big, fill=(255, 255, 255, 255))
            draw.text((hud_x + 28, 178), f"Sur {len(sat_trees)} couronnes détectées en réel", font=f_small, fill=(167, 243, 208, 255))

            stats_sat = [
                (f"Sains : {sat_sain}", (34, 197, 94)),
                (f"Stress : {sat_stress}", (245, 158, 11)),
                (f"Suspects : {sat_suspect}", (239, 68, 68)),
                (f"Incertains : {sat_unc}", (192, 132, 252)),
            ]
            for si, (stxt, scol) in enumerate(stats_sat):
                sx = hud_x + 28 + (si % 2) * 205
                sy = 232 + (si // 2) * 58
                draw.rounded_rectangle([(sx, sy), (sx + 190, sy + 44)], radius=10, fill=(19, 36, 22, 255), outline=scol + (200,), width=2)
                draw.text((sx + 14, sy + 11), stxt, font=f_tag, fill=(248, 250, 252, 255))

            draw.rounded_rectangle([(hud_x + 28, 376), (W - 28, 650)], radius=14, fill=(16, 30, 18, 255), outline=(74, 222, 128, 150), width=2)
            draw.text((hud_x + 48, 396), "MÉTRIQUES MODÈLE SATELLITE", font=f_tag, fill=(110, 231, 135, 255))
            draw.text((hud_x + 48, 434), f"Précision Esri Z18 : {sat_metrics['precision']*100:.1f}%", font=f_kpi, fill=(255, 255, 255, 255))
            draw.text((hud_x + 48, 474), f"Rappel : {sat_metrics['recall']*100:.1f}%  •  F1 : {sat_metrics['F1']*100:.1f}%", font=f_tag, fill=(203, 213, 225, 255))
            draw.text((hud_x + 48, 514), f"AP50 sim. OTD : {sat_sim['simulated_val_map50']*100:.1f}%", font=f_tag, fill=(167, 243, 208, 255))
            draw.text((hud_x + 48, 558), "YOLO11s • sat-sat_A_otd", font=f_small, fill=(148, 163, 184, 255))
            draw.text((hud_x + 48, 588), "Tuilage haute densité + drapeaux ?", font=f_small, fill=(148, 163, 184, 255))

            _draw_top_hud(draw, global_idx / float(total_frames - 1), "01 • CARTOGRAPHIE SATELLITE RÉELLE", "Haouz Marrakech • Z19", f_tag, f_small)
            _emit(_compose(base_rgba, overlay))

        # SCENE 3 : Drone Meknes (123 arbres) -> OTD Stress (7 arbres dont 6 stress)
        split_f = int(s3_n * 0.54)
        for i in range(s3_n):
            lt = i / float(max(1, s3_n - 1))
            canvas_bgr = np.full((H, W, 3), (10, 18, 24), dtype=np.uint8)
            if i < split_f:
                sl = i / float(max(1, split_f - 1))
                reveal = _ease_out(min(1.0, sl * 1.35))
                panel = _draw_drone_annotated_panel(assets["meknes_bgr"], assets["meknes_res"], 820, H, reveal, False, f_micro)
                canvas_bgr[:, :820] = panel
                base_rgba, overlay, draw = _new_canvas(canvas_bgr)
                draw.rectangle([(820, 0), (W, H)], fill=(12, 22, 32, 255))
                draw.line([(820, 0), (820, H)], fill=(56, 189, 248, 210), width=3)
                draw.text((848, 92), "ORTHOPHOTO DRONE • MEKNÈS", font=f_tag, fill=(125, 211, 252, 255))
                draw.text((848, 126), f"{assets['meknes_res']['totalTrees']} ARBRES", font=f_kpi_big, fill=(255, 255, 255, 255))
                draw.text((848, 180), "Détection tuilée 1440 px sur DJI_0384", font=f_small, fill=(186, 230, 253, 255))
                draw.rounded_rectangle([(848, 240), (W - 28, 495)], radius=14, fill=(16, 32, 46, 255), outline=(56, 189, 248, 180), width=2)
                draw.text((868, 260), "SCORE KAGGLE DRONE V3", font=f_tag, fill=(125, 211, 252, 255))
                draw.text((868, 298), f"AP50 Meknès : {mek_val['AP50']*100:.1f}%", font=f_kpi, fill=(52, 211, 153, 255))
                draw.text((868, 342), f"Rappel : {mek_val['recall']*100:.1f}%  •  F1 : {mek_val['F1']*100:.1f}%", font=f_tag, fill=(255, 255, 255, 255))
                draw.text((868, 382), f"Faux positifs route/bâtis : {mek_val['negative_FP_total']}", font=f_tag, fill=(167, 243, 208, 255))
                draw.text((868, 424), f"AP50 OTD test : {otd_test['AP50']*100:.1f}% (0.0 FP/scène)", font=f_small, fill=(203, 213, 225, 255))
                draw.rounded_rectangle([(848, 522), (W - 28, 636)], radius=14, fill=(18, 36, 22, 255), outline=(74, 222, 128, 170), width=2)
                draw.text((868, 544), "Modèle Unifié Multi-Sites", font=f_tag, fill=(110, 231, 135, 255))
                draw.text((868, 578), "OTD + Meknès + Augmentations Vidéo", font=f_small, fill=(226, 232, 240, 255))
                _draw_top_hud(draw, global_idx / float(total_frames - 1), "02 • IMAGERIE DRONE HAUTE RÉSOLUTION", "Meknès 5472x3648 • Kaggle V3", f_tag, f_small)
                _emit(_compose(base_rgba, overlay))
            else:
                sl = (i - split_f) / float(max(1, s3_n - split_f - 1))
                reveal = _ease_out(min(1.0, sl * 1.45))
                panel = _draw_drone_annotated_panel(assets["otd_bgr"], assets["otd_res"], 820, H, reveal, True, f_micro)
                canvas_bgr[:, :820] = panel
                base_rgba, overlay, draw = _new_canvas(canvas_bgr)
                draw.rectangle([(820, 0), (W, H)], fill=(24, 18, 10, 255))
                draw.line([(820, 0), (820, H)], fill=(245, 158, 11, 220), width=3)
                draw.text((848, 92), "DIAGNOSTIC FOLIAIRE • OTD", font=f_tag, fill=(253, 224, 71, 255))
                draw.text((848, 126), f"{assets['otd_res']['stressCount']} STRESS", font=f_kpi_big, fill=(245, 158, 11, 255))
                draw.text((848, 180), f"Détectés sur {assets['otd_res']['totalTrees']} arbres OTD réels", font=f_small, fill=(254, 240, 138, 255))
                draw.rounded_rectangle([(848, 240), (W - 28, 520)], radius=14, fill=(36, 26, 14, 255), outline=(245, 158, 11, 180), width=2)
                draw.text((868, 262), "BILAN SANITAIRE TEMPS RÉEL", font=f_tag, fill=(251, 191, 36, 255))
                draw.text((868, 306), f"• Arbres Sains : {assets['otd_res']['healthyCount']}", font=f_kpi, fill=(74, 222, 128, 255))
                draw.text((868, 350), f"• Arbres en Stress : {assets['otd_res']['stressCount']}", font=f_kpi, fill=(245, 158, 11, 255))
                draw.text((868, 394), f"• Incertitudes signalées : {assets['otd_res']['uncertainCount']}", font=f_tag, fill=(216, 180, 254, 255))
                draw.text((868, 442), "Balance Gray-World + ExG / GCC", font=f_small, fill=(226, 232, 240, 255))
                draw.text((868, 472), "Alerte précoce avant perte de récolte", font=f_small, fill=(148, 163, 184, 255))
                _draw_top_hud(draw, global_idx / float(total_frames - 1), "02 • DIAGNOSTIC DE SANTÉ FOLIAIRE", "Sains vs Stress Hydrique", f_tag, f_small)
                _emit(_compose(base_rgba, overlay))

        # SCENE 4 : Video Drone tracking RANSAC reel
        tf_list = assets["tracked_frames"]
        for i in range(s4_n):
            lt = i / float(max(1, s4_n - 1))
            f_idx = min(len(tf_list) - 1, int(lt * (len(tf_list) - 1)))
            raw_frame, res = tf_list[f_idx]
            fh, fw = raw_frame.shape[:2]
            vscale = max(820.0 / float(fw), float(H) / max(1.0, fh * 0.86))
            vnw, vnh = int(round(fw * vscale)), int(round(fh * vscale))
            vx0 = max(0, (vnw - 820) // 2)
            vy0 = max(0, (vnh - H) // 2)
            vid_bg = cv2.resize(raw_frame, (vnw, vnh), interpolation=cv2.INTER_CUBIC)[vy0:vy0 + H, vx0:vx0 + 820].copy()

            canvas_bgr = np.full((H, W, 3), (10, 16, 24), dtype=np.uint8)
            canvas_bgr[:, :820] = vid_bg
            base_rgba, overlay, draw = _new_canvas(canvas_bgr)

            for tr in res.get("tracks", []):
                cx = tr["cx"] * fw * vscale - vx0
                cy = tr["cy"] * fh * vscale - vy0
                bw = tr["w"] * fw * vscale
                bh = tr["h"] * fh * vscale
                x1, y1 = max(2, int(round(cx - bw / 2))), max(2, int(round(cy - bh / 2)))
                x2, y2 = min(816, int(round(cx + bw / 2))), min(H - 2, int(round(cy + bh / 2)))
                if x2 <= x1 + 6 or y2 <= y1 + 6:
                    continue
                col = _health_rgb(tr["health"], tr.get("isUncertain", False))
                draw.rectangle([(x1, y1), (x2, y2)], outline=col + (245,), width=3)
                tag = f"#{tr['id']} {tr['health']}{' ?' if tr.get('isUncertain') else ''}"
                tw = int(draw.textlength(tag, font=f_micro)) + 10
                tx = max(4, min(816 - tw - 4, x1))
                ty = max(68, y1 - 20)
                draw.rectangle([(tx, ty), (tx + tw, ty + 18)], fill=col + (235,))
                draw.text((tx + 5, ty + 2), tag, font=f_micro, fill=(10, 18, 9, 255))

            draw.rectangle([(820, 0), (W, H)], fill=(12, 18, 28, 255))
            draw.line([(820, 0), (820, H)], fill=(56, 189, 248, 210), width=3)
            draw.text((848, 92), "VIDÉO DRONE EN MOUVEMENT", font=f_tag, fill=(125, 211, 252, 255))
            draw.text((848, 126), f"{res['cumulativeUniqueTrees']} UNIQUES", font=f_kpi_big, fill=(74, 222, 128, 255))
            draw.text((848, 180), f"En vue : {res['inFrameCount']} arbres  •  0 double comptage", font=f_small, fill=(226, 232, 240, 255))

            draw.rounded_rectangle([(848, 238), (W - 28, 520)], radius=14, fill=(18, 28, 42, 255), outline=(56, 189, 248, 180), width=2)
            draw.text((868, 260), "FLUX OPTIQUE LUCAS-KANADE + RANSAC", font=f_tag, fill=(125, 211, 252, 255))
            draw.text((868, 304), f"AP50 Vidéo : {vid_val['AP50']*100:.1f}%", font=f_kpi, fill=(52, 211, 153, 255))
            draw.text((868, 348), f"Précision : {vid_val['precision']*100:.1f}%", font=f_kpi, fill=(255, 255, 255, 255))
            draw.text((868, 392), f"F1 Score : {vid_val['F1']*100:.1f}%", font=f_tag, fill=(250, 204, 21, 255))
            draw.text((868, 434), "IDs persistants lors des rotations caméra", font=f_small, fill=(203, 213, 225, 255))
            draw.text((868, 466), "Lissage temporel EMA de la santé", font=f_small, fill=(148, 163, 184, 255))

            _draw_top_hud(draw, global_idx / float(total_frames - 1), "03 • TRACKING VIDÉO ANTI-DOUBLONS", "RANSAC Optical Flow • Live", f_tag, f_small)
            _emit(_compose(base_rgba, overlay))

        # SCENE 5 : Finale & lancement plateforme
        for i in range(s5_n):
            lt = i / float(max(1, s5_n - 1))
            t = _ease_out(min(1.0, lt * 1.35))
            base_rgba, overlay, draw = _new_canvas(hero_dark)
            for gx in range(0, W, 64):
                draw.line([(gx, 0), (gx, H)], fill=(52, 211, 153, 18), width=1)
            for gy in range(0, H, 64):
                draw.line([(0, gy), (W, gy)], fill=(52, 211, 153, 18), width=1)

            a_txt = int(255 * t)
            draw.text((W // 2, 195), "OliveSmart Cadastre & IA", font=f_hero, fill=(255, 255, 255, a_txt), anchor="mm")
            draw.text((W // 2, 265), "Carte Satellite  •  Orthophotos Drone  •  Suivi Vidéo Live", font=f_sub, fill=(167, 243, 208, a_txt), anchor="mm")

            pillars = ["Node.js Gateway", "Spring Boot 3", "Python AI Engine", "Kaggle YOLO11s V3"]
            for pi, ptxt in enumerate(pillars):
                px = 140 + pi * 255
                draw.rounded_rectangle([(px, 340), (px + 235, 396)], radius=12, fill=(18, 38, 22, a_txt), outline=(74, 222, 128, a_txt), width=2)
                draw.text((px + 117, 368), ptxt, font=f_tag, fill=(236, 253, 245, a_txt), anchor="mm")

            fill_w = int(640 * _ease_in_out(lt))
            draw.rounded_rectangle([(320, 466), (960, 492)], radius=13, fill=(255, 255, 255, 38), outline=(52, 211, 153, 180), width=2)
            if fill_w > 12:
                draw.rounded_rectangle([(320, 466), (320 + fill_w, 492)], radius=13, fill=(52, 211, 153, 245))
            draw.text((W // 2, 530), "Ouverture automatique de la plateforme interactive...", font=f_tag, fill=(203, 213, 225, a_txt), anchor="mm")

            _draw_top_hud(draw, global_idx / float(total_frames - 1), "OLIVESMART IA • PRÊT", "Lancement...", f_tag, f_small)
            _emit(_compose(base_rgba, overlay))

        proc.stdin.close()
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg encode failed ({proc.returncode}): {err.decode('utf-8', errors='replace')}")

    shutil.copy2(OUT_MP4, STATIC_MP4)
    OLD_WEBM_OUT.unlink(missing_ok=True)
    OLD_WEBM_STATIC.unlink(missing_ok=True)
    return OUT_MP4


if __name__ == "__main__":
    out = build_promo_video()
    print(f"GENERATED_PROMO_MP4: {out} ({out.stat().st_size} bytes)")
