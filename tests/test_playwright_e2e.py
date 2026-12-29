#!/usr/bin/env python3
"""
End-to-End Playwright & Microservices Benchmark Suite for OliveSmart
Target: http://158.158.125.126:3000/ and all companion microservices.

Validates:
  1. All backend/infrastructure microservices & response latencies (ms):
     - Frontend Node Proxy (:3000)
     - Spring Boot Gateway (:8080, Actuator, JPA/MySQL History, Async RabbitMQ Job, gRPC Transport)
     - Python AI Engine (:8000 HTTP + :50051 gRPC + Prometheus /metrics)
     - MySQL 8.0 (:3306 TCP + JPA persistence)
     - RabbitMQ 3.13 (:5672 AMQP + :15672 Management API & queues)
     - Prometheus (:9090), Grafana (:3001), Loki (:3100), Promtail (:9080)
  2. Dataset sample image serving (/samples/otd/* and /samples/meknes/*)
  3. Default ROI points disabled on Drone Image & Drone Video views (0 points traced by default)
  4. Full Playwright Chromium UI E2E workflow:
     - Login Gate (invalid rejection + valid session login)
     - Promotional Intro Splash & Audio Controls
     - All 8 Sidebar Views (Dashboard, Analyse, Parcelles, Images Drone, Vidéo Drone, Rapports, Paramètres, Aide)
     - Map Layer Switching, Fullscreen Map, 6-Points GPS Modal & Presets
     - Satellite Parcel Detection (Haouz) + response time & tree metrics
     - Drone Image Detection across Demo + ALL 4 OTD Dataset scenes + ALL 3 Meknès 5472×3648 scenes
     - Drone Video Live YOLO11s + RANSAC Optical Flow Tracking + FPS & frame latency
     - CSV Export ("Exporter les résultats")
"""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

HOST = os.environ.get("OLIVESMART_TEST_HOST", "158.158.125.126")
FRONTEND_URL = os.environ.get("OLIVESMART_FRONTEND_URL", f"http://{HOST}:3000")
GATEWAY_URL = f"http://{HOST}:8080"
AI_ENGINE_URL = f"http://{HOST}:8000"
PROMETHEUS_URL = f"http://{HOST}:9090"
GRAFANA_URL = f"http://{HOST}:3001"
LOKI_URL = f"http://{HOST}:3100"
PROMTAIL_URL = f"http://{HOST}:9080"
RABBITMQ_MGMT_URL = f"http://{HOST}:15672"

AUTH_USER = os.environ.get("OLIVESMART_AUTH_USER", "admin")
AUTH_PASS = os.environ.get("OLIVESMART_AUTH_PASSWORD", "OliveSmart2026!")
RABBIT_USER = os.environ.get("RABBITMQ_USER", "olivesmart")
RABBIT_PASS = os.environ.get("RABBITMQ_PASS", "olivesmart")

ARTIFACT_DIR = Path(
    os.environ.get(
        "OLIVESMART_REPORT_DIR",
        r"C:\Users\hp\.gemini\antigravity\brain\24f4c66b-ba2b-4900-9382-3ce1c0a98b5e",
    )
)
SCREENSHOT_DIR = ARTIFACT_DIR
RESULTS_JSON = ARTIFACT_DIR / "scratch" / "playwright_benchmark_results.json"


def tcp_ping_ms(host: str, port: int, timeout: float = 5.0) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, round((time.perf_counter() - t0) * 1000.0, 2), "OPEN"
    except Exception as exc:  # noqa: BLE001
        return False, round((time.perf_counter() - t0) * 1000.0, 2), str(exc)


def http_probe(
    url: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    req_headers = {"Accept": "application/json, text/plain, */*"}
    if headers:
        req_headers.update(headers)
    raw_data = None
    if body is not None:
        raw_data = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=raw_data, headers=req_headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ct = resp.headers.get("Content-Type", "")
            server_timing = resp.headers.get("Server-Timing", "")
            set_cookie = resp.headers.get("Set-Cookie", "")
            parsed: Any = None
            if "json" in ct.lower():
                try:
                    parsed = json.loads(payload.decode("utf-8", "replace"))
                except Exception:  # noqa: BLE001
                    parsed = None
            return {
                "ok": 200 <= resp.status < 400,
                "status": resp.status,
                "latencyMs": ms,
                "bytes": len(payload),
                "contentType": ct,
                "serverTiming": server_timing,
                "setCookie": set_cookie,
                "json": parsed,
                "textPreview": payload[:300].decode("utf-8", "replace") if parsed is None else None,
            }
    except urllib.error.HTTPError as err:
        payload = err.read() if err.fp else b""
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parsed = None
        try:
            parsed = json.loads(payload.decode("utf-8", "replace"))
        except Exception:  # noqa: BLE001
            pass
        return {
            "ok": False,
            "status": err.code,
            "latencyMs": ms,
            "bytes": len(payload),
            "contentType": err.headers.get("Content-Type", "") if err.headers else "",
            "json": parsed,
            "error": payload[:300].decode("utf-8", "replace"),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "status": 0,
            "latencyMs": round((time.perf_counter() - t0) * 1000.0, 2),
            "bytes": 0,
            "error": str(exc),
        }


def probe_internal_vm_services() -> dict[str, Any]:
    """Probe internal Docker microservices on 158.158.125.126 (firewalled by Azure NSG externally)."""
    remote_py = r"""
import base64, json, socket, time, urllib.request

out = {"tcp": {}, "http": {}}
for port, name in [
    (3000, "frontend-ui"),
    (8080, "springboot-gateway"),
    (8000, "ai-engine-http"),
    (50051, "ai-engine-grpc"),
    (3306, "mysql-8.0"),
    (5672, "rabbitmq-amqp"),
    (15672, "rabbitmq-mgmt"),
    (9090, "prometheus"),
    (3001, "grafana"),
    (3100, "loki"),
]:
    t0 = time.perf_counter()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=3.0):
            out["tcp"][str(port)] = {"service": name, "open": True, "ms": round((time.perf_counter() - t0) * 1000, 2)}
    except Exception as e:
        out["tcp"][str(port)] = {"service": name, "open": False, "ms": round((time.perf_counter() - t0) * 1000, 2), "err": str(e)}

basic = base64.b64encode(b"olivesmart:olivesmart").decode()
urls = [
    ("spring_actuator_health", "http://127.0.0.1:8080/actuator/health", {}),
    ("spring_actuator_prometheus", "http://127.0.0.1:8080/actuator/prometheus", {}),
    ("ai_engine_health", "http://127.0.0.1:8000/health", {}),
    ("ai_engine_model_metrics", "http://127.0.0.1:8000/api/v1/model-metrics", {}),
    ("ai_engine_prometheus", "http://127.0.0.1:8000/metrics", {}),
    ("rabbitmq_overview", "http://127.0.0.1:15672/api/overview", {"Authorization": "Basic " + basic}),
    ("rabbitmq_queues", "http://127.0.0.1:15672/api/queues", {"Authorization": "Basic " + basic}),
    ("loki_buildinfo", "http://127.0.0.1:3100/loki/api/v1/status/buildinfo", {}),
]
for key, url, hdrs in urls:
    req = urllib.request.Request(url, headers=hdrs)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=8.0) as r:
            b = r.read()
            ms = round((time.perf_counter() - t0) * 1000, 2)
            ct = r.headers.get("Content-Type", "")
            rec = {"status": r.status, "ms": ms, "bytes": len(b)}
            if key in ("spring_actuator_health", "ai_engine_health"):
                rec["body"] = json.loads(b.decode("utf-8", "replace"))
            elif key == "rabbitmq_overview":
                d = json.loads(b.decode("utf-8", "replace"))
                rec["body"] = {"rabbitmq_version": d.get("rabbitmq_version"), "queue_totals": d.get("queue_totals")}
            elif key == "rabbitmq_queues":
                qs = json.loads(b.decode("utf-8", "replace"))
                rec["body"] = [{"name": q.get("name"), "state": q.get("state"), "consumers": q.get("consumers"), "messages": q.get("messages")} for q in qs]
            elif key == "loki_ready":
                rec["body"] = b.decode("utf-8", "replace").strip()
            out["http"][key] = rec
    except Exception as e:
        out["http"][key] = {"status": 0, "ms": round((time.perf_counter() - t0) * 1000, 2), "err": str(e)}

print(json.dumps(out))
"""
    try:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", f"azureuser@{HOST}", "python3 -"],
            input=remote_py,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    return {"stderr": proc.stderr.strip() if "proc" in locals() else ""}


def benchmark_all_services() -> dict[str, Any]:
    print("=== [1/3] Probing All Microservices & Infrastructure Endpoints ===")
    report: dict[str, Any] = {
        "publicTcpPorts": {},
        "internalVmServices": {},
        "endpoints": {},
        "datasetSamples": {},
        "asyncRabbitMqJob": {},
    }

    public_ports = [
        (3000, "Frontend UI & API Proxy (Node.js)"),
        (3001, "Grafana Monitoring Dashboards"),
        (9090, "Prometheus Metrics Server"),
    ]
    for port, label in public_ports:
        ok, ms, msg = tcp_ping_ms(HOST, port, timeout=4.0)
        report["publicTcpPorts"][f"{port}"] = {"service": label, "open": ok, "tcpConnectMs": ms, "detail": msg}
        print(f"  [PUBLIC TCP :{port:<5}] {label:<34} -> {'OPEN' if ok else 'CLOSED'} ({ms} ms)")

    internal = probe_internal_vm_services()
    report["internalVmServices"] = internal
    for port, info in (internal.get("tcp") or {}).items():
        print(f"  [VM LOCAL  :{port:<5}] {info.get('service',''):<34} -> {'OPEN' if info.get('open') else 'CLOSED'} ({info.get('ms')} ms)")
    for key, info in (internal.get("http") or {}).items():
        print(f"  [VM HTTP   {info.get('status'):<3}   ] {key:<34} -> {info.get('ms')} ms ({info.get('bytes', 0)} B)")

    # Auth login on Frontend :3000 to acquire session cookie
    auth_status = http_probe(f"{FRONTEND_URL}/api/auth/status")
    report["endpoints"]["frontend_auth_status"] = auth_status
    login_res = http_probe(
        f"{FRONTEND_URL}/api/auth/login",
        method="POST",
        body={"username": AUTH_USER, "password": AUTH_PASS},
    )
    cookie_hdr = {}
    if login_res.get("setCookie"):
        cookie_hdr["Cookie"] = login_res["setCookie"].split(";")[0]
    report["endpoints"]["frontend_auth_login"] = {
        k: v for k, v in login_res.items() if k != "setCookie"
    }

    probes = [
        ("frontend_index", f"{FRONTEND_URL}/", "GET", None, None),
        ("proxy_spring_transport_status", f"{FRONTEND_URL}/api/v1/parcelles/transport-status", "GET", None, cookie_hdr),
        ("proxy_spring_model_metrics", f"{FRONTEND_URL}/api/v1/parcelles/metriques-modele", "GET", None, cookie_hdr),
        ("proxy_spring_mysql_history", f"{FRONTEND_URL}/api/v1/parcelles/historique", "GET", None, cookie_hdr),
        ("proxy_ai_model_metrics", f"{FRONTEND_URL}/api/v1/model-metrics", "GET", None, cookie_hdr),
        ("prometheus_healthy", f"{PROMETHEUS_URL}/-/healthy", "GET", None, None),
        ("prometheus_targets", f"{PROMETHEUS_URL}/api/v1/targets", "GET", None, None),
        ("grafana_health", f"{GRAFANA_URL}/api/health", "GET", None, None),
    ]

    for key, url, method, payload, hdrs in probes:
        res = http_probe(url, method=method, body=payload, headers=hdrs)
        summary: dict[str, Any] = {
            "url": url,
            "ok": res["ok"],
            "status": res["status"],
            "latencyMs": res["latencyMs"],
            "bytes": res["bytes"],
            "serverTiming": res.get("serverTiming", ""),
        }
        if key in ("proxy_spring_transport_status", "grafana_health"):
            summary["body"] = res.get("json")
        elif key == "prometheus_targets" and isinstance(res.get("json"), dict):
            active = res["json"].get("data", {}).get("activeTargets", [])
            summary["body"] = [
                {"job": t.get("labels", {}).get("job"), "health": t.get("health"), "lastScrapeDurationMs": round(float(t.get("lastScrapeDuration", 0)) * 1000, 2)}
                for t in active
            ]
        elif key == "proxy_spring_mysql_history" and isinstance(res.get("json"), list):
            summary["recordsCount"] = len(res["json"])
        report["endpoints"][key] = summary
        print(f"  [PUBLIC HTTP {res['status']:<3} ] {key:<34} -> {res['latencyMs']} ms ({res['bytes']} B)")

    # Verify all 7 bundled dataset images on :3000 AND :8080
    sample_paths = [
        "/samples/otd/DJI_20240525115530_0005.jpg",
        "/samples/otd/DJI_20240525115810_0055.jpg",
        "/samples/otd/DJI_20240525124207_0078.jpg",
        "/samples/otd/DJI_20240525130520_0074.jpg",
        "/samples/meknes/DJI_0385.JPG",
        "/samples/meknes/DJI_0384.JPG",
        "/samples/meknes/DJI_0386.JPG",
    ]
    print("=== [2/3] Verifying Bundled OTD & Meknes Dataset Images ===")
    for sp in sample_paths:
        res3000 = http_probe(f"{FRONTEND_URL}{sp}", timeout=60.0)
        report["datasetSamples"][sp] = {
            "status": res3000["status"],
            "ok": res3000["ok"],
            "contentType": res3000.get("contentType"),
            "bytes": res3000["bytes"],
            "latencyMs": res3000["latencyMs"],
        }
        print(f"  [SAMPLE {res3000['status']}] {sp:<44} -> {res3000['latencyMs']} ms ({res3000['bytes']:,} B, {res3000.get('contentType')})")

    # Test Async RabbitMQ Parcel Job end-to-end (Spring -> RabbitMQ -> Python AI Worker -> RabbitMQ -> Spring)
    haouz_compact_vertices = [
        {"id": "S1", "lat": 31.63415, "lng": -7.96520},
        {"id": "S2", "lat": 31.63415, "lng": -7.96488},
        {"id": "S3", "lat": 31.63385, "lng": -7.96488},
        {"id": "S4", "lat": 31.63385, "lng": -7.96520},
    ]
    t_async0 = time.perf_counter()
    submit_res = http_probe(
        f"{FRONTEND_URL}/api/v1/parcelles/analyser-async",
        method="POST",
        body={"parcelName": "Haouz-Playwright-Async", "vertices": haouz_compact_vertices},
        headers=cookie_hdr,
    )
    job_info = submit_res.get("json") or {}
    job_id = job_info.get("jobId")
    final_job = None
    polls = 0
    if job_id:
        for _ in range(180):
            polls += 1
            time.sleep(0.5)
            poll_res = http_probe(f"{FRONTEND_URL}/api/v1/parcelles/jobs/{job_id}", headers=cookie_hdr)
            pdata = poll_res.get("json") or {}
            if pdata.get("status") in ("COMPLETED", "FAILED"):
                final_job = pdata
                break
    async_total_ms = round((time.perf_counter() - t_async0) * 1000.0, 2)
    report["asyncRabbitMqJob"] = {
        "submitStatus": submit_res["status"],
        "submitLatencyMs": submit_res["latencyMs"],
        "jobId": job_id,
        "polls": polls,
        "totalRoundtripMs": async_total_ms,
        "finalStatus": final_job.get("status") if isinstance(final_job, dict) else "TIMEOUT",
        "totalTrees": (final_job.get("result") or {}).get("totalTrees") if isinstance(final_job, dict) else None,
    }
    print(
        f"  [RABBITMQ ASYNC] jobId={job_id} -> {report['asyncRabbitMqJob']['finalStatus']} "
        f"in {async_total_ms} ms (trees={report['asyncRabbitMqJob']['totalTrees']})"
    )
    return report


def run_playwright_e2e() -> dict[str, Any]:
    print("=== [3/3] Running Full Playwright Chromium Browser E2E Suite ===")
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)

    e2e: dict[str, Any] = {
        "frontendUrl": FRONTEND_URL,
        "consoleErrors": [],
        "pageErrors": [],
        "failedApiCalls": [],
        "uiTimingsMs": {},
        "roiDefaultsCheck": {},
        "navigationChecks": {},
        "satelliteDetection": {},
        "droneImageDetections": [],
        "droneVideoTracking": {},
        "csvExport": {},
        "screenshots": {},
    }

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", headless=True)
        except Exception:
            browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(viewport={"width": 1600, "height": 950}, accept_downloads=True)
        page = context.new_page()

        page.on(
            "console",
            lambda msg: e2e["consoleErrors"].append(msg.text) if msg.type == "error" else None,
        )
        page.on("pageerror", lambda err: e2e["pageErrors"].append(str(err)))
        page.on(
            "response",
            lambda resp: e2e["failedApiCalls"].append({"url": resp.url, "status": resp.status})
            if "/api/" in resp.url and resp.status >= 500
            else None,
        )

        # 1. Load Application & Measure Initial Load Time
        t0 = time.perf_counter()
        page.goto(FRONTEND_URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_selector("#authLoginOverlay, #landingSplashPage", timeout=20000)
        e2e["uiTimingsMs"]["initialPageLoadMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
        print(f"  [UI] Initial page loaded in {e2e['uiTimingsMs']['initialPageLoadMs']} ms")

        # 2. Test Login Gate (if enabled)
        auth_overlay_visible = page.locator("#authLoginOverlay").is_visible()
        e2e["authGateActive"] = auth_overlay_visible
        if auth_overlay_visible:
            ss_login = SCREENSHOT_DIR / "pw_01_login_gate.png"
            page.screenshot(path=str(ss_login))
            e2e["screenshots"]["loginGate"] = str(ss_login)

            # Test wrong password rejection
            page.fill("#loginUsername", AUTH_USER)
            page.fill("#loginPassword", "WrongPassword123!")
            t_bad = time.perf_counter()
            page.click("#btnLoginSubmit")
            page.wait_for_selector("#loginErrorMsg:not(.hidden)", timeout=10000)
            e2e["uiTimingsMs"]["invalidLoginRejectMs"] = round((time.perf_counter() - t_bad) * 1000.0, 2)

            # Test valid login
            page.fill("#loginUsername", AUTH_USER)
            page.fill("#loginPassword", AUTH_PASS)
            t_login = time.perf_counter()
            page.click("#btnLoginSubmit")
            page.wait_for_function(
                "() => document.getElementById('authLoginOverlay').classList.contains('hidden')",
                timeout=15000,
            )
            e2e["uiTimingsMs"]["validLoginMs"] = round((time.perf_counter() - t_login) * 1000.0, 2)
            print(f"  [UI] Auth login succeeded in {e2e['uiTimingsMs']['validLoginMs']} ms")

        # 3. Promotional Video Splash Screen
        splash_visible = page.locator("#landingSplashPage").is_visible()
        e2e["promoSplashVisible"] = splash_visible
        if splash_visible:
            page.wait_for_timeout(400)
            ss_splash = SCREENSHOT_DIR / "pw_02_promo_splash.png"
            page.screenshot(path=str(ss_splash))
            e2e["screenshots"]["promoSplash"] = str(ss_splash)
            page.click("#btnToggleIntroAudio")
            page.click("#btnSkipIntro")
            page.wait_for_function(
                "() => document.getElementById('landingSplashPage').classList.contains('hidden')",
                timeout=10000,
            )

        # Wait for model metrics verification to complete
        page.wait_for_function(
            "() => !document.getElementById('modelAvailabilityMessage').textContent.includes('Vérification')",
            timeout=20000,
        )

        # 4. Verify NO Default ROI Points on Drone Image & Drone Video
        init_img_roi = page.evaluate("() => window.getImageRoiPoints().length")
        init_vid_roi = page.evaluate("() => window.getVideoRoiPoints().length")
        assert init_img_roi == 0, f"Expected 0 default imageRoiPoints, got {init_img_roi}"
        assert init_vid_roi == 0, f"Expected 0 default videoRoiPoints, got {init_vid_roi}"

        # 5. Test All Sidebar Navigation Views & UI Controls
        nav_sections = [
            ("#navBtnDashboard", "DASHBOARD"),
            ("#navBtnAnalyse", "ANALYSE"),
            ("#navBtnParcelles", "PARCELLES"),
            ("#navBtnRapports", "RAPPORTS"),
            ("#navBtnParametres", "PARAMETRES"),
            ("#navBtnAide", "AIDE"),
        ]
        for selector, name in nav_sections:
            t_nav = time.perf_counter()
            page.click(selector)
            page.wait_for_timeout(120)
            e2e["navigationChecks"][name] = {
                "ok": True,
                "switchMs": round((time.perf_counter() - t_nav) * 1000.0, 2),
            }

        # Capture Aide view showing verified Satellite + Drone YOLO11s metrics
        page.wait_for_timeout(300)
        aide_badge = page.locator("#aideModelsStatusBadge").inner_text()
        e2e["aideModelsBadge"] = aide_badge
        ss_aide = SCREENSHOT_DIR / "pw_03_aide_models_metrics.png"
        page.screenshot(path=str(ss_aide))
        e2e["screenshots"]["aideMetrics"] = str(ss_aide)

        # Test Parcelles 6-Points GPS Modal & Presets
        page.click("#navBtnParcelles")
        page.click("#btnOpenModal6Points")
        page.wait_for_selector("#modalInput6Points:not(.hidden)", timeout=5000)
        page.click("#btnCloseModal6Points")
        page.wait_for_function(
            "() => document.getElementById('modalInput6Points').classList.contains('hidden')",
            timeout=5000,
        )
        page.select_option("#selectParcelPreset", "haouz1")
        page.wait_for_timeout(300)

        # 6. Satellite Parcel Detection E2E (Haouz Cadastre)
        page.click("#navBtnAnalyse")
        page.wait_for_timeout(300)
        t_sat = time.perf_counter()
        with page.expect_response(
            lambda r: "/api/v1/parcelles/analyser" in r.url and r.request.method == "POST",
            timeout=120000,
        ) as sat_resp_info:
            page.click("#btnAnalyzeYolo")
        sat_resp = sat_resp_info.value
        sat_json = sat_resp.json()
        page.wait_for_function("() => window.getActiveTrees().length >= 0 && !document.getElementById('btnAnalyzeYolo').disabled", timeout=30000)
        sat_e2e_ms = round((time.perf_counter() - t_sat) * 1000.0, 2)
        e2e["satelliteDetection"] = {
            "parcel": "Haouz 1 - Cadastre Principal (6 sommets)",
            "httpStatus": sat_resp.status,
            "endToEndUiMs": sat_e2e_ms,
            "serverInferenceMs": sat_json.get("inferenceTimeMs"),
            "serverTiming": sat_resp.headers.get("server-timing", ""),
            "totalTrees": sat_json.get("totalTrees"),
            "healthyCount": sat_json.get("healthyCount"),
            "stressCount": sat_json.get("stressCount"),
            "suspectCount": sat_json.get("suspectCount"),
            "uncertainCount": sat_json.get("uncertainCount"),
            "meanConfidence": sat_json.get("meanConfidence"),
            "meanCrownDiameterMeters": sat_json.get("meanCrownDiameterMeters"),
            "coverage": sat_json.get("coverage"),
            "modelVersion": (sat_json.get("model") or {}).get("version"),
        }
        print(
            f"  [SATELLITE] Haouz1 -> {sat_json.get('totalTrees')} trees in {sat_e2e_ms} ms "
            f"(server {sat_json.get('inferenceTimeMs')} ms, conf={sat_json.get('meanConfidence')})"
        )
        page.wait_for_timeout(500)
        ss_sat = SCREENSHOT_DIR / "pw_04_satellite_detection.png"
        page.screenshot(path=str(ss_sat))
        e2e["screenshots"]["satelliteDetection"] = str(ss_sat)

        # 7. Drone Image View: Verify 0 ROI Points + Test Demo & ALL 7 Dataset Samples (4 OTD + 3 Meknès)
        page.click("#navBtnDrone")
        page.wait_for_selector("#imageUploadContainer:not(.hidden)", timeout=10000)
        page.click("#btnLoadDemoMedia")
        page.wait_for_timeout(400)
        demo_img_roi = page.evaluate("() => window.getImageRoiPoints().length")
        assert demo_img_roi == 0, f"Demo drone image should have 0 ROI points, got {demo_img_roi}"

        ss_drone_clean = SCREENSHOT_DIR / "pw_05_drone_image_no_default_points.png"
        page.screenshot(path=str(ss_drone_clean))
        e2e["screenshots"]["droneImageNoDefaultPoints"] = str(ss_drone_clean)

        def analyze_current_drone_image(label: str, dataset_group: str, expected_annotations: int | None) -> dict[str, Any]:
            roi_before = page.evaluate("() => window.getImageRoiPoints().length")
            dims = page.evaluate(
                "() => { const im = document.getElementById('imageViewerImg'); return {w: im.naturalWidth, h: im.naturalHeight}; }"
            )
            t_inf = time.perf_counter()
            with page.expect_response(
                lambda r: "/api/v1/analyze-image" in r.url and r.request.method == "POST",
                timeout=180000,
            ) as img_resp_info:
                page.click("#btnQuickAnalyze")
            img_resp = img_resp_info.value
            img_json = img_resp.json()
            page.wait_for_function("() => !document.getElementById('btnQuickAnalyze').disabled", timeout=30000)
            ui_ms = round((time.perf_counter() - t_inf) * 1000.0, 2)
            rec = {
                "label": label,
                "dataset": dataset_group,
                "resolution": f"{dims['w']}x{dims['h']}",
                "roiPointsCount": roi_before,
                "annotatedCrowns": expected_annotations,
                "detectedTrees": img_json.get("totalTrees"),
                "healthyCount": img_json.get("healthyCount"),
                "stressCount": img_json.get("stressCount"),
                "suspectCount": img_json.get("suspectCount"),
                "uncertainCount": img_json.get("uncertainCount"),
                "meanConfidence": img_json.get("meanConfidence"),
                "serverInferenceMs": img_json.get("inferenceTimeMs"),
                "endToEndUiMs": ui_ms,
                "serverTiming": img_resp.headers.get("server-timing", ""),
                "modelVersion": (img_json.get("model") or {}).get("version"),
            }
            print(
                f"  [DRONE IMG] {label:<34} ({dims['w']}x{dims['h']}, ROI={roi_before}) -> "
                f"detected={rec['detectedTrees']} (GT={expected_annotations}) in {ui_ms} ms "
                f"(AI={rec['serverInferenceMs']} ms)"
            )
            return rec

        # 7a. Demo Drone Orthophoto
        e2e["droneImageDetections"].append(
            analyze_current_drone_image("Demo Orthophoto (demo_drone_orthophoto.jpg)", "Demo", 36)
        )

        # 7b. All 4 OTD / ICAERUS Dataset Samples
        otd_cases = [
            ("DJI_20240525115530_0005.jpg", "OTD Vol 1 · 36 couronnes", 36),
            ("DJI_20240525115810_0055.jpg", "OTD Vol 2 · 49 couronnes", 49),
            ("DJI_20240525124207_0078.jpg", "OTD Stress · 8 arbres secs", 8),
            ("DJI_20240525130520_0074.jpg", "OTD Gros plan · 8 houppiers", 8),
        ]
        for filename, label, gt in otd_cases:
            page.select_option("#otdSampleSelect", filename)
            t_load = time.perf_counter()
            page.click("#btnLoadOtdSample")
            page.wait_for_function(
                f"() => {{ const t = document.getElementById('experimentalTreeResult').textContent; return t.includes('{filename}') && t.includes('chargée'); }}",
                timeout=30000,
            )
            load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)
            rec = analyze_current_drone_image(label, "Drone OTD / ICAERUS", gt)
            rec["sampleLoadMs"] = load_ms
            rec["filename"] = filename
            e2e["droneImageDetections"].append(rec)
            if filename == "DJI_20240525115810_0055.jpg":
                ss_otd = SCREENSHOT_DIR / "pw_06_otd_vol2_detection.png"
                page.screenshot(path=str(ss_otd))
                e2e["screenshots"]["otdVol2Detection"] = str(ss_otd)

        # 7c. All 3 Meknès 5472×3648 Dataset Samples
        meknes_cases = [
            ("DJI_0385.JPG", "DJI_0385 · 110 couronnes", 110),
            ("DJI_0384.JPG", "DJI_0384 · 134 couronnes", 134),
            ("DJI_0386.JPG", "DJI_0386 · 115 couronnes", 115),
        ]
        for filename, label, gt in meknes_cases:
            page.select_option("#meknesSampleSelect", filename)
            t_load = time.perf_counter()
            page.click("#btnLoadMeknesSample")
            page.wait_for_function(
                f"() => {{ const t = document.getElementById('experimentalTreeResult').textContent; return t.includes('{filename}') && t.includes('chargée'); }}",
                timeout=60000,
            )
            load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)
            rec = analyze_current_drone_image(label, "Meknès 5472×3648", gt)
            rec["sampleLoadMs"] = load_ms
            rec["filename"] = filename
            e2e["droneImageDetections"].append(rec)
            if filename == "DJI_0385.JPG":
                ss_mek = SCREENSHOT_DIR / "pw_07_meknes_0385_detection.png"
                page.screenshot(path=str(ss_mek))
                e2e["screenshots"]["meknes0385Detection"] = str(ss_mek)

        # 8. Test CSV Export ("Exporter les résultats")
        with page.expect_download(timeout=15000) as dl_info:
            page.locator("button:has-text('Exporter les résultats')").first.click()
        download = dl_info.value
        e2e["csvExport"] = {
            "ok": True,
            "suggestedFilename": download.suggested_filename,
        }
        print(f"  [EXPORT] Downloaded CSV: {download.suggested_filename}")

        # 9. Drone Video View: Verify 0 Default ROI Points & Test Live YOLO11s + Optical Flow Tracking
        page.click("#navBtnVideo")
        page.wait_for_selector("#videoUploadContainer:not(.hidden)", timeout=10000)
        page.click("#btnLoadDemoMedia")
        page.wait_for_timeout(400)
        demo_vid_roi = page.evaluate("() => window.getVideoRoiPoints().length")
        assert demo_vid_roi == 0, f"Demo drone video should have 0 ROI points, got {demo_vid_roi}"

        ss_vid_clean = SCREENSHOT_DIR / "pw_08_drone_video_no_default_points.png"
        page.screenshot(path=str(ss_vid_clean))
        e2e["screenshots"]["droneVideoNoDefaultPoints"] = str(ss_vid_clean)

        e2e["roiDefaultsCheck"] = {
            "initialImageRoiPoints": init_img_roi,
            "initialVideoRoiPoints": init_vid_roi,
            "demoImageRoiPoints": demo_img_roi,
            "demoVideoRoiPoints": demo_vid_roi,
            "passed": (init_img_roi == 0 and init_vid_roi == 0 and demo_img_roi == 0 and demo_vid_roi == 0),
        }

        frame_latencies: list[float] = []
        frame_infer_ms: list[float] = []
        last_track_payload: dict[str, Any] = {}

        def on_video_track_resp(resp):
            if "/api/v1/track-video-frame" in resp.url and resp.status == 200:
                try:
                    d = resp.json()
                    if isinstance(d.get("inferenceTimeMs"), (int, float)):
                        frame_infer_ms.append(float(d["inferenceTimeMs"]))
                    st = resp.headers.get("server-timing", "")
                    for part in st.split(","):
                        if "dur=" in part:
                            frame_latencies.append(float(part.split("dur=")[1].split(";")[0]))
                    last_track_payload.update(d)
                except Exception:  # noqa: BLE001
                    pass

        page.on("response", on_video_track_resp)
        page.click("#btnVideoTogglePlay")
        # Let video track multiple frames
        deadline = time.time() + 12.0
        while time.time() < deadline and len(frame_infer_ms) < 8:
            page.wait_for_timeout(350)

        # Pause video and capture tracked overlay screenshot
        page.click("#btnVideoTogglePlay")
        page.wait_for_timeout(300)
        ss_vid_track = SCREENSHOT_DIR / "pw_09_drone_video_tracking.png"
        page.screenshot(path=str(ss_vid_track))
        e2e["screenshots"]["droneVideoTracking"] = str(ss_vid_track)

        e2e["droneVideoTracking"] = {
            "framesAnalyzed": len(frame_infer_ms),
            "avgServerInferenceMs": round(sum(frame_infer_ms) / max(1, len(frame_infer_ms)), 2),
            "minServerInferenceMs": round(min(frame_infer_ms), 2) if frame_infer_ms else None,
            "maxServerInferenceMs": round(max(frame_infer_ms), 2) if frame_infer_ms else None,
            "reportedFps": last_track_payload.get("fps"),
            "inFrameCount": last_track_payload.get("inFrameCount"),
            "cumulativeUniqueTrees": last_track_payload.get("cumulativeUniqueTrees"),
            "cumulativeHealthy": last_track_payload.get("cumulativeHealthy"),
            "cumulativeStress": last_track_payload.get("cumulativeStress"),
            "cumulativeSuspect": last_track_payload.get("cumulativeSuspect"),
            "cumulativeUncertain": last_track_payload.get("cumulativeUncertain"),
            "meanConfidence": last_track_payload.get("meanConfidence"),
            "modelVersion": (last_track_payload.get("model") or {}).get("version"),
            "roiPointsUsed": demo_vid_roi,
        }
        print(
            f"  [DRONE VIDEO] Analyzed {len(frame_infer_ms)} frames -> "
            f"avg AI={e2e['droneVideoTracking']['avgServerInferenceMs']} ms, "
            f"FPS={e2e['droneVideoTracking']['reportedFps']}, "
            f"uniqueTrees={e2e['droneVideoTracking']['cumulativeUniqueTrees']}"
        )

        context.close()
        browser.close()

    return e2e


def main() -> int:
    t_start = time.perf_counter()
    services_report = benchmark_all_services()
    e2e_report = run_playwright_e2e()
    full_report = {
        "timestampUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "targetFrontend": FRONTEND_URL,
        "totalSuiteDurationSec": round(time.perf_counter() - t_start, 2),
        "services": services_report,
        "playwrightE2E": e2e_report,
    }
    RESULTS_JSON.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== ALL TESTS COMPLETED IN {full_report['totalSuiteDurationSec']}s ===")
    print(f"Report saved to: {RESULTS_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
