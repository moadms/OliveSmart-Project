<div align="center">
  <img src="assets/olivesmart_logo.png" alt="OliveSmart Logo" width="110" />
</div>

# OliveSmart

*Multi-Scale GeoAI Inventory, Canopy Health Screening & Optical-Flow UAV Tracking*

## Overview

**OliveSmart** is a containerized, multi-protocol GeoAI microservices platform for automated olive tree (*Olea europaea* L.) counting, canopy vigor screening, and UAV video deduplication across **Esri satellite tiles**, **high-resolution drone orthophotos**, and **moving aerial video feeds**.

The platform decouples the web client, API gateway validation, binary gRPC streaming contracts, synchronous inference, asynchronous RabbitMQ batch execution, MySQL persistence, and full observability across isolated Docker containers on `olivesmart-net`, backed by **SHA-256 weight verification**, explicit **uncertainty flags**, and a **134-test CI/CD pipeline**.

## Why OliveSmart?

This platform helps researchers and agricultural engineers deploy auditable, multi-scale olive orchard monitoring across satellite and UAV sensors. Core capabilities include:

### Multi-Scale Satellite & UAV Inventory
Routes multi-vertex GPS polygons across Esri World Imagery Z19/Z18 tiles (`256×256 px`, Python Ray-Casting `cv2.pointPolygonTest`, automatic subdivision up to `28×28` tiles via `satellite_coverage.py`) and processes `5472×3648 px` RTK UAV orthophotos (`1440×1440` tiling with `25%` overlap, interactive `S1..S4` ROI masking, and spectral/pit filtering `ExG >= 8.0`, `GCC >= 0.34`).

### Real-Time Optical-Flow Video Tracking
`DroneVideoTrackerManager` pairs `<= 480 px` downscaled `416 px` YOLO11s detections (`conf=0.35`, texture check `std >= 5.0`) with **Lucas-Kanade** optical flow and **2D RANSAC** homography deduplication (`cumulativeUniqueTrees`) plus exponential moving average health smoothing (`alpha = 0.35`).

### Calibrated Health Proxies & Diagnostic Safety
Keeps uncertified neural leaf-pathology weights locked (`get_health_model()=None`) and reports sky-excluded `320 px` **Gray-World** normalized `ExG = 2G - R - B` and `GCC = G / (R + G + B)` parcel-relative Z-score proxies with dual `ARBRE_INCERTAIN` / `SANTE_INCERTAINE` flags.

### Dual-Transport Microservices & Async Messaging
Uses **HTTP/2 Protobuf gRPC** (`:50051`, `32 MiB` frames) with automatic **Reactor Netty REST fallback** (`:8000`) for synchronous calls, **MySQL 8.0** persistence, and **RabbitMQ 3.13** (`prefetch_count=1` + `olive.dlx` / `dlq.errors` dead-letter queue) for asynchronous batch jobs.

### CPU Optimization & Weight Integrity
Runs satellite `YOLO11s` weights with **OpenVINO FP32** on standard CPUs (`requirements.txt`, `Dockerfile.ai`) alongside async startup warmup, thread pinning, and cryptographic SHA-256 weight verification (`model_registry.py`).

### Full Observability & DevSecOps CI/CD
Ships with **Prometheus**, **Grafana** (`olivesmart-overview`), **Grafana Loki + Promtail** log aggregation, **Apache JMeter** load testing (`0.965` APDEX), **SonarQube** Quality Gate, **Jenkins JCasC**, **Azure DevOps**, and **Terraform** provisioning.

| Workflow | Engine & Pipeline | Technical Details |
| :--- | :--- | :--- |
| **Satellite Cadastral Inventory** | `sat-v2-multisource` (`YOLO11s` + OpenVINO FP32) | Esri Z19 (`~0.25 m/px`) with Z18 fallback (`~0.50 m/px`), atomic `tile_cache/`, Ray-Casting geofencing, `28×28` auto-subdivision, spectral & pit filters |
| **UAV Orthophoto Detection** | `kaggle-v3-multisite` (`YOLO11s`) | Native `1440×1440` tiling (`stride 1080`, `25%` overlap, `conf=0.45`) for `>= 1800 px`, `640 px` pass (`conf=0.30`) for smaller scenes, `/api/v1/experimental/*` isolation |
| **Live UAV Video Tracking** | `DroneVideoTrackerManager` (LK + 2D RANSAC) | `416 px` YOLO pass + optical flow + RANSAC homography deduplication + `alpha = 0.35` EMA health smoothing |
| **Chromatic Calibration & Proxies** | Gray-World normalization + spectral indices | Sky-excluded `320 px` Gray-World normalization, parcel-relative Z-score over `ExG` & `GCC`, `ARBRE_INCERTAIN` / `SANTE_INCERTAINE` flags |

## Built With

[![Java 17](https://img.shields.io/badge/Java-17-ED8B00?style=for-the-badge&logo=openjdk&logoColor=white)](springboot-microservice-olive/pom.xml)
[![Spring Boot](https://img.shields.io/badge/Spring_Boot-3.2.4-6DB33F?style=for-the-badge&logo=springboot&logoColor=white)](springboot-microservice-olive/pom.xml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](Dockerfile.ai)
[![Node.js 20](https://img.shields.io/badge/Node.js-20_Alpine-339933?style=for-the-badge&logo=nodedotjs&logoColor=white)](frontend-react/Dockerfile)
[![JavaScript](https://img.shields.io/badge/JavaScript-ES6-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)](frontend-react/package.json)
[![Leaflet](https://img.shields.io/badge/Leaflet-1.9.4-199900?style=for-the-badge&logo=leaflet&logoColor=white)](frontend-react/package.json)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-CDN-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)](frontend-react/package.json)
[![YOLO11s + OpenVINO](https://img.shields.io/badge/YOLO11s-OpenVINO_FP32-0068B5?style=for-the-badge&logo=intel&logoColor=white)](models/config.json)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](requirements.txt)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](requirements.txt)
[![gRPC HTTP/2](https://img.shields.io/badge/gRPC-HTTP%2F2_Protobuf-244C5A?style=for-the-badge&logo=grpc&logoColor=white)](proto/olive_inference.proto)
[![RabbitMQ 3.13](https://img.shields.io/badge/RabbitMQ-3.13_AMQP-FF6600?style=for-the-badge&logo=rabbitmq&logoColor=white)](docker-compose.yml)
[![MySQL 8.0](https://img.shields.io/badge/MySQL-8.0-4479A1?style=for-the-badge&logo=mysql&logoColor=white)](docker-compose.yml)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](docker-compose.yml)
[![Jenkins](https://img.shields.io/badge/Jenkins-134_Tests-D24939?style=for-the-badge&logo=jenkins&logoColor=white)](Jenkinsfile)
[![Azure DevOps](https://img.shields.io/badge/Azure_DevOps-CI%2FCD-0078D7?style=for-the-badge&logo=azuredevops&logoColor=white)](azure-pipelines.yml)
[![SonarQube](https://img.shields.io/badge/SonarQube-Quality_Gate-4E9BCD?style=for-the-badge&logo=sonarqube&logoColor=white)](sonar-project.properties)
[![Prometheus](https://img.shields.io/badge/Prometheus-Metrics-E6522C?style=for-the-badge&logo=prometheus&logoColor=white)](monitoring/prometheus)
[![Grafana](https://img.shields.io/badge/Grafana-Dashboards-F46800?style=for-the-badge&logo=grafana&logoColor=white)](monitoring/grafana)
[![Grafana Loki](https://img.shields.io/badge/Grafana_Loki-Logs-F46800?style=for-the-badge&logo=grafana&logoColor=white)](monitoring/loki)
[![Apache JMeter](https://img.shields.io/badge/Apache_JMeter-Load_Testing-D22128?style=for-the-badge&logo=apachejmeter&logoColor=white)](tests/jmeter/olivesmart_load_test.jmx)
[![Terraform](https://img.shields.io/badge/Terraform-IaC-623CE4?style=for-the-badge&logo=terraform&logoColor=white)](terraform/main.tf)
[![License](https://img.shields.io/badge/License-MIT_%2F_AGPL--3.0_(Ultralytics)-blue?style=for-the-badge)](LICENSE)

## Software Architecture

OliveSmart runs on a private bridge network (`olivesmart-net`) connecting the Node.js 20 BFF proxy (`:3000`), Spring Boot 3.2.4 API Gateway (`:8080`), dual-protocol Python AI Engine (`:8000` REST / `:50051` gRPC), asynchronous RabbitMQ worker, MySQL 8.0 database, and the Prometheus/Grafana/Loki observability stack.

<div align="center">
  <img src="figures/architecture/olivesmart_unified_architecture.png" alt="OliveSmart Unified Microservices Architecture" width="96%" />
  <br/>
  <sub><i>Figure 1 — Containerized microservices architecture across Frontend BFF, Spring Boot Gateway, gRPC/REST AI Engine, RabbitMQ broker, and AMQP Worker.</i></sub>
</div>

<br/>

<div align="center">
  <img src="figures/architecture/olivesmart_sequence_diagram.png" alt="OliveSmart Sequence Diagram" width="96%" />
  <br/>
  <sub><i>Figure 2 — Runtime sequences: synchronous satellite parcel analysis (top), asynchronous RabbitMQ batch jobs with DLQ isolation (middle), and UAV video frame tracking (bottom).</i></sub>
</div>

| Service / Container | Technology & Port | Primary Endpoints / Queues | Responsibility |
| :--- | :--- | :--- | :--- |
| **`olivesmart-frontend-ui`** | Node.js 20 Alpine (`:3000`) | SPA + `/api/v1/*` proxy (`16 MiB`, `185 s`) | Serves HTML5/JS + Leaflet SPA (`frontend-react/`), HTTP `206` video streaming, `4 MiB` ETag/`304` cache, Gzip, Keep-Alive (`32` sockets), `Server-Timing` |
| **`olivesmart-springboot-gateway`** | Java 17, Spring Boot 3.2.4 (`:8080`) | `/api/v1/parcelles/*`, `/api/v1/experimental/*`, `static/index.html` | Spring MVC/Tomcat ingress + `32`-socket Netty `WebClient` pool (`TCP_NODELAY`), DTO validation, RFC 7807 `ProblemDetail` errors, bounded timeouts (`180 s` / `110 s` / `10 s`), `OliveGrpcClient` |
| **`olivesmart-ai-engine`** | Python 3.11 (`:8000` REST, `:50051` gRPC) | `/api/v1/analyze-parcel`, `/api/v1/analyze-image`, `/api/v1/track-video-frame`, `/api/v1/model-metrics` | Multi-threaded HTTP/1.1 + HTTP/2 Protobuf server, `YOLO11s` (`OpenVINO FP32` + PyTorch), Ray-Casting, Gray-World, LK+RANSAC, SHA-256 registry |
| **`olivesmart-ai-worker`** | Python 3.11 (`rabbitmq_worker.py`) | `satellite.parcel.q`, `drone.image.q`, `drone.video.q` | Asynchronous batch RPC consumer with `prefetch_count=1` back-pressure & `120 s` `RabbitTemplate` reply timeout |
| **`olivesmart-rabbitmq`** | RabbitMQ 3.13 Management (`:5672`, `:15672`) | `olive.analysis.exchange`, `analysis.events.q`, `olive.dlx` -> `dlq.errors` | Durable direct exchange, completion event auditing, and dead-letter fault isolation |
| **`olivesmart-mysql`** | MySQL 8.0 (`:3306`) | `olivesmart` database (`mysql_data` volume) | Relational persistence for Spring Boot gateway analysis records |
| **`prometheus` / `grafana` / `loki` / `promtail`** | Monitoring Stack (`:9090`, `:3001`, `:3100`, `:9080`) | `/actuator/prometheus`, `olivesmart-overview` | Metrics scraping, dashboards, and centralized Docker container log aggregation |
| **`olivesmart-jmeter`** *(profile: `loadtest`)* | Apache JMeter (`tests/jmeter/`) | `olivesmart_load_test.jmx` | Automated SLA load verification (`MAX_ERROR_PCT=2.0`, `MAX_API_P95_MS=2500.0`) |

## Table of Contents

- [Overview](#overview)
- [Why OliveSmart?](#why-olivesmart)
- [Built With](#built-with)
- [Software Architecture](#software-architecture)
- [API Documentation](#api-documentation)
  - [Example Screens](#example-screens)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Usage](#usage)
  - [Demo Video](#demo-video)
- [Benchmarks & Limitations](#benchmarks--limitations)
- [Repository Structure](#repository-structure)
- [Contributing](#contributing)
- [Contact](#contact)
- [License](#license)

---

## API Documentation

The **OliveSmart Gateway** and **Python AI Engine** expose versioned REST, HTTP/2 gRPC, and RabbitMQ AMQP contracts across all geospatial and UAV workflows.

**Primary API Endpoints:**
- Spring Boot Gateway: [`http://localhost:8080/api/v1/parcelles/metriques-modele`](http://localhost:8080/api/v1/parcelles/metriques-modele)
- Python AI Engine: [`http://localhost:8000/api/v1/model-metrics`](http://localhost:8000/api/v1/model-metrics)

### Spring Boot Gateway REST API (`:8080`)

| Method & Route | Upstream Transport | Description |
| :--- | :--- | :--- |
| `POST /api/v1/parcelles/analyser` | gRPC `:50051` -> REST `:8000` fallback | Synchronous satellite cadastral polygon analysis (`180 s` timeout) |
| `POST /api/v1/parcelles/analyser-async` | RabbitMQ AMQP (`olive.analysis.exchange`) | Enqueues asynchronous batch parcel job (`202 Accepted` + `jobId`) |
| `GET /api/v1/parcelles/jobs/{jobId}` | In-memory job store (`OliveMessagingService`) | Polls asynchronous batch job state (`COMPLETE` / `FAILED`) |
| `GET /api/v1/parcelles/transport-status` | Parallel `CompletableFuture` probes | Reports live status of gRPC, RabbitMQ, and HTTP AI health |
| `GET /api/v1/parcelles/metriques-modele` | gRPC `GetModelMetrics` -> REST fallback | Returns verified model cards and SHA-256 readiness (`10 s` timeout) |
| `POST /api/v1/parcelles/analyser-video` | Returns `HTTP 501 Not Implemented` | Directs video streaming to Python `/api/v1/track-video-frame` |
| `GET/POST /api/v1/experimental/*` | HTTP REST `:8000` (`110 s` timeout) | Isolated experimental model routes (`tree-*`, `olive-*`, `drone-v2-*`) |

### Python AI Engine (`:8000` HTTP / `:50051` gRPC) & RabbitMQ AMQP

- **REST Endpoints (`:8000`):** `GET /health`, `GET /api/v1/model-metrics`, `POST /api/v1/analyze-parcel`, `POST /api/v1/analyze-image`, `POST /api/v1/track-video-frame`, `POST /api/v1/reset-video-tracker`
- **gRPC Service ([`proto/olive_inference.proto`](proto/olive_inference.proto)):**
  - `AnalyzeSatelliteParcel(SatelliteParcelRequest) -> (SatelliteParcelResponse)`
  - `AnalyzeDroneImage(DroneImageRequest) -> (DroneImageResponse)` *(raw `bytes` schema)*
  - `StreamVideoTracking(stream VideoFrameRequest) -> (stream VideoFrameResponse)` *(bidirectional raw `bytes` schema)*
  - `GetModelMetrics(ModelMetricsRequest) -> (ModelMetricsResponse)`
- **RabbitMQ Topology (`application-microservices.yml`):**
  - Exchange: `olive.analysis.exchange` (`DirectExchange`, durable)
  - Queues: `satellite.parcel.q` (`olive.satellite.parcel`), `drone.image.q` (`olive.drone.image`), `drone.video.q` (`olive.drone.video`), `analysis.events.q` (`olive.analysis.completed`)
  - Fault Isolation: Task queues dead-letter to `olive.dlx` -> `dlq.errors`; worker consumes with `prefetch_count=1`

### Example Screens

#### Interactive Web Interface — OliveSmart Workflows

<table>
  <tr>
    <td align="center" width="50%">
      <img src="figures/architecture/ui_portal_new.jpg" alt="Presentation Portal" width="100%" /><br/>
      <sub><b>(a) Interactive Portal</b> — Haouz Z19 demo (97 crowns) & Esri Z18 metrics (91.2% precision, 86.4% F1)</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/architecture/ui_satellite_new.jpg" alt="Satellite Dashboard" width="100%" /><br/>
      <sub><b>(b) Satellite Cadastral Mode</b> — 6-vertex Haouz polygon (168 trees, 3×5 Z19 tiles, 6,970 ms)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="figures/architecture/ui_drone_new.jpg" alt="Drone ROI Studio" width="100%" /><br/>
      <sub><b>(c) UAV Orthophoto ROI Studio</b> — Drone V3 over S1-S4 ROI (32 trees, 159 ms, 72% mean conf.)</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/architecture/ui_video_new.jpg" alt="Video Tracking Studio" width="100%" /><br/>
      <sub><b>(d) Live UAV Video Tracking</b> — P1-P4 ROI tracking at 10.5 FPS (21 persistent IDs, 95 ms/frame)</sub>
    </td>
  </tr>
</table>

#### Observability & Messaging — Grafana, Prometheus, Loki & RabbitMQ

<table>
  <tr>
    <td align="center" width="50%">
      <img src="figures/architecture/ui_grafana_monitoring.jpg" alt="Grafana Microservices Overview Dashboard" width="100%" /><br/>
      <sub><b>(a) Grafana Observability Dashboard</b> — Live Prometheus telemetry (<code>olivesmart-overview</code>: gateway/AI uptime, 246 AI inferences, JVM heap & HTTP rate)</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/architecture/ui_prometheus_metrics.jpg" alt="Prometheus Metrics Scraping" width="100%" /><br/>
      <sub><b>(b) Prometheus Telemetry</b> — Target scrape interval series (<code>prometheus_target_interval_length_seconds</code>) across Spring Boot and AI Engine</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="figures/architecture/ui_loki_logs.jpg" alt="Grafana Loki Logs Drilldown" width="100%" /><br/>
      <sub><b>(c) Grafana Loki Log Aggregation</b> — Centralized container log streams via Promtail across <code>ai-engine</code>, <code>grafana</code>, and <code>loki</code></sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/architecture/ui_rabbitmq_queues.jpg" alt="RabbitMQ 3.13.7 Queues and DLX Management" width="100%" /><br/>
      <sub><b>(d) RabbitMQ 3.13.7 Management</b> — Active durable queues (<code>satellite.parcel.q</code>, <code>drone.image.q</code>, <code>drone.video.q</code>, <code>analysis.events.q</code>) and <code>dlq.errors</code></sub>
    </td>
  </tr>
</table>

#### CI/CD, Code Quality & Load Testing — Jenkins, Azure DevOps, SonarQube & JMeter

<table>
  <tr>
    <td align="center" width="50%">
      <img src="figures/architecture/ui_jenkins_pipeline.jpg" alt="Jenkins CI/CD and DevSecOps Pipeline" width="100%" /><br/>
      <sub><b>(e) Jenkins CI/CD & DevSecOps Pipeline</b> — Parallel Node/Python/Maven tests, SonarQube, Gitleaks, Trivy FS & image scans, and automated deployment</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/architecture/ui_azure_pipeline.jpg" alt="Azure DevOps CI/CD Pipeline" width="100%" /><br/>
      <sub><b>(f) Azure DevOps CI/CD Pipeline</b> — Commit <code>c583a5a</code>: 100% tests passed, 93.66% code coverage, DevSecOps checks & Azure VM deployment</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="figures/architecture/ui_sonarqube_quality.jpg" alt="SonarQube Quality Gate" width="100%" /><br/>
      <sub><b>(g) SonarQube Quality Gate</b> — Quality Gate Passed (87.7% overall coverage, 0.8% duplications, 0 high/blocker issues)</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/architecture/ui_jmeter_loadtest.jpg" alt="Apache JMeter Load Test Report" width="100%" /><br/>
      <sub><b>(h) Apache JMeter Load Test</b> — 100% PASS summary with 0.965 APDEX across <code>/actuator/prometheus</code>, <code>/api/v1/analyze-image</code> & gateway routes</sub>
    </td>
  </tr>
</table>

---

## Getting Started

### Prerequisites

Before you begin, ensure you have met the following requirements:

- **Docker Engine** & **Docker Compose** (recommended for the full containerized stack)
- **Git** for version control
- *Optional (for local non-Docker execution):* **Python** (`3.11+`), **Java** (`17+`), **Maven** (`3.9+`), and **Node.js** (`18+` or `20+`)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/moadms/OliveSmart-Project.git
   cd OliveSmart-Project
   ```

2. **Optional: configure CI/CD environment variables (Jenkins + Ngrok)**
   ```bash
   # Copy CI/CD environment template (never commit .env.cicd)
   cp .env.cicd.example .env.cicd
   ```

## Usage

### Start the Full Application (Docker Compose)

1. **Build the application**
   ```bash
   docker compose build
   ```

2. **Run the application**
   ```bash
   docker compose up -d
   docker compose ps
   ```

3. **View logs (Gateway & AI Engine)**
   ```bash
   docker compose logs -f springboot-gateway
   docker compose logs -f ai-engine
   docker compose logs -f ai-worker
   ```

4. **Access the application**
   - **Web Application (Node BFF):** [`http://localhost:3000`](http://localhost:3000)
   - **Spring Boot Gateway & Static UI:** [`http://localhost:8080`](http://localhost:8080)
   - **Python AI Metrics:** [`http://localhost:8000/api/v1/model-metrics`](http://localhost:8000/api/v1/model-metrics)
   - **RabbitMQ Management UI:** [`http://localhost:15672`](http://localhost:15672) *(default: `olivesmart` / `olivesmart`)*
   - **Prometheus & Grafana:** [`http://localhost:9090`](http://localhost:9090) & [`http://localhost:3001`](http://localhost:3001)

### Alternative: Local Development & CI/CD Stack

**Local Development (3 Terminals / PowerShell):**
```powershell
# Terminal 1 - Python AI Inference Engine (:8000 and :50051 when grpcio is installed)
python -m pip install -r requirements.txt
$env:OLIVESMART_MODEL_CONFIG = "$PWD\models\config.json"
python ai_engine_server.py

# Terminal 2 - Java 17 Spring Boot Gateway (:8080)
mvn -f springboot-microservice-olive\pom.xml spring-boot:run

# Terminal 3 - Node.js BFF & Web SPA (:3000)
node frontend-react\server.js
```
Windows batch scripts (`Lancer_Tout_Le_Projet.bat`, `Lancer_Spring_Boot_8080.bat`, `Lancer_Frontend_React_3000.bat`, `Lancer_Tests_JMeter.bat`) are also available at the repository root.

**Jenkins + Ngrok CI/CD Stack (`:8081` & `:4040`):**
```bash
docker compose -f docker-compose.cicd.yml --env-file .env.cicd up -d --build
```

### Automated Verification & Tests

The [`Jenkinsfile`](Jenkinsfile) pipeline runs **134 automated unit and integration tests** plus Docker Compose and `.proto` validation:

```powershell
# 1. Frontend Node.js BFF & UI tests (16/16 passing)
node --test tests/test_frontend.js tests/test_frontend_server.js

# 2. Python AI Engine, gRPC, AMQP, OpenVINO & tiling suite (101 tests; 1 grpcio test runs inside Docker)
python -m unittest discover -s tests -p "test_*.py"

# 3. Spring Boot Gateway JUnit 5 suite & JAR build (17/17 passing)
mvn -f springboot-microservice-olive/pom.xml -B test package

# 4. Docker Compose validation
docker compose -f docker-compose.yml config -q
docker compose -f docker-compose.cicd.yml --env-file .env.cicd config -q
```

### Demo Video

Full walkthrough recording of the running platform across all four workflows (`02:54`):

https://github.com/user-attachments/assets/96516a5c-e574-456a-92a4-e7728af305a1

| Timestamp | Workflow | Actions Shown |
| :---: | :--- | :--- |
| `00:00 - 00:44` | **Presentation Portal** | Interactive landing view showcasing Haouz Z19 (`97` crowns), Meknes UAV (`123` trees), Gray-World ExG/GCC health screening, and Lucas-Kanade video deduplication |
| `00:48 - 01:24` | **Satellite Cadastral Mode** | Drawing and adjusting a GPS polygon over Haouz orchards, executing `4×5` Zoom-19 tiles (`182` trees detected, `72%` health proxy, `7.8 m` mean crown diameter) |
| `01:28 - 01:52` | **UAV Orthophoto ROI Studio** | Selecting ROI `S1-S4` and running `Kaggle Drone V3` (`32` trees detected, `97%` orchard health proxy, bounding-box zoom inspection) |
| `01:56 - 02:54` | **Live UAV Video Tracking** | Defining ROI `P1-P4` and running continuous tracking with persistent IDs (`#1..#28`), deduplicated counter (`Uniques: 28` at `9.3 FPS`), and per-tree confidence |

---

## Benchmarks & Limitations

### Production Model Benchmarks

| Component / Model | Evaluation Benchmark | Metrics |
| :--- | :--- | :--- |
| **Satellite V2 (`sat-v2-multisource`)** | 332 multi-domain val tiles (140 epochs, OpenVINO FP32) | **91.34% mAP50**, **87.71% F1**, **90.81% P**, **84.82% R** |
| **Satellite V2 (Live Esri Tests)** | Menara Airport runway & `22×22` Z18 Haouz estate | **0 runway FP**; **2,247 trees** across 4 auto-Z18 blocks |
| **Drone V3 (`kaggle-v3-multisite`)** | Meknes `tile1440` val (359 trees) / 572 disjoint OTD test scenes | **95.44% AP50** (**88.57% F1**) / **85.98% AP50** (**81.06% F1**, **0.0 neg FP**) |
| **Gray-World Calibration** | Audit over 4,604 unseen crowns (Folds 4-5) | **68.57%** cross-sensor agreement (vs. `47.07%` raw RGB) |
| **LK + RANSAC Video Tracker** | Panning UAV sequence (`1.6-8 FPS` benchmark) | **95-137 unique IDs** vs. `24-37` fragmented IDs (BoT-SORT) |

<details>
<summary>View Drone V3 Training Curves, F1/PR Curves & Confusion Matrix</summary>

<br/>

| Training Convergence (`results.png`) | F1 vs. Confidence (`BoxF1_curve.png`) |
| :---: | :---: |
| <img src="models/drone/eval/results.png" width="100%" /> | <img src="models/drone/eval/BoxF1_curve.png" width="100%" /> |
| **Precision-Recall (`BoxPR_curve.png`)** | **Normalized Confusion Matrix** |
| <img src="models/drone/eval/BoxPR_curve.png" width="100%" /> | <img src="models/drone/eval/confusion_matrix_normalized.png" width="100%" /> |

</details>

### Known Limitations & Additional Documentation
- **Cross-Domain Boundary (`SPADE OC2`):** RGB-trained `Drone V3` does not generalize to 7-channel multispectral `SPADE OC2` TIFF tiles (`1.67% AP50`, `0% F1`).
- **Screening Proxies Only:** Leaf disease weights are disabled (`get_health_model()=None`); `SAIN`, `STRESS`, and `SUSPECT` represent parcel-relative `ExG/GCC` RGB proxies with uncertainty flags.
- **Direct HTTP Video Path:** Live video tracking currently streams frames via HTTP `POST /api/v1/track-video-frame` (`:8000`) while `/api/v1/parcelles/analyser-video` on Spring returns `HTTP 501` (`StreamVideoTracking` gRPC server contract is implemented for future Java proxy wiring).
- **Single-Host Scope:** Targets single-host Docker Compose without Kubernetes autoscaling or gateway JWT/RBAC authentication in `v1.0.0`.
- **Manuscript & Reports:** [SoftwareX Manuscript (`main.pdf`)](figures/architecture/main.pdf) · [Model Benchmark Report (`RAPPORT_MODELES_METRIQUES.tex`)](RAPPORT_MODELES_METRIQUES.tex) · [Dataset & Training Notes (`docs/NOTES_ENTRAINEMENT_DATASETS.md`)](docs/NOTES_ENTRAINEMENT_DATASETS.md)

## Repository Structure

```text
OliveSmart-Project/
├── frontend-react/                  # Node.js 20 BFF server + HTML5/JS + Leaflet SPA (:3000)
├── springboot-microservice-olive/   # Java 17 Spring Boot 3.2.4 API Gateway + static/index.html (:8080)
├── proto/olive_inference.proto      # Shared HTTP/2 gRPC Protobuf contract
├── ai_engine_server.py              # Dual REST (:8000) + gRPC (:50051) AI inference server
├── grpc_ai_service.py               # gRPC servicer (32 MiB binary frames)
├── rabbitmq_worker.py               # Asynchronous AMQP worker (QoS prefetch_count=1)
├── detect_any_polygon.py            # Satellite OpenVINO inference, Esri tile cache & Ray-Casting
├── satellite_coverage.py            # 7x7 single-block & up to 28x28 Z18 auto-subdivision planner
├── drone_media_analyzer.py          # Drone V3 tiling (1440/640), Gray-World & LK+RANSAC video tracker
├── model_registry.py                # SHA-256 weight verification & experimental model loader
├── models/                          # Active Sat V2 (OpenVINO FP32) & Drone V3 weights + metrics
├── monitoring/                      # Prometheus, Grafana dashboards, Loki & Promtail configs
├── terraform/                       # Cloud infrastructure provisioning (IaC)
├── tests/                           # 16 Node.js tests, 101 Python tests, JMeter load suite (+ 17 Spring tests)
├── jenkins/ & ngrok/                # Jenkins JCasC setup & GitHub webhook tunnel config
├── assets/                          # Project logo & compressed HD demo video (8.9 MB)
├── figures/architecture/            # Architecture diagrams, UI/observability screenshots & SoftwareX PDF
├── docs/                            # Archived French dataset & Colab training audit notes
├── docker-compose.yml               # Production microservices + observability stack
├── docker-compose.cicd.yml          # Jenkins + Ngrok CI/CD stack
├── azure-pipelines.yml              # Azure DevOps CI/CD pipeline
├── sonar-project.properties         # SonarQube analysis configuration
└── Jenkinsfile                      # Multi-stack automated DevSecOps pipeline
```

## Contributing

We welcome contributions to **OliveSmart**! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m "feat: add your feature"`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

## Contact

Developed by the **ERIS Team** — *Ecole Marocaine des Sciences de l'Ingenieur (EMSI)* & *Cadi Ayyad University*, Marrakech, Morocco.

### Team & Email:
- **Moad Moussaoui:** [moussaoui9881@gmail.com](mailto:moussaoui9881@gmail.com)
- **Noussaire Benassou:** [noussaire.benassou@emsi-edu.ma](mailto:noussaire.benassou@emsi-edu.ma)
- **Ibrahim Aboud:** [ibrahim.aboud@emsi-edu.ma](mailto:ibrahim.aboud@emsi-edu.ma)
- **Academic Supervisor — Pr. Mohamed Lachgar:** [m.lachgar@uca.ac.ma](mailto:m.lachgar@uca.ac.ma)

## License

This project is licensed under the MIT License - see the [LICENSE](./LICENSE) file for details.

- Deep-learning dependency notice: uses **Ultralytics YOLO11** under **AGPL-3.0** ([`models/satellite/best_openvino_model/metadata.yaml`](models/satellite/best_openvino_model/metadata.yaml)); dataset licenses apply per source (`CC BY 4.0` for OTD, OliveTreeCrownsDb v3, and SPADE OC2).

**OliveSmart** - Multi-Scale GeoAI Inventory, Canopy Health Screening & Optical-Flow UAV Tracking
