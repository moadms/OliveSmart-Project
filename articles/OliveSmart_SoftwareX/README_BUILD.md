# OliveSmart SoftwareX v3.1 Manuscript & Figures Package

## Two-Column Elsevier SoftwareX Layout
- Main source: `olivesmart_softwarex.tex` (`\documentclass[final,5p,times,twocolumn]{elsarticle}`)
- New distinct draw.io & 300-DPI horizontal microservices figure: `figures/arch_olivesmart_v3_services.png` + `diagrams/arch_olivesmart_v3_services.drawio`
- Updated CI/CD activity diagram (117 automated tests: 14 Node + 86 Python + 17 Spring JUnit): `figures/cicd_pipeline_uml.png` + `diagrams/cicd_pipeline_uml.puml`
- Restored 5-fold CV, generalization audit, architecture Pareto trade-off, and Gray-World health agreement figures alongside all live Kaggle V3 / Zero-Esri Satellite / RANSAC tracking plots and UI screenshots.

## How to Compile (Overleaf or Local TeX Live / MiKTeX)
Because `pdflatex` is not installed locally in this Windows environment, compile this directory as a zip or via Overleaf / any TeX Live installation (`elsarticle` class):
```bash
pdflatex olivesmart_softwarex.tex
pdflatex olivesmart_softwarex.tex
```
Run `pdflatex` twice to resolve cross-references and the two-column balanced floats (`dblfloatfix`, `flushend`).

## Verified Figure & Diagram Files (`figures/`)
1. `arch_olivesmart_v3_services.png` — Brand-new 5-tier hybrid microservices diagram (gRPC `:50051`, HTTP fallback `:8000`, RabbitMQ `:5672`, SHA-256 Registry, CI/CD)
2. `seq_pipeline_uml.png` — Dual-scenario PlantUML sequence workflow (Satellite + Moving UAV Video)
3. `cicd_pipeline_uml.png` — Jenkins/Ngrok CI/CD quality gate (`117/117` tests)
4. `ui_satellite_v3.png`, `ui_drone_image_v3.png`, `ui_video_lockstep.png` — Live 2-column GeoAI interface screenshots
5. `fig_qualitative_kaggle.png` — Direct multi-sensor qualitative outputs (Meknes RTK, OTD, Esri Z19, Tracking)
6. `fig_cv.png` — Spatial 5-fold cross-validation (`140` scenes, `10,924` crowns)
7. `fig_overfit.png` — 30-epoch loss curves & train/val/test generalization gap audit
8. `fig_models.png` — 5-fold model comparison & GFLOPs Pareto trade-off
9. `fig_kaggle_v3_results.png`, `fig_kaggle_v3_pr.png`, `fig_kaggle_v3_f1.png`, `fig_kaggle_v3_cm.png` — Unmodified 46-epoch Kaggle Drone V3 learning & validation diagnostics
10. `fig_kaggle_progression.png` — UAV cross-site progression + Zero-Esri Satellite transfer vs DoG
11. `fig_health.png` — Gray-World vs Raw RGB proxy consistency matrix (`N=4,604` crowns)
12. `fig_kaggle_tracking_runtime.png` — Multi-FPS PyrLK RANSAC vs BoT-SORT tracking & CPU warmup latency
