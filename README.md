# VisionGuard — AI-Generated vs. Real Image Forensics

[![VisionGuard CI (23L0923)](https://github.com/hadibodla999-tech/23L0923_A2_Ops/actions/workflows/ci.yml/badge.svg)](https://github.com/hadibodla999-tech/23L0923_A2_Ops/actions/workflows/ci.yml)

- **Student:** Abdul Hadi
- **Roll Number:** 23L0923
- **Section:** BCS-7C
- **Toy DVC Repo:** https://github.com/hadibodla999-tech/23L0923_A2_Ops-dvc-toy.git

## Structure
- `src/` — Data download, image audit, visual EDA, and stratified 70/15/15 splitting (`RANDOM_SEED=2026`, `IMAGE_SIZE=224`).
- `notebooks/23L0923_VisionGuard_Training.ipynb` — Google Colab T4 notebook (4-block Baseline CNN, EfficientNetB0 2-stage CosineDecay, Keras Tuner RandomSearch, MLflow 6-run ablation & `@champion`/`@challenger` registry).
- `app/` — Original Flask web application with SQLAlchemy audit trail (`/history`), `/health`, and strict `413`/`415`/`422` validation.
- `Dockerfile`, `Dockerfile.baseline`, `docker-compose.yml` — Multi-stage slim non-root containerization + PostgreSQL Compose stack.
- `evidence/` — Terminal logs, environment checks, and EDA plots.
