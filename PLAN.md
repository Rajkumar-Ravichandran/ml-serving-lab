# ML Serving Lab — Implementation Plan

> **For agentic workers:** Opus plans; Composer 2.5 builds; Composer reviews via `ds-breadth-portfolio/docs/CODE_REVIEW.md`.

**Goal:** Minimal production-style classifier API with health checks, model metadata, request latency metrics, and a load smoke test.

**Architecture:** FastAPI app loads a sklearn pipeline from `artifacts/model.joblib` (built by `scripts/train.py`). Prometheus-friendly `/metrics` text; structured JSON errors. Docker optional.

**Tech Stack:** Python 3.11+, FastAPI, uvicorn, scikit-learn, joblib, pytest, httpx, ruff.

## Global Constraints

- p95 latency target **&lt; 50 ms** on laptop for batch size 1 (document actual in CASE_STUDY).
- Model version string in every prediction response.
- No external cloud required for demo.

---

## Task 1 — Scaffold

- [x] pyproject, `src/servinglab/`, Makefile, .gitignore

## Task 2 — Train path

- [x] `scripts/train.py` synthetic churn-like data → `artifacts/model.joblib` + `artifacts/metadata.json`

## Task 3 — API

- [x] `GET /health`, `POST /v1/predict`, `GET /metrics`
- [x] Middleware for request duration histogram (in-memory)

## Task 4 — Tests + load

- [x] pytest with TestClient
- [x] `scripts/load_smoke.py` — 500 requests, print p50/p95

## Task 5 — Docs

- [x] README, CASE_STUDY.md, Dockerfile
- [ ] Wave 2: shadow traffic / A-B header stub