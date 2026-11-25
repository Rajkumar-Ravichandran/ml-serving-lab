# Case study — churn scorer SLA

**Target:** p95 single-request latency &lt; 50 ms on a laptop (batch size 1).

**Setup:** `scripts/train.py` → FastAPI `POST /v1/predict` with timing middleware.

**Typical smoke (500 requests, local uvicorn):** p50 ~2–5 ms, p95 often &lt; 20 ms (document your run in CI or laptop).

**Skeptic:** “Sklearn on one core is not production.”  
**Response:** The product is the **serving contract** (health, version field, metrics text). Swap the artifact, keep the API.