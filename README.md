# ml-serving-lab

Minimal **real-time** classifier API: versioned sklearn model, health check, Prometheus-style latency metrics.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make train
make check
make serve   # http://127.0.0.1:8000
```

Load smoke (server running):

```bash
python scripts/load_smoke.py -n 500
```

## Decision enabled

Ship a model only when **latency and version** are observable on every request.

## Failure mode

Cold start without `artifacts/` crashes at startup — intentional fail-fast.

## Critic

**Skeptic:** “No GPU, no K8s.”  
**Response:** Wave 1 targets **p95 latency and version contract**; orchestration is wave 2+.

See [PLAN.md](PLAN.md) and [CASE_STUDY.md](CASE_STUDY.md).

MIT License.