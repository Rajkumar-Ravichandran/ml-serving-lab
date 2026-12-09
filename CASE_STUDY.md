# Case study — churn scorer serving latency

**Target:** p95 single-request latency below 50 ms on a laptop (batch size 1).

## Observed smoke run

One sequential run of the documented smoke client sent 500 requests to a local Uvicorn
server after generating the sample model with `make train`:

| Environment | Requests | p50 | p95 | Mean |
|---|---:|---:|---:|---:|
| macOS 27.2, Apple silicon (arm64), Python 3.12.4 | 500 | 0.95 ms | 1.30 ms | 1.05 ms |

Reproduce with the server running in one terminal and
`python scripts/load_smoke.py -n 500` in another. The measurement is sequential and includes
the local HTTP round trip; it is a smoke result from one laptop and one run, not a production
SLA or a concurrent-load benchmark. Record fresh results for the machine and deployment
being evaluated.

**Skeptic:** “Sklearn on one core is not production.”  
**Response:** The product is the **serving contract** (health, version field, metrics text).
Swap the artifact, keep the API. This benchmark measures that local contract's basic
request path, not production capacity.
