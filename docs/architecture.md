# Architecture

## Data flow per inference cycle

```mermaid
sequenceDiagram
  participant Edge as Edge device / virtual motor
  participant API as FastAPI
  participant Model as Model backend
  participant DB as PostgreSQL
  Edge->>API: POST /predict {window, rpm, current, voltage, frequency, temperature}
  API->>API: resample 1 kHz → 12 kHz, STFT + Hilbert envelope → (1, 17, 769)
  API->>Model: features
  Model-->>API: class, confidence, probabilities
  API->>API: GUM uncertainty per channel (Type A window + Type B spec)
  API-->>Edge: response
  API-)DB: INSERT inference_cycles (background task, after response)
  Edge->>API: POST /telemetry
  API-->>Edge: pending commands
  Edge->>API: POST /commands/{id}/ack
```

## Components

| Module | Responsibility | Depends on |
|---|---|---|
| `app/inference/features.py` | Training-identical preprocessing: resampling, STFT magnitude, envelope and envelope spectrum, fixed-shape tensor | numpy, scipy |
| `app/inference/predictors.py` | `Predictor` protocol; ONNX stacking ensemble; envelope-analysis fallback; backend selection | onnxruntime (optional) |
| `app/uncertainty/` | GUM Type A (rolling window), Type B (resolution / datasheet), combination and expansion | stdlib only |
| `app/storage/` | Connection pool with validation and rebuild, idempotent schema, transactional inserts, read queries; in-memory fallback | psycopg2 |
| `app/telemetry.py` | Latest state + bounded history per device, offline detection, command queue | stdlib only |
| `app/services.py` | Orchestrates one cycle and records metrics | the above |
| `app/main.py` | App factory, lifespan wiring, middleware (request IDs, metrics, logging), routes | FastAPI |

`uncertainty/` and `storage/` import nothing from the web layer, so they can be
reused from batch jobs or an on-device build.

## Envelope-analysis fallback

A localized bearing defect produces impacts at a characteristic frequency that
excite a structural resonance. Demodulating the signal (Hilbert envelope) and
taking its spectrum exposes that frequency. For the 6205-2RS bearing:

| Fault | Order of shaft speed |
|---|---|
| Outer race (BPFO) | 3.585 |
| Inner race (BPFI) | 5.415 |
| Ball (2×BSF) | 4.714 |

The predictor measures the envelope-spectrum peak (first three harmonics) at each
defect frequency relative to the spectrum's median, adds an impulsiveness term
from kurtosis and crest factor, and turns those scores into probabilities with a
softmax. A defect is called when its peak is at least 12× the noise floor. It is a
transparent baseline for demos, not a replacement for the trained ensemble.

## Failure modes

| Failure | Behaviour |
|---|---|
| No model artifacts | `auto` backend uses envelope analysis; `/health` reports it |
| DB unreachable at startup | In-memory store; inference unaffected |
| DB drops mid-run | Insert retried with pool rebuild; on failure the row is dropped, logged and counted in `dt_persist_failures_total` |
| Device stops reporting | Marked offline after `DT_DEVICE_OFFLINE_AFTER_S` (10 s) |
| Oversized / invalid input | 413 / 422 before any processing |
