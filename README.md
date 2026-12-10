# Induction Motor Digital Twin

[![CI](https://github.com/Uttam1611/CSIR-NPL-Digital-Twin-Extension/actions/workflows/ci.yml/badge.svg)](https://github.com/Uttam1611/CSIR-NPL-Digital-Twin-Extension/actions/workflows/ci.yml)

A digital twin of a VFD-driven induction motor, built at CSIR-NPL. It diagnoses
bearing faults from vibration, reports **GUM-compliant measurement uncertainty**
for every sensor channel, logs every inference cycle to PostgreSQL as a training
dataset, and lets an operator monitor and control the motor from a live dashboard.

**Live demo:** [dashboard](https://csir-npl-digital-twin-extension.vercel.app) · [API docs](https://digital-twin-api-dzvm.onrender.com/docs) · [health](https://digital-twin-api-dzvm.onrender.com/health)

> The API runs on a free instance that sleeps when idle; the first load can take up to a minute.
> Each visitor gets their own virtual motor: inject a fault or stop the motor from the control panel.

<p align="center">
  <img src="docs/images/dashboard-dark.png" alt="Dashboard showing an outer-race bearing fault detected at 97% confidence" width="900">
</p>

## What it does

| Capability | How |
|---|---|
| Bearing-fault diagnosis | 4-model ensemble (CNN, LSTM, Transformer, Hybrid) stacked by a meta-learner on STFT + Hilbert-envelope features (95.1% on the CWRU bearing dataset). Falls back to physics-based envelope analysis when model artifacts are not deployed. |
| Measurement uncertainty | Type A (rolling-window statistics) and Type B (instrument resolution / datasheet accuracy) combined per GUM: U = k·√(u_A² + u_B²), k = 2. Kept strictly separate from model confidence. |
| Dataset generation | Every cycle (telemetry, prediction, probabilities, uncertainty, feature summary) is written to PostgreSQL in a background task, so a slow or failed write never delays a prediction. |
| Telemetry & control | Edge devices push telemetry and receive start / stop / set-frequency / reset commands through a pending → acked queue; devices are flagged offline after 10 s of silence. |
| Hardware-free demo | A virtual motor with realistic fault signatures (impact trains at BPFO/BPFI/BSF exciting a structural resonance) obeys the same commands as the real controller. |

## Architecture

```mermaid
flowchart LR
  subgraph Edge["Edge (Raspberry Pi / simulator)"]
    S[MPU-6050 vibration<br/>DS18B20 temperature<br/>VFD Modbus registers]
  end
  subgraph API["Backend · FastAPI"]
    P[/predict/] --> F[Feature extraction<br/>STFT + envelope]
    F --> M{Model backend}
    M -->|artifacts present| O[ONNX ensemble +<br/>stacking meta-learner]
    M -->|fallback| E[Envelope analysis]
    P --> U[GUM uncertainty<br/>Type A + Type B]
    P -. background task .-> DB[(PostgreSQL<br/>inference_cycles)]
    T[/telemetry · /commands/] --> H[Telemetry hub<br/>offline detection,<br/>command queue]
  end
  subgraph UI["Dashboard · React"]
    D[Live tiles · trends ·<br/>diagnosis · controls]
  end
  S -->|HTTPS| P
  S -->|HTTPS| T
  D -->|poll / commands| API
```

More detail: [docs/architecture.md](docs/architecture.md) and the decision records in [docs/adr](docs/adr).

## Repository layout

```
backend/            FastAPI service (Python 3.11+)
  app/inference/    feature extraction + model backends
  app/uncertainty/  GUM Type A / Type B / combination
  app/storage/      PostgreSQL pool, schema, repository
  app/telemetry.py  device state + command queue
  app/simulation.py physics-based fault simulator, virtual motor
  tests/            unit, API and PostgreSQL integration tests
dashboard/          React + TypeScript + Vite dashboard
edge/simulator.py   stand-alone edge client (behaves like the Pi controller)
docs/               architecture, ADRs, original extension notes
```

## Run it locally

**Everything in Docker** (Postgres + API + a simulated motor):

```bash
docker compose up --build
# API docs: http://localhost:8000/docs
```

**Dashboard + API for development:**

```bash
make install && make run            # API on :8000 (in-memory store unless a DB is configured)
cd dashboard && npm install && npm run dev   # http://localhost:5173
```

**Drive it like a real device:**

```bash
python edge/simulator.py --api http://localhost:8000 --fault InnerRace --device-id motor-01
# then open http://localhost:5173/?device=motor-01
```

To serve the trained ensemble, place `cnn_model.onnx`, `lstm_model.onnx`,
`transformer_model.onnx`, `hybrid_model.onnx`, `meta_learner.pkl` (and optionally
`feature_config.json`) in `backend/dt_model_artifacts/` and install
`requirements-ml.txt`. `/health` reports which backend is active.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | Vibration window (+ optional VFD/temperature readings) → diagnosis, probabilities, signal features, per-channel uncertainty |
| POST | `/simulate` | Advance a virtual motor one cycle (executes its pending commands) and diagnose it |
| POST | `/telemetry` | Edge device pushes readings; response carries its pending commands |
| POST | `/commands` · `/commands/{id}/ack` | Queue a command · device acknowledges it |
| GET | `/devices` · `/devices/{id}` | Live state, short history, command log |
| GET | `/cycles` · `/cycles/summary` | Recent logged inference cycles · fault counts |
| GET | `/health` · `/ready` · `/metrics` | Liveness · DB readiness · Prometheus metrics |

Interactive OpenAPI docs are served at `/docs`. Set `DT_API_KEY` to require an
`X-API-Key` header on write endpoints.

## Engineering

- **Tests:** 41 backend tests (93% coverage) including real-PostgreSQL integration tests; 8 dashboard tests.
- **CI:** GitHub Actions runs ruff (lint + format), mypy, pytest against a Postgres service, the dashboard type-check/tests/build, and a Docker build with a container smoke test.
- **Config:** 12-factor, all settings via `DT_*` environment variables ([.env.example](.env.example)); no credentials in source.
- **Resilience:** database outages degrade to an in-memory store instead of failing inference; connection pool validates and rebuilds stale connections.
- **Observability:** JSON structured logs with request IDs, Prometheus metrics for latency, predictions per class and persistence failures.
- **Security:** non-root container, input validation and size limits, optional API key, constant-time key comparison, security headers on the dashboard.

## Deployment

| Component | Host (free tier) | Config |
|---|---|---|
| API | Render web service (Docker) | [render.yaml](render.yaml) |
| Database | Neon serverless PostgreSQL | `DT_DATABASE_URL` on Render |
| Dashboard | Vercel | [dashboard/vercel.json](dashboard/vercel.json), `VITE_API_URL` |

Render's free tier sleeps after 15 minutes idle; the dashboard shows a "waking the
server" notice while the first request spins it back up.

## Project status and credits

This repository extends a CSIR-NPL team project (sensor rig, trained models and
the original dashboard were team work). It adds the PostgreSQL dataset pipeline,
the GUM measurement-uncertainty engine, and the restructuring into a tested,
containerised, deployable service with a new dashboard and simulator. The trained model artifacts are not published in this
repository; the hosted demo therefore runs the envelope-analysis fallback, and
`/health` says so. See [docs/extension-notes.md](docs/extension-notes.md) for the
original implementation notes.

<p align="center">
  <img src="assets/DT2.jpeg" alt="Project architecture" width="700">
</p>
