"""Digital Twin API: fault inference, measurement uncertainty, telemetry and control.

Run locally with ``uvicorn app.main:app --reload`` from ``backend/``.
"""

from __future__ import annotations

import logging
import secrets
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Optional

import numpy as np
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import __version__
from .config import Settings, get_settings
from .inference.features import FeatureConfig
from .inference.predictors import build_predictor, load_feature_overrides
from .logging_config import configure_logging
from .metrics import REQUEST_LATENCY, REQUESTS
from .schemas import (
    CommandAck,
    CommandIn,
    PredictRequest,
    PredictResponse,
    SimulateRequest,
    TelemetryIn,
)
from .services import CycleStore, InferenceService
from .simulation import FAULT_TYPES, motor_state, vibration_window
from .storage.config import load_postgres_config
from .storage.connection import PostgresConnectionManager
from .storage.repository import InferenceCycleRepository, InMemoryCycleRepository
from .storage.schema import ensure_schema
from .telemetry import CommandAction, TelemetryHub
from .uncertainty import UncertaintyEngine
from .uncertainty.type_b import load_channel_specs

logger = logging.getLogger("digital_twin.api")


def _feature_config(settings: Settings) -> FeatureConfig:
    overrides = load_feature_overrides(settings.artifacts_dir)
    rows, cols = overrides.get("feature_shape", [settings.feature_rows, settings.feature_cols])
    return FeatureConfig(
        segment_length=overrides.get("segment_length", settings.segment_length),
        training_sr=overrides.get("training_sr", settings.training_sr),
        inference_sr=overrides.get("inference_sr", settings.inference_sr),
        nperseg=overrides.get("nperseg", settings.nperseg),
        noverlap=overrides.get("noverlap", settings.noverlap),
        rows=rows,
        cols=cols,
    )


def _build_store(settings: Settings) -> tuple[CycleStore, Optional[PostgresConnectionManager]]:
    """PostgreSQL when configured and reachable, otherwise an in-memory store.

    Fails soft by design: a database outage must never take inference down.
    """
    configured = settings.database_url or settings.pg_password
    if not configured:
        logger.info("No database configured; using the in-memory cycle store.")
        return InMemoryCycleRepository(), None
    pg_config = load_postgres_config(settings)
    try:
        manager = PostgresConnectionManager(pg_config)
        ensure_schema(manager)
        logger.info("PostgreSQL dataset logging enabled (%s)", pg_config.describe())
        return InferenceCycleRepository(manager, settings.store_feature_matrix), manager
    except Exception as exc:  # noqa: BLE001 - degrade instead of crashing
        logger.warning("PostgreSQL unavailable (%s); falling back to the in-memory store.", exc)
        return InMemoryCycleRepository(), None


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        feature_cfg = _feature_config(settings)
        class_names = load_feature_overrides(settings.artifacts_dir).get("class_names")
        predictor = build_predictor(settings.model_backend, settings.artifacts_dir, feature_cfg, class_names)
        store, pg = _build_store(settings)
        specs_path = str(settings.uncertainty_config_path) if settings.uncertainty_config_path else None
        uncertainty = UncertaintyEngine(
            window_size=settings.type_a_window,
            coverage_factor=settings.coverage_factor,
            channel_specs=load_channel_specs(specs_path),
        )
        app.state.service = InferenceService(predictor, feature_cfg, uncertainty, store, settings.store_feature_matrix)
        app.state.hub = TelemetryHub(offline_after_s=settings.device_offline_after_s)
        app.state.pg = pg
        app.state.started_at = time.time()
        logger.info("Digital Twin API %s ready (model=%s)", __version__, predictor.name)
        yield
        if pg is not None:
            pg.close()

    app = FastAPI(
        title="Digital Twin API",
        version=__version__,
        description="Induction-motor digital twin: bearing-fault inference, GUM measurement "
        "uncertainty, telemetry and remote control.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def observe(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("Unhandled error", extra={"request_id": request_id, "path": request.url.path})
            response = JSONResponse({"detail": "Internal server error", "request_id": request_id}, 500)
        route = request.scope.get("route")
        route_path = getattr(route, "path", "unmatched")
        elapsed = time.perf_counter() - started
        REQUESTS.labels(request.method, route_path, response.status_code).inc()
        REQUEST_LATENCY.labels(route_path).observe(elapsed)
        response.headers["x-request-id"] = request_id
        logger.info(
            "%s %s -> %s",
            request.method,
            request.url.path,
            response.status_code,
            extra={
                "request_id": request_id,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round(elapsed * 1000, 2),
            },
        )
        return response

    def require_key(x_api_key: Optional[str] = Header(None)) -> None:
        if settings.api_key and not (x_api_key and secrets.compare_digest(x_api_key, settings.api_key)):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    def service(request: Request) -> InferenceService:
        return request.app.state.service  # type: ignore[no-any-return]

    def hub(request: Request) -> TelemetryHub:
        return request.app.state.hub  # type: ignore[no-any-return]

    # ── System ────────────────────────────────────────────────
    @app.get("/health", tags=["system"])
    def health(request: Request) -> dict[str, Any]:
        svc = service(request)
        return {
            "status": "ok",
            "version": __version__,
            "model_backend": svc.predictor.name,
            "classes": svc.predictor.class_names,
            "inference_sr": svc.feature_cfg.inference_sr,
            "training_sr": svc.feature_cfg.training_sr,
            "storage": "postgresql" if request.app.state.pg is not None else "in-memory",
            "uptime_s": round(time.time() - request.app.state.started_at, 1),
        }

    @app.get("/ready", tags=["system"])
    def ready(request: Request) -> Response:
        pg = request.app.state.pg
        if pg is not None and not pg.ping():
            return JSONResponse({"status": "degraded", "database": "unreachable"}, 503)
        return JSONResponse({"status": "ready"})

    @app.get("/metrics", tags=["system"], include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ── Inference ─────────────────────────────────────────────
    @app.post("/predict", response_model=PredictResponse, tags=["inference"])
    def predict(req: PredictRequest, background: BackgroundTasks, request: Request) -> dict[str, Any]:
        if len(req.window) > settings.max_window_samples:
            raise HTTPException(413, f"window exceeds {settings.max_window_samples} samples")
        svc = service(request)
        result, record = svc.predict(req)
        background.add_task(svc.persist, record)
        return result

    @app.post("/simulate", response_model=PredictResponse, tags=["inference"])
    def simulate(req: SimulateRequest, background: BackgroundTasks, request: Request) -> dict[str, Any]:
        """Generate a synthetic sensor reading with a chosen fault and run it through the twin."""
        if req.fault not in FAULT_TYPES:
            raise HTTPException(422, f"fault must be one of {list(FAULT_TYPES)}")
        svc = service(request)
        rng = np.random.default_rng()
        state = motor_state(rng, load=req.load, fault=req.fault)
        window = vibration_window(
            req.fault,
            n=svc.feature_cfg.inference_sr,
            fs=svc.feature_cfg.inference_sr,
            rpm=state.rpm,
            severity=req.severity,
            rng=rng,
        )
        pred_req = PredictRequest(
            window=window.tolist(),
            rpm=state.rpm,
            current=state.current,
            voltage=state.voltage,
            frequency=state.frequency,
            temperature=state.temperature,
            device_id=req.device_id,
            extra_sensors={"simulated": True, "injected_fault": req.fault},
        )
        result, record = svc.predict(pred_req)
        background.add_task(svc.persist, record)
        hub(request).ingest(
            req.device_id,
            {
                "rpm": state.rpm,
                "current": state.current,
                "voltage": state.voltage,
                "frequency": state.frequency,
                "temperature": state.temperature,
                "vibration_rms": result["signal"]["rms"],
                "running": True,
                "fault_class": result["fault_class"],
                "confidence": result["confidence"],
                "simulated": True,
            },
        )
        return result

    @app.get("/cycles", tags=["history"])
    def cycles(request: Request, limit: int = Query(50, ge=1, le=500)) -> list[dict[str, Any]]:
        return service(request).store.recent(limit)

    @app.get("/cycles/summary", tags=["history"])
    def cycles_summary(request: Request, hours: int = Query(24, ge=1, le=24 * 30)) -> dict[str, Any]:
        counts = service(request).store.fault_counts(hours)
        return {"hours": hours, "total": sum(counts.values()), "by_class": counts}

    # ── Telemetry & control ──────────────────────────────────
    @app.post("/telemetry", tags=["telemetry"], dependencies=[Depends(require_key)])
    def post_telemetry(body: TelemetryIn, request: Request) -> dict[str, Any]:
        payload = body.model_dump(exclude={"device_id"}, exclude_none=True)
        hub(request).ingest(body.device_id, payload)
        pending = [c.to_dict() for c in hub(request).pending(body.device_id)]
        return {"status": "ok", "commands": pending}

    @app.get("/devices", tags=["telemetry"])
    def devices(request: Request) -> list[dict[str, Any]]:
        return hub(request).devices()

    @app.get("/devices/{device_id}", tags=["telemetry"])
    def device(device_id: str, request: Request, history: int = Query(60, ge=0, le=120)) -> dict[str, Any]:
        h = hub(request)
        latest = h.device(device_id)
        if latest is None:
            raise HTTPException(404, "unknown device")
        return {
            "latest": latest,
            "history": h.history(device_id, history),
            "commands": [c.to_dict() for c in h.commands(device_id)],
        }

    @app.post("/commands", tags=["control"], status_code=201, dependencies=[Depends(require_key)])
    def create_command(body: CommandIn, request: Request) -> dict[str, Any]:
        if body.action is CommandAction.SET_FREQUENCY and (body.value is None or not 0 <= body.value <= 60):
            raise HTTPException(422, "set_frequency needs a value between 0 and 60 Hz")
        return hub(request).enqueue(body.device_id, body.action, body.value).to_dict()

    @app.get("/commands/pending", tags=["control"])
    def pending_commands(request: Request, device_id: str = Query(..., max_length=64)) -> list[dict[str, Any]]:
        return [c.to_dict() for c in hub(request).pending(device_id)]

    @app.post("/commands/{command_id}/ack", tags=["control"], dependencies=[Depends(require_key)])
    def ack_command(command_id: str, body: CommandAck, request: Request) -> dict[str, Any]:
        cmd = hub(request).acknowledge(command_id, body.success, body.detail)
        if cmd is None:
            raise HTTPException(404, "unknown command")
        return cmd.to_dict()

    return app


app = create_app()
