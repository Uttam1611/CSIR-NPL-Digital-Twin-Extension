"""Inference service: features -> prediction -> uncertainty -> persistence."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional, Protocol

import numpy as np

from .inference.features import FeatureConfig, feature_summary, preprocess_window, signal_stats
from .inference.predictors import Predictor
from .metrics import INFERENCE_LATENCY, PERSIST_FAILURES, PREDICTIONS
from .schemas import PredictRequest
from .storage.models import InferenceCycleRecord
from .uncertainty import UncertaintyEngine

logger = logging.getLogger("digital_twin.service")


class CycleStore(Protocol):
    def insert(self, record: InferenceCycleRecord) -> bool: ...
    def recent(self, limit: int = 50) -> list[dict[str, Any]]: ...
    def fault_counts(self, hours: int = 24) -> dict[str, int]: ...


class InferenceService:
    def __init__(
        self,
        predictor: Predictor,
        feature_cfg: FeatureConfig,
        uncertainty: UncertaintyEngine,
        store: CycleStore,
        store_feature_matrix: bool = False,
    ):
        self.predictor = predictor
        self.feature_cfg = feature_cfg
        self.uncertainty = uncertainty
        self.store = store
        self.store_feature_matrix = store_feature_matrix

    def predict(self, req: PredictRequest) -> tuple[dict[str, Any], InferenceCycleRecord]:
        started = time.perf_counter()
        window = np.asarray(req.window, dtype=np.float32)
        features = preprocess_window(window, self.feature_cfg)
        prediction = self.predictor.predict(features, window, req.rpm)
        stats = signal_stats(window)

        # Measurement uncertainty (GUM) is separate from model confidence.
        readings = {
            "vibration": stats["rms"],
            "current": req.current,
            "voltage": req.voltage,
            "frequency": req.frequency,
            "temperature": req.temperature,
        }
        results = self.uncertainty.evaluate({k: v for k, v in readings.items() if v is not None})
        uncertainty = UncertaintyEngine.as_dict(results)
        vib: Optional[Any] = results.get("vibration")

        extra = dict(req.extra_sensors or {})
        if req.device_id:
            extra["device_id"] = req.device_id
        record = InferenceCycleRecord(
            rpm=req.rpm,
            current_a=req.current,
            voltage_v=req.voltage,
            frequency_hz=req.frequency,
            temperature_c=req.temperature,
            vibration_rms_g=stats["rms"],
            fault_class=prediction.fault_class,
            confidence=prediction.confidence,
            model_probabilities=prediction.probabilities,
            type_a_uncertainty=vib.type_a_standard_uncertainty if vib else None,
            type_b_uncertainty=vib.type_b_standard_uncertainty if vib else None,
            combined_uncertainty=vib.combined_standard_uncertainty if vib else None,
            uncertainty_detail=uncertainty,
            extra_sensors=extra or None,
            preprocessed_features=feature_summary(features),
            feature_matrix_shape=list(features.shape),
            feature_matrix_bytes=features.tobytes() if self.store_feature_matrix else None,
            inference_sr_hz=self.feature_cfg.inference_sr,
            target_sr_hz=self.feature_cfg.training_sr,
            window_size=self.feature_cfg.segment_length,
        )

        latency = time.perf_counter() - started
        INFERENCE_LATENCY.observe(latency)
        PREDICTIONS.labels(fault_class=prediction.fault_class).inc()

        response = {
            "cycle_id": str(record.cycle_uuid),
            "fault_class": prediction.fault_class,
            "confidence": prediction.confidence,
            "probabilities": prediction.probabilities,
            "model_backend": self.predictor.name,
            "signal": {k: round(v, 6) for k, v in stats.items()},
            "uncertainty": uncertainty,
            "window_size": self.feature_cfg.segment_length,
            "resampled_sr": self.feature_cfg.training_sr,
            "latency_ms": round(latency * 1000, 2),
        }
        return response, record

    def persist(self, record: InferenceCycleRecord) -> None:
        """Runs as a background task, after the response has been sent."""
        if not self.store.insert(record):
            PERSIST_FAILURES.inc()
            logger.warning("Inference cycle %s was not persisted", record.cycle_uuid)
