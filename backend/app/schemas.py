"""Request/response models for the HTTP API."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from .telemetry import CommandAction


class PredictRequest(BaseModel):
    window: list[float] = Field(..., min_length=64, description="Raw vibration samples at the inference sample rate")
    rpm: Optional[float] = Field(None, ge=0, le=10_000)
    current: Optional[float] = None
    voltage: Optional[float] = None
    frequency: Optional[float] = None
    temperature: Optional[float] = None
    device_id: Optional[str] = Field(None, max_length=64)
    extra_sensors: Optional[dict[str, Any]] = None

    @field_validator("window")
    @classmethod
    def finite(cls, v: list[float]) -> list[float]:
        if any(x != x or x in (float("inf"), float("-inf")) for x in v):
            raise ValueError("window must contain only finite numbers")
        return v


class UncertaintyChannel(BaseModel):
    channel: str
    type_a_standard_uncertainty: float
    type_b_standard_uncertainty: float
    combined_standard_uncertainty: float
    expanded_uncertainty: float
    coverage_factor: float
    n_samples: int


class PredictResponse(BaseModel):
    cycle_id: str
    fault_class: str
    confidence: float = Field(..., description="Model confidence (not measurement uncertainty)")
    probabilities: dict[str, float]
    model_backend: str
    signal: dict[str, float]
    uncertainty: dict[str, UncertaintyChannel]
    window_size: int
    resampled_sr: int
    latency_ms: float


class SimulateRequest(BaseModel):
    device_id: str = Field("sim-motor-01", min_length=1, max_length=64)
    fault: Optional[str] = Field(None, description="Inject this fault into the virtual motor (omit to keep current)")
    severity: Optional[float] = Field(None, ge=0.1, le=3.0)
    load: Optional[float] = Field(None, ge=0.0, le=1.0)


class SimulateResponse(BaseModel):
    device_id: str
    running: bool
    injected_fault: str
    telemetry: dict[str, float]
    prediction: Optional[PredictResponse] = None
    executed_commands: list[dict[str, Any]] = []


class TelemetryIn(BaseModel):
    device_id: str = Field(..., min_length=1, max_length=64)
    rpm: Optional[float] = None
    current: Optional[float] = None
    voltage: Optional[float] = None
    frequency: Optional[float] = None
    temperature: Optional[float] = None
    vibration_rms: Optional[float] = None
    running: Optional[bool] = None
    fault_class: Optional[str] = None
    confidence: Optional[float] = None
    extra: Optional[dict[str, Any]] = None


class CommandIn(BaseModel):
    device_id: str = Field(..., min_length=1, max_length=64)
    action: CommandAction
    value: Optional[float] = Field(None, description="Target frequency in Hz for set_frequency")


class CommandAck(BaseModel):
    success: bool = True
    detail: Optional[str] = Field(None, max_length=500)
