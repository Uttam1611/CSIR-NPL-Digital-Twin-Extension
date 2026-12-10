"""Application settings, loaded from environment variables (prefix ``DT_``).

Every runtime knob lives here so the rest of the code never reads ``os.environ``
directly. Locally, values can come from a ``.env`` file; in deployment they come
from the platform's secret manager.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DT_", env_file=".env", extra="ignore")

    env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    log_json: bool = False

    # ── Model ──────────────────────────────────────────────────
    # "onnx": the trained CNN/LSTM/Transformer/Hybrid ensemble + stacking meta-learner.
    # "heuristic": a transparent signal-statistics classifier for demos and CI,
    #              used when the trained artifacts are not available.
    # "auto": use "onnx" when the artifacts exist, otherwise fall back to "heuristic".
    model_backend: Literal["auto", "onnx", "heuristic"] = "auto"
    artifacts_dir: Path = Path("./dt_model_artifacts")

    # ── Signal processing ─────────────────────────────────────
    segment_length: int = 2048
    training_sr: int = 12000
    inference_sr: int = 1000
    nperseg: int = 512
    noverlap: int = 384
    feature_rows: int = 17
    feature_cols: int = 769
    max_window_samples: int = 20_000

    # ── Uncertainty ────────────────────────────────────────────
    type_a_window: int = 30
    coverage_factor: float = 2.0
    uncertainty_config_path: Optional[Path] = None

    # ── PostgreSQL ─────────────────────────────────────────────
    # Either a full URL (what Neon/Render/Railway hand out) or discrete fields.
    database_url: Optional[str] = None
    pg_host: str = "localhost"
    pg_port: int = 5432
    pg_database: str = "digital_twin"
    pg_user: str = "digital_twin"
    pg_password: str = ""
    pg_sslmode: str = "prefer"
    pg_minconn: int = 1
    pg_maxconn: int = 5
    pg_connect_timeout: int = 5
    store_feature_matrix: bool = False

    # ── Telemetry / dashboard ─────────────────────────────────
    device_offline_after_s: float = 10.0
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    # When set, write endpoints require header ``X-API-Key: <value>``.
    api_key: Optional[str] = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
