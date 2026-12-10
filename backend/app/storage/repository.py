"""
InferenceCycleRepository — writes InferenceCycleRecord rows to PostgreSQL.

Every insert runs inside an explicit transaction: commit on success, rollback
on any failure, so a partially-written row can never land in the table.

A storage failure (DB down, network blip that survived the connection
manager's retries, etc.) is logged and returns False rather than raising --
losing one row of historical logging should not be able to break the live
/predict response path that the dashboard and control loop depend on.
"""

import gzip
import logging
from collections import deque
from datetime import UTC, datetime, timedelta
from threading import Lock
from typing import Any, Optional

from psycopg2.extras import Json, RealDictCursor

from .connection import PostgresConnectionManager
from .models import InferenceCycleRecord

logger = logging.getLogger("digital_twin.storage")

INSERT_SQL = """
INSERT INTO inference_cycles (
    cycle_uuid, rpm, current_a, voltage_v, frequency_hz, temperature_c, vibration_rms_g,
    fault_class, confidence, model_probabilities,
    ohim, rul_hours, health_score,
    type_a_uncertainty, type_b_uncertainty, combined_uncertainty, uncertainty_detail,
    extra_sensors, preprocessed_features, feature_matrix_shape, feature_matrix_bytes,
    inference_sr_hz, target_sr_hz, window_size
) VALUES (
    %(cycle_uuid)s, %(rpm)s, %(current_a)s, %(voltage_v)s, %(frequency_hz)s, %(temperature_c)s, %(vibration_rms_g)s,
    %(fault_class)s, %(confidence)s, %(model_probabilities)s,
    %(ohim)s, %(rul_hours)s, %(health_score)s,
    %(type_a_uncertainty)s, %(type_b_uncertainty)s, %(combined_uncertainty)s, %(uncertainty_detail)s,
    %(extra_sensors)s, %(preprocessed_features)s, %(feature_matrix_shape)s, %(feature_matrix_bytes)s,
    %(inference_sr_hz)s, %(target_sr_hz)s, %(window_size)s
)
"""


def _json(value: Optional[Any]) -> Optional[Json]:
    return Json(value) if value is not None else None


class InferenceCycleRepository:
    def __init__(self, conn_manager: PostgresConnectionManager, store_feature_matrix: bool = False):
        self._conn_manager = conn_manager
        self._store_feature_matrix = store_feature_matrix

    def insert(self, record: InferenceCycleRecord) -> bool:
        params = {
            "cycle_uuid": str(record.cycle_uuid),
            "rpm": record.rpm,
            "current_a": record.current_a,
            "voltage_v": record.voltage_v,
            "frequency_hz": record.frequency_hz,
            "temperature_c": record.temperature_c,
            "vibration_rms_g": record.vibration_rms_g,
            "fault_class": record.fault_class,
            "confidence": record.confidence,
            "model_probabilities": _json(record.model_probabilities),
            "ohim": record.ohim,
            "rul_hours": record.rul_hours,
            "health_score": record.health_score,
            "type_a_uncertainty": record.type_a_uncertainty,
            "type_b_uncertainty": record.type_b_uncertainty,
            "combined_uncertainty": record.combined_uncertainty,
            "uncertainty_detail": _json(record.uncertainty_detail),
            "extra_sensors": _json(record.extra_sensors),
            "preprocessed_features": _json(record.preprocessed_features),
            "feature_matrix_shape": list(record.feature_matrix_shape) if record.feature_matrix_shape else None,
            "feature_matrix_bytes": self._encode_feature_matrix(record.feature_matrix_bytes),
            "inference_sr_hz": record.inference_sr_hz,
            "target_sr_hz": record.target_sr_hz,
            "window_size": record.window_size,
        }
        try:
            with self._conn_manager.get_connection() as conn:
                try:
                    with conn.cursor() as cur:
                        cur.execute(INSERT_SQL, params)
                    conn.commit()
                    return True
                except Exception:
                    conn.rollback()
                    raise
        except Exception as e:
            logger.error("Failed to persist inference cycle %s: %s", record.cycle_uuid, e)
            return False

    def _encode_feature_matrix(self, raw: Optional[bytes]) -> Optional[bytes]:
        if not self._store_feature_matrix or raw is None:
            return None
        return gzip.compress(raw)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn_manager.get_connection() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(SELECT_RECENT_SQL, {"limit": limit})
            rows = cur.fetchall()
        return [_row_to_summary(r) for r in rows]

    def fault_counts(self, hours: int = 24) -> dict[str, int]:
        with self._conn_manager.get_connection() as conn, conn.cursor() as cur:
            cur.execute(FAULT_COUNTS_SQL, {"hours": hours})
            return {fault: int(n) for fault, n in cur.fetchall()}


SELECT_RECENT_SQL = """
SELECT cycle_uuid, recorded_at, rpm, current_a, voltage_v, frequency_hz, temperature_c,
       vibration_rms_g, fault_class, confidence, combined_uncertainty, uncertainty_detail
FROM inference_cycles
ORDER BY recorded_at DESC
LIMIT %(limit)s
"""

FAULT_COUNTS_SQL = """
SELECT fault_class, count(*) FROM inference_cycles
WHERE recorded_at > now() - make_interval(hours => %(hours)s)
GROUP BY fault_class
"""


def _row_to_summary(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["cycle_uuid"] = str(out["cycle_uuid"])
    out["recorded_at"] = out["recorded_at"].isoformat()
    return out


class InMemoryCycleRepository:
    """Bounded in-process store used when PostgreSQL is not configured.

    Keeps the dashboard's history view working in demos; data is lost on restart.
    """

    def __init__(self, capacity: int = 500):
        self._rows: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._lock = Lock()

    def insert(self, record: InferenceCycleRecord) -> bool:
        row = {
            "cycle_uuid": str(record.cycle_uuid),
            "recorded_at": datetime.now(UTC).isoformat(),
            "rpm": record.rpm,
            "current_a": record.current_a,
            "voltage_v": record.voltage_v,
            "frequency_hz": record.frequency_hz,
            "temperature_c": record.temperature_c,
            "vibration_rms_g": record.vibration_rms_g,
            "fault_class": record.fault_class,
            "confidence": record.confidence,
            "combined_uncertainty": record.combined_uncertainty,
            "uncertainty_detail": record.uncertainty_detail,
        }
        with self._lock:
            self._rows.appendleft(row)
        return True

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._rows)[:limit]

    def fault_counts(self, hours: int = 24) -> dict[str, int]:
        cutoff = (datetime.now(UTC) - timedelta(hours=hours)).isoformat()
        counts: dict[str, int] = {}
        with self._lock:
            for r in self._rows:
                if r["recorded_at"] >= cutoff and r["fault_class"]:
                    counts[r["fault_class"]] = counts.get(r["fault_class"], 0) + 1
        return counts
