"""Runs against a real PostgreSQL when DT_TEST_DATABASE_URL is set (CI provides one)."""

import os

import pytest

from app.storage.config import PostgresConfig
from app.storage.connection import PostgresConnectionManager
from app.storage.models import InferenceCycleRecord
from app.storage.repository import InferenceCycleRepository
from app.storage.schema import ensure_schema

DSN = os.environ.get("DT_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="DT_TEST_DATABASE_URL not set")


@pytest.fixture
def repo():
    manager = PostgresConnectionManager(PostgresConfig(dsn=DSN))
    ensure_schema(manager)
    ensure_schema(manager)  # idempotent
    with manager.get_connection() as conn, conn.cursor() as cur:
        cur.execute("TRUNCATE inference_cycles")
        conn.commit()
    yield InferenceCycleRepository(manager, store_feature_matrix=True)
    manager.close()


def test_insert_and_read_back(repo):
    rec = InferenceCycleRecord(
        rpm=1797,
        fault_class="Ball",
        confidence=0.9,
        model_probabilities={"Ball": 0.9},
        uncertainty_detail={"vibration": {}},
        feature_matrix_shape=[1, 17, 769],
        feature_matrix_bytes=b"\x00" * 16,
    )
    assert repo.insert(rec) is True
    rows = repo.recent(10)
    assert rows[0]["cycle_uuid"] == str(rec.cycle_uuid)
    assert repo.fault_counts(1) == {"Ball": 1}


def test_duplicate_cycle_is_rolled_back(repo):
    rec = InferenceCycleRecord(fault_class="Normal")
    assert repo.insert(rec) is True
    assert repo.insert(rec) is False  # unique cycle_uuid
    assert len(repo.recent(10)) == 1
