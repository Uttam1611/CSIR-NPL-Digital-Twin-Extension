import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.simulation import vibration_window


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_backend"] == "envelope-heuristic"
    assert body["storage"] == "in-memory"


def test_predict_returns_prediction_and_uncertainty(client, rng):
    window = vibration_window("OuterRace", rng=rng).tolist()
    r = client.post("/predict", json={"window": window, "rpm": 1797, "current": 3.1, "temperature": 45.0})
    assert r.status_code == 200
    body = r.json()
    assert body["fault_class"] == "OuterRace"
    assert set(body["uncertainty"]) == {"vibration", "current", "temperature"}
    assert r.headers["x-request-id"]


def test_predict_persists_cycle(client, rng):
    client.post("/predict", json={"window": vibration_window("Normal", rng=rng).tolist()})
    rows = client.get("/cycles").json()
    assert len(rows) == 1 and rows[0]["fault_class"] == "Normal"


@pytest.mark.parametrize("payload", [{}, {"window": [1.0] * 10}, {"window": "abc"}])
def test_predict_validates_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_rejects_oversized_window(client):
    assert client.post("/predict", json={"window": [0.0] * 20_001}).status_code == 413


def test_simulate_updates_device_state(client):
    r = client.post("/simulate", json={"fault": "InnerRace", "device_id": "demo"})
    assert r.status_code == 200
    body = r.json()
    assert body["running"] and body["prediction"]["fault_class"] == "InnerRace"
    dev = client.get("/devices/demo").json()
    assert dev["latest"]["online"] and dev["latest"]["fault_class"] == "InnerRace"
    assert client.get("/cycles/summary").json()["total"] == 1


def test_simulate_rejects_unknown_fault(client):
    assert client.post("/simulate", json={"fault": "Rotor"}).status_code == 422


def test_virtual_motor_executes_dashboard_commands(client):
    client.post("/simulate", json={"device_id": "vm", "fault": "OuterRace"})
    client.post("/commands", json={"device_id": "vm", "action": "stop"})
    body = client.post("/simulate", json={"device_id": "vm"}).json()
    assert body["running"] is False and body["prediction"] is None
    assert body["executed_commands"][0]["status"] == "acked"
    client.post("/commands", json={"device_id": "vm", "action": "start"})
    client.post("/commands", json={"device_id": "vm", "action": "reset_fault"})
    client.post("/commands", json={"device_id": "vm", "action": "set_frequency", "value": 40})
    body = client.post("/simulate", json={"device_id": "vm"}).json()
    assert body["running"] and body["injected_fault"] == "Normal"
    assert body["telemetry"]["frequency"] == pytest.approx(40, abs=0.2)
    assert body["prediction"]["fault_class"] == "Normal"


def test_telemetry_and_command_round_trip(client):
    created = client.post("/commands", json={"device_id": "m1", "action": "set_frequency", "value": 40})
    assert created.status_code == 201
    r = client.post("/telemetry", json={"device_id": "m1", "rpm": 1450, "running": True})
    cmds = r.json()["commands"]
    assert [c["action"] for c in cmds] == ["set_frequency"]
    ack = client.post(f"/commands/{cmds[0]['id']}/ack", json={"success": True})
    assert ack.json()["status"] == "acked"
    assert client.get("/commands/pending", params={"device_id": "m1"}).json() == []


def test_set_frequency_bounds(client):
    r = client.post("/commands", json={"device_id": "m1", "action": "set_frequency", "value": 99})
    assert r.status_code == 422


def test_unknown_device_404(client):
    assert client.get("/devices/ghost").status_code == 404


def test_api_key_protects_writes(settings):
    settings.api_key = "s3cret"
    with TestClient(create_app(settings)) as c:
        body = {"device_id": "m1", "action": "start"}
        assert c.post("/commands", json=body).status_code == 401
        assert c.post("/commands", json=body, headers={"X-API-Key": "s3cret"}).status_code == 201
        # reads stay public
        assert c.get("/devices").status_code == 200


def test_metrics_exposed(client):
    client.get("/health")
    assert "dt_http_requests_total" in client.get("/metrics").text


def test_unreachable_database_degrades_to_memory(tmp_path):
    s = Settings(
        env="test",
        model_backend="heuristic",
        artifacts_dir=tmp_path,
        database_url="postgresql://u:p@127.0.0.1:1/none",
        pg_connect_timeout=1,
        log_level="WARNING",
    )
    with TestClient(create_app(s)) as c:
        assert c.get("/health").json()["storage"] == "in-memory"
        w = np.zeros(1000).tolist()
        assert c.post("/predict", json={"window": w}).status_code == 200


def test_virtual_motors_are_bounded(client, monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "MAX_VIRTUAL_MOTORS", 3)
    for i in range(5):
        assert client.post("/simulate", json={"device_id": f"sim-{i}"}).status_code == 200
    assert list(client.app.state.motors) == ["sim-2", "sim-3", "sim-4"]
