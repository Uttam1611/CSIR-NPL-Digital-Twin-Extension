from app.telemetry import CommandAction, CommandStatus, TelemetryHub


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_device_goes_offline_after_timeout():
    clock = Clock()
    hub = TelemetryHub(offline_after_s=10, clock=clock)
    hub.ingest("m1", {"rpm": 1500})
    assert hub.device("m1")["online"] is True
    clock.t += 11
    assert hub.device("m1")["online"] is False


def test_history_is_bounded():
    hub = TelemetryHub(history=3)
    for i in range(5):
        hub.ingest("m1", {"i": i})
    assert [h["i"] for h in hub.history("m1")] == [2, 3, 4]


def test_command_lifecycle():
    hub = TelemetryHub()
    a = hub.enqueue("m1", CommandAction.START)
    b = hub.enqueue("m1", CommandAction.SET_FREQUENCY, 35.0)
    hub.enqueue("m2", CommandAction.STOP)
    assert [c.id for c in hub.pending("m1")] == [a.id, b.id]
    assert hub.acknowledge(a.id).status is CommandStatus.ACKED
    assert hub.acknowledge(b.id, success=False, detail="VFD busy").status is CommandStatus.FAILED
    assert hub.pending("m1") == []
    assert hub.acknowledge("nope") is None
