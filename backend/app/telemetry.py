"""Live device state: latest telemetry per device and a pending/ack command queue.

The edge controller (Raspberry Pi, or the simulator) pushes telemetry and polls
for commands; the dashboard reads state and enqueues commands. A device is
reported offline when no telemetry has arrived for ``offline_after_s`` seconds.

State is in-process: it is live, not historical (history is in PostgreSQL), so
losing it on restart only means waiting for the next telemetry push.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from threading import Lock
from typing import Any


class CommandAction(StrEnum):
    START = "start"
    STOP = "stop"
    SET_FREQUENCY = "set_frequency"
    RESET_FAULT = "reset_fault"


class CommandStatus(StrEnum):
    PENDING = "pending"
    ACKED = "acked"
    FAILED = "failed"


@dataclass
class Command:
    device_id: str
    action: CommandAction
    value: float | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: CommandStatus = CommandStatus.PENDING
    created_at: float = field(default_factory=time.time)
    acked_at: float | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["action"] = self.action.value
        d["status"] = self.status.value
        return d


class TelemetryHub:
    def __init__(self, offline_after_s: float = 10.0, history: int = 120, clock: Callable[[], float] = time.time):
        self._offline_after_s = offline_after_s
        self._history_len = history
        self._clock = clock
        self._latest: dict[str, dict[str, Any]] = {}
        self._history: dict[str, deque[dict[str, Any]]] = {}
        self._commands: dict[str, Command] = {}
        self._lock = Lock()

    # ── telemetry ──────────────────────────────────────────────
    def ingest(self, device_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        now = self._clock()
        entry = {**payload, "device_id": device_id, "received_at": now}
        with self._lock:
            self._latest[device_id] = entry
            self._history.setdefault(device_id, deque(maxlen=self._history_len)).append(entry)
        return entry

    def _with_status(self, entry: dict[str, Any], now: float) -> dict[str, Any]:
        age = now - entry["received_at"]
        return {**entry, "age_s": round(age, 2), "online": age <= self._offline_after_s}

    def device(self, device_id: str) -> dict[str, Any] | None:
        now = self._clock()
        with self._lock:
            entry = self._latest.get(device_id)
            return self._with_status(entry, now) if entry else None

    def devices(self) -> list[dict[str, Any]]:
        now = self._clock()
        with self._lock:
            return [self._with_status(e, now) for e in self._latest.values()]

    def history(self, device_id: str, limit: int = 120) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history.get(device_id, ()))[-limit:]

    # ── commands ───────────────────────────────────────────────
    def enqueue(self, device_id: str, action: CommandAction, value: float | None = None) -> Command:
        cmd = Command(device_id=device_id, action=action, value=value)
        with self._lock:
            self._commands[cmd.id] = cmd
        return cmd

    def pending(self, device_id: str) -> list[Command]:
        with self._lock:
            return sorted(
                (c for c in self._commands.values() if c.device_id == device_id and c.status is CommandStatus.PENDING),
                key=lambda c: c.created_at,
            )

    def acknowledge(self, command_id: str, success: bool = True, detail: str | None = None) -> Command | None:
        with self._lock:
            cmd = self._commands.get(command_id)
            if cmd is None:
                return None
            cmd.status = CommandStatus.ACKED if success else CommandStatus.FAILED
            cmd.acked_at = self._clock()
            cmd.detail = detail
            return cmd

    def commands(self, device_id: str, limit: int = 20) -> list[Command]:
        with self._lock:
            items = [c for c in self._commands.values() if c.device_id == device_id]
        return sorted(items, key=lambda c: c.created_at, reverse=True)[:limit]
