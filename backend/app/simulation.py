"""Synthetic induction-motor sensor data with realistic bearing-fault signatures.

Used by the edge simulator, the test suite, and the dashboard's demo mode so the
whole twin can run end to end without physical hardware.

A localized bearing defect produces a periodic train of impacts at the defect
frequency, each one exciting a structural resonance (an exponentially decaying
sinusoid). Inner-race and ball faults are additionally amplitude-modulated by
shaft rotation because the defect moves in and out of the load zone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .inference.predictors import BEARING_ORDERS, DEFAULT_RPM

FAULT_TYPES = ("Normal", "Ball", "InnerRace", "OuterRace")


@dataclass
class MotorState:
    rpm: float
    current: float
    voltage: float
    frequency: float
    temperature: float


def vibration_window(
    fault: str = "Normal",
    n: int = 1000,
    fs: int = 1000,
    rpm: float = DEFAULT_RPM,
    severity: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if fault not in FAULT_TYPES:
        raise ValueError(f"unknown fault type {fault!r}; expected one of {FAULT_TYPES}")
    rng = rng or np.random.default_rng()
    t = np.arange(n) / fs
    shaft_hz = rpm / 60.0

    # Baseline: rotor imbalance at 1x, a little 2x, and broadband noise.
    sig = 0.05 * np.sin(2 * np.pi * shaft_hz * t) + 0.02 * np.sin(2 * np.pi * 2 * shaft_hz * t + 0.3)
    sig += rng.normal(0.0, 0.02, n)

    if fault != "Normal":
        defect_hz = BEARING_ORDERS[fault] * shaft_hz
        resonance_hz = 0.35 * fs
        impulse_len = int(0.02 * fs)
        tau = np.arange(impulse_len) / fs
        ringdown = np.exp(-tau * 300.0) * np.sin(2 * np.pi * resonance_hz * tau)
        impulses = np.zeros(n)
        period = fs / defect_hz
        k = rng.uniform(0, period)
        while k < n:
            impulses[int(k)] = 1.0 + rng.normal(0, 0.05)
            k += period * (1 + rng.normal(0, 0.005))  # slight slip jitter
        if fault in ("InnerRace", "Ball"):
            impulses *= 0.6 + 0.4 * np.cos(2 * np.pi * shaft_hz * t)
        sig += 0.5 * severity * np.convolve(impulses, ringdown)[:n]

    return sig.astype(np.float32)


class VirtualMotor:
    """Server-side stand-in for a VFD-driven motor, used by the hosted demo.

    It honours the same commands a real edge controller does (start, stop,
    set_frequency, reset_fault) and evolves its temperature with first-order
    thermal lag, so the dashboard's controls visibly change the twin.
    """

    RATED_RPM = DEFAULT_RPM  # at 50 Hz, rated load
    RATED_HZ = 50.0

    def __init__(self, fault: str = "Normal", severity: float = 1.0, load: float = 0.6):
        self.running = True
        self.freq_setpoint = self.RATED_HZ
        self.fault = fault
        self.severity = severity
        self.load = load
        self.temperature = 38.0

    def apply(self, action: str, value: float | None = None) -> str:
        if action == "start":
            self.running = True
        elif action == "stop":
            self.running = False
        elif action == "set_frequency" and value is not None:
            self.freq_setpoint = float(value)
        elif action == "reset_fault":
            self.fault = "Normal"
        else:
            return f"ignored {action}"
        return f"{action} applied"

    def step(self, rng: np.random.Generator) -> MotorState:
        f = self.freq_setpoint if self.running else 0.0
        ratio = f / self.RATED_HZ
        load = self.load if self.running else 0.0
        heat = 6.0 * self.severity if (self.fault != "Normal" and self.running) else 0.0
        target = 32.0 + 20.0 * load * max(ratio, 0.2) + heat
        self.temperature += 0.15 * (target - self.temperature) + float(rng.normal(0, 0.05))
        return MotorState(
            rpm=float(max(0.0, self.RATED_RPM * ratio + (rng.normal(0, 2) if self.running else 0.0))),
            current=float(round(max(0.0, (2.1 * ratio + 1.8 * load) + rng.normal(0, 0.03)), 2))
            if self.running
            else 0.0,
            voltage=float(round(415 * ratio + rng.normal(0, 1.5), 1)) if self.running else 0.0,
            frequency=float(round(f + rng.normal(0, 0.02), 2)) if self.running else 0.0,
            temperature=float(round(self.temperature, 4)),
        )
