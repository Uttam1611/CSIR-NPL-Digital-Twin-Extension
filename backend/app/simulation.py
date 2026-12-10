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


def motor_state(rng: np.random.Generator | None = None, load: float = 0.6, fault: str = "Normal") -> MotorState:
    rng = rng or np.random.default_rng()
    heat = 6.0 if fault != "Normal" else 0.0
    return MotorState(
        rpm=float(DEFAULT_RPM - 25 * load + rng.normal(0, 2)),
        current=float(round(2.1 + 1.8 * load + rng.normal(0, 0.03), 2)),
        voltage=float(round(415 + rng.normal(0, 1.5), 1)),
        frequency=float(round(50 + rng.normal(0, 0.02), 2)),
        temperature=float(round(38 + 14 * load + heat + rng.normal(0, 0.3), 4)),
    )
