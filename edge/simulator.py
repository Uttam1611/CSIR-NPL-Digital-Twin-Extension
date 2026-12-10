#!/usr/bin/env python3
"""Edge simulator: behaves like the Raspberry Pi controller without hardware.

Every interval it captures a one-second vibration window plus VFD/temperature
readings, asks the twin for a prediction, pushes telemetry, and executes any
pending commands (start/stop/set_frequency/reset_fault), acknowledging each.

    python edge/simulator.py --api http://localhost:8000 --fault OuterRace

Only depends on numpy and the Python standard library.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
import urllib.error
import urllib.request

import numpy as np

log = logging.getLogger("edge.simulator")

ORDERS = {"OuterRace": 3.5848, "InnerRace": 5.4152, "Ball": 2 * 2.3570}
FS = 1000


def vibration(fault: str, rpm: float, severity: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(FS) / FS
    f_shaft = rpm / 60
    sig = 0.05 * np.sin(2 * np.pi * f_shaft * t) + 0.02 * np.sin(4 * np.pi * f_shaft * t) + rng.normal(0, 0.02, FS)
    if fault in ORDERS and rpm > 0:
        tau = np.arange(int(0.02 * FS)) / FS
        ring = np.exp(-tau * 300) * np.sin(2 * np.pi * 0.35 * FS * tau)
        imp = np.zeros(FS)
        period, k = FS / (ORDERS[fault] * f_shaft), rng.uniform(0, FS / (ORDERS[fault] * f_shaft))
        while k < FS:
            imp[int(k)] = 1 + rng.normal(0, 0.05)
            k += period * (1 + rng.normal(0, 0.005))
        if fault != "OuterRace":
            imp *= 0.6 + 0.4 * np.cos(2 * np.pi * f_shaft * t)
        sig += 0.5 * severity * np.convolve(imp, ring)[:FS]
    return sig


class Motor:
    def __init__(self, fault: str):
        self.running = True
        self.freq_setpoint = 50.0
        self.fault = fault
        self.temp = 40.0

    def apply(self, cmd: dict) -> str:
        action = cmd["action"]
        if action == "start":
            self.running = True
        elif action == "stop":
            self.running = False
        elif action == "set_frequency":
            self.freq_setpoint = float(cmd["value"])
        elif action == "reset_fault":
            self.fault = "Normal"
        return f"{action} applied"

    def read(self, rng: np.random.Generator) -> dict:
        f = self.freq_setpoint if self.running else 0.0
        # 4-pole induction motor: ~1797 rpm at 50 Hz under load (slip ~0.2 %).
        rpm = 1797.0 * f / 50 + (rng.normal(0, 2) if self.running else 0.0)
        load = 0.6 if self.running else 0.0
        target = 38 + 14 * load * (f / 50) + (6 if self.fault != "Normal" and self.running else 0)
        self.temp += (target - self.temp) * 0.05 + rng.normal(0, 0.05)
        return {
            "rpm": round(max(rpm, 0.0), 1),
            "current": round(2.1 * (f / 50) + 1.8 * load + rng.normal(0, 0.03), 2) if self.running else 0.0,
            "voltage": round(415 * (f / 50) + rng.normal(0, 1.5), 1),
            "frequency": round(f + rng.normal(0, 0.02), 2) if self.running else 0.0,
            "temperature": round(self.temp, 2),
        }


def post(api: str, path: str, body: dict, key: str | None) -> dict:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-API-Key"] = key
    req = urllib.request.Request(api + path, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - URL comes from the operator
        return json.loads(resp.read())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default=os.environ.get("DT_API_URL", "http://localhost:8000"))
    p.add_argument("--device-id", default="sim-motor-01")
    p.add_argument("--fault", default="Normal", choices=["Normal", *ORDERS])
    p.add_argument("--severity", type=float, default=1.0)
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--count", type=int, default=0, help="stop after N cycles (0 = forever)")
    p.add_argument("--api-key", default=os.environ.get("DT_API_KEY"))
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    rng = np.random.default_rng()
    motor = Motor(args.fault)
    api = args.api.rstrip("/")
    n = 0
    while args.count == 0 or n < args.count:
        n += 1
        reading = motor.read(rng)
        try:
            telemetry = {"device_id": args.device_id, **reading, "running": motor.running}
            if motor.running:
                window = vibration(motor.fault, reading["rpm"], args.severity, rng)
                pred = post(api, "/predict", {"window": window.round(5).tolist(), **reading,
                                              "device_id": args.device_id}, args.api_key)
                telemetry.update(vibration_rms=pred["signal"]["rms"], fault_class=pred["fault_class"],
                                 confidence=pred["confidence"])
                log.info("%s rpm=%.0f -> %s (%.0f%%)", args.device_id, reading["rpm"],
                         pred["fault_class"], 100 * pred["confidence"])
            resp = post(api, "/telemetry", telemetry, args.api_key)
            for cmd in resp.get("commands", []):
                detail = motor.apply(cmd)
                post(api, f"/commands/{cmd['id']}/ack", {"success": True, "detail": detail}, args.api_key)
                log.info("executed command %s", detail)
        except (urllib.error.URLError, TimeoutError, KeyError) as exc:
            log.warning("cycle failed: %s", exc)
        time.sleep(args.interval * random.uniform(0.9, 1.1))  # noqa: S311 - jitter only


if __name__ == "__main__":
    main()
