"""Fault classifiers behind one small interface.

``OnnxEnsemblePredictor`` is the trained model: four ONNX networks (CNN, LSTM,
Transformer, Hybrid) whose class probabilities are stacked into a scikit-learn
meta-learner.

``EnvelopePredictor`` is a transparent, physics-based fallback used when the
trained artifacts are not deployed (demo hosting, CI). It applies classic
bearing envelope analysis: impulsiveness (kurtosis / crest factor) decides
healthy vs. faulty, and the envelope-spectrum energy at the bearing's
characteristic defect frequencies decides which fault. It is clearly reported
as ``backend="envelope-heuristic"`` in every response and in ``/health``.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.signal import hilbert

from .features import FeatureConfig, signal_stats

logger = logging.getLogger("digital_twin.inference")

DEFAULT_CLASSES = ["Ball", "Normal", "OuterRace", "InnerRace"]

# Defect frequencies as multiples of shaft speed for a 6205-2RS deep-groove
# ball bearing (the bearing used in the CWRU dataset the models were trained on).
BEARING_ORDERS = {"OuterRace": 3.5848, "InnerRace": 5.4152, "Ball": 2 * 2.3570}
DEFAULT_RPM = 1797.0


@dataclass(frozen=True)
class Prediction:
    fault_class: str
    confidence: float
    probabilities: dict[str, float]


class Predictor(Protocol):
    name: str
    class_names: list[str]

    def predict(self, features: np.ndarray, raw_window: np.ndarray, rpm: float | None) -> Prediction: ...


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class EnvelopePredictor:
    name = "envelope-heuristic"
    DETECTION_SNR = 12.0  # envelope peak / noise floor above which a defect is called
    SHARPNESS = 2.5

    def __init__(self, sample_rate: int, class_names: list[str] | None = None):
        self.sample_rate = sample_rate
        self.class_names = class_names or list(DEFAULT_CLASSES)

    def _band_energy(self, spectrum: np.ndarray, freqs: np.ndarray, f0: float) -> float:
        energy = 0.0
        for harmonic in (1, 2, 3):
            f = f0 * harmonic
            if f >= freqs[-1]:
                break
            mask = np.abs(freqs - f) <= max(2.0, 0.03 * f)
            if mask.any():
                energy += float(spectrum[mask].max()) / harmonic
        return energy

    def predict(self, features: np.ndarray, raw_window: np.ndarray, rpm: float | None) -> Prediction:
        x = np.asarray(raw_window, dtype=np.float64)
        stats = signal_stats(x)
        shaft_hz = (rpm or DEFAULT_RPM) / 60.0

        env = np.abs(hilbert(x - x.mean()))
        env -= env.mean()
        spectrum = np.abs(np.fft.rfft(env * np.hanning(len(env))))
        freqs = np.fft.rfftfreq(len(env), d=1.0 / self.sample_rate)
        noise_floor = float(np.median(spectrum)) + 1e-12

        snr = {
            fault: self._band_energy(spectrum, freqs, order * shaft_hz) / noise_floor
            for fault, order in BEARING_ORDERS.items()
        }
        # A defect shows up as a clear peak at its characteristic frequency in the
        # envelope spectrum; impulsiveness (kurtosis / crest factor above a
        # Gaussian baseline) adds supporting evidence for any fault.
        impulsive = max(0.0, stats["kurtosis"] - 3.0) + max(0.0, stats["crest_factor"] - 3.5)
        logits = {
            "Normal": self.SHARPNESS * np.log(self.DETECTION_SNR),
            **{f: self.SHARPNESS * np.log(max(s, 1e-6)) + 0.5 * impulsive for f, s in snr.items()},
        }
        vec = np.array([logits.get(c, -10.0) for c in self.class_names], dtype=np.float64)
        probs = _softmax(vec)
        idx = int(np.argmax(probs))
        return Prediction(
            fault_class=self.class_names[idx],
            confidence=float(probs[idx]),
            probabilities={c: round(float(p), 4) for c, p in zip(self.class_names, probs, strict=False)},
        )


class OnnxEnsemblePredictor:
    name = "onnx-stacking-ensemble"
    MODEL_ORDER = ("cnn", "lstm", "transformer", "hybrid")

    def __init__(self, artifacts_dir: Path, class_names: list[str] | None = None):
        import onnxruntime as ort  # optional dependency, only needed for the trained model

        self.sessions = {
            name: ort.InferenceSession(str(artifacts_dir / f"{name}_model.onnx"), providers=["CPUExecutionProvider"])
            for name in self.MODEL_ORDER
        }
        with open(artifacts_dir / "meta_learner.pkl", "rb") as f:
            # Trusted, self-produced artifact; never point this at user uploads.
            self.meta_learner = pickle.load(f)  # noqa: S301
        self.class_names = class_names or list(DEFAULT_CLASSES)
        logger.info("Loaded ONNX ensemble from %s", artifacts_dir)

    def predict(self, features: np.ndarray, raw_window: np.ndarray, rpm: float | None) -> Prediction:
        outputs = []
        for name in self.MODEL_ORDER:
            sess = self.sessions[name]
            outputs.append(sess.run(None, {sess.get_inputs()[0].name: features})[0][0])
        stacked = np.concatenate(outputs).reshape(1, -1)
        pred = int(self.meta_learner.predict(stacked)[0])
        proba = self.meta_learner.predict_proba(stacked)[0]
        return Prediction(
            fault_class=self.class_names[pred],
            confidence=float(np.max(proba)),
            probabilities={c: round(float(proba[i]), 4) for i, c in enumerate(self.class_names)},
        )


def onnx_artifacts_present(artifacts_dir: Path) -> bool:
    required = [f"{n}_model.onnx" for n in OnnxEnsemblePredictor.MODEL_ORDER] + ["meta_learner.pkl"]
    return all((artifacts_dir / f).exists() for f in required)


def load_feature_overrides(artifacts_dir: Path) -> dict:
    path = artifacts_dir / "feature_config.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def build_predictor(
    backend: str, artifacts_dir: Path, cfg: FeatureConfig, class_names: list[str] | None = None
) -> Predictor:
    if backend == "onnx" or (backend == "auto" and onnx_artifacts_present(artifacts_dir)):
        return OnnxEnsemblePredictor(artifacts_dir, class_names)
    if backend == "auto":
        logger.warning("Model artifacts not found in %s; using the envelope-analysis fallback.", artifacts_dir)
    return EnvelopePredictor(cfg.inference_sr, class_names)
