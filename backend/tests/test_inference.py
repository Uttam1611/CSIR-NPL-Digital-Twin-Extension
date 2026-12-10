import numpy as np
import pytest

from app.inference.features import FeatureConfig, preprocess_window, signal_stats
from app.inference.predictors import EnvelopePredictor, build_predictor
from app.simulation import FAULT_TYPES, vibration_window


def test_feature_tensor_shape_matches_model_input():
    cfg = FeatureConfig()
    x = preprocess_window(np.random.default_rng(0).normal(size=1000), cfg)
    assert x.shape == (1, 17, 769) and x.dtype == np.float32
    assert np.isfinite(x).all()


@pytest.mark.parametrize("n", [64, 500, 5000])
def test_feature_extraction_handles_any_window_length(n):
    assert preprocess_window(np.ones(n), FeatureConfig()).shape == (1, 17, 769)


def test_signal_stats_on_sine():
    t = np.arange(1000) / 1000
    s = signal_stats(np.sin(2 * np.pi * 10 * t))
    assert s["rms"] == pytest.approx(1 / np.sqrt(2), rel=1e-3)
    assert s["crest_factor"] == pytest.approx(np.sqrt(2), rel=1e-2)
    assert s["kurtosis"] == pytest.approx(1.5, rel=1e-2)


@pytest.mark.parametrize("fault", FAULT_TYPES)
def test_envelope_predictor_identifies_simulated_faults(fault, rng):
    predictor = EnvelopePredictor(sample_rate=1000)
    hits = 0
    for _ in range(20):
        rpm = float(rng.uniform(1700, 1800))
        window = vibration_window(fault, rpm=rpm, rng=rng, severity=float(rng.uniform(0.6, 1.4)))
        hits += predictor.predict(None, window, rpm).fault_class == fault
    assert hits >= 18


def test_probabilities_sum_to_one(rng):
    p = EnvelopePredictor(1000).predict(None, vibration_window("Ball", rng=rng), None)
    assert sum(p.probabilities.values()) == pytest.approx(1.0, abs=1e-3)
    assert p.confidence == pytest.approx(max(p.probabilities.values()), abs=1e-4)


def test_auto_backend_falls_back_without_artifacts(tmp_path):
    assert build_predictor("auto", tmp_path, FeatureConfig()).name == "envelope-heuristic"


def test_unknown_fault_rejected():
    with pytest.raises(ValueError):
        vibration_window("Rotor")
