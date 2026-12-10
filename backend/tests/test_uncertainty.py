import json
import math

import pytest

from app.uncertainty import UncertaintyEngine
from app.uncertainty.combiner import combine
from app.uncertainty.type_a import RollingWindowEstimator, TypeAResult
from app.uncertainty.type_b import ChannelSpec, load_channel_specs


def test_type_a_matches_standard_error_of_mean():
    est = RollingWindowEstimator(window_size=5)
    for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        r = est.update(v)
    assert r.n == 5
    assert r.sample_mean == pytest.approx(3.0)
    assert r.standard_uncertainty == pytest.approx(math.sqrt(2.5) / math.sqrt(5))


def test_type_a_window_is_bounded():
    est = RollingWindowEstimator(window_size=3)
    for v in range(10):
        r = est.update(float(v))
    assert r.n == 3 and r.sample_mean == pytest.approx(8.0)


def test_type_a_single_sample_has_zero_uncertainty():
    assert RollingWindowEstimator(3).update(7.0).standard_uncertainty == 0.0


def test_window_size_must_allow_std_dev():
    with pytest.raises(ValueError):
        RollingWindowEstimator(window_size=1)


def test_type_b_resolution_only_is_rectangular():
    assert ChannelSpec("v", resolution=0.1).standard_uncertainty() == pytest.approx(0.1 / math.sqrt(12))


def test_type_b_manufacturer_accuracy_normal_and_rectangular():
    assert ChannelSpec("t", 0.0625, 0.5, "normal").standard_uncertainty() == pytest.approx(0.25)
    assert ChannelSpec("t", 0.0625, 0.5).standard_uncertainty() == pytest.approx(0.5 / math.sqrt(3))


def test_combination_is_root_sum_square_and_expanded_by_k():
    c = combine("x", TypeAResult(n=10, sample_mean=0, sample_std_dev=0, standard_uncertainty=0.3), 0.4, 2.0)
    assert c.combined_standard_uncertainty == pytest.approx(0.5)
    assert c.expanded_uncertainty == pytest.approx(1.0)


def test_channel_specs_override_file(tmp_path):
    p = tmp_path / "specs.json"
    p.write_text(json.dumps({"temperature": {"resolution": 0.5}, "pressure": {"resolution": 0.01}}))
    specs = load_channel_specs(str(p))
    assert specs["temperature"].resolution == 0.5
    assert "pressure" in specs and "current" in specs


def test_engine_skips_missing_channels():
    out = UncertaintyEngine(window_size=5).evaluate({"current": 2.0, "voltage": None})
    assert set(out) == {"current"}
