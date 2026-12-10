"""Vibration-window preprocessing and feature extraction.

The math is identical to the training pipeline (notebook "Cell 6"): a log-STFT
magnitude, plus the Hilbert envelope and its spectrum, tiled and concatenated,
then cropped/padded to a fixed ``(rows, cols)`` matrix (``(17, 769)`` by default).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, resample, stft


@dataclass(frozen=True)
class FeatureConfig:
    segment_length: int = 2048
    training_sr: int = 12000
    inference_sr: int = 1000
    nperseg: int = 512
    noverlap: int = 384
    rows: int = 17
    cols: int = 769


def _align(arr: np.ndarray, length: int) -> np.ndarray:
    if len(arr) < length:
        return np.pad(arr, (0, length - len(arr)), "edge")
    return arr[:length]


def _zscore(arr: np.ndarray) -> np.ndarray:
    return (arr - arr.mean()) / (arr.std() + 1e-10)


def _fit(matrix: np.ndarray, rows: int, cols: int) -> np.ndarray:
    if matrix.shape[0] < rows:
        matrix = np.pad(matrix, ((0, rows - matrix.shape[0]), (0, 0)))
    matrix = matrix[:rows, :]
    if matrix.shape[1] < cols:
        matrix = np.pad(matrix, ((0, 0), (0, cols - matrix.shape[1])))
    return matrix[:, :cols]


def extract_features(seg: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Return a ``(rows, cols)`` float32 feature matrix for one segment."""
    fs = cfg.training_sr
    b, a = butter(4, 50 / (fs / 2), "high", analog=False)
    try:
        seg_filt = filtfilt(b, a, seg)
    except ValueError:  # segment too short for the filter's padding
        seg_filt = seg

    _, _, z = stft(seg, fs=fs, nperseg=cfg.nperseg, noverlap=cfg.noverlap)
    stft_mag = _zscore(np.log1p(np.abs(z).T).astype(np.float32))
    t_bins, f_bins = stft_mag.shape

    env = np.abs(hilbert(seg_filt))
    env_down = env[::32]
    env_spec = np.abs(np.fft.fft(env_down))[: len(env_down) // 2]

    env_norm = _zscore(_align(env_down, t_bins))
    env_spec_interp = np.interp(np.linspace(0, len(env_spec) - 1, t_bins), np.arange(len(env_spec)), env_spec)
    env_spec_norm = _zscore(env_spec_interp)

    env_feat = np.tile(env_norm[:, None], (1, f_bins)).astype(np.float32)
    env_spec_feat = np.tile(env_spec_norm[:, None], (1, f_bins)).astype(np.float32)
    combined = np.concatenate([stft_mag, env_feat, env_spec_feat], axis=1)
    return _fit(combined, cfg.rows, cfg.cols).astype(np.float32)


def resample_to_segment(raw_window: list[float] | np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Resample a window captured at ``inference_sr`` to ``training_sr`` and fix its length."""
    sig = np.asarray(raw_window, dtype=np.float32)
    target_len = max(1, int(len(sig) * cfg.training_sr / cfg.inference_sr))
    sig = resample(sig, target_len).astype(np.float32)
    if len(sig) >= cfg.segment_length:
        return sig[: cfg.segment_length]
    return np.pad(sig, (0, cfg.segment_length - len(sig)), "edge")


def preprocess_window(raw_window: list[float] | np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Raw window -> model input tensor of shape ``(1, rows, cols)``."""
    seg = resample_to_segment(raw_window, cfg)
    return extract_features(seg, cfg)[np.newaxis, :, :]


def feature_summary(features: np.ndarray) -> dict[str, float]:
    """Small, storable summary of the feature matrix (full matrix is opt-in)."""
    return {
        "mean": float(np.mean(features)),
        "std": float(np.std(features)),
        "min": float(np.min(features)),
        "max": float(np.max(features)),
    }


def signal_stats(raw_window: list[float] | np.ndarray) -> dict[str, float]:
    """Classic condition-monitoring statistics of the raw vibration window."""
    x = np.asarray(raw_window, dtype=np.float64)
    if x.size == 0:
        return {"rms": 0.0, "peak": 0.0, "crest_factor": 0.0, "kurtosis": 0.0}
    centered = x - x.mean()
    rms = float(np.sqrt(np.mean(np.square(x))))
    peak = float(np.max(np.abs(x)))
    var = float(np.mean(centered**2))
    kurt = float(np.mean(centered**4) / (var**2)) if var > 0 else 0.0
    return {
        "rms": rms,
        "peak": peak,
        "crest_factor": peak / rms if rms > 0 else 0.0,
        "kurtosis": kurt,
    }
