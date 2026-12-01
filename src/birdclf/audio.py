"""Audio loading and log-mel features, shared by preprocessing, training and the app."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np

from birdclf.config import AudioConfig


def load_audio(path: str | Path, cfg: AudioConfig) -> np.ndarray:
    """Decode any format librosa/soundfile can read, as mono float32 at cfg.sample_rate.

    Clips longer than cfg.max_seconds keep only their central part.
    """
    audio, _ = librosa.load(path, sr=cfg.sample_rate, mono=True, res_type="soxr_hq")
    max_len = int(cfg.max_seconds * cfg.sample_rate)
    if len(audio) > max_len:
        start = (len(audio) - max_len) // 2
        audio = audio[start : start + max_len]
    return audio.astype(np.float32)


@lru_cache(maxsize=4)
def _mel_basis(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    return librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)


def log_mel(audio: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    """Return a (n_mels, frames) float32 log-mel spectrogram in dB."""
    if len(audio) < cfg.n_fft:
        audio = np.pad(audio, (0, cfg.n_fft - len(audio)))
    stft = librosa.stft(audio, n_fft=cfg.n_fft, hop_length=cfg.hop_length, window="hann")
    power = np.abs(stft) ** 2
    mel = _mel_basis(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.fmin, cfg.fmax) @ power
    return librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None).astype(np.float32)


def fit_length(spec: np.ndarray, frames: int, start: int | None = None) -> np.ndarray:
    """Crop (centre by default) or tile a (n_mels, T) spectrogram to exactly `frames` columns.

    Short clips are repeated rather than zero-padded so the network never sees long silences
    that only exist because the recording was short.
    """
    t = spec.shape[1]
    if t < frames:
        reps = int(np.ceil(frames / t))
        spec = np.tile(spec, (1, reps))
        t = spec.shape[1]
    if start is None:
        start = (t - frames) // 2
    return spec[:, start : start + frames]


def standardize(spec: np.ndarray) -> np.ndarray:
    """Per-crop z-score, so recording gain does not matter (same idea as the 2024 code)."""
    std = spec.std()
    return (spec - spec.mean()) / (std if std > 1e-6 else 1.0)
