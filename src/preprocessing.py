"""Modul pra-pemrosesan sinyal audio untuk pengenalan pola tajwid."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Union

import librosa
import numpy as np
import soundfile as sf

from src.config import PREEMPHASIS_COEF, ROI_ZONES, SAMPLE_RATE, TOP_DB_TRIM

AudioSource = Union[str, Path, bytes, io.BytesIO, tuple[np.ndarray, int]]


def _load_raw_audio(source: AudioSource) -> tuple[np.ndarray, int]:
    """Memuat audio dari file, bytes, BytesIO, atau tuple (waveform, sample_rate)."""
    if isinstance(source, tuple) and len(source) == 2:
        y, orig_sr = source
        return np.asarray(y, dtype=np.float32), int(orig_sr)

    if isinstance(source, (bytes, bytearray)):
        buf = io.BytesIO(source)
        y, orig_sr = sf.read(buf, dtype="float32", always_2d=False)
        return np.asarray(y, dtype=np.float32), int(orig_sr)

    if isinstance(source, io.BytesIO):
        source.seek(0)
        y, orig_sr = sf.read(source, dtype="float32", always_2d=False)
        return np.asarray(y, dtype=np.float32), int(orig_sr)

    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"File audio tidak ditemukan: {path}")

    try:
        y, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        y, orig_sr = librosa.load(str(path), sr=None, mono=False)
    return np.asarray(y, dtype=np.float32), int(orig_sr)


def _to_mono(y: np.ndarray) -> np.ndarray:
    """Mengubah sinyal stereo/multichannel menjadi mono 1D."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        return y
    # soundfile returns (n_samples, n_channels); librosa returns (n_channels, n_samples)
    if y.shape[0] <= 8 and y.shape[1] > y.shape[0]:
        return np.mean(y, axis=0, dtype=np.float32)
    return np.mean(y, axis=1, dtype=np.float32)


def load_and_preprocess_audio(
    source: AudioSource,
    sr: int = SAMPLE_RATE,
    top_db: int = TOP_DB_TRIM,
    preemphasis_coef: float = PREEMPHASIS_COEF,
) -> dict[str, Any]:
    """Melakukan mono conversion, resampling 16kHz, silence trimming, normalisasi, dan pre-emphasis."""
    y_raw, orig_sr = _load_raw_audio(source)
    y_mono = _to_mono(y_raw)
    y_mono = np.nan_to_num(y_mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if orig_sr != sr and len(y_mono) > 0:
        y_resampled = librosa.resample(y_mono, orig_sr=orig_sr, target_sr=sr).astype(np.float32)
    else:
        y_resampled = y_mono

    min_samples = int(0.15 * sr)
    if len(y_resampled) == 0:
        y_resampled = np.zeros(min_samples, dtype=np.float32)

    raw_len = len(y_resampled)
    raw_duration = float(raw_len / sr)

    if np.max(np.abs(y_resampled)) > 1e-8:
        y_trimmed, trim_indices = librosa.effects.trim(
            y_resampled, top_db=top_db, frame_length=512, hop_length=160
        )
        if len(y_trimmed) < min_samples:
            y_trimmed = y_resampled
            trim_indices = np.array([0, raw_len], dtype=int)
    else:
        y_trimmed = y_resampled
        trim_indices = np.array([0, raw_len], dtype=int)

    trimmed_len = len(y_trimmed)
    trimmed_duration = float(trimmed_len / sr)
    active_ratio = float(trimmed_len / max(raw_len, 1))

    peak = float(np.max(np.abs(y_trimmed)))
    if peak > 1e-8:
        y_norm = (y_trimmed / peak).astype(np.float32)
    else:
        y_norm = y_trimmed.astype(np.float32)

    y_pre = librosa.effects.preemphasis(y_norm, coef=preemphasis_coef).astype(np.float32)
    y_pre = np.nan_to_num(y_pre, nan=0.0, posinf=0.0, neginf=0.0)

    roi_bounds = {
        zone: (int(round(start_r * trimmed_len)), int(round(end_r * trimmed_len)))
        for zone, (start_r, end_r) in ROI_ZONES.items()
    }

    return {
        "raw_signal": y_resampled,
        "signal": y_norm,
        "preemphasized": y_pre,
        "sr": sr,
        "orig_sr": orig_sr,
        "raw_duration": raw_duration,
        "trimmed_duration": trimmed_duration,
        "active_ratio": active_ratio,
        "trim_indices": trim_indices,
        "roi_bounds": roi_bounds,
    }
