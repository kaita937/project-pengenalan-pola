"""Ekstraksi fitur multi-domain: Global Akustik 1D, Lokal ROI Tajwid, & Tekstur GLCM Mel-Spectrogram."""

from __future__ import annotations

from typing import Any, Optional

import librosa
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops

from src.config import GLCM_LEVELS, HOP_LENGTH, N_FFT, N_MELS, N_MFCC, SAMPLE_RATE
from src.preprocessing import AudioSource, load_and_preprocess_audio


def compute_first_order_stats(arr: np.ndarray, prefix: str) -> dict[str, float]:
    """Menghitung statistik orde-1 (mean, std, skew, kurtosis, entropy) sesuai lecture_9_2."""
    x = np.asarray(arr, dtype=np.float64).ravel()
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_skew": 0.0,
            f"{prefix}_kurtosis": 0.0,
            f"{prefix}_entropy": 0.0,
        }

    mean_val = float(np.mean(x))
    std_val = float(np.std(x))
    if std_val < 1e-8 or x.size < 3:
        skew_val = 0.0
        kurt_val = 0.0
        entropy_val = 0.0
    else:
        skew_val = float(skew(x, bias=False))
        kurt_val = float(kurtosis(x, bias=False))
        hist, _ = np.histogram(x, bins=16)
        total = float(np.sum(hist))
        if total > 0:
            probs = hist[hist > 0] / total
            entropy_val = float(-np.sum(probs * np.log(probs + 1e-12)))
        else:
            entropy_val = 0.0

    return {
        f"{prefix}_mean": float(np.nan_to_num(mean_val, nan=0.0)),
        f"{prefix}_std": float(np.nan_to_num(std_val, nan=0.0)),
        f"{prefix}_skew": float(np.nan_to_num(skew_val, nan=0.0)),
        f"{prefix}_kurtosis": float(np.nan_to_num(kurt_val, nan=0.0)),
        f"{prefix}_entropy": float(np.nan_to_num(entropy_val, nan=0.0)),
    }


def _safe_pad_signal(sig: np.ndarray, min_len: int = N_FFT) -> np.ndarray:
    """Memastikan panjang segmen cukup untuk STFT/MFCC tanpa warning atau error."""
    if len(sig) >= min_len:
        return sig
    return np.pad(sig, (0, min_len - len(sig)), mode="constant")


def extract_global_acoustic_features(prep: dict[str, Any]) -> dict[str, float]:
    """Kelompok A: Fitur akustik global 1D (MFCC, Delta, ZCR, RMS, Spectral) + statistik orde-1."""
    sr = int(prep["sr"])
    y_norm = _safe_pad_signal(prep["signal"])
    y_pre = _safe_pad_signal(prep["preemphasized"])

    feats: dict[str, float] = {
        "glob_duration_raw": float(prep["raw_duration"]),
        "glob_duration_trimmed": float(prep["trimmed_duration"]),
        "glob_active_ratio": float(prep["active_ratio"]),
    }

    mfcc = librosa.feature.mfcc(
        y=y_pre, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    delta_width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else max(3, mfcc.shape[1] - 1))
    if mfcc.shape[1] >= 3:
        delta1 = librosa.feature.delta(mfcc, width=max(3, delta_width))
        delta2 = librosa.feature.delta(mfcc, order=2, width=max(3, delta_width))
    else:
        delta1 = np.zeros_like(mfcc)
        delta2 = np.zeros_like(mfcc)

    for idx in range(N_MFCC):
        feats.update(compute_first_order_stats(mfcc[idx], f"glob_mfcc_{idx + 1}"))
        feats[f"glob_dmfcc_{idx + 1}_mean"] = float(np.mean(delta1[idx]))
        feats[f"glob_dmfcc_{idx + 1}_std"] = float(np.std(delta1[idx]))
        feats[f"glob_dmfcc_{idx + 1}_maxabs"] = float(np.max(np.abs(delta1[idx])))
        feats[f"glob_d2mfcc_{idx + 1}_mean"] = float(np.mean(delta2[idx]))
        feats[f"glob_d2mfcc_{idx + 1}_std"] = float(np.std(delta2[idx]))

    zcr = librosa.feature.zero_crossing_rate(y_norm, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    rms = librosa.feature.rms(y=y_norm, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    centroid = librosa.feature.spectral_centroid(y=y_pre, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y_pre, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y_pre, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    flatness = librosa.feature.spectral_flatness(y=y_pre, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    contrast = librosa.feature.spectral_contrast(
        y=y_pre, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, fmin=100.0, n_bands=6
    )

    for name, arr in [
        ("glob_zcr", zcr),
        ("glob_rms", rms),
        ("glob_centroid", centroid),
        ("glob_bandwidth", bandwidth),
        ("glob_rolloff", rolloff),
        ("glob_flatness", flatness),
    ]:
        feats.update(compute_first_order_stats(arr, name))

    for b in range(contrast.shape[0]):
        feats.update(compute_first_order_stats(contrast[b], f"glob_contrast_b{b + 1}"))

    return feats


def extract_regional_tajwid_features(prep: dict[str, Any]) -> dict[str, float]:
    """Kelompok B: Fitur lokal/ROI untuk menangkap pantulan Qalqalah akhir/tengah & transisi harakat."""
    sr = int(prep["sr"])
    y_norm = prep["signal"]
    y_pre = prep["preemphasized"]
    bounds = prep["roi_bounds"]
    feats: dict[str, float] = {}

    zone_rms_means: dict[str, float] = {}
    zone_rms_maxs: dict[str, float] = {}
    zone_zcr_means: dict[str, float] = {}

    for zone in ("start", "mid", "tail"):
        s_idx, e_idx = bounds[zone]
        seg_norm = _safe_pad_signal(y_norm[s_idx:e_idx])
        seg_pre = _safe_pad_signal(y_pre[s_idx:e_idx])

        rms = librosa.feature.rms(y=seg_norm, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
        zcr = librosa.feature.zero_crossing_rate(seg_norm, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
        cent = librosa.feature.spectral_centroid(y=seg_pre, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
        mfcc = librosa.feature.mfcc(y=seg_pre, sr=sr, n_mfcc=8, n_fft=N_FFT, hop_length=HOP_LENGTH)
        if mfcc.shape[1] >= 3:
            w = min(5, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else mfcc.shape[1] - 1)
            dmfcc = librosa.feature.delta(mfcc, width=max(3, w))
        else:
            dmfcc = np.zeros_like(mfcc)

        rms_mean = float(np.mean(rms))
        rms_max = float(np.max(rms))
        zcr_mean = float(np.mean(zcr))
        zone_rms_means[zone] = rms_mean
        zone_rms_maxs[zone] = rms_max
        zone_zcr_means[zone] = zcr_mean

        feats[f"roi_{zone}_rms_mean"] = rms_mean
        feats[f"roi_{zone}_rms_max"] = rms_max
        feats[f"roi_{zone}_rms_std"] = float(np.std(rms))
        feats[f"roi_{zone}_zcr_mean"] = zcr_mean
        feats[f"roi_{zone}_zcr_max"] = float(np.max(zcr))
        feats[f"roi_{zone}_centroid_mean"] = float(np.mean(cent))

        for i in range(8):
            feats[f"roi_{zone}_mfcc_{i + 1}_mean"] = float(np.mean(mfcc[i]))
            feats[f"roi_{zone}_dmfcc_{i + 1}_maxabs"] = float(np.max(np.abs(dmfcc[i])))

    # Fitur khusus deteksi Qalqalah (jeda tahanan + ledakan burst akhir)
    body_end = max(bounds["mid"][1], 1)
    body_rms = librosa.feature.rms(
        y=_safe_pad_signal(y_norm[:body_end]), frame_length=N_FFT, hop_length=HOP_LENGTH
    )[0]
    body_zcr = librosa.feature.zero_crossing_rate(
        _safe_pad_signal(y_norm[:body_end]), frame_length=N_FFT, hop_length=HOP_LENGTH
    )[0]
    body_rms_mean = float(np.mean(body_rms)) + 1e-6
    body_zcr_mean = float(np.mean(body_zcr)) + 1e-6

    feats["roi_tail_to_body_rms_ratio"] = float(zone_rms_maxs["tail"] / body_rms_mean)
    feats["roi_tail_mean_to_body_rms_ratio"] = float(zone_rms_means["tail"] / body_rms_mean)
    feats["roi_mid_to_start_rms_ratio"] = float(zone_rms_means["mid"] / (zone_rms_means["start"] + 1e-6))
    feats["roi_tail_zcr_to_body_ratio"] = float(zone_zcr_means["tail"] / body_zcr_mean)

    # Jendela occlusion (70-88%) vs burst (82-100%)
    n_len = len(y_norm)
    occ_seg = _safe_pad_signal(y_norm[int(0.70 * n_len):int(0.88 * n_len)])
    burst_seg = _safe_pad_signal(y_norm[int(0.82 * n_len):])
    occ_rms = librosa.feature.rms(y=occ_seg, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    burst_rms = librosa.feature.rms(y=burst_seg, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    occ_min = float(np.min(occ_rms))
    burst_peak = float(np.max(burst_rms))
    feats["roi_tail_occlusion_dip_ratio"] = float(occ_min / (burst_peak + 1e-6))
    feats["roi_tail_burst_prominence"] = float(burst_peak - occ_min)

    # Jumlah puncak burst pada zona mid dan tail
    for zname in ("mid", "tail"):
        zs, ze = bounds[zname]
        z_rms = librosa.feature.rms(
            y=_safe_pad_signal(y_norm[zs:ze]), frame_length=N_FFT, hop_length=HOP_LENGTH
        )[0]
        if len(z_rms) >= 3 and np.max(z_rms) > 1e-6:
            peaks, props = find_peaks(z_rms, height=0.2 * np.max(z_rms), prominence=0.05 * np.max(z_rms))
            feats[f"roi_{zname}_burst_peaks"] = float(len(peaks))
            feats[f"roi_{zname}_max_prominence"] = (
                float(np.max(props["prominences"])) if len(peaks) > 0 else 0.0
            )
        else:
            feats[f"roi_{zname}_burst_peaks"] = 0.0
            feats[f"roi_{zname}_max_prominence"] = 0.0

    return feats


def _compute_glcm_patch_features(patch_db: np.ndarray, prefix: str) -> dict[str, float]:
    """Mengkuantisasi patch Mel-Spectrogram ke 32-level dan mengekstrak statistik GLCM orde-2."""
    p_min = float(np.min(patch_db))
    p_max = float(np.max(patch_db))
    if p_max - p_min < 1e-6 or patch_db.shape[0] < 4 or patch_db.shape[1] < 4:
        quantized = np.zeros((max(patch_db.shape[0], 4), max(patch_db.shape[1], 4)), dtype=np.uint8)
    else:
        scaled = (patch_db - p_min) / (p_max - p_min)
        quantized = np.clip(np.round(scaled * (GLCM_LEVELS - 1)), 0, GLCM_LEVELS - 1).astype(np.uint8)

    glcm = graycomatrix(
        quantized,
        distances=[1, 2],
        angles=[0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    feats: dict[str, float] = {}
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        vals = graycoprops(glcm, prop)  # shape: (len(distances), len(angles))
        feats[f"{prefix}_{prop}_mean"] = float(np.mean(vals))
        feats[f"{prefix}_{prop}_std"] = float(np.std(vals))
    return feats


def extract_spectrogram_glcm_features(prep: dict[str, Any]) -> dict[str, float]:
    """Kelompok C: Fitur tekstur citra Mel-Spectrogram (GLCM orde-2 + statistik histogram)."""
    sr = int(prep["sr"])
    y_pre = _safe_pad_signal(prep["preemphasized"])

    mel = librosa.feature.melspectrogram(
        y=y_pre, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, fmax=sr // 2
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    feats: dict[str, float] = {}
    feats.update(compute_first_order_stats(mel_db, "glcm_hist"))
    feats.update(_compute_glcm_patch_features(mel_db, "glcm_full"))

    n_frames = mel_db.shape[1]
    tail_start = max(0, int(0.70 * n_frames))
    tail_patch = mel_db[:, tail_start:] if n_frames - tail_start >= 4 else mel_db
    feats.update(_compute_glcm_patch_features(tail_patch, "glcm_tail"))
    return feats


def extract_all_features(
    source: AudioSource,
    verse_number: Optional[int] = None,
    preprocessed: Optional[dict[str, Any]] = None,
) -> dict[str, float]:
    """Mengekstrak seluruh fitur (Global + ROI + GLCM + konteks ayat opsional)."""
    prep = preprocessed if preprocessed is not None else load_and_preprocess_audio(source, sr=SAMPLE_RATE)

    feats: dict[str, float] = {}
    feats.update(extract_global_acoustic_features(prep))
    feats.update(extract_regional_tajwid_features(prep))
    feats.update(extract_spectrogram_glcm_features(prep))

    if verse_number is not None:
        v = int(verse_number)
        for i in range(1, 5):
            feats[f"verse_is_{i}"] = 1.0 if v == i else 0.0

    # Penjagaan ketat agar tidak ada NaN/Inf
    clean_feats = {
        k: float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)) for k, v in feats.items()
    }
    return clean_feats
