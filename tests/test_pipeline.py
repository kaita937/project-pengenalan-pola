"""Unit & integration test untuk pipeline Pengenalan Pola Tajwid Surah Al-Ikhlas."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BEST_MODEL_PATH, FEATURES_PARQUET_PATH, REFERENCE_SAMPLES_PATH, SAMPLE_RATE
from src.data_loader import map_stage2_error_category
from src.feature_extraction import extract_all_features
from src.preprocessing import load_and_preprocess_audio


def test_preprocessing_handles_stereo_resampling_and_silence() -> None:
    """Memastikan audio stereo 44.1kHz + jeda hening di-resample ke 16kHz mono tanpa NaN/Inf."""
    orig_sr = 44100
    t_tone = np.linspace(0, 1.0, orig_sr, endpoint=False)
    tone = 0.5 * np.sin(2 * np.pi * 220 * t_tone)
    silence = np.zeros(int(0.3 * orig_sr), dtype=np.float32)
    mono = np.concatenate([silence, tone, silence]).astype(np.float32)
    stereo = np.stack([mono, 0.8 * mono], axis=1)  # shape (N, 2)

    prep = load_and_preprocess_audio((stereo, orig_sr))
    assert prep["sr"] == SAMPLE_RATE
    assert prep["signal"].ndim == 1
    assert prep["trimmed_duration"] < prep["raw_duration"]
    assert np.max(np.abs(prep["signal"])) <= 1.0 + 1e-6
    assert np.all(np.isfinite(prep["signal"]))
    assert np.all(np.isfinite(prep["preemphasized"]))


def test_feature_extraction_consistency_and_finite() -> None:
    """Memastikan dimensi vektor fitur konsisten dan bebas NaN/Inf."""
    sr = 16000
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    sig1 = (0.4 * np.sin(2 * np.pi * 180 * t) + 0.1 * np.sin(2 * np.pi * 540 * t)).astype(np.float32)
    sig2 = (0.3 * np.sin(2 * np.pi * 240 * t) + 0.05 * np.random.default_rng(7).normal(size=len(t))).astype(np.float32)

    f1 = extract_all_features((sig1, sr), verse_number=1)
    f2 = extract_all_features((sig2, sr), verse_number=4)

    assert list(f1.keys()) == list(f2.keys())
    assert len(f1) > 200
    assert f1["verse_is_1"] == 1.0 and f1["verse_is_4"] == 0.0
    assert f2["verse_is_4"] == 1.0 and f2["verse_is_1"] == 0.0
    assert all(np.isfinite(list(f1.values())))
    assert all(np.isfinite(list(f2.values())))


def test_stage2_label_mapping() -> None:
    """Memastikan pemetaan label error Arab ke 4 kategori Tahap 2 bekerja akurat."""
    assert map_stage2_error_category(1, 1, "", "") == "correct"
    assert map_stage2_error_category(0, 1, "خطأ في قلقلة حرف الدال", "أَحَدٌ") == "qalqalah_akhir"
    assert (
        map_stage2_error_category(0, 3, "خطأ في قلقلة حرف الدال, خطأ في قلقلة حرف الدال", "يَلِدْ, يُولَدْ")
        == "qalqalah_sughra_ganda"
    )
    assert map_stage2_error_category(0, 4, "خطأ في لفظ الضمة لحرف الفاء, خطأ في قلقلة حرف الدال", "كُفُوًا, أَحَدٌۢ") == "harakat_kufuwan"
    assert map_stage2_error_category(0, 1, "خطأ في لفظ السكون", "قُلْ") == "makhraj_harakat_lain"


def test_speaker_group_split_has_zero_leakage() -> None:
    """Memastikan tidak ada participant_id yang bocor antara train dan test pada CV."""
    if not FEATURES_PARQUET_PATH.exists():
        pytest.skip("features_surah_ikhlas.parquet belum dibuat.")
    import pandas as pd

    df = pd.read_parquet(FEATURES_PARQUET_PATH)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    X = np.zeros((len(df), 2))
    y = df["label"].to_numpy()
    groups = df["participant_id"].to_numpy()

    for tr_idx, te_idx in sgkf.split(X, y, groups):
        assert set(groups[tr_idx]).isdisjoint(set(groups[te_idx]))


def test_hierarchical_model_end_to_end_inference() -> None:
    """Menguji inferensi 2-tahap dari file WAV nyata menggunakan bundel model tersimpan."""
    if not BEST_MODEL_PATH.exists() or not REFERENCE_SAMPLES_PATH.exists():
        pytest.skip("Model terbaik atau sampel referensi belum tersedia.")
    import json

    bundle = joblib.load(BEST_MODEL_PATH)
    refs = json.loads(REFERENCE_SAMPLES_PATH.read_text(encoding="utf-8"))

    res_ok = bundle.predict_audio(refs["1"]["correct_path"], verse_number=1)
    assert res_ok["verse_number"] == 1
    assert res_ok["stage1_label"] in (0, 1)
    assert 0.0 <= res_ok["stage1_confidence"] <= 1.0
    assert len(res_ok["pca_2d"]) == 2

    res_err = bundle.predict_audio(refs["4"]["error_path"], verse_number=4)
    assert res_err["stage1_label"] in (0, 1)
    assert res_err["stage2_potential_category"] in {
        "qalqalah_akhir",
        "qalqalah_sughra_ganda",
        "harakat_kufuwan",
        "makhraj_harakat_lain",
    }
    assert isinstance(res_err["stage2_advice"], str) and len(res_err["stage2_advice"]) > 10


def test_streamlit_app_renders_without_exception() -> None:
    """Memastikan seluruh 4 halaman aplikasi Streamlit dapat dirender secara headless tanpa exception."""
    app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
    if not app_path.exists() or not BEST_MODEL_PATH.exists():
        pytest.skip("Aplikasi Streamlit atau model belum tersedia.")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run(timeout=45)
    assert not at.exception

    for page_name in [
        "Bedah Pola Sinyal",
        "Evaluasi & Eksperimen",
        "Peta Tajwid & Materi",
        "Uji Bacaan 2-Tahap",
    ]:
        at.segmented_control(key="main_nav").set_value(page_name).run(timeout=45)
        assert not at.exception, f"Exception pada halaman {page_name}: {at.exception}"
