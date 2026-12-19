"""Aplikasi web interaktif Pengenalan Pola Deteksi Kesalahan Tajwid Surah Al-Ikhlas."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BEST_MODEL_PATH,
    FEATURES_PARQUET_PATH,
    HOP_LENGTH,
    METRICS_SUMMARY_PATH,
    N_FFT,
    N_MELS,
    N_MFCC,
    RAW_DATA_DIR,
    REFERENCE_SAMPLES_PATH,
    REPORTS_DIR,
    SAMPLE_RATE,
    STAGE2_ERROR_CATEGORIES,
    SURAH_IKHLAS_VERSES,
    VIZ_PROJECTION_PATH,
)
from src.data_loader import load_metadata_df
from src.preprocessing import load_and_preprocess_audio

st.set_page_config(
    page_title="Deteksi Pola Tajwid Surah Al-Ikhlas",
    page_icon=":material/graphic_eq:",
    layout="wide",
)


@st.cache_resource(max_entries=2)
def load_model_bundle():
    if not BEST_MODEL_PATH.exists():
        return None
    return joblib.load(BEST_MODEL_PATH)


@st.cache_data(max_entries=4)
def load_reports_data() -> dict[str, Any]:
    data: dict[str, Any] = {}
    if METRICS_SUMMARY_PATH.exists():
        data["summary"] = json.loads(METRICS_SUMMARY_PATH.read_text(encoding="utf-8"))
    if REFERENCE_SAMPLES_PATH.exists():
        data["refs"] = json.loads(REFERENCE_SAMPLES_PATH.read_text(encoding="utf-8"))
    if VIZ_PROJECTION_PATH.exists():
        data["viz_df"] = pd.read_csv(VIZ_PROJECTION_PATH)
    for key, fname in [
        ("ablation", "exp1_feature_ablation.csv"),
        ("dim_red", "exp2_dimensionality_reduction.csv"),
        ("curse", "exp2_curse_of_dimensionality.csv"),
        ("clf_comp", "exp3_classifier_comparison.csv"),
        ("per_verse", "exp3_per_verse_metrics.csv"),
        ("stage2_comp", "exp4_stage2_diagnosis.csv"),
        ("top_features", "top_features.csv"),
    ]:
        p = REPORTS_DIR / fname
        if p.exists():
            data[key] = pd.read_csv(p)
    return data


@st.cache_data(max_entries=2)
def load_sample_catalog() -> pd.DataFrame:
    if (RAW_DATA_DIR / "metadata.csv").exists():
        return load_metadata_df(RAW_DATA_DIR, verify_files=False)
    if FEATURES_PARQUET_PATH.exists():
        return pd.read_parquet(FEATURES_PARQUET_PATH)[
            ["file_name", "audio_path", "participant_id", "verse_number", "label", "label_name", "stage2_category", "error_explanation"]
        ]
    return pd.DataFrame()


def _downsample_waveform_df(sig: np.ndarray, sr: int, max_points: int = 500) -> pd.DataFrame:
    n = len(sig)
    if n == 0:
        return pd.DataFrame({"waktu_detik": [0.0], "amplitudo": [0.0], "rms_energi": [0.0]})
    step = max(1, n // max_points)
    idx = np.arange(0, n, step)
    win = max(1, int(0.02 * sr))
    rms_env = np.sqrt(np.convolve(sig ** 2, np.ones(win) / win, mode="same"))
    return pd.DataFrame({
        "waktu_detik": np.round(idx / sr, 3).astype(str),
        "amplitudo": np.round(sig[idx], 4),
        "rms_energi": np.round(rms_env[idx], 4),
    })


def _plot_mel_and_mfcc(prep: dict[str, Any]):
    sig_pre = prep["preemphasized"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0))
    mel = librosa.feature.melspectrogram(
        y=sig_pre, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    img1 = librosa.display.specshow(
        mel_db, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", ax=axes[0], cmap="magma"
    )
    tail_t = prep["roi_bounds"]["tail"][0] / SAMPLE_RATE
    axes[0].axvline(tail_t, color="#00e5ff", linestyle="--", linewidth=1.4, label="Batas Tail ROI")
    axes[0].set_title("Mel-Spectrogram (64 Bins) & Batas Tail ROI")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.colorbar(img1, ax=axes[0], format="%+2.0f dB")

    mfcc = librosa.feature.mfcc(y=sig_pre, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    img2 = librosa.display.specshow(mfcc, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", ax=axes[1], cmap="coolwarm")
    axes[1].set_title("Koefisien MFCC (1–20)")
    axes[1].set_ylabel("Indeks MFCC")
    fig.colorbar(img2, ax=axes[1])
    fig.tight_layout()
    return fig


def main() -> None:
    bundle = load_model_bundle()
    reports = load_reports_data()
    catalog_df = load_sample_catalog()

    st.title("Deteksi Pola Tajwid Surah Al-Ikhlas", icon=":material/graphic_eq:", anchor=False)
    st.caption(
        "Sistem Pengenalan Pola Audio Hierarkis 2-Tahap: Verifikasi Bacaan (Benar vs Salah) & Diagnosa Pola Kesalahan Tajwid/Harakat"
    )

    if bundle is None:
        st.error(
            "Model terbaik belum ditemukan di `models/best_tajwid_pipeline.joblib`. "
            "Jalankan `scripts/download_dataset.py`, `scripts/build_features.py`, dan `scripts/train_and_evaluate.py` terlebih dahulu.",
            title="Model belum siap",
        )
        return

    # Sidebar: pemilihan ayat, teks Arab, & audio referensi
    with st.sidebar:
        st.header("Konteks Ayat Uji", icon=":material/menu_book:")
        selected_verse = st.selectbox(
            "Pilih Ayat Surah Al-Ikhlas",
            options=[1, 2, 3, 4],
            format_func=lambda v: f"Ayat {v}: {SURAH_IKHLAS_VERSES[v]['transliteration']}",
            key="selected_verse",
        )
        v_info = SURAH_IKHLAS_VERSES[selected_verse]

        with st.container(border=True):
            st.markdown(f"### {v_info['arabic']}")
            st.caption(f"*{v_info['transliteration']}*")
            st.write(v_info["translation"])
            st.info(v_info["tajwid_focus"], icon=":material/school:")

        refs = reports.get("refs", {})
        if str(selected_verse) in refs:
            ref_v = refs[str(selected_verse)]
            st.subheader("Audio Referensi Dataset", icon=":material/headphones:")
            if Path(ref_v["correct_path"]).is_file():
                st.caption("Contoh Bacaan Benar (Correct):")
                st.audio(ref_v["correct_path"], alt=f"Contoh bacaan benar Surah Al-Ikhlas ayat {selected_verse}")
            if Path(ref_v["error_path"]).is_file():
                st.caption(f"Contoh Bacaan Salah ({ref_v.get('error_category', 'error')}):")
                st.audio(ref_v["error_path"], alt=f"Contoh bacaan salah Surah Al-Ikhlas ayat {selected_verse}")

    # Navigasi utama berbasis segmented_control agar hanya tab aktif yang dieksekusi
    active_page = st.segmented_control(
        "Menu Navigasi",
        options=[
            "Uji Bacaan 2-Tahap",
            "Bedah Pola Sinyal",
            "Evaluasi & Eksperimen",
            "Peta Tajwid & Materi",
        ],
        default="Uji Bacaan 2-Tahap",
        required=True,
        label_visibility="collapsed",
        key="main_nav",
    )

    audio_source = None
    audio_caption = ""
    expected_ground_truth = None

    if active_page in ("Uji Bacaan 2-Tahap", "Bedah Pola Sinyal"):
        with st.container(border=True):
            st.markdown(f"**Input Audio untuk Ayat {selected_verse}** — {v_info['arabic']}")
            input_mode = st.segmented_control(
                "Pilih Sumber Audio",
                options=["Sampel Uji Dataset", "Rekam Mikrofon", "Unggah File WAV"],
                default="Sampel Uji Dataset",
                required=True,
                key="input_mode",
            )

            if input_mode == "Rekam Mikrofon":
                rec = st.audio_input(
                    f"Rekam bacaan Ayat {selected_verse} ({v_info['transliteration']})",
                    sample_rate=SAMPLE_RATE,
                    key="mic_recorder",
                )
                if rec is not None:
                    audio_source = rec.getvalue()
                    audio_caption = "Rekaman Mikrofon Pengguna"
            elif input_mode == "Unggah File WAV":
                up = st.file_uploader(
                    "Unggah rekaman suara (.wav)",
                    type=["wav"],
                    key="wav_uploader",
                )
                if up is not None:
                    audio_source = up.getvalue()
                    audio_caption = f"File Unggahan: {up.name}"
            else:
                if len(catalog_df) > 0:
                    sub_cat = catalog_df[catalog_df["verse_number"] == selected_verse].copy()
                    filter_cls = st.segmented_control(
                        "Filter Kategori Sampel",
                        options=["Semua", "Benar (Correct)", "Salah (Error)"],
                        default="Semua",
                        required=True,
                        key="sample_filter",
                    )
                    if filter_cls == "Benar (Correct)":
                        sub_cat = sub_cat[sub_cat["label"] == 1]
                    elif filter_cls == "Salah (Error)":
                        sub_cat = sub_cat[sub_cat["label"] == 0]

                    sub_cat = sub_cat.head(60)
                    options_idx = sub_cat.index.tolist()
                    if options_idx:
                        chosen_idx = st.selectbox(
                            "Pilih file sampel dari dataset Hugging Face",
                            options=options_idx,
                            format_func=lambda idx: (
                                f"{sub_cat.loc[idx, 'file_name']} | "
                                f"{'BENAR' if sub_cat.loc[idx, 'label'] == 1 else 'SALAH (' + str(sub_cat.loc[idx, 'stage2_category']) + ')'}"
                            ),
                            key="dataset_sample_select",
                        )
                        chosen_row = sub_cat.loc[chosen_idx]
                        if Path(chosen_row["audio_path"]).is_file():
                            audio_source = chosen_row["audio_path"]
                            audio_caption = f"Sampel Dataset: {chosen_row['file_name']}"
                            expected_ground_truth = chosen_row
                    else:
                        st.warning("Tidak ada sampel untuk filter tersebut.")

    # =========================================================================
    # HALAMAN 1: UJI BACAAN 2-TAHAP
    # =========================================================================
    if active_page == "Uji Bacaan 2-Tahap":
        if audio_source is None:
            st.info(
                "Silakan pilih sampel dataset, rekam suara lewat mikrofon, atau unggah file `.wav` di atas untuk memulai deteksi tajwid 2-tahap.",
                title="Menunggu input audio",
            )
            return

        with st.spinner("Mengekstrak fitur multi-domain & menjalankan klasifikasi 2-tahap..."):
            pred = bundle.predict_audio(audio_source, verse_number=selected_verse)

        st.audio(audio_source, alt=f"Pemutar audio uji: {audio_caption}")

        if expected_ground_truth is not None:
            gt_txt = (
                "Benar (Correct)"
                if int(expected_ground_truth["label"]) == 1
                else f"Salah ({expected_ground_truth['stage2_category']}) — {expected_ground_truth['error_explanation']}"
            )
            st.caption(f"Label Ground Truth Dataset: {gt_txt}")

        # Hasil Tahap 1 & Tahap 2
        col_res1, col_res2 = st.columns([1, 1], border=True)
        with col_res1:
            st.subheader("Tahap 1: Verifikasi Tajwid", icon=":material/verified:")
            if pred["stage1_label"] == 1:
                st.success(
                    f"**{pred['stage1_label_text']}** (Keyakinan: {pred['stage1_confidence']:.1%})",
                    title="Bacaan Sesuai Tajwid",
                )
            else:
                st.error(
                    f"**{pred['stage1_label_text']}** (Keyakinan: {pred['stage1_confidence']:.1%})",
                    title="Terindikasi Kesalahan Tajwid",
                )
            with st.container(horizontal=True):
                st.metric("Prob. Benar", f"{pred['stage1_probabilities']['correct']:.1%}")
                st.metric("Prob. Salah", f"{pred['stage1_probabilities']['error']:.1%}")
                st.metric("Durasi Aktif", f"{pred['preprocessed']['trimmed_duration']:.2f} dtk")

        with col_res2:
            st.subheader("Tahap 2: Diagnosa Kategori Error", icon=":material/troubleshoot:")
            if pred["stage1_label"] == 0:
                st.warning(pred["stage2_display_name"], title="Pola Kesalahan Terdeteksi")
                st.write(pred["stage2_description"])
                st.info(f"**Saran Perbaikan:** {pred['stage2_advice']}", icon=":material/lightbulb:")
            else:
                st.success("Tidak ada pelanggaran dominan yang terdeteksi.", title="Artikulasi & Qalqalah Baik")
                st.caption(
                    f"Sebagai referensi preventif, pola risiko terdekat pada bacaan ini adalah "
                    f"'{STAGE2_ERROR_CATEGORIES[pred['stage2_potential_category']]['short_name']}'."
                )

            s2_df = pd.DataFrame([
                {
                    "Kategori": STAGE2_ERROR_CATEGORIES[k]["short_name"],
                    "Probabilitas": round(v, 4),
                }
                for k, v in sorted(pred["stage2_probabilities"].items(), key=lambda x: x[1], reverse=True)
            ])
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": s2_df},
                    "xAxis": {"type": "value", "max": 1.0},
                    "yAxis": {"type": "category", "inverse": True},
                    "series": [{"type": "bar", "encode": {"x": "Probabilitas", "y": "Kategori"}}],
                },
                height=220,
                alt="Distribusi probabilitas kategori kesalahan tajwid Tahap 2",
            )

        # Perbandingan Sinyal Waveform & Posisi di Ruang Fitur PCA
        col_w, col_p = st.columns(2, border=True)
        with col_w:
            st.subheader("Gelombang Sinyal & Zona Tail ROI", icon=":material/waves:")
            prep = pred["preprocessed"]
            wf_df = _downsample_waveform_df(prep["signal"], SAMPLE_RATE)
            tail_t_str = str(round(prep["roi_bounds"]["tail"][0] / SAMPLE_RATE, 3))
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": wf_df},
                    "xAxis": {"type": "category", "name": "Detik"},
                    "yAxis": {"type": "value", "min": -1, "max": 1},
                    "series": [
                        {"type": "line", "name": "Amplitudo", "showSymbol": False, "encode": {"x": "waktu_detik", "y": "amplitudo"}},
                        {
                            "type": "line",
                            "name": "Selubung RMS",
                            "showSymbol": False,
                            "encode": {"x": "waktu_detik", "y": "rms_energi"},
                            "markLine": {"data": [{"xAxis": tail_t_str, "name": "Mulai Tail ROI"}]},
                        },
                    ],
                },
                height=320,
                alt="Gelombang amplitudo dan selubung energi RMS audio uji dengan batas Tail ROI Qalqalah",
            )

        with col_p:
            st.subheader("Posisi Sampel di Ruang Fitur 2D PCA", icon=":material/scatter_plot:")
            viz_df = reports.get("viz_df")
            if viz_df is not None:
                v_sub = viz_df[viz_df["verse_number"] == selected_verse]
                ok_pts = v_sub[v_sub["label"] == 1][["pca_1", "pca_2"]].round(3)
                err_pts = v_sub[v_sub["label"] == 0][["pca_1", "pca_2"]].round(3)
                ux, uy = round(pred["pca_2d"][0], 3), round(pred["pca_2d"][1], 3)
                st.echarts_chart(
                    {
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "item"},
                        "xAxis": {"type": "value", "name": "PCA 1"},
                        "yAxis": {"type": "value", "name": "PCA 2"},
                        "series": [
                            {
                                "type": "scatter",
                                "name": "Referensi Benar",
                                "symbolSize": 7,
                                "itemStyle": {"opacity": 0.65, "color": "#0F766E"},
                                "data": ok_pts.values.tolist(),
                            },
                            {
                                "type": "scatter",
                                "name": "Referensi Salah",
                                "symbolSize": 7,
                                "itemStyle": {"opacity": 0.65, "color": "#DC2626"},
                                "data": err_pts.values.tolist(),
                            },
                            {
                                "type": "scatter",
                                "name": "Audio Uji Anda",
                                "symbol": "pin",
                                "symbolSize": 18,
                                "itemStyle": {"color": "#D97706"},
                                "data": [[ux, uy]],
                            },
                        ],
                    },
                    height=320,
                    alt="Posisi vektor fitur audio uji terhadap sebaran bacaan benar dan salah pada ruang 2D PCA",
                )

    # =========================================================================
    # HALAMAN 2: BEDAH POLA SINYAL & EKSTRAKSI FITUR
    # =========================================================================
    elif active_page == "Bedah Pola Sinyal":
        if audio_source is None:
            st.info("Pilih atau rekam audio di atas untuk membedah sinyal dan nilai fitur.", title="Menunggu input audio")
            return

        prep = load_and_preprocess_audio(audio_source)
        pred = bundle.predict_audio(audio_source, verse_number=selected_verse)
        feats = pred["features"]

        with st.container(horizontal=True):
            st.metric("Durasi Awal", f"{prep['raw_duration']:.2f} dtk", border=True)
            st.metric("Durasi Aktif (Trimmed)", f"{prep['trimmed_duration']:.2f} dtk", border=True)
            st.metric("Rasio Sinyal Aktif", f"{prep['active_ratio']:.1%}", border=True)
            st.metric("Tail-to-Body RMS Ratio", f"{feats['roi_tail_to_body_rms_ratio']:.3f}", border=True)
            st.metric("Tail Burst Peaks", f"{int(feats['roi_tail_burst_peaks'])}", border=True)

        with st.container(border=True):
            st.subheader("Mel-Spectrogram 64-Mel & Heatmap Koefisien MFCC", icon=":material/grid_on:")
            fig_spec = _plot_mel_and_mfcc(prep)
            st.pyplot(
                fig_spec,
                width="stretch",
                alt="Mel-Spectrogram dengan garis batas Tail ROI dan heatmap koefisien MFCC 1 sampai 20",
            )
            plt.close(fig_spec)

        with st.container(border=True):
            st.subheader("Nilai Fitur Kunci Ekstraksi Multi-Domain", icon=":material/table_chart:")
            key_feat_rows = [
                ("glob_duration_trimmed", "Global 1D", feats["glob_duration_trimmed"]),
                ("glob_zcr_mean", "Global 1D", feats["glob_zcr_mean"]),
                ("glob_rms_mean", "Global 1D", feats["glob_rms_mean"]),
                ("glob_centroid_mean", "Global 1D", feats["glob_centroid_mean"]),
                ("roi_tail_to_body_rms_ratio", "Lokal ROI Qalqalah", feats["roi_tail_to_body_rms_ratio"]),
                ("roi_tail_occlusion_dip_ratio", "Lokal ROI Qalqalah", feats["roi_tail_occlusion_dip_ratio"]),
                ("roi_tail_burst_prominence", "Lokal ROI Qalqalah", feats["roi_tail_burst_prominence"]),
                ("roi_mid_to_start_rms_ratio", "Lokal ROI Tengah", feats["roi_mid_to_start_rms_ratio"]),
                ("glcm_full_contrast_mean", "Tekstur GLCM 2D", feats["glcm_full_contrast_mean"]),
                ("glcm_full_homogeneity_mean", "Tekstur GLCM 2D", feats["glcm_full_homogeneity_mean"]),
                ("glcm_tail_contrast_mean", "Tekstur GLCM Tail", feats["glcm_tail_contrast_mean"]),
                ("glcm_tail_energy_mean", "Tekstur GLCM Tail", feats["glcm_tail_energy_mean"]),
            ]
            st.dataframe(
                pd.DataFrame(key_feat_rows, columns=["Nama Fitur", "Kelompok", "Nilai"]),
                hide_index=True,
                width="stretch",
                alt="Tabel ringkasan nilai fitur global, lokal ROI Qalqalah, dan tekstur GLCM",
            )

    # =========================================================================
    # HALAMAN 3: EVALUASI & EKSPERIMEN MODEL
    # =========================================================================
    elif active_page == "Evaluasi & Eksperimen":
        summary = reports.get("summary", {})
        if not summary:
            st.warning("Ringkasan eksperimen belum tersedia.")
            return

        s1_best = summary["stage1_best"]
        s2_best = summary["stage2_best"]
        ds_info = summary["dataset"]

        with st.container(horizontal=True):
            st.metric("Total Sampel", f"{ds_info['total_samples']:,}", border=True)
            st.metric("Partisipan Unik", f"{ds_info['unique_participants']}", border=True)
            st.metric(
                "Akurasi Terbaik Tahap 1",
                f"{s1_best['metrics']['accuracy']:.1%}",
                f"{s1_best['classifier']} ({s1_best['mode']})",
                border=True,
            )
            st.metric(
                "F1-Macro Tahap 1",
                f"{s1_best['metrics']['f1_macro']:.3f}",
                f"ROC-AUC {s1_best['metrics']['roc_auc']:.3f}",
                border=True,
            )
            st.metric(
                "Akurasi Diagnosa Tahap 2",
                f"{s2_best['metrics']['accuracy']:.1%}",
                f"{s2_best['classifier']} (4 kelas)",
                border=True,
            )

        c1, c2 = st.columns(2, border=True)
        with c1:
            st.subheader("Komparasi Classifier Tahap 1", icon=":material/bar_chart:")
            clf_comp = reports.get("clf_comp")
            if clf_comp is not None:
                wide_clf = clf_comp.pivot(index="classifier", columns="scheme", values="f1_macro").reset_index()
                st.echarts_chart(
                    {
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": wide_clf.round(4)},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "min": 0.4, "max": 1.0},
                        "series": [{"type": "bar"} for _ in wide_clf.columns[1:]],
                    },
                    height=330,
                    alt="Perbandingan skor F1-Macro 5 algoritma pengklasifikasi antara skema Unified dan Per-Verse Specialist",
                )

        with c2:
            st.subheader("Studi Ablasi Kelompok Fitur", icon=":material/layers:")
            ab_df = reports.get("ablation")
            if ab_df is not None:
                st.echarts_chart(
                    {
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": ab_df[["feature_group", "accuracy", "f1_macro", "roc_auc"]].round(4)},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "min": 0.4, "max": 1.0},
                        "series": [{"type": "bar"}, {"type": "bar"}, {"type": "bar"}],
                    },
                    height=330,
                    alt="Perbandingan performa fitur Global 1D, Lokal ROI, GLCM 2D, dan Gabungan Multi-Domain",
                )

        c3, c4 = st.columns(2, border=True)
        with c3:
            st.subheader("Kurva Curse of Dimensionality", icon=":material/trending_down:")
            curse_df = reports.get("curse")
            if curse_df is not None:
                curse_plot = curse_df.assign(dim=curse_df["n_features"].astype(str))[
                    ["dim", "train_error", "cv_error", "svm_cv_error"]
                ].round(4)
                st.echarts_chart(
                    {
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": curse_plot},
                        "xAxis": {"type": "category", "name": "Dimensi d"},
                        "yAxis": {"type": "value", "name": "Error Rate"},
                        "series": [
                            {"type": "line", "name": "kNN Train Error"},
                            {"type": "line", "name": "kNN CV Test Error"},
                            {"type": "line", "name": "SVM CV Test Error"},
                        ],
                    },
                    height=320,
                    alt="Kurva error rate pelatihan dan validasi silang terhadap jumlah dimensi fitur d",
                )

        with c4:
            st.subheader("Akurasi per Ayat & Confusion Matrix", icon=":material/fact_check:")
            pv_df = reports.get("per_verse")
            if pv_df is not None:
                st.dataframe(
                    pv_df[["verse_number", "accuracy", "precision", "recall", "f1_macro", "roc_auc"]].round(4),
                    hide_index=True,
                    width="stretch",
                    alt="Metrik evaluasi Tahap 1 untuk masing-masing Ayat 1 sampai 4",
                )
            cm_fig_path = REPORTS_DIR / "figures" / "06_confusion_matrices.png"
            if cm_fig_path.exists():
                st.image(
                    str(cm_fig_path),
                    width="stretch",
                    alt="Confusion Matrix out-of-fold Tahap 1 dua kelas dan Tahap 2 empat kategori kesalahan",
                )

    # =========================================================================
    # HALAMAN 4: PETA TAJWID & KETERKAITAN MATERI KULIAH
    # =========================================================================
    else:
        with st.container(border=True):
            st.subheader("Peta Fokus Tajwid Surah Al-Ikhlas (Ayat 1–4)", icon=":material/auto_stories:")
            rows_v = [
                {
                    "Ayat": v,
                    "Teks Arab": info["arabic"],
                    "Transliterasi": info["transliteration"],
                    "Fokus Tajwid & Titik Rawan Kesalahan": info["tajwid_focus"],
                }
                for v, info in SURAH_IKHLAS_VERSES.items()
            ]
            st.dataframe(
                pd.DataFrame(rows_v),
                hide_index=True,
                width="stretch",
                alt="Ringkasan teks Arab, transliterasi, dan fokus hukum tajwid Surah Al-Ikhlas ayat 1 hingga 4",
            )

        with st.container(border=True):
            st.subheader("Pemetaan Implementasi dengan Materi Perkuliahan Pengenalan Pola", icon=":material/school:")
            mapping_rows = [
                ("Training vs Classification Mode", "Pattern Recognition.pptx & 16-9-2025.pptx", "Pemisahan pipeline pelatihan offline (`train_and_evaluate.py`) & inferensi interaktif Streamlit"),
                ("Pra-pemrosesan & Kuantisasi", "L7. Image Processing & 01_introduction ml.pdf", "Resampling 16 kHz, Silence Trimming, Pre-emphasis 0.97, & kuantisasi Mel-Spectrogram 32-level"),
                ("Fitur Global vs Lokal/Regional", "L7 & lecture_9_2_featureextraction.pdf", "Statistik orde-1 (Mean, Std, Skew, Kurtosis, Entropy) + Segmentasi ROI Awal-Tengah-Tail Qalqalah"),
                ("Tekstur Orde-2 (Co-occurrence)", "lecture_9_2_featureextraction.pdf (hal. 14)", "Ekstraksi GLCM (Contrast, Dissimilarity, Homogeneity, Energy, Correlation) pada citra Mel-Spectrogram"),
                ("Reduksi Dimensi & Curse of Dimensionality", "PR_Review.ppt & lecture_9_2 (hal. 6, 16-17)", "Uji kurva error vs dimensi d, SelectKBest (ANOVA/MI), PCA, & Fisher's Linear Discriminant (LDA)"),
                ("Pengklasifikasi & Anti-Leakage", "01_introduction ml.pdf & 16-9-2025.pptx", "Komparasi kNN, SVM Linear/RBF, Random Forest, MLP dengan 5-Fold StratifiedGroupKFold (participant_id)"),
            ]
            st.dataframe(
                pd.DataFrame(mapping_rows, columns=["Konsep Materi", "Sumber Slide Kuliah", "Implementasi pada Proyek"]),
                hide_index=True,
                width="stretch",
                alt="Tabel pemetaan konsep teori perkuliahan Pengenalan Pola ke modul proyek",
            )


if __name__ == "__main__":
    main()
