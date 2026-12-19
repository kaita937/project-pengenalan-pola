"""Metrik evaluasi dan pembuatan grafik resolusi tinggi untuk laporan & dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE, STAGE2_ERROR_CATEGORIES
from src.preprocessing import load_and_preprocess_audio

sns.set_theme(style="whitegrid", context="notebook")


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    average: str = "binary",
) -> dict[str, float]:
    """Menghitung metrik lengkap klasifikasi (Accuracy, Balanced Acc, Precision, Recall, F1, ROC-AUC)."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if y_prob is not None and average == "binary":
        try:
            pos_prob = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            metrics["roc_auc"] = float(roc_auc_score(y_true, pos_prob))
        except Exception:
            metrics["roc_auc"] = float("nan")
    return metrics


def plot_waveform_spectrogram_comparison(
    correct_wav: str | Path,
    error_wav: str | Path,
    output_path: Path,
    verse_label: str = "Ayat 1 (قُلْ هُوَ اللَّهُ أَحَدٌ)",
) -> None:
    """Plot perbandingan Waveform & Mel-Spectrogram antara bacaan Correct vs Error Qalqalah."""
    prep_ok = load_and_preprocess_audio(correct_wav, sr=SAMPLE_RATE)
    prep_err = load_and_preprocess_audio(error_wav, sr=SAMPLE_RATE)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), dpi=180)
    samples = [
        ("Bacaan Benar (Correct - Sesuai Qalqalah)", prep_ok, "#1b7f5a"),
        ("Bacaan Salah (Error - Qalqalah Dal Lemah/Hilang)", prep_err, "#c0392b"),
    ]

    for col, (title, prep, color) in enumerate(samples):
        sig = prep["signal"]
        t = np.arange(len(sig)) / SAMPLE_RATE
        tail_start_t = prep["roi_bounds"]["tail"][0] / SAMPLE_RATE

        ax_wave = axes[0, col]
        ax_wave.plot(t, sig, color=color, linewidth=0.8, alpha=0.85)
        ax_wave.axvspan(tail_start_t, t[-1], color="#f39c12", alpha=0.22, label="Zona Tail ROI (25% Akhir)")
        ax_wave.set_title(title, fontsize=11, fontweight="bold")
        ax_wave.set_xlabel("Waktu (detik)")
        ax_wave.set_ylabel("Amplitudo Ternormalisasi")
        ax_wave.legend(loc="upper right", fontsize=8)

        ax_spec = axes[1, col]
        mel = librosa.feature.melspectrogram(
            y=prep["preemphasized"], sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        img = librosa.display.specshow(
            mel_db, sr=SAMPLE_RATE, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", ax=ax_spec, cmap="magma"
        )
        ax_spec.axvline(tail_start_t, color="#00e5ff", linestyle="--", linewidth=1.4, label="Batas Tail ROI")
        ax_spec.set_title("Mel-Spectrogram (64 Mel Bins, Skala dB)", fontsize=10)
        ax_spec.legend(loc="upper right", fontsize=8)
        fig.colorbar(img, ax=ax_spec, format="%+2.0f dB")

    fig.suptitle(f"Perbandingan Pola Sinyal Audio & Spektrogram — {verse_label}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_ablation(ablation_df: pd.DataFrame, output_path: Path) -> None:
    """Plot hasil studi ablasi kelompok fitur (Global 1D vs ROI vs GLCM vs Gabungan)."""
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=180)
    melted = ablation_df.melt(
        id_vars=["feature_group", "n_features"],
        value_vars=["accuracy", "f1_macro", "roc_auc"],
        var_name="Metrik",
        value_name="Skor",
    )
    melted["Metrik"] = melted["Metrik"].map(
        {"accuracy": "Accuracy", "f1_macro": "F1-Macro", "roc_auc": "ROC-AUC"}
    )
    sns.barplot(data=melted, x="feature_group", y="Skor", hue="Metrik", palette="viridis", ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Studi Ablasi Kelompok Fitur (5-Fold StratifiedGroupKFold)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Kelompok Fitur")
    ax.set_ylabel("Skor Validasi Silang")
    plt.xticks(rotation=10)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_curse_of_dimensionality(curse_df: pd.DataFrame, output_path: Path) -> None:
    """Plot kurva Error Rate (Train vs CV Test) terhadap jumlah dimensi fitur d."""
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=180)
    ax.plot(
        curse_df["n_features"],
        curse_df["train_error"],
        marker="o",
        linewidth=2.2,
        color="#27ae60",
        label="Training Error Rate",
    )
    ax.plot(
        curse_df["n_features"],
        curse_df["cv_error"],
        marker="s",
        linewidth=2.4,
        color="#2980b9",
        label="CV Test Error Rate (Pembicara Baru)",
    )
    best_idx = curse_df["cv_error"].idxmin()
    best_row = curse_df.loc[best_idx]
    ax.scatter(
        [best_row["n_features"]],
        [best_row["cv_error"]],
        color="#e74c3c",
        s=110,
        zorder=5,
        label=f"Optimal d={int(best_row['n_features'])} (CV Error={best_row['cv_error']:.3f})",
    )
    ax.set_title("Analisis Curse of Dimensionality: Error Rate vs Jumlah Fitur (d)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Jumlah Fitur Terpilih (d)")
    ax.set_ylabel("Error Rate (1 - Accuracy)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_pca_lda_feature_space(
    viz_df: pd.DataFrame,
    lda_stage1_1d: np.ndarray,
    y_stage1: np.ndarray,
    lda_stage2_2d: np.ndarray,
    y_stage2: Iterable[str],
    output_path: Path,
) -> None:
    """Plot proyeksi 2D PCA, Fisher LDA 1D (Tahap 1), dan Fisher LDA 2D (Tahap 2)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=180)

    # Panel 1: 2D PCA Tahap 1
    sns.scatterplot(
        data=viz_df,
        x="pca_1",
        y="pca_2",
        hue="label_name",
        style="verse_number",
        palette={"correct": "#1b7f5a", "error": "#c0392b"},
        alpha=0.72,
        s=38,
        ax=axes[0],
    )
    axes[0].set_title("Proyeksi 2D PCA (Seluruh Sampel)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Principal Component 1")
    axes[0].set_ylabel("Principal Component 2")

    # Panel 2: Fisher LDA 1D Tahap 1
    df_lda1 = pd.DataFrame({"LD1": lda_stage1_1d.ravel(), "Kelas": np.where(y_stage1 == 1, "Correct", "Error")})
    sns.kdeplot(
        data=df_lda1,
        x="LD1",
        hue="Kelas",
        fill=True,
        common_norm=False,
        palette={"Correct": "#1b7f5a", "Error": "#c0392b"},
        alpha=0.45,
        ax=axes[1],
    )
    axes[1].set_title("Proyeksi Fisher's Linear Discriminant (Tahap 1)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Komponen Diskriminan Linear (LD1)")
    axes[1].set_ylabel("Kepadatan Probabilitas")

    # Panel 3: Fisher LDA 2D Tahap 2 (4 Kategori Error)
    df_lda2 = pd.DataFrame(
        {
            "LD1": lda_stage2_2d[:, 0],
            "LD2": lda_stage2_2d[:, 1],
            "Kategori": [STAGE2_ERROR_CATEGORIES[c]["short_name"] for c in y_stage2],
        }
    )
    sns.scatterplot(data=df_lda2, x="LD1", y="LD2", hue="Kategori", alpha=0.8, s=42, ax=axes[2])
    axes[2].set_title("Proyeksi 2D Fisher LDA (Tahap 2: 4 Kategori Error)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("LD1")
    axes[2].set_ylabel("LD2")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_classifier_comparison(comp_df: pd.DataFrame, output_path: Path) -> None:
    """Plot komparasi performa 5 classifier pada skema Unified vs Per-Verse Specialist."""
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=180)
    sns.barplot(
        data=comp_df,
        x="classifier",
        y="f1_macro",
        hue="scheme",
        palette="Set2",
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Komparasi Pengklasifikasi Tahap 1: Unified vs Per-Verse Specialist", fontsize=12, fontweight="bold")
    ax.set_xlabel("Algoritma Pengklasifikasi")
    ax.set_ylabel("F1-Macro (5-Fold StratifiedGroupKFold)")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    y1_true: np.ndarray,
    y1_pred: np.ndarray,
    y2_true: np.ndarray,
    y2_pred: np.ndarray,
    stage2_labels: list[str],
    output_path: Path,
) -> None:
    """Plot Confusion Matrix untuk Tahap 1 (2 kelas) dan Tahap 2 (4 kelas error)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=180)

    cm1 = confusion_matrix(y1_true, y1_pred, labels=[0, 1])
    sns.heatmap(
        cm1,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Error (0)", "Correct (1)"],
        yticklabels=["Error (0)", "Correct (1)"],
        ax=axes[0],
    )
    axes[0].set_title("Confusion Matrix Tahap 1 (Out-of-Fold)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Prediksi")
    axes[0].set_ylabel("Aktual")

    cm2 = confusion_matrix(y2_true, y2_pred, labels=stage2_labels)
    short_names = [STAGE2_ERROR_CATEGORIES[c]["short_name"] for c in stage2_labels]
    sns.heatmap(
        cm2,
        annot=True,
        fmt="d",
        cmap="Oranges",
        xticklabels=short_names,
        yticklabels=short_names,
        ax=axes[1],
    )
    axes[1].set_title("Confusion Matrix Tahap 2 (Diagnosa Error)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Prediksi")
    axes[1].set_ylabel("Aktual")
    plt.setp(axes[1].get_xticklabels(), rotation=20, ha="right")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
