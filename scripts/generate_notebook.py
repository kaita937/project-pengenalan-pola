"""Generator Jupyter Notebook laporan & eksperimen Pengenalan Pola Tajwid Surah Al-Ikhlas."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "eksperimen_pengenalan_pola_al_ikhlas.ipynb"


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# Sistem Pengenalan Pola Deteksi Kesalahan Bacaan Tajwid Surah Al-Ikhlas (Hierarkis 2-Tahap)\n\n"
        "Notebook ini mendokumentasikan alur lengkap proyek **Pengenalan Pola Audio (*Computer-Assisted Quranic Tajweed Assessment*)** "
        "menggunakan dataset [`MuazAhmad7/Surah_Ikhlas-Labeled_Dataset`](https://huggingface.co/datasets/MuazAhmad7/Surah_Ikhlas-Labeled_Dataset).\n\n"
        "### Keterkaitan dengan Materi Perkuliahan\n"
        "1. **Training Mode vs Classification Mode** (*Pattern Recognition.pptx*, *16-9-2025.pptx*)\n"
        "2. **Pra-pemrosesan Sinyal & Representasi Fitur Global vs Lokal/ROI** (*L7. Image Processing*, *lecture_9_2_featureextraction.pdf*)\n"
        "3. **Statistik Histogram Orde-1 & Tekstur Orde-2 GLCM pada Mel-Spectrogram** (*lecture_9_2*, *01_introduction ml.pdf*)\n"
        "4. **Curse of Dimensionality & Reduksi Dimensi (SelectKBest, PCA, Fisher's Linear Discriminant / LDA)** (*PR_Review.ppt*, *lecture_9_2*)\n"
        "5. **Komparasi Pengklasifikasi (`kNN`, `SVM`, `Random Forest`, `MLP`) tanpa Kebocoran Pembicara (`StratifiedGroupKFold`)**"
    ))

    cells.append(nbf.v4.new_code_cell(
        "import json\n"
        "import sys\n"
        "from pathlib import Path\n\n"
        "import joblib\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import seaborn as sns\n"
        "from IPython.display import Image, display\n\n"
        "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "if str(PROJECT_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
        "from src.config import (\n"
        "    BEST_MODEL_PATH, FEATURES_PARQUET_PATH, FIGURES_DIR, METRICS_SUMMARY_PATH,\n"
        "    REPORTS_DIR, STAGE2_ERROR_CATEGORIES, SURAH_IKHLAS_VERSES\n"
        ")\n"
        "from src.data_loader import load_metadata_df\n\n"
        "sns.set_theme(style='whitegrid')\n"
        "df_meta = load_metadata_df(verify_files=True)\n"
        "df_feat = pd.read_parquet(FEATURES_PARQUET_PATH)\n"
        "summary = json.loads(METRICS_SUMMARY_PATH.read_text(encoding='utf-8'))\n"
        "print(f'Total Sampel: {len(df_feat)} | Partisipan Unik: {df_meta[\"participant_id\"].nunique()} | Total Fitur: {summary[\"dataset\"][\"n_total_features\"]}')\n"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 1. Eksplorasi Dataset Surah Al-Ikhlas (Ayat 1–4)\n"
        "Setiap file berpola `ID{participant}V{verse}{T/F}.wav`. Kita mengelompokkan berdasarkan `participant_id` saat validasi silang agar suara pembicara yang sama tidak bocor antara data *train* dan *test*."
    ))

    cells.append(nbf.v4.new_code_cell(
        "fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))\n"
        "ct_verse = df_meta.groupby(['verse_number', 'label_name']).size().unstack(fill_value=0)\n"
        "ct_verse.plot(kind='bar', ax=axes[0], color=['#1b7f5a', '#c0392b'])\n"
        "axes[0].set_title('Distribusi Kelas Benar vs Salah per Ayat')\n"
        "axes[0].set_xlabel('Nomor Ayat Surah Al-Ikhlas')\n"
        "axes[0].set_ylabel('Jumlah Rekaman')\n"
        "axes[0].tick_params(axis='x', rotation=0)\n\n"
        "err_counts = df_meta[df_meta['label'] == 0]['stage2_category'].value_counts()\n"
        "err_labels = [STAGE2_ERROR_CATEGORIES[k]['short_name'] for k in err_counts.index]\n"
        "sns.barplot(x=err_counts.values, y=err_labels, hue=err_labels, legend=False, palette='Oranges_r', ax=axes[1])\n"
        "axes[1].set_title('Distribusi 4 Kategori Kesalahan Spesifik (Tahap 2)')\n"
        "axes[1].set_xlabel('Jumlah Sampel Error')\n"
        "plt.tight_layout()\n"
        "plt.show()\n\n"
        "display(ct_verse)"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 2. Pra-pemrosesan Audio & Perbandingan Pola Sinyal (Global vs Tail ROI)\n"
        "Tahap pra-pemrosesan melakukan konversi mono 16 kHz, pemotongan jeda hening (`top_db=25`), normalisasi amplitudo, dan *pre-emphasis* (`0.97`). "
        "Zona **Tail ROI (25% akhir)** disorot untuk menangkap pantulan Qalqalah Kubra pada huruf Dal (`أَحَدٌ` / `الصَّمَدُ` / `يُولَدْ`)."
    ))

    cells.append(nbf.v4.new_code_cell(
        "display(Image(filename=str(FIGURES_DIR / '01_waveform_spectrogram_comparison.png')))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 3. Studi Ablasi Kelompok Fitur (1D Global, Lokal ROI, & 2D GLCM Spektrogram)"
    ))

    cells.append(nbf.v4.new_code_cell(
        "ablation_df = pd.read_csv(REPORTS_DIR / 'exp1_feature_ablation.csv')\n"
        "display(ablation_df[['feature_group', 'n_features', 'accuracy', 'balanced_accuracy', 'f1_macro', 'roc_auc']].round(4))\n"
        "display(Image(filename=str(FIGURES_DIR / '02_feature_ablation.png')))\n\n"
        "top_feats = pd.read_csv(REPORTS_DIR / 'top_features.csv').head(15)\n"
        "print('15 Fitur Paling Diskriminatif (Random Forest Importance):')\n"
        "display(top_feats)"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 4. Reduksi Dimensi (PCA & Fisher LDA) dan Pembuktian *Curse of Dimensionality*"
    ))

    cells.append(nbf.v4.new_code_cell(
        "dim_df = pd.read_csv(REPORTS_DIR / 'exp2_dimensionality_reduction.csv')\n"
        "display(dim_df[['method', 'accuracy', 'f1_macro', 'roc_auc']].round(4))\n"
        "display(Image(filename=str(FIGURES_DIR / '03_curse_of_dimensionality.png')))\n"
        "display(Image(filename=str(FIGURES_DIR / '04_pca_lda_feature_space.png')))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 5. Komparasi Pengklasifikasi Tahap 1 (*Unified* vs *Per-Verse Specialist*) & Diagnosa Tahap 2"
    ))

    cells.append(nbf.v4.new_code_cell(
        "comp_df = pd.read_csv(REPORTS_DIR / 'exp3_classifier_comparison.csv')\n"
        "pv_df = pd.read_csv(REPORTS_DIR / 'exp3_per_verse_metrics.csv')\n"
        "s2_df = pd.read_csv(REPORTS_DIR / 'exp4_stage2_diagnosis.csv')\n\n"
        "print('--- Komparasi Tahap 1 (Unified vs Per-Verse Specialist) ---')\n"
        "display(comp_df[['classifier', 'scheme', 'accuracy', 'balanced_accuracy', 'f1_macro', 'roc_auc']].round(4))\n"
        "print('--- Metrik Tahap 1 per Ayat (Model Per-Verse Terbaik) ---')\n"
        "display(pv_df[['verse_number', 'accuracy', 'precision', 'recall', 'f1_macro', 'roc_auc']].round(4))\n"
        "print('--- Evaluasi Tahap 2: Diagnosa 4 Kategori Kesalahan ---')\n"
        "display(s2_df[['classifier', 'accuracy', 'balanced_accuracy', 'f1_macro']].round(4))\n\n"
        "display(Image(filename=str(FIGURES_DIR / '05_classifier_comparison.png')))\n"
        "display(Image(filename=str(FIGURES_DIR / '06_confusion_matrices.png')))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 6. Uji Inferensi 2-Tahap (*End-to-End* dari File WAV)"
    ))

    cells.append(nbf.v4.new_code_cell(
        "refs = json.loads((REPORTS_DIR / 'reference_samples.json').read_text(encoding='utf-8'))\n"
        "bundle = joblib.load(BEST_MODEL_PATH)\n\n"
        "for v in ['1', '3', '4']:\n"
        "    ok_res = bundle.predict_audio(refs[v]['correct_path'], verse_number=int(v))\n"
        "    err_res = bundle.predict_audio(refs[v]['error_path'], verse_number=int(v))\n"
        "    print(f'Ayat {v} [Sampel Correct] -> Prediksi: {ok_res[\"stage1_label_text\"]} (Conf={ok_res[\"stage1_confidence\"]:.2%})')\n"
        "    print(f'Ayat {v} [Sampel Error]   -> Prediksi: {err_res[\"stage1_label_text\"]} (Conf={err_res[\"stage1_confidence\"]:.2%}) | Diagnosa Tahap 2: {err_res[\"stage2_display_name\"]}')\n"
    ))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12.8",
        },
    }
    return nb


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook()
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook berhasil dibuat di: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
