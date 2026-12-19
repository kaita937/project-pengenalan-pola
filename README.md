# Sistem Pengenalan Pola Deteksi Kesalahan Tajwid Surah Al-Ikhlas

Proyek implementasi mata kuliah **Pengenalan Pola** menggunakan pendekatan **Klasifikasi Audio Hierarkis 2-Tahap** pada dataset [`MuazAhmad7/Surah_Ikhlas-Labeled_Dataset`](https://huggingface.co/datasets/MuazAhmad7/Surah_Ikhlas-Labeled_Dataset) (**1.506 rekaman `.wav`** dari **384 partisipan unik**, Ayat 1–4 Surah Al-Ikhlas).

## Arsitektur 2-Tahap & Kesesuaian Materi Kuliah

1. **Pra-pemrosesan Audio (`src/preprocessing.py`):** Konversi mono, *resampling* `16.000 Hz`, pemotongan jeda hening (*silence trimming* `top_db=25`), normalisasi amplitudo `[-1, 1]`, dan *pre-emphasis filter* (`0.97`).
2. **Ekstraksi Fitur Multi-Domain (`src/feature_extraction.py`):** 377 fitur total (373 fitur audio + 4 indikator ayat):
   * **Global Akustik 1D (268 fitur):** `MFCC (1–20)`, $\Delta$MFCC, $\Delta^2$MFCC, `ZCR`, `RMS`, `Spectral Centroid/Bandwidth/Rolloff/Flatness/Contrast` yang diringkas dengan statistik orde-1 (*Mean, Std, Skewness, Kurtosis, Entropy*).
   * **Lokal / *Region-of-Interest* Tajwid (76 fitur):** Segmentasi temporal *Awal (0–35%)*, *Tengah (35–75%)*, dan *Tail ROI (75–100%)* untuk menangkap ledakan pantulan Qalqalah Kubra huruf Dal (`أَحَدٌ` / `الصَّمَدُ` / `يُولَدْ`) serta Qalqalah Sughra (`يَلِدْ`).
   * **Tekstur Citra Mel-Spectrogram 2D GLCM (29 fitur):** Kuantisasi *Mel-Spectrogram* ke 32 tingkat keabuan dan ekstraksi matriks ketetanggaan *Gray-Level Co-occurrence Matrix* (GLCM) pada spektrogram penuh dan *Tail Patch*.
3. **Reduksi Dimensi & Anti-Leakage (`src/dimensionality.py`, `src/modeling.py`):** Evaluasi berbasis `5-Fold StratifiedGroupKFold(groups=participant_id)` untuk menjamin tidak ada suara pembicara yang sama di himpunan *train* dan *test*, disertai uji seleksi fitur (`SelectKBest`), `PCA`, `Fisher's Linear Discriminant (LDA)`, dan kurva *Curse of Dimensionality*.
4. **Sistem Prediksi Hierarkis 2-Tahap (`HierarchicalTajwidClassifier`):**
   * **Tahap 1 (Verifikasi Tajwid):** Memprediksi **Benar (`Correct`) vs Salah (`Error`)**.
   * **Tahap 2 (Diagnosa Kategori Kesalahan Spesifik):** Jika terdeteksi `Error`, mengklasifikasikan ke dalam 4 pola kesalahan utama (`qalqalah_akhir`, `qalqalah_sughra_ganda`, `harakat_kufuwan`, `makhraj_harakat_lain`) lengkap dengan saran perbaikan artikulasi.

---

## Ringkasan Hasil Eksperimen (`5-Fold StratifiedGroupKFold`)

### Tahap 1: Komparasi Kelompok Fitur (*Ablation Study* — SVM RBF)
| Kelompok Fitur | Jumlah Fitur | Accuracy | F1-Macro | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| 1. Global Akustik 1D | 268 | 0,7935 | 0,7856 | 0,8463 |
| 2. Lokal ROI Tajwid | 76 | 0,7849 | 0,7780 | 0,8596 |
| 3. GLCM Spektrogram 2D | 29 | 0,7397 | 0,7317 | 0,8055 |
| **4. Gabungan Multi-Domain** | **377** | **0,8127** | **0,8066** | **0,8738** |

### Tahap 1 & Tahap 2: Model Pemenang
* **Tahap 1 Terbaik (`Unified SVM RBF`):** Accuracy **81,27%**, Balanced Accuracy **80,32%**, F1-Macro **0,8066**, ROC-AUC **0,8738** *(Ayat 4 mencapai akurasi per-ayat hingga **85,71%** dan ROC-AUC **0,9013**)*.
* **Tahap 2 Terbaik (`Random Forest` — 4 Kategori Kesalahan):** Accuracy **84,72%**, Balanced Accuracy **68,36%**, F1-Macro **0,6550**.

---

## Struktur Proyek

```text
├── app/streamlit_app.py                         # Aplikasi web interaktif Streamlit (4 halaman)
├── data/
│   ├── raw/surah_ikhlas/                        # Dataset HF lokal (1.506 WAV + metadata.csv)
│   └── processed/                               # Tabel fitur hasil ekstraksi (.parquet & .csv)
├── models/best_tajwid_pipeline.joblib           # Bundel model 2-tahap + proyektor PCA 2D
├── notebooks/eksperimen_pengenalan_pola_al_ikhlas.ipynb  # Notebook laporan kuliah tereksekusi
├── reports/                                     # Hasil CSV, JSON metrik, & 6 grafik figures/*.png
├── scripts/                                     # CLI download, build_features, train_and_evaluate, notebook
├── src/                                         # Modul inti pipeline pengenalan pola
└── tests/test_pipeline.py                       # Suite uji otomatis pytest
```

---

## Cara Menjalankan

### 1. Persiapan Lingkungan Virtual
```powershell
py -3.12 -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Unduh Dataset, Ekstrak Fitur & Latih Model
```powershell
.\.venv\Scripts\python.exe scripts/download_dataset.py
.\.venv\Scripts\python.exe scripts/build_features.py
.\.venv\Scripts\python.exe scripts/train_and_evaluate.py
```

### 3. Jalankan Uji Otomatis (`pytest`)
```powershell
.\.venv\Scripts\pytest.exe tests/test_pipeline.py -v
```

### 4. Buka Notebook Eksperimen atau Aplikasi Web Streamlit
```powershell
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```
atau buka [notebooks/eksperimen_pengenalan_pola_al_ikhlas.ipynb](notebooks/eksperimen_pengenalan_pola_al_ikhlas.ipynb) di VS Code / Jupyter.
