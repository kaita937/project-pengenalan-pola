"""Konfigurasi pusat proyek Pengenalan Pola Tajwid Surah Al-Ikhlas."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "surah_ikhlas"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

HF_DATASET_REPO = "MuazAhmad7/Surah_Ikhlas-Labeled_Dataset"
FEATURES_PARQUET_PATH = PROCESSED_DIR / "features_surah_ikhlas.parquet"
FEATURES_CSV_PATH = PROCESSED_DIR / "features_surah_ikhlas.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_tajwid_pipeline.joblib"
METRICS_SUMMARY_PATH = REPORTS_DIR / "metrics_summary.json"
VIZ_PROJECTION_PATH = REPORTS_DIR / "viz_projection_points.csv"
REFERENCE_SAMPLES_PATH = REPORTS_DIR / "reference_samples.json"

# Parameter sinyal audio & ekstraksi fitur
SAMPLE_RATE = 16000
N_MFCC = 20
N_FFT = 512
HOP_LENGTH = 160
N_MELS = 64
TOP_DB_TRIM = 25
PREEMPHASIS_COEF = 0.97
GLCM_LEVELS = 32
RANDOM_STATE = 42
N_CV_FOLDS = 5

# Zona ROI temporal (proporsi durasi sinyal aktif)
ROI_ZONES = {
    "start": (0.0, 0.35),
    "mid": (0.35, 0.75),
    "tail": (0.75, 1.0),
    "extreme_tail": (0.85, 1.0),
}

# Informasi edukatif Surah Al-Ikhlas (Ayat 1-4)
SURAH_IKHLAS_VERSES = {
    1: {
        "arabic": "قُلْ هُوَ اللَّهُ أَحَدٌ",
        "transliteration": "Qul huwallāhu aḥad",
        "translation": "Katakanlah (Muhammad), 'Dialah Allah, Yang Maha Esa.'",
        "focus_words": ["قُلْ", "اللَّهُ", "أَحَدٌ"],
        "tajwid_focus": (
            "Qalqalah Kubra pada huruf Dal di akhir kata أَحَدٌ (waqaf dengan pantulan jelas), "
            "serta ketepatan makhraj huruf Qaf (ق), Ha (ه), dan Lam Tafkhim pada lafaz Jalalah."
        ),
    },
    2: {
        "arabic": "اللَّهُ الصَّمَدُ",
        "transliteration": "Allāhuṣ-ṣamad",
        "translation": "Allah tempat meminta segala sesuatu.",
        "focus_words": ["اللَّهُ", "الصَّمَدُ"],
        "tajwid_focus": (
            "Alif Lam Syamsiyah pada الصَّمَدُ, penebalan huruf Shad (ص), serta Qalqalah Kubra "
            "pada huruf Dal di ujung ayat الصَّمَدُ agar memantul tegas."
        ),
    },
    3: {
        "arabic": "لَمْ يَلِدْ وَلَمْ يُولَدْ",
        "transliteration": "Lam yalid wa lam yūlad",
        "translation": "(Allah) tidak beranak dan tidak pula diperanakkan.",
        "focus_words": ["لَمْ", "يَلِدْ", "وَلَمْ", "يُولَدْ"],
        "tajwid_focus": (
            "Qalqalah Sughra pada huruf Dal sukun di tengah ayat (يَلِدْ), Qalqalah Kubra pada Dal di "
            "akhir ayat (يُولَدْ), serta kejelasan Izhar Syafawi Mim Sukun (لَمْ / وَلَمْ) tanpa dengung berlebih."
        ),
    },
    4: {
        "arabic": "وَلَمْ يَكُن لَّهُ كُفُوًا أَحَدٌ",
        "transliteration": "Wa lam yakul lahū kufuwan aḥad",
        "translation": "Dan tidak ada sesuatu yang setara dengan Dia.",
        "focus_words": ["وَلَمْ", "يَكُن لَّهُ", "كُفُوًا", "أَحَدٌ"],
        "tajwid_focus": (
            "Idgham Bilaghunnah (يَكُن لَّهُ), harakat Dhammah pada huruf Fa kata كُفُوًا (jangan dibaca sukun 'kufwan'), "
            "Mad Shilah Qashirah (لَهُ), Izhar Halqi pada tanwin كُفُوًا أَحَدٌ, dan Qalqalah Kubra Dal di akhir ayat."
        ),
    },
}

# Taksonomi kategori kesalahan Tahap 2 (diagnosa spesifik)
STAGE2_ERROR_CATEGORIES = {
    "qalqalah_akhir": {
        "display_name": "Kesalahan Qalqalah Kubra Huruf Dal (Akhir Ayat)",
        "short_name": "Qalqalah Akhir",
        "description": (
            "Pantulan huruf Dal (د) saat waqaf di ujung ayat (أَحَدٌ / الصَّمَدُ / يُولَدْ) kurang terdengar "
            "atau terhenti tanpa pelepasan suara memantul."
        ),
        "advice": (
            "Tahan sejenak makhraj Dal di ujung lidah menyentuh pangkal gigi seri atas, lalu lepaskan dengan "
            "pantulan suara (Qalqalah Kubra) yang tegas namun tidak berubah menjadi harakat fathah."
        ),
    },
    "qalqalah_sughra_ganda": {
        "display_name": "Kesalahan Qalqalah Sughra (Yalid) / Qalqalah Ganda",
        "short_name": "Qalqalah Tengah/Ganda",
        "description": (
            "Terjadi kelemahan atau hilangnya pantulan pada Qalqalah Sughra di tengah ayat (يَلِدْ) "
            "atau kombinasi pantulan ganda pada Ayat 3 (يَلِدْ dan يُولَدْ)."
        ),
        "advice": (
            "Pastikan huruf Dal sukun pada يَلِدْ memantul ringan lalu langsung bersambung ke وَلَمْ, dan "
            "akhiri يُولَدْ dengan pantulan Qalqalah Kubra yang jelas."
        ),
    },
    "harakat_kufuwan": {
        "display_name": "Kesalahan Harakat Dhammah 'Kufuwan' / Tanwin",
        "short_name": "Harakat Kufuwan",
        "description": (
            "Pelafalan harakat Dhammah pada huruf Fa dalam kata كُفُوًا sering tertukar menjadi sukun ('kufwan') "
            "atau tanwin fathatain tidak jelas saat bertemu hamzah (أَحَدٌ), sering disertai kesalahan Qalqalah akhir."
        ),
        "advice": (
            "Moncongkan bibir dengan jelas untuk membaca 'ku-fu-wan' (huruf Fa berharakat Dhammah, bukan sukun), "
            "lanjutkan dengan tanwin jelas (Izhar) dan akhiri أَحَدٌ dengan Qalqalah Dal."
        ),
    },
    "makhraj_harakat_lain": {
        "display_name": "Kesalahan Makhraj Huruf / Sukun / Harakat Lainnya",
        "short_name": "Makhraj & Harakat Lain",
        "description": (
            "Kesalahan berada pada ketepatan makhraj huruf (seperti ه, ل, ق), penahanan sukun Mim (لَمْ), "
            "atau harakat vokal selain pola Qalqalah dan Dhammah Kufuwan."
        ),
        "advice": (
            "Perjelas pengucapan tiap huruf sesuai makhrajnya, baca huruf Mim sukun pada لَمْ/وَلَمْ secara singkat "
            "tanpa memantul, dan jaga kesempurnaan harakat Fathah, Kasrah, serta Dhammah."
        ),
    },
}

STAGE1_LABELS = {
    1: "Benar (Sesuai Tajwid)",
    0: "Salah (Terdeteksi Kesalahan Tajwid)",
}
