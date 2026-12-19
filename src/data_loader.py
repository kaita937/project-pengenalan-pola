"""Akuisisi dataset Surah Al-Ikhlas dari Hugging Face dan pemuatan metadata."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import HF_DATASET_REPO, RAW_DATA_DIR

_PARTICIPANT_RE = re.compile(r"ID(\d+)V(\d+)([TF])", re.IGNORECASE)


def download_surah_ikhlas_dataset(
    local_dir: Path | str = RAW_DATA_DIR,
    repo_id: str = HF_DATASET_REPO,
    max_workers: int = 8,
) -> Path:
    """Mengunduh seluruh dataset Surah Al-Ikhlas ke folder lokal proyek."""
    from huggingface_hub import snapshot_download

    target_dir = Path(local_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target_dir),
        max_workers=max_workers,
    )
    return target_dir


def extract_participant_id(file_name: str) -> str:
    """Mengekstrak ID partisipan dari pola nama file ID{participant}V{verse}{T/F}.wav."""
    match = _PARTICIPANT_RE.search(str(file_name))
    if match:
        return f"ID{match.group(1)}"
    return Path(str(file_name)).stem


def map_stage2_error_category(
    label: int,
    verse_number: int,
    error_explanation: Optional[str],
    error_location: Optional[str],
) -> str:
    """Memetakan teks penjelasan error Arab ke 4 kategori diagnosa Tahap 2."""
    if int(label) == 1:
        return "correct"

    exp = str(error_explanation or "").strip()
    loc = str(error_location or "").strip()

    # 1. Kesalahan Dhammah huruf Fa pada 'كُفُوًا' (+/- tanwin / Qalqalah)
    if "الضمة لحرف الفاء" in exp or (
        "كُفُوًا" in loc and ("الضمة" in exp or "التنوين" in exp)
    ):
        return "harakat_kufuwan"

    # 2. Kesalahan Qalqalah Sughra ('يَلِدْ') atau Qalqalah ganda pada Ayat 3
    if exp.count("قلقلة حرف الدال") >= 2 or "يَلِدْ" in exp:
        return "qalqalah_sughra_ganda"

    # 3. Kesalahan Qalqalah Kubra Dal di akhir ayat
    if exp == "خطأ في قلقلة حرف الدال":
        return "qalqalah_akhir"

    # 4. Kesalahan makhraj, sukun, atau harakat lainnya
    return "makhraj_harakat_lain"


def load_metadata_df(
    raw_dir: Path | str = RAW_DATA_DIR,
    verify_files: bool = True,
) -> pd.DataFrame:
    """Memuat metadata.csv dan melengkapinya dengan participant_id, path, dan kategori Tahap 2."""
    base_dir = Path(raw_dir)
    meta_path = base_dir / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"metadata.csv tidak ditemukan di {meta_path}. Jalankan download_dataset.py terlebih dahulu."
        )

    df = pd.read_csv(meta_path, encoding="utf-8-sig")
    df["label"] = df["label"].astype(int)
    df["verse_number"] = df["verse_number"].astype(int)
    df["error_type"] = df["error_type"].fillna("").astype(str)
    df["error_location"] = df["error_location"].fillna("").astype(str)
    df["error_explanation"] = df["error_explanation"].fillna("").astype(str)
    df["participant_id"] = df["file_name"].apply(extract_participant_id)
    df["audio_path"] = df["file_name"].apply(lambda x: str((base_dir / str(x)).resolve()))
    df["stage2_category"] = df.apply(
        lambda r: map_stage2_error_category(
            r["label"], r["verse_number"], r["error_explanation"], r["error_location"]
        ),
        axis=1,
    )

    if verify_files:
        exists_mask = df["audio_path"].apply(lambda p: Path(p).is_file())
        missing = int((~exists_mask).sum())
        if missing > 0:
            raise FileNotFoundError(
                f"Ditemukan {missing} file audio yang hilang di {base_dir}."
            )

    return df
