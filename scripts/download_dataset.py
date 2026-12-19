"""CLI untuk mengunduh dan memverifikasi dataset Surah Al-Ikhlas ke data/raw/surah_ikhlas/."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_DATA_DIR
from src.data_loader import download_surah_ikhlas_dataset, load_metadata_df


def main() -> None:
    print(f"Mengunduh dataset ke: {RAW_DATA_DIR}")
    download_surah_ikhlas_dataset(local_dir=RAW_DATA_DIR)
    df = load_metadata_df(raw_dir=RAW_DATA_DIR, verify_files=True)
    print(f"Berhasil memverifikasi {len(df)} file audio dari {df['participant_id'].nunique()} partisipan unik.")
    print("\nDistribusi label per ayat:")
    print(df.groupby(["verse_number", "label_name"]).size().unstack(fill_value=0))
    print("\nDistribusi kategori Tahap 2:")
    print(df["stage2_category"].value_counts())


if __name__ == "__main__":
    main()
