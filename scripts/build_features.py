"""Ekstraksi fitur seluruh dataset Surah Al-Ikhlas ke data/processed/."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURES_CSV_PATH, FEATURES_PARQUET_PATH, PROCESSED_DIR, RAW_DATA_DIR
from src.data_loader import load_metadata_df
from src.feature_extraction import extract_all_features


def _process_row(row_dict: dict) -> dict:
    feats = extract_all_features(
        source=row_dict["audio_path"],
        verse_number=int(row_dict["verse_number"]),
    )
    meta_cols = {
        "file_name": row_dict["file_name"],
        "audio_path": row_dict["audio_path"],
        "participant_id": row_dict["participant_id"],
        "verse_number": int(row_dict["verse_number"]),
        "label": int(row_dict["label"]),
        "label_name": row_dict["label_name"],
        "stage2_category": row_dict["stage2_category"],
        "error_type": row_dict["error_type"],
        "error_location": row_dict["error_location"],
        "error_explanation": row_dict["error_explanation"],
        "error_count": int(row_dict["error_count"]),
    }
    return {**meta_cols, **feats}


def main() -> None:
    t0 = time.perf_counter()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df_meta = load_metadata_df(raw_dir=RAW_DATA_DIR, verify_files=True)
    records = df_meta.to_dict(orient="records")
    print(f"Memulai ekstraksi fitur untuk {len(records)} file audio...")

    # Warm-up JIT numba/librosa 1x sebelum parallel untuk mencegah hang di Windows
    first_result = _process_row(records[0])
    rest_results = Parallel(n_jobs=-1, backend="loky", verbose=5)(
        delayed(_process_row)(rec) for rec in records[1:]
    )

    all_rows = [first_result] + rest_results
    df_features = pd.DataFrame(all_rows)

    feature_cols = [
        c for c in df_features.columns
        if c.startswith(("glob_", "roi_", "glcm_", "verse_is_"))
    ]
    nan_count = int(df_features[feature_cols].isna().sum().sum())
    inf_count = int(np.isinf(df_features[feature_cols].to_numpy(dtype=float)).sum())
    if nan_count > 0 or inf_count > 0:
        raise ValueError(f"Ditemukan nilai tidak valid: NaN={nan_count}, Inf={inf_count}")

    df_features.to_parquet(FEATURES_PARQUET_PATH, index=False)
    df_features.to_csv(FEATURES_CSV_PATH, index=False, encoding="utf-8-sig")

    elapsed = time.perf_counter() - t0
    print(f"\nEkstraksi selesai dalam {elapsed:.1f} detik!")
    print(f"Total baris: {len(df_features)}, Total fitur numerik: {len(feature_cols)}")
    print(f"Tersimpan ke:\n  - {FEATURES_PARQUET_PATH}\n  - {FEATURES_CSV_PATH}")


if __name__ == "__main__":
    main()
