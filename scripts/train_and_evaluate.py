"""Menjalankan 4 eksperimen Pengenalan Pola, menghasilkan grafik laporan, dan menyimpan model terbaik."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BEST_MODEL_PATH,
    FEATURES_PARQUET_PATH,
    FIGURES_DIR,
    METRICS_SUMMARY_PATH,
    MODELS_DIR,
    N_CV_FOLDS,
    RANDOM_STATE,
    REFERENCE_SAMPLES_PATH,
    REPORTS_DIR,
    VIZ_PROJECTION_PATH,
)
from src.dimensionality import ReductionMethod
from src.evaluation import (
    plot_classifier_comparison,
    plot_confusion_matrices,
    plot_curse_of_dimensionality,
    plot_feature_ablation,
    plot_pca_lda_feature_space,
    plot_waveform_spectrogram_comparison,
)
from src.modeling import (
    HierarchicalTajwidClassifier,
    build_model_pipeline,
    evaluate_cv_pipeline,
    evaluate_per_verse_specialist_cv,
    get_feature_columns,
)


def main() -> None:
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(FEATURES_PARQUET_PATH)
    y_all = df["label"].to_numpy(dtype=int)
    groups_all = df["participant_id"].to_numpy()
    all_cols = get_feature_columns(df, "all")
    audio_cols = get_feature_columns(df, "audio_only")

    print(f"Dataset dimuat: {len(df)} baris, {len(all_cols)} fitur total ({len(audio_cols)} fitur audio).")

    # ------------------------------------------------------------------
    # Eksperimen 1: Studi Ablasi Kelompok Fitur (SVM RBF Unified CV)
    # ------------------------------------------------------------------
    print("\n[Eksperimen 1] Studi Ablasi Kelompok Fitur...")
    ablation_rows = []
    ablation_specs = [
        ("1. Global Akustik 1D", "global"),
        ("2. Lokal ROI Tajwid", "roi"),
        ("3. GLCM Spektrogram 2D", "glcm"),
        ("4. Gabungan Multi-Domain", "all"),
    ]
    for label_name, grp in ablation_specs:
        cols = get_feature_columns(df, grp)
        res = evaluate_cv_pipeline(
            df[cols].to_numpy(dtype=float),
            y_all,
            groups_all,
            pipeline_factory=lambda: build_model_pipeline("SVM (RBF)", reduction="none"),
            n_splits=N_CV_FOLDS,
            average="binary",
        )
        ablation_rows.append({
            "feature_group": label_name,
            "n_features": len(cols),
            **res["metrics"],
        })
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(REPORTS_DIR / "exp1_feature_ablation.csv", index=False)
    print(ablation_df[["feature_group", "n_features", "accuracy", "f1_macro", "roc_auc"]])

    # ------------------------------------------------------------------
    # Eksperimen 2: Reduksi Dimensi & Curse of Dimensionality
    # ------------------------------------------------------------------
    print("\n[Eksperimen 2] Seleksi Fitur, Reduksi Dimensi & Curse of Dimensionality...")
    X_all = df[all_cols].to_numpy(dtype=float)
    dim_specs: list[tuple[str, ReductionMethod, int | float]] = [
        ("Full Features (Tanpa Reduksi)", "none", len(all_cols)),
        ("SelectKBest ANOVA (k=60)", "select_anova", 60),
        ("SelectKBest ANOVA (k=120)", "select_anova", 120),
        ("SelectKBest Mutual Info (k=80)", "select_mi", 80),
        ("PCA (95% Variansi)", "pca", 0.95),
        ("Fisher LDA (1D)", "lda", 1),
    ]
    dim_rows = []
    for desc, red_method, n_comp in dim_specs:
        res = evaluate_cv_pipeline(
            X_all,
            y_all,
            groups_all,
            pipeline_factory=lambda rm=red_method, nc=n_comp: build_model_pipeline(
                "SVM (RBF)", reduction=rm, n_components=nc
            ),
            n_splits=N_CV_FOLDS,
            average="binary",
        )
        dim_rows.append({"method": desc, "reduction": red_method, "n_param": n_comp, **res["metrics"]})
    dim_df = pd.DataFrame(dim_rows)
    dim_df.to_csv(REPORTS_DIR / "exp2_dimensionality_reduction.csv", index=False)
    print(dim_df[["method", "accuracy", "f1_macro", "roc_auc"]])

    # Kurva Curse of Dimensionality: gunakan SelectKBest ANOVA + kNN(k=7) yang sensitif terhadap dimensi
    d_grid = [5, 10, 20, 40, 60, 100, 150, 220, len(all_cols)]
    curse_rows = []
    for d in d_grid:
        red: ReductionMethod = "select_anova" if d < len(all_cols) else "none"
        res_knn = evaluate_cv_pipeline(
            X_all,
            y_all,
            groups_all,
            pipeline_factory=lambda rm=red, k_val=d: build_model_pipeline("kNN (k=7)", reduction=rm, n_components=k_val),
            n_splits=N_CV_FOLDS,
            average="binary",
        )
        res_svm = evaluate_cv_pipeline(
            X_all,
            y_all,
            groups_all,
            pipeline_factory=lambda rm=red, k_val=d: build_model_pipeline("SVM (RBF)", reduction=rm, n_components=k_val),
            n_splits=N_CV_FOLDS,
            average="binary",
        )
        curse_rows.append({
            "n_features": d,
            "train_error": res_knn["metrics"]["train_error"],
            "cv_error": res_knn["metrics"]["cv_error"],
            "svm_train_error": res_svm["metrics"]["train_error"],
            "svm_cv_error": res_svm["metrics"]["cv_error"],
        })
    curse_df = pd.DataFrame(curse_rows)
    curse_df.to_csv(REPORTS_DIR / "exp2_curse_of_dimensionality.csv", index=False)

    # Pilih metode reduksi terbaik dari dim_df untuk SVM RBF
    best_red_row = dim_df.sort_values("f1_macro", ascending=False).iloc[0]
    best_reduction: ReductionMethod = best_red_row["reduction"]
    best_red_param = best_red_row["n_param"]
    if isinstance(best_red_param, float) and best_red_param > 1.0:
        best_red_param = int(best_red_param)

    # ------------------------------------------------------------------
    # Eksperimen 3: Komparasi 5 Classifier (Unified vs Per-Verse Specialist)
    # ------------------------------------------------------------------
    print("\n[Eksperimen 3] Komparasi 5 Classifier (Unified vs Per-Verse Specialist)...")
    classifiers = ["kNN (k=7)", "SVM (Linear)", "SVM (RBF)", "Random Forest", "MLP (Neural Net)"]
    comp_rows = []
    stage1_candidates: list[dict] = []

    for clf_name in classifiers:
        # Skema A: Unified
        res_u = evaluate_cv_pipeline(
            X_all,
            y_all,
            groups_all,
            pipeline_factory=lambda cn=clf_name: build_model_pipeline(cn, reduction="none"),
            n_splits=N_CV_FOLDS,
            average="binary",
        )
        comp_rows.append({"classifier": clf_name, "scheme": "Unified (1 Model)", **res_u["metrics"]})
        stage1_candidates.append({
            "mode": "unified",
            "classifier": clf_name,
            "reduction": "none",
            "n_param": len(all_cols),
            "metrics": res_u["metrics"],
            "oof_true": y_all,
            "oof_pred": res_u["oof_pred"],
        })

        # Skema B: Per-Verse Specialist
        res_pv = evaluate_per_verse_specialist_cv(
            df,
            feature_cols=audio_cols,
            classifier_name=clf_name,
            reduction="none",
        )
        comp_rows.append({"classifier": clf_name, "scheme": "Per-Verse Specialist (4 Model)", **res_pv["metrics"]})
        stage1_candidates.append({
            "mode": "per_verse",
            "classifier": clf_name,
            "reduction": "none",
            "n_param": len(audio_cols),
            "metrics": res_pv["metrics"],
            "per_verse_metrics": res_pv["per_verse_metrics"],
            "oof_true": res_pv["oof_true"],
            "oof_pred": res_pv["oof_pred"],
        })

    # Tambah kandidat terbaik dengan reduksi dimensi jika berbeda dari 'none'
    if best_reduction != "none":
        res_pv_red = evaluate_per_verse_specialist_cv(
            df,
            feature_cols=audio_cols,
            classifier_name="SVM (RBF)",
            reduction=best_reduction,
            n_components=best_red_param,
        )
        stage1_candidates.append({
            "mode": "per_verse",
            "classifier": "SVM (RBF)",
            "reduction": best_reduction,
            "n_param": best_red_param,
            "metrics": res_pv_red["metrics"],
            "per_verse_metrics": res_pv_red["per_verse_metrics"],
            "oof_true": res_pv_red["oof_true"],
            "oof_pred": res_pv_red["oof_pred"],
        })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(REPORTS_DIR / "exp3_classifier_comparison.csv", index=False)
    print(comp_df[["classifier", "scheme", "accuracy", "f1_macro", "roc_auc"]])

    best_s1 = max(stage1_candidates, key=lambda c: c["metrics"]["f1_macro"])
    print(
        f"\nPemenang Tahap 1: mode={best_s1['mode']}, clf={best_s1['classifier']}, "
        f"reduction={best_s1['reduction']} -> F1-Macro={best_s1['metrics']['f1_macro']:.4f}, "
        f"Accuracy={best_s1['metrics']['accuracy']:.4f}"
    )

    # Simpan metrik per-ayat untuk skema per-verse terbaik
    pv_best = max(
        [c for c in stage1_candidates if c["mode"] == "per_verse"],
        key=lambda c: c["metrics"]["f1_macro"],
    )
    pv_rows = [
        {"verse_number": v, **m}
        for v, m in sorted(pv_best["per_verse_metrics"].items())
    ]
    pv_df = pd.DataFrame(pv_rows)
    pv_df.to_csv(REPORTS_DIR / "exp3_per_verse_metrics.csv", index=False)

    # ------------------------------------------------------------------
    # Eksperimen 4: Diagnosa Kategori Kesalahan Spesifik (Tahap 2 - 4 Kelas)
    # ------------------------------------------------------------------
    print("\n[Eksperimen 4] Diagnosa Kategori Kesalahan Spesifik (Tahap 2)...")
    err_df = df[df["label"] == 0].reset_index(drop=True)
    X_err = err_df[all_cols].to_numpy(dtype=float)
    y_err = err_df["stage2_category"].to_numpy(dtype=str)
    g_err = err_df["participant_id"].to_numpy()
    stage2_labels = sorted(list(np.unique(y_err)))

    s2_rows = []
    s2_candidates = []
    for clf_name in classifiers:
        res_s2 = evaluate_cv_pipeline(
            X_err,
            y_err,
            g_err,
            pipeline_factory=lambda cn=clf_name: build_model_pipeline(cn, reduction="none"),
            n_splits=N_CV_FOLDS,
            average="macro",
        )
        s2_rows.append({"classifier": clf_name, **res_s2["metrics"]})
        s2_candidates.append({
            "classifier": clf_name,
            "metrics": res_s2["metrics"],
            "oof_pred": res_s2["oof_pred"],
        })

    s2_df = pd.DataFrame(s2_rows)
    s2_df.to_csv(REPORTS_DIR / "exp4_stage2_diagnosis.csv", index=False)
    print(s2_df[["classifier", "accuracy", "balanced_accuracy", "f1_macro"]])

    best_s2 = max(s2_candidates, key=lambda c: c["metrics"]["f1_macro"])
    print(
        f"Pemenang Tahap 2: clf={best_s2['classifier']} -> Accuracy={best_s2['metrics']['accuracy']:.4f}, "
        f"F1-Macro={best_s2['metrics']['f1_macro']:.4f}"
    )

    # ------------------------------------------------------------------
    # Latih Bundel Akhir & Ekspor Proyeksi PCA/LDA + Feature Importance
    # ------------------------------------------------------------------
    final_bundle = HierarchicalTajwidClassifier.fit_from_dataframe(
        df,
        stage1_mode=best_s1["mode"],
        stage1_classifier_name=best_s1["classifier"],
        stage1_reduction=best_s1["reduction"],
        stage1_n_components=best_s1["n_param"],
        stage2_classifier_name=best_s2["classifier"],
        stage2_reduction="none",
    )
    joblib.dump(final_bundle, BEST_MODEL_PATH, compress=3)
    print(f"\nBundel model terbaik disimpan ke: {BEST_MODEL_PATH}")

    # Hitung proyeksi PCA 2D & Fisher LDA untuk visualisasi
    X_audio = df[audio_cols].to_numpy(dtype=float)
    pca_coords = final_bundle.pca_viz_pipeline.transform(X_audio)

    lda1_pipe = Pipeline([
        ("vt", VarianceThreshold(1e-10)),
        ("sc", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis(n_components=1)),
    ])
    lda_s1_1d = lda1_pipe.fit_transform(X_all, y_all)

    lda2_pipe = Pipeline([
        ("vt", VarianceThreshold(1e-10)),
        ("sc", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis(n_components=2)),
    ])
    lda_s2_2d = lda2_pipe.fit_transform(X_err, y_err)

    viz_df = df[["file_name", "participant_id", "verse_number", "label", "label_name", "stage2_category"]].copy()
    viz_df["pca_1"] = pca_coords[:, 0]
    viz_df["pca_2"] = pca_coords[:, 1]
    viz_df["lda_stage1"] = lda_s1_1d[:, 0]
    viz_df.to_csv(VIZ_PROJECTION_PATH, index=False)

    # Top Discriminative Features via Random Forest Importance
    rf_imp = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
    rf_imp.fit(X_audio, y_all)
    imp_df = pd.DataFrame({
        "feature": audio_cols,
        "importance": rf_imp.feature_importances_,
    }).sort_values("importance", ascending=False)
    imp_df.to_csv(REPORTS_DIR / "top_features.csv", index=False)

    # Pilih sampel referensi bersih (Correct & Error) per ayat untuk UI & plotting
    ref_samples: dict[str, dict[str, str]] = {}
    for v in (1, 2, 3, 4):
        sub_ok = df[(df["verse_number"] == v) & (df["label"] == 1)]
        sub_err = df[(df["verse_number"] == v) & (df["label"] == 0)]
        ok_row = sub_ok.iloc[0]
        # Utamakan error Qalqalah jika ada pada ayat tsb
        err_q = sub_err[sub_err["stage2_category"].isin(["qalqalah_akhir", "qalqalah_sughra_ganda", "harakat_kufuwan"])]
        err_row = err_q.iloc[0] if len(err_q) > 0 else sub_err.iloc[0]
        ref_samples[str(v)] = {
            "correct_file": str(ok_row["file_name"]),
            "correct_path": str(ok_row["audio_path"]),
            "error_file": str(err_row["file_name"]),
            "error_path": str(err_row["audio_path"]),
            "error_category": str(err_row["stage2_category"]),
            "error_explanation": str(err_row["error_explanation"]),
        }
    REFERENCE_SAMPLES_PATH.write_text(json.dumps(ref_samples, indent=2, ensure_ascii=False), encoding="utf-8")

    # Hasilkan 6 grafik publikasi
    plot_waveform_spectrogram_comparison(
        ref_samples["1"]["correct_path"],
        ref_samples["1"]["error_path"],
        FIGURES_DIR / "01_waveform_spectrogram_comparison.png",
        verse_label="Ayat 1 (قُلْ هُوَ اللَّهُ أَحَدٌ)",
    )
    plot_feature_ablation(ablation_df, FIGURES_DIR / "02_feature_ablation.png")
    plot_curse_of_dimensionality(curse_df, FIGURES_DIR / "03_curse_of_dimensionality.png")
    plot_pca_lda_feature_space(
        viz_df, lda_s1_1d, y_all, lda_s2_2d, y_err, FIGURES_DIR / "04_pca_lda_feature_space.png"
    )
    plot_classifier_comparison(comp_df, FIGURES_DIR / "05_classifier_comparison.png")
    plot_confusion_matrices(
        best_s1["oof_true"],
        best_s1["oof_pred"],
        y_err,
        best_s2["oof_pred"],
        stage2_labels,
        FIGURES_DIR / "06_confusion_matrices.png",
    )

    summary = {
        "dataset": {
            "total_samples": int(len(df)),
            "unique_participants": int(df["participant_id"].nunique()),
            "n_total_features": int(len(all_cols)),
            "n_audio_features": int(len(audio_cols)),
            "label_counts": df["label_name"].value_counts().to_dict(),
            "stage2_counts": df[df["label"] == 0]["stage2_category"].value_counts().to_dict(),
        },
        "stage1_best": {
            "mode": best_s1["mode"],
            "classifier": best_s1["classifier"],
            "reduction": best_s1["reduction"],
            "metrics": best_s1["metrics"],
            "per_verse_metrics": {str(k): v for k, v in pv_best["per_verse_metrics"].items()},
        },
        "stage2_best": {
            "classifier": best_s2["classifier"],
            "metrics": best_s2["metrics"],
            "classes": stage2_labels,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    METRICS_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSeluruh eksperimen selesai dalam {summary['elapsed_sec']} detik! Ringkasan tersimpan di {METRICS_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
