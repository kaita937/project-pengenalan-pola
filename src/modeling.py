"""Modul pemodelan hierarkis 2-tahap dan fungsi evaluasi StratifiedGroupKFold."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import StratifiedGroupKFold

from src.config import N_CV_FOLDS, RANDOM_STATE, STAGE1_LABELS, STAGE2_ERROR_CATEGORIES, SURAH_IKHLAS_VERSES
from src.dimensionality import ReductionMethod, build_preprocessing_steps
from src.evaluation import compute_classification_metrics
from src.feature_extraction import extract_all_features
from src.preprocessing import AudioSource, load_and_preprocess_audio


def get_feature_columns(df: pd.DataFrame, group: str = "all") -> list[str]:
    """Mengambil daftar kolom fitur sesuai kelompok ablasi."""
    if group == "global":
        prefixes = ("glob_",)
    elif group == "roi":
        prefixes = ("roi_",)
    elif group == "glcm":
        prefixes = ("glcm_",)
    elif group == "audio_only":
        prefixes = ("glob_", "roi_", "glcm_")
    elif group == "all":
        prefixes = ("glob_", "roi_", "glcm_", "verse_is_")
    else:
        raise ValueError(f"Kelompok fitur tidak dikenal: {group}")
    return [c for c in df.columns if c.startswith(prefixes)]


def build_classifier(name: str, random_state: int = RANDOM_STATE):
    """Membuat instance classifier dari materi kuliah (kNN, SVM, RF, MLP)."""
    if name == "kNN (k=7)":
        return KNeighborsClassifier(n_neighbors=7, weights="distance", metric="euclidean")
    if name == "SVM (Linear)":
        return SVC(kernel="linear", C=1.0, probability=True, class_weight="balanced", random_state=random_state)
    if name == "SVM (RBF)":
        return SVC(kernel="rbf", C=2.0, gamma="scale", probability=True, class_weight="balanced", random_state=random_state)
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=random_state
        )
    if name == "MLP (Neural Net)":
        return MLPClassifier(
            hidden_layer_sizes=(128, 64), alpha=1e-2, max_iter=500, early_stopping=True,
            n_iter_no_change=20, random_state=random_state
        )
    raise ValueError(f"Nama classifier tidak dikenal: {name}")


def build_model_pipeline(
    classifier_name: str,
    reduction: ReductionMethod = "none",
    n_components: int | float = 60,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Membangun sklearn Pipeline lengkap (VarianceThreshold -> Scaler -> Reduksi -> Classifier)."""
    steps = build_preprocessing_steps(reduction=reduction, n_components=n_components, random_state=random_state)
    steps.append(("clf", build_classifier(classifier_name, random_state=random_state)))
    return Pipeline(steps)


def evaluate_cv_pipeline(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    pipeline_factory: Callable[[], Pipeline],
    n_splits: int = N_CV_FOLDS,
    average: str = "binary",
) -> dict[str, Any]:
    """Menjalankan StratifiedGroupKFold CV dan mengembalikan metrik serta prediksi out-of-fold."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    n_samples = len(y)
    oof_pred = np.empty(n_samples, dtype=y.dtype)
    oof_prob = None
    train_errors: list[float] = []
    classes = np.unique(y)

    for fold_idx, (tr_idx, te_idx) in enumerate(sgkf.split(X, y, groups)):
        assert set(groups[tr_idx]).isdisjoint(set(groups[te_idx])), "Speaker leakage terdeteksi!"
        pipe = pipeline_factory()
        pipe.fit(X[tr_idx], y[tr_idx])

        tr_pred = pipe.predict(X[tr_idx])
        train_errors.append(1.0 - float(np.mean(tr_pred == y[tr_idx])))

        te_pred = pipe.predict(X[te_idx])
        oof_pred[te_idx] = te_pred

        if hasattr(pipe, "predict_proba"):
            prob = pipe.predict_proba(X[te_idx])
            if oof_prob is None:
                oof_prob = np.zeros((n_samples, len(classes)), dtype=float)
            # Align columns by pipe.classes_
            pipe_classes = list(pipe.classes_)
            for col_i, cls_val in enumerate(classes):
                if cls_val in pipe_classes:
                    oof_prob[te_idx, col_i] = prob[:, pipe_classes.index(cls_val)]

    metrics = compute_classification_metrics(y, oof_pred, y_prob=oof_prob, average=average)
    metrics["train_error"] = float(np.mean(train_errors))
    metrics["cv_error"] = 1.0 - metrics["accuracy"]
    return {
        "metrics": metrics,
        "oof_pred": oof_pred,
        "oof_prob": oof_prob,
        "classes": classes,
    }


def evaluate_per_verse_specialist_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    classifier_name: str,
    reduction: ReductionMethod = "none",
    n_components: int | float = 60,
) -> dict[str, Any]:
    """Melatih & mengevaluasi 4 model spesialis per ayat secara terpisah via StratifiedGroupKFold."""
    all_y_true: list[np.ndarray] = []
    all_y_pred: list[np.ndarray] = []
    all_y_prob: list[np.ndarray] = []
    per_verse_metrics: dict[int, dict[str, float]] = {}

    # Gunakan hanya fitur audio (tanpa verse_is_*) untuk spesialis per ayat
    audio_cols = [c for c in feature_cols if not c.startswith("verse_is_")]

    for verse in (1, 2, 3, 4):
        sub = df[df["verse_number"] == verse].reset_index(drop=True)
        X_v = sub[audio_cols].to_numpy(dtype=float)
        y_v = sub["label"].to_numpy(dtype=int)
        g_v = sub["participant_id"].to_numpy()

        res = evaluate_cv_pipeline(
            X_v,
            y_v,
            g_v,
            pipeline_factory=lambda: build_model_pipeline(classifier_name, reduction=reduction, n_components=n_components),
            n_splits=N_CV_FOLDS,
            average="binary",
        )
        per_verse_metrics[verse] = res["metrics"]
        all_y_true.append(y_v)
        all_y_pred.append(res["oof_pred"])
        if res["oof_prob"] is not None:
            all_y_prob.append(res["oof_prob"])

    y_true_cat = np.concatenate(all_y_true)
    y_pred_cat = np.concatenate(all_y_pred)
    y_prob_cat = np.concatenate(all_y_prob) if all_y_prob else None
    overall = compute_classification_metrics(y_true_cat, y_pred_cat, y_prob=y_prob_cat, average="binary")
    return {
        "metrics": overall,
        "per_verse_metrics": per_verse_metrics,
        "oof_true": y_true_cat,
        "oof_pred": y_pred_cat,
        "oof_prob": y_prob_cat,
    }


class HierarchicalTajwidClassifier:
    """Sistem inferensi hierarkis 2-Tahap: Tahap 1 (Benar/Salah) + Tahap 2 (Diagnosa Error)."""

    def __init__(
        self,
        stage1_mode: str,
        stage1_classifier_name: str,
        stage1_reduction: ReductionMethod,
        stage1_models: dict[int | str, Pipeline],
        stage1_feature_cols: list[str],
        stage2_classifier_name: str,
        stage2_model: Pipeline,
        stage2_feature_cols: list[str],
        pca_viz_pipeline: Pipeline,
        viz_feature_cols: list[str],
    ) -> None:
        self.stage1_mode = stage1_mode
        self.stage1_classifier_name = stage1_classifier_name
        self.stage1_reduction = stage1_reduction
        self.stage1_models = stage1_models
        self.stage1_feature_cols = stage1_feature_cols
        self.stage2_classifier_name = stage2_classifier_name
        self.stage2_model = stage2_model
        self.stage2_feature_cols = stage2_feature_cols
        self.pca_viz_pipeline = pca_viz_pipeline
        self.viz_feature_cols = viz_feature_cols

    @classmethod
    def fit_from_dataframe(
        cls,
        df: pd.DataFrame,
        stage1_mode: str = "per_verse",
        stage1_classifier_name: str = "SVM (RBF)",
        stage1_reduction: ReductionMethod = "none",
        stage1_n_components: int | float = 60,
        stage2_classifier_name: str = "Random Forest",
        stage2_reduction: ReductionMethod = "none",
        stage2_n_components: int | float = 60,
    ) -> "HierarchicalTajwidClassifier":
        """Melatih seluruh bundel Tahap 1, Tahap 2, dan proyektor visualisasi 2D PCA."""
        all_cols = get_feature_columns(df, "all")
        audio_cols = get_feature_columns(df, "audio_only")

        stage1_models: dict[int | str, Pipeline] = {}
        if stage1_mode == "per_verse":
            stage1_cols = audio_cols
            for verse in (1, 2, 3, 4):
                sub = df[df["verse_number"] == verse]
                pipe = build_model_pipeline(stage1_classifier_name, reduction=stage1_reduction, n_components=stage1_n_components)
                pipe.fit(sub[stage1_cols].to_numpy(dtype=float), sub["label"].to_numpy(dtype=int))
                stage1_models[verse] = pipe
        else:
            stage1_cols = all_cols
            pipe = build_model_pipeline(stage1_classifier_name, reduction=stage1_reduction, n_components=stage1_n_components)
            pipe.fit(df[stage1_cols].to_numpy(dtype=float), df["label"].to_numpy(dtype=int))
            stage1_models["unified"] = pipe

        # Tahap 2 dilatih pada seluruh sampel error
        err_df = df[df["label"] == 0].copy()
        stage2_cols = all_cols
        stage2_pipe = build_model_pipeline(stage2_classifier_name, reduction=stage2_reduction, n_components=stage2_n_components)
        stage2_pipe.fit(err_df[stage2_cols].to_numpy(dtype=float), err_df["stage2_category"].to_numpy(dtype=str))

        # Proyektor 2D PCA untuk visualisasi posisi rekaman baru
        pca_viz = Pipeline([
            ("var_thresh", VarianceThreshold(threshold=1e-10)),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=2, random_state=RANDOM_STATE)),
        ])
        pca_viz.fit(df[audio_cols].to_numpy(dtype=float))

        return cls(
            stage1_mode=stage1_mode,
            stage1_classifier_name=stage1_classifier_name,
            stage1_reduction=stage1_reduction,
            stage1_models=stage1_models,
            stage1_feature_cols=stage1_cols,
            stage2_classifier_name=stage2_classifier_name,
            stage2_model=stage2_pipe,
            stage2_feature_cols=stage2_cols,
            pca_viz_pipeline=pca_viz,
            viz_feature_cols=audio_cols,
        )

    def predict_from_features(self, feat_dict: dict[str, float], verse_number: int) -> dict[str, Any]:
        """Menjalankan inferensi 2-tahap dari dictionary fitur yang sudah diekstrak."""
        verse = int(verse_number)
        row_s1 = np.array([[float(feat_dict.get(c, 0.0)) for c in self.stage1_feature_cols]], dtype=float)
        model_s1 = self.stage1_models[verse] if self.stage1_mode == "per_verse" else self.stage1_models["unified"]

        s1_pred = int(model_s1.predict(row_s1)[0])
        if hasattr(model_s1, "predict_proba"):
            s1_probs_arr = model_s1.predict_proba(row_s1)[0]
            classes_s1 = list(model_s1.classes_)
            prob_error = float(s1_probs_arr[classes_s1.index(0)])
            prob_correct = float(s1_probs_arr[classes_s1.index(1)])
        else:
            prob_correct = 1.0 if s1_pred == 1 else 0.0
            prob_error = 1.0 - prob_correct

        confidence = prob_correct if s1_pred == 1 else prob_error

        # Selalu hitung probabilitas diagnostik Tahap 2 (ditampilkan penuh bila Error)
        row_s2 = np.array([[float(feat_dict.get(c, 0.0)) for c in self.stage2_feature_cols]], dtype=float)
        s2_pred = str(self.stage2_model.predict(row_s2)[0])
        if hasattr(self.stage2_model, "predict_proba"):
            s2_probs_arr = self.stage2_model.predict_proba(row_s2)[0]
            s2_probs = {
                str(cls_name): float(p)
                for cls_name, p in zip(self.stage2_model.classes_, s2_probs_arr)
            }
        else:
            s2_probs = {s2_pred: 1.0}

        # Proyeksi 2D PCA untuk plotting
        row_viz = np.array([[float(feat_dict.get(c, 0.0)) for c in self.viz_feature_cols]], dtype=float)
        pca_coords = self.pca_viz_pipeline.transform(row_viz)[0]

        cat_info = STAGE2_ERROR_CATEGORIES.get(s2_pred, {})
        verse_info = SURAH_IKHLAS_VERSES.get(verse, {})

        return {
            "verse_number": verse,
            "verse_arabic": verse_info.get("arabic", ""),
            "stage1_label": s1_pred,
            "stage1_label_text": STAGE1_LABELS[s1_pred],
            "stage1_confidence": float(confidence),
            "stage1_probabilities": {"error": prob_error, "correct": prob_correct},
            "stage2_category": s2_pred if s1_pred == 0 else "correct",
            "stage2_potential_category": s2_pred,
            "stage2_display_name": cat_info.get("display_name", "-") if s1_pred == 0 else "Bacaan Sesuai Tajwid",
            "stage2_description": cat_info.get("description", "") if s1_pred == 0 else "Pola sinyal sesuai bacaan benar.",
            "stage2_advice": cat_info.get("advice", "Pertahankan ketepatan makhraj dan Qalqalah Anda.") if s1_pred == 0 else "Pertahankan ketepatan makhraj dan Qalqalah Anda.",
            "stage2_probabilities": s2_probs,
            "pca_2d": (float(pca_coords[0]), float(pca_coords[1])),
        }

    def predict_audio(self, source: AudioSource, verse_number: int) -> dict[str, Any]:
        """Menjalankan pipeline lengkap: Preprocessing -> Ekstraksi Fitur -> Prediksi 2-Tahap."""
        prep = load_and_preprocess_audio(source)
        feats = extract_all_features(source, verse_number=verse_number, preprocessed=prep)
        result = self.predict_from_features(feats, verse_number=verse_number)
        result["preprocessed"] = prep
        result["features"] = feats
        return result
