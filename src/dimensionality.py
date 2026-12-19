"""Modul seleksi fitur dan reduksi dimensi (SelectKBest, PCA, Fisher LDA)."""

from __future__ import annotations

from typing import Literal, Union

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, mutual_info_classif
from sklearn.preprocessing import StandardScaler

ReductionMethod = Literal["none", "select_anova", "select_mi", "pca", "pca_k", "lda"]


class SafeSelectKBest(BaseEstimator, TransformerMixin):
    """SelectKBest yang otomatis membatasi k <= jumlah fitur tersedia."""

    def __init__(self, score_func=f_classif, k: int = 60) -> None:
        self.score_func = score_func
        self.k = k

    def fit(self, X: np.ndarray, y: np.ndarray):
        n_features = X.shape[1]
        eff_k = min(int(self.k), n_features)
        self.selector_ = SelectKBest(score_func=self.score_func, k=eff_k)
        self.selector_.fit(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.selector_.transform(X)

    def get_support(self, indices: bool = False):
        return self.selector_.get_support(indices=indices)


class SafePCA(BaseEstimator, TransformerMixin):
    """PCA yang aman untuk n_components bertipe float (variansi) maupun int."""

    def __init__(self, n_components: Union[int, float] = 0.95, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: np.ndarray, y=None):
        n_samples, n_features = X.shape
        if isinstance(self.n_components, int):
            eff_n = min(self.n_components, n_samples, n_features)
        else:
            eff_n = self.n_components
        self.pca_ = PCA(n_components=eff_n, random_state=self.random_state)
        self.pca_.fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.pca_.transform(X)


def _mi_score_func(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return mutual_info_classif(X, y, random_state=42)


def build_preprocessing_steps(
    reduction: ReductionMethod = "none",
    n_components: Union[int, float] = 60,
    random_state: int = 42,
) -> list[tuple[str, BaseEstimator]]:
    """Membangun langkah VarianceThreshold -> StandardScaler -> Reduksi Dimensi."""
    steps: list[tuple[str, BaseEstimator]] = [
        ("var_thresh", VarianceThreshold(threshold=1e-10)),
        ("scaler", StandardScaler()),
    ]
    if reduction == "none":
        return steps
    if reduction == "select_anova":
        steps.append(("reducer", SafeSelectKBest(score_func=f_classif, k=int(n_components))))
    elif reduction == "select_mi":
        steps.append(("reducer", SafeSelectKBest(score_func=_mi_score_func, k=int(n_components))))
    elif reduction == "pca":
        var_ratio = n_components if isinstance(n_components, float) and n_components <= 1.0 else 0.95
        steps.append(("reducer", SafePCA(n_components=var_ratio, random_state=random_state)))
    elif reduction == "pca_k":
        steps.append(("reducer", SafePCA(n_components=int(n_components), random_state=random_state)))
    elif reduction == "lda":
        steps.append(("reducer", LinearDiscriminantAnalysis()))
    else:
        raise ValueError(f"Metode reduksi dimensi tidak dikenal: {reduction}")
    return steps
