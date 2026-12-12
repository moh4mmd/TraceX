
import numpy as np

from scipy.sparse import issparse
from sklearn.base import BaseEstimator

from sklearn.feature_selection import (
    VarianceThreshold,
    SelectorMixin,
    SelectPercentile,
    f_classif
)

from sklearn.utils.validation import (
    check_array,
    check_is_fitted
)

from sklearn.pipeline import Pipeline

from src.preprocessing import (
    build_preprocessor,
    NUMERICAL_FEATURES
)

def build_variance_selector(threshold=0.0):
    """Düşük varyanslı özniteliklerin seçimi."""

    return VarianceThreshold(
        threshold=threshold
    )


class NumericalCorrelationSelector(SelectorMixin, BaseEstimator):
    """Yüksek korelasyonlu sayısal öznitelikleri çıkarır."""

    def __init__(
        self,
        n_numerical,
        threshold=0.95,
        sample_size=20_000,
        random_state=42
    ):
        self.n_numerical = n_numerical
        self.threshold = threshold
        self.sample_size = sample_size
        self.random_state = random_state

    def fit(self, X, y=None):

        X = check_array(
            X,
            accept_sparse="csr",
            dtype=None
        )

        self.n_features_in_ = X.shape[1]

        if not 1 <= self.n_numerical <= self.n_features_in_:
            raise ValueError(
                "Geçersiz sayısal öznitelik sayısı."
            )

        if not 0 < self.threshold <= 1 or self.sample_size < 2:
            raise ValueError(
                "Geçersiz korelasyon ayarı."
            )

        rng = np.random.default_rng(self.random_state)

        rows = rng.choice(
            X.shape[0],
            size=min(self.sample_size, X.shape[0]),
            replace=False
        )

        sample = X[rows, :self.n_numerical]

        if issparse(sample):
            sample = sample.toarray()

        sample = np.array(
            sample,
            dtype=np.float64,
            copy=True
        )

        # Sabit özniteliklerin belirlenmesi
        variable = np.ptp(sample, axis=0) > 0

        # Pearson korelasyon matrisinin hesaplanması
        sample -= sample.mean(axis=0)

        norms = np.linalg.norm(sample, axis=0)
        norms[~variable] = 1

        sample[:, ~variable] = 0
        sample /= norms

        corr = np.clip(sample.T @ sample, -1, 1)

        # Öznitelik seçim maskesi
        self.support_ = np.ones(
            self.n_features_in_,
            dtype=bool
        )

        self.removed_pairs_ = []

        for j in range(self.n_numerical):

            candidates = np.flatnonzero(
                self.support_[:j]
                & (np.abs(corr[:j, j]) >= self.threshold)
            )

            if candidates.size:

                i = candidates[
                    np.argmax(np.abs(corr[candidates, j]))
                ]

                self.support_[j] = False

                self.removed_pairs_.append(
                    (int(i), j, float(corr[i, j]))
                )

        return self

    def _get_support_mask(self):

        check_is_fitted(self, "support_")

        return self.support_

def build_supervised_selector(percentile=50):
    """ANOVA F-testi ile denetimli öznitelik seçimi."""

    return SelectPercentile(
        score_func=f_classif,
        percentile=percentile
    )


def build_feature_pipeline(
    scaling="none",
    add_indicator=True,
    min_frequency=20,
    use_variance=True,
    use_correlation=False,
    correlation_threshold=0.95,
    correlation_sample_size=20_000,
    supervised_percentile=None,
    random_state=42
):
    """Ön işleme ve öznitelik seçimi Pipeline'ı."""

    if supervised_percentile is not None and not use_variance:
        raise ValueError(
            "Denetimli seçim öncesinde varyans seçimi kullanılmalıdır."
        )

    correlation = (
        NumericalCorrelationSelector(
            n_numerical=len(NUMERICAL_FEATURES),
            threshold=correlation_threshold,
            sample_size=correlation_sample_size,
            random_state=random_state
        )
        if use_correlation
        else "passthrough"
    )

    variance = (
        build_variance_selector(threshold=0.0)
        if use_variance
        else "passthrough"
    )

    supervised = (
        build_supervised_selector(
            percentile=supervised_percentile
        )
        if supervised_percentile is not None
        else "passthrough"
    )

    return Pipeline([
        (
            "preprocessing",
            build_preprocessor(
                scaling=scaling,
                add_indicator=add_indicator,
                min_frequency=min_frequency
            )
        ),
        ("correlation", correlation),
        ("variance", variance),
        ("supervised", supervised)
    ])
