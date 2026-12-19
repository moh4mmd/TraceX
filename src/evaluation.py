import numpy as np
import pandas as pd

from sklearn.model_selection import cross_validate

from sklearn.metrics import (
    get_scorer,
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.utils.validation import check_is_fitted

from src.data_split import get_stratified_folds


PRIMARY_METRIC = "average_precision"

SCORING = {
    "average_precision": "average_precision",

    "precision": make_scorer(
        precision_score,
        pos_label=1,
        zero_division=0
    ),

    "recall": make_scorer(
        recall_score,
        pos_label=1,
        zero_division=0
    ),

    "f1": make_scorer(
        f1_score,
        pos_label=1,
        zero_division=0
    )
}


def _validate_xy(X, y):
    """Girdi ve hedef değişken uyumunu doğrular."""

    if (
        hasattr(X, "index")
        and hasattr(y, "index")
        and not X.index.equals(y.index)
    ):
        raise ValueError("X ve y indeksleri uyumsuz.")

    y_array = np.asarray(y)

    if (
        y_array.ndim != 1
        or X.shape[0] != len(y_array)
        or set(np.unique(y_array)) != {0, 1}
    ):
        raise ValueError("Geçersiz girdi veya hedef değişken.")


def evaluate_model(model, X, y, cv_folds=None):
    """Modeli ortak tabakalı çapraz doğrulama ile değerlendirir."""

    _validate_xy(X, y)

    expected_folds = get_stratified_folds(y)

    if cv_folds is None:
        cv_folds = expected_folds
    else:
        cv_folds = list(cv_folds)

        if (
            len(cv_folds) != len(expected_folds)
            or any(
                not np.array_equal(fit_idx, expected_fit)
                or not np.array_equal(val_idx, expected_val)
                for (fit_idx, val_idx), (expected_fit, expected_val)
                in zip(cv_folds, expected_folds)
            )
        ):
            raise ValueError(
                "Ortak çapraz doğrulama katmanları kullanılmalıdır."
            )

    scores = cross_validate(
        estimator=model,
        X=X,
        y=y,
        cv=cv_folds,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=1,
        error_score="raise"
    )

    fold_results = pd.DataFrame({
        metric: scores[f"test_{metric}"]
        for metric in SCORING
    })

    fold_results["train_average_precision"] = (
        scores["train_average_precision"]
    )

    fold_results["ap_gap"] = (
        fold_results["train_average_precision"]
        - fold_results["average_precision"]
    )

    fold_results["fit_time_seconds"] = scores["fit_time"]

    fold_results.index = range(1, len(fold_results) + 1)
    fold_results.index.name = "Fold"

    if not np.isfinite(fold_results.to_numpy()).all():
        raise ValueError("Sonlu olmayan değerlendirme sonucu.")

    summary = pd.DataFrame({
        "Ortalama": fold_results.mean(),
        "Standart Sapma": fold_results.std(ddof=0)
    })

    return fold_results, summary


def evaluate_final_test(model, X, y):
    """Eğitilmiş nihai modeli ortak metriklerle değerlendirir."""

    _validate_xy(X, y)
    check_is_fitted(model)

    result = {}

    for metric, scorer in SCORING.items():

        if isinstance(scorer, str):
            scorer = get_scorer(scorer)

        result[metric] = float(scorer(model, X, y))

    return pd.Series(result, name="Nihai Test")