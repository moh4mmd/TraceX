
import pandas as pd
from sklearn.model_selection import cross_validate

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)


PRIMARY_METRIC = "average_precision"

SCORING = {
    "average_precision": "average_precision",
    "precision": make_scorer(
        precision_score, zero_division=0
    ),
    "recall": make_scorer(
        recall_score, zero_division=0
    ),
    "f1": make_scorer(
        f1_score, zero_division=0
    ),
    "roc_auc": "roc_auc"
}

def evaluate_model(
    model,
    X,
    y,
    cv_folds
):
    """
    Modeli ortak zamansal çapraz doğrulama
    katmanları ve metrikleri ile değerlendirir.
    """

    scores = cross_validate(
        estimator=model,
        X=X,
        y=y,
        cv=cv_folds,
        scoring=SCORING,
        n_jobs=1,
        error_score="raise"
    )

    fold_results = pd.DataFrame({
        metric: scores[f"test_{metric}"]
        for metric in SCORING
    })

    fold_results.index = range(
        1, len(fold_results) + 1
    )

    fold_results.index.name = "Fold"

    summary = pd.DataFrame({
        "Ortalama": fold_results.mean(),
        "Standart Sapma": fold_results.std(ddof=0)
    })

    return fold_results, summary
