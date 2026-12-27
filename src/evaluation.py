from pathlib import Path

from joblib import hash as joblib_hash
from sklearn import __version__ as sklearn_version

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


def _checkpoint_key(model, X, y, folds):
    """Aynı boyuttaki farklı eğitim verilerini ve model ayarlarını ayırır."""
    if isinstance(X, pd.DataFrame):
        # Büyük tabloyu tek bir kopya halinde belleğe almadan satırları özetle.
        x_key = (
            tuple(X.columns), tuple(map(str, X.dtypes)),
            pd.util.hash_pandas_object(X, index=True).to_numpy()
        )
    else:
        x_key = X
    return joblib_hash((sklearn_version, model, SCORING, x_key, np.asarray(y), folds))


def _validate_fold(row, number):
    """Eksik, bozuk veya yanlış kata ait kayıtları reddeder."""
    metrics = [*SCORING, "train_average_precision"]
    if (
        list(row.columns) != [*metrics, "ap_gap", "fit_time_seconds"]
        or list(row.index) != [number]
        or not np.isfinite(row.to_numpy(dtype=float)).all()
        or not row[metrics].iloc[0].between(0, 1).all()
        or row["fit_time_seconds"].iat[0] < 0
        or not np.isclose(
            row["ap_gap"].iat[0],
            row["train_average_precision"].iat[0] - row["average_precision"].iat[0]
        )
    ):
        raise ValueError(f"Geçersiz kat sonucu (kat {number}).")


def _evaluate_fold(model, X, y, fold, number):
    """Yalnızca bu katın eğitim kayıtlarından öğrenir."""
    scores = cross_validate(
        estimator=model, X=X, y=y, cv=[fold], scoring=SCORING,
        return_train_score=True, n_jobs=1, error_score="raise"
    )
    row = pd.DataFrame(
        {metric: scores[f"test_{metric}"] for metric in SCORING},
        index=pd.Index([number], name="Fold")
    )
    row["train_average_precision"] = scores["train_average_precision"]
    row["ap_gap"] = row["train_average_precision"] - row["average_precision"]
    row["fit_time_seconds"] = scores["fit_time"]
    return row


def evaluate_model(model, X, y, cv_folds=None, *, checkpoint_dir=None):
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

    directory = None
    if checkpoint_dir is not None:
        key = _checkpoint_key(model, X, y, cv_folds)
        directory = Path(checkpoint_dir) / key
        directory.mkdir(parents=True, exist_ok=True)

    rows = []
    for number, fold in enumerate(cv_folds, start=1):
        label = f"Kat {number}/{len(cv_folds)}"
        path = directory / f"fold_{number}.csv" if directory is not None else None

        if path is not None and path.is_file():
            row = pd.read_csv(path, index_col="Fold")
            _validate_fold(row, number)
            print(f"{label} → Dosyadan okundu", flush=True)
        else:
            if path is not None:
                print(f"{label} → Eğitim başladı", flush=True)
            row = _evaluate_fold(model, X, y, fold, number)
            _validate_fold(row, number)
            if path is not None:
                temp = path.with_suffix(".tmp")
                row.to_csv(temp, index_label="Fold")
                temp.replace(path)
                print(f"{label} → Kaydedildi", flush=True)
        rows.append(row)

    fold_results = pd.concat(rows)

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