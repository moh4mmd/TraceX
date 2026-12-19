import numpy as np
import pandas as pd
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold
)
# Ortak değerlendirme ayarları

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 3

def get_stratified_split_indices(y):
    """Ortak katmanlı eğitim-test ayrımı oluşturur."""

    y = np.asarray(y)

    if y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise ValueError(
            "Hedef değişken 0 ve 1 içermelidir."
        )

    train_idx, test_idx = train_test_split(
        np.arange(len(y)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=y
    )

    return np.sort(train_idx), np.sort(test_idx)

def get_stratified_folds(y_train):
    """Eğitim verisi üzerinde ortak katmanlı ÇD oluşturur."""

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    y_train = np.asarray(y_train)

    return list(
        splitter.split(
            np.zeros(len(y_train)),
            y_train
        )
    )

def load_stratified_training_frame(
    transaction_path,
    usecols=None,
    dtype=None,
    chunksize=20_000
):
    """Yalnızca ortak eğitim kayıtlarını yükler."""

    y_all = pd.read_csv(
        transaction_path,
        usecols=["isFraud"],
        dtype={"isFraud": "int8"}
    )["isFraud"]

    train_idx, _ = get_stratified_split_indices(y_all)

    train_mask = np.zeros(len(y_all), dtype=bool)
    train_mask[train_idx] = True

    parts = []
    start = 0

    for chunk in pd.read_csv(
        transaction_path,
        usecols=usecols,
        dtype=dtype,
        chunksize=chunksize
    ):
        end = start + len(chunk)

        parts.append(
            chunk.iloc[train_mask[start:end]]
        )

        start = end

    train_data = pd.concat(
        parts,
        ignore_index=True
    )

    if (
        start != len(y_all)
        or len(train_data) != len(train_idx)
    ):
        raise ValueError("Eğitim verisi yükleme hatası.")

    return train_data

def load_stratified_training_data(transaction_path):
    """Model geliştirme için X ve y verilerini yükler."""

    from src.preprocessing import (
        MODEL_DTYPES,
        MODEL_FEATURES
    )

    train_data = load_stratified_training_frame(
        transaction_path,
        usecols=MODEL_FEATURES + [
            "TransactionDT",
            "isFraud"
        ],
        dtype={
            **MODEL_DTYPES,
            "TransactionDT": "int64",
            "isFraud": "int8"
        }
    )

    X = train_data.drop(columns=["isFraud"])
    y = train_data["isFraud"]

    assert X.index.equals(y.index)
    assert set(y.unique()) == {0, 1}

    return X, y