import numpy as np
from sklearn.model_selection import TimeSeriesSplit
import pandas as pd
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold
)


def get_chronological_split_index(
    metadata: pd.DataFrame,
    train_ratio: float = 0.8
) -> int:
    """
    Kronolojik eğitim-test ayrımının indeksini belirler.
    Aynı zaman değerine sahip işlemleri ayırmaz.
    """

    if not 0 < train_ratio < 1:
        raise ValueError("Eğitim oranı 0 ile 1 arasında olmalıdır.")

    transaction_time = metadata["TransactionDT"]

    if transaction_time.isna().any():
        raise ValueError("Eksik zaman değerleri bulunmaktadır.")

    if not transaction_time.is_monotonic_increasing:
        raise ValueError("Veriler kronolojik olarak sıralı değildir.")

    n_samples = len(metadata)
    planned_index = int(n_samples * train_ratio)

    if not 0 < planned_index < n_samples:
        raise ValueError("Veri bölme indeksi geçersiz.")

    cutoff_time = transaction_time.iloc[planned_index]

    split_index = int(
        transaction_time.searchsorted(cutoff_time, side="left")
    )

    if not 0 < split_index < n_samples:
        raise ValueError("Geçerli bir zamansal ayrım oluşturulamadı.")

    return split_index



def get_time_series_folds(
    train_metadata: pd.DataFrame,
    n_splits: int = 3
) -> list:
    """
    Eğitim verisi üzerinde genişleyen pencereli
    zamansal çapraz doğrulama katmanları oluşturur.
    """

    times = train_metadata["TransactionDT"]

    if times.isna().any() or not times.is_monotonic_increasing:
        raise ValueError("Geçersiz zaman sıralaması.")

    splitter = TimeSeriesSplit(n_splits=n_splits)

    boundaries = [
        int(times.searchsorted(
            times.iloc[val_idx[0]], side="left"
        ))
        for _, val_idx in splitter.split(train_metadata)
    ]

    boundaries.append(len(train_metadata))

    folds = []

    for start, end in zip(boundaries[:-1], boundaries[1:]):

        if not 0 < start < end <= len(train_metadata):
            raise ValueError("Geçersiz çapraz doğrulama sınırı.")

        train_idx = np.arange(0, start)
        val_idx = np.arange(start, end)

        if times.iloc[start - 1] >= times.iloc[start]:
            raise ValueError("Zamansal örtüşme tespit edildi.")

        folds.append((train_idx, val_idx))

    return folds



def load_training_data(transaction_path, train_ratio=0.8):
    """Model geliştirme için eğitim verisini yükler."""

    from src.preprocessing import MODEL_DTYPES, MODEL_FEATURES

    metadata = pd.read_csv(
        transaction_path,
        usecols=["TransactionID", "TransactionDT"]
    )

    split_index = get_chronological_split_index(
        metadata,
        train_ratio=train_ratio
    )

    train_data = pd.read_csv(
        transaction_path,
        usecols=MODEL_FEATURES + ["TransactionDT", "isFraud"],
        dtype={
            **MODEL_DTYPES,
            "TransactionDT": "int64",
            "isFraud": "int8"
        },
        nrows=split_index
    )

    X = train_data.drop(columns=["isFraud"])
    y = train_data["isFraud"]

    assert len(X) == len(y) == split_index
    assert X.index.equals(y.index)
    assert set(y.unique()) == {0, 1}
    assert X["TransactionDT"].is_monotonic_increasing

    return X, y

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