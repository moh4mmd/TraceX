import numpy as np
from sklearn.model_selection import TimeSeriesSplit
import pandas as pd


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



def load_training_data(
    transaction_path,
    train_ratio: float = 0.8
):
    """
    Yalnızca eğitim verilerini yükler ve
    öznitelikleri hedef değişkenden ayırır.
    """

    metadata = pd.read_csv(
        transaction_path,
        usecols=["TransactionID", "TransactionDT"]
    )

    split_index = get_chronological_split_index(
        metadata, train_ratio
    )

    train_data = pd.read_csv(
        transaction_path,
        nrows=split_index,
        low_memory=False
    )

    X_train = train_data.drop(
        columns=["TransactionID", "isFraud"]
    )

    y_train = train_data["isFraud"]

    assert X_train.index.equals(y_train.index)
    assert len(X_train) == split_index

    return X_train, y_train
