from sklearn.compose import ColumnTransformer
import numpy as np
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
    RobustScaler
)


# Sayısal öznitelikler
NUMERICAL_FEATURES = (
    ["TransactionAmt", "dist1", "dist2"]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
    + [f"V{i}" for i in range(1, 340)]
)

# Kategorik öznitelikler
CATEGORICAL_FEATURES = (
    ["ProductCD"]
    + [f"card{i}" for i in range(1, 7)]
    + ["addr1", "addr2"]
    + ["P_emaildomain", "R_emaildomain"]
    + [f"M{i}" for i in range(1, 10)]
)

# Başlangıç modelinde kullanılmayacak sütunlar
EXCLUDED_FEATURES = [
    "TransactionID",
    "TransactionDT",
    "isFraud"
]

MODEL_FEATURES = (
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES
)

MODEL_DTYPES = {
    **{col: "float32" for col in NUMERICAL_FEATURES},
    **{col: "string" for col in CATEGORICAL_FEATURES}
}


def build_numerical_imputer(add_indicator=True):
    """Sayısal özniteliklerde eksik değer ataması."""

    return SimpleImputer(
        strategy="median",
        add_indicator=add_indicator,
        keep_empty_features=True
    )


def normalize_categories(X):
    """Kategorik değerleri ortak veri tipine dönüştürür."""

    X = X.astype("string").astype(object)

    return X.where(X.notna(), np.nan)


def build_categorical_imputer():
    """Kategorik özniteliklerde eksik değer ataması."""

    return Pipeline([
        (
            "normalize",
            FunctionTransformer(
                normalize_categories,
                feature_names_out="one-to-one"
            )
        ),
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="__MISSING__",
                keep_empty_features=True
            )
        )
    ])

def build_categorical_pipeline(min_frequency=20):
    """Kategorik öznitelikler için ön işleme Pipeline'ı."""

    return Pipeline([
        (
            "imputation",
            build_categorical_imputer()
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=min_frequency,
                sparse_output=True,
                dtype=np.float32
            )
        )
    ])


def as_float32(X):
    """Bellek maliyetini azaltmak için veri tipini dönüştürür."""
    return X.astype(np.float32, copy=False)


def build_numerical_pipeline(
    scaling="none",
    add_indicator=True
):
    """Sayısal öznitelikler için ön işleme Pipeline'ı."""

    scalers = {
        "none": "passthrough",
        "standard": StandardScaler(),
        "robust": RobustScaler()
    }

    if scaling not in scalers:
        raise ValueError(
            "Geçersiz ölçeklendirme yöntemi."
        )

    values_pipeline = Pipeline([
        (
            "imputer",
            build_numerical_imputer(
                add_indicator=False
            )
        ),
        (
            "scaler",
            scalers[scaling]
        )
    ])

    if add_indicator:
        transformer = FeatureUnion([
            (
                "values",
                values_pipeline
            ),
            (
                "missing",
                MissingIndicator(
                    features="missing-only",
                    error_on_new=False
                )
            )
        ])
    else:
        transformer = values_pipeline

    return Pipeline([
        ("transform", transformer),
        (
            "float32",
            FunctionTransformer(
                as_float32,
                feature_names_out="one-to-one"
            )
        )
    ])


def build_preprocessor(
    scaling="none",
    add_indicator=True,
    min_frequency=20
):
    """Ortak veri ön işleme bileşenini oluşturur."""

    return ColumnTransformer(
        transformers=[
            (
                "num",
                build_numerical_pipeline(
                    scaling=scaling,
                    add_indicator=add_indicator
                ),
                NUMERICAL_FEATURES
            ),
            (
                "cat",
                build_categorical_pipeline(
                    min_frequency=min_frequency
                ),
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop",
        sparse_threshold=1.0,
        n_jobs=1
    )
