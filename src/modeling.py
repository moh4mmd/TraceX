"""TraceX için ortak sınıflandırma modelleri ve başlangıç ayarları."""

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_split import RANDOM_STATE
from src.feature_selection import build_selection_pipeline


MODEL_NAMES = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "extra_trees",
)


def build_classifier(model_name, *, random_state=RANDOM_STATE):
    """Her deney için eğitilmemiş, bağımsız bir sınıflandırıcı oluşturur."""
    common = dict(class_weight="balanced", random_state=random_state)

    if model_name == "logistic_regression":
        return LogisticRegression(
            solver="liblinear", C=1.0, max_iter=1000, **common
        )

    # Tek ağaç ve topluluklar için aynı başlangıç sınırlarını kullan.
    tree = dict(max_depth=12, min_samples_leaf=5, **common)
    if model_name == "decision_tree":
        return DecisionTreeClassifier(**tree)

    # Bellek kullanımını sınırlamak için ağaçları sırayla eğit.
    forest = dict(n_estimators=100, max_features="sqrt", n_jobs=1, **tree)
    if model_name == "random_forest":
        return RandomForestClassifier(**forest)
    if model_name == "extra_trees":
        return ExtraTreesClassifier(**forest)

    raise ValueError(f"Geçersiz model: {model_name}. Seçenekler: {MODEL_NAMES}")


def build_model_pipeline(model_name, *, method="none", random_state=RANDOM_STATE):
    """Ham X tablosu için seçim ve sınıflandırmayı tek Pipeline'da birleştirir.

    method="none" ortak referanstır. Bireysel seçenekler: "anova", "l1", "tree".
    Çapraz doğrulamada her kat kendi dönüşümlerini eğitim kayıtlarından öğrenir.
    """
    features = build_selection_pipeline(method=method, random_state=random_state)
    model = build_classifier(model_name, random_state=random_state)
    return Pipeline([("features", features), ("model", model)])
