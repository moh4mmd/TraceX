"""Model yapılandırmasını Kaggle verisine ihtiyaç duymadan doğrular."""

import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.data_split import RANDOM_STATE
from src.modeling import MODEL_NAMES, build_classifier, build_model_pipeline
from src.preprocessing import CATEGORICAL_FEATURES, NUMERICAL_FEATURES


class ModelingTests(unittest.TestCase):
    def test_classifiers(self):
        expected = {
            "logistic_regression": LogisticRegression,
            "decision_tree": DecisionTreeClassifier,
            "random_forest": RandomForestClassifier,
            "extra_trees": ExtraTreesClassifier,
        }
        self.assertEqual(set(MODEL_NAMES), set(expected))
        for name, cls in expected.items():
            with self.subTest(model=name):
                model = build_classifier(name)
                self.assertIsInstance(model, cls)
                self.assertEqual(model.random_state, RANDOM_STATE)
                self.assertEqual(model.class_weight, "balanced")
                self.assertIsNot(model, build_classifier(name))

    def test_invalid_names(self):
        with self.assertRaises(ValueError):
            build_classifier("unknown")
        with self.assertRaises(ValueError):
            build_model_pipeline("decision_tree", method="unknown")

    def test_all_combinations(self):
        rng = np.random.default_rng(RANDOM_STATE)
        y = np.tile([0, 0, 0, 0, 1], 60)
        numeric = rng.normal(size=(len(y), len(NUMERICAL_FEATURES)))
        X = pd.DataFrame(numeric.astype("float32"), columns=NUMERICAL_FEATURES)
        X["TransactionAmt"] = np.exp(X["TransactionAmt"])
        X["C1"] += 5 * y
        X.loc[::7, "dist1"] = np.nan
        for column in CATEGORICAL_FEATURES:
            X[column] = rng.choice(["A", "B", "C"], size=len(X))
        X["TransactionDT"] = np.arange(len(X))
        X.loc[240:, "ProductCD"] = "validation_only"

        for name in MODEL_NAMES:
            for method in ("none", "anova", "l1", "tree"):
                with self.subTest(model=name, method=method):
                    original = build_model_pipeline(name, method=method)
                    fitted = clone(original).fit(X.iloc[:240], y[:240])
                    self.assertFalse(hasattr(original.named_steps["model"], "classes_"))
                    features = fitted.named_steps["features"]
                    before = features.named_steps["preprocessing"].get_feature_names_out()
                    after = features.get_feature_names_out()
                    self.assertFalse(any("validation_only" in s for s in before))
                    self.assertFalse(any("TransactionDT" in s for s in before))
                    if method == "none":
                        np.testing.assert_array_equal(before, after)
                    self.assertGreater(len(after), 0)
                    self.assertEqual(len(after), fitted.named_steps["model"].n_features_in_)
                    probabilities = fitted.predict_proba(X.iloc[240:])
                    self.assertEqual(probabilities.shape, (60, 2))
                    self.assertTrue(np.isfinite(probabilities).all())
                    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()
