"""Kat bazlı kayıt ve devam testleri, gerçek veri gerektirmez."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier

from src.data_split import get_stratified_folds
from src.evaluation import SCORING, evaluate_model


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.X = pd.DataFrame(np.random.default_rng(42).normal(size=(120, 4)))
        self.y = pd.Series([0, 0, 0, 1] * 30)
        self.folds = get_stratified_folds(self.y)
        self.model = DecisionTreeClassifier(max_depth=3, random_state=42)

    def evaluate(self):
        return evaluate_model(
            self.model, self.X, self.y, self.folds, checkpoint_dir=self.root
        )

    def test_resume_after_interruption(self):
        def interrupt_third(**kwargs):
            if len(list(self.root.rglob("fold_*.csv"))) == 2:
                raise InterruptedError
            return cross_validate(**kwargs)

        with patch("src.evaluation.cross_validate", side_effect=interrupt_third):
            with self.assertRaises(InterruptedError):
                self.evaluate()

        with patch("src.evaluation.cross_validate", wraps=cross_validate) as cv:
            scores, summary = self.evaluate()
            self.assertEqual(cv.call_count, 1)
            np.testing.assert_array_equal(
                cv.call_args.kwargs["cv"][0][1], self.folds[2][1]
            )
            saved, _ = self.evaluate()
            self.assertEqual(cv.call_count, 1)
            pd.testing.assert_frame_equal(saved, scores, check_dtype=False)

        baseline = cross_validate(
            self.model, self.X, self.y, cv=self.folds, scoring=SCORING,
            return_train_score=True, n_jobs=1, error_score="raise"
        )
        for metric in SCORING:
            np.testing.assert_allclose(scores[metric], baseline[f"test_{metric}"])
        np.testing.assert_allclose(
            scores["train_average_precision"], baseline["train_average_precision"]
        )
        np.testing.assert_allclose(summary["Ortalama"], scores.mean())
        np.testing.assert_allclose(summary["Standart Sapma"], scores.std(ddof=0))

    def test_reject_invalid_cached_fold(self):
        self.evaluate()
        path = next(self.root.rglob("fold_1.csv"))
        row = pd.read_csv(path)
        row["recall"] = 1.5
        row.to_csv(path, index=False)
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_different_data_or_model_uses_new_cache(self):
        self.evaluate()
        self.X.iloc[0, 0] += 1
        self.evaluate()
        self.model.set_params(max_depth=2)
        self.evaluate()
        self.assertEqual(len(list(self.root.rglob("fold_1.csv"))), 3)

    def test_reject_different_folds_before_loading(self):
        self.evaluate()
        self.folds.reverse()
        with self.assertRaises(ValueError):
            self.evaluate()
