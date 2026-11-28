"""Prediction contract tests and frozen-model historical regression checks."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.features import FEATURE_COLUMNS, MIN_HISTORY, TARGET
from src.predict import load_model, predict_player_points, historical_demo

ROOT = Path(__file__).resolve().parents[1]


class FakeEstimator:
    def predict(self, X):
        if tuple(X.columns) != tuple(FEATURE_COLUMNS):
            raise AssertionError('Wrong feature order')
        return np.full(len(X), -2.0)


class PredictionUnitTests(unittest.TestCase):
    def setUp(self):
        self.system = dict(model_name='Tuned XGBoost', model=FakeEstimator(),
                           feature_columns=FEATURE_COLUMNS, target=TARGET,
                           min_history=MIN_HISTORY, clip_nonnegative=True)
        self.row = {key: 1 for key in FEATURE_COLUMNS}

    def test_clipping_and_feature_order(self):
        row = dict(reversed(list(self.row.items())))
        row['points'] = 999
        np.testing.assert_array_equal(predict_player_points(row, system=self.system), [0.0])

    def test_missing_predictor(self):
        self.row.pop(FEATURE_COLUMNS[0])
        with self.assertRaisesRegex(ValueError, 'Missing predictors'):
            predict_player_points(self.row, system=self.system)

    def test_invalid_schema(self):
        self.system['feature_columns'] = list(reversed(FEATURE_COLUMNS))
        with self.assertRaisesRegex(ValueError, 'schema'):
            predict_player_points(self.row, system=self.system)

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            predict_player_points(pd.DataFrame(columns=FEATURE_COLUMNS), system=self.system)


class PredictionResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only load the trusted artifact from this project, in its training environment.
        cls.system = load_model()
        cls.test = pd.read_csv(ROOT / 'data/processed/nba_test.csv')
        cls.predictions = predict_player_points(cls.test, system=cls.system)

    def test_model_metadata(self):
        self.assertEqual(self.system['model_name'], 'Tuned XGBoost')
        self.assertEqual(tuple(self.system['feature_columns']), tuple(FEATURE_COLUMNS))
        self.assertEqual(self.system['min_history'], 10)

    def test_historical_demo(self):
        demo = historical_demo(system=self.system)
        self.assertAlmostEqual(demo['Predicted points'], 20.35, delta=0.01)
        self.assertEqual(demo['Actual points'], 23)

    def test_batch_metrics_and_validity(self):
        self.assertEqual(len(self.test), 25650)
        self.assertEqual(self.predictions.shape, (25650,))
        self.assertTrue(np.isfinite(self.predictions).all())
        self.assertTrue((self.predictions >= 0).all())
        actual = self.test['points']
        self.assertEqual(round(mean_absolute_error(actual, self.predictions), 4), 4.6542)
        self.assertEqual(round(np.sqrt(mean_squared_error(actual, self.predictions)), 4), 6.0557)
        self.assertEqual(round(r2_score(actual, self.predictions), 4), 0.5123)

    def test_single_batch_consistency(self):
        single = predict_player_points(self.test.iloc[0].to_dict(), system=self.system)
        np.testing.assert_allclose(single[0], self.predictions[0], rtol=1e-6, atol=1e-6)
