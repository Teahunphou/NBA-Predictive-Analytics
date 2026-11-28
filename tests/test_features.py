"""Historical feature correctness and temporal leakage regression tests."""
import unittest
from pathlib import Path
import pandas as pd
from src.features import FEATURE_COLUMNS, MIN_HISTORY, create_historical_features, build_research_features

ROOT = Path(__file__).resolve().parents[1]


def sample_history():
    return pd.DataFrame({'personId': [1]*12, 'gameId': [str(i) for i in range(12)],
                         'gameDate': pd.date_range('2025-01-01', periods=12),
                         'points': list(range(1,13)), 'numMinutes': [20]*12,
                         'fieldGoalsAttempted': [10]*12, 'fieldGoalsMade': [4]*12,
                         'freeThrowsAttempted': [2]*12, 'assists': [3]*12,
                         'reboundsTotal': [5]*12, 'home': [1]*12,
                         'playerteamName': ['Rockets']*12, 'opponentteamName': ['Thunder']*12})


class FeatureUnitTests(unittest.TestCase):
    def test_known_rolling_values(self):
        result = create_historical_features(sample_history())
        row = result.iloc[10]
        self.assertEqual(len(FEATURE_COLUMNS), 15)
        self.assertEqual(MIN_HISTORY, 10)
        self.assertEqual(row['prior_games'], 10)
        self.assertEqual(row['previous_points'], 10)
        self.assertAlmostEqual(row['points_avg_5'], 8)
        self.assertAlmostEqual(row['points_avg_10'], 5.5)
        self.assertAlmostEqual(row['points_per_minute_5'], 0.4)
        self.assertAlmostEqual(row['shooting_efficiency_5'], 0.4)
        self.assertAlmostEqual(row['points_std_5'], 2.5**0.5)
        self.assertAlmostEqual(row['days_since_last_game'], 1)
        self.assertTrue(pd.isna(result.iloc[9]['points_avg_10']))

    def test_current_and_future_stats_do_not_leak(self):
        history = sample_history()
        changed = history.copy()
        stats = ['points', 'numMinutes', 'fieldGoalsAttempted', 'fieldGoalsMade',
                 'freeThrowsAttempted', 'assists', 'reboundsTotal']
        changed.loc[10:, stats] = 999
        original = create_historical_features(history)
        altered = create_historical_features(changed)
        pd.testing.assert_frame_equal(original.loc[:10, list(FEATURE_COLUMNS)],
                                      altered.loc[:10, list(FEATURE_COLUMNS)])
        self.assertNotEqual(original.iloc[11]['previous_points'], altered.iloc[11]['previous_points'])

    def test_player_history_is_isolated(self):
        first = sample_history()
        second = first.assign(personId=2, points=100)
        result = create_historical_features(pd.concat([first, second], ignore_index=True))
        pd.testing.assert_frame_equal(result.loc[result.personId.eq(1), list(FEATURE_COLUMNS)].reset_index(drop=True),
                                      create_historical_features(first)[list(FEATURE_COLUMNS)])
        self.assertTrue(pd.isna(result.loc[result.personId.eq(2), 'previous_points'].iloc[0]))


class FeatureResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generated = build_research_features(include_test=True)

    def test_partition_sizes(self):
        self.assertEqual({k: len(v) for k,v in self.generated.items()},
                         {'train': 70224, 'validation': 25225, 'test': 25650})

    def test_feature_parity(self):
        keys = ['personId', 'gameId']
        columns = keys + list(FEATURE_COLUMNS) + ['points']
        for name, frame in self.generated.items():
            with self.subTest(partition=name):
                original = pd.read_csv(ROOT / 'data/processed' / f'nba_{name}.csv', dtype={k: str for k in keys})[columns].copy()
                generated = frame[columns].copy()
                for data in (original, generated):
                    for key in keys:
                        data[key] = data[key].astype(str)
                    self.assertFalse(data.duplicated(keys).any())
                pd.testing.assert_frame_equal(original.sort_values(keys).reset_index(drop=True),
                                              generated.sort_values(keys).reset_index(drop=True),
                                              check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-9)
