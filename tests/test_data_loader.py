"""Data acquisition, validation and local research-data regression tests."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import pandas as pd
from src import data_loader as loader


class DataLoaderUnitTests(unittest.TestCase):
    def test_unknown_partition(self):
        with self.assertRaisesRegex(ValueError, 'Unknown partition'):
            loader.load_raw_partition('unknown')

    def test_clean_and_reject_duplicate(self):
        raw = pd.DataFrame({'personId': ['1'], 'gameId': ['0022100001'],
                            'gameDate': ['2021-10-20'], 'numMinutes': ['20']})
        clean = loader.clean_nba_data(raw)
        self.assertEqual(clean.iloc[0]['gameId'], '0022100001')
        self.assertEqual(clean.iloc[0]['numMinutes'], 20)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(clean['gameDate']))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            loader.clean_nba_data(pd.concat([raw, raw], ignore_index=True))
        self.assertEqual(raw.iloc[0]['numMinutes'], '20')

    def test_participation_rules(self):
        df = pd.DataFrame({'numMinutes': [20, 0, 0, 15, 10],
                           'comment': ['', '', '', 'DNP', ''],
                           'points': [8, 2, 0, 5, -1]})
        for col in ['assists', 'reboundsTotal', 'steals', 'blocks',
                    'fieldGoalsAttempted', 'freeThrowsAttempted',
                    'turnovers', 'foulsPersonal']:
            df[col] = 0
        eligible, ambiguous = loader.filter_participants(df)
        self.assertEqual(eligible.index.tolist(), [0])
        self.assertEqual(ambiguous.index.tolist(), [1])

    def test_game_filter(self):
        games = pd.DataFrame({'gameId': ['0022100001', '0022300002', '0062300003', '0022300004', '0022000005'],
                              'gameDate': ['2021-10-20', '2023-12-01', '2023-12-09', '2023-12-02', '2020-12-01'],
                              'gameType': ['Regular Season', 'NBA Cup', 'NBA Cup', 'Regular Season', 'Regular Season'],
                              'homeScore': [100, 110, 100, 0, 100], 'awayScore': [90, 100, 90, 0, 90]})
        result = loader.select_games(games)
        self.assertEqual(result['gameId'].tolist(), ['0022100001', '0022300002'])
        self.assertEqual(result['season'].tolist(), ['2021-2022', '2023-2024'])

    def test_overwrite_protection(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / loader.RAW_FILES['train']
            path.write_text('preserve me', encoding='utf-8')
            with patch.object(loader, 'load_nba_data') as download:
                with self.assertRaises(FileExistsError):
                    loader.prepare_research_data(raw_dir=folder)
                download.assert_not_called()
            self.assertEqual(path.read_text(), 'preserve me')


class DataLoaderResearchTests(unittest.TestCase):
    def test_research_counts_and_partitions(self):
        counts = {'train': (95248, 77608), 'validation': (32546, 26203), 'test': (32309, 26648)}
        parts = {}
        for name, (raw_count, eligible_count) in counts.items():
            with self.subTest(partition=name):
                raw = loader.load_raw_partition(name)
                self.assertEqual(raw.shape, (raw_count, 43))
                clean = loader.clean_nba_data(raw)
                eligible, ambiguous = loader.filter_participants(clean)
                self.assertEqual(len(eligible), eligible_count)
                if name == 'train':
                    self.assertEqual(len(ambiguous), 197)
                parts[name] = clean
        self.assertEqual(len(parts), 3)
        splits = loader.split_research_data(pd.concat(list(parts.values()), ignore_index=True))
        self.assertEqual({k: len(v) for k, v in splits.items()}, {k: v[0] for k,v in counts.items()})
