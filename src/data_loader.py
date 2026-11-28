"""Data acquisition and cleaning extracted from the research notebook."""
from pathlib import Path
from itertools import combinations
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET = 'eoinamoore/historical-nba-data-and-player-box-scores/versions/561'
START_DATE, END_DATE = '2021-07-01', '2026-07-01'
RAW_FILES = {'train': 'nba_train_2021_2024.csv', 'validation': 'nba_validation_2024_2025.csv', 'test': 'nba_test_2025_2026.csv', 'games': 'nba_games_2021_2026.csv'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_nba_data(dataset=DATASET):
    """Download the pinned research sources; no downloads on import."""
    import kagglehub
    return tuple(pd.read_csv(kagglehub.dataset_download(dataset, path=name), low_memory=False, dtype={'gameId': 'string'}) for name in ('PlayerStatistics.csv', 'Games.csv'))


def select_games(games_full, start_date=START_DATE, end_date=END_DATE):
    games = games_full.copy()
    games['gameId'] = games['gameId'].astype('string')
    games['gameDate'] = pd.to_datetime(games['gameDate'], errors='coerce')
    games = games.loc[(games['gameDate'] >= start_date) & (games['gameDate'] < end_date)].copy()
    year = games['gameDate'].dt.year - (games['gameDate'].dt.month < 7).astype(int)
    games['season'] = year.astype(str) + '-' + (year + 1).astype(str)
    kind = games['gameType'].astype('string').str.strip().str.lower()
    regular = kind.eq('regular season')
    cup = kind.str.contains('cup', na=False) & games['gameId'].str.zfill(10).str.startswith('002')
    games = games.loc[regular | cup].copy()
    valid = games['homeScore'].gt(0) & games['awayScore'].gt(0) & games['homeScore'].ne(games['awayScore'])
    games = games.loc[valid].sort_values('gameDate').reset_index(drop=True)
    require(games['gameId'].notna().all() and games['gameId'].is_unique, 'Invalid or duplicate game IDs')
    return games


def merge_player_games(players_full, games):
    players = players_full.copy()
    players['gameId'] = players['gameId'].astype('string')
    players = players.loc[players['gameId'].isin(games['gameId'])].copy()
    players = players.merge(games[['gameId', 'season', 'hometeamId', 'awayteamId']], on='gameId', how='left', validate='many_to_one')
    players['gameDate'] = pd.to_datetime(players['gameDate'], errors='coerce')
    require(players[['gameDate', 'season', 'personId', 'gameId']].notna().all().all(), 'Missing essential player-game information')
    return players.sort_values(['gameDate', 'personId', 'gameId']).reset_index(drop=True)


def split_research_data(data):
    splits = {
        'train': data.loc[data['season'].isin(['2021-2022', '2022-2023', '2023-2024'])].copy(),
        'validation': data.loc[data['season'].eq('2024-2025')].copy(),
        'test': data.loc[data['season'].eq('2025-2026')].copy(),
    }
    require(all(not x.empty for x in splits.values()), 'Empty research partition')
    require(splits['train']['gameDate'].max() < splits['validation']['gameDate'].min() and splits['validation']['gameDate'].max() < splits['test']['gameDate'].min(), 'Partitions are not chronological')
    require(all(set(a['gameId']).isdisjoint(b['gameId']) for a, b in combinations(splits.values(), 2)), 'Game overlap between partitions')
    require(sum(map(len, splits.values())) == len(data), 'Observations lost during partitioning')
    return splits


def load_raw_partition(partition, raw_dir=None):
    """Read an existing research CSV without downloading or retraining."""
    if partition not in RAW_FILES:
        raise ValueError(f'Unknown partition: {partition}')
    directory = Path(raw_dir) if raw_dir is not None else PROJECT_ROOT / 'data/raw'
    return pd.read_csv(directory / RAW_FILES[partition], low_memory=False, dtype={'gameId': 'string'})


def clean_nba_data(data):
    df = data.copy()
    df['personId'] = df['personId'].astype('Int64')
    df['gameId'] = df['gameId'].astype('string')
    df['gameDate'] = pd.to_datetime(df['gameDate'], errors='raise')
    df['numMinutes'] = pd.to_numeric(df['numMinutes'], errors='coerce')
    require(df[['personId', 'gameId', 'gameDate']].notna().all().all(), 'Missing essential identifiers')
    require(not df.duplicated(['personId', 'gameId']).any(), 'Duplicate player-game records')
    return df


def filter_participants(data):
    df = data.copy()
    comments = df['comment'].astype('string').str.strip().str.upper()
    nonparticipant = comments.str.startswith(('DNP', 'DND', 'NWT'), na=False)
    cols = ['points', 'assists', 'reboundsTotal', 'steals', 'blocks', 'fieldGoalsAttempted', 'freeThrowsAttempted', 'turnovers', 'foulsPersonal']
    evidence = df[cols].fillna(0).gt(0).any(axis=1)
    ambiguous = (df['numMinutes'].isna() | df['numMinutes'].eq(0)) & evidence
    valid = df['numMinutes'].gt(0) & ~nonparticipant & df['points'].notna() & df['points'].ge(0)
    return df.loc[valid].copy(), df.loc[ambiguous].copy()


def prepare_research_data(raw_dir=None, overwrite=False):
    """Download, select, split and export raw research data (explicit call only)."""
    directory = Path(raw_dir) if raw_dir is not None else PROJECT_ROOT / 'data/raw'
    if not overwrite and any((directory / name).exists() for name in RAW_FILES.values()):
        raise FileExistsError('Raw files already exist; choose a new directory or explicitly enable overwrite.')
    players, games = load_nba_data()
    games = select_games(games)
    splits = split_research_data(merge_player_games(players, games))
    splits['games'] = games
    directory.mkdir(parents=True, exist_ok=True)
    for key, frame in splits.items():
        frame.to_csv(directory / RAW_FILES[key], index=False)
    return {key: len(frame) for key, frame in splits.items()}
