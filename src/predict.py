"""Inference with the frozen NBA points regression pipeline.

Only load trusted joblib files. Inputs must already contain the historical
features from src.features; this module does not train or download data.
"""
from pathlib import Path
from collections.abc import Mapping
import joblib
import numpy as np
import pandas as pd
from .features import FEATURE_COLUMNS, MIN_HISTORY, TARGET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / 'models' / 'final_system.joblib'


def _validate_system(system):
    if not isinstance(system, dict):
        raise ValueError('Expected a saved model configuration dictionary.')
    required = {'model_name', 'model', 'feature_columns', 'target',
                'min_history', 'clip_nonnegative'}
    if required - system.keys():
        raise ValueError(f'Missing model metadata: {sorted(required - system.keys())}')
    if system['model_name'] != 'Tuned XGBoost':
        raise ValueError('Unexpected model name.')
    if tuple(system['feature_columns']) != tuple(FEATURE_COLUMNS):
        raise ValueError('Saved model feature schema differs from src.features.')
    if system['target'] != TARGET or system['min_history'] != MIN_HISTORY:
        raise ValueError('Saved target or history requirement differs from src.features.')
    if not callable(getattr(system['model'], 'predict', None)):
        raise ValueError('Saved estimator does not support prediction.')
    fitted_columns = getattr(system['model'], 'feature_names_in_', None)
    if fitted_columns is not None and tuple(fitted_columns) != tuple(FEATURE_COLUMNS):
        raise ValueError('Fitted pipeline feature schema differs from model metadata.')
    return system


def load_model(model_path=None):
    """Load and validate a trusted frozen model artifact."""
    path = MODEL_PATH if model_path is None else Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f'Model file not found: {path}')
    return _validate_system(joblib.load(path))


def predict_player_points(player_features, system=None):
    """Predict one or more eligible appearances from precomputed features.

    Accepts a mapping for one row or a pandas DataFrame for multiple rows.
    Extra metadata and actual points are excluded. Missing values are handled
    by the fitted preprocessing pipeline, as in the research notebook.
    Eligibility and pre-game availability must be established upstream.
    """
    system = load_model() if system is None else _validate_system(system)
    if isinstance(player_features, Mapping):
        player_features = pd.DataFrame([dict(player_features)])
    if not isinstance(player_features, pd.DataFrame):
        raise TypeError('Provide a feature dictionary or pandas DataFrame.')
    if player_features.empty or not player_features.columns.is_unique:
        raise ValueError('Input must contain rows and unique column names.')
    columns = list(system['feature_columns'])
    missing = set(columns) - set(player_features.columns)
    if missing:
        raise ValueError(f'Missing predictors: {sorted(missing)}')
    X = player_features[columns].copy()
    predictions = np.asarray(system['model'].predict(X), dtype=float)
    if predictions.shape != (len(X),) or not np.isfinite(predictions).all():
        raise ValueError('Invalid predictions.')
    if system['clip_nonnegative']:
        predictions = np.maximum(predictions, 0)
    return predictions


def historical_demo(player_name='Kevin Durant', game_date='2025-10-21', system=None):
    """Reproduce the notebook's historical test-set demonstration."""
    data = pd.read_csv(PROJECT_ROOT / 'data/processed/nba_test.csv',
                       dtype={'personId': 'Int64', 'gameId': 'string'},
                       parse_dates=['gameDate'])
    names = pd.read_csv(PROJECT_ROOT / 'data/raw/nba_test_2025_2026.csv',
                        usecols=['personId', 'firstName', 'lastName'],
                        dtype={'personId': 'Int64'})
    names = names.drop_duplicates('personId').copy()
    names['Player'] = names['firstName'] + ' ' + names['lastName']
    data = data.merge(names[['personId', 'Player']], on='personId',
                      how='left', validate='many_to_one')
    day = pd.Timestamp(game_date).strftime('%Y-%m-%d')
    rows = data.loc[data['Player'].eq(player_name) &
                    data['gameDate'].dt.strftime('%Y-%m-%d').eq(day)]
    if len(rows) != 1:
        raise ValueError(f'Expected one historical game for {player_name} on {day}; found {len(rows)}.')
    row = rows.iloc[0]
    prediction = float(predict_player_points(rows, system=system)[0])
    actual = float(row['points'])
    return {'Player': player_name, 'Game date': day,
            'Team': row['playerteamName'], 'Opponent': row['opponentteamName'],
            'Predicted points': prediction, 'Actual points': actual,
            'Absolute error': abs(actual - prediction)}


if __name__ == '__main__':
    system = load_model()
    print('Final model:', system['model_name'])
    print('Model type:', type(system['model']).__name__)
    print('Number of predictors:', len(system['feature_columns']))
    for key, value in historical_demo(system=system).items():
        print(f'{key}: {value:.2f}' if isinstance(value, float) else f'{key}: {value}')
