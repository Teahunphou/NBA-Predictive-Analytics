"""Historical feature engineering from Phase 4 of the research notebook.

Inputs are cleaned, eligible completed appearances; include earlier seasons
before generating features. The fitted model handles imputation and encoding.
"""
import numpy as np
import pandas as pd
from .data_loader import load_raw_partition, clean_nba_data, filter_participants

MIN_HISTORY = 10

numerical_features = [
    "previous_points",
    "points_avg_5",
    "points_avg_10",
    "numMinutes_avg_5",
    "fieldGoalsAttempted_avg_5",
    "freeThrowsAttempted_avg_5",
    "assists_avg_5",
    "reboundsTotal_avg_5",
    "points_per_minute_5",
    "shooting_efficiency_5",
    "points_std_5",
    "days_since_last_game"
]

binary_features = [
    "home"
]

categorical_features = [
    "playerteamName",
    "opponentteamName"
]

feature_columns = (
    numerical_features
    + binary_features
    + categorical_features
)

TARGET = "points"


FEATURE_COLUMNS = tuple(feature_columns)
METADATA_COLUMNS = ["personId", "gameId", "gameDate", "season"]


def recover_team_ids(data):

    df = data.copy()

    assert df["home"].isin([0, 1]).all()

    expected_player_id = pd.Series(
        np.where(
            df["home"].eq(1),
            df["hometeamId"],
            df["awayteamId"]
        ),
        index=df.index
    )

    expected_opponent_id = pd.Series(
        np.where(
            df["home"].eq(1),
            df["awayteamId"],
            df["hometeamId"]
        ),
        index=df.index
    )

    expected_ids = {
        "playerteamId": expected_player_id,
        "opponentteamId": expected_opponent_id
    }

    for column, expected in expected_ids.items():

        conflicts = (
            df[column].notna()
            & expected.notna()
            & df[column].ne(expected)
        )

        print(column, "conflicting IDs:", conflicts.sum())
        print(column, "missing before:", df[column].isna().sum())

        df[column] = (
            df[column]
            .fillna(expected)
            .astype("Int64")
        )

        print(column, "missing after:", df[column].isna().sum())

    return df


def create_historical_features(data):

    df = data.copy()

    df = df.sort_values(
        ["personId", "gameDate", "gameId"]
    ).reset_index(drop=True)

    assert not df.duplicated(
        ["personId", "gameDate"]
    ).any()

    players = df.groupby("personId")

    # Number of previous eligible appearances
    df["prior_games"] = players.cumcount()

    # Previous game points
    df["previous_points"] = (
        players["points"].shift(1)
    )

    # Historical scoring averages
    for window in [5, 10]:

        df[f"points_avg_{window}"] = (
            players["points"].transform(
                lambda x: x.shift(1)
                .rolling(window, min_periods=window)
                .mean()
            )
        )

    # Historical performance averages
    rolling_columns = [
        "numMinutes",
        "fieldGoalsAttempted",
        "freeThrowsAttempted",
        "fieldGoalsMade",
        "assists",
        "reboundsTotal"
    ]

    for column in rolling_columns:

        df[f"{column}_avg_5"] = (
            players[column].transform(
                lambda x: x.shift(1)
                .rolling(5, min_periods=5)
                .mean()
            )
        )

    # Historical scoring rate
    df["points_per_minute_5"] = (
        df["points_avg_5"]
        / df["numMinutes_avg_5"].replace(0, np.nan)
    )

    # Historical shooting efficiency
    df["shooting_efficiency_5"] = (
        df["fieldGoalsMade_avg_5"]
        / df["fieldGoalsAttempted_avg_5"]
        .replace(0, np.nan)
    )

    # Historical scoring consistency
    df["points_std_5"] = (
        players["points"].transform(
            lambda x: x.shift(1)
            .rolling(5, min_periods=5)
            .std()
        )
    )

    # Time since previous eligible appearance
    df["days_since_last_game"] = (
        players["gameDate"].diff()
        .dt.total_seconds() / 86400
    )

    return df


def build_research_features(raw_dir=None, include_test=False):
    """Rebuild development partitions, optionally the historical test partition.

    Earlier appearances carry across seasons. Returns raw predictors, metadata
    and target, without refitting preprocessing or writing any files.
    """
    names = ["train", "validation"] + (["test"] if include_test else [])
    seasons = {"train": ["2021-2022", "2022-2023", "2023-2024"],
               "validation": ["2024-2025"], "test": ["2025-2026"]}
    history = []
    for name in names:
        clean = clean_nba_data(load_raw_partition(name, raw_dir=raw_dir))
        eligible, _ = filter_participants(clean)
        eligible = recover_team_ids(eligible)
        if eligible.empty or not eligible["season"].isin(seasons[name]).all():
            raise ValueError(f"Invalid season partition: {name}")
        if history and history[-1]["gameDate"].max() >= eligible["gameDate"].min():
            raise ValueError("Partitions must be chronological and nonoverlapping")
        history.append(eligible)
    all_features = create_historical_features(pd.concat(history, ignore_index=True))
    all_features = all_features.loc[all_features["prior_games"].ge(MIN_HISTORY)]
    result = {}
    for name in names:
        part = all_features.loc[all_features["season"].isin(seasons[name])].copy()
        if name == "test":
            part = part.sort_values(["gameDate", "gameId", "personId"])
        result[name] = part[METADATA_COLUMNS + list(FEATURE_COLUMNS) + [TARGET]].reset_index(drop=True)
    return result
