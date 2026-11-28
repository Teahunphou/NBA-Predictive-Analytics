# NBA Player Points Prediction — Model Card

## Model Overview

- Model: Tuned XGBoost
- Task: Supervised regression
- Target: points
- Original predictors: 15
- Minimum historical appearances: 10

## Intended Use

Predict NBA player scoring performance using historical
player statistics and pre-game information.

This model is intended for educational and research use.

## Data Source

Kaggle — Historical NBA Data and Player Box Scores

https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores

## Evaluation Strategy

- Training: 2021–2024
- Validation: 2024–2025
- Testing: 2025–2026
- Five chronological cross-validation folds
- Primary evaluation metric: MAE

## Final Test Performance

| Metric | Result |
|---|---:|
| MAE | 4.6542 |
| RMSE | 6.0557 |
| R2 | 0.5123 |

## Input Features

- `previous_points`
- `points_avg_5`
- `points_avg_10`
- `numMinutes_avg_5`
- `fieldGoalsAttempted_avg_5`
- `freeThrowsAttempted_avg_5`
- `assists_avg_5`
- `reboundsTotal_avg_5`
- `points_per_minute_5`
- `shooting_efficiency_5`
- `points_std_5`
- `days_since_last_game`
- `home`
- `playerteamName`
- `opponentteamName`


## Limitations

- Predictions assume that the player participates.
- At least ten previous appearances are required.
- Injury reports and expected lineup changes are not
  explicitly incorporated.
- Exceptional scoring performances remain difficult
  to predict.
- Updated historical data is required for upcoming games.

## Research Transparency

Additional experiments were conducted in the original
academic implementation.

Final model selection was revised after the original
test evaluation. The reported test results represent
a post-hoc comparison rather than a fresh independent
holdout evaluation.

## Model Artifact

`models/final_system.joblib`

Only load serialized model files from trusted sources.

## Disclaimer

Predictions are statistical estimates and are not
guaranteed outcomes or betting recommendations.
