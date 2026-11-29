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


## AWS Serverless Deployment

The trained Tuned XGBoost pipeline is deployed using
AWS SageMaker Serverless Inference.

| Component | Configuration |
|---|---|
| AWS region | us-east-2 (Ohio) |
| Inference endpoint | nba-xgboost-serverless |
| Inference memory | 3,072 MB |
| Maximum concurrency | 1 |
| Provisioned concurrency | None |
| Model storage | Amazon S3 |
| Container registry | Amazon ECR |
| Historical feature retrieval | Amazon Athena |
| Request orchestration | AWS Lambda |
| API access | Amazon API Gateway |
| Authentication | AWS IAM / SigV4 |

The default Streamlit application sends authenticated
prediction requests to the AWS backend.

An alternative local application loads the same trained
model without requiring AWS access.

Model training was performed separately in the research
environment. No retraining is required for inference.

## Deployment Verification

Final system testing was conducted on November 28, 2026,
following a fresh GitHub installation.

| Verification | Result |
|---|---|
| Prepared observations reproduced | 121,099 |
| Data loader tests | 6/6 passed |
| Feature engineering tests | 5/5 passed |
| Prediction tests | 8/8 passed |
| API integration and security checks | 5/5 passed |
| Total tests | 24/24 passed |

### Verified Historical Prediction

| Attribute | Result |
|---|---|
| Player | Kevin Durant |
| Game date | October 21, 2025 |
| Predicted points | 20.35 |
| Actual points | 23.00 |
| Absolute error | 2.65 |
| Inference | AWS SageMaker Serverless |

## Operational Limitations

- The deployed API supports eligible historical games.
- Upcoming-game forecasting is not implemented.
- Live NBA data ingestion is not implemented.
- The Streamlit frontend runs locally.
- AWS inference requires authorized credentials.
- Serverless cold starts may increase response latency.
- AWS usage may incur charges.
- Public website deployment is intentionally deferred.
- Individual prediction uncertainty intervals are not provided.
- Automated API checks do not constitute a comprehensive security audit.

## Disclaimer

Predictions are statistical estimates and are not
guaranteed outcomes or betting recommendations.
