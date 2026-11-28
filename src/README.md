# Source Code

This directory contains the reusable Python modules for the NBA Player Points Prediction system.

## Modules

| Module | Description | Status |
|---|---|---|
| `__init__.py` | Python package initialization | Implemented |
| `data_loader.py` | Historical NBA data acquisition, cleaning and validation | Implemented and locally tested |
| `features.py` | Historical feature engineering for 15 pre-game predictors | Implemented and locally tested |
| `predict.py` | Trained XGBoost model loading and prediction generation | Implemented and locally tested |

## Prediction Model

- Algorithm: Tuned XGBoost
- Model artifact: `models/final_system.joblib`
- Predictive features: 15
- Minimum historical appearances: 10
- Prediction target: Player points

## Verified Historical Performance

| Metric | Result |
|---|---:|
| Test MAE | 4.6542 |
| Test RMSE | 6.0557 |
| Test R² | 0.5123 |
| Test observations | 25,650 |

## Verification

The feature engineering module reproduced the original research predictors across 121,099 observations within the specified numerical tolerance.

The prediction engine passed nine local verification tests, including historical prediction reproduction, batch inference, prediction validity and missing-feature validation.

## Development Environment

- Python 3.14.0
- scikit-learn 1.7.2
- XGBoost 3.4.1

## Development Status

The historical prediction engine is operational. Automated testing, upcoming-game prediction functionality, live data integration and the Streamlit application remain under development.
