
# Trained Machine Learning Models

This directory contains the final trained prediction system for NBA player points prediction.

## Model Files

| File | Description |
|---|---|
| `final_system.joblib` | Trained XGBoost pipeline and prediction configuration |
| `model_card.md` | Model documentation, evaluation results and limitations |

## Model Configuration

- Algorithm: Tuned XGBoost
- Learning task: Supervised regression
- Prediction target: NBA player points
- Predictive features: 15
- Minimum historical appearances: 10

The prediction system includes the preprocessing pipeline required to transform input features.

Only load serialized model artifacts from trusted sources.
