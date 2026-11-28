# Automated Testing

This directory contains the planned automated tests for the NBA Player Points Prediction system.

## Testing Strategy

- Validate historical data loading.
- Verify all 15 predictive features.
- Check that feature engineering prevents data leakage.
- Verify trained model loading.
- Validate prediction inputs and outputs.
- Compare reusable module predictions against research notebook results.
- Test missing data and insufficient player history.

## Planned Test Files

- `test_data_loader.py`
- `test_features.py`
- `test_predict.py`

Automated tests will be implemented alongside the reusable Python modules.
