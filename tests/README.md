# Automated Testing

Run from the repository root using the Python environment that trained the saved model (Python 3.14.0, scikit-learn 1.7.2, XGBoost 3.4.1). On the original Mac:

```bash
/usr/local/bin/python3.14 -m unittest discover -s tests -p 'test_*.py' -v
```

The suite uses Python's built-in unittest runner (no additional test framework). It contains 19 test methods across three files:

- `test_data_loader.py`: filtering, validation, overwrite protection and historical counts.
- `test_features.py`: rolling formulas, player isolation, current/future-stat leakage checks and historical feature parity.
- `test_predict.py`: input validation, clipping, feature order, and frozen-model inference regression.

The full suite requires the pinned research raw partitions under `data/raw/`, the original model-ready `nba_train.csv`, `nba_validation.csv` and `nba_test.csv` under `data/processed/`, and the trusted `models/final_system.joblib` artifact. Obtain or regenerate these locally according to the dataset documentation. Never load untrusted joblib artifacts. Tests intentionally fail if required local research files are missing; they do not download data, retrain the model, or rewrite research outputs.

Synthetic tests check selected temporal leakage properties, not every possible leakage pathway. Historical metrics are regression checks against the previously reported evaluation, not a new independent holdout. Live-data ingestion and upcoming-game feature generation are outside the current suite.

The test runner is included with Python; the project's existing runtime dependencies are still required.
