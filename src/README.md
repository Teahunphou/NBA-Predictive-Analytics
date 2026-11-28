# Source Code

This directory contains reusable Python components for the NBA Player Points Prediction system.

## Modules

| Module | Purpose | Status |
|---|---|---|
| `__init__.py` | Python package initialization | Implemented |
| `data_loader.py` | Historical data acquisition, filtering, merging and cleaning | Implemented |
| `features.py` | Pre-game feature engineering | Planned |
| `predict.py` | Trained XGBoost prediction engine | Planned |

## Data Loader

The data loader reuses the data acquisition methodology established in Phase 2 and the data cleaning rules established in Phase 4 of the research notebook.

Features include:

- Pinned Kaggle research dataset version 561.
- Historical game filtering.
- Chronological dataset partitioning.
- Player-game record validation.
- Player participation filtering.
- Protection against accidental dataset overwriting.

## Example Usage

```python
from src.data_loader import (
    load_raw_partition,
    clean_nba_data,
    filter_participants
)

data = load_raw_partition("train")
clean_data = clean_nba_data(data)
eligible_data, ambiguous_records = filter_participants(clean_data)
```

The module can load existing historical datasets without retraining the prediction model.
