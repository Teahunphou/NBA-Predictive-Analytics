# NBA Dataset

## Data Source

Historical NBA Data and Player Box Scores

https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores

## Dataset Overview

The original research covers five NBA regular seasons from 2021–2022 to 2025–2026.

| Component | Observations |
|---|---:|
| Original player-game records | 160,103 |
| Prepared observations | 121,099 |
| Training observations | 70,224 |
| Validation observations | 25,225 |
| Testing observations | 25,650 |

## Data Acquisition

The research notebook uses KaggleHub to obtain the historical NBA dataset.

The primary source files are:

- `PlayerStatistics.csv`
- `Games.csv`

## Data Organization

The notebook generates the following local directories during execution:

- `data/raw/` — Original partitioned research datasets.
- `data/processed/` — Model-ready datasets containing historical predictive features.

The full raw and processed datasets are not distributed through this repository.

## Research Dataset Version

The original research used version 561 of the Kaggle Historical NBA Data and Player Box Scores dataset.

The research notebook specifies this dataset version to support reproducibility of the published experiments.

Future application development may use more recent dataset versions to support upcoming-game predictions.

## Reproducibility

The reported results were obtained using a specific historical dataset snapshot. Updated versions of the source dataset may produce different results.

## Licensing

Third-party NBA data remains subject to its original licensing and redistribution conditions.
