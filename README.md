# NBA Predictive Analytics

**An end-to-end machine learning project for predicting NBA player scoring performance using historical basketball statistics.**

![Python](https://img.shields.io/badge/Python-3-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

NBA Predictive Analytics is an educational and research-oriented machine learning project designed to predict how many points an NBA player will score in their next game.

The project combines historical player performance, shooting opportunities, playing time and matchup information to generate statistical predictions.

It also investigates whether machine learning can outperform conventional historical scoring averages.

## Project Highlights

- Five NBA regular seasons of historical data
- 160,103 raw player-game observations
- 121,099 prepared observations
- 15 pre-game predictors
- Chronological training, validation and testing
- Hyperparameter optimization
- Pretrained XGBoost prediction pipeline
- Feature importance and prediction error analysis
- Bootstrap confidence interval estimation

## Model Performance

The final model is Tuned XGBoost.

| Metric | 10-Game Baseline | Tuned XGBoost |
|---|---:|---:|
| MAE | 4.7141 | 4.6542 |
| RMSE | 6.1760 | 6.0557 |
| R² | 0.4927 | 0.5123 |

The final model reduced MAE by approximately 1.27% compared with the historical scoring baseline.

The 95% bootstrap confidence interval for the absolute MAE improvement was approximately 0.0397 to 0.0845 points.

The improvement is positive but practically modest.

## Data Source

Historical NBA Data and Player Box Scores:

https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores

The project uses historical player statistics and game information to construct predictive features.

Training: 2021–2024

Validation: 2024–2025

Testing: 2025–2026

Raw data is subject to its original source's licensing and distribution conditions.

## Machine Learning Methodology

The project follows an eight-phase end-to-end machine learning workflow inspired by Aurélien Géron's Hands-On Machine Learning.

1. Look at the Big Picture
2. Get the Data
3. Explore and Visualize the Data
4. Prepare the Data
5. Select a Model and Train It
6. Fine-Tune the Model
7. Analyze Errors and Draw Conclusions
8. Present and Document the Project

The evaluated algorithms include Linear Regression, Decision Tree, Random Forest, regularized linear models, XGBoost and Voting Regression.

Tuned XGBoost was selected for its strong standalone validation performance and competitive predictive accuracy.

The final model selection was revised after the original Voting Ensemble evaluation. The revised test results therefore represent a post-hoc comparison rather than a fresh independent holdout evaluation.

## Installation

Clone the repository:

```bash
git clone https://github.com/Teahunphou/NBA-Predictive-Analytics.git
cd NBA-Predictive-Analytics
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Getting Started

The research notebook documents data collection, feature engineering, model training, optimization and evaluation.

The pretrained model is stored in `models/final_system.joblib`.

To generate predictions, provide the required 15 features in a pandas DataFrame using the same feature engineering methodology applied during training.

Predictions are conditional on the player participating in the game and having at least ten previous appearances.

## Example Prediction

A historical demonstration used Kevin Durant's matchup against the Oklahoma City Thunder on October 21, 2025.

The example illustrates how recent player statistics can be transformed into a next-game points prediction.

Historical prediction demonstrations and experimental results are included in the project notebook.

## Limitations

- Predictions are conditional on player participation.
- At least ten prior appearances are required.
- Injuries and expected lineup changes are not explicitly modeled.
- Actual future playing time is unknown.
- Exceptional scoring performances remain difficult to predict.
- The improvement over historical scoring averages is modest.
- Upcoming-game predictions require updated historical data.

## Roadmap

- Reusable Python prediction modules
- Interactive Streamlit application
- Automated historical data updates
- Injury and player availability information
- Expected playing time estimation
- Additional targets: rebounds and assists
- Model monitoring and automated testing
  
## Repository Structure

| Directory or File | Description |
|---|---|
| `notebooks/` | Complete machine learning research notebook |
| `models/` | Trained XGBoost pipeline and model documentation |
| `data/` | Dataset source and acquisition instructions |
| `docs/` | Machine learning methodology |
| `results/` | Selected experimental results |
| `requirements.txt` | Python dependencies |
| `python_version.txt` | Research Python environment |
| `LICENSE` | Project source code license |

## Development Status

The machine learning research workflow and trained XGBoost prediction system have been developed.

Reusable Python modules, automated testing, live data integration and an interactive prediction application are planned for future development.

## Contributors

- Aiden Phillips
- Teahun Phou
- Ethan Whitesell
- Will Self

Originally developed for DTSC 3601: Data Science Studio 3 — Predictive Analysis & Their Impacts.

## License

Project source code is licensed under the MIT License. See LICENSE for details.

Third-party NBA data remains subject to its original licensing conditions.

## Disclaimer

This project is intended for educational and research purposes. Predictions are statistical estimates and are not guaranteed outcomes or betting recommendations.
