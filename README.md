# NBA Predictive Analytics

**An end-to-end machine learning application for predicting NBA player scoring performance using historical basketball statistics.**

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-red)
![Tests](https://img.shields.io/badge/Tests-19%20Passed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

NBA Predictive Analytics is an educational and research-oriented machine learning project designed to estimate individual NBA player points using historical performance and pre-game information.

The project combines historical scoring performance, shooting opportunities, playing time and matchup information to generate statistical predictions.

It investigates whether machine learning can outperform conventional historical scoring averages and translates the research findings into a reusable prediction system and interactive Streamlit application.

The current application supports retrospective predictions for historical NBA games.

## Project Highlights

- Five NBA regular seasons of historical data
- 160,103 raw player-game observations
- 121,099 prepared observations
- 15 pre-game predictors
- Chronological training, validation and testing
- Time-aware cross-validation
- Model comparison and hyperparameter optimization
- Pretrained XGBoost prediction pipeline
- Feature importance and prediction error analysis
- Bootstrap confidence interval estimation
- Modular Python architecture
- 19 successfully executed automated tests
- Interactive Streamlit dashboard

## Application

The Streamlit application provides four interactive sections:

| Section | Description |
|---|---|
| Overview | Research objectives, dataset statistics and chronological evaluation |
| Player Prediction | Historical player and game selection with predicted and actual points |
| Model Performance | Evaluation metrics, model comparisons and confidence intervals |
| Methodology | Feature engineering, research methodology, limitations and model documentation |

The application loads the existing trained XGBoost pipeline without requiring model retraining.

## Model Performance

The final prediction model is Tuned XGBoost.

### Historical Test Performance

| Metric | 10-Game Baseline | Tuned XGBoost |
|---|---:|---:|
| MAE | 4.7141 | **4.6542** |
| RMSE | 6.1760 | **6.0557** |
| R² | 0.4927 | **0.5123** |

The final model reduced MAE by approximately 1.27% compared with the historical scoring baseline.

The 95% weekly block bootstrap confidence interval for test MAE was approximately 4.5691 to 4.7439 points.

The 95% bootstrap confidence interval for the absolute MAE improvement over the baseline was approximately 0.0397 to 0.0845 points.

The improvement is positive but practically modest.

### Validation Model Comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression (Clipped) | 4.6989 | 6.1171 | 0.5188 |
| Decision Tree | 6.7152 | 8.8738 | -0.0125 |
| Random Forest | 4.7757 | 6.1978 | 0.5061 |
| Tuned XGBoost | **4.6945** | **6.0971** | **0.5220** |

MAE is the primary evaluation metric, with RMSE and R² used as complementary measures.

## Data Source

The project uses the Historical NBA Data and Player Box Scores dataset, version 561.

[Historical NBA Data and Player Box Scores — Kaggle](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores/versions/561)

Historical player statistics and game information are used to construct predictive features.

### Dataset Partitions

| Partition | NBA Seasons | Prepared Observations |
|---|---|---:|
| Training | 2021–22 to 2023–24 | 70,224 |
| Validation | 2024–25 | 25,225 |
| Testing | 2025–26 | 25,650 |
| **Total** | **Five seasons** | **121,099** |

The dataset is partitioned chronologically to preserve the temporal ordering of basketball games.

Raw and processed datasets are excluded from the GitHub repository. Refer to `data/README.md` and the research notebook for data acquisition and preparation instructions.

Third-party data remains subject to its original licensing and distribution conditions.

## Feature Engineering

The prediction system uses 15 pre-game predictors derived from historical player performance and matchup information.

| Feature | Description |
|---|---|
| `previous_points` | Points scored in the previous appearance |
| `points_avg_5` | Average points over the previous five appearances |
| `points_avg_10` | Average points over the previous ten appearances |
| `numMinutes_avg_5` | Recent average playing time |
| `fieldGoalsAttempted_avg_5` | Recent average field goal attempts |
| `freeThrowsAttempted_avg_5` | Recent average free throw attempts |
| `assists_avg_5` | Recent average assists |
| `reboundsTotal_avg_5` | Recent average rebounds |
| `points_per_minute_5` | Recent scoring rate per minute |
| `shooting_efficiency_5` | Recent shooting efficiency |
| `points_std_5` | Recent scoring variability |
| `days_since_last_game` | Days since the previous appearance |
| `home` | Home or away indicator |
| `playerteamName` | Player's team |
| `opponentteamName` | Opposing team |

Historical statistics are shifted before rolling calculations to prevent current-game statistics from entering the predictive features.

Players must have at least ten previous eligible appearances.

## Machine Learning Methodology

The project follows an eight-phase end-to-end machine learning workflow inspired by Aurélien Géron's *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*.

1. Look at the Big Picture
2. Get the Data
3. Explore and Visualize the Data
4. Prepare the Data
5. Select a Model and Train It
6. Fine-Tune the Model
7. Analyze Errors and Draw Conclusions
8. Present and Document the Project

The final research notebook focuses on four regression algorithms:

- Linear Regression
- Decision Tree
- Random Forest
- XGBoost

The original research also investigated regularized linear models and Voting Regression.

Tuned XGBoost was selected for its strong standalone validation performance and competitive predictive accuracy.

The final model selection was revised after the original Voting Ensemble evaluation. Therefore, the revised XGBoost test results represent a post-hoc historical comparison rather than a fresh independent holdout evaluation.

## System Architecture

The application separates data processing, feature engineering, prediction and presentation into reusable components.

| Component | Responsibility |
|---|---|
| `src/data_loader.py` | Historical data acquisition, cleaning and filtering |
| `src/features.py` | Historical feature engineering |
| `models/final_system.joblib` | Trained preprocessing and XGBoost pipeline |
| `src/predict.py` | Model loading, validation and prediction |
| `app.py` | Interactive Streamlit application |
| `tests/` | Automated system verification |
| `prepare_data.py` | Automated dataset acquisition, preparation and validation |

Data processing and feature engineering produce model-ready predictors, which are passed into the pretrained prediction pipeline. The Streamlit application provides the user interface for historical inference and result visualization.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| pandas | Data processing and manipulation |
| NumPy | Numerical computation |
| scikit-learn | Preprocessing, model training and evaluation |
| XGBoost | Gradient-boosted regression |
| SciPy | Statistical computation |
| Matplotlib | Research visualization |
| Seaborn | Exploratory data visualization |
| KaggleHub | Dataset acquisition |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Altair | Interactive dashboard visualization |
| unittest | Automated testing |
| Jupyter Notebook | Machine learning experimentation |
| GitHub | Source code management and documentation |

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Teahunphou/NBA-Predictive-Analytics.git
cd NBA-Predictive-Analytics
```

### 2. Create a Virtual Environment

The original development and testing environment uses Python 3.14.0.

```bash
python3.14 -m venv .venv
```

On Windows, use:

```powershell
py -3.14 -m venv .venv
```

### 3. Activate the Virtual Environment

On macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The pretrained model was created using scikit-learn 1.7.2 and XGBoost 3.4.1. Matching library versions are important when loading the serialized pipeline.

Only load serialized model artifacts from trusted sources.

### 5. Prepare the Historical Data

Run the automated data preparation script from the
project root:

```bash
python prepare_data.py
```

The script is designed to:

- Acquire Kaggle dataset version 561 when required.
- Reuse existing raw datasets.
- Clean and filter historical player statistics.
- Generate the 15 pre-game predictors.
- Create the training, validation and testing datasets.
- Verify dataset sizes and existing processed files.
- Protect existing datasets against accidental overwriting.

No model retraining is required.

Raw and processed datasets are intentionally excluded
from the GitHub repository and generated locally.

Dataset acquisition depends on Kaggle availability,
network access and applicable dataset permissions.

## Running the Application

After installing the dependencies and preparing the required historical datasets, launch the Streamlit application from the project root:

```bash
python -m streamlit run app.py
```

Open the following address in your browser:

http://localhost:8501

Navigate to Player Prediction, select an eligible player and historical game, and generate a prediction.

The application runs locally. A publicly hosted deployment is not currently provided.

## Example Prediction

A historical demonstration uses Kevin Durant's game against the Oklahoma City Thunder on October 21, 2025.

| Attribute | Result |
|---|---|
| Player | Kevin Durant |
| Team | Houston Rockets |
| Opponent | Oklahoma City Thunder |
| Game date | October 21, 2025 |
| Model | Tuned XGBoost |
| Predicted points | 20.35 |
| Actual points | 23 |
| Absolute error | 2.65 |

The prediction uses historical pre-game features. Actual points are used only for retrospective evaluation and are not supplied as a model predictor.

This example was successfully reproduced using both the standalone prediction engine and the Streamlit application.

## Automated Testing

The project includes automated unit and research integration tests covering data processing, feature engineering and model inference.

| Test Module | Tests | Status |
|---|---:|---|
| `test_data_loader.py` | 6 | Passed |
| `test_features.py` | 5 | Passed |
| `test_predict.py` | 8 | Passed |
| **Total** | **19** | **Passed** |

Testing covers:

- Historical dataset counts and chronological partitions
- Data cleaning and duplicate detection
- Player participation rules
- Historical feature parity
- Rolling feature calculations
- Selected data leakage safeguards
- Player history isolation
- Model metadata and feature ordering
- Single and batch prediction consistency
- Prediction validity and non-negative clipping
- Invalid and missing input handling
- Reproduction of historical test performance

Run the automated tests from the project root:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

All 19 tests passed in the original development environment with the required local research datasets.

The feature engineering module reproduced the original research predictors across 121,099 observations within the specified numerical tolerance.

The prediction engine reproduced all 25,650 historical test predictions and the reported evaluation metrics to four decimal places.

## Repository Structure

```text
NBA-Predictive-Analytics/
├── data/
│   └── README.md
├── docs/
│   └── methodology.md
├── models/
│   ├── final_system.joblib
│   ├── model_card.md
│   └── README.md
├── notebooks/
│   ├── NBA_Player_Points_Prediction.ipynb
│   └── README.md
├── results/
│   ├── phase5/
│   ├── phase6/
│   ├── phase7/
│   ├── phase8/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── features.py
│   ├── predict.py
│   └── README.md
├── tests/
│   ├── test_data_loader.py
│   ├── test_features.py
│   ├── test_predict.py
│   └── README.md
├── .gitignore
├── app.py
├── LICENSE
├── README.md
├── requirements.txt
└── python_version.txt
```

## Limitations

- Predictions are conditional on player participation.
- At least ten prior eligible appearances are required.
- Injuries and expected lineup changes are not explicitly modeled.
- Actual future playing time is unknown.
- Exceptional scoring performances remain difficult to predict.
- The improvement over historical scoring averages is modest.
- The final XGBoost test evaluation is a post-hoc comparison.
- Historical evaluation does not establish live prediction performance.
- Upcoming-game predictions require updated data and additional feature generation functionality.
- Aggregate bootstrap confidence intervals do not represent individual game prediction intervals.
- Independent installation and public deployment validation remain outstanding.

## Roadmap

### Completed Development

- [x] End-to-end machine learning research
- [x] Exploratory data analysis
- [x] Historical feature engineering
- [x] Regression model comparison
- [x] Hyperparameter optimization
- [x] Prediction error analysis
- [x] Model serialization
- [x] GitHub repository organization
- [x] Reusable data loading module
- [x] Reusable feature engineering module
- [x] Standalone prediction engine
- [x] Automated testing
- [x] Interactive Streamlit application
- [x] Local historical prediction verification

### Future Enhancements

- [ ] Public web application deployment
- [ ] Automated historical data updates
- [ ] Upcoming-game prediction functionality
- [ ] Live NBA data integration
- [ ] Injury and player availability information
- [ ] Expected playing time estimation
- [ ] Additional prediction targets: rebounds and assists
- [ ] Continuous integration and automated testing workflows
- [ ] Model monitoring and periodic retraining

## Development Status

The machine learning research workflow, trained XGBoost pipeline, reusable Python modules, automated testing suite and interactive Streamlit application have been implemented and successfully exercised in the local development environment.

The project currently functions as a locally executable end-to-end historical NBA player points prediction system.

Public hosting, live data integration and upcoming-game prediction functionality are planned as future enhancements.

## Contributors

- Aiden Phillips
- Teahun Phou
- Ethan Whitesell
- Will Self

Originally developed for DTSC 3601: Data Science Studio 3 — Predictive Analysis & Their Impacts.

## License

Project source code is licensed under the MIT License. See [LICENSE](LICENSE) for details.

Third-party NBA data remains subject to its original licensing and distribution conditions.

## Disclaimer

This project is intended for educational and research purposes. Predictions are uncertain statistical estimates and are not guaranteed outcomes or betting recommendations.
