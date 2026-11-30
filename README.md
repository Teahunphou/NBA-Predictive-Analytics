# NBA Predictive Analytics

An end-to-end machine learning project that estimates NBA player points using historical performance and pre-game statistics. Includes a pretrained XGBoost model, an interactive Streamlit dashboard, and an optional AWS serverless prediction API.

![Python](https://img.shields.io/badge/Python-3.14-blue) ![Model](https://img.shields.io/badge/Model-XGBoost-orange) ![Streamlit](https://img.shields.io/badge/App-Streamlit-red) ![Tests](https://img.shields.io/badge/Tests-19%20Passed-brightgreen) ![License](https://img.shields.io/badge/License-MIT-green)

## Quick Start — Choose One of Three Methods

All three methods use the same pretrained Tuned XGBoost model. No retraining is required. Choose **one** method; you do not need to complete all three.

| Method | Interface | AWS access | Local historical data |
|---|---|---|---|
| [1. Local Streamlit Dashboard](#method-1--local-streamlit-dashboard-recommended) | Interactive dashboard | No | Yes |
| [2. AWS Streamlit Dashboard](#method-2--aws-streamlit-dashboard) | Interactive dashboard | Yes | Yes |
| [3. Direct AWS API](#method-3--direct-aws-api) | Terminal / API client | Yes | No |

**First-time users:** choose Method 1. **Authorized AWS collaborators:** choose Method 2 for a dashboard or Method 3 for direct API requests.

## Method 1 — Local Streamlit Dashboard (Recommended)

**Recommended for first-time users. No AWS account or model retraining required.** The trained model is already included in `models/final_system.joblib`.

### 1. Install the prerequisites

- [Python 3.14.0](https://www.python.org/downloads/release/python-3140/) (the original development environment)
- [Git](https://git-scm.com/downloads)
- An internet connection for installing packages and downloading historical data from Kaggle

Open PowerShell on Windows or Terminal on macOS/Linux. VS Code is optional.

### 2. Clone the repository

```bash
git clone https://github.com/Teahunphou/NBA-Predictive-Analytics.git
cd NBA-Predictive-Analytics
```

### 3. Set up Python and install dependencies

**Windows (PowerShell)**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS/Linux**

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

These commands use the virtual environment directly, so activation is not required. Keep the pinned dependencies, especially scikit-learn 1.7.2 and XGBoost 3.4.1, to match the saved model.

### 4. Download and prepare the NBA data

**Windows**

```powershell
.\.venv\Scripts\python.exe prepare_data.py
```

**macOS/Linux**

```bash
.venv/bin/python prepare_data.py
```

The script downloads Kaggle dataset version 561, prepares the historical features, and validates the resulting 121,099 observations. Raw and processed CSV files are not distributed with this repository. Dataset access is subject to Kaggle availability and permissions.

Continue after you see `DATA PREPARATION COMPLETE`. The preparation script may suggest `app.py`; use `app_local.py` instead for local inference.

### 5. Launch the application

**Windows**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app_local.py
```

**macOS/Linux**

```bash
.venv/bin/python -m streamlit run app_local.py
```

Open [http://localhost:8501](http://localhost:8501) while Streamlit is running.

### 6. Make your first prediction

1. Select **Player Prediction** in the sidebar.
2. Choose **Kevin Durant** (ID 201142).
3. Select the historical game on **2025-10-21**, Rockets vs. Thunder.
4. Click **Generate prediction**.

Previously verified result:

| Output | Points |
|---|---:|
| Predicted points | 20.35 |
| Actual points | 23.00 |
| Absolute error | 2.65 |

The model uses only historical pre-game predictors. Actual points are shown for comparison, not used as an input.

To stop the application, press `Ctrl+C` in your terminal. On subsequent launches, repeat Step 5 from the repository directory; you do not need to download the data or install packages again if your environment and files are intact.

## Method 2 — AWS Streamlit Dashboard

This dashboard runs on your computer, but prediction inference runs in AWS SageMaker Serverless through API Gateway and Lambda.

### 1. Set up the project

Complete **Steps 1–4 of Method 1** (install Python and Git, clone, install dependencies, and prepare data). Do not launch `app_local.py`.

### 2. Authenticate with AWS

Request an authorized AWS identity with `execute-api:Invoke` permission for `POST /predict` from the project maintainers. Install [AWS CLI v2](https://aws.amazon.com/cli/) if required by your authentication workflow. Follow your administrator's instructions. For an identity configured for browser login:

```bash
aws login --region us-east-2
aws sts get-caller-identity --region us-east-2
```

Set `AWS_PROFILE` if using a named profile. Identity verification alone does not grant API permission. Never share access keys.

### 3. Launch the AWS dashboard

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS/Linux**

```bash
.venv/bin/python -m streamlit run app.py
```

### 4. Generate a prediction

Open [http://localhost:8501](http://localhost:8501), select **Player Prediction**, choose Kevin Durant and the game on `2025-10-21`, then click **Generate prediction**. A successful request displays the prediction from AWS. There is no automatic local fallback.

## Method 3 — Direct AWS API

Use the existing API client without Streamlit, local datasets, or local model inference. Authorized AWS access is required.

### 1. Clone the repository and create an environment

Install Python 3.14 and Git, then run:

```bash
git clone https://github.com/Teahunphou/NBA-Predictive-Analytics.git
cd NBA-Predictive-Analytics
```

Skip cloning if you already have the repository. If you already created the virtual environment in Method 1, reuse it.

**Windows (PowerShell)**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "boto3[crt]==1.44.13" requests==2.32.5
```

**macOS/Linux**

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install "boto3[crt]==1.44.13" requests==2.32.5
```

You do not need to run `prepare_data.py` or install the full machine learning requirements.

### 2. Authenticate with AWS

Follow **Step 2 of Method 2** to obtain and configure authorized credentials.

### 3. Run the API client

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe aws/predict_nba.py
```

**macOS/Linux**

```bash
.venv/bin/python aws/predict_nba.py
```

### 4. Enter player and game information

```text
Player ID: 201142
Game date: 2025-10-21
```

Previously verified output: Kevin Durant, Rockets vs. Thunder, predicted points **20.35**, actual points **23**, absolute error **2.65**. The client returns the API response as JSON.

**API details:** `POST https://enictbb2dh.execute-api.us-east-2.amazonaws.com/predict`, region `us-east-2`, AWS IAM / Signature Version 4. See the [API reference](docs/api_reference.md) for integration details.

Both AWS methods depend on an active deployment and may incur charges for the deploying account. Neither Streamlit dashboard is currently a publicly hosted website.

## Troubleshooting

| Problem | What to do |
|---|---|
| Python 3.14 command not found | Install Python 3.14 and verify `py -3.14 --version` (Windows) or `python3.14 --version` (macOS/Linux). |
| ModuleNotFoundError | Repeat the dependency installation step for your chosen method and use the virtual environment's Python executable. |
| Historical data could not be loaded | Run Method 1, Step 4 successfully before starting Streamlit. |
| Kaggle download or row-count error | Check network access and access to dataset version 561. Do not substitute a newer dataset or bypass validation. |
| Model loading fails | Confirm `models/final_system.joblib` exists and the pinned dependencies installed successfully. |
| AWS credentials unavailable / HTTP 403 | Use `app_local.py` unless you have authorized AWS access. |
| Browser cannot connect | Keep the Streamlit process running and use the Local URL printed in your terminal. |

## Model Performance

The final model is **Tuned XGBoost**, using 15 pre-game predictors. MAE is the primary evaluation metric.

| Historical test metric | 10-game scoring baseline | Tuned XGBoost |
|---|---:|---:|
| MAE | 4.7141 | **4.6542** |
| RMSE | 6.1760 | **6.0557** |
| R² | 0.4927 | **0.5123** |

The model reduced MAE by approximately 1.27%. The 95% weekly block bootstrap interval for test MAE was 4.5691–4.7439 points; the interval for absolute MAE improvement was 0.0397–0.0845 points. The improvement is positive but modest.

| Validation model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression (Clipped) | 4.6989 | 6.1171 | 0.5188 |
| Decision Tree | 6.7152 | 8.8738 | -0.0125 |
| Random Forest | 4.7757 | 6.1978 | 0.5061 |
| Tuned XGBoost | **4.6945** | **6.0971** | **0.5220** |

**Evaluation caveat:** Final model selection was revised after the original Voting Ensemble test evaluation. The reported XGBoost test results are a post-hoc historical comparison, not a fresh independent holdout evaluation.

## Data and Methodology

Source: [Historical NBA Data and Player Box Scores — Kaggle, version 561](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores/versions/561).

| Partition | NBA seasons | Prepared observations |
|---|---|---:|
| Training | 2021–22 to 2023–24 | 70,224 |
| Validation | 2024–25 | 25,225 |
| Testing | 2025–26 | 25,650 |
| Total | Five seasons | 121,099 |

The original dataset contains 160,103 raw player-game observations in the research partitions. The project uses chronological splits, time-aware cross-validation, hyperparameter optimization, error analysis, and shifted historical rolling statistics to reduce leakage risk. At least ten prior eligible appearances are required.

The 15 predictors cover previous scoring, five- and ten-game scoring averages, recent minutes, shooting attempts, assists, rebounds, scoring efficiency, variability, rest time, home/away status and team matchup.

See the [research notebook](notebooks/NBA_Player_Points_Prediction.ipynb), [methodology](docs/methodology.md), [data documentation](data/README.md) and [model card](models/model_card.md) for further details.

## System Architecture

```mermaid
flowchart TD
    D[Kaggle historical data] --> P[Data preparation and feature engineering]
    P --> H[Historical game CSVs]
    H --> L[Local Streamlit dashboard]
    M[Saved XGBoost pipeline] --> L
    H --> C[AWS-backed Streamlit dashboard]
    C --> A[Authenticated API Gateway]
    A --> F[Lambda]
    F --> Q[Athena and S3]
    F --> S[SageMaker Serverless]
    Q --> F
    S --> F
```

## Repository Structure

```text
NBA-Predictive-Analytics/
├── app_local.py       # Local dashboard — start here
├── app.py             # AWS-backed dashboard
├── prepare_data.py    # Download and prepare historical data
├── requirements.txt  # Pinned dependencies
├── python_version.txt
├── models/           # Saved model and model card
├── src/              # Data, features and prediction modules
├── data/             # Data documentation and locally generated files
├── notebooks/        # Research notebook
├── results/          # Recorded research results
├── tests/            # Automated tests
├── aws/              # Cloud deployment and API client
├── docs/             # Technical documentation
└── LICENSE
```

## Testing and Reproducibility

After preparing the data, run from the project root using the activated environment:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The documented November 28, 2026 fresh-clone verification reported **19/19 machine learning tests and 5/5 AWS API integration checks passed**, reproduced 121,099 prepared observations, and reproduced the 25,650 historical test predictions and reported metrics. Independent external-user AWS onboarding has not yet been fully verified.

## Limitations and Future Work

- Historical game predictions only; upcoming-game forecasting is not supported.
- Predictions assume participation and sufficient player history.
- Injuries, lineup changes and expected playing time are not explicitly modeled.
- Improvement over historical scoring averages is modest; aggregate confidence intervals are not individual prediction intervals.
- Public website hosting, live data integration, continuous integration and model monitoring remain future work.

## Contributors

Aiden Phillips · Teahun Phou · Ethan Whitesell · Will Self

Originally developed for DTSC 3601: Data Science Studio 3 — Predictive Analysis & Their Impacts.

## License and Disclaimer

Source code is licensed under the [MIT License](LICENSE). Third-party NBA data remains subject to its original licensing and redistribution conditions. This project is for educational and research purposes, not guaranteed outcomes or betting recommendations.
