# NBA Predictive Analytics

**An end-to-end machine learning application for predicting NBA player scoring performance using historical basketball statistics.**

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-red)
![Tests](https://img.shields.io/badge/Tests-19%20Passed-brightgreen)
![AWS](https://img.shields.io/badge/AWS-Serverless%20Inference-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

NBA Predictive Analytics is an educational and research-oriented machine learning project designed to estimate individual NBA player points using historical performance and pre-game information.

The project combines historical scoring performance, shooting opportunities, playing time and matchup information to generate statistical predictions.

It investigates whether machine learning can outperform conventional historical scoring averages and translates the research findings into a reusable prediction system and interactive Streamlit application.

The current application supports retrospective predictions for historical NBA games. The default Streamlit dashboard invokes an authenticated AWS serverless prediction backend; an alternative local dashboard preserves independent research reproducibility.


## Quick Start

Choose the method that best fits your needs.

| Usage Method | Best For | AWS Access Required |
|---|---|---|
| [Local Dashboard](#option-b--local-research-inference-no-aws-account-required) | Students and researchers | No |
| [AWS Serverless Dashboard](#option-a--aws-serverless-inference-default) | Professors and authorized collaborators | Yes |
| [Direct API Access](#quick-start--direct-api-access-for-new-users) | Developers and independent applications | Yes |
| [API Reference](docs/api_reference.md) | Technical integration | Yes, for execution |
| [Demonstration Guide](docs/demo_guide.md) | Academic evaluation | Yes, for AWS demonstration |

No model retraining is required for any of the three
prediction methods.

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
- Verified AWS serverless inference using API Gateway, Lambda, Athena, S3 and SageMaker

## Application

The Streamlit application provides four interactive sections:

| Section | Description |
|---|---|
| Overview | Research objectives, dataset statistics and chronological evaluation |
| Player Prediction | Historical player and game selection with predicted and actual points |
| Model Performance | Evaluation metrics, model comparisons and confidence intervals |
| Methodology | Feature engineering, research methodology, limitations and model documentation |

Both modes reuse the existing trained XGBoost pipeline without retraining. `app.py` invokes AWS for inference; `app_local.py` loads the pipeline locally without AWS access.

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
| `app.py` | Default Streamlit application with AWS serverless inference |
| `app_local.py` | Standalone local Streamlit application |
| `tests/` | Automated system verification |
| `prepare_data.py` | Automated dataset acquisition, preparation and validation |

### AWS serverless inference (default)

```mermaid
flowchart TD
    UI[Local Streamlit dashboard] -->|Signed HTTPS POST| API[Amazon API Gateway]
    API --> L[AWS Lambda]
    L -->|SQL query| A[Amazon Athena]
    A -->|Read historical predictors| S[Amazon S3]
    L -->|Invoke with pre-game predictors| SM[Amazon SageMaker Serverless]
    E[Amazon ECR] -. Inference image .-> SM
    S -. Model artifact .-> SM
    SM -->|Prediction| L
    L -->|JSON response| API
    API --> UI
```

| AWS component | Responsibility |
|---|---|
| S3 | Private processed datasets, model artifact and Athena query results |
| Athena | Query historical player-game predictors |
| ECR | Store the custom inference container image |
| SageMaker Serverless | Execute the frozen Tuned XGBoost pipeline on demand |
| Lambda | Validate inputs, query Athena, invoke SageMaker and format results |
| API Gateway | IAM-authenticated HTTPS prediction endpoint |

The deployed backend is in `us-east-2` (Ohio). The verified SageMaker endpoint uses 3,072 MB of memory, maximum concurrency 1 and no provisioned concurrency. Lambda coordinates Athena and SageMaker; Athena does not invoke SageMaker directly.

The frontend runs locally and reads prepared CSVs for player/game selection, predictor display and response consistency checks. Only the player ID and game date are sent in the prediction request. Model inference and backend feature retrieval are performed in AWS, without a local model fallback. Training and historical dataset preparation were performed separately in the research environment.

### Local research mode

`app_local.py` uses the same prepared data and serialized pipeline on the user's computer. It does not call AWS.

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
| Boto3 / Botocore | AWS credentials and SigV4 request signing |
| Requests | HTTPS prediction requests |
| Docker / Amazon ECR | Inference container packaging and storage |
| Amazon S3 / Athena | Cloud historical data storage and retrieval |
| AWS Lambda / API Gateway | Serverless request orchestration and API |
| Amazon SageMaker Serverless | On-demand model inference |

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

### Option A — AWS serverless inference (default)

Complete the installation and data preparation steps above. Install the [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) if your chosen authentication workflow requires it.

Access to the deployed API requires an authorized AWS identity with `execute-api:Invoke` permission for `POST /predict`. Contact the project maintainers for access; cloning this repository does not grant AWS permission. Use temporary, least-privilege credentials, never root credentials or shared access keys.

Configure your authorized AWS profile using your administrator's login instructions. For an identity configured for AWS CLI browser login, for example:

```bash
aws login --region us-east-2
aws sts get-caller-identity --region us-east-2
```

If using a named profile, set `AWS_PROFILE` to that profile before launching Streamlit. The application uses the standard Boto3 credential provider chain. Identity verification alone does not grant API invocation permission.

```bash
python -m streamlit run app.py
```

Open http://localhost:8501, select Player Prediction, choose an eligible player and historical game, and click Generate prediction. The app sends a signed request to AWS and displays the returned prediction. AWS authentication failures or API errors are reported rather than falling back to local inference.

### Option B — Local research inference (no AWS account required)

After installation and data preparation, run:

```bash
python -m streamlit run app_local.py
```

Open http://localhost:8501 and use the same player and game selection workflow. This version loads the pretrained model locally.

Neither option is a publicly hosted website. The AWS inference service may incur charges for the deploying account, and availability depends on the maintainers keeping the resources active.


## Prediction API

The deployed prediction API provides authenticated access
to the trained Tuned XGBoost model.

| Property | Configuration |
|---|---|
| Endpoint | https://enictbb2dh.execute-api.us-east-2.amazonaws.com/predict |
| HTTP method | POST |
| AWS region | us-east-2 |
| Authentication | AWS IAM / Signature Version 4 |
| Content type | application/json |
| Required inputs | Player ID and game date |
| Response format | JSON |
| Prediction model | Tuned XGBoost |

Example request:

```json
{
    "player_id": "201142",
    "game_date": "2025-10-21"
}
```

The API is not anonymously accessible.
Authorized AWS credentials are required.


### Quick Start — Direct API Access for New Users

Students, professors, researchers and developers can
invoke the deployed prediction model directly through
the authenticated HTTPS API.

You do not need to download the NBA dataset, clone the
GitHub repository, install Streamlit, download the trained
model or configure your own SageMaker endpoint.

#### Step 1 — Request API Access

Contact the project maintainers to request authorized
AWS API access.

The API requires an AWS identity with restricted
`execute-api:Invoke` permission for `POST /predict`.

The endpoint URL alone does not grant access.
Use temporary, least-privilege credentials following
the authentication instructions provided by the maintainers.

Never use shared root credentials or commit access keys
to source code.

#### Step 2 — Install Required Software

Install:

- Python: https://www.python.org/downloads/
- AWS CLI v2, if required for your authentication workflow:
  https://aws.amazon.com/cli/

VS Code is optional.

#### Step 3 — Create an Independent Python Project

On macOS or Linux:

```bash
mkdir nba-api-test
cd nba-api-test
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
mkdir nba-api-test
cd nba-api-test
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the minimal API dependencies:

```bash
python -m pip install "boto3[crt]==1.44.13" requests==2.32.5
```

The full machine learning dependencies are not required
for direct API consumption.

#### Step 4 — Authenticate

Follow the authentication instructions provided by
the project maintainers.

For an identity configured for AWS CLI browser login:

```bash
aws login --region us-east-2
```

Verify your AWS identity:

```bash
aws sts get-caller-identity --region us-east-2
```

Successful identity verification does not automatically
grant permission to invoke the API.

#### Step 5 — Create a Python API Client

Create a file named `test_api.py` and insert:

```python
import json
import boto3
import requests

from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

REGION = "us-east-2"

API_URL = (
    "https://enictbb2dh.execute-api."
    "us-east-2.amazonaws.com/predict"
)


def predict_points(player_id, game_date):
    payload = json.dumps({
        "player_id": str(player_id),
        "game_date": game_date
    })

    session = boto3.Session(region_name=REGION)
    credentials = session.get_credentials()

    if credentials is None:
        raise RuntimeError(
            "Authorized AWS credentials are required."
        )

    request = AWSRequest(
        method="POST",
        url=API_URL,
        data=payload,
        headers={
            "Content-Type": "application/json"
        }
    )

    SigV4Auth(
        credentials.get_frozen_credentials(),
        "execute-api",
        REGION
    ).add_auth(request)

    response = requests.post(
        API_URL,
        data=payload,
        headers=dict(request.headers.items()),
        timeout=40
    )

    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    player_id = input("Enter NBA player ID: ")
    game_date = input("Enter game date (YYYY-MM-DD): ")

    try:
        result = predict_points(player_id, game_date)
        print(json.dumps(result, indent=4))

    except requests.HTTPError as exc:
        print("API error:", exc.response.status_code)
        print(exc.response.text)

    except Exception as exc:
        print("Request failed:", exc)
```

#### Step 6 — Run Your First Prediction

```bash
python test_api.py
```

Enter:

```text
Enter NBA player ID: 201142
Enter game date (YYYY-MM-DD): 2025-10-21
```

Previously verified response:

```json
{
    "status": "success",
    "model": "Tuned XGBoost",
    "player_id": "201142",
    "game_date": "2025-10-21",
    "player_team": "Rockets",
    "opponent": "Thunder",
    "predicted_points": 20.35,
    "actual_points": 23.0,
    "absolute_error": 2.65,
    "inference": "AWS SageMaker Serverless"
}
```

This historical example uses Kevin Durant's game against
the Oklahoma City Thunder.

#### Step 7 — Make Additional Predictions

Provide another valid NBA player ID and an eligible
historical game date within the deployed dataset.

Players must have sufficient historical appearances
to satisfy the model's feature requirements.

The current API does not provide a player-search or
game-discovery endpoint. Consult the historical dataset,
local dashboard or project maintainers for eligible
player and game combinations.

Upcoming-game predictions are not currently supported.

#### API Response Status Codes

| HTTP Status | Meaning |
|---|---|
| 200 | Prediction successful |
| 400 | Invalid player ID or game date |
| 401 / 403 | Authentication or authorization failure |
| 404 | Eligible historical record not found |
| 429 | Request rate limit exceeded |
| 500 | Backend processing error |
| 504 | Gateway timeout |

#### Alternative — Existing API Client

Users who have already cloned this repository can
use the provided standalone client:

```bash
python aws/predict_nba.py
```

The client requires authorized AWS credentials and
the API dependencies, but does not require local
historical datasets or the trained model.

#### Additional Documentation

- [API Reference](docs/api_reference.md)
- [AWS Deployment Guide](docs/aws_deployment.md)
- [Demonstration Guide](docs/demo_guide.md)
- [Existing API Client](aws/predict_nba.py)

The API depends on the active AWS deployment.
Requests may incur AWS charges for the deploying account.

Independent external-user onboarding has not yet been
fully verified. The authenticated API client and basic
API validation checks have been successfully tested.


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

This example was successfully reproduced using the local prediction engine, SageMaker Serverless, Lambda, authenticated API Gateway and the AWS-connected Streamlit dashboard.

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


All 19 automated machine learning tests passed in both the original development environment and a fresh GitHub installation.

The final reproducibility test successfully regenerated all 121,099 prepared observations. All 19 automated tests passed in 4.447 seconds, and all five AWS API integration and security checks passed.


The feature engineering module reproduced the original research predictors across 121,099 observations within the specified numerical tolerance.

The prediction engine reproduced all 25,650 historical test predictions and the reported evaluation metrics to four decimal places.


### Final System Verification

Final testing was conducted on November 28, 2026, using a fresh GitHub clone and an independent Python virtual environment.

| Verification | Result |
|---|---|
| Fresh GitHub installation | Passed |
| Dependency compatibility | Passed |
| Data preparation | 121,099 observations reproduced |
| Data loader tests | 6/6 passed |
| Feature engineering tests | 5/5 passed |
| Prediction tests | 8/8 passed |
| Docker inference | Passed |
| SageMaker Serverless inference | Passed |
| Athena and S3 integration | Passed |
| AWS Lambda | Passed |
| Streamlit-to-AWS integration | Reported successful |
| Standalone API client | Passed |
| Valid API request | HTTP 200 |
| Invalid player ID | HTTP 400 |
| Invalid game date | HTTP 400 |
| Nonexistent player record | HTTP 404 |
| Unauthorized API request | HTTP 403 |

**Final result: 19/19 automated ML tests and 5/5 API integration checks passed.**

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
├── app_local.py
├── prepare_data.py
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
- AWS mode requires an authorized identity, an active deployment and local historical selection data.
- Public website hosting is on hold.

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
- [x] S3 and Athena historical feature retrieval
- [x] ECR inference container and SageMaker Serverless endpoint
- [x] Lambda and authenticated API Gateway integration
- [x] Streamlit-to-AWS historical prediction verification
- [x] Publish AWS deployment source and technical documentation
- [x] Final updated-repository reproducibility and negative API tests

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


The project has completed its core machine learning research, software development, AWS serverless deployment, API integration, technical documentation and final reproducibility testing.

The default Streamlit application uses an authenticated AWS serverless prediction backend powered by Amazon API Gateway, AWS Lambda, Amazon Athena, Amazon S3, Amazon ECR and SageMaker Serverless Inference.

An alternative local application is provided for independent research reproducibility without AWS access.

The system successfully passed 19 automated machine learning tests and five API integration checks following a fresh GitHub installation.

The Streamlit frontend runs locally. Public website deployment, live NBA data integration and upcoming-game forecasting remain future enhancements.


Public hosting is on hold. Live data integration and upcoming-game prediction functionality remain future enhancements.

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
