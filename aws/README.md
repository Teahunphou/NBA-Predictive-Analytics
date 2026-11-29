# AWS Serverless Deployment

This directory contains the source code and configuration for the NBA Predictive Analytics serverless inference backend.

## Architecture

```mermaid
flowchart TD
    A[Streamlit Dashboard or Python Client] --> B[Amazon API Gateway]
    B --> C[AWS Lambda]
    C --> D[Amazon Athena]
    D --> E[Amazon S3]
    C --> F[SageMaker Serverless Inference]
    G[Amazon ECR] -. Container Image .-> F
    E -. Model Artifact .-> F
    F --> C
    C --> B
    B --> A
```

## Directory Structure

| File | Description |
|---|---|
| `Dockerfile` | SageMaker inference container configuration |
| `inference.py` | Model loading and prediction endpoints |
| `requirements.txt` | Pinned inference container dependencies |
| `serve.sh` | Gunicorn server startup script |
| `lambda_function.py` | API request validation, Athena queries and SageMaker invocation |
| `predict_nba.py` | Standalone authenticated prediction API client |
| `README.md` | AWS deployment documentation |

## AWS Infrastructure

| Service | Configuration |
|---|---|
| AWS Region | us-east-2 (Ohio) |
| Amazon S3 | Historical data and trained model storage |
| Amazon Athena | Historical feature retrieval |
| Amazon ECR | XGBoost inference container repository |
| AWS Lambda | Prediction request orchestration |
| Amazon API Gateway | Authenticated HTTP API |
| Amazon SageMaker | Serverless inference endpoint |

The SageMaker endpoint uses 3,072 MB of memory, maximum concurrency of one, and no provisioned concurrency.

## API Usage

**Method:** POST

**Endpoint:**

```
https://enictbb2dh.execute-api.us-east-2.amazonaws.com/predict
```

**Authentication:** AWS IAM with Signature Version 4.

### Example Request

```json
{
    "player_id": "201142",
    "game_date": "2025-10-21"
}
```

### Example Response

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

## Running the Standalone Client

From the project root, install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Configure an authorized AWS identity with permission to invoke the prediction API.

Run:

```bash
python aws/predict_nba.py
```

Enter an eligible NBA player ID and historical game date.

The standalone client does not require local historical datasets or a local trained model.

## Security

- API requests require AWS IAM authentication.
- AWS credentials are not stored in the source code.
- The S3 bucket is private.
- AWS permissions should follow the principle of least privilege.
- Root account credentials must not be distributed.
- Authentication tokens and private keys must not be committed to GitHub.

## Verification

The following integrations have been successfully demonstrated:

- Docker inference container
- SageMaker Serverless Inference
- Athena historical feature retrieval
- Lambda prediction processing
- Authenticated API Gateway requests
- Streamlit-to-AWS integration

## Limitations

The system currently supports historical NBA player-game predictions. Upcoming-game predictions and automated live data updates are not implemented.

The Streamlit frontend runs locally, while prediction execution occurs through the AWS serverless backend.

AWS resource names are specific to the existing deployment and must be configured appropriately when reproducing the infrastructure in another AWS account.

AWS usage may incur charges.

## Project

Developed for DTSC 3601: Data Science Studio 3 — Predictive Analysis & Their Impacts.

For research methodology, model performance and general installation instructions, refer to the main project README.