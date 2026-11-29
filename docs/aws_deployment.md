# AWS Serverless Deployment Guide

## 1. Scope

NBA Predictive Analytics uses a pretrained Tuned XGBoost pipeline for historical NBA player points prediction. Model training and feature engineering were performed locally. Prediction requests are processed by an AWS serverless backend; the Streamlit frontend runs locally and uses prepared local data for player/game selection. Public hosting and future-game forecasting are not implemented.

## 2. Architecture

```mermaid
flowchart LR
    UI[Local Streamlit or Python client] -->|IAM-signed POST| API[API Gateway HTTP API]
    API --> L[AWS Lambda]
    L -->|Query historical features| A[Amazon Athena]
    A --> S[(Amazon S3)]
    A -->|Query results| L
    L -->|15 predictors| M[SageMaker Serverless]
    S -. Model artifact .-> M
    E[Amazon ECR] -. Container image .-> M
    M -->|Prediction| L
    L -->|JSON response| API
    API --> UI
```

## 3. Reference deployment configuration

| Component | Configuration |
|---|---|
| Region | us-east-2 (Ohio) |
| S3 bucket | nba-predictive-analytics-teahun-2026 (private) |
| Athena database | nba_predictive_analytics |
| Athena table | player_statistics |
| Athena workgroup | primary |
| ECR repository | nba-xgboost-inference |
| Image tag | v2 |
| SageMaker model | nba-xgboost-model |
| SageMaker endpoint configuration | nba-xgboost-serverless-config-v2 |
| SageMaker endpoint | nba-xgboost-serverless |
| Serverless memory | 3072 MB |
| Maximum concurrency | 1 |
| Provisioned concurrency | Not configured |
| Lambda function | nba-points-prediction-api |
| Lambda runtime | Python 3.13, x86_64 |
| Lambda memory / timeout | 256 MB / 120 seconds |
| HTTP API | nba-prediction-http-api |
| Route | POST /predict |
| Authorization | AWS_IAM |
| Stage | $default, automatic deployment |
| API integration timeout | 30 seconds |
| Route throttling | 1 request/second, burst 2 |

These are reference settings for the demonstrated deployment, not infrastructure created automatically by this repository. Substitute account-specific names, identifiers and URLs when reproducing it.

## 4. Prepare and upload data

From the project root, use the documented Python 3.14 environment:

```bash
python -m pip install -r requirements.txt
python prepare_data.py
```

The preparation script generates 70,224 training, 25,225 validation and 25,650 test observations (121,099 total). No retraining is required. Dataset access and redistribution remain subject to original source terms.

Create a private S3 bucket in the target region with public access blocked and encryption enabled. The reference deployment used the following keys:

```text
processed/nba_train.csv
processed/nba_validation.csv
processed/nba_test.csv
models/final_system.joblib
model.tar.gz
athena-results/
```

Example upload commands, after configuring an authorized non-root AWS identity and setting the bucket name:

```bash
export AWS_REGION=us-east-2
export BUCKET=your-unique-private-bucket-name
aws s3 cp data/processed/ "s3://$BUCKET/processed/" --recursive --exclude '*' --include 'nba_train.csv' --include 'nba_validation.csv' --include 'nba_test.csv' --region "$AWS_REGION"
aws s3 cp models/final_system.joblib "s3://$BUCKET/models/final_system.joblib" --region "$AWS_REGION"
tar -czf model.tar.gz -C models final_system.joblib
aws s3 cp model.tar.gz "s3://$BUCKET/model.tar.gz" --region "$AWS_REGION"
```

The archive must contain `final_system.joblib` at its root. SageMaker extracts it to `/opt/ml/model/`. Load only trusted serialized model artifacts.

## 5. Configure Athena

Set the query result location to `s3://YOUR_BUCKET/athena-results/`. Create the database and external table using the prepared CSV column order. Replace `YOUR_BUCKET` below with your actual bucket name.

```sql
CREATE DATABASE IF NOT EXISTS nba_predictive_analytics;

CREATE EXTERNAL TABLE IF NOT EXISTS nba_predictive_analytics.player_statistics (
  personid string,
  gameid string,
  gamedate string,
  season string,
  previous_points double,
  points_avg_5 double,
  points_avg_10 double,
  numminutes_avg_5 double,
  fieldgoalsattempted_avg_5 double,
  freethrowsattempted_avg_5 double,
  assists_avg_5 double,
  reboundstotal_avg_5 double,
  points_per_minute_5 double,
  shooting_efficiency_5 string,
  points_std_5 double,
  days_since_last_game double,
  home double,
  playerteamname string,
  opponentteamname string,
  points double
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
STORED AS TEXTFILE
LOCATION 's3://YOUR_BUCKET/processed/'
TBLPROPERTIES ('skip.header.line.count'='1');
```

This is a reconstruction of the table definition based on the prepared column order and known parsing corrections, not an export of the live Glue catalog. Verify schema and null handling against the actual data before use. In particular, `home` is DOUBLE because CSV values may be `1.0` or `0.0`, and `shooting_efficiency_5` is STRING to accommodate empty cells.

Validate the data:

```sql
SELECT season, COUNT(*) AS observations
FROM nba_predictive_analytics.player_statistics
GROUP BY season ORDER BY season;
```

Expected historical counts: 20,439; 24,707; 25,078; 25,225; 25,650 for seasons 2021–22 through 2025–26 respectively.

```sql
SELECT * FROM nba_predictive_analytics.player_statistics
WHERE CAST(personid AS VARCHAR) = '201142'
AND gamedate LIKE '2025-10-21%'
LIMIT 1;
```

## 6. Build and publish the inference container

The `aws/` folder contains the Dockerfile, pinned dependencies, Flask inference implementation and Gunicorn startup script. The container exposes `/ping` and `/invocations` on port 8080. Use an AMD64 image, including when building on an Apple Silicon Mac.

Create an ECR repository named `nba-xgboost-inference`. Authenticate and publish the container (requires Docker Buildx and authorized AWS credentials):

```bash
export ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export REGISTRY="$ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"
export IMAGE="$REGISTRY/nba-xgboost-inference:v2"
aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "$REGISTRY"
docker buildx build --platform linux/amd64 --provenance=false --sbom=false --output type=image,oci-mediatypes=false,push=true -t "$IMAGE" aws
```

The reference deployment required a single compatible image manifest rather than the initial OCI index. Do not overwrite the image tag of an existing working deployment merely to reproduce these steps. The documented Dockerfile removes a redundant ENTRYPOINT; that cleanup has not been independently rebuilt and tested.

## 7. Deploy SageMaker Serverless Inference

In the SageMaker console in the target region:

1. Create an execution role trusted by SageMaker, with access to the relevant model artifact and ECR image, plus required logging permissions.
2. Create a model using the ECR image URI and `s3://YOUR_BUCKET/model.tar.gz`.
3. Create a serverless endpoint configuration with 3072 MB memory, maximum concurrency 1 and no provisioned concurrency. The original deployment used production variant `AllTraffic`.
4. Create the endpoint using that configuration and confirm its status is `InService`.

The original account rejected 4096 MB and successfully deployed at 3072 MB. Quotas may differ for other accounts. Verify the endpoint using an authorized SageMaker Runtime invocation with a JSON body of the form `{"instances": [FEATURE_OBJECT]}`, where FEATURE_OBJECT contains all 15 model predictors. The inference container returns `{"predictions": [NUMBER]}`.

## 8. Configure Lambda

Create `nba-points-prediction-api` using Python 3.13, x86_64, 256 MB memory and a 120-second timeout. Copy `aws/lambda_function.py` into the function and set its handler to `lambda_function.lambda_handler`. Update the resource constants if deploying in another account.

Use a dedicated Lambda execution role trusted by Lambda. Grant only the permissions needed for:

- CloudWatch Logs for function logging.
- Athena query execution, status, cancellation and results in the intended workgroup.
- Glue Data Catalog reads for the intended database/table.
- S3 reads of prepared data and necessary read/write access to the Athena results prefix, including relevant bucket-level access.
- `sagemaker:InvokeEndpoint` for the intended endpoint only.

This list describes permission categories, not a complete tested IAM policy. Scope actual policies to the target resources and validate permissions before deployment.

Test using the Lambda console event:

```json
{"player_id":"201142","game_date":"2025-10-21"}
```

The function validates inputs before issuing SQL, polls Athena for up to 20 seconds, maps retrieved values to the model's feature names and calls SageMaker. It returns JSON with prediction and actual points for retrospective comparison. Its `LIMIT 1` query assumes one eligible record per player and date.

## 9. Configure API Gateway

Create an HTTP API with a Lambda proxy integration to the prediction function. Add `POST /predict`, enable AWS_IAM authorization, configure the `$default` stage with automatic deployment, and set the integration timeout and route throttling to the values above. Grant API Gateway permission to invoke Lambda, scoped to the intended API/route. Keep anonymous invocation disabled.

Reference URL:

```text
https://enictbb2dh.execute-api.us-east-2.amazonaws.com/predict
```

For a new deployment, update the URL in `app.py` and `aws/predict_nba.py` and authorize callers for the new route. Use temporary credentials where possible and a restricted IAM identity with `execute-api:Invoke` on the intended route. Never share root credentials or commit credentials to GitHub.

## 10. Test the complete system

From the project root, with dependencies installed and authorized AWS credentials configured:

```bash
python aws/predict_nba.py
```

Enter player ID `201142` and game date `2025-10-21`. The previously verified historical API result is:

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

Then launch `python -m streamlit run app.py` and select the same historical game. The frontend requires local prepared data and authorized AWS access. The standalone client does not require local datasets or model artifacts.

The existing Docker, SageMaker, Athena, Lambda, authenticated API Gateway and Streamlit integration were previously demonstrated. A new deployment using this guide, standalone client output and final negative-case tests have not been independently verified here.

## 11. Security, cost and limitations

- Keep S3 private, enforce IAM authorization and use least-privilege non-root identities.
- Do not commit credentials, tokens, private keys, raw/processed datasets or secret configuration.
- Monitor AWS billing and set budget alerts. S3, ECR, Athena, Lambda, API Gateway and SageMaker may incur charges.
- Serverless inference does not mean the entire research workflow or frontend is serverless.
- Cold starts, query delays and the HTTP API timeout may affect response time. A Lambda timeout of 120 seconds does not extend the API's 30-second integration timeout.
- Predictions concern historical eligible games, not upcoming games or live data. Actual scores are for evaluation only.
- Keep resources available for the academic demonstration; after the demonstration, remove unneeded resources only after confirming retention requirements and dependencies.

See the [AWS source folder](../aws/README.md) and [research methodology](methodology.md) for additional context.
