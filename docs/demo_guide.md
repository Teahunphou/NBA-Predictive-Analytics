# Final Demonstration Guide

NBA Predictive Analytics — DTSC 3601: Data Science Studio 3

## 1. Demonstration objective

Demonstrate historical NBA player points regression using a pretrained Tuned XGBoost pipeline deployed through AWS serverless inference. The Streamlit frontend runs locally; prediction execution and inference feature retrieval occur in AWS. No model retraining is required.

## 2. Before the presentation

From the project root, using Python 3.14 and an authorized AWS identity:

```bash
python -m pip install -r requirements.txt
python prepare_data.py
aws sts get-caller-identity --region us-east-2
```

Prepare data in advance rather than downloading it during the presentation. Use a restricted IAM identity authorized to invoke the API; do not share root credentials or display authentication tokens. Confirm that the SageMaker endpoint `nba-xgboost-serverless` is InService in Ohio (us-east-2). Check internet connectivity and AWS access before presenting.

## 3. Launch the serverless dashboard

```bash
python -m streamlit run app.py
```

Open http://localhost:8501. The default application is intended to call the authenticated AWS API. The local historical CSVs supply the player/game selection interface; they do not execute model inference.

## 4. Demonstrate a prediction

1. Open Player Prediction.
2. Select Kevin Durant (ID 201142).
3. Select October 21, 2025 — Rockets vs Thunder.
4. Click Generate prediction.
5. Show the cloud inference status and predicted versus actual points.

Previously verified result:

| Metric | Value |
|---|---:|
| Predicted points | 20.35 |
| Actual points | 23.00 |
| Absolute error | 2.65 |

Actual points are used for retrospective comparison, not as a model predictor. This is a historical demonstration, not a live forecast.

## 5. Explain the architecture

```mermaid
flowchart TD
    A[Local Streamlit or Python client] -->|Signed HTTPS POST| B[API Gateway]
    B --> C[Lambda]
    C --> D[Athena]
    D --> E[S3 historical data]
    C --> F[SageMaker Serverless Inference]
    G[ECR container image] -.-> F
    H[S3 trained model artifact] -.-> F
    F -->|Prediction| C
    C -->|JSON response| B
    B --> A
```

Lambda validates the request, retrieves the historical feature record through Athena, and invokes the pretrained XGBoost pipeline through SageMaker Serverless. The endpoint was configured with 3072 MB memory, maximum concurrency one, and no provisioned concurrency. S3 stores data and the trained model; ECR stores the inference image. The client signs requests using AWS IAM / SigV4.

## 6. Show direct API access (optional)

```bash
python aws/predict_nba.py
```

Enter player ID `201142` and date `2025-10-21`. Expect the same historical result in JSON. This client requires authorized AWS access but no local dataset or model. Verify this script before the presentation.

## 7. Present research results

| Metric | 10-game average baseline | Tuned XGBoost |
|---|---:|---:|
| Test MAE | 4.7141 | 4.6542 |
| Test RMSE | 6.1760 | 6.0557 |
| Test R² | 0.4927 | 0.5123 |

The model reduces historical test MAE by approximately 1.27%. The improvement is modest. The final model choice was revised after the original test evaluation, so these results are a post-hoc historical comparison rather than a fresh independent holdout evaluation. The study uses 15 pre-game predictors and chronological data partitions totaling 121,099 prepared observations. Predictions assume player participation and at least ten prior eligible appearances.

## 8. Suggested five-minute presentation

- 0:00–0:45 — Problem, stakeholders and market context.
- 0:45–1:45 — Dataset, chronological evaluation and feature engineering.
- 1:45–2:45 — Model comparison, test metrics and limitations.
- 2:45–4:15 — AWS architecture and live dashboard demonstration.
- 4:15–5:00 — Reproducibility, conclusion and future work.

Adjust timing to the instructor's requirements.

## 9. Troubleshooting and backup

| Symptom | Action |
|---|---|
| Missing historical CSVs | Run `python prepare_data.py` before presenting. |
| Missing AWS credentials | Authenticate with an authorized identity; check STS caller identity. |
| HTTP 403 | Verify execute-api invocation permission and request signing. |
| HTTP 404 | Select an eligible historical player and date. |
| HTTP 429 | Allow throttling to clear before making another request. |
| Timeout or service error | Check internet access, endpoint status and Lambda logs; serverless cold starts can increase latency. |

Keep previously captured successful AWS demonstration screenshots available. If AWS is unavailable, `python -m streamlit run app_local.py` can demonstrate local research reproducibility, but explicitly label that as local inference, not a successful live serverless test.

## 10. Final verification checklist

Previously demonstrated: local model prediction, Docker inference, SageMaker Serverless inference, Athena-to-SageMaker integration, Lambda, authenticated API Gateway request, and Streamlit-to-AWS integration. Nineteen original automated ML tests passed in the original research environment.

Before submission, record actual results for:

- [ ] Fresh GitHub installation and data preparation.
- [ ] Default Streamlit AWS prediction.
- [ ] Standalone authenticated API client.
- [ ] Invalid input and missing-record responses.
- [ ] Unauthenticated API access rejected.
- [ ] Local research application and automated tests.
- [ ] Presentation rehearsal and backup screenshots.

Do not mark pending tests as passed without evidence. Public website deployment is on hold. Upcoming-game forecasts, live data ingestion, and independent anonymous API access are not implemented. AWS usage may incur charges.

See [AWS deployment](aws_deployment.md), [API reference](api_reference.md), and [methodology](methodology.md) for additional details.
