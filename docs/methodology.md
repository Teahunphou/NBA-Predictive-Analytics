# Machine Learning Methodology

## Research Objective

Predict NBA player next-game scoring using historical performance statistics and pre-game information.

## Machine Learning Workflow

The project follows an eight-phase end-to-end machine learning workflow inspired by Aurélien Géron's Hands-On Machine Learning.

### Phase 1 — Look at the Big Picture

Define the research objective, regression problem, stakeholders, evaluation metrics and limitations.

### Phase 2 — Get the Data

Collect historical NBA statistics and construct chronological data partitions.

### Phase 3 — Explore and Visualize the Data

Investigate scoring distributions, historical performance and relationships between predictive attributes.

### Phase 4 — Prepare the Data

Construct 15 pre-game predictors and implement missing-value handling, feature scaling and categorical encoding.

### Phase 5 — Select and Train Models

Evaluate four regression algorithms:

- Linear Regression
- Decision Tree
- Random Forest
- XGBoost

### Phase 6 — Fine-Tune the Model

Apply non-negative prediction clipping to Linear Regression and optimize XGBoost using randomized hyperparameter search.

Tuned XGBoost is selected as the final prediction system.

### Phase 7 — Analyze Errors and Draw Conclusions

Investigate prediction errors, bias, prediction tolerance, feature importance and statistical uncertainty.

### Phase 8 — Present and Document the Project

Demonstrate historical predictions, save the trained model and document the software environment.

## Evaluation Strategy

- Chronological training, validation and testing.
- Five chronological cross-validation folds.
- Mean Absolute Error as the primary evaluation metric.
- RMSE and R² as secondary evaluation metrics.

## Research Transparency

Additional experiments were conducted in the original academic implementation.

Final model selection was revised after the original test evaluation. The reported XGBoost test results therefore represent a post-hoc comparison rather than a fresh independent holdout evaluation.

## Serverless Deployment and Inference

Following the eight-phase research workflow, the frozen Tuned XGBoost pipeline was deployed to AWS without retraining. Deployment is separate from the original model evaluation.

### Phase 9 — Deploy the Trained Model

- Store the prepared historical datasets and serialized model in a private Amazon S3 bucket.
- Register the historical data in Amazon Athena for SQL-based feature retrieval.
- Package the fitted preprocessing pipeline and XGBoost inference code in a Docker-based serving system, with the model artifact supplied separately from S3.
- Store the inference container image in Amazon ECR.
- Deploy the model through SageMaker Serverless Inference in `us-east-2`, using 3,072 MB memory, maximum concurrency of one and no provisioned concurrency.

### Phase 10 — Integrate and Demonstrate the Prediction System

AWS Lambda validates the player ID and historical game date, queries Athena for the corresponding record, constructs the 15 pre-game predictors and invokes the SageMaker endpoint. Amazon API Gateway exposes the prediction service through an HTTPS POST endpoint protected by AWS IAM Signature Version 4 authentication.

```mermaid
flowchart TD
    A[Local Streamlit or Python API client] --> B[API Gateway]
    B --> C[AWS Lambda]
    C --> D[Amazon Athena]
    D --> E[Amazon S3 historical data]
    C --> F[SageMaker Serverless Inference]
    G[Amazon ECR] -. Container image .-> F
    H[Amazon S3 model artifact] -. Trained model .-> F
    F --> C
    C --> B
    B --> A
```

The default application (`app.py`) uses the authenticated AWS prediction API. The alternative application (`app_local.py`) preserves local inference for independent research reproducibility. The standalone client (`aws/predict_nba.py`) is intended to invoke the API without local data or a local model artifact.

### Historical Demonstration

For Kevin Durant's October 21, 2025 game (Houston Rockets against Oklahoma City Thunder), the deployed model returned 20.35 predicted points, compared with 23 actual points and an absolute error of 2.65 points. Actual points are used only for retrospective comparison and are excluded from the model inputs.

The successful historical demonstration verifies an inference integration, not an additional independent evaluation of predictive accuracy.

### Deployment Scope and Limitations

- Model training and historical data preparation were performed outside the serverless inference backend.
- The Streamlit frontend runs locally and uses prepared historical files for player and game selection; inference itself occurs on AWS.
- The API requires authorized AWS credentials. Public website deployment is deferred.
- The application supports historical games only, not upcoming-game forecasts or live data updates.
- Player participation, injuries and expected playing time remain limitations of the research model.
- The revised final model selection remains post-hoc, as described above.
- Final fresh-installation and API error-case testing remain pending.

See [AWS deployment source and usage](../aws/README.md) for implementation details and the authenticated API example.
