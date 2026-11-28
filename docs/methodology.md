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
