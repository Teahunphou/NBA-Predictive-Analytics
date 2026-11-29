# NBA Prediction API Reference

## Overview

The API returns retrospective NBA player scoring predictions using the deployed Tuned XGBoost pipeline. API Gateway receives authenticated HTTPS requests; Lambda validates the input, retrieves pre-game features from Athena/S3, invokes SageMaker Serverless Inference, and returns the result. No local dataset or trained model is required for API clients.

This is a historical research service, not a live upcoming-game forecasting API.

## Endpoint

| Property | Value |
|---|---|
| URL | `https://enictbb2dh.execute-api.us-east-2.amazonaws.com/predict` |
| HTTP method | `POST` |
| Content type | `application/json` |
| Authentication | AWS IAM (Signature Version 4) |
| Signing service | `execute-api` |
| Signing region | `us-east-2` |

The endpoint is publicly addressable but is not anonymously accessible. Availability depends on the deployed AWS resources and account permissions.

## Authentication

Use an authorized IAM identity with permission to invoke the specific API route (`execute-api:Invoke`). Use temporary credentials where possible, obtained through an approved AWS credential provider. The account owner must grant access; downloading the GitHub repository does not grant API access. Do not share root credentials or commit credentials, tokens or private keys.

Boto3 obtains credentials from its configured credential provider chain. If your authorized identity supports AWS CLI browser login, you can use `aws login --region us-east-2`; otherwise follow your administrator's authentication instructions. A configured profile can be selected with `AWS_PROFILE`.

## Request body

| Field | Type | Required | Validation |
|---|---|---|---|
| `player_id` | String (integer also accepted by current handler) | Yes | Positive ASCII decimal integer, at most 12 digits |
| `game_date` | String | Yes | Valid calendar date in exact `YYYY-MM-DD` format |

Example:

```json
{
  "player_id": "201142",
  "game_date": "2025-10-21"
}
```

The date and player must identify an eligible historical record in the deployed data. The current lookup assumes a unique record per player and calendar date (`LIMIT 1`). The request does not accept a future game schedule or arbitrary feature overrides.

## Successful response (HTTP 200)

Previously verified example: Kevin Durant, Houston Rockets vs. Oklahoma City Thunder, October 21, 2025.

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

| Field | Meaning |
|---|---|
| `status` | Success indicator |
| `model` | Deployed model name |
| `player_id` | Requested player identifier |
| `game_date` | Requested historical game date |
| `player_team` | Team recorded in historical data |
| `opponent` | Opposing team |
| `predicted_points` | Estimated points, rounded to two decimals |
| `actual_points` | Recorded game points, for retrospective comparison only |
| `absolute_error` | Absolute difference between unrounded prediction and actual points, rounded to two decimals |
| `inference` | Inference environment label |

Actual points are not supplied as a model predictor. Values may be serialized without trailing zeros.

## Errors

| HTTP status | Cause | Expected handling |
|---|---|---|
| 400 | Missing or invalid player ID/date, malformed JSON body | Correct input |
| 403 | Request lacks valid authorization or permission (API Gateway) | Check credentials, signature, region and IAM access |
| 404 | No eligible historical record (Lambda); an unmatched route can also produce 404 | Check player ID, date and URL |
| 429 | API throttling or service limits | Reduce request rate; retry cautiously with backoff |
| 500 | Lambda prediction service failure | Check service logs if authorized |
| 502/504 | Possible gateway integration failure or timeout | Check service health and logs; avoid repeated immediate retries |

The Lambda error body uses an `error` field. Example for invalid input:

```json
{"error": "Provide a valid player_id and YYYY-MM-DD game_date"}
```

Example for a missing record:

```json
{"error": "No eligible player-game record found"}
```

Gateway-generated errors may have a different response format. The Lambda handler logs internal prediction failures and returns a generic error message to the caller.

## Run the standalone Python client

From the repository root, using the project's Python environment:

```bash
python -m pip install -r requirements.txt
python aws/predict_nba.py
```

Enter `201142` and `2025-10-21` when prompted. The client signs a POST request using AWS SigV4 and prints the JSON response. It requires authorized credentials and network access, but not `prepare_data.py` or the local model artifact.

### Minimal programmatic example

```python
import json
import boto3
import requests
from botocore.awsrequest import AWSRequest
from botocore.auth import SigV4Auth

region = "us-east-2"
url = "https://enictbb2dh.execute-api.us-east-2.amazonaws.com/predict"
payload = json.dumps({
    "player_id": "201142",
    "game_date": "2025-10-21"
}).encode("utf-8")

session = boto3.Session(region_name=region)
credentials = session.get_credentials()
if credentials is None:
    raise RuntimeError("Authorized AWS credentials required")

request = AWSRequest(method="POST", url=url, data=payload,
                     headers={"Content-Type": "application/json"})
SigV4Auth(credentials.get_frozen_credentials(), "execute-api", region).add_auth(request)
response = requests.post(url, data=payload,
                         headers=dict(request.headers.items()), timeout=40)
response.raise_for_status()
print(response.json())
```

## Operational limitations

- Historical eligible player-game records only; no live updates or upcoming-game forecasts.
- The deployed API route was configured with a rate limit of one request per second and burst limit of two; SageMaker maximum concurrency is one. Cold starts can increase latency.
- Athena polling is limited to approximately 20 seconds in the Lambda code; API Gateway has a 30-second integration timeout. Client timeout does not extend the gateway timeout.
- AWS usage may incur charges. Access should be granted only to authorized users.
- The Streamlit frontend is local; this API performs inference in the cloud independently of that frontend.

## Verification status

Successful authenticated API and Streamlit requests were previously demonstrated using the Kevin Durant example. The error responses above are derived from the Lambda implementation or expected gateway behavior; comprehensive negative-case tests and independent client execution verification remain part of final testing. This reference does not claim those tests have passed.

See [AWS deployment guide](aws_deployment.md) for infrastructure details and [project README](../README.md) for research methodology and installation.
