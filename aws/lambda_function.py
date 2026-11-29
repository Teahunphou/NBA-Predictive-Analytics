import boto3
import json
import time
import math
import logging
from datetime import date

logger = logging.getLogger()
logger.setLevel(logging.INFO)

REGION = "us-east-2"
BUCKET = "nba-predictive-analytics-teahun-2026"
DATABASE = "nba_predictive_analytics"
TABLE = "player_statistics"
ENDPOINT = "nba-xgboost-serverless"

athena = boto3.client("athena", region_name=REGION)
runtime = boto3.client("sagemaker-runtime", region_name=REGION)

FEATURES = [
    "previous_points",
    "points_avg_5",
    "points_avg_10",
    "numMinutes_avg_5",
    "fieldGoalsAttempted_avg_5",
    "freeThrowsAttempted_avg_5",
    "assists_avg_5",
    "reboundsTotal_avg_5",
    "points_per_minute_5",
    "shooting_efficiency_5",
    "points_std_5",
    "days_since_last_game",
    "home",
    "playerteamName",
    "opponentteamName"
]

CATEGORICAL = [
    "playerteamName",
    "opponentteamName"
]


def response(status, data):
    return {
        "statusCode": status,
        "headers": {
            "Content-Type": "application/json"
        },
        "body": json.dumps(data, allow_nan=False)
    }


def query_player(player_id, game_date):

    sql = f"""
    SELECT *
    FROM {DATABASE}.{TABLE}
    WHERE CAST(personid AS VARCHAR) = '{player_id}'
    AND gamedate LIKE '{game_date}%'
    LIMIT 1
    """

    query_id = athena.start_query_execution(
        QueryString=sql,
        QueryExecutionContext={
            "Database": DATABASE
        },
        WorkGroup="primary",
        ResultConfiguration={
            "OutputLocation":
                f"s3://{BUCKET}/athena-results/"
        }
    )["QueryExecutionId"]

    deadline = time.monotonic() + 20

    while time.monotonic() < deadline:

        status = athena.get_query_execution(
            QueryExecutionId=query_id
        )["QueryExecution"]["Status"]

        state = status["State"]

        if state == "SUCCEEDED":
            break

        if state in ["FAILED", "CANCELLED"]:
            raise RuntimeError(
                status.get("StateChangeReason", state)
            )

        time.sleep(1)

    else:
        athena.stop_query_execution(
            QueryExecutionId=query_id
        )
        raise TimeoutError("Athena query timed out")

    result = athena.get_query_results(
        QueryExecutionId=query_id
    )

    rows = result["ResultSet"]["Rows"]

    if len(rows) < 2:
        return None

    headers = [
        c["VarCharValue"].lower()
        for c in rows[0]["Data"]
    ]

    values = [
        c.get("VarCharValue", "")
        for c in rows[1]["Data"]
    ]

    return dict(zip(headers, values))


def lambda_handler(event, context):

    try:
        body = event.get("body", event)

        if isinstance(body, str):
            body = json.loads(body)

        if not isinstance(body, dict):
            raise ValueError("Invalid request")

        player_id = str(body["player_id"])
        game_date = str(body["game_date"])

        if (
            not player_id.isascii()
            or not player_id.isdigit()
            or len(player_id) > 12
            or int(player_id) <= 0
        ):
            raise ValueError("Invalid player ID")

        if date.fromisoformat(game_date).isoformat() != game_date:
            raise ValueError("Invalid game date")

    except (KeyError, ValueError, TypeError):
        return response(400, {
            "error": "Provide a valid player_id and YYYY-MM-DD game_date"
        })

    try:
        row = query_player(player_id, game_date)

        if row is None:
            return response(404, {
                "error": "No eligible player-game record found"
            })

        instance = {}

        for feature in FEATURES:

            value = row.get(feature.lower(), "")

            if feature in CATEGORICAL:
                instance[feature] = value
            else:
                number = float(value) if value.strip() else None
                instance[feature] = (
                    number if number is not None
                    and math.isfinite(number)
                    else None
                )

        result = runtime.invoke_endpoint(
            EndpointName=ENDPOINT,
            ContentType="application/json",
            Body=json.dumps(
                {"instances": [instance]},
                allow_nan=False
            )
        )

        prediction = json.loads(
            result["Body"].read()
        )["predictions"][0]

        actual = float(row["points"])

        return response(200, {
            "status": "success",
            "model": "Tuned XGBoost",
            "player_id": player_id,
            "game_date": game_date,
            "player_team": row["playerteamname"],
            "opponent": row["opponentteamname"],
            "predicted_points": round(prediction, 2),
            "actual_points": actual,
            "absolute_error": round(
                abs(prediction - actual), 2
            ),
            "inference": "AWS SageMaker Serverless"
        })

    except Exception:
        logger.exception("Prediction failed")
        return response(500, {
            "error": "Prediction service failed"
        })
