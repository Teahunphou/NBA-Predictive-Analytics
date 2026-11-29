
"""Authenticated client for the NBA serverless prediction API."""

import json
import boto3
import requests

from botocore.awsrequest import AWSRequest
from botocore.auth import SigV4Auth

REGION = "us-east-2"

API_URL = (
    "https://enictbb2dh.execute-api."
    "us-east-2.amazonaws.com/predict"
)


def predict(player_id, game_date):
    """Request a historical prediction from AWS."""

    payload = json.dumps({
        "player_id": str(player_id),
        "game_date": game_date
    }).encode("utf-8")

    session = boto3.Session(region_name=REGION)
    credentials = session.get_credentials()

    if credentials is None:
        raise RuntimeError("AWS authentication required.")

    signed = AWSRequest(
        method="POST",
        url=API_URL,
        data=payload,
        headers={"Content-Type": "application/json"}
    )

    SigV4Auth(
        credentials.get_frozen_credentials(),
        "execute-api",
        REGION
    ).add_auth(signed)

    response = requests.post(
        API_URL,
        data=payload,
        headers=dict(signed.headers.items()),
        timeout=40
    )

    response.raise_for_status()
    return response.json()


def main():
    print("NBA Predictive Analytics")
    print("AWS Serverless Prediction API")
    print("-" * 40)

    player_id = input("Enter NBA player ID: ").strip()
    game_date = input("Enter game date (YYYY-MM-DD): ").strip()

    try:
        result = predict(player_id, game_date)
        print(json.dumps(result, indent=4))

    except Exception as exc:
        print(f"Prediction failed: {exc}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
