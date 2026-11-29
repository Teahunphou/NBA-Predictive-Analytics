import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)

system = joblib.load("/opt/ml/model/final_system.joblib")
model = system["model"]
features = list(system["feature_columns"])

@app.route("/ping", methods=["GET", "POST"])
def ping():
    return "", 200

@app.route("/invocations", methods=["POST"])
def predict():
    try:
        payload = request.get_json()
        rows = payload["instances"]
        if isinstance(rows, dict):
            rows = [rows]

        if not rows:
            return jsonify({"error": "No observations"}), 400

        for row in rows:
            missing = set(features) - set(row)
            if missing:
                return jsonify({
                    "error": "Missing predictors",
                    "missing": sorted(missing)
                }), 400

        data = pd.DataFrame(rows)[features]

        for column in features:
            if column not in ["playerteamName", "opponentteamName"]:
                data[column] = pd.to_numeric(data[column])

        predictions = np.maximum(model.predict(data), 0)

        return jsonify({
            "predictions": predictions.tolist()
        })
    except Exception:
        return jsonify({"error": "Invalid prediction request"}), 400
