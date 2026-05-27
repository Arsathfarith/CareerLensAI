from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def load_artifact(model_path: Path) -> dict[str, Any] | None:
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def coerce_payload(payload: dict[str, Any], artifact: dict[str, Any]) -> pd.DataFrame:
    row = {}
    numeric_features = set(artifact.get("numeric_features", []))

    for feature in artifact["features"]:
        value = payload.get(feature, None)
        if value == "":
            value = None
        if feature in numeric_features and value is not None:
            value = pd.to_numeric(value, errors="coerce")
        row[feature] = value

    return pd.DataFrame([row])


def explain_prediction(artifact: dict[str, Any], payload: dict[str, Any]) -> list[dict[str, Any]]:
    importance = artifact.get("feature_importance", [])[:8]
    features = artifact.get("features", [])
    explanations = []
    for item in importance:
        raw_name = item["feature"]
        for feature in features:
            if raw_name == feature or raw_name.startswith(f"{feature}_"):
                raw_name = feature
                break
        value = payload.get(raw_name, payload.get(item["feature"], "not supplied"))
        explanations.append(
            {
                "feature": item["feature"],
                "value": value,
                "impact": round(float(item["importance"]) * 100, 2),
            }
        )
    return explanations


def predict(artifact: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    frame = coerce_payload(payload, artifact)
    pipeline = artifact["pipeline"]
    prediction = pipeline.predict(frame)[0]

    probabilities = None
    if hasattr(pipeline.named_steps["model"], "predict_proba"):
        classes = pipeline.named_steps["model"].classes_
        probs = pipeline.predict_proba(frame)[0]
        probabilities = [
            {"label": str(label), "probability": round(float(prob) * 100, 2)}
            for label, prob in zip(classes, probs)
        ]

    return {
        "prediction": prediction.item() if hasattr(prediction, "item") else prediction,
        "problem_type": artifact["problem_type"],
        "best_model": artifact["best_model_name"],
        "probabilities": probabilities,
        "explanations": explain_prediction(artifact, payload),
    }
