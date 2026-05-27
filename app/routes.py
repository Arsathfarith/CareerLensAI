from pathlib import Path

from flask import Blueprint, current_app, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from .ml.predictor import load_artifact, predict
from .ml.trainer import train_from_csv
from .services.observability import append_prediction_log, health, read_json, recent_prediction_logs

bp = Blueprint("main", __name__)


def paths():
    return {
        "data": Path(current_app.config["DATA_DIR"]),
        "model": Path(current_app.config["MODEL_PATH"]),
        "metadata": Path(current_app.config["METADATA_PATH"]),
        "logs": Path(current_app.config["PREDICTION_LOG_PATH"]),
    }


@bp.route("/")
def dashboard():
    p = paths()
    metadata = read_json(p["metadata"], {})
    return render_template(
        "dashboard.html",
        metadata=metadata,
        health=health(p["model"], p["metadata"], p["logs"]),
        logs=recent_prediction_logs(p["logs"], 8),
    )


@bp.route("/train", methods=["GET", "POST"])
def train():
    p = paths()
    if request.method == "POST":
        if current_app.config.get("IS_SERVERLESS"):
            return render_template(
                "train.html",
                error="Training is disabled on Vercel because serverless storage is read-only. Train locally, then redeploy the saved model.",
                datasets=list(p["data"].glob("*.csv")),
            )

        p["data"].mkdir(parents=True, exist_ok=True)
        uploaded = request.files.get("dataset")
        existing = request.form.get("existing_dataset")

        if uploaded and uploaded.filename:
            filename = secure_filename(uploaded.filename)
            csv_path = p["data"] / filename
            uploaded.save(csv_path)
        elif existing:
            csv_path = p["data"] / existing
        else:
            return render_template("train.html", error="Upload or select a CSV dataset.", datasets=list(p["data"].glob("*.csv")))

        train_from_csv(csv_path, p["model"], p["metadata"])
        return redirect(url_for("main.dashboard"))

    return render_template("train.html", datasets=list(p["data"].glob("*.csv")))


@bp.route("/predict", methods=["GET", "POST"])
def prediction_form():
    p = paths()
    artifact = load_artifact(p["model"])
    metadata = read_json(p["metadata"], {})
    if artifact is None:
        return render_template("predict.html", metadata=metadata, result=None, error="Train a model before running predictions.")

    if request.method == "POST":
        payload = {feature: request.form.get(feature) for feature in artifact["features"]}
        result = predict(artifact, payload)
        append_prediction_log(p["logs"], payload, result)
        return render_template("predict.html", metadata=metadata, result=result, error=None)

    return render_template("predict.html", metadata=metadata, result=None, error=None)


@bp.route("/api/status")
def api_status():
    p = paths()
    return jsonify(health(p["model"], p["metadata"], p["logs"]))


@bp.route("/api/metrics")
def api_metrics():
    p = paths()
    return jsonify(read_json(p["metadata"], {}))


@bp.route("/api/predict", methods=["POST"])
def api_predict():
    p = paths()
    artifact = load_artifact(p["model"])
    if artifact is None:
        return jsonify({"error": "No trained model found."}), 404

    payload = request.get_json(silent=True) or {}
    result = predict(artifact, payload)
    append_prediction_log(p["logs"], payload, result)
    return jsonify(result)
