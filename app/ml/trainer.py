import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


MAX_TRAIN_ROWS = 1000

TARGET_HINTS = (
    "career",
    "role",
    "job",
    "placement",
    "salary",
    "package",
    "score",
    "result",
    "performance",
    "success",
    "target",
    "label",
    "class",
)


@dataclass
class TrainingResult:
    artifact: dict[str, Any]
    metadata: dict[str, Any]


def load_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    unnamed = [col for col in df.columns if str(col).lower().startswith("unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)
    if df.shape[1] < 2:
        raise ValueError("Dataset must contain at least one feature column and one target column.")
    return df


def choose_target_column(df: pd.DataFrame) -> str:
    columns = list(df.columns)
    row_count = max(len(df), 1)
    scores: dict[str, float] = {}

    for index, col in enumerate(columns):
        series = df[col].dropna()
        name = str(col).lower()
        unique_ratio = series.nunique(dropna=True) / max(len(series), 1)
        missing_ratio = 1 - (len(series) / row_count)
        score = 0.0

        if any(hint in name for hint in TARGET_HINTS):
            score += 4.0
        if index == len(columns) - 1:
            score += 2.0
        if unique_ratio < 0.8:
            score += 1.0
        if pd.api.types.is_numeric_dtype(series) and 0.02 < unique_ratio < 0.95:
            score += 0.8
        if missing_ratio > 0.25:
            score -= 2.0
        if unique_ratio >= 0.98 and not any(hint in name for hint in TARGET_HINTS):
            score -= 2.5

        scores[col] = score

    return max(scores, key=scores.get)


def infer_problem_type(y: pd.Series) -> str:
    clean = y.dropna()
    unique_count = clean.nunique(dropna=True)
    unique_ratio = unique_count / max(len(clean), 1)
    if pd.api.types.is_numeric_dtype(clean) and unique_count > 12 and unique_ratio > 0.08:
        return "regression"
    return "classification"


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=20)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor, numeric_features, categorical_features


def candidate_models(problem_type: str) -> dict[str, Any]:
    if problem_type == "regression":
        return {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=1.0),
            "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=42),
            "Random Forest": RandomForestRegressor(n_estimators=80, max_depth=14, random_state=42, n_jobs=-1),
            "Extra Trees": ExtraTreesRegressor(n_estimators=90, max_depth=14, random_state=42, n_jobs=-1),
        }

    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=80, max_depth=14, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=90, max_depth=14, random_state=42, n_jobs=-1),
    }


def evaluate(problem_type: str, y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    if problem_type == "regression":
        r2 = r2_score(y_true, y_pred)
        return {
            "score": float(max(min(r2, 1), -1)),
            "accuracy_percent": float(max(r2, 0) * 100),
            "r2": float(r2),
            "rmse": float(root_mean_squared_error(y_true, y_pred)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
        }

    return {
        "score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "accuracy_percent": float(accuracy_score(y_true, y_pred) * 100),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def extract_feature_names(pipeline: Pipeline, numeric_features: list[str], categorical_features: list[str]) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    names: list[str] = []
    names.extend(numeric_features)
    if categorical_features:
        encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        names.extend(encoder.get_feature_names_out(categorical_features).tolist())
    return names


def feature_importance(pipeline: Pipeline, numeric_features: list[str], categorical_features: list[str]) -> list[dict[str, float | str]]:
    model = pipeline.named_steps["model"]
    names = extract_feature_names(pipeline, numeric_features, categorical_features)

    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(np.ravel(model.coef_))
        if values.size != len(names):
            values = np.mean(np.abs(model.coef_), axis=0)
    else:
        return []

    total = float(np.sum(np.abs(values))) or 1.0
    pairs = sorted(zip(names, values), key=lambda item: abs(float(item[1])), reverse=True)[:12]
    return [{"feature": str(name), "importance": float(abs(value) / total)} for name, value in pairs]


def feature_controls(X: pd.DataFrame, numeric_features: list[str], categorical_features: list[str]) -> dict[str, Any]:
    controls: dict[str, Any] = {}

    for feature in categorical_features:
        values = X[feature].dropna().astype(str).sort_values().unique().tolist()
        controls[feature] = {"type": "select", "options": values[:50]}

    for feature in numeric_features:
        values = pd.to_numeric(X[feature], errors="coerce").dropna()
        if values.empty:
            controls[feature] = {"type": "number", "min": None, "max": None, "step": "any", "default": ""}
            continue

        unique_values = sorted(values.unique().tolist())
        if len(unique_values) <= 50:
            is_integer_options = bool((values % 1 == 0).all())
            controls[feature] = {
                "type": "select_number",
                "options": [int(value) if is_integer_options else round(float(value), 2) for value in unique_values],
            }
            continue

        min_value = float(values.min())
        max_value = float(values.max())
        median_value = float(values.median())
        is_integer = bool((values % 1 == 0).all())
        controls[feature] = {
            "type": "number",
            "min": int(min_value) if is_integer else min_value,
            "max": int(max_value) if is_integer else max_value,
            "step": 1 if is_integer else "any",
            "default": int(median_value) if is_integer else round(median_value, 2),
        }

    return controls


def train_from_csv(csv_path: Path, model_path: Path, metadata_path: Path) -> TrainingResult:
    df = load_csv(csv_path)
    target = choose_target_column(df)
    df = df.dropna(subset=[target])
    original_rows = int(df.shape[0])
    if len(df) > MAX_TRAIN_ROWS:
        df = df.sample(MAX_TRAIN_ROWS, random_state=42)
    y = df[target]
    X = df.drop(columns=[target])
    problem_type = infer_problem_type(y)

    if problem_type == "classification":
        stratify = y if y.nunique(dropna=True) > 1 and y.value_counts().min() >= 2 else None
    else:
        stratify = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.22,
        random_state=42,
        stratify=stratify,
    )

    preprocessor, numeric_features, categorical_features = build_preprocessor(X)
    results: list[dict[str, Any]] = []
    best_name = ""
    best_pipeline: Pipeline | None = None
    best_metrics: dict[str, float] | None = None

    for name, model in candidate_models(problem_type).items():
        pipeline = Pipeline(steps=[("preprocessor", clone(preprocessor)), ("model", model)])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = evaluate(problem_type, y_test, predictions)
        results.append({"name": name, **metrics})

        if best_metrics is None or metrics["score"] > best_metrics["score"]:
            best_name = name
            best_pipeline = pipeline
            best_metrics = metrics

    if best_pipeline is None or best_metrics is None:
        raise RuntimeError("No model could be trained.")

    importance = feature_importance(best_pipeline, numeric_features, categorical_features)
    controls = feature_controls(X, numeric_features, categorical_features)
    artifact = {
        "pipeline": best_pipeline,
        "target": target,
        "problem_type": problem_type,
        "features": X.columns.tolist(),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "feature_controls": controls,
        "best_model_name": best_name,
        "feature_importance": importance,
    }

    metadata = {
        "dataset": str(csv_path),
        "rows": int(df.shape[0]),
        "source_rows": original_rows,
        "columns": int(df.shape[1]),
        "target": target,
        "problem_type": problem_type,
        "best_model": best_name,
        "best_metrics": best_metrics,
        "models": sorted(results, key=lambda item: item["score"], reverse=True),
        "features": X.columns.tolist(),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "feature_controls": controls,
        "feature_importance": importance,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return TrainingResult(artifact=artifact, metadata=metadata)
