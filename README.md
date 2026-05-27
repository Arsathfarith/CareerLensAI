# CareerLens AI

CareerLens AI is an end-to-end Flask machine learning dashboard for career and salary prediction experiments. It uses a curated 1,000-row CSV dataset, automatically selects a likely target column, preprocesses mixed numeric and categorical features, trains multiple models, compares performance, saves the best model as `models/best_model.pkl`, and exposes predictions with explainability and observability.

## Features

- Flask backend with dashboard, training, prediction, and JSON API routes
- White.js frontend helper in `app/static/js/white.js`
- Responsive dashboard UI with model comparison charts
- Automatic target selection and feature preprocessing
- Regression and classification support
- Model comparison across linear, tree, forest, and ensemble candidates
- Pickle-compatible model persistence through `joblib`
- Explainable AI feature importance and per-prediction reason display
- API status, model health, monitoring counters, and prediction logs

## Setup

On Windows PowerShell:

```powershell
.\scripts\setup.ps1
.\venv\Scripts\python.exe app.py
```

On macOS/Linux:

```bash
bash scripts/setup.sh
./venv/bin/python app.py
```

Then open `http://127.0.0.1:5000`.

## Use Your Dataset

Place your CSV in `data/` or upload it from the Train Model page. If a CSV already exists in `data/`, the setup script trains it automatically. The training pipeline will:

1. Drop empty rows and columns.
2. Select the most likely prediction target.
3. Infer classification or regression.
4. Preprocess numeric and categorical columns.
5. Train and compare candidate models.
6. Save the best artifact to `models/best_model.pkl`.
7. Save metrics to `models/model_metadata.json`.

You can also train directly:

```powershell
.\venv\Scripts\python.exe scripts\train_model.py data\your_dataset.csv
```

## API

Status:

```http
GET /api/status
```

Metrics:

```http
GET /api/metrics
```

Prediction:

```http
POST /api/predict
Content-Type: application/json
```

Send JSON keys that match the feature names from the trained dataset.

## Vercel Deployment

This project includes `vercel.json` and `api/index.py` for Vercel Serverless Functions. The trained model file `models/best_model.pkl` must be committed and deployed with the app.

On Vercel, training uploads are disabled because serverless filesystems are read-only after deployment. Train locally with:

```powershell
.\venv\Scripts\python.exe scripts\train_model.py data\job_salary_prediction_dataset.csv.csv
```

Then commit and redeploy the updated `models/best_model.pkl` and `models/model_metadata.json`.
