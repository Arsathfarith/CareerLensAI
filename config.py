import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
IS_VERCEL = bool(os.environ.get("VERCEL"))
RUNTIME_DIR = Path("/tmp/careerlensai") if IS_VERCEL else BASE_DIR


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "career-lens-ai-dev")
    IS_SERVERLESS = IS_VERCEL
    DATA_DIR = BASE_DIR / "data"
    MODEL_DIR = BASE_DIR / "models"
    LOG_DIR = RUNTIME_DIR / "logs"
    MODEL_PATH = MODEL_DIR / "best_model.pkl"
    METADATA_PATH = MODEL_DIR / "model_metadata.json"
    PREDICTION_LOG_PATH = LOG_DIR / "predictions.jsonl"
    MAX_CONTENT_LENGTH = 32 * 1024 * 1024
