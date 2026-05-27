from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


class Config:
    SECRET_KEY = "career-lens-ai-dev"
    DATA_DIR = BASE_DIR / "data"
    MODEL_DIR = BASE_DIR / "models"
    LOG_DIR = BASE_DIR / "logs"
    MODEL_PATH = MODEL_DIR / "best_model.pkl"
    METADATA_PATH = MODEL_DIR / "model_metadata.json"
    PREDICTION_LOG_PATH = LOG_DIR / "predictions.jsonl"
    MAX_CONTENT_LENGTH = 32 * 1024 * 1024
