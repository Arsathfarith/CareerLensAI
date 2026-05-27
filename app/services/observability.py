import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STARTED_AT = time.time()


def read_json(path: Path, fallback: Any) -> Any:
    try:
        if not path.exists():
            return fallback
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return fallback


def append_prediction_log(path: Path, payload: dict[str, Any], result: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "input": payload,
            "prediction": result.get("prediction"),
            "model": result.get("best_model"),
            "problem_type": result.get("problem_type"),
        }
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
    except OSError:
        return


def recent_prediction_logs(path: Path, limit: int = 25) -> list[dict[str, Any]]:
    try:
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
        return [json.loads(line) for line in lines if line.strip()]
    except (OSError, json.JSONDecodeError):
        return []


def health(model_path: Path, metadata_path: Path, log_path: Path) -> dict[str, Any]:
    logs = recent_prediction_logs(log_path, limit=200)
    return {
        "api_status": "online",
        "model_loaded": model_path.exists(),
        "metadata_available": metadata_path.exists(),
        "prediction_count": len(logs),
        "uptime_seconds": int(time.time() - STARTED_AT),
        "python": platform.python_version(),
        "system": platform.system(),
    }
