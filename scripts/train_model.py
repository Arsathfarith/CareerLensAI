import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import Config
from app.ml.trainer import train_from_csv


def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Config.DATA_DIR / "sample_career_dataset.csv"
    result = train_from_csv(csv_path, Config.MODEL_PATH, Config.METADATA_PATH)
    print(f"Best model: {result.metadata['best_model']}")
    print(f"Target: {result.metadata['target']}")
    print(f"Problem type: {result.metadata['problem_type']}")
    print(f"Saved: {Config.MODEL_PATH}")


if __name__ == "__main__":
    main()
