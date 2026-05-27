#!/usr/bin/env bash
set -euo pipefail

python3 -m venv venv
./venv/bin/python -m pip install --upgrade pip
./venv/bin/pip install -r requirements.txt

dataset=$(find data -maxdepth 1 -name "*.csv" | head -n 1 || true)
if [ -n "$dataset" ]; then
  ./venv/bin/python scripts/train_model.py "$dataset"
fi

echo "Setup complete. Start the app with: ./venv/bin/python app.py"
