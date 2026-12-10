#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Use the currently activated Python / conda environment
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
echo "[run.sh] Using Python: $PYTHON_BIN ($("$PYTHON_BIN" --version))"

if [ -z "${GEMINI_API_KEY:-}" ] && [ -z "${GOOGLE_API_KEY:-}" ]; then
  echo "Error: GEMINI_API_KEY is not set. Run: export GEMINI_API_KEY=\"your-key\"" >&2
  exit 1
fi

export PYDANTIC_AI_NO_BANNER=1

# Install core synthclaw and all benchmark dependencies into the currently active env if missing
echo "[run.sh] Ensuring dependencies are installed in the active environment..."
"$PYTHON_BIN" -m pip install -q -e ../../..
"$PYTHON_BIN" -m pip install -q -e ".[llm,cv]"

"$PYTHON_BIN" scripts/run_optimization.py --config configs/experiment.yaml --agent llm --model "${LLM_MODEL:-google:gemini-3.5-flash-lite}"
"$PYTHON_BIN" scripts/generate_dataset.py
"$PYTHON_BIN" scripts/train_segmentation.py
"$PYTHON_BIN" scripts/analyse_results.py
