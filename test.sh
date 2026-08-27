#!/bin/sh
set -eu
INPUT_DIR="${THU_BDC_INPUT_DIR:-/app/data}"
OUTPUT_DIR="${THU_BDC_OUTPUT_DIR:-/app/output}"
MODEL_DIR="${THU_BDC_MODEL_DIR:-}"
if [ -z "$MODEL_DIR" ] && [ -f /app/models_runtime/primary_model.cbm ]; then
  MODEL_DIR="/app/models_runtime"
fi
if [ -z "$MODEL_DIR" ]; then
  MODEL_DIR="/app/models"
fi
exec python src/predict.py --input-dir "$INPUT_DIR" --output-dir "$OUTPUT_DIR" --model-dir "$MODEL_DIR"
