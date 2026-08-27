#!/bin/sh
set -eu
INPUT_DIR="${THU_BDC_INPUT_DIR:-/app/data}"
MODEL_DIR="${THU_BDC_MODEL_DIR:-/app/models_runtime}"
exec python src/train.py --input-dir "$INPUT_DIR" --model-dir "$MODEL_DIR"
