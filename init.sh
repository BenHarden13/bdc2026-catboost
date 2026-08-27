#!/bin/sh
set -eu
python -c "import catboost, numpy, pandas, pyarrow; print('runtime dependencies OK')"
INPUT_DIR="${THU_BDC_INPUT_DIR:-/app/data}"
if [ ! -f "$INPUT_DIR/stock_data.csv" ] && { [ ! -f "$INPUT_DIR/train.csv" ] || [ ! -f "$INPUT_DIR/test.csv" ]; }; then
  echo "Official input requires stock_data.csv or train.csv + test.csv under $INPUT_DIR" >&2
  exit 2
fi
