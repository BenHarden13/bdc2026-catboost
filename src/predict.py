"""CatBoost 推理入口：读官方输入 → 32 因果特征 → M3 CatBoost 打分 → result.csv。

用法:
  python src/predict.py [--input-dir data] [--output-dir output] [--model-dir models]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from catboost import CatBoostRanker  # noqa: E402

from features import FEATURE_COLUMNS  # noqa: E402
from pipeline import build_candidate_frame, build_features, load_input_panel  # noqa: E402

APP = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--model-dir", default=None)
    args = ap.parse_args()
    t0 = time.time()

    input_dir = Path(args.input_dir) if args.input_dir else (
        Path("/app/data") if Path("/app/data").exists() else APP / "data"
    )
    output_dir = Path(args.output_dir) if args.output_dir else (
        Path("/app/output") if Path("/app/output").exists() else APP / "output"
    )
    model_dir = Path(args.model_dir) if args.model_dir else APP / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "primary_model.cbm"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    panel = load_input_panel(input_dir)
    features = build_features(panel)
    candidate, t_date = build_candidate_frame(features)
    print(f"T={t_date.date()} candidates={len(candidate)} model={model_path}",
          flush=True)

    model = CatBoostRanker()
    model.load_model(str(model_path))
    first = np.asarray(model.predict(candidate[FEATURE_COLUMNS]), dtype=np.float64)
    second = np.asarray(model.predict(candidate[FEATURE_COLUMNS]), dtype=np.float64)
    if not np.array_equal(first, second):
        raise AssertionError("Repeated inference differs")
    if not np.isfinite(first).all():
        raise AssertionError("Non-finite scores")

    result = candidate[["code"]].copy()
    result["score"] = first
    result = result.sort_values(["score", "code"], ascending=[False, True]).reset_index(drop=True)
    top = result.head(5).copy()
    top["weight"] = 0.2
    top["stock_id"] = top["code"].str.split(".").str[1]

    out_csv = output_dir / "result.csv"
    top[["stock_id", "weight"]].to_csv(out_csv, index=False, encoding="utf-8")
    manifest = {
        "prediction_date_T": str(t_date.date()),
        "candidates": int(len(candidate)),
        "model": "M3_CATBOOST_YETIRANK",
        "model_path": str(model_path),
        "top": top[["stock_id", "weight"]].to_dict("records"),
        "elapsed_seconds": time.time() - t0,
    }
    (output_dir / "prediction_manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8"
    )
    print(json.dumps(manifest["top"]), flush=True)
    print(f"result -> {out_csv} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
