"""CatBoost 训练入口：读官方输入 → 32 特征 + 标签 → 训练 M3 CatBoost YetiRank。

用法:
  python src/train.py [--input-dir data] [--model-dir models_runtime]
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
from catboost import CatBoostRanker, Pool  # noqa: E402

from features import FEATURE_COLUMNS  # noqa: E402
from pipeline import (  # noqa: E402
    build_features,
    build_labels,
    build_training_frame,
    load_input_panel,
)

APP = Path(__file__).resolve().parents[1]

SEED = 42
TRAIN_START = "2022-10-18"

M3_PARAMS = {
    "iterations": 120,
    "depth": 4,
    "learning_rate": 0.05,
    "l2_leaf_reg": 5.0,
    "random_strength": 0.5,
    "bootstrap_type": "Bernoulli",
    "subsample": 0.85,
    "thread_count": 4,
    "task_type": "CPU",
    "verbose": False,
    "allow_writing_files": False,
    "loss_function": "YetiRank",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default=None)
    ap.add_argument("--model-dir", default=None)
    args = ap.parse_args()
    t0 = time.time()

    input_dir = Path(args.input_dir) if args.input_dir else APP / "data"
    model_dir = Path(args.model_dir) if args.model_dir else APP / "models_runtime"
    model_dir.mkdir(parents=True, exist_ok=True)

    panel = load_input_panel(input_dir)
    print(f"panel {panel.shape} {panel['date'].min().date()} -> {panel['date'].max().date()}",
          flush=True)
    features = build_features(panel)
    labels = build_labels(panel)
    train = build_training_frame(features, labels, TRAIN_START)
    print(f"train rows={len(train)} dates={train['date'].nunique()} "
          f"({time.time() - t0:.0f}s)", flush=True)

    pool = Pool(
        train[FEATURE_COLUMNS],
        label=train["top_tail_relevance"].astype(np.int32),
        group_id=train["qid"].astype(np.int32),
        feature_names=FEATURE_COLUMNS,
    )
    model = CatBoostRanker(**M3_PARAMS, random_seed=SEED)
    model.fit(pool)
    model_path = model_dir / "primary_model.cbm"
    model.save_model(str(model_path))

    manifest = {
        "model_id": "M3_CATBOOST_YETIRANK",
        "seed": SEED,
        "loss_function": "YetiRank",
        "train_rows": int(len(train)),
        "train_dates": int(train["date"].nunique()),
        "train_max_feature_date": str(train["date"].max().date()),
        "feature_columns": FEATURE_COLUMNS,
        "model_size_bytes": model_path.stat().st_size,
        "elapsed_seconds": time.time() - t0,
    }
    (model_dir / "train_metadata.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8"
    )
    print(f"ALL DONE -> {model_path} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
