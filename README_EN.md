# BDC2026 — Standalone CatBoost Solution (M3 CatBoost YetiRank)

A self-contained mini project that selects the **Top-5 HS300 stocks** most likely to have the highest return over the next week (buy at T+1 open, sell at T+5 open), with equal weights.

- Scoring: `R = Σ 0.2 × (open_T+5 − open_T+1) / open_T+1`
- Output: `result.csv` (`stock_id, weight`, 5 rows, weight 0.2 each)
- Model: **M3_CATBOOST_YETIRANK** (pure CatBoost, no D4 / Transformer fusion)

---

## 1. Why This Approach

### 1.1 The task is cross-sectional ranking
The competition asks us to pick the 5 stocks with the highest one-week return among 300 HS300 constituents. This is a typical **listwise / pairwise ranking** problem:

- We care about *relative order*, not exact return values.
- All stocks on the same trading day form one query; only cross-stock comparisons matter.
- The model should therefore optimize a **ranking loss**, not plain RMSE regression.

### 1.2 Why CatBoost + YetiRank
Several routes were compared in the research repository:

| Approach | Problem |
|---|---|
| Official baseline StockTransformer (dual-model S1 blend) | GPU-dependent, heavy, seed-sensitive, and the two feature versions diverged (high-price semis vs low-price banks) |
| D4 SET-Transformer | Good cross-stock attention, but high variance across seeds (1.5%–2.2%); needs multi-seed aggregation to stabilize |
| **M3 CatBoost YetiRank (this project)** | **Single model, CPU-friendly, stable, reproducible, lightweight** |

Reasons for choosing **M3 CatBoost YetiRank**:

1. **Ranking objective matches**: `YetiRank` is CatBoost's ranking loss, naturally suited to "pick the top-k".
2. **Friendly to price/volume features**: CatBoost natively handles numeric features and missing values.
3. **Stable and reproducible**: fixed seed 42 + deterministic threads; two identical inferences produce bit-identical output.
4. **Low engineering cost**: CPU training ≈ 20 s, inference < 1 s, model only 45 KB, fully offline, tiny Docker image.
5. **Backed by experiments**: 71-fold walk-forward average weekly return **2.126%**; positive alpha retained on the locked segment (see Section 8).

---

## 2. Data & Labels

### 2.1 Data source
- **BaoStock** free public API only (same source as the official baseline), back-adjusted (adjustflag=1).
- Input is the official 12-column Chinese-header OHLCV CSV, supporting two layouts:
  - `stock_data.csv` (unified history)
  - `train.csv` + `test.csv` (official split)

### 2.2 Input normalization (key anti-leakage engineering)
- Normalize stock codes to 6 digits (with leading zeros) and dates to trading days.
- For `train.csv + test.csv`, the panel is **truncated to the max date of train.csv** — the test segment never participates in feature construction or prediction-date selection.
- Duplicate keys, invalid codes, and non-finite values are validated and fail fast.

### 2.3 Label definition
- For each trading day T (feature_date):
  - `buy_date = T+1`, buy price = that day's `open`;
  - `sell_date = T+5`, sell price = that day's `open`;
  - `future_5d_return = sell_open_t5 / buy_open_t1 − 1`.
- Labels are only created when **both ends are executable** (not suspended, valid positive open), avoiding fake returns from suspensions.
- Converted to a cross-sectional rank level `top_tail_relevance` (0–6): the higher the return rank, the higher the level — guiding the model toward tail winners, which is where the payoff in this format comes from.

### 2.4 Causal cleaning (core data engineering)
- **Suspension detection**: rows with all of volume/amount/turnover/pct_change missing, identical OHLC, and zero amplitude/price-change are treated as suspended.
- **Dividend/split break handling**: per stock, detect a jump between preclose and previous close, then causally re-adjust using that day's pct_change (only current and past information), avoiding breaks polluting momentum/volatility features.
- All cleaning uses only data at or before T — **no lookahead**.

---

## 3. Feature Engineering: Why These 32

Features = **13 base price/volume features + 13 cross-sectional ranks + 6 market-state features**.

### 3.1 13 base features (per-stock)
| Group | Features | Motivation |
|---|---|---|
| Momentum | `return_1d/5d/20d/60d` | Capture short-to-mid-term trend strength (momentum effect) |
| Volatility | `volatility_5d/20d` | Characterize risk; help spot high-volatility opportunities |
| Amplitude | `amplitude_5d` | Average intraday range, reflecting activity |
| Liquidity | `turnover_5d`, `volume_ratio_5_20`, `amount_ratio_5_20` | Turnover, volume and amount expansion/contraction — capital attention |
| Moving-average / mean reversion | `close_to_ma5`, `close_to_ma20`, `close_to_high20` | Position relative to MAs and the 20-day high — overbought/oversold and breakout |

These 5 dimensions (momentum, volatility, amplitude, liquidity, MA position) cover the most important price/volume signals for A-share short-term stock selection, and all are computable causally from the official 12-column CSV.

### 3.2 13 cross-sectional rank features
Percentile rank within the same trading day for each base feature:
```
cs_rank_return_1d, cs_rank_return_5d, ..., cs_rank_close_to_high20
```
**Why**:
- We want the *strongest stocks in the cross-section*; absolute values depend heavily on price scale and market cap.
- Cross-sectional ranks are **scale-free and market-return-invariant**, directly expressing "how strong is this stock among the 300 today".
- Explicitly feeding relative positions helps tree models reduce dependence on absolute prices.

### 3.3 6 market-state (regime) features
```
market_return_1d/5d/20d, market_volatility_20d, market_breadth_1d, market_dispersion_1d
```
Aggregated from the equal-weighted market:
- Market returns (1/5/20d) → bull/bear/range regime;
- Market volatility → risk appetite;
- Breadth (fraction of rising stocks) and dispersion → market structure (broad rally vs divergence).

**Why**: The same "high momentum" means different things under different regimes (chasing strength in a broad rally vs picking winners in a divergence). Providing regime as context lets the tree split conditionally and generalize better.

### 3.4 Causality guarantees
- All rolling statistics are grouped by stock and only look backward;
- Cross-sectional ranks are computed only on data available that day;
- Market features are aggregated only from current and past stock rows;
- A feature at time T is completely independent of information after T.

---

## 4. Model & Training

### 4.1 Model
- **Algorithm**: CatBoost `YetiRank` (ranking loss)
- **Target**: `top_tail_relevance` (levels 0–6)
- **Query grouping (qid)**: one feature_date = one query (one ranking group per trading day)

### 4.2 Hyperparameters and rationale
| Parameter | Value | Why |
|---|---|---|
| `iterations` | 120 | Frozen experiments confirmed 120 rounds is enough and not overfit (diminishing returns beyond) |
| `depth` | 4 | Shallow trees prevent overfitting on ~250k rows / 844 queries; deeper trees memorize noise |
| `learning_rate` | 0.05 | Gentle step size, stable convergence with 120 rounds |
| `l2_leaf_reg` | 5.0 | Leaf L2 regularization, further reduces overfitting |
| `random_strength` | 0.5 | Splitting randomness for a balance of stability and generalization |
| `bootstrap_type` | Bernoulli | Bernoulli row sampling, well suited to ranking tasks |
| `subsample` | 0.85 | Each tree uses 85% of rows for ensemble diversity |
| `random_seed` | 42 | Fixed seed for bit-exact reproducibility |
| `loss_function` | YetiRank | Listwise ranking loss, directly optimizes "selecting the right top-k" |
| `task_type` | CPU | No GPU needed; runs on any evaluation machine |
| `thread_count` | 4 | Matches target hardware (i7 / RTX 4060 class), balancing speed and stability |
| `allow_writing_files` | False | Forbids CatBoost temp files; clean and reproducible |

### 4.3 Training data
- Training start: `2022-10-18` (4-year causal panel; first 60 days used as warm-up for rolling features).
- Only the **development** partition with executable labels is used (~250k rows, 844 daily queries).
- No locked/holdout labels are read; no future information is used.

### 4.4 Training flow (`src/train.py`)
1. Read official input → normalize + causal cleaning → panel
2. Build 32 features (`features.py`)
3. Build T+1→T+5 labels + top-tail relevance (`pipeline.build_labels`)
4. Merge into a training frame, generate qid per feature_date
5. Train CatBoost YetiRank (seed 42, parameters above)
6. Save `primary_model.cbm` + `train_metadata.json`

### 4.5 Resources (measured)
- Full training: ≈ **19 s** (CPU, 250k rows × 844 queries)
- Inference: ≈ **0.6–1 s** (300 candidates)
- Model size: **45 KB**
- Peak memory: ≈ 1 GB, well within target limits

---

## 5. Inference & Output

### 5.1 Inference flow (`src/predict.py`)
1. Read input → normalize + causal cleaning → panel
2. Build 32 features
3. Take the last trading day T and the **tradable (non-suspended)** candidates
4. Score all candidates with M3 CatBoost
5. **Double-run consistency check**: two consecutive inferences on the same input must be bit-identical, otherwise it fails
6. Sort by score descending (ties by code ascending), take Top-5, equal weight 0.2
7. Write `result.csv` + `prediction_manifest.json`

### 5.2 Output format
`result.csv`:
```
stock_id,weight
600000,0.2
601318,0.2
000651,0.2
601398,0.2
600519,0.2
```
`prediction_manifest.json`: prediction date, candidate count, model, Top-5, elapsed time, etc.

---

## 6. Engineering & Reproducibility

- **Offline**: no network access during training or inference; data is pre-bundled in `data/`.
- **Anti-leakage**: train/test layout is truncated to the max date of train.csv.
- **Determinism**: fixed seed + double-run verification + no temp files.
- **Config-driven**: strategy parameters centralized in `config/final_strategy_v1.json`.
- **Lightweight container**: `Dockerfile` installs only CatBoost/Numpy/Pandas/PyArrow — small image, CPU-only.
- **Input validation**: duplicate keys, invalid codes, non-finite values, and missing columns all fail fast.

---

## 7. Directory Structure

```
bdc2026-catboost/
├── src/                      All source code (self-contained)
│   ├── predict.py            Inference entry
│   ├── train.py              Training entry
│   ├── pipeline.py           Panel → features → candidates / training frame
│   ├── features.py           32 causal features
│   ├── cleaning.py           Causal adjustment/cleaning
│   └── official_snapshot.py  Official input normalization
├── models/                   Pretrained M3 CatBoost (primary_model.cbm + metadata)
├── config/final_strategy_v1.json
├── data/stock_data.csv       Sample input (10 stocks × 70 trading days)
├── output/                   Sample output (result.csv + prediction_manifest.json)
├── docs/DATA_SOURCE_STATEMENT.md
├── requirements.txt
├── Dockerfile
└── init.sh / train.sh / test.sh / run.sh
```

---

## 8. Validation Results (from historical experiments)

| Metric | Average weekly return | Notes |
|---|---|---|
| 71-fold walk-forward (development) | **2.126%** | M3 CatBoost seed 42, 32 features |
| Locked segment (60 daily folds) | mean 0.49% / median 0.81% | Closest to real evaluation; positive alpha even in a weak market |
| Inference reproducibility | bit-identical across two runs | enforced by the pipeline |

> Note: numbers above are from the historical experiment log, used to explain the design and tuning; single-window variance is high and final results depend on market conditions.

---

## 9. Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Inference (with bundled sample data)
python src/predict.py --input-dir data --output-dir output --model-dir models

# Use your own official data
python src/predict.py --input-dir /path/to/your/data --output-dir ./out --model-dir models

# Train from scratch
python src/train.py --input-dir data --model-dir ./models_runtime
```

Docker:
```bash
docker buildx build --platform linux/amd64 -t bdc2026-catboost .
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/output:/app/output" bdc2026-catboost
```

---

## 10. Data Source

Only the free public BaoStock API is used (same source as the official baseline). See `docs/DATA_SOURCE_STATEMENT.md`.
