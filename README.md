# BDC2026 — 单独 CatBoost 方案（M3 CatBoost YetiRank）

基于沪深300（HS300）成分股历史行情，预测未来一周收益最高的 **Top5 股票组合**（等权、权重和 = 1）的独立小项目。

- 交易规则：**T+1 开盘买入 → T+5 开盘卖出**
- 评分口径：`R = Σ 0.2 × (open_T+5 − open_T+1) / open_T+1`
- 输出：`result.csv`（`stock_id, weight` 两列，5 行，权重各 0.2）

> 这是**单独 CatBoost** 的方案（不包含 D4/SET-Transformer 融合，也没有 Transformer）。
> 模型为 **M3_CATBOOST_YETIRANK**：seed 42、120 轮、depth 4、32 个因果特征。

## 方法概述

- **模型**：CatBoost **YetiRank** 排序模型（单模型，seed=42）。
- **特征**：32 个因果量价特征（动量 / 波动 / 流动性 / 均线偏离 × 原值 + 截面排名，另加 6 个市场状态特征），
  任一交易日的特征只使用该日及之前的信息。
- **标签**：T+1 开盘 → T+5 开盘收益的截面名次分级（top-tail relevance 0–6），
  仅使用买卖两端均可执行（非停牌、开盘价有效）的样本训练。
- **预测日**：T = 输入数据（若为 train/test 布局则截断到 train 最大日期）的最后一个交易日。
- **选股**：在 T 日可交易（非停牌）的候选内，按模型分数降序取 Top5，等权 0.2。

## 目录结构

```
bdc2026-catboost/
├── src/                  # 全部源码（自包含）
│   ├── predict.py        # 推理入口
│   ├── train.py          # 训练入口
│   ├── pipeline.py       # 输入面板 → 特征 → 候选 / 训练帧
│   ├── features.py       # 32 个因果特征
│   ├── cleaning.py       # 因果复权/清洗
│   └── official_snapshot.py
├── models/               # 预训练 M3 CatBoost（primary_model.cbm）
├── config/final_strategy_v1.json
├── data/                 # 示例输入（stock_data.csv，10 只 × 70 个交易日）
├── output/               # 示例输出（result.csv + prediction_manifest.json）
├── docs/DATA_SOURCE_STATEMENT.md
├── requirements.txt
├── Dockerfile
└── init.sh / train.sh / test.sh / run.sh
```

## 环境与安装

- Python 3.10+
- 依赖：`catboost`, `numpy`, `pandas`, `pyarrow`

```bash
pip install -r requirements.txt
```

## 输入格式

输入目录需包含以下任一文件（12 列中文表头，来自官方/基准代码）：

- `stock_data.csv`（统一行情），或
- `train.csv` + `test.csv`（官方划分布局，会自动截断到 train 最大日期，绝不使用 test 段参与特征与预测）

列名（官方 12 列）：

```
股票代码, 日期, 开盘, 收盘, 最高, 最低, 成交量, 成交额, 振幅, 涨跌额, 换手率, 涨跌幅
```

仓库内置 `data/stock_data.csv` 作为可直接运行的示例（10 只股票、70 个交易日）。

## 快速开始（推理）

```bash
# 使用仓库内置示例数据
python src/predict.py --input-dir data --output-dir output --model-dir models

# 使用你自己的官方数据
python src/predict.py --input-dir /path/to/your/data --output-dir ./out --model-dir models
```

输出：

- `output/result.csv`：`stock_id,weight`，Top5 等权 0.2
- `output/prediction_manifest.json`：预测日、候选数、模型、Top5、耗时等

## 训练（可选）

预训练模型已打包在 `models/primary_model.cbm`，日常使用无需重训。如需从输入数据完整复现：

```bash
python src/train.py --input-dir data --model-dir ./models_runtime
```

训练会使用 `build_training_frame` 生成可执行样本，用 CatBoost YetiRank（seed=42、120 轮）训练并保存 `primary_model.cbm`。

## Docker

```bash
docker buildx build --platform linux/amd64 -t bdc2026-catboost .
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/output:/app/output" bdc2026-catboost
```

容器内约定：

- 输入 `/app/data`（`stock_data.csv` 或 `train.csv`+`test.csv`）
- 输出 `/app/output/result.csv`
- `run.sh` = init + train + test；如需只推理，可单独执行 `/bin/sh /app/test.sh`

## 可复现性

- 随机种子固定 42，CatBoost 使用确定性设置。
- 推理内置双跑一致性校验：同一模型同一输入连续两次预测必须逐位一致，否则报错退出。
- 特征与清洗均为因果口径（只用 T 日及之前信息），无未来函数。

## 数据来源

仅使用 BaoStock 免费公开接口（与大赛基准代码同源），详见 `docs/DATA_SOURCE_STATEMENT.md`。
