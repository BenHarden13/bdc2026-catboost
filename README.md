# BDC2026 — 单独 CatBoost 方案（M3 CatBoost YetiRank）

基于沪深300（HS300）成分股历史行情，预测未来一周（T+1 开盘买入、T+5 开盘卖出）收益最高的 **Top5 股票组合**（等权、权重和 = 1）的独立小项目。

- 评分口径：`R = Σ 0.2 × (open_T+5 − open_T+1) / open_T+1`
- 输出：`result.csv`（`stock_id, weight` 两列，5 行，权重各 0.2）
- 模型：**M3_CATBOOST_YETIRANK**（单独 CatBoost，不含 D4/Transformer 融合）

> 🌐 English version: [README_EN.md](README_EN.md)

---

## 1. 为什么选这个方案

### 1.1 任务本质是“截面排序”
比赛不是做收益回归，而是要在 300 只 HS300 成分股里选出未来一周收益最高的 5 只。这是一个典型的 **listwise / pairwise 排序问题**：

- 我们需要的是“相对顺序”，而不是精确的收益率数值；
- 同一交易日内所有股票组成一个 query，跨股票之间才有意义；
- 因此模型应当以“排序损失”为目标，而不是纯 RMSE 回归。

### 1.2 为什么是 CatBoost + YetiRank
在仓库的多轮实验中比较过多种路线：

| 方案 | 问题 |
|---|---|
| 官方基线 StockTransformer（双模型 S1 融合） | 依赖 GPU、训练/推理重、种子敏感、不同特征版本倾向（高价半导体 vs 低价银行）差异大 |
| D4 SET-Transformer | 截面注意力效果好，但种子间方差大（1.5%–2.2%），需要多种子聚合才稳定 |
| **M3 CatBoost YetiRank（本方案）** | **单模型、CPU 可跑、稳定、可复现、轻量** |

最终选择 **M3 CatBoost YetiRank** 的核心理由：

1. **排序目标匹配**：`YetiRank` 是 CatBoost 专门为排序设计的损失，天然适配“选 Top-k”。
2. **对量价特征友好**：CatBoost 原生处理数值特征、缺失值，对量价特征无需复杂归一化。
3. **稳定可复现**：固定 seed=42 + 确定性线程，同一输入两次推理逐位一致。
4. **工程代价小**：CPU 训练约 20 秒、推理 <1 秒，模型仅 45KB，Docker 包可控制在很小体积，完全离线。
5. **历史实验验证**：71 折 walk-forward 平均单周收益 **2.126%**；在 locked 段（最接近真实评测）仍保持正 alpha（详见第 8 节）。

---

## 2. 数据与标签

### 2.1 数据来源
- 仅使用 **BaoStock 免费公开接口**（与大赛基准代码同源），后复权口径（adjustflag=1）。
- 输入为官方 12 列中文表头行情，兼容两种布局：
  - `stock_data.csv`（统一行情）
  - `train.csv` + `test.csv`（官方划分布局）

### 2.2 输入规范化（防泄漏的关键工程点）
- 统一把股票代码规范为 6 位（含前导零），日期归一化到交易日。
- 若为 `train.csv + test.csv` 布局，**自动把面板截断到 train 最大日期**——test 段绝不参与特征计算和预测日选择，从源头杜绝评测期泄漏。
- 校验重复键、非法代码、非有限数值，任一异常直接报错。

### 2.3 标签定义
- 对每个交易日 T（feature_date），取：
  - `buy_date = T+1`，买入价 = 当日 open；
  - `sell_date = T+5`，卖出价 = 当日 open；
  - `future_5d_return = sell_open_t5 / buy_open_t1 − 1`。
- 只在**买卖两端都可执行**（非停牌、开盘价有效且 >0）的样本上打标签，避免用停牌造成的假收益训练。
- 按截面名次映射为 `top_tail_relevance`（0–6）：越靠前（收益越高）等级越高，引导模型关注“尾部暴涨股”——这正是本赛制的收益来源。

### 2.4 因果清洗（数据工程的核心）
- **停牌识别**：用“量/额/换手/涨跌幅全缺失 + 四价全相等 + 振幅/涨跌额为 0”识别停牌日，不把停牌日当作真实价格变化。
- **除权断点处理**：逐股票检测“前收与上一收盘的比例跳变”，用当日涨跌幅做因果连续化（只用当日及之前信息），避免复权口径断层污染动量/波动特征。
- 全部清洗逻辑只依赖“当日及之前”数据，**无任何未来函数**。

---

## 3. 特征工程：为什么是这 32 个

特征 = **13 个基础量价特征 + 13 个截面排名特征 + 6 个市场状态特征**。

### 3.1 13 个基础特征（个股自身）
| 类别 | 特征 | 动机 |
|---|---|---|
| 动量 | `return_1d/5d/20d/60d` | 捕捉短期到中期的趋势强度（动量效应） |
| 波动 | `volatility_5d/20d` | 刻画风险，辅助识别高波动机会/规避异常 |
| 振幅 | `amplitude_5d` | 当日日内波动的均值，反映活跃度 |
| 流动性 | `turnover_5d`, `volume_ratio_5_20`, `amount_ratio_5_20` | 换手、量能、金额的相对放大/萎缩，捕捉资金关注度 |
| 均线/回归 | `close_to_ma5`, `close_to_ma20`, `close_to_high20` | 相对均线与区间高点的位置，刻画超买超卖与突破状态 |

**为什么这么组合**：这 5 个维度（动量、波动、振幅、流动性、均线位置）覆盖了 A 股短线选股最主要的量价信息，且全部可由 12 列官方行情直接、无未来地计算。

### 3.2 13 个截面排名特征（跨股票相对强弱）
对每个基础特征做“同一交易日内的百分位 rank”：
```
cs_rank_return_1d, cs_rank_return_5d, ..., cs_rank_close_to_high20
```
**为什么**：
- 我们要选的是“横截面最强”的股票，个股绝对数值受价格量纲、股本规模影响大；
- 截面排名天然**去量纲、去市场整体涨跌**，直接表达“今天谁在 300 只里排得靠前”；
- 对 CatBoost 这类树模型，把“相对位置”显式喂进去，能显著降低对绝对价格的依赖。

### 3.3 6 个市场状态特征（regime）
```
market_return_1d/5d/20d, market_volatility_20d, market_breadth_1d, market_dispersion_1d
```
由全市场等权聚合得到：
- 市场涨跌幅（1/5/20 日）→ 判断牛/熊/震荡；
- 市场波动 → 风险偏好环境；
- 上涨广度（上涨家数占比）与离散度 → 市场结构（普涨还是分化）。

**为什么**：同一个“高动量”在不同市场状态下含义完全不同（普涨时追强 vs 分化时选强），把 regime 作为上下文特征能帮助树模型在条件上分裂，提升跨市场状态泛化。

### 3.4 因果性保证
- 所有滚动统计（rolling / shift）都按股票分组、只回看过去；
- 截面 rank 只统计“当日”已发生的数据；
- 市场特征也只由当日及之前的个股聚合而来；
- 特征在 `T` 日的取值与 `T` 之后的信息完全无关。

---

## 4. 模型与训练

### 4.1 模型
- **算法**：CatBoost `YetiRank`（排序损失）
- **目标**：`top_tail_relevance`（0–6 等级）
- **查询分组（qid）**：一个 feature_date 为一个 query，即每个交易日一个排序组

### 4.2 超参数与为什么
| 参数 | 取值 | 为什么 |
|---|---|---|
| `iterations` | 120 | 冻结实验确认 120 轮足够收敛且不过拟合（更大轮数提升有限） |
| `depth` | 4 | 浅树防过拟合；训练约 25 万行、844 个 query，深树易记住噪声 |
| `learning_rate` | 0.05 | 温和步长，配合 120 轮稳定收敛 |
| `l2_leaf_reg` | 5.0 | 叶子 L2 正则，进一步抑制过拟合 |
| `random_strength` | 0.5 | 树分裂的随机化强度，兼顾稳定性与泛化 |
| `bootstrap_type` | Bernoulli | 伯努利抽样做行采样，适合排序任务 |
| `subsample` | 0.85 | 每棵树用 85% 样本，增加集成多样性 |
| `random_seed` | 42 | 固定种子，保证逐位可复现 |
| `loss_function` | YetiRank | listwise 排序损失，直接优化“选对 Top-k” |
| `task_type` | CPU | 不依赖 GPU，任何评测机可跑 |
| `thread_count` | 4 | 匹配目标机器（i7/4060 级别）多核，平衡速度与稳定 |
| `allow_writing_files` | False | 禁止 CatBoost 写临时文件，保证干净/可复现 |

### 4.3 训练数据
- 训练起点：`2022-10-18`（4 年因果面板，前 60 天用于序列/滚动特征 warm-up）。
- 只用 **development 分区**的可执行样本（约 25 万行、844 个交易日 query）。
- 不使用 locked/holdout 标签，不做任何提前看未来。

### 4.4 训练流程（脚本 `src/train.py`）
1. 读官方输入 → 规范化 + 因果清洗 → 面板
2. 构建 32 特征（`features.py`）
3. 构建 T+1→T+5 标签 + top-tail relevance（`pipeline.build_labels`）
4. 合并成训练帧，按 feature_date 生成 qid
5. CatBoost YetiRank 训练（seed 42，参数见上）
6. 保存 `primary_model.cbm` + `train_metadata.json`

### 4.5 资源与耗时（实测）
- 完整训练：约 **19 秒**（CPU，25 万行 × 844 query）
- 推理：约 **0.6–1 秒**（300 只候选）
- 模型体积：**45KB**
- 内存：峰值约 1GB，远低于目标机限制

---

## 5. 推理与输出

### 5.1 推理流程（`src/predict.py`）
1. 读输入 → 规范化 + 因果清洗 → 面板
2. 构建 32 特征
3. 取最后一个交易日 T 的**可交易（非停牌）候选**
4. 用 M3 CatBoost 对全部候选打分
5. **双跑一致性校验**：同一输入连续两次推理必须逐位一致，否则报错
6. 按分数降序（分数相同按代码升序）取 Top5，等权 0.2
7. 写 `result.csv` + `prediction_manifest.json`

### 5.2 输出格式
`result.csv`：
```
stock_id,weight
600000,0.2
601318,0.2
000651,0.2
601398,0.2
600519,0.2
```
`prediction_manifest.json`：预测日、候选数、模型、Top5、耗时等。

---

## 6. 工程化与可复现

- **离线**：所有训练/推理不联网，数据预置在 `data/`。
- **防泄漏**：train/test 布局自动截断到 train 最大日期。
- **确定性**：固定 seed + 双跑校验 + 禁写临时文件。
- **配置驱动**：策略参数集中在 `config/final_strategy_v1.json`。
- **轻量容器**：`Dockerfile` 只装 CatBoost/Numpy/Pandas/PyArrow，体积小、CPU 可跑。
- **输入校验**：重复键、非法代码、非有限值、缺列等都会 fail-fast。

---

## 7. 目录结构

```
bdc2026-catboost/
├── src/                      全部源码（自包含）
│   ├── predict.py            推理入口
│   ├── train.py              训练入口
│   ├── pipeline.py           输入面板 → 特征 → 候选 / 训练帧
│   ├── features.py           32 个因果特征
│   ├── cleaning.py           因果复权/清洗
│   └── official_snapshot.py  官方输入规范化
├── models/                   预训练 M3 CatBoost（primary_model.cbm + 元数据）
├── config/final_strategy_v1.json
├── data/stock_data.csv       示例输入（10只 × 70个交易日）
├── output/                   示例输出（result.csv + prediction_manifest.json）
├── docs/DATA_SOURCE_STATEMENT.md
├── requirements.txt
├── Dockerfile
└── init.sh / train.sh / test.sh / run.sh
```

---

## 8. 验证结果（来自历史实验记录）

| 口径 | 平均单周收益 | 说明 |
|---|---|---|
| 71 折 walk-forward（development） | **2.126%** | M3 CatBoost seed42、32 特征 |
| locked 段（60 个每日折） | 均值 0.49% / 中位 0.81% | 最接近真实评测的时段，市场整体为负时仍保持正 alpha |
| 推理复现 | 两次逐位一致 | 管道内置校验 |

> 说明：以上为仓库历史实验记录中的数值，用于说明方案与调参依据；单窗口收益方差较大，最终成绩与市场状态有关。

---

## 9. 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 推理（使用内置示例数据）
python src/predict.py --input-dir data --output-dir output --model-dir models

# 用自己的官方数据
python src/predict.py --input-dir /path/to/your/data --output-dir ./out --model-dir models

# 从零训练
python src/train.py --input-dir data --model-dir ./models_runtime
```

Docker：
```bash
docker buildx build --platform linux/amd64 -t bdc2026-catboost .
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/output:/app/output" bdc2026-catboost
```

---

## 10. 数据来源

仅使用 BaoStock 免费公开接口（与大赛基准代码同源），详见 `docs/DATA_SOURCE_STATEMENT.md`。
