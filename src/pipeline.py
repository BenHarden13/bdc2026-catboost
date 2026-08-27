"""共享管道：官方输入 → 因果面板 → 32 特征 → 标签。

关键修复（相对早期工程）：train.csv+test.csv 布局时，面板截断到 train.csv 的
最大日期——预测日与特征永远不会触及评分窗口（test 段）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURE_COLUMNS, build_causal_features
from official_snapshot import normalize_causal_panel

TOP_TAIL_LABEL_GAIN = [0, 1, 3, 7, 15, 31, 63]


def load_input_panel(input_dir: Path) -> pd.DataFrame:
    """Official csv dir (stock_data.csv or train.csv[+test.csv]) -> causal panel."""
    panel, _breaks, source = normalize_causal_panel(input_dir)
    panel["date"] = pd.to_datetime(panel["date"])
    if source["layout"] == "official_train_test_v1":
        train_csv = pd.read_csv(input_dir / "train.csv", usecols=[1])
        cutoff = pd.to_datetime(train_csv.iloc[:, 0]).max().normalize()
        panel = panel.loc[panel["date"] <= cutoff].copy()
    return panel.sort_values(["code", "date"]).reset_index(drop=True)


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    feats = build_causal_features(panel)
    keep = ["code", "date", "tradestatus", "is_suspended_on_feature_date", *FEATURE_COLUMNS]
    return feats[keep]


def top_tail_relevance(rank: pd.Series) -> np.ndarray:
    values = pd.to_numeric(rank, errors="coerce").to_numpy(dtype=np.float64)
    result = np.full(len(values), np.nan, dtype=np.float64)
    finite = np.isfinite(values)
    result[finite] = 0
    result[finite & (values <= 50)] = 1
    result[finite & (values <= 20)] = 2
    result[finite & (values <= 10)] = 3
    result[finite & (values <= 5)] = 4
    result[finite & (values <= 3)] = 5
    result[finite & (values <= 1)] = 6
    return result


def build_labels(panel: pd.DataFrame) -> pd.DataFrame:
    """T+1 open buy -> T+5 open sell labels on the panel's own trading calendar."""
    panel = panel.sort_values(["date", "code"]).copy()
    calendar = pd.DatetimeIndex(sorted(panel["date"].unique()))
    positions = {date: index for index, date in enumerate(calendar)}

    labels = panel[["code", "date", "is_suspended_on_feature_date"]].rename(
        columns={"date": "feature_date"}
    )
    fpos = labels["feature_date"].map(positions)
    labels["buy_date"] = fpos.map(
        lambda i: calendar[int(i) + 1] if int(i) + 1 < len(calendar) else pd.NaT
    )
    labels["sell_date"] = fpos.map(
        lambda i: calendar[int(i) + 5] if int(i) + 5 < len(calendar) else pd.NaT
    )

    endpoints = panel[["code", "date", "open", "tradestatus"]]
    buy = endpoints.rename(columns={
        "date": "buy_date", "open": "buy_open_t1", "tradestatus": "buy_status"})
    sell = endpoints.rename(columns={
        "date": "sell_date", "open": "sell_open_t5", "tradestatus": "sell_status"})
    labels = labels.merge(buy, on=["code", "buy_date"], how="left", validate="many_to_one")
    labels = labels.merge(sell, on=["code", "sell_date"], how="left", validate="many_to_one")
    valid_buy = (labels["buy_date"].notna() & labels["buy_status"].eq(1)
                 & labels["buy_open_t1"].gt(0) & np.isfinite(labels["buy_open_t1"]))
    valid_sell = (labels["sell_date"].notna() & labels["sell_status"].eq(1)
                  & labels["sell_open_t5"].gt(0) & np.isfinite(labels["sell_open_t5"]))
    labels["is_executable_label"] = valid_buy & valid_sell
    labels["future_5d_return"] = np.where(
        labels["is_executable_label"],
        labels["sell_open_t5"] / labels["buy_open_t1"] - 1.0,
        np.nan,
    )
    grouped = labels.groupby("feature_date")["future_5d_return"]
    labels["cross_section_rank"] = grouped.rank(method="average", ascending=False)
    labels["pairwise_relevance"] = grouped.rank(method="average", pct=True).where(
        labels["is_executable_label"]
    )
    labels["top_tail_relevance"] = top_tail_relevance(labels["cross_section_rank"])
    return labels.drop(columns=["buy_status", "sell_status"]).sort_values(
        ["feature_date", "code"]
    ).reset_index(drop=True)


def build_training_frame(features: pd.DataFrame, labels: pd.DataFrame,
                         train_start: str = "2022-10-18") -> pd.DataFrame:
    train = features.merge(
        labels, left_on=["code", "date"], right_on=["code", "feature_date"],
        how="inner", validate="one_to_one",
    )
    train = train.loc[
        train["is_executable_label"] & train["date"].ge(pd.Timestamp(train_start))
    ].sort_values(["date", "code"]).reset_index(drop=True)
    if train.empty:
        raise AssertionError("Empty training frame")
    qid, _ = pd.factorize(train["date"], sort=True)
    train["qid"] = qid.astype(np.int32)
    return train


def build_candidate_frame(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    t_date = features["date"].max()
    candidate = features.loc[
        features["date"].eq(t_date) & ~features["is_suspended_on_feature_date"]
    ].sort_values("code").reset_index(drop=True)
    if candidate.empty:
        raise AssertionError("Empty candidate frame on prediction date")
    return candidate, t_date
