from __future__ import annotations

import numpy as np
import pandas as pd


BASE_FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "return_20d",
    "return_60d",
    "volatility_5d",
    "volatility_20d",
    "amplitude_5d",
    "turnover_5d",
    "volume_ratio_5_20",
    "amount_ratio_5_20",
    "close_to_ma5",
    "close_to_ma20",
    "close_to_high20",
]

CROSS_SECTIONAL_COLUMNS = [f"cs_rank_{column}" for column in BASE_FEATURE_COLUMNS]

MARKET_FEATURE_COLUMNS = [
    "market_return_1d",
    "market_return_5d",
    "market_return_20d",
    "market_volatility_20d",
    "market_breadth_1d",
    "market_dispersion_1d",
]

FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + CROSS_SECTIONAL_COLUMNS + MARKET_FEATURE_COLUMNS


def _rolling_ratio(
    frame: pd.DataFrame,
    numerator_window: int,
    denominator_window: int,
) -> pd.Series:
    numerator = frame.groupby("code", sort=False)["value"].transform(
        lambda values: values.rolling(numerator_window, min_periods=numerator_window).mean()
    )
    denominator = frame.groupby("code", sort=False)["value"].transform(
        lambda values: values.rolling(denominator_window, min_periods=denominator_window).mean()
    )
    return numerator / denominator.replace(0.0, np.nan)


def build_causal_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Build features whose row at T depends only on records dated at or before T."""
    required = {
        "code",
        "date",
        "close",
        "high",
        "low",
        "volume",
        "amount",
        "turn",
        "pctChg",
        "tradestatus",
        "is_suspended_on_feature_date",
    }
    missing = sorted(required - set(panel.columns))
    if missing:
        raise KeyError(f"Panel is missing feature columns: {missing}")

    result = panel[
        [
            "code",
            "date",
            "close",
            "high",
            "low",
            "volume",
            "amount",
            "turn",
            "pctChg",
            "tradestatus",
            "is_suspended_on_feature_date",
        ]
    ].copy()
    result["date"] = pd.to_datetime(result["date"])
    result = result.sort_values(["code", "date"]).reset_index(drop=True)
    grouped = result.groupby("code", sort=False)

    result["return_1d"] = pd.to_numeric(result["pctChg"], errors="coerce") / 100.0
    for window in (5, 20, 60):
        result[f"return_{window}d"] = grouped["close"].transform(
            lambda values, size=window: values / values.shift(size) - 1.0
        )
    for window in (5, 20):
        result[f"volatility_{window}d"] = grouped["return_1d"].transform(
            lambda values, size=window: values.rolling(size, min_periods=size).std(ddof=0)
        )

    daily_amplitude = (result["high"] - result["low"]) / result["close"].replace(0.0, np.nan)
    result["amplitude_5d"] = daily_amplitude.groupby(result["code"], sort=False).transform(
        lambda values: values.rolling(5, min_periods=5).mean()
    )
    result["turnover_5d"] = grouped["turn"].transform(
        lambda values: values.rolling(5, min_periods=5).mean()
    )
    volume_frame = result[["code", "volume"]].rename(columns={"volume": "value"})
    amount_frame = result[["code", "amount"]].rename(columns={"amount": "value"})
    result["volume_ratio_5_20"] = _rolling_ratio(volume_frame, 5, 20)
    result["amount_ratio_5_20"] = _rolling_ratio(amount_frame, 5, 20)
    ma5 = grouped["close"].transform(lambda values: values.rolling(5, min_periods=5).mean())
    ma20 = grouped["close"].transform(lambda values: values.rolling(20, min_periods=20).mean())
    high20 = grouped["high"].transform(lambda values: values.rolling(20, min_periods=20).max())
    result["close_to_ma5"] = result["close"] / ma5 - 1.0
    result["close_to_ma20"] = result["close"] / ma20 - 1.0
    result["close_to_high20"] = result["close"] / high20 - 1.0

    for column in BASE_FEATURE_COLUMNS:
        result[f"cs_rank_{column}"] = result.groupby("date", sort=False)[column].rank(
            method="average", pct=True
        )

    market = result.groupby("date", sort=False).agg(
        market_return_1d=("return_1d", "mean"),
        market_breadth_1d=("return_1d", lambda values: float((values > 0).mean())),
        market_dispersion_1d=("return_1d", lambda values: values.std(ddof=0)),
    )
    market["market_return_5d"] = market["market_return_1d"].rolling(5, min_periods=5).sum()
    market["market_return_20d"] = market["market_return_1d"].rolling(20, min_periods=20).sum()
    market["market_volatility_20d"] = market["market_return_1d"].rolling(
        20, min_periods=20
    ).std(ddof=0)
    result = result.merge(market.reset_index(), on="date", how="left", validate="many_to_one")

    result[FEATURE_COLUMNS] = result[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return result.sort_values(["date", "code"]).reset_index(drop=True)

