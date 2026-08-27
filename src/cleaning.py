"""Build raw, causal-clean, and global-clean official data versions.

The causal version is the primary walk-forward source. Each adjusted row uses
only the current row and earlier rows. The global version is diagnostic only.
No file under data/ is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


CANONICAL_COLUMNS = [
    "stock_id",
    "date",
    "open",
    "close",
    "high",
    "low",
    "volume",
    "amount",
    "amplitude",
    "price_change",
    "turnover",
    "pct_change",
]
PRICE_COLUMNS = ["open", "high", "low", "close"]
UNSCALED_COLUMNS = ["volume", "amount", "turnover", "pct_change"]
RAW_FILES = ["stock_data.csv", "train.csv", "test.csv", "hs300_stock_list.csv"]
VERSIONS = ["official_raw", "official_clean_causal", "official_clean_global"]
DATA_VERSION_IDS = {
    "official_raw": "official_raw_v1",
    "official_clean_causal": "official_clean_causal_v1",
    "official_clean_global": "official_clean_global_v1",
}
BREAK_RATIO_THRESHOLD = 0.005
PCT_ERROR_TOLERANCE = 0.05
AMPLITUDE_ERROR_TOLERANCE = 0.10
PRIOR_SCALE_SPREAD_TOLERANCE = 0.01
OHLC_SCALE_SPREAD_TOLERANCE = 0.01
EXTREME_RETURN_THRESHOLD = 1.0
FROZEN_AT = "2026-07-16T00:00:00+08:00"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build versioned official derived data.")
    parser.add_argument("--source-dir", type=Path, default=Path("data"))
    parser.add_argument("--derived-root", type=Path, default=Path("model/derived_data"))
    parser.add_argument(
        "--model-data-metadata-dir",
        type=Path,
        default=Path("model/data_metadata"),
    )
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    return parser.parse_args()


def digest(path: Path, algorithm: str = "sha256") -> str:
    hasher = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def file_record(path: Path, root: Path) -> dict[str, object]:
    resolved_path = path.resolve()
    resolved_root = root.resolve()
    return {
        "path": resolved_path.relative_to(resolved_root).as_posix(),
        "size_bytes": int(resolved_path.stat().st_size),
        "md5": digest(resolved_path, "md5"),
        "sha256": digest(resolved_path),
    }


def load_source(path: Path) -> pd.DataFrame:
    source_columns = pd.read_csv(path, nrows=0).columns.tolist()
    if len(source_columns) != len(CANONICAL_COLUMNS):
        raise ValueError(f"Expected 12 official columns in {path}, got {len(source_columns)}")
    frame = pd.read_csv(path, dtype={source_columns[0]: str})
    frame = frame[source_columns].rename(columns=dict(zip(source_columns, CANONICAL_COLUMNS)))
    frame["stock_id"] = frame["stock_id"].str.strip().str.zfill(6)
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    for column in CANONICAL_COLUMNS[2:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.duplicated(["stock_id", "date"]).any():
        raise ValueError(f"Duplicate stock/date keys in {path}")
    return frame.sort_values(["stock_id", "date"]).reset_index(drop=True)


def write_clean(frame: pd.DataFrame, path: Path, source_columns: list[str]) -> None:
    ordered = [
        "stock_id",
        "date",
        "open",
        "close",
        "high",
        "low",
        "preclose",
        "volume",
        "amount",
        "amplitude",
        "price_change",
        "turnover",
        "pct_change",
    ]
    output = frame[ordered].copy()
    output["date"] = output["date"].dt.strftime("%Y-%m-%d")
    canonical_to_source = dict(zip(CANONICAL_COLUMNS, source_columns))
    output = output.rename(columns=canonical_to_source)
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False)


def suspension_mask(frame: pd.DataFrame) -> pd.Series:
    return (
        frame[["volume", "amount", "turnover", "pct_change"]].isna().all(axis=1)
        & frame[PRICE_COLUMNS].nunique(axis=1).eq(1)
        & frame["amplitude"].eq(0)
        & frame["price_change"].eq(0)
    )


def raw_preclose(frame: pd.DataFrame) -> pd.Series:
    from_change = frame["close"] - frame["price_change"]
    denominator = 1.0 + frame["pct_change"] / 100.0
    from_pct = frame["close"] / denominator
    return from_change.where(from_change.gt(0), from_pct)


def causal_transform(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a continuous price index using only information visible that day."""
    pieces: list[pd.DataFrame] = []
    break_rows: list[dict[str, object]] = []

    for stock_id, stock in raw.groupby("stock_id", sort=True):
        stock = stock.sort_values("date").copy().reset_index(drop=True)
        raw_precloses = raw_preclose(stock).to_numpy(dtype=float)
        suspended = suspension_mask(stock).to_numpy()
        raw_open = stock["open"].to_numpy(dtype=float)
        raw_high = stock["high"].to_numpy(dtype=float)
        raw_low = stock["low"].to_numpy(dtype=float)
        raw_close = stock["close"].to_numpy(dtype=float)
        raw_amplitude = stock["amplitude"].to_numpy(dtype=float)
        pct_changes = stock["pct_change"].to_numpy(dtype=float)
        dates = stock["date"].to_numpy()
        row_count = len(stock)
        scales = np.empty(row_count, dtype=float)
        causal_precloses = np.empty(row_count, dtype=float)
        causal_closes = np.empty(row_count, dtype=float)
        step_valid = np.ones(row_count, dtype=bool)

        for position in range(row_count):
            close_value = raw_close[position]
            row_preclose = raw_precloses[position]
            pct_change = pct_changes[position]

            if position == 0:
                scale = 1.0
                causal_close = close_value
                causal_preclose = row_preclose
                is_candidate = False
            else:
                previous_causal_close = causal_closes[position - 1]
                previous_raw_close = raw_close[position - 1]
                ratio_gap = (
                    abs(row_preclose / previous_raw_close - 1.0)
                    if np.isfinite(row_preclose) and previous_raw_close > 0
                    else np.nan
                )
                adjacent_pct = (close_value / previous_raw_close - 1.0) * 100.0
                adjacent_pct_error = abs(adjacent_pct - pct_change) if np.isfinite(pct_change) else np.nan
                is_candidate = bool(
                    np.isfinite(ratio_gap)
                    and ratio_gap > BREAK_RATIO_THRESHOLD
                    and np.isfinite(adjacent_pct_error)
                    and adjacent_pct_error > BREAK_RATIO_THRESHOLD * 100.0
                )

                reported_pct_from_preclose = (
                    (close_value / row_preclose - 1.0) * 100.0
                    if np.isfinite(row_preclose) and row_preclose > 0
                    else np.nan
                )
                pct_consistent = bool(
                    np.isfinite(reported_pct_from_preclose)
                    and np.isfinite(pct_change)
                    and abs(reported_pct_from_preclose - pct_change) <= PCT_ERROR_TOLERANCE
                )
                amplitude_from_prices = (
                    (raw_high[position] - raw_low[position]) / row_preclose * 100.0
                    if np.isfinite(row_preclose) and row_preclose > 0
                    else np.nan
                )
                amplitude_consistent = bool(
                    np.isfinite(amplitude_from_prices)
                    and np.isfinite(raw_amplitude[position])
                    and abs(amplitude_from_prices - raw_amplitude[position]) <= AMPLITUDE_ERROR_TOLERANCE
                )
                ohlc_order_valid = bool(
                    np.isfinite(
                        [raw_open[position], raw_high[position], raw_low[position], close_value]
                    ).all()
                    and raw_low[position] <= min(raw_open[position], close_value)
                    and raw_high[position] >= max(raw_open[position], close_value)
                )
                prior_scales = scales[max(0, position - 20) : position]
                prior_scale_spread = (
                    float((prior_scales.max() - prior_scales.min()) / np.median(prior_scales))
                    if len(prior_scales) and np.median(prior_scales) > 0
                    else 0.0
                )
                prior_segment_stable = prior_scale_spread <= PRIOR_SCALE_SPREAD_TOLERANCE
                repaired_close = (
                    previous_causal_close * (1.0 + pct_change / 100.0)
                    if np.isfinite(pct_change)
                    else np.nan
                )
                proposed_scale = repaired_close / close_value if close_value > 0 else np.nan
                repaired_return = (
                    repaired_close / previous_causal_close - 1.0
                    if previous_causal_close > 0 and np.isfinite(repaired_close)
                    else np.nan
                )
                repaired_return_continuous = bool(
                    np.isfinite(repaired_return)
                    and np.isfinite(pct_change)
                    and abs(repaired_return * 100.0 - pct_change) <= 1e-10
                )
                scale_from_preclose = (
                    previous_causal_close / row_preclose if row_preclose > 0 else np.nan
                )
                raw_range = raw_high[position] - raw_low[position]
                scale_from_range = (
                    previous_causal_close * raw_amplitude[position] / 100.0 / raw_range
                    if raw_range > 0 and np.isfinite(raw_amplitude[position])
                    else np.nan
                )
                independent_scales = np.asarray(
                    [proposed_scale, scale_from_preclose, scale_from_range], dtype=float
                )
                ohlc_scale_relative_spread = (
                    float(
                        (independent_scales.max() - independent_scales.min())
                        / np.median(independent_scales)
                    )
                    if np.isfinite(independent_scales).all()
                    and np.median(independent_scales) > 0
                    else np.inf
                )
                common_ohlc_scale = bool(
                    ohlc_order_valid
                    and ohlc_scale_relative_spread <= OHLC_SCALE_SPREAD_TOLERANCE
                )
                auto_approved = bool(
                    is_candidate
                    and pct_consistent
                    and amplitude_consistent
                    and ohlc_order_valid
                    and common_ohlc_scale
                    and repaired_return_continuous
                    and prior_segment_stable
                )

                if is_candidate:
                    break_rows.append(
                        {
                            "stock_id": stock_id,
                            "break_date": pd.Timestamp(dates[position]),
                            "previous_raw_close": previous_raw_close,
                            "raw_open": raw_open[position],
                            "raw_high": raw_high[position],
                            "raw_low": raw_low[position],
                            "raw_close": close_value,
                            "raw_preclose": row_preclose,
                            "official_pct_change": pct_change,
                            "global_prior_segment_multiplier": row_preclose / previous_raw_close,
                            "causal_current_row_multiplier": proposed_scale,
                            "ratio_gap": ratio_gap,
                            "pct_consistency_error": abs(reported_pct_from_preclose - pct_change),
                            "amplitude_consistency_error": abs(
                                amplitude_from_prices - raw_amplitude[position]
                            ),
                            "ohlc_scale_relative_spread": ohlc_scale_relative_spread,
                            "prior_scale_relative_spread": prior_scale_spread,
                            "condition_preclose_break": True,
                            "condition_pct_consistent": pct_consistent,
                            "condition_ohlc_common_scale": common_ohlc_scale and ohlc_order_valid,
                            "condition_repaired_return_continuous": repaired_return_continuous,
                            "condition_prior_segment_stable": prior_segment_stable,
                            "auto_repair_approved": auto_approved,
                            "final_decision": (
                                "repair_causal_and_global" if auto_approved else "invalidate_crossing_labels"
                            ),
                        }
                    )

                if suspended[position]:
                    causal_close = previous_causal_close
                    scale = causal_close / close_value if close_value > 0 else np.nan
                    causal_preclose = previous_causal_close
                elif np.isfinite(pct_change) and (not is_candidate or auto_approved):
                    causal_close = previous_causal_close * (1.0 + pct_change / 100.0)
                    scale = causal_close / close_value if close_value > 0 else np.nan
                    causal_preclose = previous_causal_close
                    step_valid[position] = np.isfinite(scale) and scale > 0
                else:
                    previous_scale = scales[position - 1]
                    scale = previous_scale
                    causal_close = close_value * scale
                    causal_preclose = row_preclose * scale if np.isfinite(row_preclose) else np.nan
                    step_valid[position] = False

            scales[position] = scale
            causal_precloses[position] = causal_preclose
            causal_closes[position] = causal_close

        adjusted = stock.copy()
        adjusted["open"] = raw_open * scales
        adjusted["high"] = raw_high * scales
        adjusted["low"] = raw_low * scales
        adjusted["close"] = causal_closes
        adjusted["preclose"] = causal_precloses
        adjusted["price_change"] = causal_closes - causal_precloses
        adjusted["amplitude"] = (
            (adjusted["high"] - adjusted["low"]) / adjusted["preclose"] * 100.0
        )
        adjusted["price_scale_factor"] = scales
        adjusted["causal_step_valid"] = step_valid
        pieces.append(adjusted)

    if break_rows:
        breaks = pd.DataFrame(break_rows)
    else:
        breaks = pd.DataFrame(
            columns=[
                "stock_id", "break_date", "previous_raw_close", "raw_open",
                "raw_high", "raw_low", "raw_close", "raw_preclose",
                "official_pct_change", "global_prior_segment_multiplier",
                "causal_current_row_multiplier", "ratio_gap",
                "pct_consistency_error", "amplitude_consistency_error",
                "ohlc_scale_relative_spread", "prior_scale_relative_spread",
                "condition_preclose_break", "condition_pct_consistent",
                "condition_ohlc_common_scale", "condition_repaired_return_continuous",
                "condition_prior_segment_stable", "auto_repair_approved",
                "final_decision",
            ]
        )
    breaks = breaks.sort_values(["stock_id", "break_date"]).reset_index(drop=True)
    return pd.concat(pieces, ignore_index=True), breaks


def global_transform(raw: pd.DataFrame, breaks: pd.DataFrame) -> pd.DataFrame:
    """Rebase prior segments using confirmed future break rows; diagnostic only."""
    adjusted = raw.copy()
    approved = breaks[breaks["auto_repair_approved"]].sort_values(["stock_id", "break_date"])
    for row in approved.itertuples(index=False):
        before = (adjusted["stock_id"] == row.stock_id) & (adjusted["date"] < row.break_date)
        prior = adjusted.loc[before].sort_values("date")
        if prior.empty:
            continue
        factor = float(row.raw_preclose / prior["close"].iloc[-1])
        adjusted.loc[before, PRICE_COLUMNS] = adjusted.loc[before, PRICE_COLUMNS] * factor
        adjusted.loc[before, "price_change"] = adjusted.loc[before, "price_change"] * factor

    unresolved_keys = set(
        zip(
            breaks.loc[~breaks["auto_repair_approved"], "stock_id"],
            pd.to_datetime(breaks.loc[~breaks["auto_repair_approved"], "break_date"]),
        )
    )
    pieces = []
    for stock_id, stock in adjusted.groupby("stock_id", sort=True):
        stock = stock.sort_values("date").copy()
        source_stock = raw[raw["stock_id"] == stock_id].sort_values("date")
        source_preclose = raw_preclose(source_stock).to_numpy()
        previous_close = stock["close"].shift(1)
        stock["preclose"] = previous_close
        if len(stock):
            stock.iloc[0, stock.columns.get_loc("preclose")] = source_preclose[0]
        for position, date in enumerate(stock["date"]):
            if (stock_id, pd.Timestamp(date)) in unresolved_keys:
                raw_row = source_stock.iloc[position]
                scale = float(stock.iloc[position]["close"] / raw_row["close"])
                stock.iloc[position, stock.columns.get_loc("preclose")] = source_preclose[position] * scale
        stock["price_change"] = stock["close"] - stock["preclose"]
        stock["amplitude"] = (stock["high"] - stock["low"]) / stock["preclose"] * 100.0
        pieces.append(stock)
    return pd.concat(pieces, ignore_index=True)


def assert_unscaled_fields(raw: pd.DataFrame, clean: pd.DataFrame, version: str) -> None:
    raw_ordered = raw.sort_values(["stock_id", "date"]).reset_index(drop=True)
    clean_ordered = clean.sort_values(["stock_id", "date"]).reset_index(drop=True)
    if not raw_ordered[["stock_id", "date"]].equals(clean_ordered[["stock_id", "date"]]):
        raise ValueError(f"Stock/date keys changed in {version}")
    for column in UNSCALED_COLUMNS:
        if not np.allclose(
            raw_ordered[column], clean_ordered[column], rtol=0, atol=0, equal_nan=True
        ):
            raise ValueError(f"Forbidden field changed in {version}: {column}")


def build_quality(raw: pd.DataFrame, clean: pd.DataFrame, version: str) -> pd.DataFrame:
    quality = raw[["stock_id", "date"]].copy()
    quality["is_suspended_on_feature_date"] = suspension_mask(raw).to_numpy()
    quality["price_scale_factor"] = clean["close"].to_numpy() / raw["close"].to_numpy()
    quality["data_version"] = version
    if "causal_step_valid" in clean:
        quality["causal_step_valid"] = clean["causal_step_valid"].to_numpy()
    return quality


def endpoint_lookup(indexed: pd.DataFrame, stocks: pd.Series, dates: pd.Series, column: str) -> np.ndarray:
    keys = pd.MultiIndex.from_arrays([stocks.to_numpy(), pd.to_datetime(dates).to_numpy()])
    return indexed[column].reindex(keys).to_numpy()


def crosses_break(
    labels: pd.DataFrame,
    breaks: pd.DataFrame,
    approved: bool,
) -> np.ndarray:
    result = np.zeros(len(labels), dtype=bool)
    subset = breaks[breaks["auto_repair_approved"].eq(approved)]
    for row in subset.itertuples(index=False):
        result |= (
            labels["stock_id"].eq(row.stock_id)
            & labels["buy_date"].lt(row.break_date)
            & labels["sell_date"].ge(row.break_date)
        ).to_numpy()
    return result


def build_labels(
    frame: pd.DataFrame,
    raw_for_suspension: pd.DataFrame,
    breaks: pd.DataFrame,
    version: str,
) -> pd.DataFrame:
    calendar = sorted(pd.Timestamp(value) for value in frame["date"].unique())
    date_position = {date: position for position, date in enumerate(calendar)}
    feature_dates = calendar[:-5]
    date_map = pd.DataFrame(
        {
            "feature_date": feature_dates,
            "buy_date": [calendar[date_position[date] + 1] for date in feature_dates],
            "sell_date": [calendar[date_position[date] + 5] for date in feature_dates],
        }
    )
    labels = frame[frame["date"].isin(feature_dates)][["stock_id", "date"]].rename(
        columns={"date": "feature_date"}
    )
    labels = labels.merge(date_map, on="feature_date", how="left", validate="many_to_one")

    prices = frame.set_index(["stock_id", "date"]).sort_index()
    status = raw_for_suspension[["stock_id", "date"]].copy()
    status["is_suspended"] = suspension_mask(raw_for_suspension).to_numpy()
    status = status.set_index(["stock_id", "date"]).sort_index()

    labels["open_t1"] = endpoint_lookup(prices, labels["stock_id"], labels["buy_date"], "open")
    labels["open_t5"] = endpoint_lookup(prices, labels["stock_id"], labels["sell_date"], "open")
    labels["is_suspended_on_feature_date"] = endpoint_lookup(
        status, labels["stock_id"], labels["feature_date"], "is_suspended"
    )
    buy_suspended = pd.Series(
        endpoint_lookup(status, labels["stock_id"], labels["buy_date"], "is_suspended")
    ).fillna(True).astype(bool)
    sell_suspended = pd.Series(
        endpoint_lookup(status, labels["stock_id"], labels["sell_date"], "is_suspended")
    ).fillna(True).astype(bool)
    finite_buy = labels["open_t1"].gt(0) & np.isfinite(labels["open_t1"])
    finite_sell = labels["open_t5"].gt(0) & np.isfinite(labels["open_t5"])
    labels["has_valid_buy_open_t1"] = finite_buy & ~buy_suspended.to_numpy()
    labels["has_valid_sell_open_t5"] = finite_sell & ~sell_suspended.to_numpy()
    labels["is_executable_label"] = (
        labels["has_valid_buy_open_t1"] & labels["has_valid_sell_open_t5"]
    )
    labels["crosses_confirmed_price_break"] = crosses_break(labels, breaks, approved=True)
    labels["crosses_unresolved_price_break"] = crosses_break(labels, breaks, approved=False)

    endpoint_return = labels["open_t5"] / labels["open_t1"] - 1.0
    labels["sensitivity_return_with_suspended_endpoints"] = endpoint_return.where(
        finite_buy & finite_sell
    )
    labels["is_training_label"] = (
        labels["is_executable_label"] & ~labels["crosses_unresolved_price_break"]
    )
    if version == "official_raw":
        labels["is_training_label"] &= ~labels["crosses_confirmed_price_break"]
    labels["future_5d_return"] = endpoint_return.where(labels["is_training_label"])
    labels["data_version"] = version
    return labels.sort_values(["feature_date", "stock_id"]).reset_index(drop=True)


def label_profile(labels: pd.DataFrame, version: str) -> dict[str, object]:
    valid = labels.loc[labels["is_training_label"], "future_5d_return"]
    sensitivity = labels["sensitivity_return_with_suspended_endpoints"].dropna()
    return {
        "data_version": version,
        "label_rows": int(len(labels)),
        "training_labels": int(labels["is_training_label"].sum()),
        "invalid_buy_open_t1": int((~labels["has_valid_buy_open_t1"]).sum()),
        "invalid_sell_open_t5": int((~labels["has_valid_sell_open_t5"]).sum()),
        "confirmed_break_crossings": int(labels["crosses_confirmed_price_break"].sum()),
        "unresolved_break_crossings": int(labels["crosses_unresolved_price_break"].sum()),
        "extreme_training_labels_abs_gt_100pct": int(valid.abs().gt(EXTREME_RETURN_THRESHOLD).sum()),
        "extreme_sensitivity_labels_abs_gt_100pct": int(
            sensitivity.abs().gt(EXTREME_RETURN_THRESHOLD).sum()
        ),
        "label_mean": float(valid.mean()),
        "label_min": float(valid.min()),
        "label_max": float(valid.max()),
    }


def build_break_label_detail(
    breaks: pd.DataFrame,
    raw_labels: pd.DataFrame,
    causal_labels: pd.DataFrame,
    global_labels: pd.DataFrame,
) -> pd.DataFrame:
    label_columns = ["stock_id", "feature_date", "buy_date", "sell_date"]
    raw_part = raw_labels[label_columns + ["sensitivity_return_with_suspended_endpoints"]].rename(
        columns={"sensitivity_return_with_suspended_endpoints": "raw_label_before_repair"}
    )
    causal_part = causal_labels[label_columns + ["sensitivity_return_with_suspended_endpoints"]].rename(
        columns={"sensitivity_return_with_suspended_endpoints": "causal_label_after_repair"}
    )
    global_part = global_labels[label_columns + ["sensitivity_return_with_suspended_endpoints"]].rename(
        columns={"sensitivity_return_with_suspended_endpoints": "global_label_after_repair"}
    )
    merged = raw_part.merge(causal_part, on=label_columns, validate="one_to_one").merge(
        global_part, on=label_columns, validate="one_to_one"
    )
    rows = []
    for break_row in breaks.itertuples(index=False):
        affected = merged[
            merged["stock_id"].eq(break_row.stock_id)
            & merged["buy_date"].lt(break_row.break_date)
            & merged["sell_date"].ge(break_row.break_date)
        ]
        for label_row in affected.itertuples(index=False):
            rows.append(
                {
                    "stock_id": break_row.stock_id,
                    "break_date": break_row.break_date,
                    "raw_open": break_row.raw_open,
                    "raw_high": break_row.raw_high,
                    "raw_low": break_row.raw_low,
                    "raw_close": break_row.raw_close,
                    "raw_preclose": break_row.raw_preclose,
                    "official_pct_change": break_row.official_pct_change,
                    "global_prior_segment_multiplier": break_row.global_prior_segment_multiplier,
                    "causal_current_row_multiplier": break_row.causal_current_row_multiplier,
                    "feature_date": label_row.feature_date,
                    "buy_date": label_row.buy_date,
                    "sell_date": label_row.sell_date,
                    "raw_label_before_repair": label_row.raw_label_before_repair,
                    "causal_label_after_repair": label_row.causal_label_after_repair,
                    "global_label_after_repair": label_row.global_label_after_repair,
                    "final_decision": break_row.final_decision,
                }
            )
    return pd.DataFrame(rows)


def build_anomaly_registry(
    detail: pd.DataFrame,
    raw_labels: pd.DataFrame,
    causal_labels: pd.DataFrame,
    global_labels: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["stock_id", "feature_date", "buy_date", "sell_date"]
    returns = raw_labels[keys + ["sensitivity_return_with_suspended_endpoints"]].rename(
        columns={"sensitivity_return_with_suspended_endpoints": "raw_return"}
    )
    returns = returns.merge(
        causal_labels[keys + ["sensitivity_return_with_suspended_endpoints"]].rename(
            columns={"sensitivity_return_with_suspended_endpoints": "causal_return"}
        ),
        on=keys,
        validate="one_to_one",
    ).merge(
        global_labels[keys + ["sensitivity_return_with_suspended_endpoints"]].rename(
            columns={"sensitivity_return_with_suspended_endpoints": "global_return"}
        ),
        on=keys,
        validate="one_to_one",
    )

    rows = []
    for row in detail.itertuples(index=False):
        rows.append(
            {
                "stock_id": row.stock_id,
                "feature_date": row.feature_date,
                "buy_date": row.buy_date,
                "sell_date": row.sell_date,
                "raw_return": row.raw_label_before_repair,
                "causal_return": row.causal_label_after_repair,
                "global_return": row.global_label_after_repair,
                "anomaly_type": "confirmed_price_basis_break_crossing",
                "reason": f"window crosses confirmed break on {pd.Timestamp(row.break_date).date()}",
                "final_action": row.final_decision,
            }
        )
    break_keys = set(zip(detail["stock_id"], pd.to_datetime(detail["feature_date"])))
    extreme = returns[returns["causal_return"].abs().gt(EXTREME_RETURN_THRESHOLD)]
    for row in extreme.itertuples(index=False):
        if (row.stock_id, pd.Timestamp(row.feature_date)) in break_keys:
            continue
        rows.append(
            {
                "stock_id": row.stock_id,
                "feature_date": row.feature_date,
                "buy_date": row.buy_date,
                "sell_date": row.sell_date,
                "raw_return": row.raw_return,
                "causal_return": row.causal_return,
                "global_return": row.global_return,
                "anomaly_type": "observed_5d_return_over_100pct",
                "reason": "no detected adjacent price-basis break in the label window",
                "final_action": "reviewed_keep_label",
            }
        )
    return pd.DataFrame(rows).sort_values(["feature_date", "stock_id"]).reset_index(drop=True)


def write_markdown_reports(
    docs_dir: Path,
    breaks: pd.DataFrame,
    detail: pd.DataFrame,
    profiles: list[dict[str, object]],
) -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    profile_table = pd.DataFrame(profiles)
    comparison_lines = [
        "# Data Version Comparison",
        "",
        "Primary model selection uses `official_clean_causal` only. `official_clean_global` is diagnostic.",
        "",
        "| version | training labels | invalid T+1 | invalid T+5 | >100% labels | min | max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in profile_table.itertuples(index=False):
        comparison_lines.append(
            f"| {row.data_version} | {row.training_labels} | {row.invalid_buy_open_t1} | "
            f"{row.invalid_sell_open_t5} | {row.extreme_training_labels_abs_gt_100pct} | "
            f"{row.label_min:.6f} | {row.label_max:.6f} |"
        )
    comparison_lines.extend(
        [
            "",
            "T+5 suspension is never rolled forward. The sensitivity label retains endpoint prices when present, "
            "but it is not the primary training/backtest label.",
        ]
    )
    (docs_dir / "DATA_VERSION_COMPARISON.md").write_text(
        "\n".join(comparison_lines) + "\n", encoding="utf-8"
    )

    repair_lines = [
        "# Price Break Repair Detail",
        "",
        "Automatic approval requires all recorded conditions to pass. Causal approval uses no rows after the break date.",
        "",
        "| stock | break date | raw preclose | official pct | global multiplier | causal multiplier | decision |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in breaks.itertuples(index=False):
        repair_lines.append(
            f"| {row.stock_id} | {row.break_date.date()} | {row.raw_preclose:.6f} | "
            f"{row.official_pct_change:.6f} | {row.global_prior_segment_multiplier:.9f} | "
            f"{row.causal_current_row_multiplier:.9f} | {row.final_decision} |"
        )
    repair_lines.extend(
        [
            "",
            f"Affected label rows: {len(detail)}. Full OHLC and before/after labels are in "
            "`docs/PRICE_BREAK_REPAIR_DETAIL.csv`.",
        ]
    )
    (docs_dir / "PRICE_BREAK_REPAIR_DETAIL.md").write_text(
        "\n".join(repair_lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    args.derived_root.mkdir(parents=True, exist_ok=True)
    manifests_dir = args.derived_root / "manifests"
    quality_reports_dir = args.derived_root / "quality_reports"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    quality_reports_dir.mkdir(parents=True, exist_ok=True)
    args.model_data_metadata_dir.mkdir(parents=True, exist_ok=True)
    for version in VERSIONS:
        (args.derived_root / version).mkdir(parents=True, exist_ok=True)

    raw_dir = args.derived_root / "official_raw"
    for filename in RAW_FILES:
        shutil.copy2(args.source_dir / filename, raw_dir / filename)

    raw_full = load_source(args.source_dir / "stock_data.csv")
    raw_train = load_source(args.source_dir / "train.csv")
    raw_test = load_source(args.source_dir / "test.csv")
    source_columns = pd.read_csv(args.source_dir / "train.csv", nrows=0).columns.tolist()
    train_keys = set(zip(raw_train["stock_id"], raw_train["date"]))
    test_keys = set(zip(raw_test["stock_id"], raw_test["date"]))
    if train_keys & test_keys or len(train_keys | test_keys) != len(raw_full):
        raise ValueError("stock_data.csv is not the disjoint train/test key union")

    causal_full, breaks = causal_transform(raw_full)
    causal_train_independent, train_breaks = causal_transform(raw_train)
    train_max = raw_train["date"].max()
    causal_full_train = causal_full[causal_full["date"].le(train_max)].reset_index(drop=True)
    compare_columns = CANONICAL_COLUMNS + ["preclose"]
    if not np.allclose(
        causal_full_train[compare_columns[2:]],
        causal_train_independent[compare_columns[2:]],
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    ):
        raise ValueError("Causal train transformation changed when future test rows were present")
    causal_train = causal_train_independent
    causal_test = causal_full[causal_full["date"].gt(train_max)].reset_index(drop=True)

    global_full = global_transform(raw_full, breaks)
    global_train = global_full[global_full["date"].le(train_max)].reset_index(drop=True)
    global_test = global_full[global_full["date"].gt(train_max)].reset_index(drop=True)
    assert_unscaled_fields(raw_full, causal_full, "official_clean_causal")
    assert_unscaled_fields(raw_full, global_full, "official_clean_global")

    clean_sets = {
        "official_clean_causal": (causal_full, causal_train, causal_test),
        "official_clean_global": (global_full, global_train, global_test),
    }
    for version, (full, train, test) in clean_sets.items():
        destination = args.derived_root / version
        write_clean(full, destination / "stock_data.csv", source_columns)
        write_clean(train, destination / "train.csv", source_columns)
        write_clean(test, destination / "test.csv", source_columns)
        shutil.copy2(args.source_dir / "hs300_stock_list.csv", destination / "hs300_stock_list.csv")
        build_quality(raw_full, full, version).to_csv(destination / "quality_flags.csv", index=False)

    raw_labels = build_labels(raw_train, raw_train, train_breaks, "official_raw")
    causal_labels = build_labels(causal_train, raw_train, train_breaks, "official_clean_causal")
    global_labels = build_labels(global_train, raw_train, train_breaks, "official_clean_global")
    labels_by_version = {
        "official_raw": raw_labels,
        "official_clean_causal": causal_labels,
        "official_clean_global": global_labels,
    }
    for version, labels in labels_by_version.items():
        labels.to_csv(args.derived_root / version / "labels_train.csv", index=False)

    calendar = pd.DataFrame({"date": sorted(raw_train["date"].unique())})
    calendar["trading_day_index"] = np.arange(len(calendar))
    for version in VERSIONS:
        calendar.to_csv(args.derived_root / version / "trading_calendar_train.csv", index=False)

    profiles = [label_profile(labels, version) for version, labels in labels_by_version.items()]
    profile_frame = pd.DataFrame(profiles)
    profile_frame.to_csv(quality_reports_dir / "data_version_label_comparison.csv", index=False)
    breaks.to_csv(quality_reports_dir / "price_break_decisions.csv", index=False)
    detail = build_break_label_detail(breaks, raw_labels, causal_labels, global_labels)
    detail.to_csv(args.docs_dir / "PRICE_BREAK_REPAIR_DETAIL.csv", index=False)
    anomaly_registry = build_anomaly_registry(
        detail, raw_labels, causal_labels, global_labels
    )
    anomaly_registry.to_csv(args.docs_dir / "DATA_ANOMALY_REGISTRY.csv", index=False)
    write_markdown_reports(args.docs_dir, breaks, detail, profiles)

    created_at = FROZEN_AT
    source_hashes = {filename: digest(args.source_dir / filename) for filename in RAW_FILES}
    build_script = Path(__file__).resolve()
    build_script_record = {
        "path": build_script.relative_to(root.resolve()).as_posix(),
        "sha256": digest(build_script),
    }
    source_to_ascii = dict(zip(source_columns, CANONICAL_COLUMNS))
    fold_manifest = Path("manifests/fold_manifest.csv")
    fold_reference = {
        "version": "walk_forward_24_v1",
        "path": fold_manifest.as_posix(),
        "sha256_at_build": digest(fold_manifest) if fold_manifest.exists() else None,
    }
    manifests = {}
    for version in VERSIONS:
        version_dir = args.derived_root / version
        files = {
            path.name: file_record(path, root)
            for path in sorted(version_dir.iterdir())
            if path.is_file()
        }
        manifest = {
            "version": version,
            "data_version_id": DATA_VERSION_IDS[version],
            "created_at": created_at,
            "primary_for_model_selection": version == "official_clean_causal",
            "diagnostic_only": version in {"official_raw", "official_clean_global"},
            "source_sha256": source_hashes,
            "build_script": build_script_record,
            "source_field_to_ascii_mapping": source_to_ascii,
            "files": files,
            "label_profile": next(item for item in profiles if item["data_version"] == version),
            "feature_prohibited_columns": [
                "has_valid_buy_open_t1",
                "has_valid_sell_open_t5",
                "is_executable_label",
            ],
            "t5_suspension_policy": "invalidate; never roll forward",
            "label_definition_version": "exchange_calendar_open_t1_to_open_t5_executable_v1",
            "feature_definition_version": "xgb_ranker_v1_32_causal_ohlcv_features_v1",
            "fold_manifest": fold_reference,
            "git_reference": "tag:official_clean_causal_v1",
        }
        manifest_path = manifests_dir / f"{version}_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        shutil.copy2(
            manifest_path,
            args.model_data_metadata_dir / f"{version}_manifest.json",
        )
        manifests[version] = file_record(manifest_path, root)

    transformation = {
        "created_at": created_at,
        "build_script": build_script_record,
        "data_version_ids": DATA_VERSION_IDS,
        "primary_version": "official_clean_causal",
        "primary_version_id": DATA_VERSION_IDS["official_clean_causal"],
        "diagnostic_version": "official_clean_global",
        "causal_definition": (
            "per stock, start at earliest raw close; recursively apply each current official pct_change; "
            "scale that day's OHLC by one current-day factor"
        ),
        "global_definition": "rebase confirmed pre-break history to the post-break basis",
        "scaled_or_recomputed_fields": PRICE_COLUMNS + ["preclose", "price_change", "amplitude"],
        "never_scaled_fields": UNSCALED_COLUMNS,
        "source_field_to_ascii_mapping": source_to_ascii,
        "transformation_rules": [
            "copy official source files byte-for-byte into official_raw",
            "normalize stock IDs and dates only in generated clean files",
            "derive raw preclose from close-price_change with pct_change fallback",
            "construct causal close recursively from prior causal close and current official pct_change",
            "apply one current-day scale to open/high/low/close",
            "recompute preclose, price_change, and amplitude after price conversion",
            "never scale volume, amount, turnover, or official pct_change",
            "approve a price-basis break only when every recorded condition passes",
            "invalidate crossing labels for any unresolved break",
            "build labels on the train-only exchange trading calendar",
            "never roll a suspended T+5 endpoint forward",
        ],
        "suspension_fields": {
            "feature_data": ["is_suspended_on_feature_date", "causal_step_valid"],
            "label_only": [
                "has_valid_buy_open_t1",
                "has_valid_sell_open_t5",
                "is_executable_label",
            ],
        },
        "label_definition": "buy at exchange T+1 open; sell at exchange T+5 open",
        "training_pool": "is_training_label and not suspended on feature date",
        "prediction_pool": "T-day non-suspended only; never filter by T+1/T+5 state",
        "fold_manifest": fold_reference,
        "offline_build": True,
        "break_parameters": {
            "ratio_threshold": BREAK_RATIO_THRESHOLD,
            "pct_error_tolerance": PCT_ERROR_TOLERANCE,
            "amplitude_error_tolerance": AMPLITUDE_ERROR_TOLERANCE,
            "prior_scale_spread_tolerance": PRIOR_SCALE_SPREAD_TOLERANCE,
            "ohlc_scale_spread_tolerance": OHLC_SCALE_SPREAD_TOLERANCE,
        },
        "breaks_detected": int(len(breaks)),
        "breaks_approved": int(breaks["auto_repair_approved"].sum()),
        "breaks_unresolved": int((~breaks["auto_repair_approved"]).sum()),
        "anomaly_registry_rows": int(len(anomaly_registry)),
        "causal_train_independent_of_test_rows": True,
        "manifests": manifests,
    }
    (manifests_dir / "transformation_log.json").write_text(
        json.dumps(transformation, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    result = {
        "derived_root": args.derived_root.as_posix(),
        "breaks_detected": int(len(breaks)),
        "breaks_approved": int(breaks["auto_repair_approved"].sum()),
        "breaks_unresolved": int((~breaks["auto_repair_approved"]).sum()),
        "break_stocks": breaks["stock_id"].tolist(),
        "profiles": profiles,
        "causal_train_independent_of_test_rows": True,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
