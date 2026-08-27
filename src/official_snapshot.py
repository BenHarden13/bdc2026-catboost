from __future__ import annotations

import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cleaning import causal_transform, suspension_mask


EQUITY_FILE = "stock_data.csv"
OFFICIAL_SPLIT_EQUITY_FILES = ("train.csv", "test.csv")
NORMALIZED_DIR = "normalized"
NORMALIZED_EQUITY_FILE = "official_clean_causal.parquet"
NORMALIZED_MANIFEST = "normalized_manifest.json"
ACTIVATED_MANIFEST = "snapshot_manifest.json"

COLUMN_ALIASES = {
    "stock_id": ("stock_id", "code", "股票代码"),
    "date": ("date", "日期"),
    "open": ("open", "开盘"),
    "close": ("close", "收盘"),
    "high": ("high", "最高"),
    "low": ("low", "最低"),
    "volume": ("volume", "成交量"),
    "amount": ("amount", "成交额"),
    "amplitude": ("amplitude", "振幅"),
    "price_change": ("price_change", "change", "涨跌额"),
    "turnover": ("turnover", "turn", "换手率"),
    "pct_change": ("pct_change", "pctChg", "涨跌幅"),
}
REQUIRED_CANONICAL_COLUMNS = tuple(COLUMN_ALIASES)
NUMERIC_COLUMNS = REQUIRED_CANONICAL_COLUMNS[2:]
PRICE_COLUMNS = ("open", "high", "low", "close")
COMPARISON_COLUMNS = (*PRICE_COLUMNS, "volume", "amount", "amplitude", "price_change", "turnover", "pct_change")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _resolve_columns(columns: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        matches = [alias for alias in aliases if alias in columns]
        if len(matches) != 1:
            raise ValueError(
                f"Official equity schema must contain exactly one alias for {canonical}; "
                f"found {matches} in {columns}"
            )
        mapping[matches[0]] = canonical
    return mapping


def normalize_stock_id(value: object) -> str:
    text = str(value).strip().lower()
    if "." in text:
        text = text.split(".")[-1]
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit():
        raise ValueError(f"Invalid stock code: {value}")
    text = text.zfill(6)
    if len(text) != 6:
        raise ValueError(f"Invalid six-digit stock code: {value}")
    return text


def market_code(stock_id: str) -> str:
    if stock_id.startswith(("5", "6", "9")):
        return f"sh.{stock_id}"
    if stock_id.startswith(("0", "1", "2", "3")):
        return f"sz.{stock_id}"
    raise ValueError(f"Unsupported exchange prefix for stock code {stock_id}")


def _load_equity_csv(path: Path) -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    source_columns = pd.read_csv(path, nrows=0).columns.tolist()
    rename = _resolve_columns(source_columns)
    code_column = next(column for column, canonical in rename.items() if canonical == "stock_id")
    frame = pd.read_csv(path, dtype={code_column: str}, low_memory=False)
    frame = frame.rename(columns=rename)[list(REQUIRED_CANONICAL_COLUMNS)].copy()
    return frame, source_columns, rename


def load_official_equities(snapshot_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    snapshot_dir = snapshot_dir.resolve()
    unified_path = snapshot_dir / EQUITY_FILE
    split_paths = [snapshot_dir / name for name in OFFICIAL_SPLIT_EQUITY_FILES]
    if unified_path.is_file():
        paths = [unified_path]
        layout = "unified_stock_data_v1"
    elif all(path.is_file() for path in split_paths):
        paths = split_paths
        layout = "official_train_test_v1"
    else:
        expected = [str(unified_path), *[str(path) for path in split_paths]]
        raise FileNotFoundError(
            "Required official equity input is missing; provide stock_data.csv or both "
            f"train.csv and test.csv. Checked: {expected}"
        )

    frames: list[pd.DataFrame] = []
    schemas: list[list[str]] = []
    mappings: list[dict[str, str]] = []
    file_records: list[dict[str, Any]] = []
    for path in paths:
        frame, source_columns, rename = _load_equity_csv(path)
        frames.append(frame)
        schemas.append(source_columns)
        mappings.append(rename)
        file_records.append(
            {
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if any(schema != schemas[0] for schema in schemas[1:]):
        raise ValueError("Official train.csv and test.csv schemas differ")
    if any(mapping != mappings[0] for mapping in mappings[1:]):
        raise ValueError("Official train.csv and test.csv column mappings differ")
    frame = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    frame["stock_id"] = frame["stock_id"].map(normalize_stock_id)
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.sort_values(["stock_id", "date"]).reset_index(drop=True)
    metadata = {
        "layout": layout,
        "path": paths[0].name if len(paths) == 1 else "train.csv + test.csv",
        "paths": [path.name for path in paths],
        "files": file_records,
        "bytes": sum(record["bytes"] for record in file_records),
        "sha256": file_records[0]["sha256"]
        if len(file_records) == 1
        else sha256_json(file_records),
        "source_columns": schemas[0],
        "resolved_columns": mappings[0],
    }
    return frame, metadata


def normalize_causal_panel(snapshot_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    raw, source = load_official_equities(snapshot_dir)
    if raw.duplicated(["stock_id", "date"]).any():
        raise ValueError("Official snapshot contains duplicate stock/date keys")
    clean, breaks = causal_transform(raw)
    suspended = raw[["stock_id", "date"]].copy()
    suspended["is_suspended_on_feature_date"] = suspension_mask(raw).to_numpy(dtype=bool)
    clean = clean.merge(suspended, on=["stock_id", "date"], how="left", validate="one_to_one")
    panel = pd.DataFrame(
        {
            "code": clean["stock_id"].map(market_code),
            "date": clean["date"],
            "open": clean["open"],
            "high": clean["high"],
            "low": clean["low"],
            "close": clean["close"],
            "preclose": clean["preclose"],
            "price_change": clean["price_change"],
            "amplitude": clean["amplitude"],
            "volume": clean["volume"],
            "amount": clean["amount"],
            "turn": clean["turnover"],
            "pctChg": clean["pct_change"],
            "tradestatus": (~clean["is_suspended_on_feature_date"]).astype(np.int8),
            "is_suspended_on_feature_date": clean["is_suspended_on_feature_date"].astype(bool),
            "causal_scale": clean["price_scale_factor"],
            "causal_step_valid": clean["causal_step_valid"].astype(bool),
        }
    ).sort_values(["date", "code"]).reset_index(drop=True)
    return panel, breaks, source


def _file_inventory(snapshot_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(snapshot_dir.rglob("*")):
        if not path.is_file() or ".part" in path.suffixes:
            continue
        records.append(
            {
                "path": path.relative_to(snapshot_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return records


def _daily_coverage(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby("date", sort=True)
        .agg(rows=("stock_id", "size"), stocks=("stock_id", "nunique"))
        .reset_index()
    )


def inspect_snapshot(
    snapshot_dir: Path,
    version: str,
    *,
    normalized_panel: pd.DataFrame | None = None,
    breakpoints: pd.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    snapshot_dir = snapshot_dir.resolve()
    raw, source = load_official_equities(snapshot_dir)
    duplicate_rows = int(raw.duplicated(["stock_id", "date"], keep=False).sum())
    suspended = suspension_mask(raw)
    active = ~suspended
    finite = np.isfinite(raw[list(NUMERIC_COLUMNS)].to_numpy(dtype=float))
    missing = {column: int(raw[column].isna().sum()) for column in REQUIRED_CANONICAL_COLUMNS}
    inf_counts = {
        column: int(np.isinf(pd.to_numeric(raw[column], errors="coerce").to_numpy(dtype=float)).sum())
        for column in NUMERIC_COLUMNS
    }
    ohlc = raw[list(PRICE_COLUMNS)]
    ohlc_errors = active & (
        ohlc["high"].lt(ohlc[["open", "close", "low"]].max(axis=1))
        | ohlc["low"].gt(ohlc[["open", "close", "high"]].min(axis=1))
        | ohlc.le(0).any(axis=1)
    )
    derived_preclose = raw["close"] - raw["price_change"]
    pct_from_preclose = (raw["close"] / derived_preclose.replace(0.0, np.nan) - 1.0) * 100.0
    pct_error = (pct_from_preclose - raw["pct_change"]).abs()
    coverage = _daily_coverage(raw)
    max_coverage = int(coverage["stocks"].max())
    latest = pd.Timestamp(raw["date"].max())
    latest_coverage = int(coverage.loc[coverage["date"].eq(latest), "stocks"].iloc[0])
    if normalized_panel is None or breakpoints is None:
        panel, breaks, _ = normalize_causal_panel(snapshot_dir)
    else:
        panel = normalized_panel
        breaks = breakpoints
    latest_panel = panel.loc[panel["date"].eq(latest)]
    latest_required = latest_panel[["open", "high", "low", "close", "volume", "amount", "turn", "pctChg"]]
    latest_complete = bool(
        len(latest_panel) >= max(5, math.floor(0.9 * max_coverage))
        and np.isfinite(latest_required.to_numpy(dtype=float)).all()
    )
    index_files = [
        item["path"]
        for item in _file_inventory(snapshot_dir)
        if any(token in item["path"].lower() for token in ("index", "hs300", "000300"))
    ]
    critical_checks = {
        "required_schema_resolved": True,
        "nonempty": len(raw) > 0,
        "unique_stock_date_keys": duplicate_rows == 0,
        "valid_six_digit_stock_codes": raw["stock_id"].str.fullmatch(r"\d{6}").all().item(),
        "at_least_60_trading_dates": raw["date"].nunique() >= 60,
        "active_ohlc_logic": int(ohlc_errors.sum()) == 0,
        "nonnegative_volume": bool(raw["volume"].dropna().ge(0).all()),
        "nonnegative_amount": bool(raw["amount"].dropna().ge(0).all()),
        "latest_date_equity_complete": latest_complete,
        "causal_normalization_completed": len(panel) == len(raw),
    }
    incoming_manifest = {
        "schema_version": "official_snapshot_incoming_manifest_v1",
        "version": version,
        "snapshot_dir": str(snapshot_dir),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": _file_inventory(snapshot_dir),
        "primary_equity_file": source,
        "rows": int(len(raw)),
        "stock_count": int(raw["stock_id"].nunique()),
        "trading_dates": int(raw["date"].nunique()),
        "date_min": raw["date"].min().date().isoformat(),
        "date_max": latest.date().isoformat(),
        "schema_hash": sha256_json(source["source_columns"]),
        "status": "passed" if all(critical_checks.values()) else "failed",
    }
    schema_validation = {
        "schema_version": "official_snapshot_schema_validation_v1",
        "version": version,
        "source_columns": source["source_columns"],
        "resolved_columns": source["resolved_columns"],
        "pandas_dtypes": {column: str(dtype) for column, dtype in raw.dtypes.items()},
        "date_format_normalized": "YYYY-MM-DD",
        "stock_code_format": "six digits in source; sh./sz. prefix only in normalized panel",
        "duplicate_key_rows": duplicate_rows,
        "missing_values": missing,
        "infinite_values": inf_counts,
        "ohlc_logic_error_rows": int(ohlc_errors.sum()),
        "pct_change_unit": "percentage_points",
        "pct_change_preclose_median_abs_error": float(pct_error.dropna().median()),
        "pct_change_preclose_q99_abs_error": float(pct_error.dropna().quantile(0.99)),
        "volume_unit": "UNKNOWN_not_declared_in_repository_snapshot",
        "amount_unit": "UNKNOWN_not_declared_in_repository_snapshot",
        "turnover_unit": "percentage_points_inferred_from_column_semantics",
        "suspension_representation": "derived by frozen suspension_mask from zero-volume flat OHLC rows",
        "adjustment_definition": "UNKNOWN_not_present_in_repository_snapshot",
        "market_index_files": index_files,
        "market_index_required_by_frozen_f0": False,
        "numeric_matrix_finite_fraction": float(finite.mean()),
        "critical_checks": critical_checks,
        "status": "passed" if all(critical_checks.values()) else "failed",
    }
    date_coverage = {
        "schema_version": "official_snapshot_date_coverage_v1",
        "version": version,
        "date_min": raw["date"].min().date().isoformat(),
        "date_max": latest.date().isoformat(),
        "trading_dates": int(raw["date"].nunique()),
        "maximum_daily_stock_coverage": max_coverage,
        "minimum_daily_stock_coverage": int(coverage["stocks"].min()),
        "median_daily_stock_coverage": float(coverage["stocks"].median()),
        "latest_daily_stock_coverage": latest_coverage,
        "latest_date_complete": latest_complete,
        "coverage_sha256": sha256_json(
            [
                {"date": row.date.date().isoformat(), "stocks": int(row.stocks)}
                for row in coverage.itertuples(index=False)
            ]
        ),
        "status": "passed" if latest_complete else "failed",
    }
    candidate_coverage = {
        "schema_version": "official_snapshot_candidate_coverage_v1",
        "version": version,
        "latest_date": latest.date().isoformat(),
        "latest_rows": int(len(latest_panel)),
        "latest_suspended": int(latest_panel["is_suspended_on_feature_date"].sum()),
        "latest_legal_t_day_candidates": int((~latest_panel["is_suspended_on_feature_date"]).sum()),
        "history_60_rows_or_more": int(
            panel.groupby("code")["date"].size().ge(60).sum()
        ),
        "status": "passed" if latest_complete and len(latest_panel) >= 5 else "failed",
    }
    breakpoint_validation = {
        "schema_version": "official_snapshot_breakpoint_validation_v1",
        "version": version,
        "frozen_cleaner": "final_pipeline.cleaning::causal_transform",
        "break_count": int(len(breaks)),
        "approved_break_count": int(breaks["auto_repair_approved"].sum()) if len(breaks) else 0,
        "unresolved_break_count": int((~breaks["auto_repair_approved"]).sum()) if len(breaks) else 0,
        "extreme_official_pct_change_rows_abs_gt_30": int(raw["pct_change"].abs().gt(30).sum()),
        "breaks": [
            {
                key: (
                    value.isoformat()
                    if isinstance(value, pd.Timestamp)
                    else value.item()
                    if isinstance(value, np.generic)
                    else value
                )
                for key, value in record.items()
            }
            for record in breaks.to_dict(orient="records")
        ],
        "status": "passed" if len(breaks) == 0 or bool(breaks["auto_repair_approved"].all()) else "failed",
    }
    return {
        "incoming_manifest": incoming_manifest,
        "schema_validation": schema_validation,
        "date_coverage": date_coverage,
        "candidate_coverage": candidate_coverage,
        "breakpoint_validation": breakpoint_validation,
    }


def write_inspection_reports(reports: dict[str, dict[str, Any]], report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in reports.items():
        atomic_json(payload, report_dir / f"{name}.json")


def normalize_snapshot(snapshot_dir: Path, version: str) -> dict[str, Any]:
    snapshot_dir = snapshot_dir.resolve()
    output_dir = snapshot_dir / NORMALIZED_DIR
    output = output_dir / NORMALIZED_EQUITY_FILE
    manifest_path = output_dir / NORMALIZED_MANIFEST
    if output.exists() or manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite normalized snapshot: {output_dir}")
    panel, breaks, source = normalize_causal_panel(snapshot_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    temporary = output.with_suffix(output.suffix + ".part")
    panel.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(output)
    break_path = output_dir / "breakpoints.csv"
    breaks.to_csv(break_path, index=False, lineterminator="\n")
    manifest = {
        "schema_version": "official_snapshot_normalized_manifest_v1",
        "version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "cleaning_source": "final_pipeline.cleaning::causal_transform",
        "cleaning_policy": "official_clean_causal_v1",
        "rows": int(len(panel)),
        "stock_count": int(panel["code"].nunique()),
        "trading_dates": int(panel["date"].nunique()),
        "date_min": panel["date"].min().date().isoformat(),
        "date_max": panel["date"].max().date().isoformat(),
        "columns": panel.columns.tolist(),
        "schema_sha256": sha256_json(panel.columns.tolist()),
        "equity_path": f"{NORMALIZED_DIR}/{NORMALIZED_EQUITY_FILE}",
        "equity_sha256": sha256_file(output),
        "breakpoint_path": f"{NORMALIZED_DIR}/breakpoints.csv",
        "breakpoint_sha256": sha256_file(break_path),
        "contains_labels": False,
        "status": "passed",
    }
    atomic_json(manifest, manifest_path)
    return manifest


def compare_snapshots(incoming_dir: Path, current_dir: Path | None, version: str) -> dict[str, Any]:
    incoming, incoming_source = load_official_equities(incoming_dir)
    current_present = bool(
        current_dir is not None
        and (
            (current_dir / EQUITY_FILE).is_file()
            or all((current_dir / name).is_file() for name in OFFICIAL_SPLIT_EQUITY_FILES)
        )
    )
    if not current_present:
        return {
            "schema_version": "official_snapshot_overlap_validation_v1",
            "version": version,
            "current_present": False,
            "comparison": "initial_activation",
            "overlap_rows": 0,
            "rewritten_rows": 0,
            "new_dates": sorted(incoming["date"].dt.date.astype(str).unique().tolist()),
            "incoming_source_sha256": incoming_source["sha256"],
            "status": "passed_no_current",
        }
    current, current_source = load_official_equities(current_dir)
    overlap = current.merge(
        incoming,
        on=["stock_id", "date"],
        how="inner",
        suffixes=("_current", "_incoming"),
        validate="one_to_one",
    )
    changed = np.zeros(len(overlap), dtype=bool)
    max_abs_difference: dict[str, float] = {}
    for column in COMPARISON_COLUMNS:
        left = overlap[f"{column}_current"].to_numpy(dtype=float)
        right = overlap[f"{column}_incoming"].to_numpy(dtype=float)
        equal = np.isclose(left, right, rtol=1e-10, atol=1e-10, equal_nan=True)
        changed |= ~equal
        finite = np.isfinite(left) & np.isfinite(right)
        max_abs_difference[column] = float(np.max(np.abs(left[finite] - right[finite]))) if finite.any() else 0.0
    current_dates = set(current["date"].dt.date.astype(str))
    incoming_dates = set(incoming["date"].dt.date.astype(str))
    rewritten_rows = int(changed.sum())
    return {
        "schema_version": "official_snapshot_overlap_validation_v1",
        "version": version,
        "current_present": True,
        "current_source_sha256": current_source["sha256"],
        "incoming_source_sha256": incoming_source["sha256"],
        "overlap_rows": int(len(overlap)),
        "rewritten_rows": rewritten_rows,
        "rewritten_fraction": float(rewritten_rows / len(overlap)) if len(overlap) else 0.0,
        "max_abs_difference": max_abs_difference,
        "new_dates": sorted(incoming_dates - current_dates),
        "removed_dates": sorted(current_dates - incoming_dates),
        "old_history_rewritten": rewritten_rows > 0,
        "status": "passed" if rewritten_rows == 0 and current_dates.issubset(incoming_dates) else "failed",
    }


def _safe_child(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    resolved.relative_to(root.resolve())
    return resolved


def activate_snapshot(
    incoming_dir: Path,
    snapshots_root: Path,
    version: str,
    reports: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    snapshots_root = snapshots_root.resolve()
    incoming_dir = _safe_child(incoming_dir, snapshots_root)
    current = _safe_child(snapshots_root / "current", snapshots_root)
    archived_root = _safe_child(snapshots_root / "archived", snapshots_root)
    normalized_manifest_path = incoming_dir / NORMALIZED_DIR / NORMALIZED_MANIFEST
    if not normalized_manifest_path.is_file():
        raise FileNotFoundError("Incoming snapshot has not been normalized")
    required = ("schema_validation", "date_coverage", "candidate_coverage", "breakpoint_validation")
    failed = {name: reports[name].get("status") for name in required if reports[name].get("status") != "passed"}
    overlap_status = reports["overlap_validation"].get("status")
    if overlap_status not in {"passed", "passed_no_current"}:
        failed["overlap_validation"] = overlap_status
    if failed:
        raise PermissionError(f"Snapshot activation blocked by critical checks: {failed}")

    normalized_manifest = json.loads(normalized_manifest_path.read_text(encoding="utf-8"))
    previous_version: str | None = None
    archived_path: str | None = None
    if current.exists():
        current_manifest_path = current / ACTIVATED_MANIFEST
        if not current_manifest_path.is_file():
            raise ValueError("Current snapshot is missing its activation manifest")
        previous = json.loads(current_manifest_path.read_text(encoding="utf-8"))
        previous_version = str(previous["version"])
        archived = _safe_child(archived_root / previous_version, snapshots_root)
        if archived.exists():
            raise FileExistsError(f"Archive target already exists: {archived}")
        archived.parent.mkdir(parents=True, exist_ok=True)
        current.replace(archived)
        archived_path = archived.relative_to(snapshots_root).as_posix()

    staging = _safe_child(snapshots_root / f".current.{version}.part", snapshots_root)
    if staging.exists():
        raise FileExistsError(f"Stale activation staging directory exists: {staging}")
    shutil.copytree(incoming_dir, staging)
    activated_at = datetime.now(timezone.utc).isoformat()
    activation = {
        "schema_version": "official_snapshot_activation_manifest_v1",
        "version": version,
        "activated_at_utc": activated_at,
        "previous_version": previous_version,
        "archived_previous_path": archived_path,
        "source_incoming_path": incoming_dir.relative_to(snapshots_root).as_posix(),
        "normalized_equity_sha256": normalized_manifest["equity_sha256"],
        "source_equity_sha256": normalized_manifest["source"]["sha256"],
        "date_min": normalized_manifest["date_min"],
        "date_max": normalized_manifest["date_max"],
        "rows": normalized_manifest["rows"],
        "stock_count": normalized_manifest["stock_count"],
        "schema_sha256": normalized_manifest["schema_sha256"],
        "checks": {name: reports[name].get("status") for name in (*required, "overlap_validation")},
        "status": "passed",
    }
    atomic_json(activation, staging / ACTIVATED_MANIFEST)
    staging.replace(current)
    activation["current_path"] = current.relative_to(snapshots_root).as_posix()
    return activation
