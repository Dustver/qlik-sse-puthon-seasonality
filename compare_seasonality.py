import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from ets_forecast import detect_seasonality_period, detect_seasonality_period_ets


def _parse_date_arg(value):
    if not value:
        return None
    dt = pd.to_datetime(value, errors="coerce")
    if pd.isna(dt):
        return None
    return pd.Timestamp(dt).to_period("M").to_timestamp(how="start")


def _normalize_series_to_float(series):
    if series.dtype == object:
        series = series.astype(str).str.replace(",", ".", regex=False)
        series = series.replace({"-": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(series, errors="coerce")


def _detect_date_columns(df, explicit=None):
    if explicit:
        cols = [c.strip() for c in explicit.split(",")]
        return cols

    date_cols = []
    for col in df.columns:
        parsed = pd.to_datetime(col, errors="coerce")
        if not pd.isna(parsed):
            date_cols.append(col)
    return date_cols


def _build_rows(row, date_cols):
    rows = []
    for col in date_cols:
        dt = pd.to_datetime(col, errors="coerce")
        if pd.isna(dt):
            continue
        val = row[col]
        if pd.isna(val):
            continue
        rows.append((pd.Timestamp(dt).to_period("M").to_timestamp(how="start"), float(val)))
    return rows


def _compute_metrics(excel_vals, py_vals):
    mask = ~np.isnan(excel_vals)
    excel_vals = excel_vals[mask]
    py_vals = py_vals[mask]
    n = len(excel_vals)
    if n == 0:
        return {
            "count": 0,
            "pct_exact": 0.0,
            "pct_relaxed": 0.0,
            "max_abs_diff": 0.0,
            "mean_abs_diff_mismatches": 0.0,
        }

    exact = excel_vals == py_vals
    pct_exact = float(exact.sum()) / float(n) * 100.0

    py_relaxed = py_vals.copy()
    py_relaxed[py_relaxed == 1] = 0
    relaxed = excel_vals == py_relaxed
    pct_relaxed = float(relaxed.sum()) / float(n) * 100.0

    diffs = np.abs(excel_vals - py_relaxed)
    max_abs_diff = float(np.nanmax(diffs)) if diffs.size else 0.0

    mismatches = diffs[diffs > 0]
    mean_abs_diff = float(np.nanmean(mismatches)) if mismatches.size else 0.0

    return {
        "count": int(n),
        "pct_exact": pct_exact,
        "pct_relaxed": pct_relaxed,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff_mismatches": mean_abs_diff,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare Excel seasonality vs Python")
    parser.add_argument("--input", required=True, help="Path to Excel or CSV file")
    parser.add_argument("--sheet", default=None, help="Excel sheet name (optional)")
    parser.add_argument("--id_col", default="Модификация исходная", help="ID column name")
    parser.add_argument("--excel_col", default="СЕЗОННОСТЬ", help="Excel seasonality column name")
    parser.add_argument("--date_cols", default=None, help="Comma-separated list of date columns")
    parser.add_argument("--method", choices=["fft", "ets"], default="fft")
    parser.add_argument("--start_date", default=None, help="YYYY-MM-01")
    parser.add_argument("--end_date", default=None, help="YYYY-MM-01")
    parser.add_argument("--min_density", type=float, default=0.3)
    parser.add_argument("--output", default="comparison_output.csv")
    args = parser.parse_args()

    if args.input.lower().endswith(".csv"):
        df = pd.read_csv(args.input, sep=None, engine="python")
    else:
        df = pd.read_excel(args.input, sheet_name=args.sheet)

    date_cols = _detect_date_columns(df, args.date_cols)
    for col in date_cols:
        df[col] = _normalize_series_to_float(df[col])

    start_date = _parse_date_arg(args.start_date)
    end_date = _parse_date_arg(args.end_date)

    py_vals = []
    for _, row in df.iterrows():
        rows = _build_rows(row, date_cols)
        if args.method == "ets":
            py = detect_seasonality_period_ets(rows, start_date, end_date, args.min_density)
        else:
            py = detect_seasonality_period(rows, start_date, end_date, args.min_density)
        py_vals.append(py)

    df["Seasonality_Python"] = py_vals

    excel_vals = _normalize_series_to_float(df[args.excel_col]).to_numpy(dtype=float)
    py_vals = np.array(py_vals, dtype=float)

    metrics = _compute_metrics(excel_vals, py_vals)

    df.to_csv(args.output, index=False)

    print("Rows compared:", metrics["count"])
    print("Exact match %:", round(metrics["pct_exact"], 2))
    print("Relaxed match % (Python 1 = Excel 0):", round(metrics["pct_relaxed"], 2))
    print("Max absolute difference:", round(metrics["max_abs_diff"], 4))
    print("Mean absolute difference (mismatches only):", round(metrics["mean_abs_diff_mismatches"], 4))


if __name__ == "__main__":
    main()
