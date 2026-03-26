import logging
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tools.sm_exceptions import ConvergenceWarning


_EXCEL_EPOCH = datetime(1899, 12, 30)
_DEFAULT_SEASONAL_PERIODS = 12
_MIN_POINTS = 3


# ----------------------------
# Data preprocessing utilities
# ----------------------------
def _parse_dual_date(dual):
    """
    Parse Qlik Dual into a month-start Timestamp.
    Prefer string parsing; fallback to Qlik/Excel serial date.
    """
    dt = None
    if getattr(dual, "strData", ""):
        dt = pd.to_datetime(dual.strData, errors="coerce")
        if pd.isna(dt):
            dt = pd.to_datetime(dual.strData, errors="coerce", dayfirst=True)

    if (dt is None or pd.isna(dt)) and getattr(dual, "numData", None) is not None:
        try:
            dt = _EXCEL_EPOCH + timedelta(days=float(dual.numData))
        except Exception:
            dt = None

    if dt is None or pd.isna(dt):
        return None

    ts = pd.Timestamp(dt)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    # Use Period('M') and explicitly request start time to avoid "MS" freq error.
    return ts.to_period("M").to_timestamp(how="start")


def _parse_optional_dual_date(dual):
    """
    Like _parse_dual_date, but treats empty/NULL duals as None.
    This avoids interpreting NULL() as 1899-12-30 when Qlik passes 0.
    """
    if dual is None:
        return None
    has_str = bool(getattr(dual, "strData", ""))
    num = getattr(dual, "numData", None)
    if not has_str:
        if num is None:
            return None
        if isinstance(num, float) and np.isnan(num):
            return None
        if float(num) == 0.0:
            return None
    return _parse_dual_date(dual)


def _normalize_int(value):
    if value is None:
        return None
    try:
        v = int(value)
    except (TypeError, ValueError):
        return None
    if v <= 0:
        return None
    return v


def _normalize_float(value):
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v < 0:
        return None
    return v


def parse_request_rows(request_iterator, parse_horizon=False):
    """
    Parse SSE rows into time series and optional parameters.
    Expected columns:
      0: date (dual)
      1: value (numeric)
      2: seasonal_periods (numeric, optional)
      3: horizon (numeric, optional; tensor only)
    """
    rows = []
    seasonal_override = None
    horizon_override = None

    for request_rows in request_iterator:
        for row in request_rows.rows:
            if len(row.duals) < 2:
                continue
            dt = _parse_dual_date(row.duals[0])
            if dt is None:
                continue
            val = row.duals[1].numData
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            rows.append((dt, float(val)))

            if len(row.duals) > 2:
                seasonal_override = _normalize_int(row.duals[2].numData) or seasonal_override
            if parse_horizon and len(row.duals) > 3:
                horizon_override = _normalize_int(row.duals[3].numData) or horizon_override

    return rows, seasonal_override, horizon_override


def parse_seasonality_request(request_iterator):
    """
    Parse SSE rows for ETSSeasonality.
    Expected columns:
      0: date (dual)
      1: value (numeric)
      2: start_date (dual, optional)
      3: end_date (dual, optional)
      4: min_density (numeric, optional)
    """
    rows = []
    start_date = None
    end_date = None
    min_density = None

    for request_rows in request_iterator:
        for row in request_rows.rows:
            if len(row.duals) < 2:
                continue
            dt = _parse_dual_date(row.duals[0])
            if dt is None:
                continue
            val = row.duals[1].numData
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            rows.append((dt, float(val)))

            if len(row.duals) > 2 and start_date is None:
                start_date = _parse_optional_dual_date(row.duals[2])
            if len(row.duals) > 3 and end_date is None:
                end_date = _parse_optional_dual_date(row.duals[3])
            if len(row.duals) > 4 and min_density is None:
                min_density = _normalize_float(row.duals[4].numData)

    return rows, start_date, end_date, min_density


def prepare_series(rows, start_date=None, end_date=None, return_density=False):
    """
    Convert rows into a monthly time series indexed by month start ('MS').
    Missing months are filled via interpolation, then ffill/bfill to avoid gaps
    at the ends. Interpolation is chosen to avoid stepwise jumps from ffill.
    """
    if not rows:
        return None

    df = pd.DataFrame(rows, columns=["ds", "y"]).dropna()
    if df.empty:
        return None

    series = df.groupby("ds", as_index=True)["y"].mean().sort_index()

    start_idx = start_date if start_date is not None else series.index.min()
    end_idx = end_date if end_date is not None else series.index.max()
    if start_idx > end_idx:
        if return_density:
            return None, 0.0
        return None

    full_idx = pd.date_range(start_idx, end_idx, freq="MS")
    series = series.reindex(full_idx)

    series = series.replace([np.inf, -np.inf], np.nan)
    if series.isna().all():
        if return_density:
            return None, 0.0
        return None

    observed = series.notna().sum()
    total = len(series)
    density = float(observed) / float(total) if total > 0 else 0.0

    series = series.interpolate(method="time", limit_direction="both")
    series = series.ffill().bfill()
    if return_density:
        return series, density
    return series


# ----------------------------
# Model training & forecasting
# ----------------------------
def _detect_seasonal_periods(nobs, override):
    if override is not None:
        return override
    if nobs >= 2 * _DEFAULT_SEASONAL_PERIODS:
        return _DEFAULT_SEASONAL_PERIODS
    return None


def _fit_model(series, seasonal_periods):
    seasonal = "add" if seasonal_periods else None
    model = ETSModel(
        series,
        trend="add",
        seasonal=seasonal,
        seasonal_periods=seasonal_periods,
    )
    # Suppress expected convergence warnings; we handle failures explicitly.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        return model.fit()


def _series_is_constant(series):
    if series is None or series.empty:
        return True
    values = series.dropna().values
    if values.size == 0:
        return True
    return np.nanvar(values) < 1e-12


def _postprocess_forecast(values, series):
    # If historical data is non-negative, avoid negative forecasts.
    if series is not None and series.dropna().min() >= 0:
        return np.maximum(values, 0)
    return values


def _fallback_forecast(series, steps):
    if series is None or series.empty:
        return np.array([np.nan] * steps, dtype=float)
    # Naive fallback: repeat last observed value
    last_val = float(series.dropna().iloc[-1])
    return np.array([last_val] * steps, dtype=float)


def forecast_next(rows, seasonal_override=None):
    if len(rows) < _MIN_POINTS:
        return float("nan")

    series = prepare_series(rows)
    if series is None or series.dropna().shape[0] < _MIN_POINTS:
        return float("nan")

    if _series_is_constant(series):
        return float(series.dropna().iloc[-1])

    seasonal_periods = _detect_seasonal_periods(len(series), seasonal_override)
    if seasonal_periods and len(series) < 2 * seasonal_periods:
        seasonal_periods = None

    try:
        res = _fit_model(series, seasonal_periods)
        forecast = res.forecast(1)
        value = float(forecast.iloc[0])
        value = float(_postprocess_forecast(np.array([value]), series)[0])
        return value
    except Exception as exc:
        logging.exception("ETS forecast failed, fallback used: %s", exc)
        value = _fallback_forecast(series, 1)[0]
        return float(_postprocess_forecast(np.array([value]), series)[0])


def forecast_table(rows, seasonal_override=None, horizon=12):
    horizon = _normalize_int(horizon) or 12

    if len(rows) < _MIN_POINTS:
        return [], horizon

    series = prepare_series(rows)
    if series is None or series.dropna().shape[0] < _MIN_POINTS:
        return [], horizon

    if _series_is_constant(series):
        values = _fallback_forecast(series, horizon)
        values = _postprocess_forecast(values, series)
        start = series.index.max() + pd.offsets.MonthBegin(1)
        dates = pd.date_range(start, periods=horizon, freq="MS")
        rows_out = list(zip(dates, values.tolist()))
        return rows_out, horizon

    seasonal_periods = _detect_seasonal_periods(len(series), seasonal_override)
    if seasonal_periods and len(series) < 2 * seasonal_periods:
        seasonal_periods = None

    try:
        res = _fit_model(series, seasonal_periods)
        forecast = res.forecast(horizon)
        values = np.array(forecast, dtype=float)
    except Exception as exc:
        logging.exception("ETS forecast failed, fallback used: %s", exc)
        values = _fallback_forecast(series, horizon)

    values = _postprocess_forecast(values, series)

    start = series.index.max() + pd.offsets.MonthBegin(1)
    dates = pd.date_range(start, periods=horizon, freq="MS")
    rows_out = list(zip(dates, values.tolist()))
    return rows_out, horizon


def detect_seasonality_period(rows, start_date=None, end_date=None, min_density=None):
    """
    Seasonality detection for monthly data using a simple spectral (FFT) approach.

    Logic:
    1) Build a monthly series with interpolation (same preprocessing as forecasting).
    2) Remove linear trend to avoid dominance in the spectrum.
    3) Compute FFT power spectrum.
    4) For candidate periods 2..12 (with at least 2 cycles in data), pick the
       period with maximum spectral power.

    Returns:
      - Seasonal period as float (e.g., 2, 6, 12).
      - 0.0 if not enough data or period cannot be detected.
    """
    if len(rows) < _MIN_POINTS:
        return 0.0

    series, density = prepare_series(rows, start_date, end_date, return_density=True)
    if series is None or series.dropna().shape[0] < _MIN_POINTS:
        return 0.0

    if min_density is None:
        min_density = 0.3
    if density < float(min_density):
        return 0.0

    if _series_is_constant(series):
        return 0.0

    values = series.values.astype(float)
    nobs = len(values)
    candidate_periods = [p for p in range(2, _DEFAULT_SEASONAL_PERIODS + 1) if nobs >= 2 * p]
    if not candidate_periods:
        return 0.0

    # Detrend (linear) to reduce trend dominance.
    x = np.arange(nobs, dtype=float)
    slope, intercept = np.polyfit(x, values, 1)
    detrended = values - (slope * x + intercept)

    fft_vals = np.fft.rfft(detrended)
    power = np.abs(fft_vals) ** 2

    best_period = 0
    best_power = 0.0
    max_k = len(power) - 1

    for period in candidate_periods:
        k = int(round(nobs / float(period)))
        if k < 1 or k > max_k:
            continue
        pwr = power[k]
        if pwr > best_power:
            best_power = pwr
            best_period = period

    return float(best_period) if best_period else 0.0


def detect_seasonality_period_ets(rows, start_date=None, end_date=None, min_density=None):
    """
    Seasonality detection for monthly data using ETS model selection (AICc/AIC).

    Logic:
    1) Build a monthly series with interpolation (same preprocessing as forecasting).
    2) Fit a baseline ETS model without seasonality.
    3) Fit seasonal ETS models for candidate periods (2..12) and select the
       lowest AICc (fallback to AIC).
    4) If baseline is best -> return 0, else return selected period.

    Returns 0.0 if data is insufficient or density is below threshold.
    """
    if len(rows) < _MIN_POINTS:
        return 0.0

    series, density = prepare_series(rows, start_date, end_date, return_density=True)
    if series is None or series.dropna().shape[0] < _MIN_POINTS:
        return 0.0

    if min_density is None:
        min_density = 0.3
    if density < float(min_density):
        return 0.0

    if _series_is_constant(series):
        return 0.0

    nobs = len(series)
    candidate_periods = [p for p in range(2, _DEFAULT_SEASONAL_PERIODS + 1) if nobs >= 2 * p]
    if not candidate_periods:
        return 0.0

    def _criterion(result):
        if hasattr(result, "aicc") and result.aicc is not None:
            return float(result.aicc)
        if hasattr(result, "aic") and result.aic is not None:
            return float(result.aic)
        return float("inf")

    best_period = 0
    best_score = float("inf")

    # Baseline: no seasonality
    try:
        res = _fit_model(series, None)
        best_score = _criterion(res)
    except Exception:
        best_score = float("inf")

    baseline_score = best_score

    for period in candidate_periods:
        try:
            res = _fit_model(series, period)
            score = _criterion(res)
        except Exception:
            continue
        if score < best_score:
            best_score = score
            best_period = period

    # If no seasonal model beats baseline, return 0
    if best_period == 0 or best_score >= baseline_score:
        return 0.0

    return float(best_period)
