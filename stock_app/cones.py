"""Probability cone construction and realized price evaluation utilities.

Formats raw PatchTST quantile forecasts into structured probability cones and
enriches stored predictions with post-prediction actual market trajectories.
Supports multi-horizon forecasting (daily 'd', hourly 'h', T+0 intraday milestones).
"""

from __future__ import annotations

import datetime
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_MAX_ABS_LOG_RETURN: float = 10.0


def _safe_exp_price(
    anchor_close: float,
    log_ret: float,
    max_abs_log_ret: float = _MAX_ABS_LOG_RETURN,
) -> float:
    """Computes anchor_close * exp(clamped_log_ret) safely without OverflowError or inf."""
    base = float(anchor_close) if (anchor_close is not None and math.isfinite(float(anchor_close))) else 0.0
    r = float(log_ret) if (log_ret is not None and math.isfinite(float(log_ret))) else 0.0
    clamped_r = max(-max_abs_log_ret, min(max_abs_log_ret, r))
    price = base * math.exp(clamped_r)
    if not math.isfinite(price):
        return 0.0
    return round(price, 4)


def _finite_float_or(raw: Any, default: float) -> float:
    """Returns float(raw) if finite, otherwise default."""
    if raw is None or not pd.notna(raw):
        return default
    try:
        val = float(raw)
        return val if math.isfinite(val) else default
    except (ValueError, TypeError):
        return default


def to_yyyy_mm_dd(val: Any) -> str:
    """Standardizes any datetime, timestamp, or string to strict YYYY-MM-DD format."""
    if val is None or val == "":
        return ""
    try:
        ts = pd.to_datetime(val)
        return ts.strftime("%Y-%m-%d")
    except Exception:
        s = str(val).strip()
        return s[:10]


def to_iso_timestamp(val: Any) -> str:
    """Standardizes any datetime, timestamp, or string to an ISO 8601 string or empty string."""
    if val is None or val == "":
        return ""
    try:
        ts = pd.to_datetime(val)
        return ts.isoformat()
    except Exception:
        return str(val).strip()


def format_horizon_key(step: int, horizon_unit: str = "d") -> str:
    """Formats a horizon step and unit into a standard key, e.g. '1d', '5d', '1h', '0d'."""
    return f"{int(step)}{horizon_unit}"


_HORIZON_SPEC_RE = re.compile(r"^(\d+)([dh])?$")


def parse_horizon_spec(raw: Any) -> Tuple[Optional[int], Optional[str]]:
    """Parses a target_horizon value into (step, unit).

    Accepts:
      - None, "", "auto", "none", "null" -> (None, None)
      - Non-negative int / np.integer (excluding bool) -> (int(raw), None)
      - Strings like "0", "5", "0d", "1d", "5d", "20d", "1h", "4H" -> (step, unit)

    Raises ValueError on booleans, negative values, floats, or malformed strings.
    """
    if raw is None:
        return None, None
    if isinstance(raw, bool):
        raise ValueError(f"Invalid target_horizon: {raw!r} (boolean not allowed)")
    if isinstance(raw, (int, np.integer)):
        step = int(raw)
        if step < 0:
            raise ValueError(f"Invalid target_horizon: {raw!r} (must be >= 0)")
        return step, None
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("", "auto", "none", "null"):
            return None, None
        m = _HORIZON_SPEC_RE.match(s)
        if not m:
            raise ValueError(
                f"Invalid target_horizon: {raw!r}. Expected 'auto', a non-negative integer, or '<int>d'/'<int>h'."
            )
        return int(m.group(1)), m.group(2)
    raise ValueError(f"Invalid target_horizon type: {type(raw).__name__}")


def parse_target_horizon(raw: Any) -> Optional[int]:
    """Parses a target_horizon value into a non-negative integer step or None."""
    step, _ = parse_horizon_spec(raw)
    return step


def resolve_quantile_indices(quantiles: List[float]) -> Dict[str, Optional[int]]:
    """Maps standard quantile keys (q05..q95) to their index in the quantiles list.
    Guards against index collisions when custom quantiles are passed.
    """
    if not quantiles:
        return {
            "q05": None,
            "q10": None,
            "q25": None,
            "q50": None,
            "q75": None,
            "q90": None,
            "q95": None,
        }

    q_round = [round(float(q), 2) for q in quantiles]
    targets = {
        "q05": 0.05,
        "q10": 0.10,
        "q25": 0.25,
        "q50": 0.50,
        "q75": 0.75,
        "q90": 0.90,
        "q95": 0.95,
    }

    result: Dict[str, Optional[int]] = {k: None for k in targets}
    used_indices: set[int] = set()

    # Pass 1: Exact matches
    for k, target in targets.items():
        if target in q_round:
            idx = q_round.index(target)
            if idx not in used_indices:
                result[k] = idx
                used_indices.add(idx)

    # Pass 2: Fallbacks for core quantiles (q10, q90, q50) avoiding collisions
    n = len(quantiles)
    if n == 1:
        if result["q50"] is None and 0 not in used_indices:
            result["q50"] = 0
            used_indices.add(0)
    elif n >= 2:
        if result["q10"] is None and 0 not in used_indices:
            result["q10"] = 0
            used_indices.add(0)
        if result["q90"] is None and (n - 1) not in used_indices:
            result["q90"] = n - 1
            used_indices.add(n - 1)
        if result["q50"] is None:
            mid_idx = n // 2
            if mid_idx not in used_indices:
                result["q50"] = mid_idx
                used_indices.add(mid_idx)

    return result


def _check_in_band(lower: Optional[float], act: Optional[float], upper: Optional[float]) -> Optional[bool]:
    """Returns True if lower <= act <= upper, False if outside, or None if any input is missing/invalid."""
    if lower is None or upper is None or act is None:
        return None
    try:
        if not (pd.notna(lower) and pd.notna(upper) and pd.notna(act)):
            return None
        l_f = float(lower)
        u_f = float(upper)
        a_f = float(act)
        if not (math.isfinite(l_f) and math.isfinite(u_f) and math.isfinite(a_f)):
            return None
        return bool(l_f <= a_f <= u_f)
    except (ValueError, TypeError):
        return None


def build_cone_and_summary(
    anchor_date: str,
    anchor_close: float,
    milestones: List[int],
    quantiles: List[float],
    pred_cum_returns: np.ndarray,
    sample_std: Optional[np.ndarray] = None,
    horizon_unit: str = "d",
    anchor_timestamp: Optional[str] = None,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Builds the structured cone and summary dicts from cumulative log-return predictions.

    Args:
        anchor_date: YYYY-MM-DD date string of the last input bar.
        anchor_close: Closing price at anchor_date.
        milestones: List of horizon steps (e.g. [1, 2, 5, 20] or [0, 1, 2, 3, 5]).
        quantiles: List of quantile levels (e.g. [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]).
        pred_cum_returns: Array of shape [len(milestones), len(quantiles)] with cumulative log returns.
        sample_std: Optional array of shape [len(milestones), len(quantiles)] with ensemble std.
        horizon_unit: Unit of horizon ("d" for days, "h" for hours).
        anchor_timestamp: Optional full ISO timestamp string for high-resolution forecasting.
    """
    anchor_date_clean = to_yyyy_mm_dd(anchor_date)
    q_idx = resolve_quantile_indices(quantiles)
    if sample_std is None:
        std_arr = np.zeros_like(pred_cum_returns)
    else:
        std_raw = np.asarray(sample_std, dtype=np.float64)
        if std_raw.ndim == 1 and pred_cum_returns.ndim == 2 and len(std_raw) == pred_cum_returns.shape[0]:
            std_arr = np.repeat(std_raw[:, None], pred_cum_returns.shape[1], axis=1)
        else:
            std_arr = std_raw

    milestone_entries: List[Dict[str, Any]] = []
    summary_by_horizon: Dict[str, Any] = {}

    for h_i, m in enumerate(milestones):
        rets = pred_cum_returns[h_i]
        stds = std_arr[h_i] if h_i < len(std_arr) else np.zeros_like(rets)

        q_ret_map: Dict[str, float] = {}
        q_price_map: Dict[str, float] = {}
        q_std_map: Dict[str, float] = {}

        for q_name, idx in q_idx.items():
            if idx is not None and 0 <= idx < len(rets):
                val_ret = float(rets[idx]) if (pd.notna(rets[idx]) and math.isfinite(float(rets[idx]))) else 0.0
                q_ret_map[q_name] = round(val_ret, 6)
                val_std = float(stds[idx]) if (idx < len(stds) and pd.notna(stds[idx]) and math.isfinite(float(stds[idx]))) else 0.0
                q_std_map[q_name] = round(val_std, 6)

        # Ensure median q50 exists
        if "q50" not in q_ret_map:
            if q_ret_map:
                q_ret_map["q50"] = round(float(np.median(list(q_ret_map.values()))), 6)
            else:
                q_ret_map["q50"] = 0.0

        # Ensure q10 and q90 exist
        if "q10" not in q_ret_map:
            q_ret_map["q10"] = q_ret_map.get("q05", q_ret_map.get("q25", q_ret_map["q50"]))
        if "q90" not in q_ret_map:
            q_ret_map["q90"] = q_ret_map.get("q95", q_ret_map.get("q75", q_ret_map["q50"]))

        # Ensure monotonic order among core quantiles (q10 <= q50 <= q90)
        r10 = q_ret_map["q10"]
        r50 = q_ret_map["q50"]
        r90 = q_ret_map["q90"]
        r10, r50, r90 = sorted([r10, r50, r90])
        q_ret_map["q10"] = r10
        q_ret_map["q50"] = r50
        q_ret_map["q90"] = r90

        # Synthesize missing intermediate/tail quantiles ensuring proper spacing and non-negativity
        if "q25" not in q_ret_map:
            q_ret_map["q25"] = round(0.5 * (r10 + r50), 6)
        if "q75" not in q_ret_map:
            q_ret_map["q75"] = round(0.5 * (r50 + r90), 6)
        if "q05" not in q_ret_map:
            q_ret_map["q05"] = round(r10 - 0.25 * max(0.0, r50 - r10), 6)
        if "q95" not in q_ret_map:
            q_ret_map["q95"] = round(r90 + 0.25 * max(0.0, r90 - r50), 6)

        # Ensure all 7 quantiles are strictly non-decreasing (rearrangement / monotonic sorting)
        q_order = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]
        vals = [q_ret_map[k] for k in q_order]
        if any(vals[i] > vals[i + 1] for i in range(len(vals) - 1)):
            vals.sort()
            for k, v in zip(q_order, vals):
                q_ret_map[k] = round(v, 6)

        # Compute price map from sorted returns
        for k in q_order:
            q_price_map[k] = _safe_exp_price(anchor_close, q_ret_map[k])

        # Ensure core quantiles (q50, q10, q90) exist in q_std_map
        if "q50" not in q_std_map:
            if q_std_map:
                q_std_map["q50"] = round(float(np.median(list(q_std_map.values()))), 6)
            else:
                q_std_map["q50"] = 0.0
        if "q10" not in q_std_map:
            q_std_map["q10"] = q_std_map.get("q05", q_std_map.get("q25", q_std_map["q50"]))
        if "q90" not in q_std_map:
            q_std_map["q90"] = q_std_map.get("q95", q_std_map.get("q75", q_std_map["q50"]))

        # Synthesize missing standard deviations if needed
        if "q25" not in q_std_map:
            q_std_map["q25"] = round(0.5 * (q_std_map["q10"] + q_std_map["q50"]), 6)
        if "q75" not in q_std_map:
            q_std_map["q75"] = round(0.5 * (q_std_map["q50"] + q_std_map["q90"]), 6)
        if "q05" not in q_std_map:
            q_std_map["q05"] = q_std_map["q10"]
        if "q95" not in q_std_map:
            q_std_map["q95"] = q_std_map["q90"]

        r10 = q_ret_map["q10"]
        r50 = q_ret_map["q50"]
        r90 = q_ret_map["q90"]
        spread_80 = max(0.0, round(r90 - r10, 6))
        spread_50 = max(0.0, round(q_ret_map["q75"] - q_ret_map["q25"], 6))
        spread_90 = max(0.0, round(q_ret_map["q95"] - q_ret_map["q05"], 6))
        down_diff = max(1e-6, r50 - r10)
        up_diff = max(1e-6, r90 - r50)
        skew = round(up_diff / down_diff, 4)

        h_key = format_horizon_key(int(m), horizon_unit)
        entry = {
            "step": int(m),
            "horizon_days": int(m),  # backwards compatibility
            "horizon_unit": horizon_unit,
            "horizon_key": h_key,
            "returns": q_ret_map,
            "prices": q_price_map,
            "stds": q_std_map,
            "spread_80": spread_80,
            "spread_50": spread_50,
            "spread_90": spread_90,
            "skew": skew,
        }
        milestone_entries.append(entry)
        summary_by_horizon[h_key] = {
            "step": int(m),
            "horizon_unit": horizon_unit,
            "horizon_key": h_key,
            "ret_50": r50,
            "ret_10": r10,
            "ret_90": r90,
            "ret_25": q_ret_map["q25"],
            "ret_75": q_ret_map["q75"],
            "ret_05": q_ret_map["q05"],
            "ret_95": q_ret_map["q95"],
            "price_50": q_price_map["q50"],
            "price_10": q_price_map["q10"],
            "price_90": q_price_map["q90"],
            "price_25": q_price_map["q25"],
            "price_75": q_price_map["q75"],
            "price_05": q_price_map["q05"],
            "price_95": q_price_map["q95"],
            "spread_50": spread_50,
            "spread_80": spread_80,
            "spread_90": spread_90,
            "skew": skew,
        }

    cone: Dict[str, Any] = {
        "anchor_date": anchor_date_clean,
        "anchor_timestamp": anchor_timestamp,
        "anchor_close": round(float(anchor_close), 4),
        "horizon_unit": horizon_unit,
        "milestones": milestone_entries,
    }

    if horizon_unit == "d":
        d1 = summary_by_horizon.get("1d")
        d2 = summary_by_horizon.get("2d")
        d3 = summary_by_horizon.get("3d")
        d5 = summary_by_horizon.get("5d")
        d20 = summary_by_horizon.get("20d")

        summary: Dict[str, Any] = {
            "day1_ret_10": d1.get("ret_10") if d1 else None,
            "day1_ret_50": d1.get("ret_50", 0.0) if d1 else None,
            "day1_ret_90": d1.get("ret_90") if d1 else None,
            "price_1d_10": d1.get("price_10") if d1 else None,
            "day1_price_50": d1.get("price_50", anchor_close) if d1 else None,
            "price_1d_50": d1.get("price_50", anchor_close) if d1 else None,
            "price_1d_90": d1.get("price_90") if d1 else None,
            "volatility_spread_1d": d1.get("spread_80") if d1 else None,
            "skew_1d": d1.get("skew") if d1 else None,
            "cum2d_ret_10": d2.get("ret_10", 0.0) if d2 else None,
            "cum2d_ret_25": d2.get("ret_25", 0.0) if d2 else None,
            "cum2d_ret_50": d2.get("ret_50", 0.0) if d2 else None,
            "cum2d_ret_75": d2.get("ret_75", 0.0) if d2 else None,
            "cum2d_ret_90": d2.get("ret_90", 0.0) if d2 else None,
            "price_2d_10": d2.get("price_10", anchor_close) if d2 else None,
            "price_2d_25": d2.get("price_25", anchor_close) if d2 else None,
            "price_2d_50": d2.get("price_50", anchor_close) if d2 else None,
            "price_2d_75": d2.get("price_75", anchor_close) if d2 else None,
            "price_2d_90": d2.get("price_90", anchor_close) if d2 else None,
            "volatility_spread_2d": d2.get("spread_80", 0.0) if d2 else None,
            "skew_2d": d2.get("skew", 1.0) if d2 else None,
            "cum3d_ret_10": d3.get("ret_10") if d3 else None,
            "cum3d_ret_25": d3.get("ret_25") if d3 else None,
            "cum3d_ret_50": d3.get("ret_50") if d3 else None,
            "cum3d_ret_75": d3.get("ret_75") if d3 else None,
            "cum3d_ret_90": d3.get("ret_90") if d3 else None,
            "price_3d_10": d3.get("price_10") if d3 else None,
            "price_3d_25": d3.get("price_25") if d3 else None,
            "price_3d_50": d3.get("price_50") if d3 else None,
            "price_3d_75": d3.get("price_75") if d3 else None,
            "price_3d_90": d3.get("price_90") if d3 else None,
            "volatility_spread_3d": d3.get("spread_80") if d3 else None,
            "skew_3d": d3.get("skew") if d3 else None,
            "cum5d_ret_10": d5.get("ret_10") if d5 else None,
            "cum5d_ret_25": d5.get("ret_25") if d5 else None,
            "cum5d_ret_50": d5.get("ret_50") if d5 else None,
            "cum5d_ret_75": d5.get("ret_75") if d5 else None,
            "cum5d_ret_90": d5.get("ret_90") if d5 else None,
            "price_5d_10": d5.get("price_10") if d5 else None,
            "price_5d_25": d5.get("price_25") if d5 else None,
            "price_5d_50": d5.get("price_50") if d5 else None,
            "price_5d_75": d5.get("price_75") if d5 else None,
            "price_5d_90": d5.get("price_90") if d5 else None,
            "volatility_spread_5d": d5.get("spread_80") if d5 else None,
            "skew_5d": d5.get("skew") if d5 else None,
            "cum20d_ret_10": d20.get("ret_10") if d20 else None,
            "cum20d_ret_25": d20.get("ret_25") if d20 else None,
            "cum20d_ret_50": d20.get("ret_50") if d20 else None,
            "cum20d_ret_75": d20.get("ret_75") if d20 else None,
            "cum20d_ret_90": d20.get("ret_90") if d20 else None,
            "price_20d_10": d20.get("price_10") if d20 else None,
            "price_20d_25": d20.get("price_25") if d20 else None,
            "price_20d_50": d20.get("price_50") if d20 else None,
            "price_20d_75": d20.get("price_75") if d20 else None,
            "price_20d_90": d20.get("price_90") if d20 else None,
            "volatility_spread_20d": d20.get("spread_80") if d20 else None,
            "skew_20d": d20.get("skew") if d20 else None,
            "horizon_unit": horizon_unit,
            "horizons": summary_by_horizon,
        }
    else:
        # Non-daily horizons (e.g. hourly): daily flat keys evaluate to None
        summary = {
            "day1_ret_10": None,
            "day1_ret_50": None,
            "day1_ret_90": None,
            "price_1d_10": None,
            "day1_price_50": None,
            "price_1d_50": None,
            "price_1d_90": None,
            "volatility_spread_1d": None,
            "skew_1d": None,
            "cum2d_ret_10": None,
            "cum2d_ret_25": None,
            "cum2d_ret_50": None,
            "cum2d_ret_75": None,
            "cum2d_ret_90": None,
            "price_2d_10": None,
            "price_2d_25": None,
            "price_2d_50": None,
            "price_2d_75": None,
            "price_2d_90": None,
            "volatility_spread_2d": None,
            "skew_2d": None,
            "cum3d_ret_10": None,
            "cum3d_ret_25": None,
            "cum3d_ret_50": None,
            "cum3d_ret_75": None,
            "cum3d_ret_90": None,
            "price_3d_10": None,
            "price_3d_25": None,
            "price_3d_50": None,
            "price_3d_75": None,
            "price_3d_90": None,
            "volatility_spread_3d": None,
            "skew_3d": None,
            "cum5d_ret_10": None,
            "cum5d_ret_25": None,
            "cum5d_ret_50": None,
            "cum5d_ret_75": None,
            "cum5d_ret_90": None,
            "price_5d_10": None,
            "price_5d_25": None,
            "price_5d_50": None,
            "price_5d_75": None,
            "price_5d_90": None,
            "volatility_spread_5d": None,
            "skew_5d": None,
            "cum20d_ret_10": None,
            "cum20d_ret_25": None,
            "cum20d_ret_50": None,
            "cum20d_ret_75": None,
            "cum20d_ret_90": None,
            "price_20d_10": None,
            "price_20d_25": None,
            "price_20d_50": None,
            "price_20d_75": None,
            "price_20d_90": None,
            "volatility_spread_20d": None,
            "skew_20d": None,
            "horizon_unit": horizon_unit,
            "horizons": summary_by_horizon,
        }

    return cone, summary


def _normalize_ts_for_compare(ts: Any, naive_tz: Optional[str] = None) -> pd.Timestamp:
    """Normalizes any timestamp/datetime to a timezone-naive UTC timestamp for comparison.

    When ``naive_tz`` is provided (e.g. ``"America/New_York"``), timezone-naive inputs
    are localized to ``naive_tz`` before converting to UTC.
    """
    t = pd.to_datetime(ts)
    if t.tzinfo is not None:
        return t.tz_convert("UTC").tz_localize(None)
    if naive_tz:
        try:
            localized = t.tz_localize(naive_tz, ambiguous=True, nonexistent="shift_forward")
            return localized.tz_convert("UTC").tz_localize(None)
        except Exception:
            pass
    return t


def _project_future_hourly_timestamps(last_ts: pd.Timestamp, count: int) -> List[pd.Timestamp]:
    """Projects `count` future hourly timestamps respecting US regular trading hours (Mon-Fri).

    When `last_ts` is timezone-aware, stepping is performed in `America/New_York` and converted
    back to `last_ts.tz` on output. When timezone-naive, stepping is performed in naive local
    market time. Preserves top-of-hour (:00 -> 10:00-16:00) vs half-hour (:30 -> 09:30-15:30).
    """
    if count <= 0:
        return []

    orig_tz = last_ts.tz
    if orig_tz is not None:
        cur = last_ts.tz_convert("America/New_York")
    else:
        cur = last_ts

    if cur.minute == 0:
        session_start = datetime.time(10, 0)
        session_end = datetime.time(16, 0)
    else:
        session_start = datetime.time(9, 30)
        session_end = datetime.time(15, 30)

    out: List[pd.Timestamp] = []
    for _ in range(count):
        cur = cur + pd.Timedelta(hours=1)
        if cur.weekday() >= 5 or cur.time() > session_end:
            next_day = cur.normalize() + pd.Timedelta(days=1)
            while next_day.weekday() >= 5:
                next_day = next_day + pd.Timedelta(days=1)
            cur = pd.Timestamp(
                year=next_day.year,
                month=next_day.month,
                day=next_day.day,
                hour=session_start.hour,
                minute=session_start.minute,
                tz=cur.tz,
            )
        elif cur.time() < session_start:
            cur = pd.Timestamp(
                year=cur.year,
                month=cur.month,
                day=cur.day,
                hour=session_start.hour,
                minute=session_start.minute,
                tz=cur.tz,
            )
        out.append(cur.tz_convert(orig_tz) if orig_tz is not None else cur)
    return out


def _resolve_effective_anchor_close(
    df: pd.DataFrame,
    close_col: str,
    anchor_idx: int,
    stored_anchor_close: float,
) -> float:
    """Returns the split-adjusted anchor close from df[close_col] at anchor_idx if finite and > 0,
    otherwise falls back to stored_anchor_close.
    """
    df_anchor_close = _finite_float_or(df[close_col].iloc[anchor_idx], 0.0)
    return df_anchor_close if df_anchor_close > 0 else stored_anchor_close


def enrich_prediction_with_realized(
    pred: Dict[str, Any],
    df: pd.DataFrame,
    context_before: int = 35,
    context_after_extra: int = 10,
    lightweight: bool = False,
) -> Dict[str, Any]:
    """Enriches a stored prediction with interpolated cone points and realized price performance.

    Supports:
    - Daily ('d') and hourly ('h') prediction horizons.
    - T+0 milestone interpolation fix (avoids duplicate step 0 when 0 is in milestones).
    - Lightweight mode (computes milestone outcomes and realized summary, leaving context_bars empty).
    """
    enriched = dict(pred)
    cone = dict(pred.get("cone", {}))
    milestone_list = cone.get("milestones", [])
    horizon_unit = str(pred.get("horizon_unit") or cone.get("horizon_unit") or "d")
    anchor_date_str = to_yyyy_mm_dd(pred.get("anchor_date"))
    anchor_timestamp_raw = pred.get("anchor_timestamp") or cone.get("anchor_timestamp")
    anchor_timestamp = to_iso_timestamp(anchor_timestamp_raw) if anchor_timestamp_raw else None
    raw_anchor_close = pred.get("anchor_close", cone.get("anchor_close", 0.0))
    anchor_close = float(raw_anchor_close) if raw_anchor_close is not None else 0.0

    if df is None or df.empty or not milestone_list:
        enriched["realized"] = {"has_data": False, "elapsed_trading_days": 0}
        return enriched

    close_col = "Close" if "Close" in df.columns else df.columns[0]
    df = df.dropna(subset=[close_col])
    if df.empty:
        enriched["realized"] = {"has_data": False, "elapsed_trading_days": 0}
        return enriched
    close_num = pd.to_numeric(df[close_col], errors="coerce")
    finite_close_mask = np.isfinite(close_num.to_numpy(dtype=np.float64, na_value=np.nan))
    if not bool(finite_close_mask.any()):
        enriched["realized"] = {"has_data": False, "elapsed_trading_days": 0}
        return enriched

    total_bars = len(df)
    date_strs = [to_yyyy_mm_dd(ts) for ts in df.index]
    ts_strs = [to_iso_timestamp(ts) for ts in df.index]
    include_ts = (horizon_unit == "h")
    open_col = "Open" if "Open" in df.columns else close_col
    high_col = "High" if "High" in df.columns else close_col
    low_col = "Low" if "Low" in df.columns else close_col

    # Locate anchor index
    anchor_idx: Optional[int] = None
    if horizon_unit == "h" and anchor_timestamp:
        anchor_raw_ts = pd.to_datetime(anchor_timestamp)
        df_has_tz = getattr(df.index, "tz", None) is not None
        anchor_has_tz = anchor_raw_ts.tzinfo is not None
        naive_tz = "America/New_York" if (anchor_has_tz != df_has_tz) else None
        anchor_comp = _normalize_ts_for_compare(anchor_raw_ts, naive_tz=naive_tz)
        df_comps = [_normalize_ts_for_compare(ts, naive_tz=naive_tz) for ts in df.index]
        for idx, t_comp in enumerate(df_comps):
            if t_comp == anchor_comp:
                anchor_idx = idx
                break
            if t_comp < anchor_comp:
                anchor_idx = idx
            else:
                break
    else:
        for idx, d_str in enumerate(date_strs):
            if d_str == anchor_date_str:
                anchor_idx = idx
                break
            if d_str < anchor_date_str:
                anchor_idx = idx
            else:
                break

    if anchor_idx is None:
        enriched["realized"] = {"has_data": False, "elapsed_trading_days": 0}
        return enriched

    effective_anchor_close = _resolve_effective_anchor_close(df, close_col, anchor_idx, anchor_close)

    elapsed_steps = max(0, (total_bars - 1) - anchor_idx)
    milestone_steps = [int(m.get("step", m.get("horizon_days", 0))) for m in milestone_list]
    max_horizon = max(milestone_steps) if milestone_steps else 0

    # Project future steps beyond df
    last_df_idx_val = df.index[-1]
    last_df_date = pd.to_datetime(to_yyyy_mm_dd(last_df_idx_val))
    needed_future_steps = max(0, (anchor_idx + max_horizon) - (total_bars - 1))

    future_bdates: List[str] = []
    if horizon_unit == "d" and needed_future_steps > 0:
        bdr = pd.bdate_range(start=last_df_date + pd.Timedelta(days=1), periods=needed_future_steps + 5)
        future_bdates = [to_yyyy_mm_dd(d) for d in bdr]

    future_hourly_ts: List[pd.Timestamp] = []
    if horizon_unit == "h" and needed_future_steps > 0:
        future_hourly_ts = _project_future_hourly_timestamps(pd.to_datetime(last_df_idx_val), needed_future_steps)

    def get_trading_point_for_step(step: int) -> tuple[str, str, bool, Optional[int]]:
        target_idx = anchor_idx + step
        if target_idx < total_bars:
            return date_strs[target_idx], ts_strs[target_idx], True, target_idx
        future_offset = target_idx - total_bars
        if horizon_unit == "h":
            if future_offset < len(future_hourly_ts):
                future_ts = future_hourly_ts[future_offset]
            else:
                last_ts = pd.to_datetime(last_df_idx_val)
                projected = _project_future_hourly_timestamps(last_ts, future_offset + 1)
                future_ts = projected[-1]
            return to_yyyy_mm_dd(future_ts), to_iso_timestamp(future_ts), False, None
        else:
            if future_offset < len(future_bdates):
                d = future_bdates[future_offset]
                return d, to_iso_timestamp(d), False, None
            fallback_d = last_df_date + pd.Timedelta(days=int((future_offset + 1) * 1.45))
            d_fallback = to_yyyy_mm_dd(fallback_d)
            return d_fallback, to_iso_timestamp(d_fallback), False, None

    # Build keyframes for interpolation
    # CRITICAL FIX for T+0 milestone: if 0 is already in milestone steps, do not prepend 0
    q_keys = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]
    has_zero_milestone = (0 in milestone_steps)

    if has_zero_milestone:
        keyframes_steps = list(milestone_steps)
        keyframes_rets: Dict[str, List[float]] = {k: [] for k in q_keys}
    else:
        keyframes_steps = [0] + list(milestone_steps)
        keyframes_rets = {k: [0.0] for k in q_keys}

    for m in milestone_list:
        rets_m = m.get("returns", {})
        if not isinstance(rets_m, dict):
            rets_m = {}

        q50_val = rets_m.get("q50")
        fallback_val = 0.0
        if q50_val is not None:
            try:
                f_q50 = float(q50_val)
                if math.isfinite(f_q50):
                    fallback_val = f_q50
            except (ValueError, TypeError):
                fallback_val = 0.0

        for k in q_keys:
            val = rets_m.get(k)
            ret_f = fallback_val
            if val is not None:
                try:
                    f_val = float(val)
                    if math.isfinite(f_val):
                        ret_f = f_val
                except (ValueError, TypeError):
                    ret_f = fallback_val
            keyframes_rets[k].append(ret_f)

    # Interpolate cone steps 0..max_horizon
    milestone_step_set = set(milestone_steps)
    daily_cone: List[Dict[str, Any]] = []

    for step in range(0, max_horizon + 1):
        d_str, ts_str, is_realized, df_idx = get_trading_point_for_step(step)
        step_rets: Dict[str, float] = {}
        step_prices: Dict[str, float] = {}
        for k in q_keys:
            interp_r = float(np.interp(step, keyframes_steps, keyframes_rets[k]))
            step_rets[k] = round(interp_r, 6)
            step_prices[k] = _safe_exp_price(effective_anchor_close, interp_r)

        actual_close = None
        actual_high = None
        actual_low = None
        actual_open = None
        actual_log_ret = None
        if is_realized and df_idx is not None:
            c_raw = df[close_col].iloc[df_idx]
            c_val_f: Optional[float] = None
            if pd.notna(c_raw):
                try:
                    f_c = float(c_raw)
                    if math.isfinite(f_c):
                        c_val_f = f_c
                except (ValueError, TypeError):
                    c_val_f = None

            if c_val_f is not None:
                actual_close = round(c_val_f, 4)

                o_val = _finite_float_or(df[open_col].iloc[df_idx], actual_close)
                actual_open = round(o_val, 4)

                h_val = _finite_float_or(df[high_col].iloc[df_idx], max(o_val, actual_close))
                actual_high = round(h_val, 4)

                l_val = _finite_float_or(df[low_col].iloc[df_idx], min(o_val, actual_close))
                actual_low = round(l_val, 4)

                if effective_anchor_close > 0 and actual_close > 0:
                    actual_log_ret = round(float(np.log(actual_close / effective_anchor_close)), 6)

        cone_pt: Dict[str, Any] = {
            "step": step,
            "date": d_str,
            "is_milestone": step in milestone_step_set,
            "is_realized": is_realized,
            "prices": step_prices,
            "returns": step_rets,
            "actual_close": actual_close,
            "actual_open": actual_open,
            "actual_high": actual_high,
            "actual_low": actual_low,
            "actual_return": actual_log_ret,
        }
        if include_ts:
            cone_pt["timestamp"] = ts_str
        daily_cone.append(cone_pt)

    # Evaluate milestone outcomes
    milestone_outcomes: List[Dict[str, Any]] = []
    for m in milestone_list:
        step_val = int(m.get("step", m.get("horizon_days", 0)))
        d_str, ts_str, is_realized, df_idx = get_trading_point_for_step(step_val)
        p_map = m.get("prices") or {}
        r_map = m.get("returns") or {}
        outcome: Dict[str, Any] = {
            **m,
            "target_date": d_str,
            "target_timestamp": ts_str if include_ts else None,
            "is_realized": is_realized,
            "actual_close": None,
            "actual_return": None,
            "error_pct": None,
            "in_50_band": None,
            "in_80_band": None,
            "in_90_band": None,
            "direction_correct": None,
        }
        if is_realized and df_idx is not None:
            c_raw = df[close_col].iloc[df_idx]
            act_c: Optional[float] = None
            if pd.notna(c_raw):
                try:
                    f_c = float(c_raw)
                    if math.isfinite(f_c):
                        act_c = f_c
                except (ValueError, TypeError):
                    act_c = None

            act_r: Optional[float] = None
            if act_c is not None and effective_anchor_close > 0 and act_c > 0:
                act_r = float(np.log(act_c / effective_anchor_close))

            scale = (effective_anchor_close / anchor_close) if (anchor_close > 0 and effective_anchor_close > 0) else 1.0

            def _adj_pred_price(q_key: str) -> Optional[float]:
                r_val = _finite_float_or(r_map.get(q_key), float("nan"))
                if math.isfinite(r_val) and effective_anchor_close > 0:
                    return _safe_exp_price(effective_anchor_close, r_val)
                p_val = _finite_float_or(p_map.get(q_key), float("nan"))
                if math.isfinite(p_val):
                    return round(p_val * scale, 4)
                return None

            adj_c50 = _adj_pred_price("q50")
            pred_c50 = adj_c50 if adj_c50 is not None else float(effective_anchor_close)
            r_q50 = r_map.get("q50")
            pred_r50 = _finite_float_or(r_q50, 0.0)

            error_pct = None
            if act_c is not None and effective_anchor_close > 0:
                error_pct = round((act_c - pred_c50) / effective_anchor_close, 6)

            direction_correct = None
            if act_r is not None and pred_r50 is not None:
                direction_correct = bool((act_r >= 0 and pred_r50 >= 0) or (act_r < 0 and pred_r50 < 0))

            outcome.update(
                {
                    "actual_close": round(act_c, 4) if act_c is not None else None,
                    "actual_return": round(act_r, 6) if act_r is not None else None,
                    "error_pct": error_pct,
                    "in_50_band": _check_in_band(_adj_pred_price("q25"), act_c, _adj_pred_price("q75")),
                    "in_80_band": _check_in_band(_adj_pred_price("q10"), act_c, _adj_pred_price("q90")),
                    "in_90_band": _check_in_band(_adj_pred_price("q05"), act_c, _adj_pred_price("q95")),
                    "direction_correct": direction_correct,
                }
            )
        milestone_outcomes.append(outcome)

    # Context bars around the prediction anchor date
    context_bars: List[Dict[str, Any]] = []
    if not lightweight:
        start_ctx = max(0, anchor_idx - context_before)
        end_ctx = min(total_bars, anchor_idx + max_horizon + context_after_extra + 1)
        for i in range(start_ctx, end_ctx):
            c_raw = df[close_col].iloc[i]
            c_val_f: Optional[float] = None
            if pd.notna(c_raw):
                try:
                    f_c = float(c_raw)
                    if math.isfinite(f_c):
                        c_val_f = f_c
                except (ValueError, TypeError):
                    c_val_f = None
            if c_val_f is None:
                continue

            o_val = _finite_float_or(df[open_col].iloc[i], c_val_f)
            h_val = _finite_float_or(df[high_col].iloc[i], max(o_val, c_val_f))
            l_val = _finite_float_or(df[low_col].iloc[i], min(o_val, c_val_f))

            ctx_bar: Dict[str, Any] = {
                "date": date_strs[i],
                "open": round(o_val, 4),
                "high": round(h_val, 4),
                "low": round(l_val, 4),
                "close": round(c_val_f, 4),
                "rel_step": int(i - anchor_idx),
            }
            if include_ts:
                ctx_bar["timestamp"] = ts_strs[i]
            context_bars.append(ctx_bar)

    finite_closes = df[close_col].to_numpy(dtype=float)
    finite_closes = finite_closes[np.isfinite(finite_closes)]
    c_last = float(finite_closes[-1]) if len(finite_closes) > 0 else float(effective_anchor_close)
    latest_close = _finite_float_or(c_last, float(effective_anchor_close))
    latest_ret = float(np.log(latest_close / effective_anchor_close)) if effective_anchor_close > 0 and latest_close > 0 else 0.0

    cone["effective_anchor_close"] = round(effective_anchor_close, 4)
    cone["milestones"] = milestone_outcomes
    cone["daily_cone"] = daily_cone
    enriched["cone"] = cone
    enriched["context_bars"] = context_bars
    enriched["realized"] = {
        "has_data": elapsed_steps > 0,
        "elapsed_trading_days": int(elapsed_steps),
        "max_horizon_days": int(max_horizon),
        "latest_date": date_strs[-1],
        "latest_timestamp": ts_strs[-1],
        "latest_close": round(latest_close, 4),
        "latest_return_since_anchor": round(latest_ret, 6),
    }
    return enriched
