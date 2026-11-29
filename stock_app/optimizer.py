"""Purged Walk-Forward Automated Ensemble Weight Optimizer for Stock_app.

Provides:
- Vectorized piecewise-linear CDF estimation of P(Return > 0)
- Zero-lookahead mid-session re-basing for mixing 1d and live 1h/dual models
- Multi-horizon superset quantile blending with anchor increments
- Compounding portfolio NAV curve, drawdown, Sharpe, and Sortino calculation
- Fast Simplex Optimizer (< 150ms) with Purged K-Fold Walk-Forward Cross-Validation
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from stock_app.config import ML_STOCK_DIR

if str(ML_STOCK_DIR) not in sys.path:
    sys.path.insert(0, str(ML_STOCK_DIR))

try:
    from src.losses import compute_backtest_metrics, compute_quantile_metrics
except Exception:
    compute_backtest_metrics = None  # type: ignore
    compute_quantile_metrics = None  # type: ignore

logger = logging.getLogger(__name__)


# =====================================================================
# 1. Vectorized Piecewise-Linear CDF Estimation of P(Return > 0)
# =====================================================================


def interpolate_win_probability(
    quantiles: List[float],
    ret_quantiles: np.ndarray,
) -> np.ndarray:
    """Vectorized piecewise-linear CDF estimation of P(Return > 0) in [0.01, 0.99].

    Given sorted quantiles (e.g. [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]) and
    predicted return quantiles of shape [..., Q]:
      - If all quantiles > 0, extrapolates tail smoothly up to 0.99
      - If all quantiles < 0, extrapolates tail smoothly down to 0.01
      - Exact 0.50 when q50 == 0.0
      - Piecewise-linear interpolation for 0 in between quantile bounds

    Parameters:
        quantiles: Sorted list of probability levels in (0, 1).
        ret_quantiles: Array of shape [..., Q] containing return predictions.

    Returns:
        Array of shape [...] containing estimated P(Return > 0) in [0.01, 0.99].
    """
    q_arr = np.asarray(quantiles, dtype=np.float64)
    if len(q_arr) < 2:
        raise ValueError("At least 2 quantiles are required to estimate CDF.")

    r_orig = np.asarray(ret_quantiles, dtype=np.float64)
    orig_shape = r_orig.shape[:-1]
    Q = r_orig.shape[-1]
    if Q != len(q_arr):
        raise ValueError(
            f"Last dimension of ret_quantiles ({Q}) must match len(quantiles) ({len(q_arr)})"
        )

    # Flatten leading dimensions to 2D [N, Q]
    r = r_orig.reshape(-1, Q)
    N = r.shape[0]

    # Find index of median (0.50) quantile
    if 0.50 in quantiles:
        med_idx = quantiles.index(0.50)
    else:
        med_idx = Q // 2

    # Output F(0) = P(Return <= 0)
    f_zero = np.zeros(N, dtype=np.float64)

    # Number of quantiles <= 0 for each row
    count_le_zero = np.sum(r <= 0.0, axis=-1)

    # Case 1: All quantiles > 0 (count_le_zero == 0) -> Return is almost certainly > 0
    # F(0) is below q_arr[0]. Extrapolate left tail smoothly.
    mask_all_pos = count_le_zero == 0
    if np.any(mask_all_pos):
        r_pos = r[mask_all_pos]
        r0 = r_pos[:, 0]
        r1 = r_pos[:, 1]
        denom = np.maximum(r1 - r0, 1e-6)
        slope = (q_arr[1] - q_arr[0]) / denom
        # Linear extrapolation towards 0
        extrap = q_arr[0] - slope * r0
        f_zero[mask_all_pos] = np.clip(extrap, 0.01, q_arr[0])

    # Case 2: All quantiles < 0 (count_le_zero == Q) -> Return is almost certainly < 0
    # F(0) is above q_arr[-1]. Extrapolate right tail smoothly.
    mask_all_neg = count_le_zero == Q
    if np.any(mask_all_neg):
        r_neg = r[mask_all_neg]
        r_last = r_neg[:, -1]
        r_prev = r_neg[:, -2]
        denom = np.maximum(r_last - r_prev, 1e-6)
        slope = (q_arr[-1] - q_arr[-2]) / denom
        extrap = q_arr[-1] + slope * (0.0 - r_last)
        # Handle exact match where r_last == 0.0
        exact_zero_last = np.isclose(r_last, 0.0, atol=1e-12)
        extrap[exact_zero_last] = q_arr[-1]
        f_zero[mask_all_neg] = np.clip(extrap, q_arr[-1], 0.99)

    # Case 3: 0 lies within [r[0], r[-1]] (0 < count_le_zero < Q)
    mask_mid = (count_le_zero > 0) & (count_le_zero < Q)
    if np.any(mask_mid):
        mid_indices = np.where(mask_mid)[0]
        r_mid = r[mask_mid]
        c_mid = count_le_zero[mask_mid]

        idx_k = c_mid - 1
        idx_k1 = c_mid
        row_idx = np.arange(len(mid_indices))

        rk = r_mid[row_idx, idx_k]
        rk1 = r_mid[row_idx, idx_k1]
        qk = q_arr[idx_k]
        qk1 = q_arr[idx_k1]

        denom = rk1 - rk
        flat_mask = np.isclose(denom, 0.0, atol=1e-12)

        t = np.zeros_like(rk)
        safe_denom = np.where(flat_mask, 1.0, denom)
        t = np.where(flat_mask, 0.5, (0.0 - rk) / safe_denom)
        t = np.clip(t, 0.0, 1.0)

        interp_f = qk + t * (qk1 - qk)

        # Exact check for median == 0
        med_val = r_mid[:, med_idx]
        is_exact_med = np.isclose(med_val, 0.0, atol=1e-12)
        interp_f[is_exact_med] = q_arr[med_idx]

        f_zero[mask_mid] = interp_f

    # Overall exact check when median is zero
    med_all = r[:, med_idx]
    is_exact_med_all = np.isclose(med_all, 0.0, atol=1e-12)
    f_zero[is_exact_med_all] = 0.50

    p_win = 1.0 - f_zero
    p_win = np.clip(p_win, 0.01, 0.99)

    return p_win.reshape(orig_shape)


# =====================================================================
# 2. Zero-Lookahead Daily-to-Intraday Anchor Re-Basing
# =====================================================================


def realign_daily_to_intraday_anchor(
    daily_preds: np.ndarray,
    daily_milestones: List[int],
    prior_daily_close: float,
    live_hourly_close: float,
    target_eod_milestones: List[int],
) -> np.ndarray:
    """Zero-lookahead mid-session re-basing for mixing 1d models with live 1h/dual models.

    A 1d model is anchored at prior completed close C_{t-1}. A live 1h/dual model is
    anchored at live price P_tau.
    delta_intraday = log(live_hourly_close / prior_daily_close).

    For each target EOD milestone m in target_eod_milestones (e.g. [0, 1, 2, 3, 5]),
    target session m corresponds to m + 1 daily steps from C_{t-1}:
      - m = 0 (today's close) -> step 1
      - m = 1 (tomorrow's close) -> step 2
      - m = 2 -> step 3, etc.

    Interpolates each quantile column q along [0] + daily_milestones with
    [0.0] + list(daily_preds[:, q]) (and linear tail slope if m + 1 > max(daily_milestones)),
    subtracts delta_intraday, and enforces np.sort(..., axis=-1).

    Parameters:
        daily_preds: Shape [H_daily, Q] array of cumulative log returns from C_{t-1}.
        daily_milestones: Milestones corresponding to rows of daily_preds (e.g. [1, 2, 3, 5]).
        prior_daily_close: C_{t-1} float > 0.
        live_hourly_close: P_tau float > 0.
        target_eod_milestones: Target EOD horizons (e.g. [0, 1, 2, 3, 5]).

    Returns:
        Shape [len(target_eod_milestones), Q] array anchored at live_hourly_close.
    """
    if prior_daily_close <= 0.0 or live_hourly_close <= 0.0:
        raise ValueError("Prices must be strictly positive for log-return re-basing.")

    delta_intraday = math.log(live_hourly_close / prior_daily_close)
    d_preds = np.asarray(daily_preds, dtype=np.float64)
    H_d, Q = d_preds.shape

    if len(daily_milestones) != H_d:
        raise ValueError(
            f"daily_milestones length ({len(daily_milestones)}) does not match rows of daily_preds ({H_d})"
        )

    steps_x = np.array([0.0] + [float(m) for m in daily_milestones], dtype=np.float64)
    target_steps = [float(m + 1) for m in target_eod_milestones]

    out_preds = np.zeros((len(target_eod_milestones), Q), dtype=np.float64)

    for q in range(Q):
        y_vals = np.array([0.0] + list(d_preds[:, q]), dtype=np.float64)
        for i, s in enumerate(target_steps):
            if s <= steps_x[-1]:
                val = float(np.interp(s, steps_x, y_vals))
            else:
                # Extrapolate linear tail slope from last segment
                denom = max(1e-8, steps_x[-1] - steps_x[-2])
                slope = (y_vals[-1] - y_vals[-2]) / denom
                val = y_vals[-1] + slope * (s - steps_x[-1])
            out_preds[i, q] = val - delta_intraday

    # Enforce non-crossing quantile monotonicity
    out_preds = np.sort(out_preds, axis=-1)
    return out_preds.astype(daily_preds.dtype if daily_preds.dtype != object else np.float32)


def realign_daily_batch_to_intraday(
    daily_preds_batch: np.ndarray,
    daily_milestones: List[int],
    prior_closes: np.ndarray,
    live_closes: np.ndarray,
    target_eod_milestones: List[int],
) -> np.ndarray:
    """Vectorized batch version of realign_daily_to_intraday_anchor.

    Parameters:
        daily_preds_batch: Shape [N, H_daily, Q] array of cumulative log returns.
        daily_milestones: Milestones corresponding to rows of daily_preds_batch.
        prior_closes: Shape [N] array of prior completed closes C_{t-1}.
        live_closes: Shape [N] array of live closes P_tau.
        target_eod_milestones: Target EOD horizons (e.g. [0, 1, 2, 3, 5]).

    Returns:
        Shape [N, len(target_eod_milestones), Q] array anchored at live_closes.
    """
    p_c = np.asarray(prior_closes, dtype=np.float64)
    l_c = np.asarray(live_closes, dtype=np.float64)
    delta_intraday = np.log(l_c / p_c).reshape(-1, 1, 1)  # [N, 1, 1]

    d_preds = np.asarray(daily_preds_batch, dtype=np.float64)
    N, H_d, Q = d_preds.shape

    steps_x = np.array([0.0] + [float(m) for m in daily_milestones], dtype=np.float64)
    target_steps = np.array([float(m + 1) for m in target_eod_milestones], dtype=np.float64)

    # Pad 0.0 at step 0: [N, H_d + 1, Q]
    zeros_pad = np.zeros((N, 1, Q), dtype=np.float64)
    y_padded = np.concatenate([zeros_pad, d_preds], axis=1)

    out_layers: List[np.ndarray] = []
    for s in target_steps:
        if s <= steps_x[-1]:
            # Locate bracket
            idx = int(np.searchsorted(steps_x, s, side="right") - 1)
            idx = min(idx, len(steps_x) - 2)
            x0 = steps_x[idx]
            x1 = steps_x[idx + 1]
            frac = (s - x0) / max(1e-8, x1 - x0)
            interp_val = (1.0 - frac) * y_padded[:, idx, :] + frac * y_padded[:, idx + 1, :]
        else:
            # Extrapolate beyond max milestone
            x0 = steps_x[-2]
            x1 = steps_x[-1]
            slope = (y_padded[:, -1, :] - y_padded[:, -2, :]) / max(1e-8, x1 - x0)
            interp_val = y_padded[:, -1, :] + slope * (s - x1)
        out_layers.append(interp_val)

    stacked = np.stack(out_layers, axis=1)  # [N, len(target_eod_milestones), Q]
    rebased = stacked - delta_intraday
    rebased = np.sort(rebased, axis=-1)
    return rebased.astype(daily_preds_batch.dtype if daily_preds_batch.dtype != object else np.float32)


# =====================================================================
# 3. Superset Multi-Horizon Quantile Blending
# =====================================================================


def _interp_member_to_milestone(
    pred: np.ndarray,
    ms: List[int],
    m: int,
) -> np.ndarray:
    """Extracts or log-linearly interpolates member prediction at milestone m.

    Works for pred of shape [H, Q] or [N, H, Q].
    """
    if m in ms:
        idx = ms.index(m)
        return pred[..., idx, :]

    if m <= 0 or m < ms[0] or m > ms[-1]:
        raise ValueError(f"Milestone {m} cannot be interpolated within bounds {ms}")

    # Log-linear interpolation between adjacent milestones
    pos = int(np.searchsorted(ms, m, side="right") - 1)
    pos = min(pos, len(ms) - 2)
    m_a = ms[pos]
    m_b = ms[pos + 1]

    log_a = math.log(max(1e-3, m_a))
    log_b = math.log(max(1e-3, m_b))
    log_m = math.log(max(1e-3, m))
    alpha = (log_m - log_a) / max(1e-8, log_b - log_a)

    val_a = pred[..., pos, :]
    val_b = pred[..., pos + 1, :]
    return (1.0 - alpha) * val_a + alpha * val_b


def blend_aligned_quantiles(
    member_preds: List[np.ndarray],
    weights: List[float],
    member_milestones: Optional[List[List[int]]] = None,
    target_milestones: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Blends quantile predictions across ensemble members and returns (blended, median_std).

    Supports BOTH 2D single-stock [H_i, Q] and 3D batch [N, H_i, Q] arrays!
    Handles identical horizons as well as differing milestone horizons (e.g.
    [0, 1, 2, 3, 5] + [1, 2, 3, 5] + [1, 2, 5, 20]).

    Parameters:
        member_preds: List of arrays [H_i, Q] or [N, H_i, Q].
        weights: Blend weights (non-negative, will be normalized).
        member_milestones: Optional list of milestone lists per member.
        target_milestones: Optional explicit target milestones output.

    Returns:
        Tuple of (blended, median_std):
          - blended: Shape [H, Q] or [N, H, Q]
          - median_std: Shape [H] or [N, H] (weighted std of median forecast)
    """
    M = len(member_preds)
    if M == 0:
        raise ValueError("member_preds cannot be empty.")
    if len(weights) != M:
        raise ValueError(f"Expected {M} weights, got {len(weights)}")

    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr = np.maximum(0.0, w_arr)
    w_sum = float(np.sum(w_arr))
    if w_sum <= 1e-12:
        w_arr = np.ones(M, dtype=np.float64) / float(M)
    else:
        w_arr = w_arr / w_sum

    Q = member_preds[0].shape[-1]
    med_idx = Q // 2

    # Fast path check: member_milestones all equal or omitted
    same_milestones = True
    H0 = member_preds[0].shape[-2]
    for p in member_preds[1:]:
        if p.shape[-2] != H0 or p.shape[-1] != Q:
            same_milestones = False
            break

    if member_milestones is not None and len(member_milestones) == M:
        first_ms = member_milestones[0]
        for ms in member_milestones[1:]:
            if ms != first_ms:
                same_milestones = False
                break
        if same_milestones and target_milestones is not None and target_milestones != first_ms:
            same_milestones = False

    if same_milestones and (target_milestones is None or len(target_milestones) == H0):
        blended = np.zeros_like(member_preds[0], dtype=np.float64)
        for w, p in zip(w_arr, member_preds):
            blended += w * p.astype(np.float64)
        blended = np.sort(blended, axis=-1)

        # Weighted std of median predictions across members
        # Shape of p[..., med_idx]: [H] or [N, H]
        med_mean = np.zeros_like(member_preds[0][..., med_idx], dtype=np.float64)
        for w, p in zip(w_arr, member_preds):
            med_mean += w * p[..., med_idx].astype(np.float64)

        med_var = np.zeros_like(med_mean)
        for w, p in zip(w_arr, member_preds):
            diff = p[..., med_idx].astype(np.float64) - med_mean
            med_var += w * (diff ** 2)
        med_std = np.sqrt(np.maximum(0.0, med_var))

        return blended.astype(np.float32), med_std.astype(np.float32)

    # Superset milestone blending path
    if member_milestones is None:
        if target_milestones is not None and len(target_milestones) == H0:
            member_milestones = [list(target_milestones) for _ in range(M)]
        else:
            member_milestones = [list(range(1, H0 + 1)) for _ in range(M)]

    if target_milestones is not None:
        out_ms = list(target_milestones)
    else:
        all_ms = set()
        for ms in member_milestones:
            all_ms.update(ms)
        out_ms = sorted(all_ms)

    # Sort out_ms to ensure chronological order for anchor increments
    out_ms_sorted = sorted(out_ms)
    H_out = len(out_ms_sorted)

    lead_shape = member_preds[0].shape[:-2]
    # Allocate blended array: [..., H_out, Q]
    blended_ms: Dict[int, np.ndarray] = {}
    med_std_ms: Dict[int, np.ndarray] = {}

    for m in out_ms_sorted:
        # Check which members cover m
        active_indices: List[int] = []
        for i, ms in enumerate(member_milestones):
            if m == 0:
                if 0 in ms:
                    active_indices.append(i)
            elif ms[0] <= m <= ms[-1]:
                active_indices.append(i)

        if active_indices:
            # Milestone covered by at least one member within its interval
            w_sub = w_arr[active_indices]
            s_w = float(np.sum(w_sub))
            w_sub = w_sub / (s_w if s_w > 1e-12 else 1.0)

            layer_preds = [
                _interp_member_to_milestone(member_preds[i], member_milestones[i], m)
                for i in active_indices
            ]
            blended_layer = np.zeros_like(layer_preds[0], dtype=np.float64)
            for w, lp in zip(w_sub, layer_preds):
                blended_layer += w * lp.astype(np.float64)
            blended_layer = np.sort(blended_layer, axis=-1)
            blended_ms[m] = blended_layer

            # Weighted std of median across active members
            med_mean = np.zeros_like(layer_preds[0][..., med_idx], dtype=np.float64)
            for w, lp in zip(w_sub, layer_preds):
                med_mean += w * lp[..., med_idx].astype(np.float64)
            med_var = np.zeros_like(med_mean)
            for w, lp in zip(w_sub, layer_preds):
                diff = lp[..., med_idx].astype(np.float64) - med_mean
                med_var += w * (diff ** 2)
            med_std_ms[m] = np.sqrt(np.maximum(0.0, med_var))

        else:
            # Tail milestone m above shorter members' max(ms_i) (e.g. 20d when blending m12520 with m1235)
            # Find covering members that reach m
            covering_indices = [
                i for i, ms in enumerate(member_milestones) if m in ms or ms[-1] >= m
            ]
            if not covering_indices:
                # Fallback to members with highest max milestone
                max_reach = max(ms[-1] for ms in member_milestones)
                covering_indices = [
                    i for i, ms in enumerate(member_milestones) if ms[-1] == max_reach
                ]

            # Anchor milestone: largest milestone < m already blended
            prior_blended = [p_m for p_m in out_ms_sorted if p_m < m and p_m in blended_ms]
            if prior_blended:
                m_anchor = max(prior_blended)
                r_anchor_blended = blended_ms[m_anchor]
            else:
                m_anchor = None
                r_anchor_blended = 0.0

            w_cov = w_arr[covering_indices]
            s_w = float(np.sum(w_cov))
            w_cov = w_cov / (s_w if s_w > 1e-12 else 1.0)

            anchored_preds: List[np.ndarray] = []
            for i in covering_indices:
                ms_i = member_milestones[i]
                # Member's prediction at m
                if m in ms_i:
                    r_m = member_preds[i][..., ms_i.index(m), :]
                else:
                    r_m = _interp_member_to_milestone(member_preds[i], ms_i, min(m, ms_i[-1]))

                if m_anchor is not None:
                    # Member's prediction at m_anchor
                    if m_anchor in ms_i:
                        r_anc_i = member_preds[i][..., ms_i.index(m_anchor), :]
                    elif ms_i[0] <= m_anchor <= ms_i[-1]:
                        r_anc_i = _interp_member_to_milestone(member_preds[i], ms_i, m_anchor)
                    else:
                        r_anc_i = member_preds[i][..., 0, :]
                    forward_inc = r_m - r_anc_i
                    anchored_i = r_anchor_blended + forward_inc
                else:
                    anchored_i = r_m
                anchored_preds.append(anchored_i)

            blended_layer = np.zeros_like(anchored_preds[0], dtype=np.float64)
            for w, ap in zip(w_cov, anchored_preds):
                blended_layer += w * ap.astype(np.float64)
            blended_layer = np.sort(blended_layer, axis=-1)
            blended_ms[m] = blended_layer

            # Med std across covering members
            med_mean = np.zeros_like(anchored_preds[0][..., med_idx], dtype=np.float64)
            for w, ap in zip(w_cov, anchored_preds):
                med_mean += w * ap[..., med_idx].astype(np.float64)
            med_var = np.zeros_like(med_mean)
            for w, ap in zip(w_cov, anchored_preds):
                diff = ap[..., med_idx].astype(np.float64) - med_mean
                med_var += w * (diff ** 2)
            med_std_ms[m] = np.sqrt(np.maximum(0.0, med_var))

    # Reconstruct in requested target_milestones order
    out_layers = [blended_ms[m] for m in out_ms]
    out_std_layers = [med_std_ms[m] for m in out_ms]

    blended_all = np.stack(out_layers, axis=-2)
    med_std_all = np.stack(out_std_layers, axis=-1)

    return blended_all.astype(np.float32), med_std_all.astype(np.float32)


# =====================================================================
# 4. Compounding Portfolio Curve & Risk Metrics
# =====================================================================


def compute_portfolio_curve_and_risk(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    dates: np.ndarray,
    quantiles: List[float],
    milestones: List[int],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Simulates staggered 1/max(1, m) daily tranches across sorted unique dates.

    Matches ML_stock/src/losses.py:compute_backtest_metrics long-only (y_med > 0) Top-K rule,
    generating cumulative equity curves starting at 1.0, and computing Sharpe, Sortino,
    and Max Drawdown.

    Parameters:
        y_pred: Predictions array of shape [N, H, Q] or [B, M, H, Q].
        y_true: Ground truth array of shape [N, H] or [B, M, H].
        dates: Array of date strings corresponding to rows.
        quantiles: Sorted list of probability levels.
        milestones: Horizon milestone days (e.g. [1, 2, 3, 5]).
        top_k: Max stocks with positive median predictions to purchase.

    Returns:
        Dict mapping horizon keys (e.g. '1d', '2d', '5d') to metrics:
          - dates: List[str]
          - portfolio_nav: List[float] starting at 1.0
          - benchmark_nav: List[float] starting at 1.0
          - actual_return: float
          - benchmark_return: float
          - excess_return: float
          - win_rate: float
          - active_days: int
          - total_days: int
          - max_drawdown: float (non-negative fraction, e.g. 0.062)
          - sharpe: float
          - sortino: float
    """
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)

    # Flatten 4D [B, M, H, Q] if necessary
    if yp.ndim == 4 and yt.ndim == 3:
        B, M_slot, H_dim, Q_dim = yp.shape
        if len(dates) == B:
            dates = np.repeat(np.asarray(dates), M_slot)
        yp = yp.reshape(B * M_slot, H_dim, Q_dim)
        yt = yt.reshape(B * M_slot, H_dim)

    if yp.ndim != 3 or yt.ndim != 2:
        raise ValueError(f"Expected y_pred [N, H, Q] and y_true [N, H], got {yp.shape} and {yt.shape}")

    N, num_horizons, Q = yp.shape
    if 0.50 in quantiles:
        med_idx = quantiles.index(0.50)
    else:
        med_idx = Q // 2

    y_med = yp[:, :, med_idx]

    dates_str = [str(d)[:10] for d in dates]
    date_to_indices: Dict[str, List[int]] = {}
    for idx, d_str in enumerate(dates_str):
        date_to_indices.setdefault(d_str, []).append(idx)

    sorted_dates = sorted(date_to_indices.keys())
    date_index_arrays = [np.array(date_to_indices[d], dtype=np.int64) for d in sorted_dates]
    num_dates = len(sorted_dates)

    results: Dict[str, Any] = {}
    effective_top_k = max(1, int(top_k))

    for h in range(num_horizons):
        m = int(milestones[h])
        hold_steps = max(1, m)

        daily_actual_ret = np.zeros(num_dates, dtype=np.float64)
        daily_bench_ret = np.zeros(num_dates, dtype=np.float64)
        daily_active = np.zeros(num_dates, dtype=bool)

        for t, idx_arr in enumerate(date_index_arrays):
            p_t = y_med[idx_arr, h]
            y_t = yt[idx_arr, h]
            valid_mask = ~(np.isnan(p_t) | np.isnan(y_t))
            if not np.any(valid_mask):
                continue

            p_t = np.clip(p_t[valid_mask], -10.0, 10.0)
            y_t = np.clip(y_t[valid_mask], -10.0, 10.0)

            daily_bench_ret[t] = float(np.mean(np.expm1(y_t)))

            pos_mask = p_t > 0.0
            if np.any(pos_mask):
                p_pos = p_t[pos_mask]
                y_pos = y_t[pos_mask]
                k_take = min(effective_top_k, len(p_pos))
                top_idx = np.argsort(p_pos)[::-1][:k_take]
                daily_actual_ret[t] = float(np.mean(np.expm1(y_pos[top_idx])))
                daily_active[t] = True

        # Simulate staggered tranches of capital 1/hold_steps
        tranche_navs = np.ones((hold_steps, num_dates + 1), dtype=np.float64)
        bench_tranche_navs = np.ones((hold_steps, num_dates + 1), dtype=np.float64)

        for k in range(hold_steps):
            for t in range(num_dates):
                tranche_navs[k, t + 1] = tranche_navs[k, t]
                bench_tranche_navs[k, t + 1] = bench_tranche_navs[k, t]
                if t >= k and (t - k) % hold_steps == 0:
                    r_act = daily_actual_ret[t]
                    r_bch = daily_bench_ret[t]
                    tranche_navs[k, t + 1] = tranche_navs[k, t] * max(0.0, 1.0 + r_act)
                    bench_tranche_navs[k, t + 1] = bench_tranche_navs[k, t] * max(0.0, 1.0 + r_bch)

        # Portfolio NAV is the mean across all staggered tranches
        portfolio_nav = np.mean(tranche_navs, axis=0)  # Length num_dates + 1
        benchmark_nav = np.mean(bench_tranche_navs, axis=0)

        comp_actual_return = float(portfolio_nav[-1] - 1.0)
        comp_bench_return = float(benchmark_nav[-1] - 1.0)
        excess_return = comp_actual_return - comp_bench_return

        active_count = int(np.sum(daily_active))
        if active_count > 0:
            win_rate = float(np.mean(daily_actual_ret[daily_active] > 0.0))
        else:
            win_rate = 0.0

        # Daily portfolio percentage returns for Sharpe and Sortino
        port_daily_ret = np.diff(portfolio_nav) / np.maximum(1e-8, portfolio_nav[:-1])
        mean_d = float(np.mean(port_daily_ret))
        std_d = float(np.std(port_daily_ret))
        sharpe = float(math.sqrt(252.0) * mean_d / max(1e-8, std_d))

        downside_ret = np.minimum(0.0, port_daily_ret)
        downside_std = float(np.sqrt(np.mean(downside_ret ** 2)))
        sortino = float(math.sqrt(252.0) * mean_d / max(1e-8, downside_std))

        # Max Drawdown (non-negative fraction)
        running_peak = np.maximum.accumulate(portfolio_nav)
        drawdown = (running_peak - portfolio_nav) / np.maximum(1e-8, running_peak)
        max_drawdown = float(np.max(drawdown))

        # Return NAV aligned to dates (with starting 1.0 at index 0)
        curve_dates = ["Start"] + sorted_dates if num_dates > 0 else ["Start"]

        results[f"{m}d"] = {
            "milestone": m,
            "dates": sorted_dates,
            "curve_dates": curve_dates,
            "portfolio_nav": [round(float(v), 5) for v in portfolio_nav],
            "benchmark_nav": [round(float(v), 5) for v in benchmark_nav],
            "actual_return": round(comp_actual_return, 5),
            "benchmark_return": round(comp_bench_return, 5),
            "excess_return": round(excess_return, 5),
            "win_rate": round(win_rate, 4),
            "active_days": active_count,
            "total_days": num_dates,
            "max_drawdown": round(max_drawdown, 5),
            "sharpe": round(sharpe, 4),
            "sortino": round(sortino, 4),
        }

    return results


# =====================================================================
# 5. Fast Simplex Optimizer & Purged Walk-Forward Cross-Validation
# =====================================================================


def _project_onto_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of vector v onto the probability simplex."""
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.where(u * np.arange(1, n + 1) > (cssv - 1.0))[0][-1]
    theta = (cssv[rho] - 1.0) / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    s = np.sum(w)
    return w / (s if s > 1e-12 else 1.0)


def _compute_fast_pinball(p: np.ndarray, y: np.ndarray, q_arr: np.ndarray) -> float:
    """Vectorized pinball loss."""
    err = y[:, :, None] - p
    loss = np.maximum(q_arr * err, (q_arr - 1.0) * err)
    return float(np.mean(loss))


def _compute_fast_mean_ic(p: np.ndarray, y: np.ndarray, med_idx: int) -> float:
    """Mean Pearson IC across horizons."""
    y_med = p[:, :, med_idx]
    num_horizons = y.shape[1]
    ics: List[float] = []
    for h in range(num_horizons):
        pm = y_med[:, h]
        ym = y[:, h]
        std_p = np.std(pm)
        std_y = np.std(ym)
        if std_p > 1e-8 and std_y > 1e-8:
            r = np.corrcoef(pm, ym)[0, 1]
            ics.append(float(r) if not math.isnan(r) else 0.0)
        else:
            ics.append(0.0)
    return float(np.mean(ics)) if ics else 0.0


def _compute_fast_calib_mae(p: np.ndarray, y: np.ndarray, quantiles: List[float]) -> float:
    """Calibration MAE across 80%, 50%, and 90% confidence bands."""
    q_list = [round(float(q), 3) for q in quantiles]
    errors: List[float] = []

    # 80% band (0.10 to 0.90)
    if 0.10 in q_list and 0.90 in q_list:
        i10 = q_list.index(0.10)
        i90 = q_list.index(0.90)
        cov = float(np.mean((y >= p[:, :, i10]) & (y <= p[:, :, i90])))
        errors.append(abs(cov - 0.80))

    # 50% band (0.25 to 0.75)
    if 0.25 in q_list and 0.75 in q_list:
        i25 = q_list.index(0.25)
        i75 = q_list.index(0.75)
        cov = float(np.mean((y >= p[:, :, i25]) & (y <= p[:, :, i75])))
        errors.append(abs(cov - 0.50))

    # 90% band (0.05 to 0.95)
    if 0.05 in q_list and 0.95 in q_list:
        i05 = q_list.index(0.05)
        i95 = q_list.index(0.95)
        cov = float(np.mean((y >= p[:, :, i05]) & (y <= p[:, :, i95])))
        errors.append(abs(cov - 0.90))

    return float(np.mean(errors)) if errors else 0.0


def _member_mean_ic(
    pred: np.ndarray,
    ms_i: Optional[List[int]],
    targets: np.ndarray,
    milestones: List[int],
    med_idx: int,
) -> float:
    """Mean IC of one member across the target milestones it covers exactly."""
    if ms_i is None or list(ms_i) == list(milestones):
        return _compute_fast_mean_ic(pred, targets, med_idx)
    ics: List[float] = []
    for j, m in enumerate(milestones):
        if m in ms_i:
            h = ms_i.index(m)
            ics.append(_compute_fast_mean_ic(pred[:, h:h + 1, :], targets[:, j:j + 1], med_idx))
    return float(np.mean(ics)) if ics else 0.0


def _evaluate_weights_score(
    w: np.ndarray,
    member_preds: List[np.ndarray],
    targets: np.ndarray,
    dates: np.ndarray,
    quantiles: List[float],
    milestones: List[int],
    mode: str,
    shrinkage_lambda: float,
    top_k: int,
    q_arr: np.ndarray,
    med_idx: int,
    member_milestones: Optional[List[List[int]]] = None,
) -> float:
    """Evaluates the objective score for candidate ensemble weights w (higher is better)."""
    M = len(w)
    blended, _ = blend_aligned_quantiles(
        member_preds=member_preds,
        weights=list(w),
        member_milestones=member_milestones,
        target_milestones=milestones,
    )

    shrinkage_penalty = shrinkage_lambda * float(np.sum((w - (1.0 / M)) ** 2))

    if mode == "min_pinball":
        pinball = _compute_fast_pinball(blended, targets, q_arr)
        calib_mae = _compute_fast_calib_mae(blended, targets, quantiles)
        loss = pinball + 0.3 * calib_mae + shrinkage_penalty
        return -loss

    elif mode == "top_k_sharpe":
        mean_ic = _compute_fast_mean_ic(blended, targets, med_idx)
        # Compute Sharpe across horizons
        risk_dict = compute_portfolio_curve_and_risk(
            y_pred=blended,
            y_true=targets,
            dates=dates,
            quantiles=quantiles,
            milestones=milestones,
            top_k=top_k,
        )
        sharpes = [v.get("sharpe", 0.0) for v in risk_dict.values()]
        mean_sharpe = float(np.mean(sharpes)) if sharpes else 0.0
        return mean_sharpe + 0.25 * mean_ic - shrinkage_penalty

    else:
        # Default: composite_ic_calib
        mean_ic = _compute_fast_mean_ic(blended, targets, med_idx)
        calib_mae = _compute_fast_calib_mae(blended, targets, quantiles)
        pinball = _compute_fast_pinball(blended, targets, q_arr)
        return mean_ic - 0.5 * calib_mae - 2.0 * pinball - shrinkage_penalty


def _fit_simplex_weights(
    member_preds: List[np.ndarray],
    targets: np.ndarray,
    dates: np.ndarray,
    quantiles: List[float],
    milestones: List[int],
    mode: str = "composite_ic_calib",
    shrinkage_lambda: float = 0.15,
    top_k: int = 5,
    member_milestones: Optional[List[List[int]]] = None,
) -> np.ndarray:
    """Fits weights on probability simplex using grid warm-starts + projected refinement (<50ms)."""
    M = len(member_preds)
    if M == 1:
        return np.array([1.0], dtype=np.float64)

    q_arr = np.array(quantiles, dtype=np.float64)
    med_idx = quantiles.index(0.50) if 0.50 in quantiles else len(quantiles) // 2

    # Candidate warm-start grid on simplex
    candidates: List[np.ndarray] = []

    # 1. Uniform
    candidates.append(np.ones(M, dtype=np.float64) / M)

    # 2. Corners (one-hot)
    for i in range(M):
        e = np.zeros(M, dtype=np.float64)
        e[i] = 1.0
        candidates.append(e)

    # 3. Two-model and three-model pairwise dominant blends
    if M >= 2:
        for i in range(M):
            for j in range(i + 1, M):
                for alpha in (0.75, 0.60, 0.50, 0.40, 0.25):
                    w_pair = np.zeros(M, dtype=np.float64)
                    w_pair[i] = alpha
                    w_pair[j] = 1.0 - alpha
                    candidates.append(w_pair)

    # 4. Dirichlet random simplex draws to reach ~60 candidates
    rng = np.random.default_rng(42)
    needed = max(0, 60 - len(candidates))
    for _ in range(needed):
        d = rng.dirichlet(np.ones(M))
        candidates.append(d)

    # 5. IC-weighted candidate
    ics = [
        _member_mean_ic(p, member_milestones[i] if member_milestones else None, targets, milestones, med_idx)
        for i, p in enumerate(member_preds)
    ]
    ic_pos = np.maximum(0.01, np.array(ics, dtype=np.float64))
    if np.sum(ic_pos) > 0:
        candidates.append(ic_pos / np.sum(ic_pos))

    # Evaluate all candidates
    best_w = candidates[0]
    best_score = -1e9

    for cand in candidates:
        score = _evaluate_weights_score(
            w=cand,
            member_preds=member_preds,
            targets=targets,
            dates=dates,
            quantiles=quantiles,
            milestones=milestones,
            mode=mode,
            shrinkage_lambda=shrinkage_lambda,
            top_k=top_k,
            q_arr=q_arr,
            med_idx=med_idx,
            member_milestones=member_milestones,
        )
        if score > best_score:
            best_score = score
            best_w = cand

    # Coordinate refinement (12 iterations of perturbation and projection)
    curr_w = best_w.copy()
    step_size = 0.08
    for _ in range(12):
        improved = False
        for i in range(M):
            for delta in (+step_size, -step_size):
                trial = curr_w.copy()
                trial[i] += delta
                trial = _project_onto_simplex(trial)
                sc = _evaluate_weights_score(
                    w=trial,
                    member_preds=member_preds,
                    targets=targets,
                    dates=dates,
                    quantiles=quantiles,
                    milestones=milestones,
                    mode=mode,
                    shrinkage_lambda=shrinkage_lambda,
                    top_k=top_k,
                    q_arr=q_arr,
                    med_idx=med_idx,
                    member_milestones=member_milestones,
                )
                if sc > best_score + 1e-6:
                    best_score = sc
                    curr_w = trial
                    improved = True
        step_size *= 0.70
        if not improved and step_size < 0.01:
            break

    return curr_w


def optimize_ensemble_weights(
    member_preds: List[np.ndarray],
    targets: np.ndarray,
    dates: np.ndarray,
    quantiles: List[float],
    milestones: List[int],
    mode: str = "composite_ic_calib",
    shrinkage_lambda: float = 0.15,
    top_k: int = 5,
    n_folds: int = 3,
    manual_weights: Optional[List[float]] = None,
    member_milestones: Optional[List[List[int]]] = None,
) -> Dict[str, Any]:
    """Optimizes ensemble weights using Purged K-Fold Walk-Forward Cross-Validation.

    Modes:
      - 'composite_ic_calib' (default: maximize MeanIC - 0.5*CalibMAE - 2.0*Pinball - lambda*sum((w - 1/M)^2))
      - 'top_k_sharpe' (maximize mean horizon Top-K Sharpe + 0.25*MeanIC - lambda*sum((w - 1/M)^2))
      - 'min_pinball' (minimize Pinball + 0.3*CalibMAE + lambda*sum((w - 1/M)^2))
      - 'ic_weighted'
      - 'equal'
      - 'manual'

    Parameters:
        member_preds: List of arrays [N, H_i, Q].
        targets: Array [N, H] of ground truth future returns.
        dates: Array [N] of date strings.
        quantiles: List of quantiles (e.g. [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]).
        milestones: Target horizons (e.g. [1, 2, 3, 5]).
        mode: Optimization objective mode.
        shrinkage_lambda: Ridge shrinkage penalty towards equal weights (1/M).
        top_k: Top-K stocks for Sharpe calculation.
        n_folds: Number of purged cross-validation folds.
        manual_weights: Explicit weights if mode == 'manual'.
        member_milestones: Milestones per member if members differ.

    Returns:
        Dict containing:
          - weights: List[float] final production weights
          - equal_weights: List[float] [1/M, ...]
          - mode: str
          - oos_metrics: Dict[str, Any] honest out-of-fold validation metrics
          - fold_weights: List[List[float]] weights per CV fold
    """
    M = len(member_preds)
    equal_weights = [round(1.0 / M, 5) for _ in range(M)]

    if M == 1:
        blended, _ = blend_aligned_quantiles(
            member_preds=member_preds,
            weights=[1.0],
            member_milestones=member_milestones,
            target_milestones=milestones,
        )
        single_metrics: Dict[str, Any] = {}
        if compute_quantile_metrics is not None:
            try:
                single_metrics = compute_quantile_metrics(
                    y_pred=blended,
                    y_true=targets,
                    quantiles=quantiles,
                    milestones=milestones,
                    dates=dates,
                    backtest_top_k=top_k,
                )
            except Exception:
                pass
        return {
            "weights": [1.0],
            "equal_weights": [1.0],
            "mode": mode,
            "oos_metrics": single_metrics,
            "fold_weights": [[1.0]],
        }

    # Handle explicit mode overrides
    if mode == "equal":
        final_w = np.ones(M, dtype=np.float64) / M
        blended, _ = blend_aligned_quantiles(
            member_preds=member_preds,
            weights=list(final_w),
            member_milestones=member_milestones,
            target_milestones=milestones,
        )
        oos_m: Dict[str, Any] = {}
        if compute_quantile_metrics is not None:
            try:
                oos_m = compute_quantile_metrics(
                    y_pred=blended,
                    y_true=targets,
                    quantiles=quantiles,
                    milestones=milestones,
                    dates=dates,
                    backtest_top_k=top_k,
                )
            except Exception:
                pass
        return {
            "weights": equal_weights,
            "equal_weights": equal_weights,
            "mode": mode,
            "oos_metrics": oos_m,
            "fold_weights": [equal_weights],
        }

    if mode == "manual":
        if manual_weights is None or len(manual_weights) != M:
            raise ValueError(f"mode='manual' requires manual_weights of length {M}")
        w_m = np.maximum(0.0, np.asarray(manual_weights, dtype=np.float64))
        s_m = np.sum(w_m)
        final_w = w_m / (s_m if s_m > 0 else 1.0)
        blended, _ = blend_aligned_quantiles(
            member_preds=member_preds,
            weights=list(final_w),
            member_milestones=member_milestones,
            target_milestones=milestones,
        )
        oos_m = {}
        if compute_quantile_metrics is not None:
            try:
                oos_m = compute_quantile_metrics(
                    y_pred=blended,
                    y_true=targets,
                    quantiles=quantiles,
                    milestones=milestones,
                    dates=dates,
                    backtest_top_k=top_k,
                )
            except Exception:
                pass
        return {
            "weights": [round(float(v), 5) for v in final_w],
            "equal_weights": equal_weights,
            "mode": mode,
            "oos_metrics": oos_m,
            "fold_weights": [[round(float(v), 5) for v in final_w]],
        }

    if mode == "ic_weighted":
        med_idx = quantiles.index(0.50) if 0.50 in quantiles else len(quantiles) // 2
        ics = [
            _member_mean_ic(p, member_milestones[i] if member_milestones else None, targets, milestones, med_idx)
            for i, p in enumerate(member_preds)
        ]
        ic_pos = np.maximum(0.001, np.array(ics, dtype=np.float64))
        final_w = ic_pos / np.sum(ic_pos)
        blended, _ = blend_aligned_quantiles(
            member_preds=member_preds,
            weights=list(final_w),
            member_milestones=member_milestones,
            target_milestones=milestones,
        )
        oos_m = {}
        if compute_quantile_metrics is not None:
            try:
                oos_m = compute_quantile_metrics(
                    y_pred=blended,
                    y_true=targets,
                    quantiles=quantiles,
                    milestones=milestones,
                    dates=dates,
                    backtest_top_k=top_k,
                )
            except Exception:
                pass
        return {
            "weights": [round(float(v), 5) for v in final_w],
            "equal_weights": equal_weights,
            "mode": mode,
            "oos_metrics": oos_m,
            "fold_weights": [[round(float(v), 5) for v in final_w]],
        }

    # Purged K-Fold Cross-Validation across unique sorted dates
    dates_str = np.array([str(d)[:10] for d in dates])
    unique_dates = np.unique(dates_str)
    unique_dates = np.sort(unique_dates)
    num_unique_dates = len(unique_dates)

    embargo = max(1, max(milestones))
    actual_folds = min(max(2, n_folds), max(2, num_unique_dates // max(1, embargo + 2)))

    fold_weights: List[List[float]] = []
    oos_preds_list: List[np.ndarray] = []
    oos_targets_list: List[np.ndarray] = []
    oos_dates_list: List[np.ndarray] = []

    date_splits = np.array_split(unique_dates, actual_folds)

    for k in range(actual_folds):
        val_d_set = set(date_splits[k])
        val_start_date = date_splits[k][0]
        val_end_date = date_splits[k][-1]

        val_start_pos = int(np.where(unique_dates == val_start_date)[0][0])
        val_end_pos = int(np.where(unique_dates == val_end_date)[0][0])

        # Purge train dates within embargo before val_start or after val_end
        purge_start = max(0, val_start_pos - embargo)
        purge_end = min(num_unique_dates - 1, val_end_pos + embargo)
        purged_dates_set = set(unique_dates[purge_start : purge_end + 1])

        train_mask = np.array([d not in purged_dates_set for d in dates_str])
        val_mask = np.array([d in val_d_set for d in dates_str])

        if np.sum(train_mask) < 20 or np.sum(val_mask) < 5:
            # Fallback if split has too few samples
            fold_w = np.ones(M, dtype=np.float64) / M
        else:
            train_member_preds = [p[train_mask] for p in member_preds]
            train_targets = targets[train_mask]
            train_dates = dates_str[train_mask]

            fold_w = _fit_simplex_weights(
                member_preds=train_member_preds,
                targets=train_targets,
                dates=train_dates,
                quantiles=quantiles,
                milestones=milestones,
                mode=mode,
                shrinkage_lambda=shrinkage_lambda,
                top_k=top_k,
                member_milestones=member_milestones,
            )

        fold_weights.append([round(float(x), 5) for x in fold_w])

        # Generate out-of-fold blended predictions on validation fold k
        if np.any(val_mask):
            val_member_preds = [p[val_mask] for p in member_preds]
            blended_val, _ = blend_aligned_quantiles(
                member_preds=val_member_preds,
                weights=list(fold_w),
                member_milestones=member_milestones,
                target_milestones=milestones,
            )
            oos_preds_list.append(blended_val)
            oos_targets_list.append(targets[val_mask])
            oos_dates_list.append(dates_str[val_mask])

    # Compute honest OOS metrics on concatenated out-of-fold predictions
    oos_metrics: Dict[str, Any] = {}
    if oos_preds_list and compute_quantile_metrics is not None:
        try:
            concat_oos_p = np.concatenate(oos_preds_list, axis=0)
            concat_oos_y = np.concatenate(oos_targets_list, axis=0)
            concat_oos_d = np.concatenate(oos_dates_list, axis=0)
            oos_metrics = compute_quantile_metrics(
                y_pred=concat_oos_p,
                y_true=concat_oos_y,
                quantiles=quantiles,
                milestones=milestones,
                dates=concat_oos_d,
                backtest_top_k=top_k,
            )
        except Exception as exc:
            logger.debug("Failed computing full OOS metrics: %s", exc)

    # Fit final production weights on full dates dataset
    final_weights = _fit_simplex_weights(
        member_preds=member_preds,
        targets=targets,
        dates=dates_str,
        quantiles=quantiles,
        milestones=milestones,
        mode=mode,
        shrinkage_lambda=shrinkage_lambda,
        top_k=top_k,
        member_milestones=member_milestones,
    )

    return {
        "weights": [round(float(x), 5) for x in final_weights],
        "equal_weights": equal_weights,
        "mode": mode,
        "oos_metrics": oos_metrics,
        "fold_weights": fold_weights,
    }
