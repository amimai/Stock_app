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

    Given quantile levels (e.g. [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]) and
    predicted return quantiles of shape [..., Q]:
      - Sorts quantile levels and return quantiles to enforce monotonicity
      - Non-finite rows return 0.50
      - Exact-zero midpoint rule: if |r_j| <= 1e-12, F(0) = 0.5 * (q_lo + q_hi)
      - If all quantiles > 0, extrapolates left tail smoothly up to 0.99
      - If all quantiles < 0, extrapolates right tail smoothly down to 0.01
      - Piecewise-linear interpolation for 0 in between quantile bounds

    Parameters:
        quantiles: List of probability levels in (0, 1).
        ret_quantiles: Array of shape [..., Q] containing return predictions.

    Returns:
        Array of shape [...] containing estimated P(Return > 0) in [0.01, 0.99].
    """
    q_arr = np.asarray(quantiles, dtype=np.float64)
    if q_arr.ndim != 1 or len(q_arr) < 2:
        raise ValueError("At least 2 quantiles are required to estimate CDF.")

    r_orig = np.asarray(ret_quantiles, dtype=np.float64)
    orig_shape = r_orig.shape[:-1]
    Q = r_orig.shape[-1]
    if Q != len(q_arr):
        raise ValueError(
            f"Last dimension of ret_quantiles ({Q}) must match len(quantiles) ({len(q_arr)})"
        )

    # Ensure ascending quantile order and non-crossing returns
    if np.any(np.diff(q_arr) < 0):
        q_order = np.argsort(q_arr)
        q_arr = q_arr[q_order]
        r_orig = r_orig[..., q_order]

    r = np.sort(r_orig.reshape(-1, Q), axis=-1)
    N = r.shape[0]
    f_zero = np.full(N, 0.50, dtype=np.float64)

    finite_mask = np.all(np.isfinite(r), axis=-1)
    if not np.any(finite_mask):
        return (1.0 - f_zero).reshape(orig_shape)

    tol = 1e-12
    zero_mask = np.abs(r) <= tol
    has_zero = finite_mask & np.any(zero_mask, axis=-1)
    if np.any(has_zero):
        zm = zero_mask[has_zero]
        first_idx = np.argmax(zm, axis=-1)
        last_idx = Q - 1 - np.argmax(zm[:, ::-1], axis=-1)
        f_zero[has_zero] = 0.5 * (q_arr[first_idx] + q_arr[last_idx])

    rem = finite_mask & ~has_zero
    if np.any(rem):
        r_rem = r[rem]
        rem_idx = np.where(rem)[0]
        count_lt = np.sum(r_rem < 0.0, axis=-1)

        # Left tail: all > 0
        m_pos = count_lt == 0
        if np.any(m_pos):
            rp = r_rem[m_pos]
            slope = (q_arr[1] - q_arr[0]) / np.maximum(rp[:, 1] - rp[:, 0], 1e-6)
            f_zero[rem_idx[m_pos]] = np.clip(q_arr[0] - slope * rp[:, 0], 0.01, q_arr[0])

        # Right tail: all < 0
        m_neg = count_lt == Q
        if np.any(m_neg):
            rn = r_rem[m_neg]
            slope = (q_arr[-1] - q_arr[-2]) / np.maximum(rn[:, -1] - rn[:, -2], 1e-6)
            f_zero[rem_idx[m_neg]] = np.clip(q_arr[-1] + slope * (0.0 - rn[:, -1]), q_arr[-1], 0.99)

        # Interior: r[k] < 0 < r[k+1]
        m_mid = (count_lt > 0) & (count_lt < Q)
        if np.any(m_mid):
            rm = r_rem[m_mid]
            k = count_lt[m_mid] - 1
            rows = np.arange(len(k))
            rk = rm[rows, k]
            rk1 = rm[rows, k + 1]
            t = np.clip((0.0 - rk) / np.maximum(rk1 - rk, 1e-12), 0.0, 1.0)
            f_zero[rem_idx[m_mid]] = q_arr[k] + t * (q_arr[k + 1] - q_arr[k])

    p_win = np.clip(1.0 - f_zero, 0.01, 0.99)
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
    d_preds = np.asarray(daily_preds_batch, dtype=np.float64)
    if d_preds.ndim != 3:
        raise ValueError(f"daily_preds_batch must be 3D [N, H, Q], got {d_preds.shape}")
    N, H_d, Q = d_preds.shape
    if len(daily_milestones) != H_d or H_d == 0:
        raise ValueError(
            f"daily_milestones length ({len(daily_milestones)}) must match H_d ({H_d}) and be non-empty"
        )
    if any(b <= a for a, b in zip(daily_milestones, daily_milestones[1:])) or daily_milestones[0] <= 0:
        raise ValueError(f"daily_milestones must be strictly positive and increasing, got {daily_milestones}")
    if any(m < 0 for m in target_eod_milestones):
        raise ValueError(f"target_eod_milestones must be non-negative, got {target_eod_milestones}")
    if p_c.shape != (N,) or l_c.shape != (N,):
        raise ValueError(f"prior_closes {p_c.shape} and live_closes {l_c.shape} must have shape ({N},)")
    if N > 0 and not (
        np.all(np.isfinite(p_c))
        and np.all(p_c > 0.0)
        and np.all(np.isfinite(l_c))
        and np.all(l_c > 0.0)
    ):
        raise ValueError("prior_closes and live_closes must be finite and strictly positive.")

    out_dtype = (
        daily_preds_batch.dtype
        if hasattr(daily_preds_batch, "dtype") and daily_preds_batch.dtype != object
        else np.float32
    )
    if N == 0 or len(target_eod_milestones) == 0:
        return np.zeros((N, len(target_eod_milestones), Q), dtype=out_dtype)

    delta_intraday = np.log(l_c / p_c).reshape(-1, 1, 1)  # [N, 1, 1]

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
            idx = max(0, min(idx, len(steps_x) - 2))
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
    return rebased.astype(out_dtype)


# =====================================================================
# 3. Superset Multi-Horizon Quantile Blending
# =====================================================================


def resolve_quantile_index(quantiles: List[float], target_q: float = 0.50) -> int:
    """Returns index in `quantiles` closest to `target_q` (exact within 1e-6 preferred)."""
    if not quantiles:
        raise ValueError("quantiles cannot be empty.")
    q_arr = np.asarray(quantiles, dtype=np.float64)
    diffs = np.abs(q_arr - float(target_q))
    return int(np.argmin(diffs))


def resolve_common_quantile_grid(
    member_quantiles: List[List[float]],
    target_quantiles: Optional[List[float]] = None,
) -> List[float]:
    """Resolves a canonical, order-invariant sorted target quantile grid.

    Uses explicit `target_quantiles` if provided; otherwise returns the sorted
    deduplicated union of all member quantile grids (rounded to 6 decimals to
    avoid float representation duplicates).
    """
    if target_quantiles is not None and len(target_quantiles) > 0:
        seen: Dict[float, float] = {}
        for q in target_quantiles:
            qf = float(q)
            seen.setdefault(round(qf, 6), qf)
        return [seen[k] for k in sorted(seen.keys())]

    if not member_quantiles:
        raise ValueError("member_quantiles cannot be empty.")
    seen = {}
    for qs in member_quantiles:
        for q in qs:
            qf = float(q)
            seen.setdefault(round(qf, 6), qf)
    if not seen:
        raise ValueError("member_quantiles contains no quantile levels.")
    return [seen[k] for k in sorted(seen.keys())]


def align_quantiles_to_grid(
    pred: np.ndarray,
    src_quantiles: List[float],
    target_quantiles: List[float],
) -> np.ndarray:
    """Interpolates predictions [..., Q_src] from `src_quantiles` onto `target_quantiles`.

    - Zero-copy fast path when `src_quantiles` already matches `target_quantiles` (atol=1e-6).
    - Exact match at overlapping quantile levels (zero numerical drift).
    - Vectorized piecewise-linear interior interpolation + linear outer-segment tail
      extrapolation (consistent with `interpolate_win_probability`), preserving
      quantile monotonicity via `np.sort(..., axis=-1)`.
    """
    arr = np.asarray(pred)
    src_q = np.asarray(src_quantiles, dtype=np.float64)
    tgt_q = np.asarray(target_quantiles, dtype=np.float64)
    if arr.shape[-1] != len(src_q):
        raise ValueError(
            f"Last axis of pred ({arr.shape[-1]}) does not match len(src_quantiles) ({len(src_q)})."
        )
    if len(src_q) == 0 or len(tgt_q) == 0:
        raise ValueError("src_quantiles and target_quantiles must be non-empty.")

    if len(src_q) == len(tgt_q) and np.allclose(src_q, tgt_q, atol=1e-6):
        return arr

    out_dtype = arr.dtype if arr.dtype != object else np.float32
    order = np.argsort(src_q)
    src_sorted = src_q[order]
    src_vals = np.sort(arr[..., order].astype(np.float64), axis=-1)

    if len(src_sorted) == 1:
        out = np.repeat(src_vals, len(tgt_q), axis=-1)
        return out.astype(out_dtype)

    lead_shape = src_vals.shape[:-1]
    flat = src_vals.reshape(-1, len(src_sorted))
    out_flat = np.empty((flat.shape[0], len(tgt_q)), dtype=np.float64)

    for j, tq in enumerate(tgt_q):
        exact = np.where(np.isclose(src_sorted, tq, atol=1e-6))[0]
        if len(exact) > 0:
            out_flat[:, j] = flat[:, int(exact[0])]
        elif tq < src_sorted[0]:
            denom = max(1e-6, src_sorted[1] - src_sorted[0])
            slope = (flat[:, 1] - flat[:, 0]) / denom
            out_flat[:, j] = flat[:, 0] + slope * (tq - src_sorted[0])
        elif tq > src_sorted[-1]:
            denom = max(1e-6, src_sorted[-1] - src_sorted[-2])
            slope = (flat[:, -1] - flat[:, -2]) / denom
            out_flat[:, j] = flat[:, -1] + slope * (tq - src_sorted[-1])
        else:
            idx = int(np.searchsorted(src_sorted, tq, side="right") - 1)
            idx = max(0, min(idx, len(src_sorted) - 2))
            denom = max(1e-6, src_sorted[idx + 1] - src_sorted[idx])
            frac = (tq - src_sorted[idx]) / denom
            out_flat[:, j] = (1.0 - frac) * flat[:, idx] + frac * flat[:, idx + 1]

    out_flat = np.sort(out_flat, axis=-1)
    return out_flat.reshape(*lead_shape, len(tgt_q)).astype(out_dtype)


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
    member_quantiles: Optional[List[List[float]]] = None,
    target_quantiles: Optional[List[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Blends quantile predictions across ensemble members and returns (blended, median_std).

    Supports BOTH 2D single-stock [H_i, Q] and 3D batch [N, H_i, Q] arrays!
    Handles identical horizons as well as differing milestone horizons (e.g.
    [0, 1, 2, 3, 5] + [1, 2, 3, 5] + [1, 2, 5, 20]) and heterogeneous quantile
    grids when `member_quantiles` is provided.

    Parameters:
        member_preds: List of arrays [H_i, Q_i] or [N, H_i, Q_i].
        weights: Blend weights (non-negative, will be normalized).
        member_milestones: Optional list of milestone lists per member.
        target_milestones: Optional explicit target milestones output.
        member_quantiles: Optional list of quantile grids per member.
        target_quantiles: Optional explicit target quantile grid output.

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

    if member_quantiles is not None:
        if len(member_quantiles) != M:
            raise ValueError(f"Expected {M} member_quantiles lists, got {len(member_quantiles)}")
        out_q = resolve_common_quantile_grid(member_quantiles, target_quantiles=target_quantiles)
        member_preds = [
            align_quantiles_to_grid(p, mq, out_q)
            for p, mq in zip(member_preds, member_quantiles)
        ]
        Q = len(out_q)
        med_idx = resolve_quantile_index(out_q, 0.50)
    else:
        q_sizes = [p.shape[-1] for p in member_preds]
        if len(set(q_sizes)) > 1:
            raise ValueError(
                f"Heterogeneous member quantile dimensions {q_sizes} require `member_quantiles` to align."
            )
        Q = q_sizes[0]
        med_idx = (
            resolve_quantile_index(target_quantiles, 0.50)
            if target_quantiles is not None and len(target_quantiles) == Q
            else Q // 2
        )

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

        has_dropped_member = m > 0 and any(ms[-1] < m for ms in member_milestones)
        prior_blended = [p_m for p_m in out_ms_sorted if p_m < m and p_m in blended_ms]
        use_tail_anchor = (not active_indices) or (has_dropped_member and bool(prior_blended))

        if not use_tail_anchor:
            # Milestone covered by all active (non-expired) members within their interval
            w_sub = w_arr[active_indices]
            s_w = float(np.sum(w_sub))
            if s_w > 1e-12:
                w_sub = w_sub / s_w
            else:
                w_sub = np.ones(len(active_indices), dtype=np.float64) / float(len(active_indices))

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
            covering_indices = (
                list(active_indices)
                if active_indices
                else [i for i, ms in enumerate(member_milestones) if m in ms or ms[-1] >= m]
            )
            if not covering_indices:
                # Fallback to members with highest max milestone
                max_reach = max(ms[-1] for ms in member_milestones)
                covering_indices = [
                    i for i, ms in enumerate(member_milestones) if ms[-1] == max_reach
                ]

            # Anchor milestone: largest milestone < m already blended
            if prior_blended:
                m_anchor = max(prior_blended)
                r_anchor_blended = blended_ms[m_anchor]
            else:
                m_anchor = None
                r_anchor_blended = 0.0

            w_cov = w_arr[covering_indices]
            s_w = float(np.sum(w_cov))
            if s_w > 1e-12:
                w_cov = w_cov / s_w
            else:
                w_cov = np.ones(len(covering_indices), dtype=np.float64) / float(len(covering_indices))

            anchored_preds: List[np.ndarray] = []
            for i in covering_indices:
                ms_i = member_milestones[i]
                # Member's prediction at m
                if m in ms_i:
                    r_m = member_preds[i][..., ms_i.index(m), :]
                else:
                    clamped_m = max(ms_i[0], min(m, ms_i[-1]))
                    r_m = _interp_member_to_milestone(member_preds[i], ms_i, clamped_m)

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
# 4. Compounding Portfolio Curve, SPY CAPM Alpha/Beta & Risk Metrics
# =====================================================================

DEFAULT_RISK_FREE_RATE: float = 0.04
DEFAULT_SHORT_BORROW_RATE: float = 0.005


def normalize_book_sizing(
    long_k: Optional[int] = None,
    short_k: int = 0,
    top_k: int = 5,
    short_borrow_rate: float = DEFAULT_SHORT_BORROW_RATE,
) -> Tuple[int, int, str, float, float, float]:
    """Normalizes Long/Short slot counts into (long_k, short_k, position_mode, long_w, short_w, borrow_rate).

    Uses 1.0x unlevered equal-per-position capital weighting across active slots:
      - 5L / 0S  -> long_only  (100% L / 0% S)
      - 5L / 5S  -> long_short (50% L / 50% S, market-neutral)
      - 10L / 5S -> long_short (66.7% L / 33.3% S)
      - 5L / 10S -> long_short (33.3% L / 66.7% S)
      - 0L / 5S  -> short_only (0% L / 100% S)
    """
    eff_top_k = max(1, int(top_k or 5))
    lk = eff_top_k if long_k is None else max(0, int(long_k))
    sk = max(0, int(short_k or 0))
    if lk == 0 and sk == 0:
        lk = eff_top_k

    total_slots = lk + sk
    long_w = float(lk) / float(total_slots)
    short_w = float(sk) / float(total_slots)

    if lk > 0 and sk == 0:
        pos_mode = "long_only"
    elif lk == 0 and sk > 0:
        pos_mode = "short_only"
    else:
        pos_mode = "long_short"

    eff_borrow = max(0.0, min(0.50, float(short_borrow_rate if short_borrow_rate is not None else DEFAULT_SHORT_BORROW_RATE)))
    return lk, sk, pos_mode, long_w, short_w, eff_borrow


def build_spy_forward_returns(
    spy_dates: List[str],
    spy_closes: np.ndarray,
    milestones: List[int],
    spy_anchor_closes: Optional[Dict[str, float]] = None,
) -> Dict[int, Dict[str, float]]:
    """Precomputes realized m-step forward simple returns of SPY indexed by YYYY-MM-DD date.

    - When ``spy_anchor_closes`` is None (standard EOD ``1d`` mode), returns
      ``(C_{t+m} / C_t) - 1`` for ``m >= 1``. For ``m <= 0`` without intraday anchors,
      returns an empty map so callers fall back to same-day ``UNIVERSE_EW`` rather than
      misaligning ``0d`` against ``t+1`` SPY.
    - When ``spy_anchor_closes`` is provided (``dual_1d_1h`` Hour-1 anchor map
      ``{YYYY-MM-DD: P_{t,1h}}``), returns ``(C_{t+m} / P_{t,1h}) - 1`` for every
      ``m >= 0`` (including ``m = 0`` intraday ``C_t / P_{t,1h} - 1``). For ``m >= 1``
      on dates missing an hourly bar, gracefully falls back to ``C_t``; for ``m = 0``
      missing an hourly bar, the date is omitted.
    """
    closes = np.asarray(spy_closes, dtype=np.float64)
    clean_dates = [str(d)[:10] for d in spy_dates]
    n_bars = len(closes)
    out: Dict[int, Dict[str, float]] = {}

    for m in milestones:
        m_int = int(m)
        m_map: Dict[str, float] = {}
        if m_int <= 0:
            if spy_anchor_closes:
                for i, d_str in enumerate(clean_dates):
                    p0 = spy_anchor_closes.get(d_str)
                    if p0 is None or not math.isfinite(p0) or p0 <= 0.0:
                        continue
                    c_eod = closes[i]
                    if math.isfinite(c_eod) and c_eod > 0.0:
                        m_map[d_str] = float((c_eod / p0) - 1.0)
            out[m_int] = m_map
            continue

        step = m_int
        for i, d_str in enumerate(clean_dates):
            p0: Optional[float] = None
            if spy_anchor_closes is not None:
                cand = spy_anchor_closes.get(d_str)
                if cand is not None and math.isfinite(cand) and cand > 0.0:
                    p0 = float(cand)
            if p0 is None:
                p0 = float(closes[i])
            if not math.isfinite(p0) or p0 <= 0.0:
                continue
            target_idx = i + step
            if target_idx < n_bars and math.isfinite(closes[target_idx]) and closes[target_idx] > 0.0:
                m_map[d_str] = float((closes[target_idx] / p0) - 1.0)
        out[m_int] = m_map
    return out


_RANKING_MODE_ALIASES: Dict[str, str] = {
    "q50": "q50",
    "median": "q50",
    "cone_sharpe": "cone_sharpe",
    "sharpe": "cone_sharpe",
    "win_prob": "win_prob",
    "prob_positive": "win_prob",
    "convexity": "convexity",
    "conviction": "conviction",
    "consensus": "conviction",
}

CONVICTION_W_HIT: float = 35.0
CONVICTION_W_WIN: float = 25.0
CONVICTION_W_SHARPE: float = 20.0
CONVICTION_W_STAB: float = 10.0
CONVICTION_W_ENS: float = 10.0


def normalize_ranking_mode(ranking_mode: Optional[str] = "q50") -> str:
    """Maps supported ranking_mode aliases to canonical optimizer mode names."""
    raw = str(ranking_mode or "q50").strip().lower()
    return _RANKING_MODE_ALIASES.get(raw, "q50")


def compute_conviction_score(
    p_win: Any,
    cone_sharpe: Any,
    sign_consistency: Any = None,
    hit_rate: Any = None,
    ensemble_sign_agreement: Any = None,
) -> Union[float, np.ndarray]:
    """Unified 0..100 composite conviction score (scalar or numpy array).

    When hit_rate is None (e.g., index/macro pools), renormalizes the
    remaining 65-point budget to 0..100.
    """
    all_scalar = (
        np.ndim(p_win) == 0
        and np.ndim(cone_sharpe) == 0
        and (sign_consistency is None or np.ndim(sign_consistency) == 0)
        and (hit_rate is None or np.ndim(hit_rate) == 0)
        and (ensemble_sign_agreement is None or np.ndim(ensemble_sign_agreement) == 0)
    )
    pw = np.asarray(p_win, dtype=np.float64)
    cs = np.asarray(cone_sharpe, dtype=np.float64)
    win_comp = CONVICTION_W_WIN * (np.abs(pw - 0.5) * 2.0)
    sharpe_comp = np.minimum(CONVICTION_W_SHARPE, np.maximum(0.0, np.abs(cs) * 10.0))
    sc = (
        1.0
        if sign_consistency is None
        else np.clip(np.asarray(sign_consistency, dtype=np.float64), 0.0, 1.0)
    )
    stab_comp = CONVICTION_W_STAB * sc
    ens = (
        1.0
        if ensemble_sign_agreement is None
        else np.clip(np.asarray(ensemble_sign_agreement, dtype=np.float64), 0.0, 1.0)
    )
    ens_comp = CONVICTION_W_ENS * ens

    if hit_rate is not None:
        hr = np.clip(np.asarray(hit_rate, dtype=np.float64), 0.0, 1.0)
        total = CONVICTION_W_HIT * hr + win_comp + sharpe_comp + stab_comp + ens_comp
    else:
        total = (win_comp + sharpe_comp + stab_comp + ens_comp) * (
            100.0 / (100.0 - CONVICTION_W_HIT)
        )

    clipped = np.clip(total, 0.0, 100.0)
    if all_scalar:
        return float(clipped)
    return clipped


def compute_backtest_ranking_scores(
    y_pred: np.ndarray,
    quantiles: List[float],
    ranking_mode: str = "q50",
    hit_rates: Optional[np.ndarray] = None,
    sign_consistency: Optional[np.ndarray] = None,
    ensemble_sign_agreement: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes candidate ranking scores [N, H] and positive entry gate [N, H] for Top-K selection.

    Supported ranking_mode values:
      - 'q50': median return forecast
      - 'cone_sharpe': r_50 / max(1e-4, r_90 - r_10)
      - 'win_prob': piecewise-linear CDF P(Return > 0)
      - 'convexity': max(0, r_50) * clip((r_90 - r_50) / max(1e-4, r_50 - r_10), 0, 3)
      - 'conviction': multi-pass composite conviction score (0..100)
    """
    yp = np.asarray(y_pred, dtype=np.float64)
    Q = yp.shape[-1]
    q_round = [round(float(q), 2) for q in quantiles]
    med_idx = q_round.index(0.50) if 0.50 in q_round else Q // 2
    lo_idx = q_round.index(0.10) if 0.10 in q_round else 0
    hi_idx = q_round.index(0.90) if 0.90 in q_round else Q - 1

    r50 = yp[:, :, med_idx]
    r10 = yp[:, :, lo_idx]
    r90 = yp[:, :, hi_idx]
    spread_80 = np.maximum(1e-4, r90 - r10)
    pos_gate = r50 > 0.0

    mode = normalize_ranking_mode(ranking_mode)
    cone_sharpe = r50 / spread_80

    def _apply_multipass_consensus(scores: np.ndarray) -> np.ndarray:
        if hit_rates is None:
            return scores
        hr = np.clip(np.asarray(hit_rates, dtype=np.float64), 0.0, 1.0)
        sc = (
            np.clip(np.asarray(sign_consistency, dtype=np.float64), 0.5, 1.0)
            if sign_consistency is not None
            else np.ones_like(hr)
        )
        # Boost stocks that repeatedly finish Top-K across independent randomized sub-cohorts
        consensus_mult = (0.25 + 1.50 * hr) * (0.50 + 0.50 * sc)
        return np.where(scores > 0.0, scores * consensus_mult, scores)

    if mode == "q50":
        return _apply_multipass_consensus(r50), pos_gate

    if mode == "cone_sharpe":
        return _apply_multipass_consensus(cone_sharpe), pos_gate

    if mode == "convexity":
        skew = (r90 - r50) / np.maximum(1e-4, r50 - r10)
        conv = np.maximum(0.0, r50) * np.clip(skew, 0.0, 3.0)
        return _apply_multipass_consensus(conv), pos_gate

    p_win = interpolate_win_probability(quantiles, yp) if Q >= 2 else np.where(r50 > 0, 0.6, 0.4)
    if mode == "win_prob":
        return _apply_multipass_consensus(p_win), (p_win > 0.50) & pos_gate

    if mode == "conviction":
        hr = np.asarray(hit_rates, dtype=np.float64) if hit_rates is not None else np.ones_like(r50)
        sc = np.asarray(sign_consistency, dtype=np.float64) if sign_consistency is not None else np.ones_like(r50)
        conviction = compute_conviction_score(
            p_win=p_win,
            cone_sharpe=cone_sharpe,
            sign_consistency=sc,
            hit_rate=hr,
            ensemble_sign_agreement=ensemble_sign_agreement,
        )
        return np.asarray(conviction, dtype=np.float64), pos_gate

    return _apply_multipass_consensus(r50), pos_gate


def compute_short_ranking_scores(
    y_pred: np.ndarray,
    quantiles: List[float],
    ranking_mode: str = "q50",
    short_hit_rates: Optional[np.ndarray] = None,
    sign_consistency: Optional[np.ndarray] = None,
    ensemble_sign_agreement: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes bearish candidate ranking scores [N, H] (higher = stronger short) and negative gate [N, H]."""
    yp = np.asarray(y_pred, dtype=np.float64)
    Q = yp.shape[-1]
    q_round = [round(float(q), 2) for q in quantiles]
    med_idx = q_round.index(0.50) if 0.50 in q_round else Q // 2
    lo_idx = q_round.index(0.10) if 0.10 in q_round else 0
    hi_idx = q_round.index(0.90) if 0.90 in q_round else Q - 1

    r50 = yp[:, :, med_idx]
    r10 = yp[:, :, lo_idx]
    r90 = yp[:, :, hi_idx]
    spread_80 = np.maximum(1e-4, r90 - r10)
    neg_gate = r50 < 0.0

    mode = normalize_ranking_mode(ranking_mode)
    neg_r50 = -r50
    neg_cone_sharpe = neg_r50 / spread_80

    def _apply_short_consensus(scores: np.ndarray) -> np.ndarray:
        if short_hit_rates is None:
            return scores
        hr = np.clip(np.asarray(short_hit_rates, dtype=np.float64), 0.0, 1.0)
        sc = (
            np.clip(np.asarray(sign_consistency, dtype=np.float64), 0.5, 1.0)
            if sign_consistency is not None
            else np.ones_like(hr)
        )
        consensus_mult = (0.25 + 1.50 * hr) * (0.50 + 0.50 * sc)
        return np.where(scores > 0.0, scores * consensus_mult, scores)

    if mode == "q50":
        return _apply_short_consensus(neg_r50), neg_gate

    if mode == "cone_sharpe":
        return _apply_short_consensus(neg_cone_sharpe), neg_gate

    if mode == "convexity":
        # Downside skew: reward fat left-tail drop relative to upside squeeze risk
        down_skew = (r50 - r10) / np.maximum(1e-4, r90 - r50)
        conv = np.maximum(0.0, neg_r50) * np.clip(down_skew, 0.0, 3.0)
        return _apply_short_consensus(conv), neg_gate

    p_win_long = interpolate_win_probability(quantiles, yp) if Q >= 2 else np.where(r50 > 0, 0.6, 0.4)
    p_short = 1.0 - p_win_long
    if mode == "win_prob":
        return _apply_short_consensus(p_short), (p_short > 0.50) & neg_gate

    if mode == "conviction":
        hr = np.asarray(short_hit_rates, dtype=np.float64) if short_hit_rates is not None else np.ones_like(r50)
        sc = np.asarray(sign_consistency, dtype=np.float64) if sign_consistency is not None else np.ones_like(r50)
        conviction = compute_conviction_score(
            p_win=p_short,
            cone_sharpe=neg_cone_sharpe,
            sign_consistency=sc,
            hit_rate=hr,
            ensemble_sign_agreement=ensemble_sign_agreement,
        )
        return np.asarray(conviction, dtype=np.float64), neg_gate

    return _apply_short_consensus(neg_r50), neg_gate


def compute_portfolio_curve_and_risk(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    dates: np.ndarray,
    quantiles: List[float],
    milestones: List[int],
    top_k: int = 5,
    spy_forward_returns: Optional[Dict[int, Dict[str, float]]] = None,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    ranking_mode: str = "q50",
    hit_rates: Optional[np.ndarray] = None,
    sign_consistency: Optional[np.ndarray] = None,
    long_k: Optional[int] = None,
    short_k: int = 0,
    short_borrow_rate: float = DEFAULT_SHORT_BORROW_RATE,
    short_hit_rates: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Simulates staggered 1/max(1, m) daily tranches across sorted unique dates.

    Generates cumulative equity & underwater drawdown curves starting at 1.0 against
    SPY (primary factor benchmark) and the Equal-Weight Universe (secondary benchmark),
    and computes CAPM Alpha (period + annualized + overlap-adjusted t-stat), Beta
    (total + active-day), overlap-adjusted Sharpe (with configurable T-bill
    risk_free_rate), Information Ratio, Sortino, Calmar, and Up/Down Capture ratios.
    Annualization uses sqrt(252 / max(1, m)) to compensate for the 1/sqrt(max(1, m))
    daily NAV volatility shrinkage of staggered overlapping m-day tranches.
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
    eff_long_k, eff_short_k, position_mode, long_w, short_w, eff_borrow = normalize_book_sizing(
        long_k=long_k,
        short_k=short_k,
        top_k=top_k,
        short_borrow_rate=short_borrow_rate,
    )
    rank_scores, pos_gate_all = compute_backtest_ranking_scores(
        yp,
        quantiles=quantiles,
        ranking_mode=ranking_mode,
        hit_rates=hit_rates,
        sign_consistency=sign_consistency,
    )
    short_scores: Optional[np.ndarray] = None
    neg_gate_all: Optional[np.ndarray] = None
    if eff_short_k > 0:
        short_scores, neg_gate_all = compute_short_ranking_scores(
            yp,
            quantiles=quantiles,
            ranking_mode=ranking_mode,
            short_hit_rates=short_hit_rates,
            sign_consistency=sign_consistency,
        )

    dates_str = [str(d)[:10] for d in dates]
    date_to_indices: Dict[str, List[int]] = {}
    for idx, d_str in enumerate(dates_str):
        date_to_indices.setdefault(d_str, []).append(idx)

    sorted_dates = sorted(date_to_indices.keys())
    date_index_arrays = [np.array(date_to_indices[d], dtype=np.int64) for d in sorted_dates]
    num_dates = len(sorted_dates)

    rf_ann = max(-0.50, min(0.50, float(risk_free_rate or 0.0)))
    rf_daily = float((1.0 + rf_ann) ** (1.0 / 252.0) - 1.0)

    results: Dict[str, Any] = {}

    for h in range(num_horizons):
        m = int(milestones[h])
        hold_steps = max(1, m)
        # Intraday 0d shorts close at EOD (0 overnight settlement nights -> 0 borrow fee);
        # keep hold_steps = max(1, m) for daily tranche stepping and C1 overlap scaling.
        borrow_days = max(0, m)
        borrow_step = eff_borrow * (float(borrow_days) / 252.0) if (eff_short_k > 0 and borrow_days > 0) else 0.0
        spy_map_h = (spy_forward_returns or {}).get(m) or {}
        spy_hits = 0

        daily_actual_ret = np.zeros(num_dates, dtype=np.float64)
        daily_long_ret = np.zeros(num_dates, dtype=np.float64)
        daily_short_ret = np.zeros(num_dates, dtype=np.float64)
        daily_univ_ret = np.zeros(num_dates, dtype=np.float64)
        daily_spy_ret = np.zeros(num_dates, dtype=np.float64)
        daily_active = np.zeros(num_dates, dtype=bool)
        daily_long_active = np.zeros(num_dates, dtype=bool)
        daily_short_active = np.zeros(num_dates, dtype=bool)

        for t, idx_arr in enumerate(date_index_arrays):
            d_key = sorted_dates[t]
            sc_t = rank_scores[idx_arr, h]
            pg_t = pos_gate_all[idx_arr, h]
            y_t = yt[idx_arr, h]
            ssc_t = (
                short_scores[idx_arr, h]
                if (eff_short_k > 0 and short_scores is not None and neg_gate_all is not None)
                else None
            )
            y_valid = np.isfinite(y_t)
            score_valid = np.isfinite(sc_t)
            if ssc_t is not None:
                score_valid = score_valid | np.isfinite(ssc_t)
            valid_mask = y_valid & score_valid
            if not np.any(valid_mask):
                continue

            sc_v = sc_t[valid_mask]
            pg_v = pg_t[valid_mask] & np.isfinite(sc_v)
            y_v = np.clip(y_t[valid_mask], -10.0, 10.0)

            univ_r = float(np.mean(np.expm1(y_v)))
            daily_univ_ret[t] = univ_r
            if d_key in spy_map_h:
                daily_spy_ret[t] = float(spy_map_h[d_key])
                spy_hits += 1
            else:
                daily_spy_ret[t] = univ_r

            r_long = 0.0
            if eff_long_k > 0 and np.any(pg_v):
                sc_pos = sc_v[pg_v]
                y_pos = y_v[pg_v]
                k_take = min(eff_long_k, len(sc_pos))
                top_idx = np.argsort(sc_pos)[::-1][:k_take]
                r_long = float(np.mean(np.expm1(y_pos[top_idx])))
                daily_long_ret[t] = r_long
                daily_long_active[t] = True

            r_short = 0.0
            if eff_short_k > 0 and ssc_t is not None and neg_gate_all is not None:
                ssc_v = ssc_t[valid_mask]
                ng_v = neg_gate_all[idx_arr, h][valid_mask] & np.isfinite(ssc_v)
                if np.any(ng_v):
                    ssc_neg = ssc_v[ng_v]
                    y_neg = y_v[ng_v]
                    k_short_take = min(eff_short_k, len(ssc_neg))
                    short_idx = np.argsort(ssc_neg)[::-1][:k_short_take]
                    # Realized short return = -simple_stock_return - holding borrow cost
                    r_short = float(np.mean(-np.expm1(y_neg[short_idx]))) - borrow_step
                    daily_short_ret[t] = r_short
                    daily_short_active[t] = True

            if daily_long_active[t] or daily_short_active[t]:
                daily_actual_ret[t] = (
                    (long_w * r_long if daily_long_active[t] else 0.0)
                    + (short_w * r_short if daily_short_active[t] else 0.0)
                )
                daily_active[t] = True

        has_spy_benchmark = spy_hits > 0 and len(spy_map_h) > 0
        primary_bench_step_ret = daily_spy_ret if has_spy_benchmark else daily_univ_ret

        # Simulate staggered tranches of capital 1/hold_steps
        tranche_navs = np.ones((hold_steps, num_dates + 1), dtype=np.float64)
        long_tranche_navs = np.ones((hold_steps, num_dates + 1), dtype=np.float64)
        short_tranche_navs = np.ones((hold_steps, num_dates + 1), dtype=np.float64)
        bench_tranche_navs = np.ones((hold_steps, num_dates + 1), dtype=np.float64)
        univ_tranche_navs = np.ones((hold_steps, num_dates + 1), dtype=np.float64)
        tranche_invested = np.zeros((hold_steps, num_dates), dtype=bool)

        for k in range(hold_steps):
            is_inv = False
            for t in range(num_dates):
                tranche_navs[k, t + 1] = tranche_navs[k, t]
                long_tranche_navs[k, t + 1] = long_tranche_navs[k, t]
                short_tranche_navs[k, t + 1] = short_tranche_navs[k, t]
                bench_tranche_navs[k, t + 1] = bench_tranche_navs[k, t]
                univ_tranche_navs[k, t + 1] = univ_tranche_navs[k, t]
                if t >= k and (t - k) % hold_steps == 0:
                    is_inv = bool(daily_active[t])
                    r_act = daily_actual_ret[t]
                    r_bch = primary_bench_step_ret[t]
                    r_uni = daily_univ_ret[t]
                    tranche_navs[k, t + 1] = tranche_navs[k, t] * max(0.0, 1.0 + r_act)
                    if eff_long_k > 0 and daily_long_active[t]:
                        long_tranche_navs[k, t + 1] = long_tranche_navs[k, t] * max(0.0, 1.0 + daily_long_ret[t])
                    if eff_short_k > 0 and daily_short_active[t]:
                        short_tranche_navs[k, t + 1] = short_tranche_navs[k, t] * max(0.0, 1.0 + daily_short_ret[t])
                    bench_tranche_navs[k, t + 1] = bench_tranche_navs[k, t] * max(0.0, 1.0 + r_bch)
                    univ_tranche_navs[k, t + 1] = univ_tranche_navs[k, t] * max(0.0, 1.0 + r_uni)
                tranche_invested[k, t] = is_inv

        # Portfolio & benchmark NAVs across all staggered tranches
        portfolio_nav = np.mean(tranche_navs, axis=0)  # Length num_dates + 1
        long_leg_nav = np.mean(long_tranche_navs, axis=0)
        short_leg_nav = np.mean(short_tranche_navs, axis=0)
        benchmark_nav = np.mean(bench_tranche_navs, axis=0)
        universe_nav = np.mean(univ_tranche_navs, axis=0)

        comp_actual_return = float(portfolio_nav[-1] - 1.0)
        comp_long_return = float(long_leg_nav[-1] - 1.0) if eff_long_k > 0 else 0.0
        comp_short_return = float(short_leg_nav[-1] - 1.0) if eff_short_k > 0 else 0.0
        comp_bench_return = float(benchmark_nav[-1] - 1.0)
        comp_univ_return = float(universe_nav[-1] - 1.0)
        excess_return = comp_actual_return - comp_bench_return
        excess_return_univ = comp_actual_return - comp_univ_return

        active_count = int(np.sum(daily_active))
        long_active_count = int(np.sum(daily_long_active))
        short_active_count = int(np.sum(daily_short_active))
        win_rate = float(np.mean(daily_actual_ret[daily_active] > 0.0)) if active_count > 0 else 0.0
        long_win_rate = float(np.mean(daily_long_ret[daily_long_active] > 0.0)) if long_active_count > 0 else 0.0
        short_win_rate = float(np.mean(daily_short_ret[daily_short_active] > 0.0)) if short_active_count > 0 else 0.0

        # Daily staggered portfolio & benchmark returns
        port_daily_ret = np.diff(portfolio_nav) / np.maximum(1e-8, portfolio_nav[:-1])
        bench_daily_ret = np.diff(benchmark_nav) / np.maximum(1e-8, benchmark_nav[:-1])

        rp_ex = port_daily_ret - rf_daily
        rm_ex = bench_daily_ret - rf_daily

        ddof = 1 if num_dates >= 2 else 0
        mean_rp_ex = float(np.mean(rp_ex)) if num_dates > 0 else 0.0
        mean_rm_ex = float(np.mean(rm_ex)) if num_dates > 0 else 0.0
        std_rp_ex = float(np.std(rp_ex, ddof=ddof)) if num_dates > 0 else 0.0
        std_rm_ex = float(np.std(rm_ex, ddof=ddof)) if num_dates > 0 else 0.0

        # Overlap-adjusted annualization: each day 1/hold_steps tranche steps by an m-day
        # return, shrinking daily NAV std by 1/sqrt(hold_steps) while preserving daily mean.
        ann_factor = math.sqrt(252.0 / float(hold_steps))

        sharpe = float(ann_factor * mean_rp_ex / std_rp_ex) if std_rp_ex > 1e-8 else 0.0
        benchmark_sharpe = float(ann_factor * mean_rm_ex / std_rm_ex) if std_rm_ex > 1e-8 else 0.0

        downside_ret = np.minimum(0.0, rp_ex)
        downside_std = float(np.sqrt(np.mean(downside_ret ** 2))) if num_dates > 0 else 0.0
        sortino = float(ann_factor * mean_rp_ex / downside_std) if downside_std > 1e-8 else 0.0

        # CAPM OLS Factor Regression: R_p - r_f = alpha_d + beta * (R_m - r_f) + eps
        beta = 0.0
        beta_active = 0.0
        alpha_daily = mean_rp_ex
        alpha_t_stat = 0.0
        r_squared = 0.0

        if num_dates >= 3:
            var_m = float(np.var(rm_ex, ddof=1))
            if var_m > 1e-12:
                cov_pm = float(np.cov(rp_ex, rm_ex, ddof=1)[0, 1])
                beta = cov_pm / var_m
                alpha_daily = mean_rp_ex - beta * mean_rm_ex
                if std_rp_ex > 1e-10 and std_rm_ex > 1e-10:
                    corr = float(np.corrcoef(rp_ex, rm_ex)[0, 1])
                    if math.isfinite(corr):
                        r_squared = max(0.0, min(1.0, corr * corr))

                resid = rp_ex - (alpha_daily + beta * rm_ex)
                dof = max(1, num_dates - 2)
                s2 = float(np.sum(resid ** 2) / dof)
                ssx = float(np.sum((rm_ex - mean_rm_ex) ** 2))
                if s2 > 1e-16 and ssx > 1e-12:
                    # s2_eff = s2 * hold_steps, ssx_eff = ssx * hold_steps
                    se_alpha = math.sqrt(
                        s2 * (float(hold_steps) / num_dates + (mean_rm_ex ** 2) / ssx)
                    )
                    if se_alpha > 1e-12:
                        alpha_t_stat = float(alpha_daily / se_alpha)

            any_invested_mask = np.any(tranche_invested, axis=0)
            if int(np.sum(any_invested_mask)) >= 3:
                rm_act = rm_ex[any_invested_mask]
                rp_act = rp_ex[any_invested_mask]
                var_m_act = float(np.var(rm_act, ddof=1))
                if var_m_act > 1e-12:
                    beta_active = float(np.cov(rp_act, rm_act, ddof=1)[0, 1] / var_m_act)
            else:
                beta_active = beta

        safe_a_d = max(-0.50, min(0.50, alpha_daily))
        alpha_period = float((1.0 + safe_a_d) ** max(1, num_dates) - 1.0)
        alpha_annualized = float((1.0 + safe_a_d) ** 252.0 - 1.0)

        # Information Ratio vs primary benchmark
        active_diff = port_daily_ret - bench_daily_ret
        te_d = float(np.std(active_diff, ddof=ddof)) if num_dates > 0 else 0.0
        information_ratio = (
            float(ann_factor * float(np.mean(active_diff)) / te_d)
            if te_d > 1e-8 and num_dates > 0
            else 0.0
        )

        # Max Drawdown, Drawdown Curve & Calmar Ratio
        running_peak = np.maximum.accumulate(portfolio_nav)
        drawdown = (running_peak - portfolio_nav) / np.maximum(1e-8, running_peak)
        max_drawdown = float(np.max(drawdown)) if len(drawdown) else 0.0

        annualized_return = (
            float((max(1e-4, float(portfolio_nav[-1])) ** (252.0 / max(1, num_dates))) - 1.0)
            if num_dates > 0
            else 0.0
        )
        calmar = float(annualized_return / max_drawdown) if max_drawdown > 1e-5 else 0.0

        # Up / Down Market Capture Ratios
        up_mask = bench_daily_ret > 1e-6
        down_mask = bench_daily_ret < -1e-6
        up_capture = (
            float(np.mean(port_daily_ret[up_mask]) / np.mean(bench_daily_ret[up_mask]))
            if np.any(up_mask) and abs(float(np.mean(bench_daily_ret[up_mask]))) > 1e-8
            else 1.0
        )
        down_capture = (
            float(np.mean(port_daily_ret[down_mask]) / np.mean(bench_daily_ret[down_mask]))
            if np.any(down_mask) and abs(float(np.mean(bench_daily_ret[down_mask]))) > 1e-8
            else 1.0
        )

        curve_dates = ["Start"] + sorted_dates if num_dates > 0 else ["Start"]

        results[f"{m}d"] = {
            "milestone": m,
            "benchmark_ticker": "SPY" if has_spy_benchmark else "UNIVERSE_EW",
            "risk_free_rate": round(rf_ann, 5),
            "ranking_mode": ranking_mode,
            "position_mode": position_mode,
            "long_k": eff_long_k,
            "short_k": eff_short_k,
            "long_weight": round(long_w, 4),
            "short_weight": round(short_w, 4),
            "short_borrow_rate": round(eff_borrow, 5),
            "dates": sorted_dates,
            "curve_dates": curve_dates,
            "portfolio_nav": [round(float(v), 5) for v in portfolio_nav],
            "long_leg_nav": [round(float(v), 5) for v in long_leg_nav] if eff_long_k > 0 else [],
            "short_leg_nav": [round(float(v), 5) for v in short_leg_nav] if eff_short_k > 0 else [],
            "benchmark_nav": [round(float(v), 5) for v in benchmark_nav],
            "spy_nav": [round(float(v), 5) for v in benchmark_nav] if has_spy_benchmark else [],
            "universe_nav": [round(float(v), 5) for v in universe_nav],
            "drawdown_curve": [round(float(v), 5) for v in drawdown],
            "actual_return": round(comp_actual_return, 5),
            "long_leg_return": round(comp_long_return, 5),
            "short_leg_return": round(comp_short_return, 5),
            "annualized_return": round(annualized_return, 5),
            "benchmark_return": round(comp_bench_return, 5),
            "universe_return": round(comp_univ_return, 5),
            "excess_return": round(excess_return, 5),
            "excess_return_universe": round(excess_return_univ, 5),
            "alpha": round(alpha_period, 5),
            "alpha_annualized": round(alpha_annualized, 5),
            "alpha_daily": round(alpha_daily, 6),
            "alpha_t_stat": round(alpha_t_stat, 3),
            "beta": round(beta, 4),
            "beta_active": round(beta_active, 4),
            "r_squared": round(r_squared, 4),
            "win_rate": round(win_rate, 4),
            "long_win_rate": round(long_win_rate, 4),
            "short_win_rate": round(short_win_rate, 4),
            "active_days": active_count,
            "long_active_days": long_active_count,
            "short_active_days": short_active_count,
            "total_days": num_dates,
            "max_drawdown": round(max_drawdown, 5),
            "sharpe": round(sharpe, 4),
            "benchmark_sharpe": round(benchmark_sharpe, 4),
            "information_ratio": round(information_ratio, 4),
            "sortino": round(sortino, 4),
            "calmar": round(calmar, 4),
            "up_capture": round(up_capture, 4),
            "down_capture": round(down_capture, 4),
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
    """Vectorized pinball loss with non-finite masking."""
    y_exp = y[:, :, None]
    valid = np.isfinite(y_exp) & np.isfinite(p)
    if not np.any(valid):
        return float("nan")
    err = np.where(valid, y_exp - p, 0.0)
    loss = np.maximum(q_arr * err, (q_arr - 1.0) * err)
    return float(np.mean(loss[valid]))


def _compute_fast_mean_ic(p: np.ndarray, y: np.ndarray, med_idx: int) -> float:
    """Mean Pearson IC across horizons with non-finite masking."""
    y_med = p[:, :, med_idx]
    num_horizons = y.shape[1]
    ics: List[float] = []
    for h in range(num_horizons):
        pm = y_med[:, h]
        ym = y[:, h]
        valid = np.isfinite(pm) & np.isfinite(ym)
        if int(np.sum(valid)) >= 2:
            pm_v = pm[valid]
            ym_v = ym[valid]
            std_p = np.std(pm_v)
            std_y = np.std(ym_v)
            if std_p > 1e-8 and std_y > 1e-8:
                r = np.corrcoef(pm_v, ym_v)[0, 1]
                ics.append(float(r) if math.isfinite(r) else 0.0)
            else:
                ics.append(0.0)
        else:
            ics.append(0.0)
    return float(np.mean(ics)) if ics else 0.0


def _compute_fast_calib_mae(p: np.ndarray, y: np.ndarray, quantiles: List[float]) -> float:
    """Calibration MAE across 80%, 50%, and 90% confidence bands with non-finite masking."""
    q_list = [round(float(q), 3) for q in quantiles]
    errors: List[float] = []

    for q_lo, q_hi, target_cov in ((0.10, 0.90, 0.80), (0.25, 0.75, 0.50), (0.05, 0.95, 0.90)):
        if q_lo in q_list and q_hi in q_list:
            i_lo = q_list.index(q_lo)
            i_hi = q_list.index(q_hi)
            p_lo = p[:, :, i_lo]
            p_hi = p[:, :, i_hi]
            valid = np.isfinite(y) & np.isfinite(p_lo) & np.isfinite(p_hi)
            if np.any(valid):
                cov = float(np.mean((y[valid] >= p_lo[valid]) & (y[valid] <= p_hi[valid])))
                errors.append(abs(cov - target_cov))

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
    long_k: Optional[int] = None,
    short_k: int = 0,
    short_borrow_rate: float = DEFAULT_SHORT_BORROW_RATE,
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
            long_k=long_k,
            short_k=short_k,
            short_borrow_rate=short_borrow_rate,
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
    long_k: Optional[int] = None,
    short_k: int = 0,
    short_borrow_rate: float = DEFAULT_SHORT_BORROW_RATE,
) -> np.ndarray:
    """Fits weights on probability simplex using grid warm-starts + projected refinement (<50ms)."""
    M = len(member_preds)
    if M == 0:
        raise ValueError("member_preds cannot be empty.")
    if M == 1:
        return np.array([1.0], dtype=np.float64)

    q_arr = np.array(quantiles, dtype=np.float64)
    med_idx = resolve_quantile_index(quantiles, 0.50)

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
    found_finite = False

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
            long_k=long_k,
            short_k=short_k,
            short_borrow_rate=short_borrow_rate,
        )
        if math.isfinite(score) and (not found_finite or score > best_score):
            found_finite = True
            best_score = score
            best_w = cand

    if not found_finite:
        logger.warning(
            "_fit_simplex_weights: all %d candidate evaluations returned non-finite scores "
            "(mode=%s); falling back to uniform weights.",
            len(candidates),
            mode,
        )
        return candidates[0]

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
                    long_k=long_k,
                    short_k=short_k,
                    short_borrow_rate=short_borrow_rate,
                )
                if math.isfinite(sc) and sc > best_score + 1e-6:
                    best_score = sc
                    curr_w = trial
                    improved = True
        step_size *= 0.70
        if not improved and step_size < 0.01:
            break

    return curr_w


def _fit_ic_weights(
    member_preds: List[np.ndarray],
    targets: np.ndarray,
    milestones: List[int],
    med_idx: int,
    member_milestones: Optional[List[List[int]]] = None,
) -> np.ndarray:
    """Computes positive-clamped mean-IC weights across ensemble members."""
    if len(member_preds) == 0:
        raise ValueError("member_preds cannot be empty.")
    ics = [
        _member_mean_ic(
            p,
            member_milestones[i] if member_milestones else None,
            targets,
            milestones,
            med_idx,
        )
        for i, p in enumerate(member_preds)
    ]
    ic_pos = np.maximum(0.001, np.array(ics, dtype=np.float64))
    return ic_pos / np.sum(ic_pos)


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
    long_k: Optional[int] = None,
    short_k: int = 0,
    short_borrow_rate: float = DEFAULT_SHORT_BORROW_RATE,
    member_quantiles: Optional[List[List[float]]] = None,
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
          - oof_blended: np.ndarray [N, H, Q] row-aligned out-of-fold blended predictions
          - oof_row_weights: np.ndarray [N, M] per-row weights used to construct oof_blended
          - oof_valid_mask: np.ndarray [N] bool mask of rows produced strictly out-of-fold
          - weights_are_fitted: bool whether weights were fitted from targets
          - oof_is_strictly_oos: bool whether oof_blended is strictly out-of-sample for all rows
    """
    M = len(member_preds)
    if M == 0:
        raise ValueError("member_preds cannot be empty.")
    if not milestones:
        raise ValueError("milestones cannot be empty.")
    if member_quantiles is not None:
        if len(member_quantiles) != M:
            raise ValueError(f"Expected {M} member_quantiles lists, got {len(member_quantiles)}")
        member_preds = [
            align_quantiles_to_grid(p, mq, quantiles)
            for p, mq in zip(member_preds, member_quantiles)
        ]
    else:
        q_sizes = [p.shape[-1] for p in member_preds]
        if any(q != len(quantiles) for q in q_sizes):
            raise ValueError(
                f"Member quantile counts {q_sizes} do not match target quantiles length {len(quantiles)}; pass `member_quantiles`."
            )
    N = len(targets)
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
            "oof_blended": blended,
            "oof_row_weights": np.tile(np.asarray([1.0], dtype=np.float64), (N, 1)),
            "oof_valid_mask": np.ones(N, dtype=bool),
            "weights_are_fitted": False,
            "oof_is_strictly_oos": True,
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
            "oof_blended": blended,
            "oof_row_weights": np.tile(final_w, (N, 1)),
            "oof_valid_mask": np.ones(N, dtype=bool),
            "weights_are_fitted": False,
            "oof_is_strictly_oos": True,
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
            "oof_blended": blended,
            "oof_row_weights": np.tile(final_w, (N, 1)),
            "oof_valid_mask": np.ones(N, dtype=bool),
            "weights_are_fitted": False,
            "oof_is_strictly_oos": True,
        }

    # Purged K-Fold Cross-Validation across unique sorted dates (including ic_weighted)
    Q = member_preds[0].shape[-1]
    med_idx = resolve_quantile_index(quantiles, 0.50)

    def _fit_mode(
        m_preds: List[np.ndarray],
        y_t: np.ndarray,
        d_t: np.ndarray,
    ) -> np.ndarray:
        if mode == "ic_weighted":
            return _fit_ic_weights(m_preds, y_t, milestones, med_idx, member_milestones)
        return _fit_simplex_weights(
            member_preds=m_preds,
            targets=y_t,
            dates=d_t,
            quantiles=quantiles,
            milestones=milestones,
            mode=mode,
            shrinkage_lambda=shrinkage_lambda,
            top_k=top_k,
            member_milestones=member_milestones,
            long_k=long_k,
            short_k=short_k,
            short_borrow_rate=short_borrow_rate,
        )

    dates_str = np.array([str(d)[:10] for d in dates])
    unique_dates = np.sort(np.unique(dates_str))
    num_unique_dates = len(unique_dates)

    if num_unique_dates < 2:
        if N == 0:
            final_weights = np.ones(M, dtype=np.float64) / float(M)
            weights_fitted = False
        else:
            final_weights = _fit_mode(member_preds, targets, dates_str)
            weights_fitted = True
        in_sample_blended, _ = blend_aligned_quantiles(
            member_preds=member_preds,
            weights=list(final_weights),
            member_milestones=member_milestones,
            target_milestones=milestones,
        )
        return {
            "weights": [round(float(x), 5) for x in final_weights],
            "equal_weights": equal_weights,
            "mode": mode,
            "oos_metrics": {},
            "fold_weights": [],
            "oof_blended": in_sample_blended,
            "oof_row_weights": np.tile(np.asarray(final_weights, dtype=np.float64), (N, 1)),
            "oof_valid_mask": np.zeros(N, dtype=bool),
            "weights_are_fitted": weights_fitted,
            "oof_is_strictly_oos": False,
        }

    embargo = max(1, max(milestones))
    actual_folds = min(
        num_unique_dates,
        min(max(2, n_folds), max(2, num_unique_dates // max(1, embargo + 2))),
    )

    oof_blended = np.full((N, len(milestones), Q), np.nan, dtype=np.float64)
    oof_row_weights = np.zeros((N, M), dtype=np.float64)
    oof_valid_mask = np.zeros(N, dtype=bool)
    fold_weights: List[List[float]] = []
    n_fitted_folds = 0
    n_fallback_folds = 0

    date_splits = [sp for sp in np.array_split(unique_dates, actual_folds) if len(sp) > 0]

    for sp in date_splits:
        val_d_set = set(sp)
        val_start_date = sp[0]
        val_end_date = sp[-1]

        val_start_pos = int(np.where(unique_dates == val_start_date)[0][0])
        val_end_pos = int(np.where(unique_dates == val_end_date)[0][0])

        # Purge train dates within embargo before val_start or after val_end
        purge_start = max(0, val_start_pos - embargo)
        purge_end = min(num_unique_dates - 1, val_end_pos + embargo)
        purged_dates_set = set(unique_dates[purge_start : purge_end + 1])

        train_mask = np.array([d not in purged_dates_set for d in dates_str])
        val_mask = np.array([d in val_d_set for d in dates_str])

        if np.sum(train_mask) < 20 or np.sum(val_mask) < 5:
            # Fallback if split has too few samples (leak-free equal weights)
            fold_w = np.ones(M, dtype=np.float64) / M
            n_fallback_folds += 1
        else:
            fold_w = _fit_mode(
                [p[train_mask] for p in member_preds],
                targets[train_mask],
                dates_str[train_mask],
            )
            n_fitted_folds += 1

        fold_weights.append([round(float(x), 5) for x in fold_w])

        # Generate out-of-fold blended predictions on validation fold
        if np.any(val_mask):
            val_member_preds = [p[val_mask] for p in member_preds]
            blended_val, _ = blend_aligned_quantiles(
                member_preds=val_member_preds,
                weights=list(fold_w),
                member_milestones=member_milestones,
                target_milestones=milestones,
            )
            oof_blended[val_mask] = blended_val
            oof_row_weights[val_mask] = fold_w
            oof_valid_mask[val_mask] = True

    # Compute honest OOS metrics on row-aligned out-of-fold predictions
    oos_metrics: Dict[str, Any] = {}
    if np.any(oof_valid_mask) and compute_quantile_metrics is not None:
        try:
            oos_metrics = compute_quantile_metrics(
                y_pred=oof_blended[oof_valid_mask],
                y_true=targets[oof_valid_mask],
                quantiles=quantiles,
                milestones=milestones,
                dates=dates_str[oof_valid_mask],
                backtest_top_k=top_k,
            )
        except Exception as exc:
            logger.debug("Failed computing full OOS metrics: %s", exc)

    # Fit final production weights on full dates dataset
    final_weights = _fit_mode(member_preds, targets, dates_str)

    if n_fitted_folds == 0:
        logger.warning(
            "optimize_ensemble_weights: all %d CV folds fell back to equal weights "
            "(num_unique_dates=%d, embargo=%d); marking oof_is_strictly_oos=False.",
            n_fallback_folds,
            num_unique_dates,
            embargo,
        )

    return {
        "weights": [round(float(x), 5) for x in final_weights],
        "equal_weights": equal_weights,
        "mode": mode,
        "oos_metrics": oos_metrics,
        "fold_weights": fold_weights,
        "oof_blended": oof_blended,
        "oof_row_weights": oof_row_weights,
        "oof_valid_mask": oof_valid_mask,
        "weights_are_fitted": True,
        "oof_is_strictly_oos": bool(oof_valid_mask.all() and n_fitted_folds > 0),
        "cv_fitted_folds": n_fitted_folds,
        "cv_fallback_folds": n_fallback_folds,
    }
