"""Per-Ticker Backtest Accuracy & Diagnostics Engine for Stock_app.

Computes statistically regularized per-ticker accuracy metrics (Spearman & Pearson
time-series IC, Empirical-Bayes shrunk IC, overlap-adjusted effective sample size
and t-statistics, raw & balanced directional hit rate, hit-rate lift, sign bias,
MAE, mean bias, 80% cone coverage, and Top-K portfolio pick attribution), cohort
breakdowns (sector, region, universe, realized volatility terciles), executive
accurate-vs-inaccurate summaries, and side-by-side Model-vs-Model / Ensemble
attribution comparisons.
"""

from __future__ import annotations

import csv
import inspect
import io
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from stock_app.optimizer import (
    DEFAULT_SHORT_BORROW_RATE,
    compute_backtest_ranking_scores,
    compute_short_ranking_scores,
    normalize_book_sizing,
    resolve_quantile_index,
)
from stock_app.serialization import sanitize_for_json

# Empirical-Bayes prior strength cap (in effective non-overlapping samples)
DEFAULT_SHRINKAGE_K0: float = 15.0

# Synthetic placeholder tickers generated when evaluation arrays lack real symbols (e.g. slot0, id123).
# Matched strictly against raw pre-uppercased strings so real tickers like S&P 500 "IDXX" are never dropped.
_SYNTHETIC_TICKER_RE = re.compile(r"^(?:slot|id)\d+$")
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

# Heuristic universe/suffix -> region mapping when store metadata omits region
_APAC_UNIVERSES = {"nikkei225", "kospi200", "hangseng", "hsi", "asx200", "nifty50", "taiex"}
_EMEA_UNIVERSES = {"ftse100", "dax40", "cac40", "smi20", "euro_leaders", "stoxx50", "aex", "ibex35"}
_AMER_UNIVERSES = {"sp500", "nasdaq100", "us_extended", "russell2000", "dow30", "tsx60"}
_APAC_SUFFIXES = (".T", ".KS", ".KQ", ".HK", ".AX", ".SI", ".TW", ".NS", ".BO", ".SS", ".SZ")
_EMEA_SUFFIXES = (".L", ".DE", ".PA", ".SW", ".AS", ".MI", ".MC", ".ST", ".OL", ".CO", ".HE", ".BR", ".IR", ".VI")


def infer_ticker_region(ticker: str, universe: str = "", explicit_region: str = "") -> str:
    """Infers trading region (AMER / EMEA / APAC) from explicit metadata, universe, or suffix."""
    reg = str(explicit_region or "").strip().upper()
    if reg in ("AMER", "EMEA", "APAC"):
        return reg

    uni_low = str(universe or "").strip().lower()
    if uni_low:
        for tok in _APAC_UNIVERSES:
            if tok in uni_low:
                return "APAC"
        for tok in _EMEA_UNIVERSES:
            if tok in uni_low:
                return "EMEA"
        for tok in _AMER_UNIVERSES:
            if tok in uni_low:
                return "AMER"

    sym = str(ticker or "").strip().upper()
    for suf in _APAC_SUFFIXES:
        if sym.endswith(suf):
            return "APAC"
    for suf in _EMEA_SUFFIXES:
        if sym.endswith(suf):
            return "EMEA"
    return "AMER"


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Computes average ranks (1-based) for tie-aware Spearman correlation without SciPy."""
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Computes Pearson correlation returning None if < 3 samples or zero variance."""
    if len(x) < 3 or len(y) < 3:
        return None
    xm = x - float(np.mean(x))
    ym = y - float(np.mean(y))
    denom = float(np.sqrt(np.dot(xm, xm) * np.dot(ym, ym)))
    if not math.isfinite(denom) or denom <= 1e-12:
        return None
    r = float(np.dot(xm, ym) / denom)
    if not math.isfinite(r):
        return None
    return max(-1.0, min(1.0, r))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Computes tie-aware Spearman rank correlation returning None if < 3 samples or constant."""
    if len(x) < 3 or len(y) < 3:
        return None
    return _safe_pearson(_average_ranks(x), _average_ranks(y))


def _overlap_t_stat(ic_val: Optional[float], n_eff: float) -> Optional[float]:
    """Computes overlap-adjusted correlation t-statistic using effective sample size n_eff."""
    if ic_val is None or not math.isfinite(ic_val) or not math.isfinite(n_eff) or n_eff < 3.0:
        return None
    r2 = min(0.999999, ic_val * ic_val)
    df = float(n_eff) - 2.0
    t_val = float(ic_val) * math.sqrt(df / max(1e-9, 1.0 - r2))
    return t_val if math.isfinite(t_val) else None


def _extract_quantile_slice(
    yp_h: np.ndarray,
    q_list: List[float],
    target_q: float,
    tol: float = 1e-3,
) -> Optional[np.ndarray]:
    """Returns exact (within tol) or linearly interpolated predictions for target_q,
    or None if target_q is neither matched nor bracketed by q_list.
    """
    if not q_list or yp_h.shape[1] != len(q_list):
        return None
    best_idx = min(range(len(q_list)), key=lambda i: abs(q_list[i] - target_q))
    if abs(q_list[best_idx] - target_q) <= tol:
        return yp_h[:, best_idx]

    q_order = sorted(range(len(q_list)), key=lambda i: q_list[i])
    lo_idx: Optional[int] = None
    hi_idx: Optional[int] = None
    for idx in q_order:
        qv = q_list[idx]
        if qv < target_q:
            lo_idx = idx
        elif qv > target_q and hi_idx is None:
            hi_idx = idx
    if lo_idx is None or hi_idx is None:
        return None
    q_lo, q_hi = q_list[lo_idx], q_list[hi_idx]
    span = q_hi - q_lo
    if span <= 1e-9:
        return None
    alpha = (target_q - q_lo) / span
    return (1.0 - alpha) * yp_h[:, lo_idx] + alpha * yp_h[:, hi_idx]


def _compute_daily_topk_attribution(
    yp: np.ndarray,
    yt: np.ndarray,
    dates_str: List[str],
    tickers_str: List[str],
    quantiles: List[float],
    milestones: List[int],
    ranking_mode: str = "q50",
    top_k: int = 5,
    long_k: Optional[int] = None,
    short_k: int = 0,
    short_borrow_rate: float = DEFAULT_SHORT_BORROW_RATE,
    hit_rates: Optional[np.ndarray] = None,
    sign_consistency: Optional[np.ndarray] = None,
    short_hit_rates: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Replays daily Top-K long/short selection (exact parity with optimizer.py) to attribute
    picks, pick win rate, average realized pick return, and tranche-scaled PnL contribution
    to every individual ticker per horizon.
    """
    N, H, _Q = yp.shape
    eff_long_k, eff_short_k, _pos_mode, long_w, short_w, eff_borrow = normalize_book_sizing(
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

    date_to_indices: Dict[str, List[int]] = {}
    for idx, d_str in enumerate(dates_str):
        date_to_indices.setdefault(d_str, []).append(idx)
    sorted_dates = sorted(date_to_indices.keys())
    date_index_arrays = [np.array(date_to_indices[d], dtype=np.int64) for d in sorted_dates]

    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for h in range(H):
        m = int(milestones[h])
        h_key = f"{m}d"
        hold_steps = max(1, m)
        borrow_days = max(0, m)
        borrow_step = (
            eff_borrow * (float(borrow_days) / 252.0)
            if (eff_short_k > 0 and borrow_days > 0)
            else 0.0
        )
        per_tick: Dict[str, Dict[str, float]] = {}

        def _ensure(sym: str) -> Dict[str, float]:
            rec = per_tick.get(sym)
            if rec is None:
                rec = {
                    "topk_long_picks": 0.0,
                    "topk_short_picks": 0.0,
                    "topk_picks": 0.0,
                    "topk_wins": 0.0,
                    "topk_ret_sum": 0.0,
                    "topk_pnl_contrib": 0.0,
                }
                per_tick[sym] = rec
            return rec

        for idx_arr in date_index_arrays:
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

            valid_global_idx = idx_arr[valid_mask]
            sc_v = sc_t[valid_mask]
            pg_v = pg_t[valid_mask] & np.isfinite(sc_v)
            y_v = np.clip(y_t[valid_mask], -10.0, 10.0)

            if eff_long_k > 0 and np.any(pg_v):
                pos_local = np.where(pg_v)[0]
                sc_pos = sc_v[pos_local]
                k_take = min(eff_long_k, len(sc_pos))
                top_sub = np.argsort(sc_pos)[::-1][:k_take]
                slot_scale = (long_w / float(k_take)) / float(hold_steps)
                for sub_i in top_sub:
                    loc_i = int(pos_local[int(sub_i)])
                    g_i = int(valid_global_idx[loc_i])
                    sym = tickers_str[g_i]
                    ret_simple = float(np.expm1(y_v[loc_i]))
                    rec = _ensure(sym)
                    rec["topk_long_picks"] += 1.0
                    rec["topk_picks"] += 1.0
                    if ret_simple > 0.0:
                        rec["topk_wins"] += 1.0
                    rec["topk_ret_sum"] += ret_simple
                    rec["topk_pnl_contrib"] += ret_simple * slot_scale

            if eff_short_k > 0 and ssc_t is not None and neg_gate_all is not None:
                ssc_v = ssc_t[valid_mask]
                ng_v = neg_gate_all[idx_arr, h][valid_mask] & np.isfinite(ssc_v)
                if np.any(ng_v):
                    neg_local = np.where(ng_v)[0]
                    ssc_neg = ssc_v[neg_local]
                    k_short = min(eff_short_k, len(ssc_neg))
                    short_sub = np.argsort(ssc_neg)[::-1][:k_short]
                    slot_scale = (short_w / float(k_short)) / float(hold_steps)
                    for sub_i in short_sub:
                        loc_i = int(neg_local[int(sub_i)])
                        g_i = int(valid_global_idx[loc_i])
                        sym = tickers_str[g_i]
                        ret_short = float(-np.expm1(y_v[loc_i])) - borrow_step
                        rec = _ensure(sym)
                        rec["topk_short_picks"] += 1.0
                        rec["topk_picks"] += 1.0
                        if ret_short > 0.0:
                            rec["topk_wins"] += 1.0
                        rec["topk_ret_sum"] += ret_short
                        rec["topk_pnl_contrib"] += ret_short * slot_scale

        out[h_key] = per_tick
    return out


def _classify_accuracy_tier(
    n_obs: int,
    min_obs: int,
    ic_shrunk: Optional[float],
    ic_t_stat: Optional[float],
    dir_hit_rate: Optional[float],
    balanced_hit_rate: Optional[float],
    ts_ic_spearman: Optional[float] = None,
    hit_rate_lift: Optional[float] = None,
) -> str:
    """Classifies a ticker into strong / neutral / weak / insufficient.

    Enforces raw IC sign consistency so negative-IC tickers are never labeled 'strong'
    and positive-IC tickers are never labeled 'weak', and requires directional skill
    beyond constant-sign drift (balanced_hit_rate > 0.50 or hit_rate_lift > 0.0) for 'strong'.
    """
    if (
        n_obs < min_obs
        or ic_shrunk is None
        or dir_hit_rate is None
        or not math.isfinite(float(ic_shrunk))
        or not math.isfinite(float(dir_hit_rate))
    ):
        return "insufficient"

    ic_s = float(ic_shrunk)
    dir_hr = float(dir_hit_rate)
    raw_ic = float(ts_ic_spearman) if (ts_ic_spearman is not None and math.isfinite(float(ts_ic_spearman))) else ic_s
    bal_val = (
        float(balanced_hit_rate)
        if (balanced_hit_rate is not None and math.isfinite(float(balanced_hit_rate)))
        else None
    )
    lift_val = (
        float(hit_rate_lift)
        if (hit_rate_lift is not None and math.isfinite(float(hit_rate_lift)))
        else None
    )
    t_val = float(ic_t_stat) if (ic_t_stat is not None and math.isfinite(float(ic_t_stat))) else None

    has_dir_skill = (bal_val is not None and bal_val > 0.50) or (lift_val is not None and lift_val > 0.0)
    if raw_ic > 0.0 and has_dir_skill:
        if (ic_s >= 0.05 and dir_hr >= 0.53) or (
            ic_s > 0.0 and t_val is not None and t_val >= 1.25 and (bal_val is None or bal_val >= 0.52)
        ):
            return "strong"

    bal_for_weak = bal_val if bal_val is not None else dir_hr
    if raw_ic < 0.0:
        if (ic_s <= -0.04) or (dir_hr <= 0.45 and ic_s < 0.0) or (
            t_val is not None and t_val <= -1.25 and bal_for_weak <= 0.48
        ):
            return "weak"

    return "neutral"


def reclassify_rows_for_min_obs(
    rows: List[Dict[str, Any]],
    min_obs: int,
) -> List[Dict[str, Any]]:
    """Returns shallow copies of diagnostic rows with accuracy_tier recomputed against min_obs."""
    eff_min = max(0, int(min_obs))
    out: List[Dict[str, Any]] = []
    for r in rows:
        row_copy = dict(r)
        row_copy["accuracy_tier"] = _classify_accuracy_tier(
            n_obs=int(row_copy.get("n_obs") or 0),
            min_obs=eff_min,
            ic_shrunk=row_copy.get("ic_shrunk"),
            ic_t_stat=row_copy.get("ic_t_stat"),
            dir_hit_rate=row_copy.get("dir_hit_rate"),
            balanced_hit_rate=row_copy.get("balanced_hit_rate"),
            ts_ic_spearman=row_copy.get("ts_ic_spearman"),
            hit_rate_lift=row_copy.get("hit_rate_lift"),
        )
        out.append(row_copy)
    return out


def _aggregate_cohorts(
    rows: List[Dict[str, Any]],
    group_key: str,
    min_obs: int,
) -> List[Dict[str, Any]]:
    """Aggregates per-ticker rows by a structural cohort key (sector, region, universe, vol_bucket)."""
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        label = str(r.get(group_key) or "Unknown").strip() or "Unknown"
        buckets.setdefault(label, []).append(r)

    result: List[Dict[str, Any]] = []
    for label, members in buckets.items():
        qualified = [m for m in members if int(m.get("n_obs") or 0) >= min_obs]
        pool = qualified if qualified else members
        ics = [float(m["ts_ic_spearman"]) for m in pool if m.get("ts_ic_spearman") is not None]
        p_ics = [float(m["ts_ic_pearson"]) for m in pool if m.get("ts_ic_pearson") is not None]
        shrunk_ics = [float(m["ic_shrunk"]) for m in pool if m.get("ic_shrunk") is not None]
        hrs = [float(m["dir_hit_rate"]) for m in pool if m.get("dir_hit_rate") is not None]
        bhrs = [float(m["balanced_hit_rate"]) for m in pool if m.get("balanced_hit_rate") is not None]
        covs = [float(m["cov_80"]) for m in pool if m.get("cov_80") is not None]
        maes = [float(m["mae"]) for m in pool if m.get("mae") is not None]
        biases = [float(m["sign_bias"]) for m in pool if m.get("sign_bias") is not None]

        topk_picks = int(sum(int(m.get("topk_picks") or 0) for m in members))
        topk_pnl = float(sum(float(m.get("topk_pnl_contrib") or 0.0) for m in members))
        n_strong = sum(1 for m in members if m.get("accuracy_tier") == "strong")
        n_weak = sum(1 for m in members if m.get("accuracy_tier") == "weak")

        result.append(
            {
                "group": label,
                "ticker_count": len(members),
                "qualified_count": len(qualified),
                "mean_ic_spearman": round(float(np.mean(ics)), 4) if ics else None,
                "median_ic_spearman": round(float(np.median(ics)), 4) if ics else None,
                "mean_ic_pearson": round(float(np.mean(p_ics)), 4) if p_ics else None,
                "mean_ic_shrunk": round(float(np.mean(shrunk_ics)), 4) if shrunk_ics else None,
                "mean_dir_hit_rate": round(float(np.mean(hrs)), 4) if hrs else None,
                "mean_balanced_hit_rate": round(float(np.mean(bhrs)), 4) if bhrs else None,
                "mean_cov_80": round(float(np.mean(covs)), 4) if covs else None,
                "mean_mae": round(float(np.mean(maes)), 5) if maes else None,
                "mean_sign_bias": round(float(np.mean(biases)), 4) if biases else None,
                "pct_positive_ic": round(float(np.mean([v > 0.0 for v in ics])), 4) if ics else None,
                "pct_hit_rate_gt_50": round(float(np.mean([v > 0.50 for v in hrs])), 4) if hrs else None,
                "strong_count": n_strong,
                "weak_count": n_weak,
                "topk_picks": topk_picks,
                "topk_pnl_contrib": round(topk_pnl, 5),
            }
        )

    result.sort(
        key=lambda x: (
            x["mean_ic_spearman"] is None,
            -(x["mean_ic_spearman"] if x["mean_ic_spearman"] is not None else -999.0),
            -x["qualified_count"],
        )
    )
    return result


def _compact_ticker_card(r: Dict[str, Any]) -> Dict[str, Any]:
    """Packs a compact subset of per-ticker metrics for metrics_json summary storage."""
    return {
        "ticker": r["ticker"],
        "name": r.get("name") or r["ticker"],
        "sector": r.get("sector") or "Unknown",
        "region": r.get("region") or "AMER",
        "universe": r.get("universe") or "",
        "vol_bucket": r.get("vol_bucket") or "mid",
        "n_obs": r["n_obs"],
        "n_eff": r["n_eff"],
        "ts_ic_spearman": r["ts_ic_spearman"],
        "ts_ic_pearson": r["ts_ic_pearson"],
        "ic_shrunk": r["ic_shrunk"],
        "ic_t_stat": r["ic_t_stat"],
        "dir_hit_rate": r["dir_hit_rate"],
        "balanced_hit_rate": r["balanced_hit_rate"],
        "hit_rate_lift": r["hit_rate_lift"],
        "sign_bias": r["sign_bias"],
        "mae": r["mae"],
        "mean_bias": r["mean_bias"],
        "cov_80": r["cov_80"],
        "topk_picks": r["topk_picks"],
        "topk_long_picks": r["topk_long_picks"],
        "topk_short_picks": r["topk_short_picks"],
        "topk_win_rate": r["topk_win_rate"],
        "topk_avg_ret": r["topk_avg_ret"],
        "topk_pnl_contrib": r["topk_pnl_contrib"],
        "accuracy_tier": r["accuracy_tier"],
    }


def build_horizon_summary_from_rows(
    rows: List[Dict[str, Any]],
    horizon: str,
    min_obs: int = 15,
    top_n: int = 15,
) -> Dict[str, Any]:
    """Builds Layer A (executive diagnosis & breadth) + Layer B (cohort breakdowns) + top/bottom lists
    from a list of per-ticker metric dicts for a single horizon.
    """
    eff_min_obs = max(0, int(min_obs))
    rows = reclassify_rows_for_min_obs(rows, eff_min_obs)
    qualified = [r for r in rows if int(r.get("n_obs") or 0) >= eff_min_obs]
    pool = qualified if qualified else rows

    ics = [float(r["ts_ic_spearman"]) for r in pool if r.get("ts_ic_spearman") is not None]
    hrs = [float(r["dir_hit_rate"]) for r in pool if r.get("dir_hit_rate") is not None]
    bhrs = [float(r["balanced_hit_rate"]) for r in pool if r.get("balanced_hit_rate") is not None]
    covs = [float(r["cov_80"]) for r in pool if r.get("cov_80") is not None]
    maes = [float(r["mae"]) for r in pool if r.get("mae") is not None]

    q25_ic = float(np.percentile(ics, 25)) if ics else None
    q75_ic = float(np.percentile(ics, 75)) if ics else None
    breadth = {
        "total_tickers": len(rows),
        "qualified_tickers": len(qualified),
        "min_obs": eff_min_obs,
        "strong_count": sum(1 for r in rows if r.get("accuracy_tier") == "strong"),
        "neutral_count": sum(1 for r in rows if r.get("accuracy_tier") == "neutral"),
        "weak_count": sum(1 for r in rows if r.get("accuracy_tier") == "weak"),
        "insufficient_count": sum(1 for r in rows if r.get("accuracy_tier") == "insufficient"),
        "pct_positive_ic": round(float(np.mean([v > 0.0 for v in ics])), 4) if ics else None,
        "pct_hit_rate_gt_50": round(float(np.mean([v > 0.50 for v in hrs])), 4) if hrs else None,
        "median_ic": round(float(np.median(ics)), 4) if ics else None,
        "mean_ic": round(float(np.mean(ics)), 4) if ics else None,
        "iqr_ic": round(q75_ic - q25_ic, 4) if (q75_ic is not None and q25_ic is not None) else None,
        "mean_dir_hit_rate": round(float(np.mean(hrs)), 4) if hrs else None,
        "mean_balanced_hit_rate": round(float(np.mean(bhrs)), 4) if bhrs else None,
        "mean_cov_80": round(float(np.mean(covs)), 4) if covs else None,
        "mean_mae": round(float(np.mean(maes)), 5) if maes else None,
    }

    by_sector = _aggregate_cohorts(rows, "sector", min_obs=eff_min_obs)
    by_region = _aggregate_cohorts(rows, "region", min_obs=eff_min_obs)
    by_universe = _aggregate_cohorts(rows, "universe", min_obs=eff_min_obs)
    by_vol_bucket = _aggregate_cohorts(rows, "vol_bucket", min_obs=eff_min_obs)

    # Sort qualified tickers by reliability-adjusted shrunk IC + balanced hit rate (disjoint lists)
    scored_pool = [
        r for r in pool
        if r.get("ic_shrunk") is not None and math.isfinite(float(r["ic_shrunk"]))
    ]
    most_accurate = sorted(
        [r for r in scored_pool if float(r["ic_shrunk"]) > 0.0],
        key=lambda r: (
            -float(r["ic_shrunk"]),
            -(float(r["balanced_hit_rate"]) if r.get("balanced_hit_rate") is not None else -999.0),
            -(int(r.get("n_obs") or 0)),
        ),
    )[:top_n]
    most_syms = {r["ticker"] for r in most_accurate}
    least_accurate = sorted(
        [r for r in scored_pool if r["ticker"] not in most_syms],
        key=lambda r: (
            float(r["ic_shrunk"]),
            float(r["balanced_hit_rate"]) if r.get("balanced_hit_rate") is not None else 999.0,
            -(int(r.get("n_obs") or 0)),
        ),
    )[:top_n]

    picked_rows = [r for r in rows if int(r.get("topk_picks") or 0) >= 1]
    drags_candidates = [
        r for r in picked_rows
        if r.get("topk_pnl_contrib") is not None and float(r["topk_pnl_contrib"]) < 0.0
    ]
    portfolio_drags = sorted(
        drags_candidates,
        key=lambda r: (
            float(r.get("topk_pnl_contrib") or 0.0),
            float(r.get("topk_win_rate") if r.get("topk_win_rate") is not None else 1.0),
        ),
    )[:10]
    portfolio_winners = sorted(
        [
            r for r in picked_rows
            if r.get("topk_pnl_contrib") is not None and float(r["topk_pnl_contrib"]) > 0.0
        ],
        key=lambda r: -float(r.get("topk_pnl_contrib") or 0.0),
    )[:10]

    # Miscalibrated / strongly sign-biased pockets (sorted worst-calibrated first)
    miscalibrated_sectors = sorted(
        [
            c for c in by_sector
            if c["qualified_count"] >= 3
            and (
                (c["mean_cov_80"] is not None and c["mean_cov_80"] < 0.65)
                or (c["mean_sign_bias"] is not None and abs(c["mean_sign_bias"]) > 0.25)
            )
        ],
        key=lambda c: (
            float(c["mean_cov_80"]) if c["mean_cov_80"] is not None else 1.0,
            -abs(float(c["mean_sign_bias"]) if c["mean_sign_bias"] is not None else 0.0),
        ),
    )[:6]
    miscalibrated_tickers = sorted(
        [
            r for r in qualified
            if (r.get("cov_80") is not None and float(r["cov_80"]) < 0.60)
            or (r.get("sign_bias") is not None and abs(float(r["sign_bias"])) > 0.35)
        ],
        key=lambda r: (
            float(r["cov_80"]) if r.get("cov_80") is not None else 1.0,
            -abs(float(r.get("sign_bias") or 0.0)),
        ),
    )[:10]

    # Auto-generated human-readable callouts
    accurate_callouts: List[str] = []
    inaccurate_callouts: List[str] = []

    sig_sectors = [c for c in by_sector if c["qualified_count"] >= 3 and c["mean_ic_spearman"] is not None]
    if sig_sectors:
        top_s = sig_sectors[0]
        if top_s["mean_ic_spearman"] > 0.01:
            hr_str = f"{top_s['mean_dir_hit_rate']*100:.1f}%" if top_s["mean_dir_hit_rate"] is not None else "N/A"
            accurate_callouts.append(
                f"Strongest sector: {top_s['group']} (IC {top_s['mean_ic_spearman']:+.3f}, "
                f"HR {hr_str}, {top_s['qualified_count']} tickers)"
            )
        bot_s = sig_sectors[-1]
        if bot_s["group"] != top_s["group"] and bot_s["mean_ic_spearman"] < 0.02:
            hr_str = f"{bot_s['mean_dir_hit_rate']*100:.1f}%" if bot_s["mean_dir_hit_rate"] is not None else "N/A"
            inaccurate_callouts.append(
                f"Weakest sector: {bot_s['group']} (IC {bot_s['mean_ic_spearman']:+.3f}, "
                f"HR {hr_str}, {bot_s['qualified_count']} tickers)"
            )

    sig_regions = [c for c in by_region if c["qualified_count"] >= 3 and c["mean_ic_spearman"] is not None]
    if len(sig_regions) >= 2:
        top_r, bot_r = sig_regions[0], sig_regions[-1]
        if top_r["mean_ic_spearman"] - bot_r["mean_ic_spearman"] >= 0.02:
            top_hr_str = f"{top_r['mean_dir_hit_rate']*100:.1f}%" if top_r["mean_dir_hit_rate"] is not None else "N/A"
            bot_hr_str = f"{bot_r['mean_dir_hit_rate']*100:.1f}%" if bot_r["mean_dir_hit_rate"] is not None else "N/A"
            accurate_callouts.append(
                f"Best region: {top_r['group']} (IC {top_r['mean_ic_spearman']:+.3f}, "
                f"HR {top_hr_str})"
            )
            inaccurate_callouts.append(
                f"Lagging region: {bot_r['group']} (IC {bot_r['mean_ic_spearman']:+.3f}, "
                f"HR {bot_hr_str})"
            )

    sig_vols = [c for c in by_vol_bucket if c["qualified_count"] >= 3 and c["mean_ic_spearman"] is not None]
    if len(sig_vols) >= 2:
        top_v, bot_v = sig_vols[0], sig_vols[-1]
        if top_v["mean_ic_spearman"] - bot_v["mean_ic_spearman"] >= 0.02:
            accurate_callouts.append(
                f"Best volatility regime: {top_v['group'].upper()} vol (IC {top_v['mean_ic_spearman']:+.3f})"
            )
            inaccurate_callouts.append(
                f"Hardest volatility regime: {bot_v['group'].upper()} vol (IC {bot_v['mean_ic_spearman']:+.3f})"
            )

    if breadth["qualified_tickers"] > 0 and breadth["pct_positive_ic"] is not None:
        pct_pos = breadth["pct_positive_ic"] * 100.0
        if pct_pos >= 55.0:
            accurate_callouts.append(
                f"Broad-based edge: {pct_pos:.1f}% of {breadth['qualified_tickers']} qualified tickers have positive time-series IC"
            )
        elif pct_pos < 48.0:
            inaccurate_callouts.append(
                f"Narrow/weak breadth: only {pct_pos:.1f}% of {breadth['qualified_tickers']} qualified tickers have positive IC"
            )

    if portfolio_drags:
        drag_syms = ", ".join(f"{d['ticker']} ({d['topk_picks']}x)" for d in portfolio_drags[:4])
        inaccurate_callouts.append(f"Top-K portfolio drags: {drag_syms}")

    if miscalibrated_sectors:
        mc = miscalibrated_sectors[0]
        cov_str = f"{mc['mean_cov_80']*100:.1f}%" if mc["mean_cov_80"] is not None else "N/A"
        bias_str = f"{mc['mean_sign_bias']*100:+.1f}%" if mc["mean_sign_bias"] is not None else "N/A"
        inaccurate_callouts.append(
            f"Cone calibration warning in {mc['group']} (80% cov: {cov_str}, "
            f"sign bias: {bias_str})"
        )

    return {
        "horizon": horizon,
        "breadth": breadth,
        "accurate_callouts": accurate_callouts,
        "inaccurate_callouts": inaccurate_callouts,
        "cohorts": {
            "sector": by_sector,
            "region": by_region,
            "universe": by_universe,
            "vol_bucket": by_vol_bucket,
        },
        "most_accurate": [_compact_ticker_card(r) for r in most_accurate],
        "least_accurate": [_compact_ticker_card(r) for r in least_accurate],
        "portfolio_drags": [_compact_ticker_card(r) for r in portfolio_drags],
        "portfolio_winners": [_compact_ticker_card(r) for r in portfolio_winners],
        "miscalibrated_sectors": miscalibrated_sectors,
        "miscalibrated_tickers": [_compact_ticker_card(r) for r in miscalibrated_tickers],
    }


def compute_ticker_diagnostics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    dates: Sequence[Any],
    tickers: Optional[Sequence[Any]],
    quantiles: Sequence[float],
    milestones: Sequence[int],
    meta_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
    ranking_mode: str = "q50",
    top_k: int = 5,
    long_k: Optional[int] = None,
    short_k: int = 0,
    short_borrow_rate: float = DEFAULT_SHORT_BORROW_RATE,
    hit_rates: Optional[np.ndarray] = None,
    sign_consistency: Optional[np.ndarray] = None,
    short_hit_rates: Optional[np.ndarray] = None,
    min_obs: Optional[int] = None,
    shrinkage_k0: float = DEFAULT_SHRINKAGE_K0,
) -> Dict[str, Any]:
    """Computes full per-ticker diagnostics across all horizons plus compact summary.

    Returns:
        {
            "rows": List[Dict],            # Flat rows across all (horizon, ticker) pairs for SQLite persistence
            "per_horizon_rows": Dict[str, List[Dict]],
            "summary": {
                "primary_horizon": str,
                "min_obs": int,
                "n_unique_dates": int,
                "per_horizon": Dict[str, Dict],  # Layer A + Layer B + top/bottom/drags
            },
        }
    """
    if tickers is None or len(tickers) == 0:
        return {"rows": [], "per_horizon_rows": {}, "summary": {"per_horizon": {}}}

    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    if (
        yp.ndim != 3
        or yt.ndim != 2
        or len(yp) == 0
        or len(yt) != len(yp)
        or len(dates) != len(yp)
        or len(tickers) != len(yp)
        or yt.shape[1] != yp.shape[1]
    ):
        return {"rows": [], "per_horizon_rows": {}, "summary": {"per_horizon": {}}}

    N, H, Q = yp.shape
    m_list = [int(m) for m in milestones]
    q_list = [float(q) for q in quantiles] if quantiles is not None else []
    if H == 0 or Q == 0 or len(q_list) != Q or not all(math.isfinite(q) for q in q_list):
        return {"rows": [], "per_horizon_rows": {}, "summary": {"per_horizon": {}}}

    if len(m_list) != H:
        m_list = m_list[:H] + list(range(len(m_list) + 1, H + 1))

    q50_idx = resolve_quantile_index(q_list, 0.50)

    # Filter out empty / synthetic placeholder tickers (e.g. slot0, id123) on raw pre-uppercased
    # strings BEFORE Top-K attribution so placeholders never steal slots and real tickers like IDXX stay.
    raw_tickers = [str(t or "").strip() for t in tickers]
    keep_indices = [
        i for i, raw_sym in enumerate(raw_tickers)
        if raw_sym and not _SYNTHETIC_TICKER_RE.match(raw_sym)
    ]
    if not keep_indices:
        return {"rows": [], "per_horizon_rows": {}, "summary": {"per_horizon": {}}}

    if len(keep_indices) < N:
        keep_arr = np.asarray(keep_indices, dtype=np.int64)
        yp = yp[keep_arr]
        yt = yt[keep_arr]
        dates_str = [str(dates[i])[:10] for i in keep_indices]
        tickers_str = [raw_tickers[i].upper() for i in keep_indices]
        if hit_rates is not None:
            hr_arr = np.asarray(hit_rates)
            hit_rates = hr_arr[keep_arr] if len(hr_arr) == N else hr_arr
        if sign_consistency is not None:
            sc_arr = np.asarray(sign_consistency)
            sign_consistency = sc_arr[keep_arr] if len(sc_arr) == N else sc_arr
        if short_hit_rates is not None:
            shr_arr = np.asarray(short_hit_rates)
            short_hit_rates = shr_arr[keep_arr] if len(shr_arr) == N else shr_arr
        N = len(keep_indices)
    else:
        dates_str = [str(d)[:10] for d in dates]
        tickers_str = [raw_sym.upper() for raw_sym in raw_tickers]

    n_unique_dates = len(set(dates_str))

    # Adaptive min_obs for shorter custom windows while defaulting to 15 on 63d windows
    eff_min_obs = (
        max(3, int(min_obs))
        if min_obs is not None
        else (15 if n_unique_dates >= 40 else max(3, int(math.floor(0.35 * n_unique_dates))))
    )

    # Group sample indices by ticker once
    ticker_to_indices: Dict[str, List[int]] = {}
    for i, sym in enumerate(tickers_str):
        ticker_to_indices.setdefault(sym, []).append(i)

    if not ticker_to_indices:
        return {"rows": [], "per_horizon_rows": {}, "summary": {"per_horizon": {}}}

    # Replay daily Top-K pick attribution matching optimizer.py
    topk_attr = _compute_daily_topk_attribution(
        yp=yp,
        yt=yt,
        dates_str=dates_str,
        tickers_str=tickers_str,
        quantiles=q_list,
        milestones=m_list,
        ranking_mode=ranking_mode,
        top_k=top_k,
        long_k=long_k,
        short_k=short_k,
        short_borrow_rate=short_borrow_rate,
        hit_rates=hit_rates,
        sign_consistency=sign_consistency,
        short_hit_rates=short_hit_rates,
    )

    meta_map = meta_lookup or {}
    all_rows: List[Dict[str, Any]] = []
    per_horizon_rows: Dict[str, List[Dict[str, Any]]] = {}
    per_horizon_summary: Dict[str, Dict[str, Any]] = {}

    for h in range(H):
        m = m_list[h]
        h_key = f"{m}d"
        hold_steps = max(1, m)
        topk_h = topk_attr.get(h_key, {})

        p50_all = yp[:, h, q50_idx]
        p10_all = _extract_quantile_slice(yp[:, h, :], q_list, 0.10)
        p90_all = _extract_quantile_slice(yp[:, h, :], q_list, 0.90)
        has_cone_80 = (p10_all is not None) and (p90_all is not None)
        y_all = yt[:, h]

        h_rows: List[Dict[str, Any]] = []
        raw_vols: List[float] = []

        for sym, idx_list in ticker_to_indices.items():
            idx_arr = np.asarray(idx_list, dtype=np.int64)
            p50 = p50_all[idx_arr]
            y_v = y_all[idx_arr]

            valid = np.isfinite(p50) & np.isfinite(y_v)
            n_obs = int(np.sum(valid))
            if n_obs == 0:
                continue

            p50 = p50[valid]
            y_v = y_v[valid]
            p10 = p10_all[idx_arr][valid] if has_cone_80 and p10_all is not None else None
            p90 = p90_all[idx_arr][valid] if has_cone_80 and p90_all is not None else None

            n_eff = float(n_obs) / float(hold_steps)
            ic_sp = _safe_spearman(p50, y_v)
            ic_pe = _safe_pearson(p50, y_v)
            t_stat = _overlap_t_stat(ic_sp, n_eff)

            # Directional hit rate & balanced hit rate (drift-adjusted)
            nz_mask = (y_v != 0.0) & (p50 != 0.0)
            if np.any(nz_mask):
                p_pos = p50[nz_mask] > 0.0
                y_pos = y_v[nz_mask] > 0.0
                dir_hr = float(np.mean(p_pos == y_pos))
                pred_pos_rate = float(np.mean(p_pos))
                actual_pos_rate = float(np.mean(y_pos))
                sign_bias = pred_pos_rate - actual_pos_rate
                base_rate = max(actual_pos_rate, 1.0 - actual_pos_rate)
                hr_lift = dir_hr - base_rate

                pos_actual_mask = y_pos
                neg_actual_mask = ~y_pos
                if np.any(pos_actual_mask) and np.any(neg_actual_mask):
                    up_recall = float(np.mean(p_pos[pos_actual_mask]))
                    down_recall = float(np.mean(~p_pos[neg_actual_mask]))
                    bal_hr = 0.5 * (up_recall + down_recall)
                else:
                    # Single-sign drift window: balanced accuracy across both classes is undefined
                    bal_hr = None
            else:
                dir_hr = None
                bal_hr = None
                hr_lift = None
                pred_pos_rate = None
                actual_pos_rate = None
                sign_bias = None

            err = p50 - y_v
            mae = float(np.mean(np.abs(err)))
            mean_bias = float(np.mean(err))

            if p10 is not None and p90 is not None:
                cone_valid = np.isfinite(p10) & np.isfinite(p90)
                if np.any(cone_valid):
                    lo_b = np.minimum(p10[cone_valid], p90[cone_valid])
                    hi_b = np.maximum(p10[cone_valid], p90[cone_valid])
                    cov_80 = float(np.mean((y_v[cone_valid] >= lo_b) & (y_v[cone_valid] <= hi_b)))
                    width_80 = float(np.mean(hi_b - lo_b))
                else:
                    cov_80 = None
                    width_80 = None
            else:
                cov_80 = None
                width_80 = None

            realized_vol = float(np.std(y_v, ddof=1)) if n_obs >= 2 else 0.0
            if n_obs >= 2 and math.isfinite(realized_vol):
                raw_vols.append(realized_vol)

            m_info = meta_map.get(sym) or meta_map.get(sym.upper()) or {}
            name = str(m_info.get("name") or sym)
            sector = str(m_info.get("sector") or "Unknown").strip() or "Unknown"
            universe = str(m_info.get("universe") or "custom").strip() or "custom"
            region = infer_ticker_region(sym, universe=universe, explicit_region=str(m_info.get("region") or ""))

            tk_rec = topk_h.get(sym)
            tk_long = int(tk_rec["topk_long_picks"]) if tk_rec else 0
            tk_short = int(tk_rec["topk_short_picks"]) if tk_rec else 0
            tk_total = int(tk_rec["topk_picks"]) if tk_rec else 0
            tk_wr = (
                round(float(tk_rec["topk_wins"]) / float(tk_total), 4)
                if (tk_rec and tk_total > 0)
                else None
            )
            tk_avg = (
                round(float(tk_rec["topk_ret_sum"]) / float(tk_total), 5)
                if (tk_rec and tk_total > 0)
                else None
            )
            tk_pnl = round(float(tk_rec["topk_pnl_contrib"]), 5) if tk_rec else 0.0

            h_rows.append(
                {
                    "horizon": h_key,
                    "ticker": sym,
                    "name": name,
                    "sector": sector,
                    "universe": universe,
                    "region": region,
                    "vol_bucket": "mid",
                    "n_obs": n_obs,
                    "n_eff": round(n_eff, 2),
                    "ts_ic_spearman": round(ic_sp, 4) if ic_sp is not None else None,
                    "ts_ic_pearson": round(ic_pe, 4) if ic_pe is not None else None,
                    "ic_shrunk": None,
                    "ic_t_stat": round(t_stat, 3) if t_stat is not None else None,
                    "dir_hit_rate": round(dir_hr, 4) if dir_hr is not None else None,
                    "balanced_hit_rate": round(bal_hr, 4) if bal_hr is not None else None,
                    "hit_rate_lift": round(hr_lift, 4) if hr_lift is not None else None,
                    "pred_pos_rate": round(pred_pos_rate, 4) if pred_pos_rate is not None else None,
                    "actual_pos_rate": round(actual_pos_rate, 4) if actual_pos_rate is not None else None,
                    "sign_bias": round(sign_bias, 4) if sign_bias is not None else None,
                    "mae": round(mae, 5),
                    "mean_bias": round(mean_bias, 5),
                    "cov_80": round(cov_80, 4) if cov_80 is not None else None,
                    "mean_width_80": round(width_80, 5) if width_80 is not None else None,
                    "realized_vol": round(realized_vol, 5),
                    "topk_long_picks": tk_long,
                    "topk_short_picks": tk_short,
                    "topk_picks": tk_total,
                    "topk_win_rate": tk_wr,
                    "topk_avg_ret": tk_avg,
                    "topk_pnl_contrib": tk_pnl,
                    "accuracy_tier": "neutral",
                }
            )

        # Assign realized-volatility terciles & variance-estimated Empirical-Bayes shrunk IC
        v_p33 = float(np.percentile(raw_vols, 33.33)) if len(raw_vols) >= 3 else 0.0
        v_p67 = float(np.percentile(raw_vols, 66.67)) if len(raw_vols) >= 3 else float("inf")

        qual_ic_rows = [
            r for r in h_rows
            if r["n_obs"] >= eff_min_obs and r["ts_ic_spearman"] is not None
        ]
        if not qual_ic_rows:
            qual_ic_rows = [r for r in h_rows if r["ts_ic_spearman"] is not None]

        base_k0 = max(1.0, float(shrinkage_k0))
        if len(qual_ic_rows) >= 5:
            qual_ics_arr = np.asarray([float(r["ts_ic_spearman"]) for r in qual_ic_rows], dtype=np.float64)
            obs_var = float(np.var(qual_ics_arr, ddof=1))
            samp_var = float(np.mean([1.0 / max(1.0, float(r["n_eff"])) for r in qual_ic_rows]))
            tau2 = max(0.0, obs_var - samp_var)
            k_eff = min(base_k0, max(3.0, 1.0 / tau2)) if tau2 > 1e-4 else base_k0
        else:
            k_eff = base_k0

        for r in h_rows:
            if len(raw_vols) >= 3 and int(r["n_obs"]) >= 2:
                rv = float(r["realized_vol"] or 0.0)
                if rv <= v_p33:
                    r["vol_bucket"] = "low"
                elif rv >= v_p67:
                    r["vol_bucket"] = "high"
                else:
                    r["vol_bucket"] = "mid"

            ic_raw = r["ts_ic_spearman"]
            if ic_raw is not None:
                ne = max(0.0, float(r["n_eff"]))
                # Zero-centered variance-estimated Empirical Bayes shrinkage:
                # regularizes low-n_eff estimates conservatively toward zero without ever
                # flipping negative ICs positive or inflating weak ICs on noisy multi-day horizons.
                shrunk = (ne * float(ic_raw)) / (ne + k_eff)
                r["ic_shrunk"] = round(shrunk, 4)

            r["accuracy_tier"] = _classify_accuracy_tier(
                n_obs=int(r["n_obs"]),
                min_obs=eff_min_obs,
                ic_shrunk=r["ic_shrunk"],
                ic_t_stat=r["ic_t_stat"],
                dir_hit_rate=r["dir_hit_rate"],
                balanced_hit_rate=r["balanced_hit_rate"],
                ts_ic_spearman=r["ts_ic_spearman"],
                hit_rate_lift=r["hit_rate_lift"],
            )

        h_rows.sort(
            key=lambda r: (
                r["ic_shrunk"] is None,
                -(r["ic_shrunk"] if r["ic_shrunk"] is not None else -999.0),
                -(r["n_obs"] or 0),
            )
        )
        per_horizon_rows[h_key] = h_rows
        all_rows.extend(h_rows)
        per_horizon_summary[h_key] = build_horizon_summary_from_rows(
            h_rows, horizon=h_key, min_obs=eff_min_obs
        )

    primary_h = "2d" if "2d" in per_horizon_summary else (next(iter(per_horizon_summary.keys()), "1d"))
    summary = {
        "primary_horizon": primary_h,
        "min_obs": eff_min_obs,
        "n_unique_dates": n_unique_dates,
        "per_horizon": per_horizon_summary,
    }
    return {
        "rows": sanitize_for_json(all_rows),
        "per_horizon_rows": sanitize_for_json(per_horizon_rows),
        "summary": sanitize_for_json(summary),
    }


def compare_model_ticker_diagnostics(
    rows_a: List[Dict[str, Any]],
    rows_b: List[Dict[str, Any]],
    label_a: str,
    label_b: str,
    horizon: str,
    min_obs: int = 15,
    top_n: int = 15,
) -> Dict[str, Any]:
    """Compares two models (or ensemble vs constituent) side-by-side by sector, region,
    volatility bucket, and individual ticker to guide ensemble construction.
    """
    target_h = str(horizon or "").strip()
    map_a = {
        str(r["ticker"]).upper(): r
        for r in rows_a
        if r.get("ticker") and (not target_h or not r.get("horizon") or str(r.get("horizon")).strip() == target_h)
    }
    map_b = {
        str(r["ticker"]).upper(): r
        for r in rows_b
        if r.get("ticker") and (not target_h or not r.get("horizon") or str(r.get("horizon")).strip() == target_h)
    }
    common_syms = sorted(set(map_a.keys()) & set(map_b.keys()))

    paired_tickers: List[Dict[str, Any]] = []
    ics_a: List[float] = []
    ics_b: List[float] = []

    for sym in common_syms:
        ra = map_a[sym]
        rb = map_b[sym]
        na = int(ra.get("n_obs") or 0)
        nb = int(rb.get("n_obs") or 0)
        if na < min_obs or nb < min_obs:
            continue
        ica = ra.get("ts_ic_spearman")
        icb = rb.get("ts_ic_spearman")
        if ica is None or icb is None:
            continue
        try:
            ica_f, icb_f = float(ica), float(icb)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(ica_f) and math.isfinite(icb_f)):
            continue
        ics_a.append(ica_f)
        ics_b.append(icb_f)

        hra = ra.get("dir_hit_rate")
        hrb = rb.get("dir_hit_rate")
        hra_f = float(hra) if (hra is not None and math.isfinite(float(hra))) else None
        hrb_f = float(hrb) if (hrb is not None and math.isfinite(float(hrb))) else None
        delta_ic = ica_f - icb_f
        delta_hr = (hra_f - hrb_f) if (hra_f is not None and hrb_f is not None) else None
        winner = "A" if delta_ic > 0.01 else ("B" if delta_ic < -0.01 else "tie")

        # Symmetric, deterministic vol_bucket resolution under A <-> B swap
        vb_a = str(ra.get("vol_bucket") or "").strip().lower()
        vb_b = str(rb.get("vol_bucket") or "").strip().lower()
        if vb_a and vb_a == vb_b:
            vol_bucket = vb_a
        elif vb_a and vb_b:
            vol_bucket = (vb_a if na > nb else vb_b) if na != nb else min(vb_a, vb_b)
        else:
            vol_bucket = vb_a or vb_b or "mid"

        paired_tickers.append(
            {
                "ticker": sym,
                "name": ra.get("name") or rb.get("name") or sym,
                "sector": ra.get("sector") or rb.get("sector") or "Unknown",
                "region": ra.get("region") or rb.get("region") or "AMER",
                "vol_bucket": vol_bucket,
                "n_obs_a": na,
                "n_obs_b": nb,
                "ic_a": round(ica_f, 4),
                "ic_b": round(icb_f, 4),
                "delta_ic": round(delta_ic, 4),
                "ic_shrunk_a": ra.get("ic_shrunk"),
                "ic_shrunk_b": rb.get("ic_shrunk"),
                "dir_hit_rate_a": hra_f,
                "dir_hit_rate_b": hrb_f,
                "delta_hr": round(delta_hr, 4) if delta_hr is not None else None,
                "winner": winner,
            }
        )

    def _compare_cohort(group_key: str) -> List[Dict[str, Any]]:
        grp: Dict[str, List[Dict[str, Any]]] = {}
        for p in paired_tickers:
            lbl = str(p.get(group_key) or "Unknown")
            grp.setdefault(lbl, []).append(p)
        out_c: List[Dict[str, Any]] = []
        for lbl, items in grp.items():
            ma = float(np.mean([x["ic_a"] for x in items]))
            mb = float(np.mean([x["ic_b"] for x in items]))
            hrs_a = [x["dir_hit_rate_a"] for x in items if x["dir_hit_rate_a"] is not None]
            hrs_b = [x["dir_hit_rate_b"] for x in items if x["dir_hit_rate_b"] is not None]
            ha_m = float(np.mean(hrs_a)) if hrs_a else None
            hb_m = float(np.mean(hrs_b)) if hrs_b else None
            d_ic = ma - mb
            out_c.append(
                {
                    "group": lbl,
                    "common_tickers": len(items),
                    "ic_a": round(ma, 4),
                    "ic_b": round(mb, 4),
                    "delta_ic": round(d_ic, 4),
                    "dir_hit_rate_a": round(ha_m, 4) if ha_m is not None else None,
                    "dir_hit_rate_b": round(hb_m, 4) if hb_m is not None else None,
                    "delta_hr": round(ha_m - hb_m, 4) if (ha_m is not None and hb_m is not None) else None,
                    "a_win_share": round(float(np.mean([x["ic_a"] > x["ic_b"] for x in items])), 4),
                    "winner": "A" if d_ic > 0.005 else ("B" if d_ic < -0.005 else "tie"),
                }
            )
        out_c.sort(key=lambda x: -abs(x["delta_ic"]))
        return out_c

    ic_corr = _safe_pearson(np.asarray(ics_a, dtype=np.float64), np.asarray(ics_b, dtype=np.float64))
    by_sector = _compare_cohort("sector")
    by_region = _compare_cohort("region")
    by_vol = _compare_cohort("vol_bucket")

    model_a_edges = sorted(
        [x for x in paired_tickers if x["delta_ic"] > 0.0],
        key=lambda x: (-x["delta_ic"], x["ticker"]),
    )[:top_n]
    model_b_edges = sorted(
        [x for x in paired_tickers if x["delta_ic"] < 0.0],
        key=lambda x: (x["delta_ic"], x["ticker"]),
    )[:top_n]

    takeaways: List[str] = []
    if ic_corr is not None:
        if ic_corr < 0.35:
            takeaways.append(
                f"High ensemble complementarity: per-ticker IC correlation is low ({ic_corr:+.2f}) — models excel on different stocks."
            )
        elif ic_corr > 0.70:
            takeaways.append(
                f"High overlap: per-ticker IC correlation is {ic_corr:+.2f} — both models succeed/fail on similar stocks."
            )
        else:
            takeaways.append(
                f"Moderate complementarity: per-ticker IC correlation is {ic_corr:+.2f}."
            )

    a_sectors = [c for c in by_sector if c["common_tickers"] >= 3 and c["delta_ic"] > 0.01]
    b_sectors = [c for c in by_sector if c["common_tickers"] >= 3 and c["delta_ic"] < -0.01]
    if a_sectors:
        top_a = max(a_sectors, key=lambda c: c["delta_ic"])
        takeaways.append(
            f"{label_a} leads in {top_a['group']} (IC {top_a['ic_a']:+.3f} vs {top_a['ic_b']:+.3f}, Δ {top_a['delta_ic']:+.3f})."
        )
    if b_sectors:
        top_b = min(b_sectors, key=lambda c: c["delta_ic"])
        takeaways.append(
            f"{label_b} leads in {top_b['group']} (IC {top_b['ic_b']:+.3f} vs {top_b['ic_a']:+.3f}, Δ {-top_b['delta_ic']:+.3f})."
        )

    return sanitize_for_json(
        {
            "horizon": horizon,
            "label_a": label_a,
            "label_b": label_b,
            "min_obs": int(min_obs),
            "common_qualified_tickers": len(paired_tickers),
            "ic_profile_correlation": round(ic_corr, 4) if ic_corr is not None else None,
            "mean_ic_a": round(float(np.mean(ics_a)), 4) if ics_a else None,
            "mean_ic_b": round(float(np.mean(ics_b)), 4) if ics_b else None,
            "a_wins_count": sum(1 for x in paired_tickers if x["winner"] == "A"),
            "b_wins_count": sum(1 for x in paired_tickers if x["winner"] == "B"),
            "ties_count": sum(1 for x in paired_tickers if x["winner"] == "tie"),
            "takeaways": takeaways,
            "cohorts": {
                "sector": by_sector,
                "region": by_region,
                "vol_bucket": by_vol,
            },
            "model_a_edges": model_a_edges,
            "model_b_edges": model_b_edges,
            "paired_tickers": paired_tickers,
        }
    )


def _sanitize_csv_cell(val: Any) -> Any:
    """Neutralizes spreadsheet formula injection (CWE-1236) and strips non-finite floats."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return fv if math.isfinite(fv) else ""
    if isinstance(val, str):
        if val and (
            val[0] in _CSV_FORMULA_PREFIXES
            or val.lstrip(" \t\r\n").startswith(("=", "+", "-", "@"))
        ):
            return "'" + val
        return val
    return val


def ticker_rows_to_csv(rows: Iterable[Dict[str, Any]]) -> str:
    """Serializes per-ticker diagnostic rows to a CSV string."""
    columns = [
        "horizon",
        "ticker",
        "name",
        "sector",
        "region",
        "universe",
        "vol_bucket",
        "accuracy_tier",
        "n_obs",
        "n_eff",
        "ts_ic_spearman",
        "ts_ic_pearson",
        "ic_shrunk",
        "ic_t_stat",
        "dir_hit_rate",
        "balanced_hit_rate",
        "hit_rate_lift",
        "pred_pos_rate",
        "actual_pos_rate",
        "sign_bias",
        "mae",
        "mean_bias",
        "cov_80",
        "mean_width_80",
        "realized_vol",
        "topk_long_picks",
        "topk_short_picks",
        "topk_picks",
        "topk_win_rate",
        "topk_avg_ret",
        "topk_pnl_contrib",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        safe_row = {col: _sanitize_csv_cell(r.get(col)) for col in columns}
        writer.writerow(safe_row)
    return buf.getvalue()


def _finite_metric_or_none(val: Any) -> Optional[float]:
    """Converts a numeric metric to a finite float, rejecting None, booleans, and NaN/Inf."""
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def filter_tickers_by_reliability(
    db: Any,
    tickers: Sequence[str],
    config_id: Optional[str] = None,
    min_ticker_ic: Optional[float] = None,
    min_ticker_hit_rate: Optional[float] = None,
    keep_unrated: bool = False,
    horizon: Optional[str] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Filters candidate equity tickers using persisted per-ticker backtest IC and/or hit rate.

    Returns (kept_tickers, filter_metadata). Raises ValueError when thresholds are active and
    either no persisted diagnostics exist for the requested model (with keep_unrated=False)
    or every candidate is excluded.
    """
    ticker_list = [str(t) for t in tickers]
    clean_config_id = (
        str(config_id).strip() if config_id is not None and str(config_id).strip() else None
    )
    req_horizon = (
        str(horizon).strip() if horizon is not None and str(horizon).strip() else None
    )

    ic_thresh: Optional[float] = None
    if min_ticker_ic is not None and not (isinstance(min_ticker_ic, str) and min_ticker_ic.strip() == ""):
        if isinstance(min_ticker_ic, (bool, np.bool_)):
            raise ValueError(
                f"min_ticker_ic must be a finite number between -1.0 and 1.0, got bool {min_ticker_ic!r}."
            )
        ic_val = float(min_ticker_ic)
        if not math.isfinite(ic_val) or ic_val < -1.0 or ic_val > 1.0:
            raise ValueError(f"min_ticker_ic must be between -1.0 and 1.0, got {min_ticker_ic!r}.")
        ic_thresh = ic_val

    hr_thresh: Optional[float] = None
    if min_ticker_hit_rate is not None and not (
        isinstance(min_ticker_hit_rate, str) and min_ticker_hit_rate.strip() == ""
    ):
        if isinstance(min_ticker_hit_rate, (bool, np.bool_)):
            raise ValueError(
                f"min_ticker_hit_rate must be a finite number between 0.0 and 1.0, got bool {min_ticker_hit_rate!r}."
            )
        hr_val = float(min_ticker_hit_rate)
        if not math.isfinite(hr_val) or hr_val < 0.0 or hr_val > 1.0:
            raise ValueError(
                f"min_ticker_hit_rate must be between 0.0 and 1.0, got {min_ticker_hit_rate!r}."
            )
        hr_thresh = hr_val

    if ic_thresh is None and hr_thresh is None:
        return ticker_list, {
            "active": False,
            "min_ticker_ic": None,
            "min_ticker_hit_rate": None,
            "keep_unrated": bool(keep_unrated),
            "matched_config_id": None,
            "horizon": req_horizon,
            "before_count": len(ticker_list),
            "after_count": len(ticker_list),
            "excluded_count": 0,
        }

    def _filter_active_model_matches(raw_map: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        if not clean_config_id or not raw_map:
            return raw_map
        matched: Dict[str, Dict[str, Any]] = {}
        for k, rec in raw_map.items():
            if not isinstance(rec, dict):
                continue
            if rec.get("is_active_model_match") is False:
                continue
            rec_cfg = rec.get("config_id")
            if rec_cfg is not None and str(rec_cfg).strip() and str(rec_cfg).strip() != clean_config_id:
                continue
            matched[k] = rec
        return matched

    rel_map: Dict[str, Dict[str, Any]] = {}
    if db is not None and hasattr(db, "get_tickers_reliability_batch") and ticker_list:
        batch_fn = db.get_tickers_reliability_batch
        accepts_fallback_kw = False
        try:
            sig = inspect.signature(batch_fn)
            params = sig.parameters
            accepts_fallback_kw = (
                "allow_model_fallback" in params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            )
        except (TypeError, ValueError):
            accepts_fallback_kw = False

        batch_kwargs: Dict[str, Any] = {
            "config_id": clean_config_id,
            "horizon": req_horizon,
        }
        if accepts_fallback_kw:
            batch_kwargs["allow_model_fallback"] = clean_config_id is None

        raw_rel_map = batch_fn(ticker_list, **batch_kwargs) or {}
        rel_map = _filter_active_model_matches(raw_rel_map)

        # Compatibility fallback when db.get_tickers_reliability_batch predates allow_model_fallback:
        # if (config_id, req_horizon) fell back to another model and was stripped above, retry same
        # config_id with horizon=None to use that model's preferred persisted horizon (never another model).
        if not rel_map and not accepts_fallback_kw and clean_config_id and req_horizon is not None:
            raw_retry = batch_fn(ticker_list, config_id=clean_config_id, horizon=None) or {}
            rel_map = _filter_active_model_matches(raw_retry)

    if ticker_list and not rel_map and not keep_unrated:
        raise ValueError(
            f"No persisted backtest ticker diagnostics found for '{clean_config_id or 'active model'}'. "
            "Run a rolling backtest first or enable 'Keep stocks without backtest history'."
        )

    matched_config_id: Optional[str] = None
    matched_horizon: Optional[str] = req_horizon
    if rel_map:
        sample_rec = next(iter(rel_map.values()))
        if isinstance(sample_rec, dict):
            if sample_rec.get("config_id"):
                matched_config_id = str(sample_rec["config_id"])
            elif clean_config_id:
                matched_config_id = clean_config_id
            if sample_rec.get("horizon"):
                matched_horizon = str(sample_rec["horizon"])

    kept: List[str] = []
    for sym in ticker_list:
        rel = rel_map.get(sym.strip().upper())
        if rel is None:
            if keep_unrated:
                kept.append(sym)
            continue
        if ic_thresh is not None:
            ic_raw = _finite_metric_or_none(rel.get("ts_ic_spearman"))
            if ic_raw is None:
                if not keep_unrated:
                    continue
            elif ic_raw + 1e-9 < ic_thresh:
                continue
        if hr_thresh is not None:
            hr_raw = _finite_metric_or_none(rel.get("dir_hit_rate"))
            if hr_raw is None:
                if not keep_unrated:
                    continue
            elif hr_raw + 1e-9 < hr_thresh:
                continue
        kept.append(sym)

    if ticker_list and not kept:
        parts = []
        if ic_thresh is not None:
            parts.append(f"Min IC >= {ic_thresh:+.2f}")
        if hr_thresh is not None:
            parts.append(f"Min Hit Rate >= {hr_thresh * 100:.0f}%")
        raise ValueError(
            f"Reliability filter ({', '.join(parts)}) excluded all {len(ticker_list)} candidate equities. "
            "Lower the thresholds or enable 'Keep stocks without backtest history'."
        )

    return kept, {
        "active": True,
        "min_ticker_ic": ic_thresh,
        "min_ticker_hit_rate": hr_thresh,
        "keep_unrated": bool(keep_unrated),
        "matched_config_id": matched_config_id,
        "horizon": matched_horizon,
        "before_count": len(ticker_list),
        "after_count": len(kept),
        "excluded_count": len(ticker_list) - len(kept),
    }

