"""Multi-Pass Randomized Cohort Consensus Screener for Stock_app.

Features:
1. Balanced multi-pass randomized cohort consensus (num_passes >= 1, cohort_fraction in (0, 1]).
2. Multi-universe preset resolution & strict separation of macro context instruments.
3. Pre-computation of FX-normalized quant stats (adv_20d_usd, price_usd, realized_vol_20d, currency).
4. Single Checkpoints (1d, dual_1d_1h, 1h), Saved Ensembles (ens_*), and Ad-Hoc Ensembles.
5. Dynamic ranking objectives (q50, cone_sharpe, win_prob, convexity, volatility, intraday_0d).
6. Quality & diversification filters (require_term_alignment, max_per_sector).
7. Cross-pass consensus metrics (hit_rate, mean_pct_rank, pass_ret_std, pass_sign_consistency, conviction_score).
8. Reconstruction of probability cones and saving to StockAppDatabase.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from stock_app.cones import (
    build_cone_and_summary,
    parse_target_horizon,
    to_iso_timestamp,
    to_yyyy_mm_dd,
)
from stock_app.config import ML_STOCK_DIR
from stock_app.inference import is_cuda_oom, sync_screener_device
from stock_app.market_data import (
    compute_ticker_quant_stats,
    get_fx_to_usd_rates,
    infer_ticker_currency,
)
from stock_app.ticker_diagnostics import filter_tickers_by_reliability

if str(ML_STOCK_DIR) not in sys.path:
    sys.path.insert(0, str(ML_STOCK_DIR))

try:
    from src.metadata import StockMetadataRegistry
except ImportError:
    try:
        from src.data.metadata_registry import StockMetadataRegistry
    except ImportError:
        StockMetadataRegistry = None  # type: ignore[misc,assignment]

try:
    from src.models.market_query import DualResMarketQueryPatchTST, MarketQueryPatchTST
except ImportError:
    try:
        from src.models.market_query import MarketQueryPatchTST
    except ImportError:
        MarketQueryPatchTST = None  # type: ignore[misc,assignment]
    DualResMarketQueryPatchTST = None  # type: ignore[misc,assignment]

from stock_app.optimizer import (
    blend_aligned_quantiles,
    compute_conviction_score,
    interpolate_win_probability,
    realign_daily_batch_to_intraday,
    realign_daily_to_intraday_anchor,
    resolve_common_quantile_grid,
)

logger = logging.getLogger(__name__)

_DEFAULT_DAILY_REALIZED_VOL = 0.25 / math.sqrt(252.0)  # ~0.015749 (25% annualized -> daily)
_TRADING_HOURS_PER_DAY = 6.5
_DEFAULT_INTRADAY_0D_DAYS = 0.5

BENCHMARK_ORDER = [
    "^GSPC", "^DJI", "^IXIC", "^NDX", "^RUT", "^FTSE",
    "^GDAXI", "^FCHI", "^STOXX50E", "^N225", "^KS11", "^KS200", "^VIX",
]


class MultiPassScreener:
    """Balanced Multi-Pass Randomized Global Screener.

    Supports:
    - Single checkpoints (1d, dual_1d_1h, 1h, legacy [1,2])
    - Saved and ad-hoc ensembles (including mixed 1d + dual_1d_1h)
    - Randomized balanced cohort partitioning across passes
    - FX conversion and liquidity statistics
    - Ranking modes: q50, cone_sharpe, win_prob, convexity, volatility, intraday_0d
    - Quality filters: require_term_alignment, max_per_sector diversification
    """

    def __init__(
        self,
        registry: Any,
        market_data: Any,
        inference_engine: Any,
    ) -> None:
        self.registry = registry
        self.market_data = market_data
        self.inference_engine = inference_engine

    @staticmethod
    def _first_finite_float(
        row: Dict[str, Any],
        keys: Sequence[str],
        default: float,
    ) -> float:
        for k in keys:
            v = row.get(k)
            if v is None or isinstance(v, (bool, np.bool_)):
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv):
                return fv
        return float(default)

    @staticmethod
    def _compute_sigma_move(
        ret_50: float,
        realized_vol_20d: float,
        target_h: Optional[int],
        horizon_unit: str = "d",
    ) -> float:
        """Computes horizon-normalized sigma move from daily realized volatility."""
        daily_vol = (
            float(realized_vol_20d)
            if (
                isinstance(realized_vol_20d, (int, float, np.floating, np.integer))
                and not isinstance(realized_vol_20d, (bool, np.bool_))
                and math.isfinite(float(realized_vol_20d))
                and float(realized_vol_20d) > 0.0
            )
            else _DEFAULT_DAILY_REALIZED_VOL
        )
        if target_h is None:
            eff_days = 5.0
        elif horizon_unit == "h":
            eff_days = (
                _DEFAULT_INTRADAY_0D_DAYS
                if target_h <= 0
                else max(1.0, float(target_h)) / _TRADING_HOURS_PER_DAY
            )
        else:
            eff_days = _DEFAULT_INTRADAY_0D_DAYS if target_h <= 0 else float(target_h)
        return float(ret_50) / max(1e-4, daily_vol * math.sqrt(eff_days))

    @staticmethod
    def _aggregate_pass_rows(p_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Averages numeric fields across passes while preserving booleans and eliminating NaN/inf retention."""
        base_row = dict(p_rows[0])
        all_keys = dict.fromkeys(k for r in p_rows for k in r.keys())
        for k in all_keys:
            if k == "is_index":
                continue
            saw_numeric = False
            saw_non_numeric = False
            vals: List[float] = []
            first_non_null: Any = None
            for r in p_rows:
                if k not in r or r[k] is None:
                    continue
                v = r[k]
                if isinstance(v, (bool, np.bool_)):
                    saw_non_numeric = True
                    if first_non_null is None:
                        first_non_null = bool(v)
                elif isinstance(v, (int, float, np.floating, np.integer)):
                    saw_numeric = True
                    fv = float(v)
                    if math.isfinite(fv):
                        vals.append(fv)
                else:
                    saw_non_numeric = True
                    if first_non_null is None:
                        first_non_null = v
            if saw_numeric and not saw_non_numeric:
                base_row[k] = float(np.mean(vals)) if vals else None
            elif base_row.get(k) is None and first_non_null is not None:
                base_row[k] = first_non_null
        return base_row

    @staticmethod
    def _build_balanced_cohorts(
        valid_equities: Sequence[str],
        num_passes: int,
        cohort_fraction: float,
        rng: np.random.Generator,
    ) -> List[List[str]]:
        """Partitions equities into num_passes randomized cohorts with balanced appearances."""
        n_eq = len(valid_equities)
        if n_eq == 0:
            return [[] for _ in range(num_passes)]

        # In multi-pass mode, always subsample (default 50% if 1.0 was passed) so passes
        # evaluate genuinely distinct randomized peer cohorts instead of identical 100% lists.
        eff_cf = (
            0.50
            if (num_passes > 1 and cohort_fraction >= 0.999 and n_eq >= 4)
            else cohort_fraction
        )
        c_size = min(n_eq, max(1, int(round(n_eq * eff_cf))))

        if num_passes == 1:
            if eff_cf >= 1.0:
                return [list(valid_equities)]
            pick = rng.choice(n_eq, size=c_size, replace=False)
            return [[valid_equities[i] for i in pick]]

        remaining: List[int] = []
        pass_cohorts: List[List[str]] = []
        for _ in range(num_passes):
            if not remaining:
                remaining = rng.permutation(n_eq).tolist()
            if len(remaining) >= c_size:
                batch_indices = remaining[:c_size]
                remaining = remaining[c_size:]
            else:
                take_first = remaining
                take_first_set = set(take_first)
                need = c_size - len(take_first)
                next_perm = rng.permutation(n_eq).tolist()
                candidates = [i for i in next_perm if i not in take_first_set]
                take_second = candidates[:need]
                batch_indices = take_first + take_second
                leftover = candidates[need:] + take_first
                remaining = [leftover[i] for i in rng.permutation(len(leftover))]
            pass_cohorts.append([valid_equities[i] for i in batch_indices])
        return pass_cohorts

    @classmethod
    def _milestone_median_keys(cls, m: int) -> Tuple[str, ...]:
        keys: Tuple[str, ...] = (f"ret_{m}d_50", f"ret_{m}h_50")
        if m == 1:
            keys = keys + ("day1_ret_50",)
        elif m == 2:
            keys = keys + ("cum2d_ret_50",)
        return keys

    @classmethod
    def _extract_horizon_quantiles(
        cls, row: Dict[str, Any], target_h: int
    ) -> Tuple[float, float, float]:
        ret_50 = cls._first_finite_float(
            row, (f"ret_{target_h}d_50", f"ret_{target_h}h_50", "cum2d_ret_50"), 0.0
        )
        ret_10 = cls._first_finite_float(
            row, (f"ret_{target_h}d_10", f"ret_{target_h}h_10", "cum2d_ret_10"), ret_50 - 0.01
        )
        ret_90 = cls._first_finite_float(
            row, (f"ret_{target_h}d_90", f"ret_{target_h}h_90", "cum2d_ret_90"), ret_50 + 0.01
        )
        return ret_10, ret_50, ret_90

    @classmethod
    def _extract_horizon_quantile_grid(
        cls, row: Dict[str, Any], target_h: int
    ) -> Tuple[List[float], List[float]]:
        qs: List[float] = []
        vals: List[float] = []
        for q_level, tag in (
            (0.05, "05"),
            (0.10, "10"),
            (0.25, "25"),
            (0.50, "50"),
            (0.75, "75"),
            (0.90, "90"),
            (0.95, "95"),
        ):
            keys: Tuple[str, ...] = (f"ret_{target_h}d_{tag}", f"ret_{target_h}h_{tag}")
            if tag in ("10", "50", "90"):
                keys = keys + (f"cum2d_ret_{tag}",)
            val = cls._first_finite_float(row, keys, float("nan"))
            if math.isfinite(val):
                qs.append(q_level)
                vals.append(val)
        return qs, vals

    @classmethod
    def _compute_horizon_ranking_features(
        cls, row: Dict[str, Any], target_h: int
    ) -> Dict[str, float]:
        ret_10, ret_50, ret_90 = cls._extract_horizon_quantiles(row, target_h)
        spread_raw = cls._first_finite_float(
            row, (f"spread_{target_h}d", f"spread_{target_h}h"), ret_90 - ret_10
        )
        spread_80 = max(1e-4, spread_raw)
        denom_skew = max(1e-4, ret_50 - ret_10)
        skew = (ret_90 - ret_50) / denom_skew
        denom_down_skew = max(1e-4, ret_90 - ret_50)
        down_skew = (ret_50 - ret_10) / denom_down_skew
        qs, vals = cls._extract_horizon_quantile_grid(row, target_h)
        try:
            if len(qs) >= 2:
                p_win = float(
                    interpolate_win_probability(
                        qs, np.array(vals, dtype=np.float64)
                    )
                )
            else:
                p_win = float(
                    interpolate_win_probability(
                        [0.10, 0.50, 0.90],
                        np.array([ret_10, ret_50, ret_90], dtype=np.float64),
                    )
                )
        except Exception:
            p_win = 0.50
        cone_sharpe = ret_50 / spread_80
        convexity_score = (ret_50 if ret_50 > 0 else 0.0) * min(3.0, max(0.0, skew))
        bearish_convexity_score = (
            (-ret_50 if ret_50 < 0 else 0.0) * min(3.0, max(0.0, down_skew))
        )
        return {
            "ret_50": ret_50,
            "spread_80": spread_80,
            "skew": skew,
            "down_skew": down_skew,
            "p_win": p_win,
            "win_prob": p_win,
            "cone_sharpe": cone_sharpe,
            "convexity_score": convexity_score,
            "bearish_convexity_score": bearish_convexity_score,
        }

    @staticmethod
    def rank_candidates(
        candidates: List[Dict[str, Any]],
        ranking_mode: str = "q50",
        ascending: bool = False,
        direction: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Ranks candidates by the specified objective."""
        if direction is not None:
            is_bearish = str(direction).strip().lower() in ("bear", "bearish", "short")
        else:
            is_bearish = bool(ascending)

        def _get_key(s: Dict[str, Any]) -> Any:
            r50 = MultiPassScreener._first_finite_float(s, ("ret_50",), 0.0)
            sp80 = max(
                1e-4,
                MultiPassScreener._first_finite_float(
                    s, ("spread_80", "volatility_spread"), 0.02
                ),
            )
            p_win = MultiPassScreener._first_finite_float(s, ("p_win", "win_prob"), 0.5)
            skew = MultiPassScreener._first_finite_float(s, ("skew",), 0.0)

            if ranking_mode == "q50":
                return -r50 if is_bearish else r50
            elif ranking_mode == "cone_sharpe":
                val = r50 / sp80
                return -val if is_bearish else val
            elif ranking_mode == "win_prob":
                return -p_win if is_bearish else p_win
            elif ranking_mode == "convexity":
                if is_bearish:
                    if "down_skew" in s:
                        d_skew = MultiPassScreener._first_finite_float(s, ("down_skew",), 0.0)
                    elif "ret_10" in s and "ret_90" in s:
                        r10 = MultiPassScreener._first_finite_float(s, ("ret_10",), r50 - 0.01)
                        r90 = MultiPassScreener._first_finite_float(s, ("ret_90",), r50 + 0.01)
                        d_skew = (r50 - r10) / max(1e-4, r90 - r50)
                    elif skew > 1e-4:
                        d_skew = 1.0 / skew
                    else:
                        d_skew = 1.0
                    default_bear_conv = (-r50 if r50 < 0 else 0.0) * min(3.0, max(0.0, d_skew))
                    bear_conv = MultiPassScreener._first_finite_float(
                        s, ("bearish_convexity_score",), default_bear_conv
                    )
                    return (bear_conv, -r50)
                default_conv = (r50 if r50 > 0 else 0.0) * min(3.0, max(0.0, skew))
                return MultiPassScreener._first_finite_float(
                    s, ("convexity_score",), default_conv
                )
            elif ranking_mode == "volatility":
                if is_bearish:
                    # Prefer bearish (r50 < 0) stocks with highest volatility (sp80 descending);
                    # if fewer than top_n are bearish, fall back to least-bullish then highest sp80.
                    return (1, sp80, -r50) if r50 < 0 else (0, -r50, sp80)
                return sp80
            elif ranking_mode == "intraday_0d":
                val = MultiPassScreener._first_finite_float(
                    s, ("ret_0d_50", "ret_0h_50"), r50
                )
                return -val if is_bearish else val
            elif ranking_mode in ("conviction", "consensus"):
                conv_keys = (
                    ("bear_conviction_score", "conviction_score")
                    if is_bearish
                    else ("conviction_score",)
                )
                conv_raw = None
                for ck in conv_keys:
                    v = s.get(ck)
                    if (
                        v is not None
                        and not isinstance(v, (bool, np.bool_))
                        and isinstance(v, (int, float, np.floating, np.integer))
                        and math.isfinite(float(v))
                    ):
                        conv_raw = float(v)
                        break
                if conv_raw is not None:
                    if is_bearish:
                        return (1, conv_raw, -r50) if r50 < 0 else (0, -r50, conv_raw)
                    return (1, conv_raw, r50) if r50 > 0 else (0, r50, conv_raw)
                # Fallback before conviction_score is aggregated (per-pass cohort ranking);
                # return a 3-tuple so mixed finite/missing conviction rows never raise TypeError.
                val = r50 / sp80
                return (-1, -val if is_bearish else val, -r50 if is_bearish else r50)
            return -r50 if is_bearish else r50

        return sorted(candidates, key=_get_key, reverse=True)

    @staticmethod
    def apply_sector_cap(
        candidates: List[Dict[str, Any]],
        max_per_sector: int = 0,
        top_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Filters candidates ensuring no sector exceeds max_per_sector."""
        if max_per_sector <= 0:
            return candidates[:top_n] if top_n is not None else candidates

        selected: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {}
        for s in candidates:
            sec = str(s.get("sector") or "Equities")
            if counts.get(sec, 0) < max_per_sector:
                selected.append(s)
                counts[sec] = counts.get(sec, 0) + 1
            if top_n is not None and len(selected) >= top_n:
                break
        return selected

    @staticmethod
    def apply_term_alignment_filter(
        candidates: List[Dict[str, Any]],
        direction: str = "bull",
    ) -> List[Dict[str, Any]]:
        """Filters candidates strictly matching directional trajectory."""
        filtered: List[Dict[str, Any]] = []
        for s in candidates:
            aligned_flag = bool(s.get("aligned", False))
            term_aligned = str(s.get("term_aligned") or "")
            r50 = MultiPassScreener._first_finite_float(s, ("ret_50",), 0.0)

            if direction == "bull":
                if term_aligned == "bull_aligned" or (aligned_flag and r50 > 0):
                    filtered.append(s)
            elif direction == "bear":
                if term_aligned == "bear_aligned" or (aligned_flag and r50 < 0):
                    filtered.append(s)
            else:
                if aligned_flag:
                    filtered.append(s)
        return filtered

    @staticmethod
    def _is_dual_screener(screener: Any) -> bool:
        """Returns True if screener is a dual_1d_1h checkpoint."""
        if bool(getattr(screener, "is_dual", False)):
            return True
        hp = getattr(screener, "hp", None) or {}
        if isinstance(hp, dict):
            return (
                hp.get("resolution") == "dual_1d_1h"
                or hp.get("model_type") == "dual_market_query"
            )
        return False

    def _is_pure_hourly_screener(
        self, screener: Any, run_id: Optional[str] = None
    ) -> bool:
        """Returns True if screener is a pure 1h checkpoint (not dual_1d_1h)."""
        if self._is_dual_screener(screener):
            return False
        hp = getattr(screener, "hp", None) or {}
        if isinstance(hp, dict):
            hp_int = str(hp.get("interval") or hp.get("data_interval") or "").strip().lower()
            hp_res = str(hp.get("resolution") or "").strip().lower()
            hp_unit = str(hp.get("horizon_unit") or "").strip().lower()
            if hp_int == "1h" or hp_res == "1h" or hp_unit == "h":
                return True
        for attr, expected in (("interval", "1h"), ("resolution", "1h"), ("horizon_unit", "h")):
            if str(getattr(screener, attr, "") or "").strip().lower() == expected:
                return True
        if run_id and self.registry is not None and hasattr(self.registry, "get_model_detail"):
            try:
                detail = self.registry.get_model_detail(run_id)
                if isinstance(detail, dict) and (
                    str(detail.get("resolution") or "").lower() == "1h"
                    or str(detail.get("horizon_unit") or "").lower() == "h"
                ):
                    return True
            except Exception:
                pass
        return False

    def _resolve_ensemble_models(
        self,
        db: Any,
        model_run: Optional[str] = None,
        ensemble_members: Optional[List[Dict[str, Any]]] = None,
        active_run_id: str = "default",
    ) -> Tuple[bool, List[Dict[str, Any]], str]:
        """Resolves whether this screening run is an ensemble and resolves constituent models."""
        members: List[Dict[str, Any]] = []
        is_ensemble = False
        clean_model = (model_run or "").strip()
        if not clean_model or clean_model == "active":
            resolved_run_id = (active_run_id or "").strip() or "default"
        else:
            resolved_run_id = clean_model
        if resolved_run_id == "root":
            resolved_run_id = "default"

        if ensemble_members:
            is_ensemble = True
            members = list(ensemble_members)
            resolved_run_id = (
                clean_model
                if clean_model and clean_model not in ("active", "default", "root")
                else "ad_hoc_ensemble"
            )
        elif resolved_run_id:
            cfg = (
                db.get_model_config(resolved_run_id)
                if (db is not None and hasattr(db, "get_model_config"))
                else None
            )
            cfg_is_ensemble = isinstance(cfg, dict) and (
                cfg.get("kind") == "ensemble" or bool(cfg.get("members"))
            )
            if resolved_run_id.startswith("ens") or cfg_is_ensemble:
                is_ensemble = True
                if isinstance(cfg, dict) and cfg.get("members"):
                    members = list(cfg["members"])

        return is_ensemble, members, resolved_run_id

    def screen_row_to_prediction_payload(
        self,
        row: Dict[str, Any],
        milestones: List[int],
        quantiles: List[float],
        screen_category: str,
        model_type: str,
        lookback: int,
        horizon_unit: str = "d",
        resolution: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Reconstructs full probability cone and summary from a screening result row."""
        anchor_date = to_yyyy_mm_dd(row.get("last_date", datetime.now(timezone.utc).strftime("%Y-%m-%d")))
        anchor_close = self._first_finite_float(row, ("last_close", "price_usd"), 1.0)
        if anchor_close <= 0.0:
            anchor_close = 1.0
        anchor_ts = (
            to_iso_timestamp(row.get("last_date"))
            if (horizon_unit != "d" or resolution == "dual_1d_1h")
            else None
        )

        q_round = [round(float(q), 2) for q in quantiles]
        pred_mat = np.zeros((len(milestones), len(quantiles)), dtype=np.float64)

        for h_i, m in enumerate(milestones):
            legacy = "day1_ret" if m == 1 else ("cum2d_ret" if m == 2 else None)
            k50 = (f"ret_{m}d_50", f"ret_{m}h_50") + ((f"{legacy}_50",) if legacy else ())
            k10 = (f"ret_{m}d_10", f"ret_{m}h_10") + ((f"{legacy}_10",) if legacy else ())
            k90 = (f"ret_{m}d_90", f"ret_{m}h_90") + ((f"{legacy}_90",) if legacy else ())
            r50 = self._first_finite_float(row, k50, 0.0)
            r10 = self._first_finite_float(
                row, k10, r50 - 0.01 if legacy and f"{legacy}_50" in row else 0.0
            )
            r90 = self._first_finite_float(
                row, k90, r50 + 0.01 if legacy and f"{legacy}_50" in row else 0.0
            )

            r05 = self._first_finite_float(row, (f"ret_{m}d_05", f"ret_{m}h_05"), float("nan"))
            r25 = self._first_finite_float(row, (f"ret_{m}d_25", f"ret_{m}h_25"), float("nan"))
            r75 = self._first_finite_float(row, (f"ret_{m}d_75", f"ret_{m}h_75"), float("nan"))
            r95 = self._first_finite_float(row, (f"ret_{m}d_95", f"ret_{m}h_95"), float("nan"))

            for q_i, q_val in enumerate(q_round):
                if q_val == 0.10:
                    pred_mat[h_i, q_i] = r10
                elif q_val == 0.50:
                    pred_mat[h_i, q_i] = r50
                elif q_val == 0.90:
                    pred_mat[h_i, q_i] = r90
                elif q_val == 0.25 and math.isfinite(r25):
                    pred_mat[h_i, q_i] = float(r25)
                elif q_val == 0.75 and math.isfinite(r75):
                    pred_mat[h_i, q_i] = float(r75)
                elif q_val == 0.05 and math.isfinite(r05):
                    pred_mat[h_i, q_i] = float(r05)
                elif q_val == 0.95 and math.isfinite(r95):
                    pred_mat[h_i, q_i] = float(r95)
                else:
                    # Linear interpolation
                    if q_val <= 0.10:
                        pred_mat[h_i, q_i] = r10 - (r50 - r10) * ((0.10 - q_val) / 0.40)
                    elif q_val <= 0.50:
                        pred_mat[h_i, q_i] = r10 + (r50 - r10) * ((q_val - 0.10) / 0.40)
                    elif q_val <= 0.90:
                        pred_mat[h_i, q_i] = r50 + (r90 - r50) * ((q_val - 0.50) / 0.40)
                    else:
                        pred_mat[h_i, q_i] = r90 + (r90 - r50) * ((q_val - 0.90) / 0.40)

        try:
            cone, summary = build_cone_and_summary(
                anchor_date=anchor_date,
                anchor_close=anchor_close,
                milestones=milestones,
                quantiles=quantiles,
                pred_cum_returns=pred_mat,
                horizon_unit=horizon_unit,
                anchor_timestamp=anchor_ts,
            )
        except TypeError:
            cone, summary = build_cone_and_summary(
                anchor_date=anchor_date,
                anchor_close=anchor_close,
                milestones=milestones,
                quantiles=quantiles,
                pred_cum_returns=pred_mat,
            )

        payload: Dict[str, Any] = {
            "ticker": str(row["ticker"]).upper().strip(),
            "name": str(row.get("name") or row["ticker"]),
            "sector": str(row.get("sector") or "Equities"),
            "universe": str(row.get("universe") or "custom"),
            "is_index": bool(row.get("is_index", False)),
            "anchor_date": anchor_date,
            "anchor_close": anchor_close,
            "screen_category": screen_category,
            "model_type": model_type,
            "lookback": lookback,
            "milestones": milestones,
            "quantiles": quantiles,
            "horizon_unit": horizon_unit,
            "cone": cone,
            "summary": summary,
        }
        if resolution is not None:
            payload["resolution"] = resolution
        if anchor_ts:
            payload["anchor_timestamp"] = anchor_ts
        return payload

    @staticmethod
    def _rebase_daily_df_to_intraday(
        daily_df: pd.DataFrame,
        dual_live_close: pd.Series,
        dual_rem_frac: pd.Series,
        daily_milestones: List[int],
        quantiles: List[float],
        target_eod_milestones: List[int],
    ) -> pd.DataFrame:
        """Re-bases open-session rows of a 1d member DataFrame onto the live dual intraday anchor."""
        out_df = daily_df.copy()
        daily_ms = sorted({int(m) for m in daily_milestones if int(m) > 0})
        q_list = sorted({float(q) for q in quantiles})
        if out_df.empty or not daily_ms or not q_list:
            return out_df

        max_daily_m = max(daily_ms)
        rebased_ms = [int(m) for m in target_eod_milestones if 0 <= int(m) <= max_daily_m]
        if not rebased_ms:
            return out_df

        rem_frac = pd.to_numeric(dual_rem_frac.reindex(out_df.index), errors="coerce").fillna(0.0)
        live_c = pd.to_numeric(dual_live_close.reindex(out_df.index), errors="coerce")
        prior_c = (
            pd.to_numeric(out_df["last_close"], errors="coerce")
            if "last_close" in out_df.columns
            else pd.Series(np.nan, index=out_df.index)
        )
        open_mask = (
            (rem_frac > 0.0)
            & np.isfinite(prior_c)
            & (prior_c > 0.0)
            & np.isfinite(live_c)
            & (live_c > 0.0)
        )
        if not open_mask.any():
            return out_df

        def _candidate_cols(m_val: int, q_tag: str) -> List[str]:
            cols = [f"ret_{m_val}d_{q_tag}"]
            if m_val == 1:
                cols.append(f"day1_ret_{q_tag}")
            elif m_val == 2:
                cols.append(f"cum2d_ret_{q_tag}")
            return cols

        active_q_tags: List[str] = []
        for q_val in q_list:
            q_tag = f"{int(round(q_val * 100)):02d}"
            if any(
                col in out_df.columns
                for m_val in daily_ms
                for col in _candidate_cols(m_val, q_tag)
            ):
                active_q_tags.append(q_tag)
        if not active_q_tags:
            return out_df

        open_idx = out_df.index[open_mask]
        d_tensor = np.full((len(open_idx), len(daily_ms), len(active_q_tags)), np.nan, dtype=np.float64)
        for h_i, m_val in enumerate(daily_ms):
            for q_i, q_tag in enumerate(active_q_tags):
                src_col = next((c for c in _candidate_cols(m_val, q_tag) if c in out_df.columns), None)
                if src_col is not None:
                    d_tensor[:, h_i, q_i] = pd.to_numeric(
                        out_df.loc[open_idx, src_col], errors="coerce"
                    ).to_numpy(dtype=np.float64)

        finite_rows = np.all(np.isfinite(d_tensor), axis=(1, 2))
        if not finite_rows.any():
            return out_df

        valid_open_idx = open_idx[finite_rows]
        rebased = realign_daily_batch_to_intraday(
            daily_preds_batch=d_tensor[finite_rows],
            daily_milestones=daily_ms,
            prior_closes=prior_c.loc[valid_open_idx].to_numpy(dtype=np.float64),
            live_closes=live_c.loc[valid_open_idx].to_numpy(dtype=np.float64),
            target_eod_milestones=rebased_ms,
        )

        for h_j, m_val in enumerate(rebased_ms):
            for q_i, q_tag in enumerate(active_q_tags):
                col = f"ret_{m_val}d_{q_tag}"
                if col not in out_df.columns:
                    out_df[col] = np.nan
                out_df.loc[valid_open_idx, col] = rebased[:, h_j, q_i]
                if m_val == 1 and f"day1_ret_{q_tag}" in out_df.columns:
                    out_df.loc[valid_open_idx, f"day1_ret_{q_tag}"] = rebased[:, h_j, q_i]
                elif m_val == 2 and f"cum2d_ret_{q_tag}" in out_df.columns:
                    out_df.loc[valid_open_idx, f"cum2d_ret_{q_tag}"] = rebased[:, h_j, q_i]

        return out_df

    def run_screen(
        self,
        db: Any,
        universes: str | List[str] = "all",
        ranking_mode: str = "q50",
        target_horizon: Optional[Union[int, str]] = None,
        num_passes: int = 1,
        cohort_fraction: float = 0.5,
        top_n: int = 10,
        min_price: float = 5.0,
        min_adv_usd: float = 0.0,
        min_price_currency: str = "usd",
        interval: str = "auto",
        batch_size: int = 128,
        refresh_data: bool = False,
        save_all_screened: bool = False,
        model_run: Optional[str] = None,
        active_run_id: str = "default",
        ensemble_members: Optional[List[Dict[str, Any]]] = None,
        require_term_alignment: bool = False,
        max_per_sector: int = 0,
        allow_partial_daily: bool = False,
        min_ticker_ic: Optional[float] = None,
        min_ticker_hit_rate: Optional[float] = None,
        keep_unrated_reliability: bool = False,
        job_ctx: Any = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Executes balanced multi-pass randomized cohort consensus screening."""
        t0 = time.time()
        top_n = max(1, min(100, int(top_n)))
        min_price = max(0.0, float(min_price))
        min_adv_usd = max(0.0, float(min_adv_usd))
        num_passes = max(1, int(num_passes))
        cohort_fraction = max(0.01, min(1.0, float(cohort_fraction)))
        rng = np.random.default_rng(seed)

        if job_ctx and hasattr(job_ctx, "check_cancelled"):
            job_ctx.check_cancelled()

        # Step 0: Resolve model / ensemble
        is_ensemble, ens_members, used_run_id = self._resolve_ensemble_models(
            db=db,
            model_run=model_run,
            ensemble_members=ensemble_members,
            active_run_id=active_run_id,
        )

        loaded_screeners: List[Tuple[Any, float, Path, str]] = []
        if is_ensemble:
            if not ens_members:
                raise ValueError(f"Ensemble '{used_run_id}' has no constituent members.")
            for m in ens_members:
                m_run = m.get("run_id")
                m_weight = float(m.get("weight", 1.0))
                s_m, p_m, r_m = self.inference_engine.resolve_screener_and_run_id(
                    model_run=m_run, active_run_id=active_run_id
                )
                loaded_screeners.append((s_m, m_weight, p_m, r_m))
            used_path = "ensemble:" + "+".join(m.get("run_id", "") for m in ens_members)
            primary_screener = loaded_screeners[0][0]
        else:
            s_single, p_single, r_single = self.inference_engine.resolve_screener_and_run_id(
                model_run=model_run, active_run_id=active_run_id
            )
            loaded_screeners.append((s_single, 1.0, p_single, r_single))
            used_path = str(p_single)
            used_run_id = r_single or used_run_id
            primary_screener = s_single

        # Determine resolution & horizon unit
        has_dual = any(self._is_dual_screener(s) for s, _, _, _ in loaded_screeners)
        has_pure_hourly = any(
            self._is_pure_hourly_screener(s, r_m) for s, _, _, r_m in loaded_screeners
        )
        all_pure_hourly = all(
            self._is_pure_hourly_screener(s, r_m) for s, _, _, r_m in loaded_screeners
        )
        if interval == "auto":
            active_interval = "1h" if (has_dual or has_pure_hourly) else "1d"
        else:
            active_interval = interval
        # Dual 1d+1h models forecast daily EOD milestones ("d"); only pure 1h uses "h".
        horizon_unit = "h" if (active_interval == "1h" and not has_dual) else "d"
        saved_resolution = "dual_1d_1h" if has_dual else active_interval
        requires_hourly = has_dual or has_pure_hourly or (active_interval == "1h")

        has_rel_filter = (
            (min_ticker_ic is not None and not (isinstance(min_ticker_ic, str) and min_ticker_ic.strip() == ""))
            or (
                min_ticker_hit_rate is not None
                and not (isinstance(min_ticker_hit_rate, str) and min_ticker_hit_rate.strip() == "")
            )
        )
        if has_rel_filter and (not has_dual) and (
            horizon_unit == "h" or active_interval == "1h" or all_pure_hourly
        ):
            raise ValueError(
                "Historical per-ticker IC / Hit-Rate pre-filtering is currently only available for "
                "daily (1d) and dual-resolution (dual_1d_1h) models, not pure hourly (1h) screens."
            )

        if is_ensemble:
            milestones = sorted(
                {
                    int(m)
                    for s_m, _, _, _ in loaded_screeners
                    for m in (s_m.hp.get("milestones") or [1, 2])
                }
            )
            member_q_grids = [
                [float(q) for q in (getattr(s_m, "quantiles", None) or [0.10, 0.50, 0.90])]
                for s_m, _, _, _ in loaded_screeners
            ]
            quantiles = resolve_common_quantile_grid(member_q_grids) or [
                float(q) for q in primary_screener.quantiles
            ]
        else:
            milestones = [int(m) for m in (primary_screener.hp.get("milestones") or [1, 2])]
            quantiles = [float(q) for q in primary_screener.quantiles]
        has_20d = 20 in milestones
        has_3d = 3 in milestones
        has_5d = 5 in milestones

        # Resolve target milestone
        parsed_target_h = parse_target_horizon(target_horizon)
        if parsed_target_h is not None and parsed_target_h in milestones:
            target_h = parsed_target_h
        else:
            if parsed_target_h is not None:
                logger.warning(
                    "Requested target_horizon=%r not in model milestones %s; falling back to default.",
                    target_horizon,
                    milestones,
                )
            if 2 in milestones:
                target_h = 2
            elif 5 in milestones:
                target_h = 5
            else:
                pos_m = [m for m in milestones if m > 0]
                target_h = pos_m[0] if pos_m else milestones[0]

        # Resolve universe candidate symbols
        try:
            resolved_tickers = self.market_data.resolve_universe_selection(
                universes, interval="1d", db=db
            )
        except TypeError:
            resolved_tickers = self.market_data.resolve_universe_selection(
                universes, interval="1d"
            )
        if not resolved_tickers:
            raise ValueError(f"No tickers resolved for universes '{universes}'.")

        # Step 1: Strict separation of macro anchors and indexes
        meta_registry = StockMetadataRegistry() if StockMetadataRegistry is not None else None
        macro_anchors: List[str] = []
        index_symbols: List[str] = []
        equity_symbols: List[str] = []

        for sym in resolved_tickers:
            is_macro = meta_registry.is_context_only(sym) if meta_registry is not None else sym in [
                "EURUSD=X", "GBPUSD=X", "JPY=X", "KRW=X", "CHF=X", "GC=F", "BZ=F", "TLT", "^VIX"
            ]
            is_idx = sym.startswith("^") or (meta_registry is not None and meta_registry.ticker_to_is_index.get(sym, False))

            if is_macro:
                macro_anchors.append(sym)
            elif is_idx:
                index_symbols.append(sym)
            else:
                equity_symbols.append(sym)

        # Optional historical backtest IC / hit-rate reliability pre-filter on equities only
        # (macro anchors and global indexes are always retained for market context).
        rel_horizon = f"{target_h}{horizon_unit}"
        equity_symbols, reliability_filter_meta = filter_tickers_by_reliability(
            db=db,
            tickers=equity_symbols,
            config_id=used_run_id,
            min_ticker_ic=min_ticker_ic,
            min_ticker_hit_rate=min_ticker_hit_rate,
            keep_unrated=keep_unrated_reliability,
            horizon=rel_horizon,
        )

        # Refresh data if requested
        all_pool = list(dict.fromkeys(equity_symbols + index_symbols + macro_anchors))
        if refresh_data:
            if job_ctx and hasattr(job_ctx, "update"):
                job_ctx.update(progress=0.05, message="Refreshing market data parquet files...")
            self.market_data.update_cached_data(all_pool, interval="both" if requires_hourly else "1d", force_refresh=False)

        # Pre-compute FX rates and quant stats
        fx_rates = get_fx_to_usd_rates(self.market_data.data_dir)
        ticker_quant_stats: Dict[str, Dict[str, Any]] = {}
        valid_equities: List[str] = []

        primary_lookback = int(getattr(primary_screener, "lookback", 60))
        min_daily_bars = (
            max(20, math.ceil(primary_lookback / 7))
            if (all_pure_hourly or horizon_unit == "h")
            else primary_lookback
        )

        def _precompute_stats(sym: str) -> Optional[Tuple[str, Dict[str, Any], bool]]:
            try:
                df = self.market_data.loader.load(sym, interval="1d", auto_fetch=False)
                if (df is None or df.empty) and len(all_pool) <= 50:
                    df = self.market_data.loader.load(sym, interval="1d", auto_fetch=True)
                if df is None or df.empty or len(df) < min_daily_bars:
                    return None
                stats = compute_ticker_quant_stats(df, sym, fx_rates=fx_rates)
                return sym, stats, True
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=8) as executor:
            for res in executor.map(_precompute_stats, all_pool):
                if res is not None:
                    sym, stats, ok = res
                    ticker_quant_stats[sym] = stats
                    if sym in equity_symbols:
                        # Price filter in USD or local
                        price_chk = stats["price_usd"] if min_price_currency.lower() == "usd" else (stats["price_usd"] / stats["fx_to_usd"])
                        if price_chk >= min_price and stats["adv_20d_usd"] >= min_adv_usd:
                            valid_equities.append(sym)

        if not valid_equities and not index_symbols and not macro_anchors:
            raise ValueError(
                f"No candidate equities passed price (>= {min_price}) and liquidity (>= {min_adv_usd}) filters."
            )
        if not valid_equities and equity_symbols:
            raise ValueError(
                f"No candidate equities passed price (>= {min_price}) and liquidity (>= {min_adv_usd}) filters."
            )

        # Step 2: Balanced randomized cohort partitioning
        pass_cohorts = self._build_balanced_cohorts(
            valid_equities=valid_equities,
            num_passes=num_passes,
            cohort_fraction=cohort_fraction,
            rng=rng,
        )

        # Step 3: Run Passes
        # Prepare background market context fillers when screening small pools (e.g. Shortlist)
        max_mkt_ctx = max(
            [64]
            + [
                int(getattr(s, "hp", {}).get("market_context_size", 64) or 64)
                for s, _, _, _ in loaded_screeners
            ]
        )
        ctx_anchor_priority = [
            "SPY", "QQQ", "IWM", "DIA", "TLT", "IEF", "HYG",
            "EURUSD=X", "JPY=X", "GC=F", "BZ=F", "^VIX",
            "^GSPC", "^FTSE", "^GDAXI", "^N225",
        ]
        ctx_filler_anchors: List[str] = []
        ctx_filler_others: List[str] = []
        if len(all_pool) < max_mkt_ctx:
            list_stored_fn = getattr(self.market_data.loader, "list_stored_tickers", None)
            if callable(list_stored_fn):
                try:
                    stored_pool = [
                        str(s).strip().upper()
                        for s in list_stored_fn(interval=active_interval)
                        if s
                    ]
                    all_pool_set = set(all_pool)
                    stored_set = set(stored_pool) - all_pool_set
                    ctx_filler_anchors = [a for a in ctx_anchor_priority if a in stored_set]
                    anchor_set = set(ctx_filler_anchors)
                    ctx_filler_others = sorted([s for s in stored_set if s not in anchor_set])
                except Exception:
                    ctx_filler_anchors = []
                    ctx_filler_others = []

        # Map stock -> list of pass result rows
        stock_pass_results: Dict[str, List[Dict[str, Any]]] = {}
        index_pass_results: Dict[str, List[Dict[str, Any]]] = {}
        macro_pass_results: Dict[str, List[Dict[str, Any]]] = {}

        for p_idx, cohort in enumerate(pass_cohorts):
            if job_ctx and hasattr(job_ctx, "check_cancelled"):
                job_ctx.check_cancelled()
            if job_ctx and hasattr(job_ctx, "update"):
                prog_val = 0.10 + (p_idx / max(1, num_passes)) * 0.75
                job_ctx.update(
                    progress=prog_val,
                    message=f"Screening pass {p_idx + 1}/{num_passes} (cohort size={len(cohort)})...",
                    current_step=p_idx + 1,
                    total_steps=num_passes,
                )

            base_pass_pool = list(dict.fromkeys(cohort + index_symbols + macro_anchors))
            if len(base_pass_pool) < max_mkt_ctx and (ctx_filler_anchors or ctx_filler_others):
                pool_with_anchors = list(dict.fromkeys(base_pass_pool + ctx_filler_anchors))
                need_more = max(0, max_mkt_ctx - len(pool_with_anchors))
                if need_more > 0 and ctx_filler_others:
                    if len(ctx_filler_others) <= need_more:
                        sampled_others = list(ctx_filler_others)
                    else:
                        pick_idx = rng.choice(len(ctx_filler_others), size=need_more, replace=False)
                        sampled_others = [ctx_filler_others[i] for i in pick_idx]
                    pass_screen_pool = list(dict.fromkeys(pool_with_anchors + sampled_others))
                else:
                    pass_screen_pool = pool_with_anchors
            else:
                pass_screen_pool = base_pass_pool

            # Run inference (single or blended ensemble)
            with self.inference_engine.inference_lock:
                if is_ensemble:
                    has_dual_member = any(self._is_dual_screener(s) for s, _, _, _ in loaded_screeners)
                    member_dfs: List[Tuple[pd.DataFrame, float, bool, bool, List[int], List[float]]] = []
                    for m_idx, (s_m_cached, w_m, _, r_m_cached) in enumerate(loaded_screeners):
                        m_run = (
                            ens_members[m_idx].get("run_id") or ens_members[m_idx].get("checkpoint_path")
                            if m_idx < len(ens_members)
                            else None
                        )
                        s_m = s_m_cached
                        if m_run:
                            try:
                                s_m, _, _ = self.inference_engine.resolve_screener_and_run_id(
                                    model_run=m_run, active_run_id=active_run_id
                                )
                            except Exception:
                                s_m = s_m_cached
                        sync_screener_device(s_m, getattr(self.inference_engine, "device", None))
                        m_is_dual = self._is_dual_screener(s_m)
                        m_is_pure_1h = (not m_is_dual) and (
                            self._is_pure_hourly_screener(s_m, m_run or r_m_cached)
                            or (not has_dual_member and active_interval == "1h")
                        )
                        m_interval = "1h" if (m_is_dual or m_is_pure_1h) else "1d"
                        m_ms = [
                            int(m)
                            for m in (
                                getattr(s_m, "hp", {}).get("milestones")
                                or ([0, 1, 2, 3, 5] if m_is_dual else [1, 2])
                            )
                        ]
                        m_q = [float(q) for q in (getattr(s_m, "quantiles", None) or [0.10, 0.50, 0.90])]
                        prev_allow_partial = getattr(s_m, "allow_partial_daily", False)
                        # Force 1d members onto prior completed close C_{t-1} when mixed with dual_1d_1h
                        s_m.allow_partial_daily = (
                            False if (has_dual_member and not m_is_dual and not m_is_pure_1h)
                            else bool(allow_partial_daily)
                        )
                        try:
                            try:
                                df_m = s_m.screen(
                                    tickers=pass_screen_pool,
                                    interval=m_interval,
                                    batch_size=batch_size,
                                    min_price=0.0,
                                )
                                if not df_m.empty:
                                    member_dfs.append((df_m, float(w_m), m_is_dual, m_is_pure_1h, m_ms, m_q))
                            except Exception as exc:
                                if is_cuda_oom(exc) and getattr(s_m, "device", None) is not None:
                                    self.inference_engine.switch_to_cpu_on_oom()
                                    s_m.device = self.inference_engine.device
                                    s_m.model.to(self.inference_engine.device)
                                    df_m = s_m.screen(
                                        tickers=pass_screen_pool,
                                        interval=m_interval,
                                        batch_size=batch_size,
                                        min_price=0.0,
                                    )
                                    if not df_m.empty:
                                        member_dfs.append((df_m, float(w_m), m_is_dual, m_is_pure_1h, m_ms, m_q))
                                else:
                                    logger.warning("Ensemble member failed pass inference: %s", exc)
                        finally:
                            s_m.allow_partial_daily = prev_allow_partial

                    if not member_dfs:
                        continue

                    # Blend member DataFrames across ticker union & superset of return columns
                    indexed_entries = [
                        (
                            m_df.drop_duplicates(subset=["ticker"], keep="first").set_index("ticker"),
                            float(w_m),
                            m_is_dual,
                            m_is_pure_1h,
                            m_ms,
                            m_q,
                        )
                        for m_df, w_m, m_is_dual, m_is_pure_1h, m_ms, m_q in member_dfs
                    ]
                    pass_has_dual = any(e[2] for e in indexed_entries)
                    pass_has_daily = any((not e[2]) and (not e[3]) for e in indexed_entries)
                    pass_is_mixed_dual = pass_has_dual and pass_has_daily

                    # Order priority for metadata backfill: dual members first in mixed mode, else member order
                    ordered_for_meta = (
                        [e for e in indexed_entries if e[2]] + [e for e in indexed_entries if not e[2]]
                        if pass_is_mixed_dual
                        else indexed_entries
                    )
                    union_tickers: List[str] = list(
                        dict.fromkeys(
                            t for e in ordered_for_meta for t in e[0].index.tolist()
                        )
                    )
                    union_index = pd.Index(union_tickers, name="ticker")

                    if pass_is_mixed_dual:
                        target_eod_ms = sorted({int(m) for e in indexed_entries for m in e[4]})
                        # Coalesce live intraday anchor across all dual members
                        dual_live_close = pd.Series(np.nan, index=union_index, dtype=np.float64)
                        dual_rem_frac = pd.Series(np.nan, index=union_index, dtype=np.float64)
                        for m_idx_df, _, m_is_dual, _, _, _ in indexed_entries:
                            if not m_is_dual:
                                continue
                            if "last_close" in m_idx_df.columns:
                                dual_live_close = dual_live_close.combine_first(
                                    pd.to_numeric(m_idx_df["last_close"], errors="coerce")
                                )
                            if "rem_session_frac" in m_idx_df.columns:
                                dual_rem_frac = dual_rem_frac.combine_first(
                                    pd.to_numeric(m_idx_df["rem_session_frac"], errors="coerce")
                                )
                        dual_rem_frac = dual_rem_frac.fillna(0.0)

                        indexed_members: List[Tuple[pd.DataFrame, float]] = []
                        for m_idx_df, w_m, m_is_dual, m_is_pure_1h, m_ms, m_q in indexed_entries:
                            if m_is_dual:
                                m_adj = m_idx_df.copy()
                                m_rem = (
                                    pd.to_numeric(m_adj["rem_session_frac"], errors="coerce").fillna(0.0)
                                    if "rem_session_frac" in m_adj.columns
                                    else dual_rem_frac.reindex(m_adj.index).fillna(0.0)
                                )
                                closed_m = m_rem <= 0.0
                                if closed_m.any():
                                    for c in m_adj.columns:
                                        if re.match(r"^ret_0d_\d+$", c):
                                            m_adj.loc[closed_m, c] = 0.0
                                indexed_members.append((m_adj, w_m))
                            elif not m_is_pure_1h:
                                m_adj = self._rebase_daily_df_to_intraday(
                                    daily_df=m_idx_df,
                                    dual_live_close=dual_live_close,
                                    dual_rem_frac=dual_rem_frac,
                                    daily_milestones=m_ms,
                                    quantiles=m_q,
                                    target_eod_milestones=target_eod_ms,
                                )
                                indexed_members.append((m_adj, w_m))
                            else:
                                indexed_members.append((m_idx_df, w_m))
                    else:
                        indexed_members = [(e[0], e[1]) for e in indexed_entries]

                    # Build union-indexed base_df with metadata backfilled from subsequent members
                    _derived_drop = {
                        "volatility_spread", "ret_50", "spread_80", "skew", "down_skew",
                        "win_prob", "p_win", "cone_sharpe", "convexity_score",
                        "bearish_convexity_score",
                    }

                    def _strip_stale_and_ret(df_in: pd.DataFrame) -> pd.DataFrame:
                        drop_c = [
                            c for c in df_in.columns
                            if c.startswith("price_")
                            or c.startswith("spread_")
                            or c in _derived_drop
                            or re.match(r"^ret_\d+[dh]_\d+$", c)
                            or c in (
                                "day1_ret_10", "day1_ret_50", "day1_ret_90",
                                "cum2d_ret_10", "cum2d_ret_50", "cum2d_ret_90",
                                "cum3d_ret_10", "cum3d_ret_50", "cum3d_ret_90",
                                "cum5d_ret_10", "cum5d_ret_50", "cum5d_ret_90",
                                "cum20d_ret_10", "cum20d_ret_50", "cum20d_ret_90",
                            )
                        ]
                        return df_in.drop(columns=drop_c, errors="ignore")

                    base_df = _strip_stale_and_ret(ordered_for_meta[0][0]).reindex(union_index)
                    for e in ordered_for_meta[1:]:
                        base_df = base_df.combine_first(_strip_stale_and_ret(e[0]).reindex(union_index))
                    base_df = base_df.reindex(union_index)

                    # Blend superset of return columns with per-column active weight normalization
                    all_ret_cols: List[str] = []
                    for m_idx_df, _ in indexed_members:
                        for c in m_idx_df.columns:
                            if (
                                re.match(r"^ret_\d+[dh]_\d+$", c)
                                or c in ("day1_ret_10", "day1_ret_50", "day1_ret_90", "cum2d_ret_10", "cum2d_ret_50", "cum2d_ret_90")
                            ) and c not in all_ret_cols:
                                all_ret_cols.append(c)

                    for col in all_ret_cols:
                        num_series = pd.Series(0.0, index=base_df.index, dtype=np.float64)
                        den_series = pd.Series(0.0, index=base_df.index, dtype=np.float64)
                        for m_idx_df, w_m in indexed_members:
                            if col in m_idx_df.columns:
                                vals = (
                                    pd.to_numeric(m_idx_df[col], errors="coerce")
                                    .reindex(base_df.index)
                                    .astype(np.float64)
                                )
                                valid = np.isfinite(vals)
                                if valid.any():
                                    num_series.loc[valid] += vals.loc[valid] * w_m
                                    den_series.loc[valid] += w_m
                        has_any = den_series > 1e-12
                        blended_col = pd.Series(np.nan, index=base_df.index, dtype=np.float64)
                        blended_col.loc[has_any] = num_series.loc[has_any] / den_series.loc[has_any]
                        base_df[col] = blended_col

                    # Recompute per-milestone blended spread_{m}{u} and price_{m}{u}_{10,50,90}
                    last_px_s = (
                        pd.to_numeric(base_df["last_close"], errors="coerce")
                        if "last_close" in base_df.columns
                        else pd.Series(np.nan, index=base_df.index, dtype=np.float64)
                    )
                    blended_mu = sorted(
                        {
                            (int(m_match.group(1)), m_match.group(2))
                            for c in all_ret_cols
                            for m_match in [re.match(r"^ret_(\d+)([dh])_\d+$", c)]
                            if m_match
                        }
                    )
                    # Enforce monotonic non-crossing quantiles per (milestone, unit) post-blend
                    for m_val, u_tag in blended_mu:
                        q_cols_for_mu = sorted(
                            (
                                (int(qm.group(1)), c)
                                for c in all_ret_cols
                                for qm in [re.match(rf"^ret_{m_val}{u_tag}_(\d+)$", c)]
                                if qm and c in base_df.columns
                            ),
                            key=lambda item: item[0],
                        )
                        if len(q_cols_for_mu) >= 2:
                            col_names = [c for _, c in q_cols_for_mu]
                            mat = base_df[col_names].to_numpy(dtype=np.float64, copy=True)
                            for row_i in range(mat.shape[0]):
                                row_vals = mat[row_i]
                                fin_idx = np.where(np.isfinite(row_vals))[0]
                                if len(fin_idx) >= 2:
                                    row_vals[fin_idx] = np.sort(row_vals[fin_idx])
                            base_df[col_names] = mat

                    for m_val, u_tag in blended_mu:
                        c10, c50, c90 = f"ret_{m_val}{u_tag}_10", f"ret_{m_val}{u_tag}_50", f"ret_{m_val}{u_tag}_90"
                        if c10 in base_df.columns and c90 in base_df.columns:
                            base_df[f"spread_{m_val}{u_tag}"] = base_df[c90] - base_df[c10]
                        valid_px = np.isfinite(last_px_s) & (last_px_s > 0.0)
                        for q_tag, c_ret in (("10", c10), ("50", c50), ("90", c90)):
                            if c_ret in base_df.columns:
                                r_vals = pd.to_numeric(base_df[c_ret], errors="coerce")
                                ok = valid_px & np.isfinite(r_vals)
                                px_col = pd.Series(np.nan, index=base_df.index, dtype=np.float64)
                                clamped_r = np.clip(r_vals.loc[ok], -20.0, 20.0)
                                px_col.loc[ok] = np.round(last_px_s.loc[ok] * np.exp(clamped_r), 4)
                                base_df[f"price_{m_val}{u_tag}_{q_tag}"] = px_col

                    # Compute index-aligned, NaN-safe ensemble sign agreement & median std
                    median_ret_cols = [c for c in all_ret_cols if c.endswith("_50")]
                    ref_candidates = [
                        f"ret_{target_h}d_50",
                        f"ret_{target_h}h_50",
                        "ret_2d_50",
                        "cum2d_ret_50",
                        "ret_1d_50",
                        "day1_ret_50",
                    ] + median_ret_cols + all_ret_cols
                    ref_col = next((c for c in ref_candidates if c in base_df.columns), None)

                    if ref_col:
                        member_ref_vals = [
                            pd.to_numeric(m_idx_df[ref_col], errors="coerce").reindex(base_df.index)
                            for m_idx_df, _ in indexed_members
                            if ref_col in m_idx_df.columns
                        ]
                        if member_ref_vals:
                            ref_mat = pd.concat(member_ref_vals, axis=1)
                            vals = ref_mat.to_numpy(dtype=np.float64)
                            valid = np.isfinite(vals)
                            valid_count = valid.sum(axis=1)
                            pos_count = (valid & (vals > 0.0)).sum(axis=1)

                            agreement = np.ones(len(base_df), dtype=np.float64)
                            med_std = np.zeros(len(base_df), dtype=np.float64)
                            has_valid = valid_count > 0
                            if has_valid.any():
                                pos_frac = pos_count[has_valid] / valid_count[has_valid]
                                agreement[has_valid] = np.maximum(pos_frac, 1.0 - pos_frac)
                                finite_vals = np.where(valid, vals, np.nan)
                                med_std[has_valid] = np.nanstd(finite_vals[has_valid], axis=1)

                            base_df["ensemble_sign_agreement"] = pd.Series(
                                agreement, index=base_df.index, dtype=np.float64
                            )
                            base_df["ensemble_median_std"] = pd.Series(
                                med_std, index=base_df.index, dtype=np.float64
                            )

                    pass_df = base_df.reset_index()
                else:
                    # Single model screening
                    sync_screener_device(primary_screener, getattr(self.inference_engine, "device", None))
                    prev_allow_partial = getattr(primary_screener, "allow_partial_daily", False)
                    primary_screener.allow_partial_daily = bool(allow_partial_daily)
                    try:
                        try:
                            pass_df = primary_screener.screen(
                                tickers=pass_screen_pool,
                                interval=active_interval,
                                batch_size=batch_size,
                                min_price=0.0,
                            )
                        except Exception as exc:
                            if is_cuda_oom(exc) and getattr(primary_screener, "device", None) is not None:
                                self.inference_engine.switch_to_cpu_on_oom()
                                primary_screener.device = self.inference_engine.device
                                primary_screener.model.to(self.inference_engine.device)
                                pass_df = primary_screener.screen(
                                    tickers=pass_screen_pool,
                                    interval=active_interval,
                                    batch_size=batch_size,
                                    min_price=0.0,
                                )
                            else:
                                raise
                    finally:
                        primary_screener.allow_partial_daily = prev_allow_partial

            if pass_df.empty:
                continue

            # Record per-stock results for this pass
            records = pass_df.to_dict(orient="records")
            # Separate cohort equities to rank top hits for this pass (non-mutating enrichment)
            cohort_set = {str(t).upper().strip() for t in cohort}
            cohort_recs = [
                {**r, **self._compute_horizon_ranking_features(r, target_h)}
                for r in records
                if str(r["ticker"]).upper().strip() in cohort_set and not r.get("is_index", False)
            ]

            # Rank cohort for bullish and bearish top_hits recording
            ranked_cohort = self.rank_candidates(cohort_recs, ranking_mode=ranking_mode, ascending=False)
            pass_top_symbols = {str(r["ticker"]).upper().strip() for r in ranked_cohort[:top_n]}
            ranked_bear_cohort = self.rank_candidates(
                cohort_recs, ranking_mode=ranking_mode, ascending=True, direction="bear"
            )
            pass_bear_top_symbols = {
                str(r["ticker"]).upper().strip() for r in ranked_bear_cohort[:top_n]
            }

            # Store records
            for r in records:
                sym = str(r["ticker"]).upper().strip()
                r["is_top_hit"] = (sym in pass_top_symbols)
                r["is_bear_top_hit"] = (sym in pass_bear_top_symbols)
                if sym in equity_symbols:
                    stock_pass_results.setdefault(sym, []).append(r)
                elif sym in index_symbols:
                    index_pass_results.setdefault(sym, []).append(r)
                elif sym in macro_anchors:
                    macro_pass_results.setdefault(sym, []).append(r)

        if not stock_pass_results and not index_pass_results and not macro_pass_results:
            raise ValueError(f"Screening produced no valid outputs across {num_passes} passes.")

        # Step 4: Aggregate across passes per stock and compute discovery metrics
        aggregated_stocks: List[Dict[str, Any]] = []

        for sym, p_rows in stock_pass_results.items():
            appearances = len(p_rows)
            top_hits = sum(1 for r in p_rows if r.get("is_top_hit", False))
            hit_rate = top_hits / max(1, appearances)
            bear_top_hits = sum(1 for r in p_rows if r.get("is_bear_top_hit", False))
            bear_hit_rate = bear_top_hits / max(1, appearances)

            # Average numeric fields across passes
            base_row = self._aggregate_pass_rows(p_rows)

            stats = ticker_quant_stats.get(sym, {})
            base_row["currency"] = stats.get("currency", infer_ticker_currency(sym))
            base_row["fx_to_usd"] = stats.get("fx_to_usd", 1.0)
            base_row["price_usd"] = stats.get("price_usd", float(base_row.get("last_close") or 1.0) * base_row["fx_to_usd"])
            base_row["adv_20d_usd"] = stats.get("adv_20d_usd", 0.0)
            raw_vol = stats.get("realized_vol_20d")
            if (
                raw_vol is None
                or isinstance(raw_vol, (bool, np.bool_))
                or not isinstance(raw_vol, (int, float, np.floating, np.integer))
                or not math.isfinite(float(raw_vol))
                or float(raw_vol) <= 0.0
            ):
                base_row["realized_vol_20d"] = _DEFAULT_DAILY_REALIZED_VOL
            else:
                base_row["realized_vol_20d"] = float(raw_vol)
            base_row["appearances"] = appearances
            base_row["top_hits"] = top_hits
            base_row["hit_rate"] = hit_rate
            base_row["bear_top_hits"] = bear_top_hits
            base_row["bear_hit_rate"] = bear_hit_rate

            # Primary directional metrics at target horizon
            ret_10, ret_50, ret_90 = self._extract_horizon_quantiles(base_row, target_h)
            feats = self._compute_horizon_ranking_features(base_row, target_h)
            spread_80 = feats["spread_80"]
            skew = feats["skew"]
            down_skew = feats["down_skew"]
            p_win = feats["p_win"]
            cone_sharpe = feats["cone_sharpe"]
            convexity_score = feats["convexity_score"]
            bearish_convexity_score = feats["bearish_convexity_score"]

            last_px = float(base_row.get("last_close") or 0.0)
            if last_px > 0:
                base_row.setdefault("price_10", round(last_px * math.exp(max(-20.0, min(20.0, ret_10))), 4))
                base_row.setdefault("price_50", round(last_px * math.exp(max(-20.0, min(20.0, ret_50))), 4))
                base_row.setdefault("price_90", round(last_px * math.exp(max(-20.0, min(20.0, ret_90))), 4))
            base_row.setdefault("volatility_spread", spread_80)
            sigma_move = self._compute_sigma_move(
                ret_50=ret_50,
                realized_vol_20d=base_row["realized_vol_20d"],
                target_h=target_h,
                horizon_unit=horizon_unit,
            )

            # Term alignment check
            pos_milestones = sorted([m for m in milestones if m > 0])
            if len(pos_milestones) >= 2:
                m_rets = [
                    self._first_finite_float(base_row, self._milestone_median_keys(m), 0.0)
                    for m in pos_milestones
                ]
                is_bull_traj = all(r > 0 for r in m_rets) and all(m_rets[i] <= m_rets[i+1] for i in range(len(m_rets)-1))
                is_bear_traj = all(r < 0 for r in m_rets) and all(m_rets[i] >= m_rets[i+1] for i in range(len(m_rets)-1))
                if is_bull_traj:
                    term_aligned = "bull_aligned"
                elif is_bear_traj:
                    term_aligned = "bear_aligned"
                else:
                    term_aligned = "mixed"
            else:
                term_aligned = "bull_aligned" if ret_50 > 0 else "bear_aligned"

            aligned_flag = (term_aligned in ("bull_aligned", "bear_aligned"))

            # Stability metrics across passes
            pass_rets = [
                self._first_finite_float(
                    r, (f"ret_{target_h}d_50", f"ret_{target_h}h_50", "cum2d_ret_50"), 0.0
                )
                for r in p_rows
            ]
            pass_ret_std = float(np.std(pass_rets)) if len(pass_rets) > 1 else 0.0
            consensus_sign = 1 if ret_50 >= 0 else -1
            pass_sign_consistency = float(np.mean([1.0 if (r >= 0 if consensus_sign > 0 else r < 0) else 0.0 for r in pass_rets]))

            # Conviction score composite (0..100) — keep bullish conviction_score for parity
            # and compute directional bear_conviction_score using bear_hit_rate so bearish picks
            # are not penalized by 35 pts in bearish conviction ranking.
            ens_agree = self._first_finite_float(base_row, ("ensemble_sign_agreement",), 1.0)
            conviction_score = float(
                compute_conviction_score(
                    p_win=p_win,
                    cone_sharpe=cone_sharpe,
                    sign_consistency=pass_sign_consistency,
                    hit_rate=hit_rate,
                    ensemble_sign_agreement=ens_agree,
                )
            )
            bear_conviction_score = float(
                compute_conviction_score(
                    p_win=p_win,
                    cone_sharpe=cone_sharpe,
                    sign_consistency=pass_sign_consistency,
                    hit_rate=bear_hit_rate,
                    ensemble_sign_agreement=ens_agree,
                )
            )

            base_row.update({
                "ret_50": ret_50,
                "spread_80": spread_80,
                "skew": skew,
                "down_skew": down_skew,
                "win_prob": p_win,
                "p_win": p_win,
                "cone_sharpe": cone_sharpe,
                "convexity_score": convexity_score,
                "bearish_convexity_score": bearish_convexity_score,
                "sigma_move": sigma_move,
                "term_aligned": term_aligned,
                "aligned": aligned_flag,
                "pass_ret_std": pass_ret_std,
                "pass_sign_consistency": pass_sign_consistency,
                "conviction_score": round(conviction_score, 1),
                "bear_conviction_score": round(bear_conviction_score, 1),
            })
            aggregated_stocks.append(base_row)

        # Sector alpha calculation
        sector_medians: Dict[str, float] = {}
        sector_groups: Dict[str, List[float]] = {}
        for s in aggregated_stocks:
            sec = str(s.get("sector") or "Equities")
            sector_groups.setdefault(sec, []).append(s["ret_50"])
        for sec, rets in sector_groups.items():
            sector_medians[sec] = float(np.median(rets))
        for s in aggregated_stocks:
            sec = str(s.get("sector") or "Equities")
            s["sector_alpha"] = round(s["ret_50"] - sector_medians.get(sec, 0.0), 6)

        # Apply filtering & ranking
        # 1. Bullish list
        bull_candidates = list(aggregated_stocks)
        if require_term_alignment:
            bull_candidates = self.apply_term_alignment_filter(bull_candidates, direction="bull")
        ranked_bull = self.rank_candidates(bull_candidates, ranking_mode=ranking_mode, ascending=False)
        top_bull_list = self.apply_sector_cap(ranked_bull, max_per_sector=max_per_sector, top_n=top_n)

        # 2. Bearish list
        bear_candidates = list(aggregated_stocks)
        if require_term_alignment:
            bear_candidates = self.apply_term_alignment_filter(bear_candidates, direction="bear")
        ranked_bear = self.rank_candidates(
            bear_candidates, ranking_mode=ranking_mode, ascending=True, direction="bear"
        )
        top_bear_list = self.apply_sector_cap(ranked_bear, max_per_sector=max_per_sector, top_n=top_n)

        # 3. Volatility list
        ranked_vol = self.rank_candidates(aggregated_stocks, ranking_mode="volatility", ascending=False)
        top_vol_list = self.apply_sector_cap(ranked_vol, max_per_sector=max_per_sector, top_n=top_n)

        # 4. Indexes & Macro Assets
        def _aggregate_pool(pool_dict: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
            agg: List[Dict[str, Any]] = []
            for s_sym, rows in pool_dict.items():
                b = self._aggregate_pass_rows(rows)

                # Recompute horizon-derived metrics (especially after ensemble passes strip stale member-0 cols)
                ret_10, ret_50, ret_90 = self._extract_horizon_quantiles(b, target_h)
                feats = self._compute_horizon_ranking_features(b, target_h)
                spread_80 = feats["spread_80"]
                p_win = feats["p_win"]
                cone_sharpe = feats["cone_sharpe"]
                last_px = float(b.get("last_close") or 0.0)
                if last_px > 0:
                    b.setdefault("price_10", round(last_px * math.exp(max(-20.0, min(20.0, ret_10))), 4))
                    b.setdefault("price_50", round(last_px * math.exp(max(-20.0, min(20.0, ret_50))), 4))
                    b.setdefault("price_90", round(last_px * math.exp(max(-20.0, min(20.0, ret_90))), 4))
                b.setdefault("volatility_spread", spread_80)

                pos_milestones = sorted([m for m in milestones if m > 0])
                if len(pos_milestones) >= 2:
                    m_rets = [
                        self._first_finite_float(b, self._milestone_median_keys(m), 0.0)
                        for m in pos_milestones
                    ]
                    if all(r > 0 for r in m_rets) and all(
                        m_rets[i] <= m_rets[i + 1] for i in range(len(m_rets) - 1)
                    ):
                        term_aligned = "bull_aligned"
                    elif all(r < 0 for r in m_rets) and all(
                        m_rets[i] >= m_rets[i + 1] for i in range(len(m_rets) - 1)
                    ):
                        term_aligned = "bear_aligned"
                    else:
                        term_aligned = "mixed"
                else:
                    term_aligned = "bull_aligned" if ret_50 > 0 else "bear_aligned"

                pass_rets = [
                    self._first_finite_float(
                        r, (f"ret_{target_h}d_50", f"ret_{target_h}h_50", "cum2d_ret_50"), 0.0
                    )
                    for r in rows
                ]
                pass_ret_std = float(np.std(pass_rets)) if len(pass_rets) > 1 else 0.0
                consensus_sign = 1 if ret_50 >= 0 else -1
                pass_sign_consistency = float(
                    np.mean(
                        [
                            1.0 if (r >= 0 if consensus_sign > 0 else r < 0) else 0.0
                            for r in pass_rets
                        ]
                    )
                )
                ens_agree = self._first_finite_float(b, ("ensemble_sign_agreement",), 1.0)
                conviction_score = float(
                    compute_conviction_score(
                        p_win=p_win,
                        cone_sharpe=cone_sharpe,
                        sign_consistency=pass_sign_consistency,
                        hit_rate=None,
                        ensemble_sign_agreement=ens_agree,
                    )
                )

                b.update({
                    "ret_50": ret_50,
                    "spread_80": spread_80,
                    "skew": feats["skew"],
                    "down_skew": feats["down_skew"],
                    "win_prob": p_win,
                    "p_win": p_win,
                    "cone_sharpe": cone_sharpe,
                    "convexity_score": feats["convexity_score"],
                    "bearish_convexity_score": feats["bearish_convexity_score"],
                    "term_aligned": term_aligned,
                    "aligned": term_aligned in ("bull_aligned", "bear_aligned"),
                    "pass_ret_std": pass_ret_std,
                    "pass_sign_consistency": pass_sign_consistency,
                    "conviction_score": round(conviction_score, 1),
                })
                agg.append(b)
            return agg

        agg_indexes = _aggregate_pool(index_pass_results)
        agg_macros = _aggregate_pool(macro_pass_results)

        # Sort indexes by standard benchmark order
        agg_indexes.sort(
            key=lambda x: BENCHMARK_ORDER.index(x["ticker"]) if x["ticker"] in BENCHMARK_ORDER else 99
        )

        def clean_records(sub_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            cleaned: List[Dict[str, Any]] = []
            for r in sub_list:
                c_r: Dict[str, Any] = {}
                for k, v in r.items():
                    if isinstance(v, (np.bool_, bool)):
                        c_r[k] = bool(v)
                    elif isinstance(v, (np.floating, float)):
                        fv = float(v)
                        c_r[k] = round(fv, 6) if math.isfinite(fv) else 0.0
                    elif isinstance(v, (np.integer, int)):
                        c_r[k] = int(v)
                    else:
                        c_r[k] = v

                if has_3d and "ret_3d_50" in c_r:
                    c_r["cum3d_ret_50"] = c_r.get("ret_3d_50")
                    c_r["cum3d_ret_10"] = c_r.get("ret_3d_10")
                    c_r["cum3d_ret_90"] = c_r.get("ret_3d_90")
                    c_r["price_3d_50"] = c_r.get("price_3d_50")
                if has_5d and "ret_5d_50" in c_r:
                    c_r["cum5d_ret_50"] = c_r.get("ret_5d_50")
                    c_r["cum5d_ret_10"] = c_r.get("ret_5d_10")
                    c_r["cum5d_ret_90"] = c_r.get("ret_5d_90")
                    c_r["price_5d_50"] = c_r.get("price_5d_50")

                if not has_20d:
                    c_r["cum20d_ret_50"] = None
                    c_r["price_20d_10"] = None
                    c_r["price_20d_50"] = None
                    c_r["price_20d_90"] = None

                cleaned.append(c_r)
            return cleaned

        clean_bull = clean_records(top_bull_list)
        clean_bear = clean_records(top_bear_list)
        clean_vol = clean_records(top_vol_list)
        clean_idx = clean_records(agg_indexes)
        clean_macro = clean_records(agg_macros)

        # Step 5: Build Hit Predictions
        is_dual_primary = (
            self._is_dual_screener(primary_screener)
            or (
                DualResMarketQueryPatchTST is not None
                and isinstance(getattr(primary_screener, "model", None), DualResMarketQueryPatchTST)
            )
        )
        is_mq = (
            MarketQueryPatchTST is not None
            and isinstance(getattr(primary_screener, "model", None), MarketQueryPatchTST)
        )
        if is_ensemble:
            model_type = "ensemble"
        elif is_dual_primary:
            model_type = "dual_market_query"
        elif is_mq:
            model_type = "market_query"
        else:
            model_type = "patchtst"
        lookback = int(getattr(primary_screener, "lookback", 60))

        hit_map: Dict[str, Dict[str, Any]] = {}
        category_tags: Dict[str, List[str]] = {}

        def register_hits(rows: List[Dict[str, Any]], cat_label: str) -> None:
            for r in rows:
                sym = str(r["ticker"]).upper().strip()
                category_tags.setdefault(sym, [])
                if cat_label not in category_tags[sym]:
                    category_tags[sym].append(cat_label)
                if sym not in hit_map:
                    hit_map[sym] = r

        register_hits(clean_bull, "bullish")
        register_hits(clean_bear, "bearish")
        register_hits(clean_vol, "volatility")
        register_hits(clean_idx, "index")
        register_hits(clean_macro, "macro")

        if save_all_screened:
            register_hits(clean_records(aggregated_stocks), "screened")

        hit_predictions: List[Dict[str, Any]] = []
        for sym, r in hit_map.items():
            cat_str = ",".join(category_tags.get(sym, ["screen"]))
            hit_predictions.append(
                self.screen_row_to_prediction_payload(
                    row=r,
                    milestones=milestones,
                    quantiles=quantiles,
                    screen_category=cat_str,
                    model_type=model_type,
                    lookback=lookback,
                    horizon_unit=horizon_unit,
                    resolution=saved_resolution,
                )
            )

        duration = round(time.time() - t0, 3)
        results_payload = {
            "top_bullish": clean_bull,
            "top_bearish": clean_bear,
            "top_volatility": clean_vol,
            "indexes": clean_idx,
            "macro_assets": clean_macro,
            "milestones": milestones,
            "quantiles": quantiles,
            "num_passes": num_passes,
            "cohort_fraction": cohort_fraction,
            "ranking_mode": ranking_mode,
            "target_horizon": target_h,
            "reliability_filter": reliability_filter_meta if reliability_filter_meta.get("active") else None,
            "require_term_alignment": require_term_alignment,
            "max_per_sector": max_per_sector,
        }

        if isinstance(universes, str):
            universe_label = universes
        elif isinstance(universes, (list, tuple)) and len(universes) == 1:
            universe_label = str(universes[0])
        else:
            universe_label = str(universes)

        save_kwargs = dict(
            universe=universe_label,
            top_n=top_n,
            min_price=min_price,
            interval=active_interval,
            total_candidates=len(resolved_tickers),
            total_screened=len(aggregated_stocks) + len(agg_indexes) + len(agg_macros),
            checkpoint_path=str(used_path),
            duration_sec=duration,
            results_payload=results_payload,
            hit_predictions=hit_predictions,
            run_id=used_run_id,
        )

        try:
            saved_run = db.save_screening_run(
                **save_kwargs,
                resolution=saved_resolution,
                horizon_unit=horizon_unit,
            )
        except TypeError:
            saved_run = db.save_screening_run(**save_kwargs)

        if isinstance(saved_run, dict) and "results_payload" not in saved_run:
            saved_run["results_payload"] = results_payload

        if job_ctx and hasattr(job_ctx, "update"):
            job_ctx.update(progress=1.0, message="Screening complete.")

        return saved_run
