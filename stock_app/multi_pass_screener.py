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
    from src.models.market_query import MarketQueryPatchTST
except ImportError:
    MarketQueryPatchTST = None  # type: ignore[misc,assignment]

from stock_app.optimizer import (
    blend_aligned_quantiles,
    interpolate_win_probability,
    realign_daily_batch_to_intraday,
    realign_daily_to_intraday_anchor,
)

logger = logging.getLogger(__name__)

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
    def rank_candidates(
        candidates: List[Dict[str, Any]],
        ranking_mode: str = "q50",
        ascending: bool = False,
    ) -> List[Dict[str, Any]]:
        """Ranks candidates by the specified objective."""
        def _get_key(s: Dict[str, Any]) -> float:
            r50 = float(s.get("ret_50") or 0.0)
            sp80 = max(1e-4, float(s.get("spread_80") or s.get("volatility_spread") or 0.02))
            p_win = float(s.get("p_win") or s.get("win_prob") or 0.5)
            skew = float(s.get("skew") or 0.0)

            if ranking_mode == "q50":
                return r50
            elif ranking_mode == "cone_sharpe":
                return r50 / sp80
            elif ranking_mode == "win_prob":
                return p_win
            elif ranking_mode == "convexity":
                return float(s.get("convexity_score") or ((r50 if r50 > 0 else 0.0) * min(3.0, max(0.0, skew))))
            elif ranking_mode == "volatility":
                return sp80
            elif ranking_mode == "intraday_0d":
                return float(s.get("ret_0d_50") or r50)
            return r50

        return sorted(candidates, key=_get_key, reverse=not ascending)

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
            r50 = float(s.get("ret_50") or 0.0)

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
        resolved_run_id = model_run or active_run_id or "default"

        if ensemble_members:
            is_ensemble = True
            members = list(ensemble_members)
            resolved_run_id = model_run or "ad_hoc_ensemble"
        elif resolved_run_id and (
            resolved_run_id.startswith("ens")
            or (hasattr(db, "get_model_config") and db.get_model_config(resolved_run_id))
        ):
            is_ensemble = True
            cfg = db.get_model_config(resolved_run_id) if hasattr(db, "get_model_config") else None
            if cfg and "members" in cfg:
                members = cfg["members"]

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
    ) -> Dict[str, Any]:
        """Reconstructs full probability cone and summary from a screening result row."""
        anchor_date = to_yyyy_mm_dd(row.get("last_date", datetime.now(timezone.utc).strftime("%Y-%m-%d")))
        anchor_close = float(row.get("last_close") or row.get("price_usd") or 1.0)
        anchor_ts = to_iso_timestamp(row.get("last_date")) if horizon_unit != "d" else None

        q_round = [round(float(q), 2) for q in quantiles]
        pred_mat = np.zeros((len(milestones), len(quantiles)), dtype=np.float64)

        for h_i, m in enumerate(milestones):
            r10 = float(row.get(f"ret_{m}d_10") or row.get(f"ret_{m}h_10") or 0.0)
            r50 = float(row.get(f"ret_{m}d_50") or row.get(f"ret_{m}h_50") or 0.0)
            r90 = float(row.get(f"ret_{m}d_90") or row.get(f"ret_{m}h_90") or 0.0)

            if r10 == 0.0 and r90 == 0.0:
                if m == 1 and "day1_ret_50" in row and row.get("day1_ret_50") is not None:
                    r50 = float(row.get("day1_ret_50") or 0.0)
                    r10 = float(row.get("day1_ret_10") or (r50 - 0.01))
                    r90 = float(row.get("day1_ret_90") or (r50 + 0.01))
                elif m == 2 and "cum2d_ret_50" in row and row.get("cum2d_ret_50") is not None:
                    r50 = float(row.get("cum2d_ret_50") or 0.0)
                    r10 = float(row.get("cum2d_ret_10") or (r50 - 0.01))
                    r90 = float(row.get("cum2d_ret_90") or (r50 + 0.01))

            r25 = row.get(f"ret_{m}d_25") or row.get(f"ret_{m}h_25")
            r75 = row.get(f"ret_{m}d_75") or row.get(f"ret_{m}h_75")
            r05 = row.get(f"ret_{m}d_05") or row.get(f"ret_{m}h_05")
            r95 = row.get(f"ret_{m}d_95") or row.get(f"ret_{m}h_95")

            for q_i, q_val in enumerate(q_round):
                if q_val == 0.10:
                    pred_mat[h_i, q_i] = r10
                elif q_val == 0.50:
                    pred_mat[h_i, q_i] = r50
                elif q_val == 0.90:
                    pred_mat[h_i, q_i] = r90
                elif q_val == 0.25 and r25 is not None:
                    pred_mat[h_i, q_i] = float(r25)
                elif q_val == 0.75 and r75 is not None:
                    pred_mat[h_i, q_i] = float(r75)
                elif q_val == 0.05 and r05 is not None:
                    pred_mat[h_i, q_i] = float(r05)
                elif q_val == 0.95 and r95 is not None:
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

        return {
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
            "cone": cone,
            "summary": summary,
        }

    def run_screen(
        self,
        db: Any,
        universes: str | List[str] = "all",
        ranking_mode: str = "q50",
        target_horizon: Optional[int] = None,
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
            primary_screener = s_single

        # Determine resolution & horizon unit
        requires_hourly = any(getattr(s, "is_dual", False) for s, _, _, _ in loaded_screeners)
        if interval == "auto":
            active_interval = "1h" if (requires_hourly or getattr(primary_screener, "is_dual", False)) else "1d"
        else:
            active_interval = interval
        horizon_unit = "h" if active_interval == "1h" else "d"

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

        def _precompute_stats(sym: str) -> Optional[Tuple[str, Dict[str, Any], bool]]:
            try:
                df = self.market_data.loader.load(sym, interval="1d", auto_fetch=False)
                if (df is None or df.empty) and len(all_pool) <= 50:
                    df = self.market_data.loader.load(sym, interval="1d", auto_fetch=True)
                if df is None or df.empty or len(df) < getattr(primary_screener, "lookback", 60):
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
        N_eq = len(valid_equities)
        if N_eq == 0:
            pass_cohorts = [[] for _ in range(num_passes)]
        else:
            # In multi-pass mode, always subsample (default 50% if 1.0 was passed) so passes
            # evaluate genuinely distinct randomized peer cohorts instead of identical 100% lists.
            eff_cf = 0.50 if (num_passes > 1 and cohort_fraction >= 0.999 and N_eq >= 4) else cohort_fraction
            c_size = max(1, int(round(N_eq * eff_cf)))
            if num_passes == 1:
                if eff_cf >= 1.0:
                    pass_cohorts = [valid_equities]
                else:
                    pass_cohorts = [list(rng.choice(valid_equities, size=c_size, replace=False))]
            else:
                # Build balanced appearances so every stock appears an equal number of times
                target_appearances = max(1, int(math.ceil(num_passes * c_size / max(1, N_eq))))
                all_perm = np.concatenate([rng.permutation(N_eq) for _ in range(target_appearances + 1)])
                pass_cohorts = []
                cur_idx = 0
                for r in range(num_passes):
                    if cur_idx + c_size > len(all_perm):
                        all_perm = np.concatenate([all_perm, rng.permutation(N_eq)])
                    batch_indices = all_perm[cur_idx : cur_idx + c_size]
                    cur_idx += c_size
                    cohort_tickers = list(dict.fromkeys([valid_equities[i] for i in batch_indices]))
                    pass_cohorts.append(cohort_tickers)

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
                    member_dfs: List[Tuple[pd.DataFrame, float]] = []
                    for m_idx, (s_m_cached, w_m, _, _) in enumerate(loaded_screeners):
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
                        prev_allow_partial = getattr(s_m, "allow_partial_daily", False)
                        s_m.allow_partial_daily = bool(allow_partial_daily)
                        try:
                            try:
                                df_m = s_m.screen(
                                    tickers=pass_screen_pool,
                                    interval="1d" if not getattr(s_m, "is_dual", False) else "1h",
                                    batch_size=batch_size,
                                    min_price=0.0,
                                )
                                if not df_m.empty:
                                    member_dfs.append((df_m, w_m))
                            except Exception as exc:
                                if is_cuda_oom(exc) and getattr(s_m, "device", None) is not None:
                                    self.inference_engine.switch_to_cpu_on_oom()
                                    s_m.device = self.inference_engine.device
                                    s_m.model.to(self.inference_engine.device)
                                    df_m = s_m.screen(
                                        tickers=pass_screen_pool,
                                        interval="1d" if not getattr(s_m, "is_dual", False) else "1h",
                                        batch_size=batch_size,
                                        min_price=0.0,
                                    )
                                    if not df_m.empty:
                                        member_dfs.append((df_m, w_m))
                                else:
                                    logger.warning("Ensemble member failed pass inference: %s", exc)
                        finally:
                            s_m.allow_partial_daily = prev_allow_partial

                    if not member_dfs:
                        continue

                    # Blend member DataFrames across superset of return columns with per-column active weight normalization
                    indexed_members = [(m_df.set_index("ticker"), float(w_m)) for m_df, w_m in member_dfs]
                    base_df = indexed_members[0][0].copy()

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
                                common = base_df.index.intersection(m_idx_df.index)
                                vals = pd.to_numeric(m_idx_df.loc[common, col], errors="coerce")
                                valid = vals.notna()
                                valid_idx = common[valid]
                                if len(valid_idx) > 0:
                                    num_series.loc[valid_idx] += vals.loc[valid_idx] * w_m
                                    den_series.loc[valid_idx] += w_m
                        has_any = den_series > 1e-12
                        blended_col = pd.Series(np.nan, index=base_df.index, dtype=np.float64)
                        blended_col.loc[has_any] = num_series.loc[has_any] / den_series.loc[has_any]
                        base_df[col] = blended_col

                    # Compute ensemble sign agreement & std
                    ref_candidates = ["ret_2d_50", "cum2d_ret_50", "ret_1d_50", "day1_ret_50"] + all_ret_cols
                    ref_col = next((c for c in ref_candidates if c in base_df.columns), None)

                    if ref_col:
                        member_ref_vals = []
                        for m_idx_df, _ in indexed_members:
                            common = base_df.index.intersection(m_idx_df.index)
                            if ref_col in m_idx_df.columns:
                                member_ref_vals.append(m_idx_df.loc[common, ref_col])

                        if member_ref_vals:
                            ref_mat = pd.concat(member_ref_vals, axis=1)
                            signs = np.sign(ref_mat.values)
                            pos_frac = np.nanmean(signs > 0, axis=1)
                            base_df["ensemble_sign_agreement"] = np.maximum(pos_frac, 1.0 - pos_frac)
                            base_df["ensemble_median_std"] = np.nanstd(ref_mat.values, axis=1)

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
            # Separate cohort equities to rank top hits for this pass
            cohort_recs = [r for r in records if r["ticker"] in cohort and not r.get("is_index", False)]

            # Rank cohort for top_hits recording
            ranked_cohort = self.rank_candidates(cohort_recs, ranking_mode=ranking_mode, ascending=False)
            pass_top_symbols = {r["ticker"] for r in ranked_cohort[:top_n]}

            # Store records
            for r in records:
                sym = str(r["ticker"]).upper().strip()
                r["is_top_hit"] = (sym in pass_top_symbols)
                if sym in equity_symbols:
                    stock_pass_results.setdefault(sym, []).append(r)
                elif sym in index_symbols:
                    index_pass_results.setdefault(sym, []).append(r)
                elif sym in macro_anchors:
                    macro_pass_results.setdefault(sym, []).append(r)

        if not stock_pass_results and not index_pass_results and not macro_pass_results:
            raise ValueError(f"Screening produced no valid outputs across {num_passes} passes.")

        if is_ensemble:
            milestones = sorted(
                list(
                    {
                        int(m)
                        for s_m, _, _, _ in loaded_screeners
                        for m in (s_m.hp.get("milestones") or [1, 2])
                    }
                )
            )
        else:
            milestones = [int(m) for m in (primary_screener.hp.get("milestones") or [1, 2])]
        quantiles = [float(q) for q in primary_screener.quantiles]
        has_20d = 20 in milestones
        has_3d = 3 in milestones
        has_5d = 5 in milestones

        # Resolve target milestone
        if target_horizon and target_horizon in milestones:
            target_h = target_horizon
        elif 2 in milestones:
            target_h = 2
        elif 5 in milestones:
            target_h = 5
        else:
            pos_m = [m for m in milestones if m > 0]
            target_h = pos_m[0] if pos_m else milestones[0]

        # Step 4: Aggregate across passes per stock and compute discovery metrics
        aggregated_stocks: List[Dict[str, Any]] = []

        for sym, p_rows in stock_pass_results.items():
            appearances = len(p_rows)
            top_hits = sum(1 for r in p_rows if r.get("is_top_hit", False))
            hit_rate = top_hits / max(1, appearances)

            # Average numeric fields across passes
            base_row = dict(p_rows[0])
            num_keys = [k for k, v in base_row.items() if isinstance(v, (int, float, np.floating, np.integer)) and k != "is_index"]
            for k in num_keys:
                base_row[k] = float(np.mean([float(r[k]) for r in p_rows if k in r and not np.isnan(float(r[k]))]))

            stats = ticker_quant_stats.get(sym, {})
            base_row["currency"] = stats.get("currency", infer_ticker_currency(sym))
            base_row["fx_to_usd"] = stats.get("fx_to_usd", 1.0)
            base_row["price_usd"] = stats.get("price_usd", float(base_row.get("last_close") or 1.0) * base_row["fx_to_usd"])
            base_row["adv_20d_usd"] = stats.get("adv_20d_usd", 0.0)
            base_row["realized_vol_20d"] = stats.get("realized_vol_20d", 0.25)
            base_row["appearances"] = appearances
            base_row["top_hits"] = top_hits
            base_row["hit_rate"] = hit_rate

            # Primary directional metrics at target horizon
            ret_50 = float(base_row.get(f"ret_{target_h}d_50") or base_row.get(f"ret_{target_h}h_50") or base_row.get("cum2d_ret_50") or 0.0)
            ret_10 = float(base_row.get(f"ret_{target_h}d_10") or base_row.get(f"ret_{target_h}h_10") or base_row.get("cum2d_ret_10") or (ret_50 - 0.01))
            ret_90 = float(base_row.get(f"ret_{target_h}d_90") or base_row.get(f"ret_{target_h}h_90") or base_row.get("cum2d_ret_90") or (ret_50 + 0.01))

            spread_80 = max(1e-4, float(base_row.get(f"spread_{target_h}d") or (ret_90 - ret_10)))
            last_px = float(base_row.get("last_close") or 0.0)
            if last_px > 0:
                base_row.setdefault("price_10", round(last_px * math.exp(ret_10), 4))
                base_row.setdefault("price_50", round(last_px * math.exp(ret_50), 4))
                base_row.setdefault("price_90", round(last_px * math.exp(ret_90), 4))
            base_row.setdefault("volatility_spread", spread_80)
            denom_skew = max(1e-4, ret_50 - ret_10)
            skew = (ret_90 - ret_50) / denom_skew

            # Interpolate win probability
            p_quantiles_vec = np.array([
                base_row.get(f"ret_{target_h}d_10", ret_10),
                ret_50,
                base_row.get(f"ret_{target_h}d_90", ret_90),
            ], dtype=np.float64)
            q_anchor = [0.10, 0.50, 0.90]
            try:
                p_win = float(interpolate_win_probability(q_anchor, p_quantiles_vec))
            except Exception:
                p_win = 0.50

            cone_sharpe = ret_50 / max(1e-4, spread_80)
            convexity_score = (ret_50 if ret_50 > 0 else 0.0) * min(3.0, max(0.0, skew))
            h_days = target_h if target_h is not None else 5
            sigma_move = ret_50 / max(1e-4, base_row["realized_vol_20d"] * math.sqrt(max(1, h_days)))

            # Term alignment check
            pos_milestones = sorted([m for m in milestones if m > 0])
            if len(pos_milestones) >= 2:
                m_rets = [float(base_row.get(f"ret_{m}d_50") or base_row.get(f"ret_{m}h_50") or 0.0) for m in pos_milestones]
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
            pass_rets = [float(r.get(f"ret_{target_h}d_50") or r.get("cum2d_ret_50") or 0.0) for r in p_rows]
            pass_ret_std = float(np.std(pass_rets)) if len(pass_rets) > 1 else 0.0
            consensus_sign = 1 if ret_50 >= 0 else -1
            pass_sign_consistency = float(np.mean([1.0 if (r >= 0 if consensus_sign > 0 else r < 0) else 0.0 for r in pass_rets]))

            # Conviction score composite (0..100)
            hit_comp = hit_rate * 35.0
            win_comp = abs(p_win - 0.5) * 2.0 * 25.0
            sharpe_comp = min(20.0, max(0.0, abs(cone_sharpe) * 10.0))
            stab_comp = pass_sign_consistency * 10.0
            ens_comp = float(base_row.get("ensemble_sign_agreement", 1.0)) * 10.0
            conviction_score = min(100.0, max(0.0, hit_comp + win_comp + sharpe_comp + stab_comp + ens_comp))

            base_row.update({
                "ret_50": ret_50,
                "spread_80": spread_80,
                "skew": skew,
                "win_prob": p_win,
                "p_win": p_win,
                "cone_sharpe": cone_sharpe,
                "convexity_score": convexity_score,
                "sigma_move": sigma_move,
                "term_aligned": term_aligned,
                "aligned": aligned_flag,
                "pass_ret_std": pass_ret_std,
                "pass_sign_consistency": pass_sign_consistency,
                "conviction_score": round(conviction_score, 1),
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
        ranked_bear = self.rank_candidates(bear_candidates, ranking_mode=ranking_mode, ascending=True)
        top_bear_list = self.apply_sector_cap(ranked_bear, max_per_sector=max_per_sector, top_n=top_n)

        # 3. Volatility list
        ranked_vol = self.rank_candidates(aggregated_stocks, ranking_mode="volatility", ascending=False)
        top_vol_list = self.apply_sector_cap(ranked_vol, max_per_sector=max_per_sector, top_n=top_n)

        # 4. Indexes & Macro Assets
        def _aggregate_pool(pool_dict: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
            agg: List[Dict[str, Any]] = []
            for s_sym, rows in pool_dict.items():
                b = dict(rows[0])
                for k in [k for k, v in b.items() if isinstance(v, (int, float, np.floating, np.integer)) and k != "is_index"]:
                    b[k] = float(np.mean([float(r[k]) for r in rows if k in r and not np.isnan(float(r[k]))]))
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
                    if isinstance(v, (np.floating, float)):
                        c_r[k] = round(float(v), 6) if not np.isnan(v) else 0.0
                    elif isinstance(v, (np.integer, int)):
                        c_r[k] = int(v)
                    elif isinstance(v, (np.bool_, bool)):
                        c_r[k] = bool(v)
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
        is_mq = (
            MarketQueryPatchTST is not None
            and isinstance(getattr(primary_screener, "model", None), MarketQueryPatchTST)
        )
        model_type = "market_query" if is_mq else "patchtst"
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
                resolution=active_interval,
                horizon_unit=horizon_unit,
            )
        except TypeError:
            saved_run = db.save_screening_run(**save_kwargs)

        if isinstance(saved_run, dict) and "results_payload" not in saved_run:
            saved_run["results_payload"] = results_payload

        if job_ctx and hasattr(job_ctx, "update"):
            job_ctx.update(progress=1.0, message="Screening complete.")

        return saved_run
