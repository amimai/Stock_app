"""Market screening service for Stock_app.

Manages market-wide screening execution under inference locks,
out-of-memory fallback, dynamic ranking, and hit prediction reconstruction.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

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
from stock_app.market_data import get_fx_to_usd_rates, infer_ticker_currency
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
    from src.models.market_query import DualResMarketQueryPatchTST, MarketQueryPatchTST  # noqa: E402
except ImportError:
    from src.models.market_query import MarketQueryPatchTST  # noqa: E402
    DualResMarketQueryPatchTST = None  # type: ignore[misc,assignment]

logger = logging.getLogger(__name__)


class ScreeningService:
    """Executes MarketScreener passes and reconstructs saved screening runs and cones."""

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
    def _is_dual_screener(screener: Any) -> bool:
        if bool(getattr(screener, "is_dual", False)):
            return True
        hp = getattr(screener, "hp", None) or {}
        return (
            hp.get("resolution") == "dual_1d_1h"
            or hp.get("model_type") == "dual_market_query"
        )

    @classmethod
    def _is_pure_hourly_screener(cls, screener: Any) -> bool:
        if cls._is_dual_screener(screener):
            return False
        hp = getattr(screener, "hp", None) or {}
        return (
            hp.get("resolution") == "1h"
            or hp.get("interval") == "1h"
            or hp.get("horizon_unit") == "h"
        )

    @staticmethod
    def _resolve_effective_run_id(
        model_run: Optional[str], active_run_id: str = "default"
    ) -> str:
        """Resolves the effective run_id following InferenceEngine semantics."""
        clean_model = (model_run or "").strip()
        if not clean_model or clean_model == "active":
            return (active_run_id or "").strip() or "default"
        return clean_model

    @staticmethod
    def _is_ensemble_run_id(db: Any, run_id: str) -> bool:
        """Returns True if run_id refers to an ensemble (by prefix or DB config)."""
        clean_id = (run_id or "").strip()
        if not clean_id or clean_id in ("default", "root"):
            return False
        if clean_id.startswith("ens"):
            return True
        if db is not None and hasattr(db, "get_model_config"):
            try:
                cfg = db.get_model_config(clean_id)
                if isinstance(cfg, dict) and (
                    cfg.get("kind") == "ensemble" or bool(cfg.get("members"))
                ):
                    return True
            except Exception:
                pass
        return False

    @staticmethod
    def _first_finite_float(row: Dict[str, Any], keys: Tuple[str, ...]) -> Optional[float]:
        """Returns the first present, non-None, finite float for keys, preserving 0.0."""
        for k in keys:
            val = row.get(k)
            if val is None:
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fval):
                return fval
        return None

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
        """Reconstructs full probability cone and summary from a MarketScreener result row."""
        anchor_date = to_yyyy_mm_dd(row["last_date"])
        anchor_close = float(row["last_close"])
        anchor_ts = (
            to_iso_timestamp(row["last_date"])
            if (horizon_unit != "d" or resolution == "dual_1d_1h")
            else None
        )

        def _get_float(keys: Tuple[str, ...], default: float) -> float:
            val = self._first_finite_float(row, keys)
            return default if val is None else val

        is_legacy = (
            horizon_unit == "d"
            and milestones == [1, 2]
            and self._first_finite_float(row, ("ret_1d_50", "ret_1h_50")) is None
        )

        q_round = [round(float(q), 2) for q in quantiles]
        pred_mat = np.zeros((len(milestones), len(quantiles)), dtype=np.float64)

        def _interp_quantile(q: float, v10: float, v50: float, v90: float) -> float:
            min_spread = 0.002
            if v90 - v10 < min_spread:
                v10 = min(v10, v50 - min_spread / 2)
                v90 = max(v90, v50 + min_spread / 2)
            if v50 < v10:
                v50 = 0.5 * (v10 + v90)
            if v50 > v90:
                v50 = 0.5 * (v10 + v90)

            if q <= 0.10:
                return v10 - (v50 - v10) * ((0.10 - q) / 0.40)
            elif q <= 0.50:
                return v10 + (v50 - v10) * ((q - 0.10) / 0.40)
            elif q <= 0.90:
                return v50 + (v90 - v50) * ((q - 0.50) / 0.40)
            else:
                return v90 + (v90 - v50) * ((q - 0.90) / 0.40)

        if is_legacy:
            r1_50 = _get_float(("day1_ret_50",), 0.0)
            c2_10 = _get_float(("cum2d_ret_10",), 0.0)
            c2_50 = _get_float(("cum2d_ret_50",), 0.0)
            c2_90 = _get_float(("cum2d_ret_90",), 0.0)
            half_sp = 0.5 * (c2_90 - c2_10)
            if half_sp <= 0.001:
                half_sp = max(0.5 * abs(_get_float(("volatility_spread",), 0.0)), 0.005)
            r1_10 = _get_float(("day1_ret_10",), r1_50 - half_sp * 0.6)
            r1_90 = _get_float(("day1_ret_90",), r1_50 + half_sp * 0.6)
            for q_i, q_val in enumerate(q_round):
                pred_mat[0, q_i] = _interp_quantile(q_val, r1_10, r1_50, r1_90)
                pred_mat[1, q_i] = _interp_quantile(q_val, c2_10, c2_50, c2_90)
        else:
            units = ("h", "d") if horizon_unit == "h" else ("d", "h")
            for h_i, m in enumerate(milestones):
                r10_raw = self._first_finite_float(row, tuple(f"ret_{m}{u}_10" for u in units))
                r50_raw = self._first_finite_float(row, tuple(f"ret_{m}{u}_50" for u in units))
                r90_raw = self._first_finite_float(row, tuple(f"ret_{m}{u}_90" for u in units))
                r10 = 0.0 if r10_raw is None else r10_raw
                r50 = 0.0 if r50_raw is None else r50_raw
                r90 = 0.0 if r90_raw is None else r90_raw
                if r10_raw is None and r90_raw is None and horizon_unit == "d":
                    if m == 1 and self._first_finite_float(row, ("day1_ret_50",)) is not None:
                        r50 = _get_float(("day1_ret_50",), 0.0)
                        r10 = _get_float(("day1_ret_10",), r50 - 0.01)
                        r90 = _get_float(("day1_ret_90",), r50 + 0.01)
                    elif m == 2 and self._first_finite_float(row, ("cum2d_ret_50",)) is not None:
                        r50 = _get_float(("cum2d_ret_50",), 0.0)
                        r10 = _get_float(("cum2d_ret_10",), r50 - 0.01)
                        r90 = _get_float(("cum2d_ret_90",), r50 + 0.01)

                r25 = self._first_finite_float(row, tuple(f"ret_{m}{u}_25" for u in units))
                r75 = self._first_finite_float(row, tuple(f"ret_{m}{u}_75" for u in units))
                r05 = self._first_finite_float(row, tuple(f"ret_{m}{u}_05" for u in units))
                r95 = self._first_finite_float(row, tuple(f"ret_{m}{u}_95" for u in units))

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
                        pred_mat[h_i, q_i] = _interp_quantile(q_val, r10, r50, r90)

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

    def run_market_screening(
        self,
        db: Any,
        universe: str = "all",
        top_n: int = 10,
        min_price: float = 5.0,
        interval: str = "1d",
        batch_size: int = 128,
        refresh_data: bool = False,
        save_all_screened: bool = False,
        model_run: Optional[str] = None,
        active_run_id: str = "default",
        universes: Optional[Any] = None,
        min_adv_usd: float = 0.0,
        min_price_currency: str = "usd",
        num_passes: int = 1,
        cohort_fraction: float = 0.5,
        ranking_mode: str = "q50",
        target_horizon: Optional[Union[int, str]] = None,
        require_term_alignment: bool = False,
        max_per_sector: int = 0,
        ensemble_members: Optional[List[Dict[str, Any]]] = None,
        allow_partial_daily: bool = False,
        min_ticker_ic: Optional[float] = None,
        min_ticker_hit_rate: Optional[float] = None,
        keep_unrated_reliability: bool = False,
        job_ctx: Any = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Executes MarketScreener under thread-safe locks and saves results to DB."""
        parsed_target_h = parse_target_horizon(target_horizon)
        effective_run_id = self._resolve_effective_run_id(model_run, active_run_id)
        is_ensemble_run = (
            ensemble_members is not None
            or self._is_ensemble_run_id(db, effective_run_id)
        )

        # Delegate to MultiPassScreener when advanced multi-pass, ensemble, or target_horizon options are requested
        should_use_multipass = (
            num_passes > 1
            or is_ensemble_run
            or universes is not None
            or min_adv_usd > 0.0
            or require_term_alignment
            or max_per_sector > 0
            or ranking_mode != "q50"
            or parsed_target_h is not None
        )
        if should_use_multipass:
            from stock_app.multi_pass_screener import MultiPassScreener

            mps = MultiPassScreener(
                registry=self.registry,
                market_data=self.market_data,
                inference_engine=self.inference_engine,
            )
            return mps.run_screen(
                db=db,
                universes=universes if universes is not None else universe,
                ranking_mode=ranking_mode,
                target_horizon=parsed_target_h,
                num_passes=num_passes,
                cohort_fraction=cohort_fraction,
                top_n=top_n,
                min_price=min_price,
                min_adv_usd=min_adv_usd,
                min_price_currency=min_price_currency,
                interval=interval,
                batch_size=batch_size,
                refresh_data=refresh_data,
                save_all_screened=save_all_screened,
                model_run=model_run,
                active_run_id=active_run_id,
                ensemble_members=ensemble_members,
                require_term_alignment=require_term_alignment,
                max_per_sector=max_per_sector,
                allow_partial_daily=allow_partial_daily,
                min_ticker_ic=min_ticker_ic,
                min_ticker_hit_rate=min_ticker_hit_rate,
                keep_unrated_reliability=keep_unrated_reliability,
                job_ctx=job_ctx,
                **kwargs,
            )

        t0 = time.time()
        if job_ctx is not None and hasattr(job_ctx, "check_cancelled"):
            job_ctx.check_cancelled()
        if is_ensemble_run or self._is_ensemble_run_id(db, effective_run_id):
            raise ValueError(
                f"Single-pass screening cannot execute ensemble model '{effective_run_id}'; "
                "use MultiPassScreener instead."
            )

        screener, used_path, used_run_id = self.inference_engine.resolve_screener_and_run_id(
            model_run, active_run_id=active_run_id
        )
        is_dual = self._is_dual_screener(screener)
        is_pure_hourly = self._is_pure_hourly_screener(screener)
        if interval == "auto":
            effective_interval = "1h" if (is_dual or is_pure_hourly) else "1d"
        else:
            effective_interval = interval
        horizon_unit = "h" if (effective_interval == "1h" and not is_dual) else "d"
        saved_resolution = "dual_1d_1h" if is_dual else effective_interval
        milestones = [int(m) for m in ((getattr(screener, "hp", None) or {}).get("milestones") or [1, 2])]

        has_rel_filter = (
            (min_ticker_ic is not None and not (isinstance(min_ticker_ic, str) and min_ticker_ic.strip() == ""))
            or (
                min_ticker_hit_rate is not None
                and not (isinstance(min_ticker_hit_rate, str) and min_ticker_hit_rate.strip() == "")
            )
        )
        if has_rel_filter and (not is_dual) and (
            is_pure_hourly or effective_interval == "1h" or horizon_unit == "h"
        ):
            raise ValueError(
                "Historical per-ticker IC / Hit-Rate pre-filtering is currently only available for "
                "daily (1d) and dual-resolution (dual_1d_1h) models, not pure hourly (1h) screens."
            )

        if parsed_target_h is not None and parsed_target_h in milestones:
            rel_target_h = parsed_target_h
        elif 2 in milestones:
            rel_target_h = 2
        elif 5 in milestones:
            rel_target_h = 5
        else:
            pos_m = [m for m in milestones if m > 0]
            rel_target_h = pos_m[0] if pos_m else milestones[0]
        rel_horizon = f"{rel_target_h}{horizon_unit}"

        u_clean = universe.lower().strip() or "all"
        top_n = max(1, min(100, int(top_n)))
        min_price = max(0.0, float(min_price))
        price_ccy = str(min_price_currency or "usd").strip().lower()
        filter_in_usd = min_price > 0.0 and price_ccy == "usd"
        screener_min_price = 0.0 if filter_in_usd else min_price

        if u_clean == "shortlist" and hasattr(self.market_data, "resolve_universe_selection"):
            tickers = self.market_data.resolve_universe_selection(
                "shortlist", interval=effective_interval, db=db
            )
        else:
            tickers = screener.resolve_tickers(u_clean)
        if not tickers:
            raise ValueError(f"No tickers resolved for universe '{u_clean}'.")

        pre_filter_total_candidates = len(tickers)
        meta_registry = StockMetadataRegistry() if StockMetadataRegistry is not None else None
        non_context_tickers: List[str] = []
        context_tickers: List[str] = []
        for sym in tickers:
            s_norm = str(sym).upper().strip()
            is_macro = (
                meta_registry.is_context_only(s_norm)
                if meta_registry is not None
                else s_norm in (
                    "EURUSD=X", "GBPUSD=X", "JPY=X", "KRW=X", "CHF=X",
                    "GC=F", "BZ=F", "TLT", "SPY", "^VIX",
                )
            )
            is_idx = s_norm.startswith("^") or (
                meta_registry is not None and bool(meta_registry.ticker_to_is_index.get(s_norm, False))
            )
            if is_macro or is_idx:
                context_tickers.append(sym)
            else:
                non_context_tickers.append(sym)

        kept_non_context, reliability_filter_meta = filter_tickers_by_reliability(
            db=db,
            tickers=non_context_tickers,
            config_id=used_run_id,
            min_ticker_ic=min_ticker_ic,
            min_ticker_hit_rate=min_ticker_hit_rate,
            keep_unrated=keep_unrated_reliability,
            horizon=rel_horizon,
        )
        context_ticker_set = {str(sym).upper().strip() for sym in context_tickers}
        tickers = kept_non_context + context_tickers

        if refresh_data:
            self.market_data.loader.fetch_multiple(
                tickers=tickers, interval=effective_interval, force_refresh=False
            )
            self.market_data.invalidate_caches()

        if job_ctx is not None and hasattr(job_ctx, "check_cancelled"):
            job_ctx.check_cancelled()

        with self.inference_engine.inference_lock:
            sync_screener_device(screener, getattr(self.inference_engine, "device", None))
            prev_allow_partial_daily = getattr(screener, "allow_partial_daily", False)
            screener.allow_partial_daily = bool(allow_partial_daily)
            try:
                try:
                    df_results = screener.screen(
                        tickers=tickers,
                        interval=effective_interval,
                        batch_size=int(batch_size),
                        min_price=screener_min_price,
                    )
                except Exception as exc:
                    if is_cuda_oom(exc) and screener.device.type != "cpu":
                        self.inference_engine.switch_to_cpu_on_oom()
                        screener.device = self.inference_engine.device
                        screener.model.to(self.inference_engine.device)
                        df_results = screener.screen(
                            tickers=tickers,
                            interval=effective_interval,
                            batch_size=int(batch_size),
                            min_price=screener_min_price,
                        )
                    else:
                        raise
            finally:
                screener.allow_partial_daily = prev_allow_partial_daily

        if filter_in_usd and not df_results.empty:
            fx_rates = get_fx_to_usd_rates(getattr(self.market_data, "data_dir", None))

            def _passes_usd_min_price(row: pd.Series) -> bool:
                if bool(row.get("is_index", False)):
                    return True
                ccy = infer_ticker_currency(str(row.get("ticker", "")))
                rate = float(fx_rates.get(ccy, 1.0))
                last_close = float(row.get("last_close", 0.0) or 0.0)
                return (last_close * rate) >= min_price

            mask = df_results.apply(_passes_usd_min_price, axis=1)
            df_results = df_results[mask].copy()

        if df_results.empty:
            raise ValueError(
                f"Screening produced no valid records for universe '{u_clean}'."
            )

        quantiles = [float(q) for q in screener.quantiles]
        has_20d = 20 in milestones
        has_3d = 3 in milestones
        has_5d = 5 in milestones

        is_context_row = (
            df_results["ticker"].astype(str).str.upper().str.strip().isin(context_ticker_set)
        )
        stocks_df = df_results[(~df_results["is_index"]) & (~is_context_row)].copy()
        idx_df = df_results[df_results["is_index"]].copy()

        # Dynamically pick primary directional sort column
        primary_sort_col: Optional[str] = None
        if parsed_target_h is not None and parsed_target_h in milestones:
            target_candidates = [
                f"ret_{parsed_target_h}{horizon_unit}_50",
                f"ret_{parsed_target_h}d_50",
                f"ret_{parsed_target_h}h_50",
            ]
            if parsed_target_h == 1:
                target_candidates.append("day1_ret_50")
            elif parsed_target_h == 2:
                target_candidates.append("cum2d_ret_50")
            for cand in target_candidates:
                if cand in stocks_df.columns:
                    primary_sort_col = cand
                    break

        if primary_sort_col is None:
            if "cum2d_ret_50" in stocks_df.columns:
                primary_sort_col = "cum2d_ret_50"
            else:
                ret_cols = [c for c in stocks_df.columns if re.match(r"^ret_\d+[dh]_50$", c)]
                if ret_cols:
                    primary_sort_col = ret_cols[0]
                elif "day1_ret_50" in stocks_df.columns:
                    primary_sort_col = "day1_ret_50"
                else:
                    num_cols = stocks_df.select_dtypes(include=[np.number]).columns
                    primary_sort_col = num_cols[0] if len(num_cols) > 0 else stocks_df.columns[0]

        if not stocks_df.empty and primary_sort_col in stocks_df.columns:
            top_bull_df = stocks_df.sort_values(by=primary_sort_col, ascending=False).head(top_n)
            top_bear_df = stocks_df.sort_values(by=primary_sort_col, ascending=True).head(top_n)
        else:
            top_bull_df = stocks_df.head(top_n)
            top_bear_df = stocks_df.head(top_n)

        if not stocks_df.empty and "volatility_spread" in stocks_df.columns:
            top_vol_df = stocks_df.sort_values(by="volatility_spread", ascending=False).head(top_n)
        else:
            top_vol_df = stocks_df.head(top_n)

        benchmark_order = [
            "^GSPC", "^DJI", "^IXIC", "^NDX", "^RUT", "^FTSE",
            "^GDAXI", "^FCHI", "^STOXX50E", "^N225", "^KS11", "^KS200", "^VIX",
        ]
        if not idx_df.empty:
            idx_df = idx_df.assign(
                _order=idx_df["ticker"].apply(
                    lambda s: benchmark_order.index(s) if s in benchmark_order else 99
                )
            ).sort_values(by="_order").drop(columns=["_order"])

        def clean_records(sub_df: pd.DataFrame) -> List[Dict[str, Any]]:
            if sub_df.empty:
                return []
            recs = sub_df.to_dict(orient="records")
            cleaned_recs: List[Dict[str, Any]] = []
            for r in recs:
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

                cleaned_recs.append(c_r)
            return cleaned_recs

        bull_list = clean_records(top_bull_df)
        bear_list = clean_records(top_bear_df)
        vol_list = clean_records(top_vol_df)
        idx_list = clean_records(idx_df)

        is_dual_model = (
            self._is_dual_screener(screener)
            or (
                DualResMarketQueryPatchTST is not None
                and isinstance(screener.model, DualResMarketQueryPatchTST)
            )
        )
        is_mq = (
            MarketQueryPatchTST is not None
            and isinstance(screener.model, MarketQueryPatchTST)
        )
        if is_dual_model:
            model_type = "dual_market_query"
        elif is_mq:
            model_type = "market_query"
        else:
            model_type = "patchtst"
        lookback = int(screener.lookback)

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

        register_hits(bull_list, "bullish")
        register_hits(bear_list, "bearish")
        register_hits(vol_list, "volatility")
        register_hits(idx_list, "index")

        if save_all_screened:
            register_hits(clean_records(stocks_df), "screened")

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
            "top_bullish": bull_list,
            "reliability_filter": reliability_filter_meta if reliability_filter_meta.get("active") else None,
            "top_bearish": bear_list,
            "top_volatility": vol_list,
            "indexes": idx_list,
            "milestones": milestones,
            "quantiles": quantiles,
        }

        save_kwargs = dict(
            universe=u_clean,
            top_n=top_n,
            min_price=min_price,
            interval=effective_interval,
            total_candidates=pre_filter_total_candidates,
            total_screened=len(df_results),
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

        return saved_run
