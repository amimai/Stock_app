"""Standardized 63-Day Rolling Validation Backtester for Stock_app.

Evaluates single checkpoints (1d 10/16/20/30-feature, dual_1d_1h, legacy [1, 2])
and ensembles over the latest trading_days = 63 realized trading dates with disk caching.
"""

from __future__ import annotations

import bisect
import contextlib
from datetime import datetime, timezone
import copy
import gc
import hashlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from stock_app.config import (
    DATA_DIR,
    DESIGNATED_BEST_CHECKPOINTS,
    ML_STOCK_CHECKPOINTS_DIR,
    ML_STOCK_CONFIG_DIR,
    ML_STOCK_DATA_DIR,
    ML_STOCK_DIR,
)
from stock_app.optimizer import (
    DEFAULT_RISK_FREE_RATE,
    DEFAULT_SHORT_BORROW_RATE,
    blend_aligned_quantiles,
    build_spy_forward_returns,
    compute_backtest_ranking_scores,
    compute_portfolio_curve_and_risk,
    normalize_book_sizing,
    normalize_ranking_mode,
    optimize_ensemble_weights,
    realign_daily_batch_to_intraday,
    resolve_common_quantile_grid,
)
from stock_app.inference import _resolve_model_device, sync_screener_device
from stock_app.serialization import safe_json_dumps, sanitize_for_json
from stock_app.ticker_diagnostics import (
    build_horizon_summary_from_rows,
    compare_model_ticker_diagnostics,
    compute_ticker_diagnostics,
)

if str(ML_STOCK_DIR) not in sys.path:
    sys.path.insert(0, str(ML_STOCK_DIR))

try:
    from src.data_loader import YahooParquetDataLoader
    from src.dataset import (
        DualResMultiQueryDataset,
        DualResolutionDataStore,
        MultiQueryMarketDataset,
        UniverseDataStore,
        create_dual_res_calendar_splits,
    )
    from src.features import (
        EXTENDED_FEATURE_COLUMNS,
        FEATURE_COLUMNS,
        ISOLATED_FEATURE_COLUMNS,
        LEGACY_FEATURE_COLUMNS,
        FeatureExtractor,
    )
    try:
        from src.features import (
            CLEAN_EXTENDED_FEATURE_COLUMNS,
            V4_TIER1_FEATURE_COLUMNS,
            V4_TIER2_FEATURE_COLUMNS,
        )
    except Exception:
        CLEAN_EXTENDED_FEATURE_COLUMNS = [
            c for c in EXTENDED_FEATURE_COLUMNS
            if c not in ("universe_excess_1d", "universe_excess_5d")
        ]
        V4_TIER1_FEATURE_COLUMNS = list(CLEAN_EXTENDED_FEATURE_COLUMNS)
        V4_TIER2_FEATURE_COLUMNS = list(CLEAN_EXTENDED_FEATURE_COLUMNS)
    from src.losses import compute_backtest_metrics, compute_quantile_metrics
    from src.metadata import StockMetadataRegistry
    from src.models.market_query import MarketQueryPatchTST
    from src.models.patchtst import PatchTST
except Exception:
    YahooParquetDataLoader = None  # type: ignore
    DualResolutionDataStore = None  # type: ignore
    DualResMultiQueryDataset = None  # type: ignore
    MultiQueryMarketDataset = None  # type: ignore
    UniverseDataStore = None  # type: ignore
    create_dual_res_calendar_splits = None  # type: ignore
    EXTENDED_FEATURE_COLUMNS = [f"feat_{i}" for i in range(30)]  # type: ignore
    CLEAN_EXTENDED_FEATURE_COLUMNS = [f"feat_{i}" for i in range(28)]  # type: ignore
    V4_TIER1_FEATURE_COLUMNS = [f"feat_{i}" for i in range(36)]  # type: ignore
    V4_TIER2_FEATURE_COLUMNS = [f"feat_{i}" for i in range(41)]  # type: ignore
    FEATURE_COLUMNS = [f"feat_{i}" for i in range(20)]  # type: ignore
    ISOLATED_FEATURE_COLUMNS = [f"feat_{i}" for i in range(16)]  # type: ignore
    LEGACY_FEATURE_COLUMNS = [f"feat_{i}" for i in range(10)]  # type: ignore
    FeatureExtractor = None  # type: ignore
    compute_backtest_metrics = None  # type: ignore
    compute_quantile_metrics = None  # type: ignore
    StockMetadataRegistry = None  # type: ignore
    MarketQueryPatchTST = None  # type: ignore
    PatchTST = None  # type: ignore

SUPERSET_FEATURE_COLUMNS: List[str] = list(
    dict.fromkeys(
        list(EXTENDED_FEATURE_COLUMNS)
        + list(CLEAN_EXTENDED_FEATURE_COLUMNS)
        + list(V4_TIER1_FEATURE_COLUMNS)
        + list(V4_TIER2_FEATURE_COLUMNS)
    )
)

_FEATURE_SET_COLUMNS: Dict[str, List[str]] = {
    "legacy": list(LEGACY_FEATURE_COLUMNS),
    "isolated": list(ISOLATED_FEATURE_COLUMNS),
    "standard": list(FEATURE_COLUMNS),
    "v3_clean": list(CLEAN_EXTENDED_FEATURE_COLUMNS),
    "extended": list(EXTENDED_FEATURE_COLUMNS),
    "v4_tier1": list(V4_TIER1_FEATURE_COLUMNS),
    "v4_tier2": list(V4_TIER2_FEATURE_COLUMNS),
}

logger = logging.getLogger(__name__)


def _sanitize_slug(name: str) -> str:
    """Sanitizes run_id or string for filesystem caching."""
    return re.sub(r"[^a-zA-Z0-9_\-\.]", "_", str(name)).strip("_")


def _atomic_savez_compressed(path: Path, **arrays: Any) -> None:
    """Atomically writes a compressed .npz archive via same-dir temp file + fsync + os.replace."""
    target = Path(path)
    if target.suffix != ".npz":
        target = target.with_name(target.name + ".npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp.npz",
            delete=False,
        ) as tmp_f:
            tmp_path = Path(tmp_f.name)
            np.savez_compressed(tmp_f, **arrays)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        try:
            dir_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


class RollingBacktester:
    """Standardized 63-Day Rolling Validation Backtester with Disk Cache."""

    SUPERSET_MILESTONES: Tuple[int, ...] = (1, 2, 3, 5, 20)
    HISTORY_BARS: int = 700

    def __init__(
        self,
        registry: Any,
        market_data: Any,
        inference_engine: Any,
        eval_cache_dir: Optional[Path] = None,
    ) -> None:
        self.registry = registry
        self.market_data = market_data
        self.inference_engine = inference_engine
        self.eval_cache_dir: Path = (
            eval_cache_dir or (DATA_DIR / "eval_cache")
        ).resolve()
        self.eval_cache_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._shared_store: Optional[Any] = None
        self._shared_store_key: Optional[str] = None
        self._calendar_cache: Optional[List[str]] = None
        self._spy_series_cache: Optional[Tuple[List[str], np.ndarray]] = None
        self._spy_h1_anchor_cache: Optional[Dict[str, float]] = None
        self._store_views: Dict[Any, Any] = {}
        self._preview_ticker_rows_cache: Dict[str, List[Dict[str, Any]]] = {}

    def _get_meta_lookup(self) -> Dict[str, Dict[str, Any]]:
        """Returns ticker metadata map (name, sector, universe) from market_data if available."""
        meta = getattr(getattr(self, "market_data", None), "meta_lookup", None)
        return dict(meta) if isinstance(meta, dict) else {}

    def _cache_preview_ticker_rows(self, token: str, rows: List[Dict[str, Any]]) -> None:
        if not token or not rows:
            return
        lock = getattr(self, "_lock", None) or contextlib.nullcontext()
        with lock:
            cache = self.__dict__.setdefault("_preview_ticker_rows_cache", {})
            cache[token] = rows
            while len(cache) > 16:
                oldest = next(iter(cache))
                cache.pop(oldest, None)

    def pop_or_get_preview_ticker_rows(self, token: str) -> Optional[List[Dict[str, Any]]]:
        if not token:
            return None
        lock = getattr(self, "_lock", None) or contextlib.nullcontext()
        with lock:
            cache = self.__dict__.setdefault("_preview_ticker_rows_cache", {})
            return cache.get(token)

    def invalidate_cache(self) -> None:
        """Clears in-memory shared store and calendar caches."""
        with self._lock:
            self._shared_store = None
            self._shared_store_key = None
            self._calendar_cache = None
            self._spy_series_cache = None
            self._spy_h1_anchor_cache = None
            self._store_views.clear()

    def _get_spy_h1_anchor_closes(self) -> Dict[str, float]:
        """Loads SPY's first hourly bar close P_{t,1h} per UTC date (matches dual_1d_1h anchors)."""
        with self._lock:
            cached = self._spy_h1_anchor_cache
        if cached is not None:
            return cached

        h1_map: Dict[str, float] = {}
        spy_1h_df: Optional[pd.DataFrame] = None
        loader = getattr(getattr(self, "market_data", None), "loader", None)
        if loader is not None:
            try:
                spy_1h_df = loader.load("SPY", interval="1h", auto_fetch=False)
            except Exception:
                spy_1h_df = None
        if spy_1h_df is None or spy_1h_df.empty:
            p_dir = Path(getattr(self.market_data, "data_dir", ML_STOCK_DATA_DIR))
            cand = p_dir / "1h" / "SPY.parquet"
            if cand.exists():
                try:
                    spy_1h_df = pd.read_parquet(cand)
                except Exception:
                    spy_1h_df = None

        if spy_1h_df is not None and not spy_1h_df.empty:
            close_col = "Close" if "Close" in spy_1h_df.columns else next(
                (c for c in spy_1h_df.columns if str(c).lower() == "close"), None
            )
            if close_col is not None:
                s_close = pd.to_numeric(spy_1h_df[close_col], errors="coerce")
                idx_utc = pd.to_datetime(spy_1h_df.index, utc=True)
                best_ts_for_day: Dict[str, pd.Timestamp] = {}
                for ts, val in zip(idx_utc, s_close.values):
                    if pd.isna(ts) or not np.isfinite(val) or float(val) <= 0.0:
                        continue
                    d_str = ts.strftime("%Y-%m-%d")
                    prev_ts = best_ts_for_day.get(d_str)
                    if prev_ts is None or ts < prev_ts:
                        best_ts_for_day[d_str] = ts
                        h1_map[d_str] = float(val)

        with self._lock:
            self._spy_h1_anchor_cache = h1_map
        return h1_map

    def get_spy_forward_returns(
        self,
        milestones: List[int],
        intraday_anchor: bool = False,
    ) -> Dict[int, Dict[str, float]]:
        """Loads SPY daily closes and builds exact m-step forward simple return maps."""
        with self._lock:
            cached = self._spy_series_cache
        if cached is None:
            spy_dates: List[str] = []
            spy_closes_list: List[float] = []
            spy_df: Optional[pd.DataFrame] = None
            if hasattr(self.market_data, "loader") and self.market_data.loader is not None:
                try:
                    spy_df = self.market_data.loader.load("SPY", interval="1d", auto_fetch=False)
                except Exception:
                    spy_df = None
            if (spy_df is None or spy_df.empty):
                p_dir = Path(getattr(self.market_data, "data_dir", ML_STOCK_DATA_DIR))
                for cand in (p_dir / "1d" / "SPY.parquet", p_dir / "SPY.parquet"):
                    if cand.exists():
                        try:
                            spy_df = pd.read_parquet(cand)
                            break
                        except Exception:
                            pass
            if spy_df is not None and not spy_df.empty and "Close" in spy_df.columns:
                clean_spy = spy_df["Close"].dropna()
                spy_dates = [
                    d.strftime("%Y-%m-%d") if isinstance(d, pd.Timestamp) else str(d)[:10]
                    for d in clean_spy.index
                ]
                spy_closes_list = [float(v) for v in clean_spy.values]
            cached = (spy_dates, np.asarray(spy_closes_list, dtype=np.float64))
            with self._lock:
                self._spy_series_cache = cached

        dates_s, closes_s = cached
        if not dates_s or len(closes_s) == 0:
            return {}
        anchor_map = self._get_spy_h1_anchor_closes() if intraday_anchor else None
        return build_spy_forward_returns(
            dates_s,
            closes_s,
            milestones,
            spy_anchor_closes=anchor_map or None,
        )

    # =====================================================================
    # Window & Calendar Determination
    # =====================================================================

    def get_trading_calendar(self) -> List[str]:
        """Loads sorted list of realized trading dates from SPY or top stored Parquet files."""
        with self._lock:
            if self._calendar_cache is not None and len(self._calendar_cache) > 0:
                return self._calendar_cache

        calendar: List[str] = []
        # Attempt to load SPY via market_data.loader
        if hasattr(self.market_data, "loader") and self.market_data.loader is not None:
            try:
                spy_df = self.market_data.loader.load("SPY", interval="1d", auto_fetch=False)
                if not spy_df.empty:
                    calendar = [
                        d.strftime("%Y-%m-%d") if isinstance(d, pd.Timestamp) else str(d)[:10]
                        for d in spy_df.index
                    ]
            except Exception as e:
                logger.debug("Failed loading SPY calendar: %s", e)

        # Fallback to inspecting raw 1d parquet files
        if not calendar:
            p_dir = Path(getattr(self.market_data, "data_dir", ML_STOCK_DATA_DIR)) / "1d"
            if p_dir.exists():
                parquets = list(p_dir.glob("*.parquet"))
                if parquets:
                    try:
                        sample_df = pd.read_parquet(parquets[0])
                        calendar = [
                            d.strftime("%Y-%m-%d") if isinstance(d, pd.Timestamp) else str(d)[:10]
                            for d in sample_df.index
                        ]
                    except Exception as e:
                        logger.debug("Failed reading sample parquet calendar: %s", e)

        if not calendar:
            # Fallback synthetic calendar ending today
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            calendar = [today]

        calendar = sorted(list(set(calendar)))
        with self._lock:
            self._calendar_cache = calendar
        return calendar

    def determine_eval_window(
        self,
        trading_days: int = 63,
        max_milestone: int = 5,
    ) -> Tuple[List[str], str, str]:
        """Determines the latest realized 63 trading days window.

        window_end = latest common date minus max_milestone trading days so
        100% of targets have realized forward returns.
        window_start = 63 trading days ending at window_end.
        """
        trading_days = max(1, int(trading_days))
        max_milestone = max(0, int(max_milestone))
        calendar = self.get_trading_calendar()
        T = len(calendar)
        req_total = trading_days + max_milestone

        if T < req_total:
            # Handle short history gracefully
            shift_back = min(max_milestone, max(0, T - 1))
            end_idx = max(0, T - 1 - shift_back)
            start_idx = max(0, end_idx - trading_days + 1)
        else:
            end_idx = T - 1 - max_milestone
            start_idx = end_idx - trading_days + 1

        eval_dates = calendar[start_idx : end_idx + 1]
        window_start = eval_dates[0]
        window_end = eval_dates[-1]

        return eval_dates, window_start, window_end

    # =====================================================================
    # Shared Universe Store Featurization (Built Once)
    # =====================================================================

    def get_or_build_shared_universe_store(
        self,
        tickers: Optional[List[str]] = None,
        force_rebuild: bool = False,
        job_ctx: Optional[Any] = None,
        required_feature_cols: Optional[List[str]] = None,
    ) -> Any:
        """Builds the shared UniverseDataStore ONCE (superset daily feature columns, superset milestones).

        Uses ``FeatureExtractor.transform_universe`` so cross-sectional features (ranks, sector/universe
        excess, beta, dollar-volume rank, v4_tier1/v4_tier2 indicators, ...) match training. All
        10/16/20/28/30/36/41-feature models and all milestone sets are evaluated from this single store
        (per-model views are built lazily). If a checkpoint requests a column not present in a cached
        store, the store is rebuilt with the union of existing and required columns.
        """
        if UniverseDataStore is None or FeatureExtractor is None:
            return None

        with self._lock:
            cached_store = self._shared_store
        if not force_rebuild and cached_store is not None:
            if not required_feature_cols or set(required_feature_cols).issubset(
                getattr(cached_store, "feature_cols", ())
            ):
                return cached_store

        loader = self.market_data.loader
        if tickers:
            target_tickers = [t.upper().strip() for t in tickers]
        elif hasattr(loader, "list_stored_tickers"):
            target_tickers = list(loader.list_stored_tickers(interval="1d"))
        else:
            target_tickers = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA"]

        raw_dfs: Dict[str, pd.DataFrame] = {}
        total_t = max(1, len(target_tickers))
        for i, sym in enumerate(target_tickers):
            if job_ctx is not None and hasattr(job_ctx, "update") and i % 100 == 0:
                job_ctx.update(
                    progress=0.05 + (i / total_t) * 0.20,
                    message=f"Loading universe data {i}/{total_t}...",
                )
            try:
                df = loader.load(sym, interval="1d", auto_fetch=False)
            except Exception as exc:
                logger.debug("Failed loading %s: %s", sym, exc)
                continue
            if df is None or df.empty:
                continue
            # Keep ample warm-up history (rolling windows <= 60 bars + lookback 60 + window + targets)
            raw_dfs[sym] = df.iloc[-self.HISTORY_BARS:] if len(df) > self.HISTORY_BARS else df

        if not raw_dfs:
            return None

        superset_milestones = list(self.SUPERSET_MILESTONES)
        target_cols = [f"target_ret_{m}" for m in superset_milestones]
        cached_cols = (
            list(getattr(cached_store, "feature_cols", ()) or ())
            if cached_store is not None
            else []
        )
        feature_cols = list(
            dict.fromkeys(
                list(SUPERSET_FEATURE_COLUMNS)
                + cached_cols
                + list(required_feature_cols or ())
            )
        )

        store = UniverseDataStore(feature_cols=feature_cols, target_cols=target_cols)
        extractor = FeatureExtractor(
            feature_cols=feature_cols,
            milestones=superset_milestones,
            target_cols=target_cols,
        )
        if job_ctx is not None and hasattr(job_ctx, "update"):
            job_ctx.update(progress=0.28, message=f"Featurizing {len(raw_dfs)} tickers (cross-sectional)...")
        feat_dfs = extractor.transform_universe(
            raw_dfs, include_targets=True, meta_registry=store.meta_registry
        )
        added_count = store.build_from_dict(feat_dfs)

        logger.info(
            "Built shared UniverseDataStore with %d tickers (%.1f MB RAM)",
            added_count, store.get_memory_usage_mb(),
        )
        with self._lock:
            self._shared_store = store
            self._shared_store_key = f"store_{added_count}_{len(feature_cols)}"
            self._store_views.clear()
        return store

    def _get_model_store_view(self, store: Any, milestones: List[int]) -> Any:
        """Returns a lightweight view of the shared store whose targets only contain this model's
        milestones (so NaN 20d targets don't discard recent dates for short-horizon models)."""
        is_temp = bool(getattr(store, "_is_temp_subcohort", False))
        key = (id(store), tuple(milestones))
        if not is_temp:
            with self._lock:
                view = self._store_views.get(key)
                if view is not None:
                    return view
        sup = list(self.SUPERSET_MILESTONES)
        idxs = [sup.index(m) for m in milestones]
        view = copy.copy(store)
        view.targets = [t[:, idxs] for t in store.targets]
        view.target_cols = [f"target_ret_{m}" for m in milestones]
        if not is_temp:
            with self._lock:
                self._store_views[key] = view
        return view

    @staticmethod
    def _build_subcohort_store_view(store: Any, keep_indices: List[int]) -> Any:
        """Builds a zero-copy lightweight UniverseDataStore view restricted to `keep_indices`."""
        if not hasattr(store, "features") or not hasattr(store, "targets"):
            return store
        sub = copy.copy(store)
        sub._is_temp_subcohort = True
        sub.tickers = [store.tickers[i] for i in keep_indices]
        sub.ticker_to_idx = {sym: new_i for new_i, sym in enumerate(sub.tickers)}
        sub.features = [store.features[i] for i in keep_indices]
        sub.targets = [store.targets[i] for i in keep_indices]
        sub.date_strings = [store.date_strings[i] for i in keep_indices]
        sub.raw_close = [store.raw_close[i] for i in keep_indices]
        sub.raw_timestamps = [store.raw_timestamps[i] for i in keep_indices]
        sub.ticker_meta = [store.ticker_meta[i] for i in keep_indices]
        if hasattr(store, "is_context_only") and len(store.is_context_only) == len(store.tickers):
            sub.is_context_only = [store.is_context_only[i] for i in keep_indices]
        if hasattr(store, "session_regions") and len(store.session_regions) == len(store.tickers):
            sub.session_regions = [store.session_regions[i] for i in keep_indices]
        if hasattr(store, "bar_close_utc") and len(store.bar_close_utc) == len(store.tickers):
            sub.bar_close_utc = [store.bar_close_utc[i] for i in keep_indices]
        return sub

    @staticmethod
    def _build_balanced_regional_cohorts(
        store: Any,
        num_passes: int,
        cohort_fraction: float,
        seed: int = 42,
    ) -> List[List[int]]:
        """Builds `num_passes` balanced, shuffled per-region ticker index sub-cohorts.

        Sampling proportionally within every session region (AMER/APAC/EMEA) ensures
        MultiQueryMarketDataset never hits the `len(tradable_list) <= queries_per_date`
        full-region bypass and that BOTH `x_market` context and `x_queries` candidates
        vary genuinely across every pass.
        """
        n_total = len(getattr(store, "tickers", []) or [])
        if n_total == 0 or not hasattr(store, "features"):
            return [[] for _ in range(max(1, int(num_passes)))]

        eff_p = max(1, int(num_passes))
        cf_use = max(0.10, min(0.85, float(cohort_fraction))) if eff_p > 1 else max(0.10, min(1.0, float(cohort_fraction)))
        rng = np.random.default_rng(int(seed))

        ctx_flags = getattr(store, "is_context_only", None)
        regions = getattr(store, "session_regions", None)
        ctx_only_idxs: List[int] = []
        tradable_by_region: Dict[str, List[int]] = {}

        for i in range(n_total):
            is_ctx = bool(ctx_flags[i]) if (ctx_flags is not None and i < len(ctx_flags)) else False
            if is_ctx:
                ctx_only_idxs.append(i)
            else:
                reg = str(regions[i]) if (regions is not None and i < len(regions)) else "AMER"
                tradable_by_region.setdefault(reg, []).append(i)

        pass_lists: List[List[int]] = [[] for _ in range(eff_p)]
        for reg_key in sorted(tradable_by_region.keys()):
            reg_idxs = tradable_by_region[reg_key]
            n_r = len(reg_idxs)
            if n_r == 0:
                continue
            c_size = max(1, int(round(n_r * cf_use)))
            if eff_p > 1 and n_r >= 4 and c_size >= n_r:
                c_size = max(2, n_r // 2)

            target_apps = max(1, int(math.ceil(eff_p * c_size / max(1, n_r))))
            all_perm = np.concatenate([rng.permutation(n_r) for _ in range(target_apps + 1)])
            cursor = 0
            for p_i in range(eff_p):
                if cursor + c_size > len(all_perm):
                    all_perm = np.concatenate([all_perm, rng.permutation(n_r)])
                picked_local = all_perm[cursor : cursor + c_size]
                cursor += c_size
                seen_local = set()
                for loc_i in picked_local:
                    gi = reg_idxs[int(loc_i)]
                    if gi not in seen_local:
                        seen_local.add(gi)
                        pass_lists[p_i].append(gi)

        # Include context-only macro series (e.g. ^VIX) and shuffle pass ticker ordering
        for p_i in range(eff_p):
            combined = list(dict.fromkeys(pass_lists[p_i] + ctx_only_idxs))
            if len(combined) > 1:
                order = rng.permutation(len(combined))
                combined = [combined[int(k)] for k in order]
            pass_lists[p_i] = combined
        return pass_lists

    # =====================================================================
    # Single Model Evaluation & Disk Cache
    # =====================================================================

    def _get_cache_path(
        self,
        run_id: str,
        ckpt_mtime: float,
        window_start: str,
        window_end: str,
        queries_per_date: int,
        full_universe: bool,
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        is_dual: bool = False,
        top_k: int = 5,
    ) -> Path:
        """Computes cache file path keyed by evaluation and multi-pass sampling parameters."""
        safe_id = _sanitize_slug(run_id)
        mtime_int = int(ckpt_mtime)
        u_flag = 1 if full_universe else 0
        eff_p = max(1, int(num_passes))
        cf_pct = int(round(max(0.05, min(1.0, float(cohort_fraction))) * 100))
        eff_k = max(1, int(top_k or 5))
        dual_tag = "_open1h" if is_dual else ""
        if eff_p == 1 and cf_pct == 100:
            fname = f"{safe_id}_{mtime_int}_{window_start}_{window_end}_{queries_per_date}_{u_flag}{dual_tag}.npz"
        elif eff_p == 1:
            fname = f"{safe_id}_{mtime_int}_{window_start}_{window_end}_{queries_per_date}_{u_flag}{dual_tag}_mpv2_p{eff_p}_c{cf_pct}.npz"
        else:
            fname = f"{safe_id}_{mtime_int}_{window_start}_{window_end}_{queries_per_date}_{u_flag}{dual_tag}_mpv2_p{eff_p}_c{cf_pct}_k{eff_k}.npz"
        return self.eval_cache_dir / fname

    @staticmethod
    def _is_dual_checkpoint(hp: Dict[str, Any], screener: Any = None) -> bool:
        if hp.get("model_type") == "dual_market_query" or hp.get("resolution") == "dual_1d_1h":
            return True
        model = getattr(screener, "model", None)
        return model is not None and hasattr(model, "hourly_backbone")

    def _infer_feature_cols_for_checkpoint(
        self,
        hp: Dict[str, Any],
        model: Optional[torch.nn.Module],
    ) -> List[str]:
        """Determines required feature column subset for a checkpoint."""
        if hp.get("feature_cols"):
            return list(hp["feature_cols"])
        fset = str(hp.get("feature_set") or "").strip().lower()
        if fset and fset in _FEATURE_SET_COLUMNS:
            return list(_FEATURE_SET_COLUMNS[fset])
        num_f = hp.get("num_features")
        if num_f is None and model is not None and hasattr(model, "revin") and hasattr(model.revin, "affine_weight"):
            num_f = int(model.revin.affine_weight.shape[-1])
        if num_f == len(LEGACY_FEATURE_COLUMNS):
            return list(LEGACY_FEATURE_COLUMNS)
        if num_f == len(ISOLATED_FEATURE_COLUMNS):
            return list(ISOLATED_FEATURE_COLUMNS)
        if num_f == len(FEATURE_COLUMNS):
            return list(FEATURE_COLUMNS)
        if num_f == len(CLEAN_EXTENDED_FEATURE_COLUMNS):
            return list(CLEAN_EXTENDED_FEATURE_COLUMNS)
        if num_f == len(EXTENDED_FEATURE_COLUMNS):
            return list(EXTENDED_FEATURE_COLUMNS)
        if num_f == len(V4_TIER1_FEATURE_COLUMNS):
            return list(V4_TIER1_FEATURE_COLUMNS)
        if num_f == len(V4_TIER2_FEATURE_COLUMNS):
            return list(V4_TIER2_FEATURE_COLUMNS)
        return list(FEATURE_COLUMNS)

    @staticmethod
    def _ticker_symbols_from_meta(store: Any, meta_queries: np.ndarray) -> np.ndarray:
        """Maps meta_queries[..., 0] (registry ticker id) to ticker symbols via the store."""
        id_to_sym = {int(meta[0]): store.tickers[i] for i, meta in enumerate(store.ticker_meta)}
        flat = meta_queries.reshape(-1)
        return np.array([id_to_sym.get(int(t), f"id{int(t)}") for t in flat], dtype=object)

    @staticmethod
    def _build_ckpt_meta_lut(store: Any, hp: Dict[str, Any], config_dir: Path, device: torch.device) -> Optional[torch.Tensor]:
        """Builds a fast [max_store_tid + 1, 4] lookup tensor mapping store ticker_id -> checkpoint's
        exact trained (ticker_id, sector_id, universe_id, is_index_id) metadata tuple."""
        if StockMetadataRegistry is None or not getattr(store, "ticker_meta", None):
            return None
        try:
            ckpt_reg = StockMetadataRegistry(
                config_dir=config_dir, ticker_vocab=hp.get("ticker_vocab")
            )
            max_tid = max([0] + [int(m[0]) for m in store.ticker_meta])
            lut = np.zeros((max_tid + 1, 4), dtype=np.int64)
            for idx_s, sym in enumerate(store.tickers):
                s_tid = int(store.ticker_meta[idx_s][0])
                if 0 <= s_tid <= max_tid:
                    lut[s_tid] = ckpt_reg.get_metadata_indices(sym)
            return torch.from_numpy(lut).to(device)
        except Exception as exc:
            logger.debug("Could not build ckpt meta LUT: %s", exc)
            return None

    @staticmethod
    def _is_oom_error(exc: BaseException) -> bool:
        """Returns True if an exception indicates CUDA / driver out-of-memory."""
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        accel_err = getattr(torch, "AcceleratorError", None)
        msg = str(exc).lower()
        if accel_err is not None and isinstance(exc, accel_err) and (
            "out of memory" in msg or "cudaerrormemoryallocation" in msg
        ):
            return True
        return (
            "cuda out of memory" in msg
            or "out of memory" in msg
            or "cudaerrormemoryallocation" in msg
        )

    @staticmethod
    def _build_query_chunk_ranges(num_queries: int, chunk_size: int) -> List[Tuple[int, int]]:
        """Splits [0, num_queries) into micro-chunks while merging any M==1 tail into the prior chunk."""
        n = int(num_queries)
        if n <= 0:
            return []
        cs = max(1, int(chunk_size))
        ranges = [(i, min(i + cs, n)) for i in range(0, n, cs)]
        if len(ranges) >= 2 and (ranges[-1][1] - ranges[-1][0]) == 1:
            ranges[-2] = (ranges[-2][0], ranges[-1][1])
            ranges.pop()
        return ranges

    @staticmethod
    def _default_query_chunk_size(model: Any, total_queries: int) -> int:
        """Selects VRAM-safe query chunk size while preserving cross-query blocks when present."""
        q_blocks = getattr(model, "query_blocks", None)
        has_q_blocks = bool(q_blocks is not None and len(q_blocks) > 0)
        has_factor_demean = bool(getattr(model, "factor_decomposed_head", False))
        if has_q_blocks or has_factor_demean:
            return min(max(64, int(total_queries)), 256)
        return 128

    @staticmethod
    def _autocast_context(device: Any) -> Any:
        """Enables bf16/fp16 mixed-precision autocast on CUDA to cut activation VRAM ~2-3x."""
        dev_str = str(device).lower()
        if dev_str.startswith("cuda") and torch.cuda.is_available():
            amp_dtype = (
                torch.bfloat16
                if getattr(torch.cuda, "is_bf16_supported", lambda: False)()
                else torch.float16
            )
            return torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
        return contextlib.nullcontext()

    def _get_inference_lock(self) -> Any:
        """Returns the InferenceEngine's inference_lock or a no-op context manager."""
        lock = getattr(self.inference_engine, "inference_lock", None)
        return lock if lock is not None else contextlib.nullcontext()

    def _compute_raw_predictions_1d(
        self,
        screener: Any,
        store: Any,
        eval_dates: List[str],
        milestones: List[int],
        queries_per_date: int,
        full_universe: bool,
        device: torch.device,
        job_ctx: Optional[Any] = None,
        seed: int = 42,
        date_batch_size: int = 1,
        query_chunk_size: Optional[int] = None,
        force_device: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Runs VRAM-efficient forward passes through MultiQueryMarketDataset.

        Encodes market context once per date and streams queries in micro-chunks under
        torch.inference_mode() + CUDA AMP autocast.
        Returns (preds [N, H, Q], targets [N, H], dates [N], tickers [N]).
        """
        dev = device if isinstance(device, torch.device) else torch.device(str(device))
        model = screener.model
        hp = screener.hp
        lookback = screener.lookback

        view = self._get_model_store_view(store, milestones)
        model_feature_cols = self._infer_feature_cols_for_checkpoint(hp, model)
        store_cols = list(getattr(store, "feature_cols", ()) or ())
        missing_cols = [c for c in model_feature_cols if c not in store_cols]
        if missing_cols:
            raise ValueError(
                f"Shared UniverseDataStore is missing required model feature columns: {missing_cols}"
            )
        col_indices = [store_cols.index(c) for c in model_feature_cols]

        q_count = len(store.tickers) if full_universe else int(queries_per_date)
        market_k = int(hp.get("market_context_size", 64))

        dataset = MultiQueryMarketDataset(
            store=view,
            dates=eval_dates,
            market_context_size=market_k,
            queries_per_date=q_count,
            lookback=lookback,
            horizon=len(milestones),
            max_milestone=max(milestones),
            max_target_date=None,
            min_active_stocks=1,
            seed=int(seed),
            is_train=False,
        )
        if len(dataset) == 0:
            raise RuntimeError("Rolling evaluation dataset is empty for the requested window.")

        eff_bs = max(1, int(date_batch_size))
        loader = DataLoader(dataset, batch_size=eff_bs, shuffle=False, num_workers=0)

        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []
        all_dates: List[np.ndarray] = []
        all_tickers: List[np.ndarray] = []

        total_batches = len(loader)
        meta_lut_cpu = self._build_ckpt_meta_lut(
            store, hp, getattr(self.market_data, "config_dir", ML_STOCK_CONFIG_DIR), torch.device("cpu")
        )
        meta_lut_dev: Optional[torch.Tensor] = None

        for b_idx, batch in enumerate(loader):
            if job_ctx is not None:
                if hasattr(job_ctx, "check_cancelled"):
                    job_ctx.check_cancelled()
                if hasattr(job_ctx, "update") and (b_idx % max(1, total_batches // 12) == 0):
                    job_ctx.update(
                        progress=0.50 + (b_idx / max(1, total_batches)) * 0.30,
                        message=f"Evaluating date {b_idx + 1}/{total_batches}...",
                    )
            # Slice required feature columns on CPU BEFORE transferring to GPU
            x_m_cpu = batch["x_market"][..., col_indices]
            x_q_cpu = batch["x_queries"][..., col_indices]
            y_cpu = batch["y"]
            B, M, H = y_cpu.shape

            mask_cpu = batch.get("key_padding_mask")
            q_mask_cpu = batch.get("query_padding_mask")
            meta_m_cpu = batch.get("meta_market")
            meta_q_cpu = batch.get("meta_queries")

            batch_dates = [str(d)[:10] for d in batch["date"]]
            expanded_dates = np.repeat(np.array(batch_dates, dtype=object), M)
            if meta_q_cpu is not None:
                tick_syms = self._ticker_symbols_from_meta(store, meta_q_cpu[..., 0].numpy())
            else:
                tick_syms = np.array([f"slot{j}" for _ in range(B) for j in range(M)], dtype=object)

            with self._get_inference_lock():
                model = screener.model
                if force_device:
                    actual_dev = _resolve_model_device(model, dev)
                    if actual_dev != dev and hasattr(model, "to"):
                        model = model.to(dev)
                        screener.model = model
                    if hasattr(screener, "device"):
                        screener.device = dev
                    exec_dev = dev
                else:
                    exec_dev = sync_screener_device(screener, dev) or dev

                if meta_lut_cpu is not None and (meta_lut_dev is None or meta_lut_dev.device != exec_dev):
                    meta_lut_dev = meta_lut_cpu.to(exec_dev)

                mask = mask_cpu.to(exec_dev, non_blocking=True) if mask_cpu is not None else None
                meta_m = meta_m_cpu.to(exec_dev, non_blocking=True) if meta_m_cpu is not None else None

                if meta_lut_dev is not None and meta_m is not None:
                    m_tid = meta_m[..., 0].clamp(0, meta_lut_dev.shape[0] - 1)
                    meta_m = meta_lut_dev[m_tid]
                    if mask is not None:
                        meta_m = meta_m.masked_fill(mask.unsqueeze(-1), 0)

                q_chunk = (
                    int(query_chunk_size)
                    if (query_chunk_size is not None and int(query_chunk_size) > 0)
                    else self._default_query_chunk_size(model, M)
                )

                model.eval()
                with torch.inference_mode(), self._autocast_context(exec_dev):
                    if hasattr(model, "encode_market"):
                        x_m = x_m_cpu.to(exec_dev, non_blocking=True)
                        h_m = model.encode_market(x_m, key_padding_mask=mask, meta_market=meta_m)
                        del x_m
                        chunk_preds: List[np.ndarray] = []
                        for s, e in self._build_query_chunk_ranges(M, q_chunk):
                            xq_c = x_q_cpu[:, s:e].to(exec_dev, non_blocking=True)
                            qm_c = q_mask_cpu[:, s:e].to(exec_dev, non_blocking=True) if q_mask_cpu is not None else None
                            mq_c = None
                            if meta_q_cpu is not None:
                                mq_c = meta_q_cpu[:, s:e].to(exec_dev, non_blocking=True)
                                if meta_lut_dev is not None:
                                    q_tid = mq_c[..., 0].clamp(0, meta_lut_dev.shape[0] - 1)
                                    mq_c = meta_lut_dev[q_tid]
                                    if qm_c is not None:
                                        mq_c = mq_c.masked_fill(qm_c.unsqueeze(-1), 0)
                            p_c = model.forward_with_market_state(
                                xq_c,
                                h_m,
                                key_padding_mask=mask,
                                meta_queries=mq_c,
                                query_padding_mask=qm_c,
                            )
                            chunk_preds.append(p_c.float().cpu().numpy())
                            del xq_c, qm_c, mq_c, p_c
                        del h_m, mask, meta_m
                        p_flat = np.concatenate(chunk_preds, axis=1).reshape(B * M, H, -1)
                    else:
                        del mask, meta_m
                        xq_all = x_q_cpu.reshape(B * M, x_q_cpu.shape[2], x_q_cpu.shape[3])
                        chunk_preds = []
                        for s, e in self._build_query_chunk_ranges(B * M, q_chunk):
                            xq_c = xq_all[s:e].to(exec_dev, non_blocking=True)
                            p_c = model(xq_c)
                            chunk_preds.append(p_c.reshape(e - s, H, -1).float().cpu().numpy())
                            del xq_c, p_c
                        p_flat = np.concatenate(chunk_preds, axis=0)

            y_flat = y_cpu.reshape(B * M, H).float().numpy()
            if q_mask_cpu is not None and q_mask_cpu.any():
                valid_np = (~q_mask_cpu.reshape(-1)).numpy()
            else:
                valid_np = np.ones(B * M, dtype=bool)
            all_preds.append(p_flat[valid_np])
            all_targets.append(y_flat[valid_np])
            all_dates.append(expanded_dates[valid_np])
            all_tickers.append(tick_syms[valid_np])

        if not all_preds:
            raise RuntimeError("Evaluation produced 0 valid samples across the rolling window.")

        p_cat = np.concatenate(all_preds, axis=0)
        t_cat = np.concatenate(all_targets, axis=0)
        d_cat = np.concatenate(all_dates, axis=0)
        k_cat = np.concatenate(all_tickers, axis=0)

        # Legacy 2-day model: head 2 holds the incremental day-2 return
        is_legacy_2day = (milestones == [1, 2] and hp.get("milestones") is None)
        if is_legacy_2day and p_cat.shape[1] >= 2:
            p_cat[:, 1] = p_cat[:, 0] + p_cat[:, 1]

        p_cat = np.sort(p_cat, axis=-1)
        return p_cat.astype(np.float32), t_cat.astype(np.float32), d_cat, k_cat

    # ------------------------------------------------------------------
    # Dual-resolution (1d + 1h) checkpoints: EOD closing hourly bar per date
    # ------------------------------------------------------------------

    def get_or_build_dual_store(
        self,
        screener: Any,
        max_tickers: int = 160,
        job_ctx: Optional[Any] = None,
    ) -> Any:
        """Builds (and caches per feature-set) a DualResolutionDataStore from tickers with both 1d and 1h data."""
        from src.features import HOURLY_FEATURE_COLUMNS, HourlyFeatureExtractor  # noqa: WPS433

        hp = screener.hp
        daily_cols = list(hp.get("daily_feature_cols") or hp.get("feature_cols") or FEATURE_COLUMNS)
        hourly_cols = list(hp.get("hourly_feature_cols") or HOURLY_FEATURE_COLUMNS)
        milestones = [int(m) for m in (hp.get("milestones") or [0, 1, 2, 3, 5])]
        key = ("dual", tuple(daily_cols), tuple(hourly_cols), tuple(milestones), max_tickers)
        with self._lock:
            cached = self._store_views.get(key)
            if cached is not None:
                return cached

        loader = self.market_data.loader
        stored_1d = set(loader.list_stored_tickers(interval="1d"))
        stored_1h = set(loader.list_stored_tickers(interval="1h"))
        both = sorted(stored_1d & stored_1h)
        macro_first = [s for s in ("SPY", "QQQ", "IWM", "DIA", "TLT", "IEF", "HYG", "^VIX", "^GSPC") if s in both]
        rest = [s for s in both if s not in macro_first]
        chosen = (macro_first + rest)[:max_tickers]

        raw_1d: Dict[str, pd.DataFrame] = {}
        raw_1h: Dict[str, pd.DataFrame] = {}
        for sym in chosen:
            try:
                d = loader.load(sym, interval="1d", auto_fetch=False)
                h = loader.load(sym, interval="1h", auto_fetch=False)
            except Exception:
                continue
            if d is not None and h is not None and not d.empty and not h.empty:
                raw_1d[sym] = d.iloc[-self.HISTORY_BARS:]
                raw_1h[sym] = h
        if not raw_1d:
            raise RuntimeError("No tickers with both 1d and 1h data available for dual-resolution evaluation.")

        store = DualResolutionDataStore(
            daily_feature_cols=daily_cols,
            hourly_feature_cols=hourly_cols,
            hourly_target_cols=[f"target_ret_{m}" for m in milestones],
        )
        fe_d = FeatureExtractor(feature_cols=daily_cols)
        feat_1d = fe_d.transform_universe(raw_1d, include_targets=False, meta_registry=store.meta_registry)
        fe_h = HourlyFeatureExtractor(feature_cols=hourly_cols, milestones=milestones)
        feat_1h = fe_h.transform_universe(
            raw_1h, daily_dfs=raw_1d, include_targets=True, meta_registry=store.meta_registry
        )
        store.build_from_dicts(feat_1d, feat_1h)
        with self._lock:
            self._store_views[key] = store
        return store

    @staticmethod
    def _filter_dual_eod_buckets(sample_buckets: List[Any]) -> List[Any]:
        """Filters DualResMultiQueryDataset._sample_buckets to each (date, region)'s first hourly bar.

        Sampling the first hourly bar of the trading day (min `tau_sec` per `(utc_ymd, region)`)
        ensures `rem_session_frac > 0` and `target_ret_0 = log(EOD_close / Hour1_close)` measures
        the true intraday rest-of-day return (rather than 0.0 at the closing bar).
        Supports both current `(tau_sec, region)` tuple buckets and legacy scalar `tau_sec` buckets.
        """
        if not sample_buckets:
            return []

        def _extract_tau_reg(bucket: Any) -> Optional[Tuple[int, str]]:
            if not bucket:
                return None
            # Buckets are lists of (tau_sec, region) tuples or scalar ints; take min tau in bucket
            best_tau: Optional[int] = None
            best_reg = ""
            for item in bucket:
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    t_val = int(item[0])
                    r_val = str(item[1])
                else:
                    t_val = int(item)
                    r_val = ""
                if best_tau is None or t_val < best_tau:
                    best_tau = t_val
                    best_reg = r_val
            return (best_tau, best_reg) if best_tau is not None else None

        day_region_first: Dict[Tuple[int, str], int] = {}
        parsed_buckets: List[Tuple[Any, Optional[Tuple[int, str]]]] = []
        for b in sample_buckets:
            tr = _extract_tau_reg(b)
            parsed_buckets.append((b, tr))
            if tr is None:
                continue
            tau, reg = tr
            d_ymd = int(datetime.fromtimestamp(tau, tz=timezone.utc).strftime("%Y%m%d"))
            key = (d_ymd, reg)
            prev = day_region_first.get(key)
            if prev is None or tau < prev:
                day_region_first[key] = tau

        keep_keys = {(tau, reg) for (_, reg), tau in day_region_first.items()}
        kept: List[Any] = []
        for b, tr in parsed_buckets:
            if tr is not None and tr in keep_keys:
                kept.append(b)
        return kept

    def _compute_raw_predictions_dual(
        self,
        screener: Any,
        eval_dates: List[str],
        milestones: List[int],
        queries_per_date: int,
        full_universe: bool,
        device: torch.device,
        job_ctx: Optional[Any] = None,
        seed: int = 42,
        date_batch_size: int = 1,
        query_chunk_size: Optional[int] = None,
        force_device: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluates a dual_1d_1h checkpoint at the first hourly bar (min UTC tau) with micro-chunked queries."""
        dev = device if isinstance(device, torch.device) else torch.device(str(device))
        hp = screener.hp
        model = screener.model
        store = self.get_or_build_dual_store(screener, job_ctx=job_ctx)

        ymd = lambda d: int(str(d)[:10].replace("-", ""))  # noqa: E731
        q_count = len(store.tickers) if full_universe else int(queries_per_date)
        ds = DualResMultiQueryDataset(
            store=store,
            min_ymd=ymd(eval_dates[0]),
            max_ymd=ymd(eval_dates[-1]),
            max_target_ymd=None,
            market_context_size=int(hp.get("market_context_size", 64)),
            queries_per_date=q_count,
            lookback_daily=int(hp.get("seq_len_daily", hp.get("seq_len", 60))),
            lookback_hourly=int(hp.get("seq_len_hourly", 56)),
            horizon=len(milestones),
            min_active_stocks=1,
            intraday_samples_per_day=None,
            seed=int(seed),
            is_train=False,
        )
        # Keep only the first hourly bar (min UTC tau) per (date, region)
        ds._sample_buckets = self._filter_dual_eod_buckets(ds._sample_buckets)
        if len(ds) == 0:
            raise RuntimeError("Dual-resolution rolling evaluation dataset is empty.")

        eff_bs = max(1, int(date_batch_size))
        loader = DataLoader(ds, batch_size=eff_bs, shuffle=False, num_workers=0)
        sym_of = {int(meta[0]): store.tickers[i] for i, meta in enumerate(store.ticker_meta)}
        meta_lut_cpu = self._build_ckpt_meta_lut(
            store, hp, getattr(self.market_data, "config_dir", ML_STOCK_CONFIG_DIR), torch.device("cpu")
        )
        meta_lut_dev: Optional[torch.Tensor] = None
        P, T, D, K = [], [], [], []
        for batch in loader:
            if job_ctx is not None and hasattr(job_ctx, "check_cancelled"):
                job_ctx.check_cancelled()

            M_q = int(batch["x_queries_daily"].shape[1])
            with self._get_inference_lock():
                model = screener.model
                if force_device:
                    actual_dev = _resolve_model_device(model, dev)
                    if actual_dev != dev and hasattr(model, "to"):
                        model = model.to(dev)
                        screener.model = model
                    if hasattr(screener, "device"):
                        screener.device = dev
                    exec_dev = dev
                else:
                    exec_dev = sync_screener_device(screener, dev) or dev

                if meta_lut_cpu is not None and (meta_lut_dev is None or meta_lut_dev.device != exec_dev):
                    meta_lut_dev = meta_lut_cpu.to(exec_dev)

                mask_d = batch["key_padding_mask"].to(exec_dev, non_blocking=True)
                mm_d = batch["meta_market"].to(exec_dev, non_blocking=True)
                if meta_lut_dev is not None:
                    mm_d = meta_lut_dev[mm_d[..., 0].clamp(0, meta_lut_dev.shape[0] - 1)].masked_fill(
                        mask_d.unsqueeze(-1), 0
                    )

                q_chunk = (
                    int(query_chunk_size)
                    if (query_chunk_size is not None and int(query_chunk_size) > 0)
                    else self._default_query_chunk_size(model, M_q)
                )

                model.eval()
                with torch.inference_mode(), self._autocast_context(exec_dev):
                    xmd = batch["x_market_daily"].to(exec_dev, non_blocking=True)
                    xmh = batch["x_market_hourly"].to(exec_dev, non_blocking=True)
                    sm = batch["session_market"].to(exec_dev, non_blocking=True)
                    h_m = model.encode_market(
                        xmd,
                        xmh,
                        session_market=sm,
                        key_padding_mask=mask_d,
                        meta_market=mm_d,
                    )
                    del xmd, xmh, sm, mm_d

                    chunk_preds: List[np.ndarray] = []
                    rem_all = batch["rem_session_frac"]
                    for s, e in self._build_query_chunk_ranges(M_q, q_chunk):
                        xqd_c = batch["x_queries_daily"][:, s:e].to(exec_dev, non_blocking=True)
                        xqh_c = batch["x_queries_hourly"][:, s:e].to(exec_dev, non_blocking=True)
                        sq_c = batch["session_queries"][:, s:e].to(exec_dev, non_blocking=True)
                        rem_c = (rem_all[:, s:e] if rem_all.ndim >= 2 else rem_all).to(exec_dev, non_blocking=True)
                        qm_c = batch["query_padding_mask"][:, s:e].to(exec_dev, non_blocking=True)
                        mq_c = batch["meta_queries"][:, s:e].to(exec_dev, non_blocking=True)
                        if meta_lut_dev is not None:
                            mq_c = meta_lut_dev[mq_c[..., 0].clamp(0, meta_lut_dev.shape[0] - 1)].masked_fill(
                                qm_c.unsqueeze(-1), 0
                            )
                        p_c = model.forward_with_market_state(
                            xqd_c,
                            xqh_c,
                            h_m,
                            session_queries=sq_c,
                            rem_session_frac=rem_c,
                            key_padding_mask=mask_d,
                            meta_queries=mq_c,
                            query_padding_mask=qm_c,
                        )
                        chunk_preds.append(p_c.float().cpu().numpy())
                        del xqd_c, xqh_c, sq_c, rem_c, qm_c, mq_c, p_c
                    del h_m, mask_d

            preds_np = np.concatenate(chunk_preds, axis=1)
            B, M, H, Qn = preds_np.shape
            valid = (~batch["query_padding_mask"].reshape(-1)).numpy()
            dates_b = np.repeat(np.array([str(x)[:10] for x in batch["date"]], dtype=object), M)
            ticks = np.array(
                [sym_of.get(int(t), f"id{int(t)}") for t in batch["meta_queries"][..., 0].reshape(-1).numpy()],
                dtype=object,
            )
            P.append(preds_np.reshape(B * M, H, Qn)[valid])
            T.append(batch["y"].reshape(B * M, H).float().numpy()[valid])
            D.append(dates_b[valid])
            K.append(ticks[valid])
        p_cat = np.sort(np.concatenate(P, axis=0), axis=-1)
        return p_cat.astype(np.float32), np.concatenate(T).astype(np.float32), np.concatenate(D), np.concatenate(K)

    def _run_raw_pass_with_oom_recovery(
        self,
        screener: Any,
        store: Any,
        is_dual: bool,
        eval_dates: List[str],
        milestones: List[int],
        queries_per_date: int,
        full_universe: bool,
        job_ctx: Optional[Any] = None,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Executes a 1d or dual backtest pass with proactive VRAM trim and 3-stage OOM auto-recovery.

        Stage 1: GPU normal (date_batch_size=1, query_chunk_size=128/256, CUDA AMP autocast).
        Stage 2: On CUDA OOM, evicts all idle cached models, clears CUDA cache, retries with query_chunk_size=32.
        Stage 3: If external GPU contention leaves <40 MiB, offloads current model to CPU and finishes pass cleanly.
        """
        ckpt_p = getattr(screener, "checkpoint_path", None)
        trim_fn = getattr(self.inference_engine, "trim_gpu_cache_for_backtest", None)
        if callable(trim_fn):
            try:
                trim_fn(keep_path=ckpt_p, min_free_mb=1500, force=False)
            except Exception:
                pass

        with self._get_inference_lock():
            raw_dev = getattr(screener, "device", torch.device("cpu"))
            dev = raw_dev if isinstance(raw_dev, torch.device) else torch.device(str(raw_dev))

        def _invoke(
            target_dev: torch.device,
            d_bs: Optional[int] = None,
            q_cs: Optional[int] = None,
            force_device: bool = False,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            fn = self._compute_raw_predictions_dual if is_dual else self._compute_raw_predictions_1d
            base_kwargs: Dict[str, Any] = {
                "screener": screener,
                "eval_dates": eval_dates,
                "milestones": milestones,
                "queries_per_date": queries_per_date,
                "full_universe": full_universe,
                "device": target_dev,
                "job_ctx": job_ctx,
                "seed": seed,
            }
            if not is_dual:
                base_kwargs["store"] = store
            if d_bs is not None or q_cs is not None or force_device:
                try:
                    sig_params = inspect.signature(fn).parameters
                except Exception:
                    sig_params = {}
                if d_bs is not None and "date_batch_size" in sig_params:
                    base_kwargs["date_batch_size"] = d_bs
                if q_cs is not None and "query_chunk_size" in sig_params:
                    base_kwargs["query_chunk_size"] = q_cs
                if force_device and "force_device" in sig_params:
                    base_kwargs["force_device"] = True
            return fn(**base_kwargs)

        try:
            return _invoke(dev)
        except Exception as exc1:
            if not (self._is_oom_error(exc1) and dev.type == "cuda"):
                raise
            logger.warning(
                "CUDA OOM during backtest pass (stage 1: %s); trimming GPU cache and retrying with micro-chunk=32...",
                exc1,
            )
            if callable(trim_fn):
                try:
                    trim_fn(keep_path=ckpt_p, force=True)
                except Exception:
                    pass
            with self._get_inference_lock():
                gc.collect()
                if torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass

            try:
                return _invoke(dev, d_bs=1, q_cs=32)
            except Exception as exc2:
                if not self._is_oom_error(exc2):
                    raise
                logger.warning(
                    "CUDA OOM persisted at micro-chunk=32 (%s); falling back to CPU for this backtest pass.",
                    exc2,
                )
                orig_dev = dev
                cpu_dev = torch.device("cpu")
                with self._get_inference_lock():
                    if hasattr(screener, "model") and screener.model is not None:
                        screener.model = screener.model.to(cpu_dev)
                    if hasattr(screener, "device"):
                        screener.device = cpu_dev
                    gc.collect()
                    if torch.cuda.is_available():
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                if job_ctx is not None and hasattr(job_ctx, "update"):
                    job_ctx.update(
                        progress=0.50,
                        message="GPU memory busy (external process); completing backtest pass on CPU...",
                    )
                try:
                    return _invoke(cpu_dev, d_bs=2, q_cs=128, force_device=True)
                finally:
                    if orig_dev.type == "cuda" and torch.cuda.is_available():
                        with self._get_inference_lock():
                            engine_dev = getattr(self.inference_engine, "device", orig_dev)
                            if (
                                getattr(engine_dev, "type", "cpu") == "cuda"
                                and hasattr(screener, "model")
                                and screener.model is not None
                            ):
                                try:
                                    screener.model = screener.model.to(orig_dev)
                                    if hasattr(screener, "device"):
                                        screener.device = _resolve_model_device(screener.model, orig_dev)
                                except Exception as restore_exc:
                                    if self._is_oom_error(restore_exc):
                                        logger.warning(
                                            "GPU VRAM still constrained after CPU backtest pass; leaving screener on CPU."
                                        )
                                        screener.model = screener.model.to(cpu_dev)
                                        if hasattr(screener, "device"):
                                            screener.device = cpu_dev
                                        if torch.cuda.is_available():
                                            try:
                                                torch.cuda.empty_cache()
                                            except Exception:
                                                pass
                                    else:
                                        raise

    _CURVE_ARRAY_KEYS = (
        "portfolio_nav",
        "long_leg_nav",
        "short_leg_nav",
        "benchmark_nav",
        "spy_nav",
        "universe_nav",
        "drawdown_curve",
        "curve_dates",
        "dates",
    )

    @staticmethod
    def _normalize_backtest_mode(
        screen_mode: str = "single",
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        ranking_mode: str = "q50",
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    ) -> Tuple[str, int, float, str, float]:
        """Normalizes screen_mode, num_passes, cohort_fraction, ranking_mode, and risk_free_rate."""
        mode_raw = str(screen_mode or "single").strip().lower()
        p_raw = max(1, int(num_passes or 1))
        if mode_raw in ("multi_pass", "multipass", "multi", "consensus"):
            eff_mode = "multi_pass"
            eff_passes = max(2, p_raw) if p_raw == 1 else p_raw
        elif p_raw > 1:
            eff_mode = "multi_pass"
            eff_passes = p_raw
        else:
            eff_mode = "single"
            eff_passes = 1
        cf_val = float(cohort_fraction if cohort_fraction is not None else 1.0)
        if cf_val > 1.0 and cf_val <= 100.0:
            cf_val = cf_val / 100.0
        eff_cf = max(0.05, min(1.0, cf_val))
        rm_raw = normalize_ranking_mode(ranking_mode)
        rf_val = float(risk_free_rate if risk_free_rate is not None else DEFAULT_RISK_FREE_RATE)
        if rf_val > 1.0:  # Allow percentage input like 4.0 -> 0.04
            rf_val = rf_val / 100.0
        rf_val = max(-0.05, min(0.25, rf_val))
        return eff_mode, eff_passes, eff_cf, rm_raw, rf_val

    _meta_registry_singleton: Optional[Any] = None

    @classmethod
    def _is_context_only_symbol(cls, sym: str) -> bool:
        """Checks whether a ticker symbol is a macro context-only or index (^...) series."""
        clean = str(sym or "").strip()
        if not clean:
            return False
        if clean.startswith("^"):
            return True
        if StockMetadataRegistry is None:
            return False
        if cls._meta_registry_singleton is None:
            try:
                cls._meta_registry_singleton = StockMetadataRegistry(config_dir=ML_STOCK_CONFIG_DIR)
            except Exception:
                cls._meta_registry_singleton = False
        reg = cls._meta_registry_singleton
        if reg and hasattr(reg, "is_context_only"):
            try:
                return bool(reg.is_context_only(clean))
            except Exception:
                return False
        return False

    @classmethod
    def _filter_tradable_equities(
        cls,
        preds: np.ndarray,
        targets: np.ndarray,
        dates: np.ndarray,
        tickers: Optional[np.ndarray],
        hit_rates: Optional[np.ndarray] = None,
        sign_consistency: Optional[np.ndarray] = None,
        short_hit_rates: Optional[np.ndarray] = None,
        allow_empty: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Filters out macro context-only and index (^...) symbols before Top-K portfolio simulation."""
        if tickers is None or len(tickers) != len(dates) or len(dates) == 0:
            return preds, targets, dates, tickers, hit_rates, sign_consistency, short_hit_rates

        keep = np.ones(len(tickers), dtype=bool)
        real_symbol_seen = False
        for idx, sym_raw in enumerate(tickers):
            sym = str(sym_raw or "").strip()
            if not sym or sym.startswith("slot") or sym.startswith("id"):
                continue
            real_symbol_seen = True
            if cls._is_context_only_symbol(sym):
                keep[idx] = False

        if not real_symbol_seen or np.all(keep) or (not allow_empty and not np.any(keep)):
            return preds, targets, dates, tickers, hit_rates, sign_consistency, short_hit_rates

        return (
            preds[keep],
            targets[keep],
            dates[keep],
            tickers[keep],
            hit_rates[keep] if hit_rates is not None and len(hit_rates) == len(keep) else hit_rates,
            sign_consistency[keep] if sign_consistency is not None and len(sign_consistency) == len(keep) else sign_consistency,
            short_hit_rates[keep] if short_hit_rates is not None and len(short_hit_rates) == len(keep) else short_hit_rates,
        )

    def _compute_single_or_multipass_predictions(
        self,
        screener: Any,
        is_dual: bool,
        eval_dates: List[str],
        milestones: List[int],
        quantiles: List[float],
        queries_per_date: int,
        full_universe: bool,
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        top_k: int = 5,
        job_ctx: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Runs single-pass or multi-pass randomized cohort inference and aggregates consensus stats."""
        eff_passes = max(1, int(num_passes))
        eff_cf = max(0.05, min(1.0, float(cohort_fraction)))

        store = None
        if not is_dual:
            req_feature_cols = self._infer_feature_cols_for_checkpoint(
                getattr(screener, "hp", {}) or {},
                getattr(screener, "model", None),
            )
            store = self.get_or_build_shared_universe_store(
                force_rebuild=False,
                job_ctx=job_ctx,
                required_feature_cols=req_feature_cols,
            )
            if store is None:
                raise RuntimeError("Failed to build UniverseDataStore for rolling backtester.")

        if eff_passes == 1:
            run_full = bool(full_universe and eff_cf >= 0.999)
            if run_full:
                pass_q = queries_per_date
            elif full_universe:
                pool_n = len(getattr(store, "tickers", []) or []) if store is not None else max(queries_per_date, 512)
                pass_q = max(16, int(round(max(pool_n, queries_per_date) * eff_cf)))
            else:
                pass_q = queries_per_date if eff_cf >= 0.999 else max(16, int(round(queries_per_date * eff_cf)))

            p, t, d, k = self._run_raw_pass_with_oom_recovery(
                screener=screener,
                store=store,
                is_dual=is_dual,
                eval_dates=eval_dates,
                milestones=milestones,
                queries_per_date=pass_q,
                full_universe=run_full,
                job_ctx=job_ctx,
                seed=42,
            )
            return p, t, d, k, None, None, None

        # Multi-pass randomized regional sub-cohort consensus aggregation
        # Always enforce strict subsampling (<= 50% when user left 100% selected) so each pass
        # evaluates a distinct randomized peer context AND query cohort across every region.
        cf_use = eff_cf if eff_cf < 0.999 else 0.50
        has_real_1d_store = bool(not is_dual and store is not None and hasattr(store, "features"))
        regional_cohorts: List[List[int]] = (
            self._build_balanced_regional_cohorts(store, eff_passes, cf_use, seed=42)
            if has_real_1d_store
            else []
        )
        if full_universe:
            pass_q = max(16, int(round(max(queries_per_date, 256) * cf_use)))
        else:
            pass_q = max(16, int(round(queries_per_date * cf_use)))

        eff_top_k = max(1, int(top_k or 5))
        q_arr = np.asarray(quantiles, dtype=np.float64)
        med_idx = int(np.argmin(np.abs(q_arr - 0.5))) if len(q_arr) else 0
        H = len(milestones)
        Q = len(quantiles)

        pred_sums: Dict[Tuple[str, str], np.ndarray] = {}
        target_map: Dict[Tuple[str, str], np.ndarray] = {}
        app_counts: Dict[Tuple[str, str], int] = {}
        top_hits: Dict[Tuple[str, str], np.ndarray] = {}
        bottom_hits: Dict[Tuple[str, str], np.ndarray] = {}
        pos_counts: Dict[Tuple[str, str], np.ndarray] = {}

        for p_idx in range(eff_passes):
            seed = 42 + p_idx * 1009
            pass_store = store
            pass_full = False
            pass_q_eff = pass_q
            if has_real_1d_store and p_idx < len(regional_cohorts) and regional_cohorts[p_idx]:
                pass_store = self._build_subcohort_store_view(store, regional_cohorts[p_idx])
                if full_universe:
                    # Evaluate 100% of this pass's randomized ~cf_use regional sub-cohort
                    pass_full = True
                    pass_q_eff = len(pass_store.tickers)
                else:
                    pass_full = False
                    pass_q_eff = max(16, int(round(queries_per_date * cf_use)))
            elif is_dual:
                pass_full = False
                pass_q_eff = max(16, int(round(min(queries_per_date, 128) * cf_use)))

            if job_ctx is not None:
                if hasattr(job_ctx, "check_cancelled"):
                    job_ctx.check_cancelled()
                if hasattr(job_ctx, "update"):
                    cohort_lbl = f"{int(round(cf_use * 100))}% sub-cohort"
                    job_ctx.update(
                        progress=0.15 + (p_idx / eff_passes) * 0.65,
                        message=f"Multi-pass backtest pass {p_idx + 1}/{eff_passes} ({cohort_lbl})...",
                    )
            p_arr, t_arr, d_arr, k_arr = self._run_raw_pass_with_oom_recovery(
                screener=screener,
                store=pass_store,
                is_dual=is_dual,
                eval_dates=eval_dates,
                milestones=milestones,
                queries_per_date=pass_q_eff,
                full_universe=pass_full,
                job_ctx=None,
                seed=seed,
            )

            if len(d_arr) == 0:
                continue

            p_arr, t_arr, d_arr, k_arr, _, _, _ = self._filter_tradable_equities(
                p_arr, t_arr, d_arr, k_arr, allow_empty=True
            )
            if len(d_arr) == 0:
                continue

            date_strs = np.array([str(x)[:10] for x in d_arr], dtype=object)
            sym_strs = np.array([str(x) for x in k_arr], dtype=object)
            med_preds = p_arr[:, :, med_idx]  # [Np, H]
            is_top_pass = np.zeros((len(d_arr), H), dtype=np.float64)
            is_bottom_pass = np.zeros((len(d_arr), H), dtype=np.float64)

            date_buckets: Dict[str, List[int]] = {}
            for row_i, ds in enumerate(date_strs):
                date_buckets.setdefault(ds, []).append(row_i)

            for ds, idxs in date_buckets.items():
                idx_np = np.asarray(idxs, dtype=np.int64)
                for h_i in range(H):
                    scores_h = med_preds[idx_np, h_i]
                    pos_mask = scores_h > 0.0
                    if np.any(pos_mask):
                        pos_rows = idx_np[pos_mask]
                        pos_scores = scores_h[pos_mask]
                        k_take = min(eff_top_k, len(pos_rows))
                        if len(pos_rows) > k_take:
                            order = np.argsort(pos_scores)[::-1][:k_take]
                            winners = pos_rows[order]
                        else:
                            winners = pos_rows
                        is_top_pass[winners, h_i] = 1.0

                    neg_mask = scores_h < 0.0
                    if np.any(neg_mask):
                        neg_rows = idx_np[neg_mask]
                        neg_scores = -scores_h[neg_mask]
                        k_short_take = min(eff_top_k, len(neg_rows))
                        if len(neg_rows) > k_short_take:
                            s_order = np.argsort(neg_scores)[::-1][:k_short_take]
                            s_winners = neg_rows[s_order]
                        else:
                            s_winners = neg_rows
                        is_bottom_pass[s_winners, h_i] = 1.0

            for row_i in range(len(d_arr)):
                key = (str(date_strs[row_i]), str(sym_strs[row_i]))
                p_row = p_arr[row_i].astype(np.float64)
                pos_row = (p_row[:, med_idx] > 0.0).astype(np.float64)
                if key not in pred_sums:
                    pred_sums[key] = p_row.copy()
                    target_map[key] = t_arr[row_i].astype(np.float32)
                    app_counts[key] = 1
                    top_hits[key] = is_top_pass[row_i].copy()
                    bottom_hits[key] = is_bottom_pass[row_i].copy()
                    pos_counts[key] = pos_row
                else:
                    pred_sums[key] += p_row
                    app_counts[key] += 1
                    top_hits[key] += is_top_pass[row_i]
                    bottom_hits[key] += is_bottom_pass[row_i]
                    pos_counts[key] += pos_row

        sorted_keys = sorted(pred_sums.keys())
        N = len(sorted_keys)
        if N == 0:
            return (
                np.zeros((0, H, Q), dtype=np.float32),
                np.zeros((0, H), dtype=np.float32),
                np.array([], dtype=object),
                np.array([], dtype=object),
                np.zeros((0, H), dtype=np.float32),
                np.zeros((0, H), dtype=np.float32),
                np.zeros((0, H), dtype=np.float32),
            )

        out_preds = np.empty((N, H, Q), dtype=np.float32)
        out_targets = np.empty((N, H), dtype=np.float32)
        out_dates = np.empty(N, dtype=object)
        out_tickers = np.empty(N, dtype=object)
        out_hit_rates = np.empty((N, H), dtype=np.float32)
        out_short_hit_rates = np.empty((N, H), dtype=np.float32)
        out_sign_cons = np.empty((N, H), dtype=np.float32)

        expected_apps = max(1.0, float(eff_passes) * float(cf_use))
        for i, key in enumerate(sorted_keys):
            cnt = float(max(1, app_counts[key]))
            out_preds[i] = np.sort((pred_sums[key] / cnt).astype(np.float32), axis=-1)
            out_targets[i] = target_map[key]
            out_dates[i] = key[0]
            out_tickers[i] = key[1]
            # Per-appearance Top-K hit rate scaled by coverage confidence vs expected_apps
            coverage_w = min(1.0, cnt / expected_apps)
            out_hit_rates[i] = ((top_hits[key] / cnt) * coverage_w).astype(np.float32)
            out_short_hit_rates[i] = ((bottom_hits[key] / cnt) * coverage_w).astype(np.float32)
            pos_frac = pos_counts[key] / cnt
            out_sign_cons[i] = np.maximum(pos_frac, 1.0 - pos_frac).astype(np.float32)

        return out_preds, out_targets, out_dates, out_tickers, out_hit_rates, out_sign_cons, out_short_hit_rates

    @classmethod
    def _build_v2_equity_curves(
        cls,
        primary_h: str,
        curves_top5: Dict[str, Any],
        curves_top10: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Builds canonical schema_version=2 multi-horizon, multi-tranche NAV & drawdown curves."""
        primary_c = curves_top5.get(primary_h, {})
        c_dates = primary_c.get("curve_dates") or primary_c.get("dates", [])
        scalar_keys = (
            "actual_return", "annualized_return", "benchmark_return", "universe_return",
            "excess_return", "excess_return_universe",
            "alpha", "alpha_annualized", "alpha_daily", "alpha_t_stat",
            "beta", "beta_active", "r_squared",
            "sharpe", "benchmark_sharpe", "information_ratio", "sortino", "calmar",
            "max_drawdown", "win_rate", "up_capture", "down_capture",
            "active_days", "total_days", "risk_free_rate", "ranking_mode", "benchmark_ticker",
            "position_mode", "long_k", "short_k", "long_weight", "short_weight", "short_borrow_rate",
            "long_leg_return", "short_leg_return", "long_win_rate", "short_win_rate",
            "long_active_days", "short_active_days",
        )

        def _pack_tranche(c_obj: Dict[str, Any]) -> Dict[str, Any]:
            tr: Dict[str, Any] = {
                "dates": c_obj.get("dates", []),
                "curve_dates": c_obj.get("curve_dates") or c_obj.get("dates", []),
                "portfolio_nav": c_obj.get("portfolio_nav", []),
                "long_leg_nav": c_obj.get("long_leg_nav", []),
                "short_leg_nav": c_obj.get("short_leg_nav", []),
                "benchmark_nav": c_obj.get("benchmark_nav", []),
                "spy_nav": c_obj.get("spy_nav", []),
                "universe_nav": c_obj.get("universe_nav", []),
                "drawdown_curve": c_obj.get("drawdown_curve", []),
            }
            for sk in scalar_keys:
                if sk in c_obj:
                    tr[sk] = c_obj[sk]
            return tr

        per_h_curves: Dict[str, Any] = {}
        for h_key in curves_top5.keys():
            c5 = curves_top5.get(h_key, {})
            c10 = curves_top10.get(h_key, {})
            per_h_curves[h_key] = {
                "dates": c5.get("dates", []),
                "curve_dates": c5.get("curve_dates") or c5.get("dates", []),
                "top5": _pack_tranche(c5),
                "top10": _pack_tranche(c10),
            }

        primary_block = _pack_tranche(primary_c)
        primary_block["horizon"] = primary_h
        return {
            "schema_version": 2,
            "dates": primary_c.get("dates", []),
            "curve_dates": c_dates,
            "horizon": primary_h,
            "portfolio_nav": primary_c.get("portfolio_nav", []),
            "benchmark_nav": primary_c.get("benchmark_nav", []),
            "spy_nav": primary_c.get("spy_nav", []),
            "universe_nav": primary_c.get("universe_nav", []),
            "drawdown_curve": primary_c.get("drawdown_curve", []),
            "primary": primary_block,
            "per_horizon": per_h_curves,
        }

    @classmethod
    def _format_per_horizon(
        cls,
        metrics: Dict[str, Any],
        curves5: Dict[str, Any],
        curves10: Dict[str, Any],
        milestones: List[int],
    ) -> Dict[str, Dict[str, Any]]:
        """Formats per-horizon keys (`1d`, `2d`, ...) combining quantile metrics + Top-5/Top-10 curves & CAPM factors."""
        out: Dict[str, Dict[str, Any]] = {}
        str_keys = ("ranking_mode", "benchmark_ticker", "position_mode")
        risk_keys = (
            "actual_return", "annualized_return", "benchmark_return", "universe_return",
            "excess_return", "excess_return_universe",
            "alpha", "alpha_annualized", "alpha_daily", "alpha_t_stat",
            "beta", "beta_active", "r_squared",
            "win_rate", "active_days", "total_days", "max_drawdown",
            "sharpe", "benchmark_sharpe", "information_ratio", "sortino", "calmar",
            "up_capture", "down_capture", "risk_free_rate", "ranking_mode", "benchmark_ticker",
            "position_mode", "long_k", "short_k", "long_weight", "short_weight", "short_borrow_rate",
            "long_leg_return", "short_leg_return", "long_win_rate", "short_win_rate",
            "long_active_days", "short_active_days",
            "portfolio_nav", "long_leg_nav", "short_leg_nav", "benchmark_nav", "spy_nav", "universe_nav", "drawdown_curve", "curve_dates",
        )

        def _default_for(k: str) -> Any:
            if k in cls._CURVE_ARRAY_KEYS:
                return []
            if k in str_keys:
                return ""
            return 0.0

        for h_idx, m in enumerate(milestones):
            h_key = f"{m}d"
            i = h_idx + 1
            c5 = curves5.get(h_key, {})
            c10 = curves10.get(h_key, {})
            entry: Dict[str, Any] = {
                "milestone": m,
                "horizon_name": h_key,
                "ic": metrics.get(f"ic_h{i}", 0.0),
                "directional_accuracy": metrics.get(f"dir_acc_h{i}", 0.0),
                "mae": metrics.get(f"mae_h{i}", 0.0),
                "rmse": metrics.get(f"rmse_h{i}", 0.0),
                "pinball_loss": metrics.get(f"pinball_h{i}", 0.0),
                "coverage_80": metrics.get(f"coverage_h{i}", 0.0),
                "width_80": metrics.get(f"width_h{i}", 0.0),
                "coverage_50": metrics.get(f"coverage_50_h{i}"),
                "width_50": metrics.get(f"width_50_h{i}"),
                "coverage_90": metrics.get(f"coverage_90_h{i}"),
                "width_90": metrics.get(f"width_90_h{i}"),
                "top5": {k: c5.get(k, _default_for(k)) for k in risk_keys},
                "top10": {k: c10.get(k, _default_for(k)) for k in risk_keys},
            }
            for k in risk_keys:
                if k not in cls._CURVE_ARRAY_KEYS:
                    entry[k] = c5.get(k, _default_for(k))
            out[h_key] = entry
        return out

    def _load_or_compute_cached_pass_arrays(
        self,
        screener: Any,
        resolved_id: str,
        ckpt_mtime: float,
        is_dual: bool,
        eval_dates: List[str],
        window_start: str,
        window_end: str,
        milestones: List[int],
        quantiles: List[float],
        queries_per_date: int,
        full_universe: bool,
        num_passes: int,
        cohort_fraction: float,
        top_k: int,
        force_recompute: bool,
        job_ctx: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], List[int], List[float], bool]:
        """Loads cached raw/multi-pass arrays from disk or runs inference and persists them."""
        cache_path = self._get_cache_path(
            run_id=resolved_id,
            ckpt_mtime=ckpt_mtime,
            window_start=window_start,
            window_end=window_end,
            queries_per_date=queries_per_date,
            full_universe=full_universe,
            num_passes=num_passes,
            cohort_fraction=cohort_fraction,
            is_dual=is_dual,
            top_k=top_k,
        )
        loaded_from_cache = False
        raw_preds: Optional[np.ndarray] = None
        raw_targets: Optional[np.ndarray] = None
        sample_dates: Optional[np.ndarray] = None
        sample_tickers: Optional[np.ndarray] = None
        hit_rates: Optional[np.ndarray] = None
        sign_consistency: Optional[np.ndarray] = None
        short_hit_rates: Optional[np.ndarray] = None

        if not force_recompute and cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as data:
                    raw_preds = data["preds"]
                    raw_targets = data["targets"]
                    sample_dates = data["dates"]
                    sample_tickers = data["tickers"] if "tickers" in data.files else None
                    hit_rates = data["hit_rates"] if "hit_rates" in data.files else None
                    sign_consistency = data["sign_consistency"] if "sign_consistency" in data.files else None
                    short_hit_rates = data["short_hit_rates"] if "short_hit_rates" in data.files else None
                    milestones = [int(x) for x in data["milestones"]]
                    quantiles = [float(x) for x in data["quantiles"]]
                    loaded_from_cache = True
                    logger.debug("Loaded cached 63d predictions for %s from %s", resolved_id, cache_path)
            except Exception as e:
                logger.debug("Failed loading cache at %s: %s", cache_path, e)
                loaded_from_cache = False

        if not loaded_from_cache:
            if job_ctx and hasattr(job_ctx, "update"):
                job_ctx.update(progress=0.10, message=f"Running backtest inference for {resolved_id}...")
            raw_preds, raw_targets, sample_dates, sample_tickers, hit_rates, sign_consistency, short_hit_rates = (
                self._compute_single_or_multipass_predictions(
                    screener=screener,
                    is_dual=is_dual,
                    eval_dates=eval_dates,
                    milestones=milestones,
                    quantiles=quantiles,
                    queries_per_date=queries_per_date,
                    full_universe=full_universe,
                    num_passes=num_passes,
                    cohort_fraction=cohort_fraction,
                    top_k=top_k,
                    job_ctx=job_ctx,
                )
            )
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            try:
                save_kwargs: Dict[str, Any] = {
                    "preds": raw_preds,
                    "targets": raw_targets,
                    "dates": np.asarray(sample_dates, dtype=str),
                    "tickers": np.asarray(
                        sample_tickers if sample_tickers is not None else [""] * len(sample_dates),
                        dtype=str,
                    ),
                    "milestones": np.array(milestones, dtype=np.int32),
                    "quantiles": np.array(quantiles, dtype=np.float32),
                }
                if hit_rates is not None:
                    save_kwargs["hit_rates"] = hit_rates
                if sign_consistency is not None:
                    save_kwargs["sign_consistency"] = sign_consistency
                if short_hit_rates is not None:
                    save_kwargs["short_hit_rates"] = short_hit_rates
                _atomic_savez_compressed(cache_path, **save_kwargs)
            except Exception as e:
                logger.warning("Could not save evaluation cache to %s: %s", cache_path, e)

        assert raw_preds is not None and raw_targets is not None and sample_dates is not None
        return (
            raw_preds,
            raw_targets,
            sample_dates,
            sample_tickers,
            hit_rates,
            sign_consistency,
            short_hit_rates,
            milestones,
            quantiles,
            loaded_from_cache,
        )

    def evaluate_single_model(
        self,
        db: Any,
        run_id: str,
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        force_recompute: bool = False,
        job_ctx: Optional[Any] = None,
        screen_mode: str = "single",
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        ranking_mode: str = "q50",
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        compare_single_vs_multipass: bool = False,
        persist: bool = True,
        long_k: Optional[int] = None,
        short_k: int = 0,
        short_borrow_rate: float = DEFAULT_SHORT_BORROW_RATE,
        compare_long_short: bool = False,
        compute_diagnostics: bool = True,
    ) -> Dict[str, Any]:
        """Evaluates a single model checkpoint over the latest realized trading window.

        Supports both Single-Screen (1-Pass) and Multi-Pass Randomized Cohort Consensus,
        Long-Only / Long-Short / Short-Only books with annualized borrow cost,
        SPY-benchmarked CAPM factor attribution + multi-horizon NAV & Drawdown curves,
        and persists to SQLite.
        """
        eff_mode, eff_passes, eff_cf, eff_ranking, eff_rf = self._normalize_backtest_mode(
            screen_mode=screen_mode,
            num_passes=num_passes,
            cohort_fraction=cohort_fraction,
            ranking_mode=ranking_mode,
            risk_free_rate=risk_free_rate,
        )
        eff_long_k, eff_short_k, position_mode, long_w, short_w, eff_borrow = normalize_book_sizing(
            long_k=long_k,
            short_k=short_k,
            top_k=top_k,
            short_borrow_rate=short_borrow_rate,
        )
        eff_top_k_hits = max(eff_long_k, eff_short_k, int(top_k or 5))

        screener, ckpt_path, resolved_id = self.inference_engine.resolve_screener_and_run_id(run_id)
        hp = screener.hp
        milestones = [int(m) for m in (hp.get("milestones") or [1, 2])]
        quantiles = [float(q) for q in screener.quantiles]
        ckpt_mtime = ckpt_path.stat().st_mtime
        is_dual = self._is_dual_checkpoint(hp, screener)

        # Determine evaluation window
        max_m = max(milestones) if milestones else 5
        eval_dates, window_start, window_end = self.determine_eval_window(
            trading_days=trading_days,
            max_milestone=max_m,
        )

        # Determine OOS status
        cutoff_date = hp.get("val_end") or hp.get("train_end") or "2026-05-31"
        is_strictly_oos = bool(window_start > cutoff_date)

        (
            raw_preds,
            raw_targets,
            sample_dates,
            sample_tickers,
            hit_rates,
            sign_consistency,
            short_hit_rates,
            milestones,
            quantiles,
            loaded_from_cache,
        ) = self._load_or_compute_cached_pass_arrays(
            screener=screener,
            resolved_id=resolved_id,
            ckpt_mtime=ckpt_mtime,
            is_dual=is_dual,
            eval_dates=eval_dates,
            window_start=window_start,
            window_end=window_end,
            milestones=milestones,
            quantiles=quantiles,
            queries_per_date=queries_per_date,
            full_universe=full_universe,
            num_passes=eff_passes,
            cohort_fraction=eff_cf,
            top_k=eff_top_k_hits,
            force_recompute=force_recompute,
            job_ctx=job_ctx,
        )

        trad_preds, trad_targets, trad_dates, trad_tickers, trad_hits, trad_signs, trad_short_hits = self._filter_tradable_equities(
            raw_preds, raw_targets, sample_dates, sample_tickers, hit_rates, sign_consistency, short_hit_rates
        )
        spy_fwd = (
            self.get_spy_forward_returns(milestones, intraday_anchor=True)
            if is_dual
            else self.get_spy_forward_returns(milestones)
        )

        # Compute comprehensive metrics for configured book (primary) and expanded Top-10 reference
        metrics_top5 = compute_quantile_metrics(
            y_pred=trad_preds,
            y_true=trad_targets,
            quantiles=quantiles,
            milestones=milestones,
            dates=trad_dates,
            backtest_top_k=max(1, eff_long_k if eff_long_k > 0 else eff_short_k),
        ) if compute_quantile_metrics is not None else {}

        curves_top5 = compute_portfolio_curve_and_risk(
            y_pred=trad_preds,
            y_true=trad_targets,
            dates=trad_dates,
            quantiles=quantiles,
            milestones=milestones,
            top_k=max(1, eff_long_k if eff_long_k > 0 else 5),
            spy_forward_returns=spy_fwd,
            risk_free_rate=eff_rf,
            ranking_mode=eff_ranking,
            hit_rates=trad_hits,
            sign_consistency=trad_signs,
            long_k=eff_long_k,
            short_k=eff_short_k,
            short_borrow_rate=eff_borrow,
            short_hit_rates=trad_short_hits,
        )

        metrics_top10 = compute_quantile_metrics(
            y_pred=trad_preds,
            y_true=trad_targets,
            quantiles=quantiles,
            milestones=milestones,
            dates=trad_dates,
            backtest_top_k=10,
        ) if compute_quantile_metrics is not None else {}

        curves_top10 = compute_portfolio_curve_and_risk(
            y_pred=trad_preds,
            y_true=trad_targets,
            dates=trad_dates,
            quantiles=quantiles,
            milestones=milestones,
            top_k=10,
            spy_forward_returns=spy_fwd,
            risk_free_rate=eff_rf,
            ranking_mode=eff_ranking,
            hit_rates=trad_hits,
            sign_consistency=trad_signs,
            long_k=10 if eff_long_k > 0 else 0,
            short_k=10 if eff_short_k > 0 else 0,
            short_borrow_rate=eff_borrow,
            short_hit_rates=trad_short_hits,
        )

        per_horizon = self._format_per_horizon(metrics_top5, curves_top5, curves_top10, milestones)
        primary_h = "2d" if 2 in milestones else f"{milestones[0]}d"
        primary_curve = curves_top5.get(primary_h, {})
        equity_curves = self._build_v2_equity_curves(primary_h, curves_top5, curves_top10)

        if compute_diagnostics:
            ticker_diag = compute_ticker_diagnostics(
                y_pred=trad_preds,
                y_true=trad_targets,
                dates=trad_dates,
                tickers=trad_tickers,
                quantiles=quantiles,
                milestones=milestones,
                meta_lookup=self._get_meta_lookup(),
                ranking_mode=eff_ranking,
                top_k=max(1, eff_long_k if eff_long_k > 0 else 5),
                long_k=eff_long_k,
                short_k=eff_short_k,
                short_borrow_rate=eff_borrow,
                hit_rates=trad_hits,
                sign_consistency=trad_signs,
                short_hit_rates=trad_short_hits,
            )
        else:
            ticker_diag = {"rows": [], "summary": {"per_horizon": {}}}

        if compare_long_short and eff_short_k > 0:
            lo_k = eff_long_k if eff_long_k > 0 else eff_short_k
            lo_curves = compute_portfolio_curve_and_risk(
                y_pred=trad_preds,
                y_true=trad_targets,
                dates=trad_dates,
                quantiles=quantiles,
                milestones=milestones,
                top_k=lo_k,
                spy_forward_returns=spy_fwd,
                risk_free_rate=eff_rf,
                ranking_mode=eff_ranking,
                hit_rates=trad_hits,
                sign_consistency=trad_signs,
                long_k=lo_k,
                short_k=0,
                short_borrow_rate=0.0,
            )
            lo_prim = lo_curves.get(primary_h, {})
            equity_curves["long_only_baseline"] = {
                "label": f"Long-Only (Top {lo_k})",
                "portfolio_nav": lo_prim.get("portfolio_nav", []),
                "dates": lo_prim.get("curve_dates") or lo_prim.get("dates", []),
                "actual_return": lo_prim.get("actual_return", 0.0),
                "alpha": lo_prim.get("alpha", 0.0),
                "alpha_annualized": lo_prim.get("alpha_annualized", 0.0),
                "beta": lo_prim.get("beta", 0.0),
                "sharpe": lo_prim.get("sharpe", 0.0),
                "max_drawdown": lo_prim.get("max_drawdown", 0.0),
            }
            for h_key in equity_curves["per_horizon"].keys():
                lo_h = lo_curves.get(h_key, {})
                equity_curves["per_horizon"][h_key]["top5"]["long_only_nav"] = lo_h.get("portfolio_nav", [])

        mode_comparison: Optional[Dict[str, Any]] = None
        if compare_single_vs_multipass:
            if eff_mode == "single":
                alt_passes = max(6, int(num_passes) if int(num_passes) > 1 else 6)
                alt_cf = eff_cf if eff_cf < 0.999 else 0.50
                alt_ranking = eff_ranking
                single_c5, single_c10 = curves_top5, curves_top10
                (
                    alt_p, alt_t, alt_d, alt_k, alt_hits, alt_signs, alt_short_hits, _, _, _
                ) = self._load_or_compute_cached_pass_arrays(
                    screener=screener,
                    resolved_id=resolved_id,
                    ckpt_mtime=ckpt_mtime,
                    is_dual=is_dual,
                    eval_dates=eval_dates,
                    window_start=window_start,
                    window_end=window_end,
                    milestones=milestones,
                    quantiles=quantiles,
                    queries_per_date=queries_per_date,
                    full_universe=full_universe,
                    num_passes=alt_passes,
                    cohort_fraction=alt_cf,
                    top_k=eff_top_k_hits,
                    force_recompute=force_recompute,
                    job_ctx=job_ctx,
                )
                ap, at, ad, _, ah, asg, ash = self._filter_tradable_equities(alt_p, alt_t, alt_d, alt_k, alt_hits, alt_signs, alt_short_hits)
                multi_c5 = compute_portfolio_curve_and_risk(
                    y_pred=ap, y_true=at, dates=ad, quantiles=quantiles, milestones=milestones,
                    top_k=max(1, eff_long_k if eff_long_k > 0 else 5), spy_forward_returns=spy_fwd, risk_free_rate=eff_rf,
                    ranking_mode=alt_ranking, hit_rates=ah, sign_consistency=asg,
                    long_k=eff_long_k, short_k=eff_short_k, short_borrow_rate=eff_borrow, short_hit_rates=ash,
                )
                multi_c10 = compute_portfolio_curve_and_risk(
                    y_pred=ap, y_true=at, dates=ad, quantiles=quantiles, milestones=milestones,
                    top_k=10, spy_forward_returns=spy_fwd, risk_free_rate=eff_rf,
                    ranking_mode=alt_ranking, hit_rates=ah, sign_consistency=asg,
                    long_k=10 if eff_long_k > 0 else 0, short_k=10 if eff_short_k > 0 else 0,
                    short_borrow_rate=eff_borrow, short_hit_rates=ash,
                )
                mp_meta = {"num_passes": alt_passes, "cohort_fraction": alt_cf, "ranking_mode": alt_ranking}
                ss_meta = {"num_passes": 1, "cohort_fraction": eff_cf, "ranking_mode": eff_ranking}
            else:
                ss_ranking = "q50" if eff_ranking in ("conviction", "consensus") else eff_ranking
                multi_c5, multi_c10 = curves_top5, curves_top10
                (
                    alt_p, alt_t, alt_d, alt_k, alt_hits, alt_signs, alt_short_hits, _, _, _
                ) = self._load_or_compute_cached_pass_arrays(
                    screener=screener,
                    resolved_id=resolved_id,
                    ckpt_mtime=ckpt_mtime,
                    is_dual=is_dual,
                    eval_dates=eval_dates,
                    window_start=window_start,
                    window_end=window_end,
                    milestones=milestones,
                    quantiles=quantiles,
                    queries_per_date=queries_per_date,
                    full_universe=full_universe,
                    num_passes=1,
                    cohort_fraction=1.0,
                    top_k=eff_top_k_hits,
                    force_recompute=force_recompute,
                    job_ctx=job_ctx,
                )
                ap, at, ad, _, ah, asg, ash = self._filter_tradable_equities(alt_p, alt_t, alt_d, alt_k, alt_hits, alt_signs, alt_short_hits)
                single_c5 = compute_portfolio_curve_and_risk(
                    y_pred=ap, y_true=at, dates=ad, quantiles=quantiles, milestones=milestones,
                    top_k=max(1, eff_long_k if eff_long_k > 0 else 5), spy_forward_returns=spy_fwd, risk_free_rate=eff_rf,
                    ranking_mode=ss_ranking, hit_rates=ah, sign_consistency=asg,
                    long_k=eff_long_k, short_k=eff_short_k, short_borrow_rate=eff_borrow, short_hit_rates=ash,
                )
                single_c10 = compute_portfolio_curve_and_risk(
                    y_pred=ap, y_true=at, dates=ad, quantiles=quantiles, milestones=milestones,
                    top_k=10, spy_forward_returns=spy_fwd, risk_free_rate=eff_rf,
                    ranking_mode=ss_ranking, hit_rates=ah, sign_consistency=asg,
                    long_k=10 if eff_long_k > 0 else 0, short_k=10 if eff_short_k > 0 else 0,
                    short_borrow_rate=eff_borrow, short_hit_rates=ash,
                )
                mp_meta = {"num_passes": eff_passes, "cohort_fraction": eff_cf, "ranking_mode": eff_ranking}
                ss_meta = {"num_passes": 1, "cohort_fraction": 1.0, "ranking_mode": ss_ranking}

            s_prim = single_c5.get(primary_h, {})
            m_prim = multi_c5.get(primary_h, {})
            equity_curves["single_screen_blend"] = {
                "label": "Single Screen (1-Pass)",
                "portfolio_nav": s_prim.get("portfolio_nav", []),
                "dates": s_prim.get("curve_dates") or s_prim.get("dates", []),
                "actual_return": s_prim.get("actual_return", 0.0),
                "alpha": s_prim.get("alpha", 0.0),
                "alpha_annualized": s_prim.get("alpha_annualized", 0.0),
                "beta": s_prim.get("beta", 0.0),
                "sharpe": s_prim.get("sharpe", 0.0),
                "max_drawdown": s_prim.get("max_drawdown", 0.0),
                **ss_meta,
            }
            equity_curves["multi_pass_blend"] = {
                "label": f"Multi-Pass ({mp_meta['num_passes']}x Consensus)",
                "portfolio_nav": m_prim.get("portfolio_nav", []),
                "dates": m_prim.get("curve_dates") or m_prim.get("dates", []),
                "actual_return": m_prim.get("actual_return", 0.0),
                "alpha": m_prim.get("alpha", 0.0),
                "alpha_annualized": m_prim.get("alpha_annualized", 0.0),
                "beta": m_prim.get("beta", 0.0),
                "sharpe": m_prim.get("sharpe", 0.0),
                "max_drawdown": m_prim.get("max_drawdown", 0.0),
                **mp_meta,
            }
            for h_key in equity_curves["per_horizon"].keys():
                s5_h, m5_h = single_c5.get(h_key, {}), multi_c5.get(h_key, {})
                s10_h, m10_h = single_c10.get(h_key, {}), multi_c10.get(h_key, {})
                equity_curves["per_horizon"][h_key]["top5"]["single_screen_nav"] = s5_h.get("portfolio_nav", [])
                equity_curves["per_horizon"][h_key]["top5"]["multi_pass_nav"] = m5_h.get("portfolio_nav", [])
                equity_curves["per_horizon"][h_key]["top10"]["single_screen_nav"] = s10_h.get("portfolio_nav", [])
                equity_curves["per_horizon"][h_key]["top10"]["multi_pass_nav"] = m10_h.get("portfolio_nav", [])

            mode_comparison = {
                "horizon": primary_h,
                "single_screen": equity_curves["single_screen_blend"],
                "multi_pass": equity_curves["multi_pass_blend"],
                "delta_return": round(float(m_prim.get("actual_return", 0.0)) - float(s_prim.get("actual_return", 0.0)), 6),
                "delta_alpha": round(float(m_prim.get("alpha", 0.0)) - float(s_prim.get("alpha", 0.0)), 6),
                "delta_alpha_annualized": round(float(m_prim.get("alpha_annualized", 0.0)) - float(s_prim.get("alpha_annualized", 0.0)), 6),
                "delta_sharpe": round(float(m_prim.get("sharpe", 0.0)) - float(s_prim.get("sharpe", 0.0)), 4),
                "delta_max_drawdown": round(float(m_prim.get("max_drawdown", 0.0)) - float(s_prim.get("max_drawdown", 0.0)), 6),
            }

        eval_result: Dict[str, Any] = {
            "run_id": resolved_id,
            "checkpoint_path": str(ckpt_path),
            "ckpt_mtime": ckpt_mtime,
            "is_dual": bool(is_dual),
            "window_start": window_start,
            "window_end": window_end,
            "trading_days": trading_days,
            "queries_per_date": queries_per_date,
            "full_universe": full_universe,
            "is_strictly_oos": is_strictly_oos,
            "loaded_from_cache": loaded_from_cache,
            "screen_mode": eff_mode,
            "num_passes": eff_passes,
            "cohort_fraction": eff_cf,
            "ranking_mode": eff_ranking,
            "risk_free_rate": eff_rf,
            "position_mode": position_mode,
            "long_k": eff_long_k,
            "short_k": eff_short_k,
            "hit_rate_top_k": eff_top_k_hits,
            "long_weight": round(long_w, 4),
            "short_weight": round(short_w, 4),
            "short_borrow_rate": eff_borrow,
            "eval_source": "rolling_backtest",
            "milestones": milestones,
            "quantiles": quantiles,
            "metrics_top5": metrics_top5,
            "metrics_top10": metrics_top10,
            "per_horizon": per_horizon,
            "primary_horizon": primary_h,
            "alpha": primary_curve.get("alpha", 0.0),
            "alpha_annualized": primary_curve.get("alpha_annualized", 0.0),
            "alpha_t_stat": primary_curve.get("alpha_t_stat", 0.0),
            "beta": primary_curve.get("beta", 0.0),
            "beta_active": primary_curve.get("beta_active", 0.0),
            "r_squared": primary_curve.get("r_squared", 0.0),
            "sharpe": primary_curve.get("sharpe", 0.0),
            "benchmark_sharpe": primary_curve.get("benchmark_sharpe", 0.0),
            "information_ratio": primary_curve.get("information_ratio", 0.0),
            "sortino": primary_curve.get("sortino", 0.0),
            "calmar": primary_curve.get("calmar", 0.0),
            "actual_return": primary_curve.get("actual_return", 0.0),
            "benchmark_return": primary_curve.get("benchmark_return", 0.0),
            "excess_return": primary_curve.get("excess_return", 0.0),
            "max_drawdown": primary_curve.get("max_drawdown", 0.0),
            "mode_comparison": mode_comparison,
            "equity_curves": equity_curves,
            "ticker_diagnostics_summary": ticker_diag["summary"],
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "_raw_preds": raw_preds,
            "_raw_targets": raw_targets,
            "_dates": sample_dates,
            "_tickers": sample_tickers,
            "_hit_rates": hit_rates,
            "_short_hit_rates": short_hit_rates,
            "_sign_consistency": sign_consistency,
            "_ticker_rows": ticker_diag["rows"],
        }

        if persist:
            self._persist_single_evaluation(db, eval_result, top_k)

        return eval_result

    # =====================================================================
    # Ensemble Preview & Evaluation
    # =====================================================================

    @staticmethod
    def _lookup_saved_ensemble_config(db: Any, run_id: str) -> Optional[Dict[str, Any]]:
        """Looks up a saved ensemble configuration by ID from the database if present."""
        if db is None or not run_id:
            return None
        clean_id = str(run_id).strip()
        if not clean_id:
            return None
        get_fn = getattr(db, "get_model_config", None)
        if callable(get_fn):
            try:
                cfg = get_fn(clean_id)
                if cfg and (cfg.get("kind") or "ensemble") == "ensemble":
                    return cfg
            except Exception:
                pass
        return None

    @staticmethod
    def _cfg_member_ids(cfg: Dict[str, Any]) -> List[str]:
        if cfg.get("members"):
            return [
                str(m["run_id"]).strip() if isinstance(m, dict) else str(m).strip()
                for m in cfg["members"]
                if (m.get("run_id") if isinstance(m, dict) else m)
            ]
        return [str(m).strip() for m in (cfg.get("member_run_ids") or []) if str(m).strip()]

    @staticmethod
    def _cfg_weights(cfg: Dict[str, Any]) -> Optional[List[float]]:
        if cfg.get("members") and all(isinstance(m, dict) and "weight" in m for m in cfg["members"]):
            return [float(m["weight"]) for m in cfg["members"]]
        return cfg.get("weights")

    @classmethod
    def _expand_member_run_ids(
        cls,
        db: Any,
        member_run_ids: List[str],
        manual_weights: Optional[Any] = None,
    ) -> Tuple[List[str], Optional[Any]]:
        """Expands any saved ensemble IDs in member_run_ids into constituent checkpoint run_ids."""
        if not member_run_ids:
            return [], manual_weights

        has_any_ens = any(cls._lookup_saved_ensemble_config(db, rid) is not None for rid in member_run_ids)
        if not has_any_ens:
            deduped: List[str] = []
            dedup_weights: Optional[List[float]] = [] if isinstance(manual_weights, (list, tuple)) else None
            for i, rid in enumerate(member_run_ids):
                clean = str(rid).strip()
                if clean and clean not in deduped:
                    deduped.append(clean)
                    if dedup_weights is not None:
                        w = float(manual_weights[i]) if i < len(manual_weights) else 1.0
                        dedup_weights.append(w)
            return deduped, (dedup_weights if dedup_weights is not None else manual_weights)

        expanded: List[str] = []
        weight_accum: Dict[str, float] = {}
        use_weights = manual_weights is not None

        def _visit(rid: str, parent_weight: float, seen: set[str]) -> None:
            clean = str(rid).strip()
            if not clean or clean in seen:
                return
            cfg = cls._lookup_saved_ensemble_config(db, clean)
            if cfg is not None:
                sub_ids = cls._cfg_member_ids(cfg)
                sub_w = cls._cfg_weights(cfg)
                if not sub_ids:
                    return
                norm_sub_w = (
                    [float(x) for x in sub_w]
                    if isinstance(sub_w, (list, tuple)) and len(sub_w) == len(sub_ids)
                    else [1.0 / len(sub_ids)] * len(sub_ids)
                )
                next_seen = seen | {clean}
                for s_id, s_w in zip(sub_ids, norm_sub_w):
                    _visit(s_id, parent_weight * s_w, next_seen)
            else:
                if clean not in expanded:
                    expanded.append(clean)
                if use_weights:
                    weight_accum[clean] = weight_accum.get(clean, 0.0) + parent_weight

        for idx, rid in enumerate(member_run_ids):
            top_w = 1.0
            if isinstance(manual_weights, dict):
                top_w = float(manual_weights.get(rid, 1.0))
            elif isinstance(manual_weights, (list, tuple)) and idx < len(manual_weights):
                top_w = float(manual_weights[idx])
            _visit(rid, top_w, set())

        return expanded, (weight_accum if use_weights else None)

    def _resolve_intraday_anchor_prices(
        self,
        common_dual_keys: List[Tuple[str, str]],
        prev_date_map: Dict[Tuple[str, str], str],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Resolves (C_{t-1}, P_{t,1h}, C_t) anchor prices for mixed 1d + dual_1d_1h alignment."""
        n = len(common_dual_keys)
        prior_closes = np.full(n, np.nan, dtype=np.float64)
        h1_closes = np.full(n, np.nan, dtype=np.float64)
        eod_closes = np.full(n, np.nan, dtype=np.float64)
        valid_mask = np.zeros(n, dtype=bool)
        if n == 0:
            return prior_closes, h1_closes, eod_closes, valid_mask

        loader = getattr(getattr(self, "market_data", None), "loader", None)
        if loader is None:
            return prior_closes, h1_closes, eod_closes, valid_mask

        unique_syms = sorted({sym for _, sym in common_dual_keys})
        daily_close_by_sym: Dict[str, Dict[str, float]] = {}
        h1_first_close_by_sym: Dict[str, Dict[str, float]] = {}

        def _extract_close_series(df: Any) -> Optional[pd.Series]:
            if df is None or not hasattr(df, "columns") or len(df) == 0:
                return None
            if "Close" in df.columns:
                return pd.to_numeric(df["Close"], errors="coerce")
            for c in df.columns:
                if str(c).lower() == "close":
                    return pd.to_numeric(df[c], errors="coerce")
            return None

        for sym in unique_syms:
            d_map: Dict[str, float] = {}
            h_map: Dict[str, float] = {}
            try:
                df_1d = loader.load(sym, interval="1d", auto_fetch=False)
                s_1d = _extract_close_series(df_1d)
                if s_1d is not None:
                    for ts, val in zip(df_1d.index, s_1d.values):
                        if np.isfinite(val) and float(val) > 0.0:
                            d_map[str(ts)[:10]] = float(val)
            except Exception:
                pass

            try:
                df_1h = loader.load(sym, interval="1h", auto_fetch=False)
                s_1h = _extract_close_series(df_1h)
                if s_1h is not None:
                    idx_utc = pd.to_datetime(df_1h.index, utc=True)
                    best_ts_for_day: Dict[str, pd.Timestamp] = {}
                    for ts, val in zip(idx_utc, s_1h.values):
                        if pd.isna(ts) or not np.isfinite(val) or float(val) <= 0.0:
                            continue
                        d_str = ts.strftime("%Y-%m-%d")
                        prev_ts = best_ts_for_day.get(d_str)
                        if prev_ts is None or ts < prev_ts:
                            best_ts_for_day[d_str] = ts
                            h_map[d_str] = float(val)
            except Exception:
                pass

            daily_close_by_sym[sym] = d_map
            h1_first_close_by_sym[sym] = h_map

        for i, (d_str, sym) in enumerate(common_dual_keys):
            d_map = daily_close_by_sym.get(sym, {})
            h_map = h1_first_close_by_sym.get(sym, {})
            t_prev = prev_date_map.get((d_str, sym))
            c_prev = d_map.get(t_prev, np.nan) if t_prev is not None else np.nan
            c_h1 = h_map.get(d_str, np.nan)
            c_eod = d_map.get(d_str, np.nan)
            prior_closes[i] = c_prev
            h1_closes[i] = c_h1
            eod_closes[i] = c_eod
            valid_mask[i] = bool(
                np.isfinite(c_prev) and c_prev > 0.0 and np.isfinite(c_h1) and c_h1 > 0.0
            )

        return prior_closes, h1_closes, eod_closes, valid_mask

    def preview_or_evaluate_ensemble(
        self,
        db: Any,
        member_run_ids: List[str],
        optimizer_mode: str = "composite_ic_calib",
        manual_weights: Optional[List[float]] = None,
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        save_config: Optional[Dict[str, Any]] = None,
        force_recompute: bool = False,
        job_ctx: Optional[Any] = None,
        precomputed_evals: Optional[Dict[str, Dict[str, Any]]] = None,
        screen_mode: str = "single",
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        ranking_mode: str = "q50",
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        compare_single_vs_multipass: bool = False,
        _is_comparison_subrun: bool = False,
        long_k: Optional[int] = None,
        short_k: int = 0,
        short_borrow_rate: float = DEFAULT_SHORT_BORROW_RATE,
        compare_long_short: bool = False,
        compute_diagnostics: bool = True,
    ) -> Dict[str, Any]:
        """Loads cached 63d predictions for members, aligns samples, optimizes weights, and evaluates."""
        eff_mode, eff_passes, eff_cf, eff_ranking, eff_rf = self._normalize_backtest_mode(
            screen_mode=screen_mode,
            num_passes=num_passes,
            cohort_fraction=cohort_fraction,
            ranking_mode=ranking_mode,
            risk_free_rate=risk_free_rate,
        )
        eff_long_k, eff_short_k, position_mode, long_w, short_w, eff_borrow = normalize_book_sizing(
            long_k=long_k,
            short_k=short_k,
            top_k=top_k,
            short_borrow_rate=short_borrow_rate,
        )
        eff_top_k_hits = max(eff_long_k, eff_short_k, int(top_k or 5))

        orig_member_ids = list(member_run_ids)
        orig_manual_weights = manual_weights
        member_run_ids, manual_weights = self._expand_member_run_ids(
            db=db, member_run_ids=member_run_ids, manual_weights=manual_weights
        )
        M = len(member_run_ids)
        if M == 0:
            raise ValueError("member_run_ids cannot be empty.")

        member_evals: List[Dict[str, Any]] = []
        for i, r_id in enumerate(member_run_ids):
            if job_ctx and hasattr(job_ctx, "update"):
                pct = (i / M) * 0.40
                job_ctx.update(progress=pct, message=f"Evaluating constituent {i+1}/{M} ({r_id})...")
            cached_ev = precomputed_evals.get(r_id) if precomputed_evals is not None else None
            if (
                cached_ev is not None
                and int(cached_ev.get("num_passes", 1)) == eff_passes
                and abs(float(cached_ev.get("cohort_fraction", 1.0)) - eff_cf) < 1e-3
                and (
                    eff_passes <= 1
                    or cached_ev.get("hit_rate_top_k") is None
                    or int(cached_ev.get("hit_rate_top_k")) == eff_top_k_hits
                )
            ):
                ev = cached_ev
            else:
                ev = self.evaluate_single_model(
                    db=db,
                    run_id=r_id,
                    trading_days=trading_days,
                    queries_per_date=queries_per_date,
                    full_universe=full_universe,
                    top_k=top_k,
                    force_recompute=force_recompute,
                    job_ctx=job_ctx,
                    screen_mode=eff_mode,
                    num_passes=eff_passes,
                    cohort_fraction=eff_cf,
                    ranking_mode=eff_ranking,
                    risk_free_rate=eff_rf,
                    compare_single_vs_multipass=False,
                    persist=not _is_comparison_subrun,
                    long_k=eff_long_k,
                    short_k=eff_short_k,
                    short_borrow_rate=eff_borrow,
                    compare_long_short=False,
                    compute_diagnostics=bool(compute_diagnostics and not _is_comparison_subrun),
                )
            member_evals.append(ev)

        # Extract predictions, targets, dates, milestones
        p_raw_list = [ev["_raw_preds"] for ev in member_evals]
        t_raw_list = [ev["_raw_targets"] for ev in member_evals]
        hit_raw_list = [ev.get("_hit_rates") for ev in member_evals]
        short_hit_raw_list = [ev.get("_short_hit_rates") for ev in member_evals]
        sign_raw_list = [ev.get("_sign_consistency") for ev in member_evals]
        member_ms = [ev["milestones"] for ev in member_evals]
        member_quantiles = [[float(q) for q in ev["quantiles"]] for ev in member_evals]
        quantiles = resolve_common_quantile_grid(member_quantiles)

        # Target milestones: superset of all member milestones
        all_ms = set()
        for ms in member_ms:
            all_ms.update(ms)
        target_milestones = sorted(all_ms)

        # Align on common (date, ticker) pairs across members
        member_is_dual = [
            bool(ev.get("is_dual", 0 in (ev.get("milestones") or [])))
            for ev in member_evals
        ]
        is_mixed_dual = any(member_is_dual) and not all(member_is_dual)
        effective_member_ms: List[List[int]] = [list(ms) for ms in member_ms]

        key_maps: List[Dict[Tuple[str, str], int]] = []
        for ev in member_evals:
            d_arr = ev["_dates"]
            k_arr = ev.get("_tickers")
            if k_arr is None or len(k_arr) != len(d_arr) or (len(k_arr) and str(k_arr[0]) == ""):
                counters: Dict[str, int] = {}
                k_arr = []
                for d in d_arr:
                    d = str(d)[:10]
                    counters[d] = counters.get(d, -1) + 1
                    k_arr.append(f"slot{counters[d]}")
            key_maps.append({(str(d)[:10], str(k)): i for i, (d, k) in enumerate(zip(d_arr, k_arr))})

        if is_mixed_dual:
            dual_indices = [i for i in range(M) if member_is_dual[i]]
            daily_indices = [i for i in range(M) if not member_is_dual[i]]

            dual_common_keys = set(key_maps[dual_indices[0]].keys())
            for i in dual_indices[1:]:
                dual_common_keys &= set(key_maps[i].keys())
            dual_common_sorted = sorted(dual_common_keys)
            if not dual_common_sorted:
                raise RuntimeError("No overlapping (date, ticker) samples found across dual ensemble members.")

            filtered_dual = [
                (ds, sym)
                for (ds, sym) in dual_common_sorted
                if sym.startswith("slot")
                or sym.startswith("id")
                or not self._is_context_only_symbol(sym)
            ]
            if filtered_dual:
                dual_common_sorted = filtered_dual

            # Build per-ticker sorted date lists common to all 1d members (strictly preceding t_prev < t)
            daily_ticker_date_sets: List[Dict[str, set[str]]] = []
            for i in daily_indices:
                t_map: Dict[str, set[str]] = {}
                for d_str, sym in key_maps[i].keys():
                    t_map.setdefault(sym, set()).add(d_str)
                daily_ticker_date_sets.append(t_map)

            common_1d_dates_by_sym: Dict[str, List[str]] = {}
            all_1d_syms = set(daily_ticker_date_sets[0].keys())
            for t_map in daily_ticker_date_sets[1:]:
                all_1d_syms &= set(t_map.keys())
            for sym in all_1d_syms:
                d_inter = set(daily_ticker_date_sets[0][sym])
                for t_map in daily_ticker_date_sets[1:]:
                    d_inter &= t_map[sym]
                if d_inter:
                    common_1d_dates_by_sym[sym] = sorted(d_inter)

            matched_dual_keys: List[Tuple[str, str]] = []
            prev_date_map: Dict[Tuple[str, str], str] = {}
            for t_str, sym in dual_common_sorted:
                d_list = common_1d_dates_by_sym.get(sym)
                if not d_list:
                    continue
                pos = bisect.bisect_left(d_list, t_str) - 1
                if pos < 0:
                    continue
                t_prev = d_list[pos]
                try:
                    gap_days = (
                        datetime.strptime(t_str, "%Y-%m-%d")
                        - datetime.strptime(t_prev, "%Y-%m-%d")
                    ).days
                except ValueError:
                    continue
                if gap_days <= 0 or gap_days > 10:
                    continue
                matched_dual_keys.append((t_str, sym))
                prev_date_map[(t_str, sym)] = t_prev

            if not matched_dual_keys:
                raise RuntimeError(
                    "No zero-lookahead overlapping (date, ticker) samples found across mixed 1d + dual ensemble members."
                )

            prior_c, h1_c, eod_c, anchor_ok = self._resolve_intraday_anchor_prices(
                matched_dual_keys, prev_date_map
            )
            if not anchor_ok.any():
                raise RuntimeError(
                    "Unable to resolve intraday anchor prices (C_{t-1}, P_{t,1h}) for mixed 1d + dual ensemble."
                )

            common_sorted = [k for k, ok in zip(matched_dual_keys, anchor_ok) if ok]
            prior_c = prior_c[anchor_ok]
            h1_c = h1_c[anchor_ok]
            eod_c = eod_c[anchor_ok]

            idx_per_member = [
                np.array(
                    [
                        key_maps[i][k] if member_is_dual[i] else key_maps[i][(prev_date_map[k], k[1])]
                        for k in common_sorted
                    ],
                    dtype=np.int64,
                )
                for i in range(M)
            ]
            aligned_p = [p_raw_list[i][idx_per_member[i]] for i in range(M)]
            aligned_hits = [
                hit_raw_list[i][idx_per_member[i]] if hit_raw_list[i] is not None else None
                for i in range(M)
            ]
            aligned_short_hits = [
                short_hit_raw_list[i][idx_per_member[i]] if short_hit_raw_list[i] is not None else None
                for i in range(M)
            ]
            aligned_signs = [
                sign_raw_list[i][idx_per_member[i]] if sign_raw_list[i] is not None else None
                for i in range(M)
            ]
            aligned_dates = np.array([k[0] for k in common_sorted], dtype=object)
            aligned_tickers = np.array([k[1] for k in common_sorted], dtype=object)

            # Re-base 1d predictions from C_{t-1} to dual intraday anchor P_{t,1h}
            for i in daily_indices:
                orig_ms = [int(m) for m in member_ms[i]]
                max_orig = max(orig_ms)
                rebased_ms = [int(m) for m in target_milestones if int(m) <= max_orig]
                aligned_p[i] = realign_daily_batch_to_intraday(
                    daily_preds_batch=aligned_p[i],
                    daily_milestones=orig_ms,
                    prior_closes=prior_c,
                    live_closes=h1_c,
                    target_eod_milestones=rebased_ms,
                )
                effective_member_ms[i] = rebased_ms

            # Targets on the superset milestone grid: always prefer dual members first (order-invariant)
            aligned_targets = np.full((len(common_sorted), len(target_milestones)), np.nan, dtype=np.float32)
            log_eod_over_h1 = np.where(
                np.isfinite(eod_c) & (eod_c > 0.0),
                np.log(eod_c / h1_c),
                np.nan,
            )
            dual_m0_target: Optional[np.ndarray] = None
            for i in dual_indices:
                if 0 in member_ms[i]:
                    dual_m0_target = t_raw_list[i][idx_per_member[i], member_ms[i].index(0)].astype(np.float64)
                    break
            if dual_m0_target is not None:
                log_eod_over_h1 = np.where(np.isfinite(log_eod_over_h1), log_eod_over_h1, dual_m0_target)

            for j, m in enumerate(target_milestones):
                filled = False
                for i in dual_indices:
                    if m in member_ms[i]:
                        aligned_targets[:, j] = t_raw_list[i][idx_per_member[i], member_ms[i].index(m)]
                        filled = True
                        break
                if not filled:
                    # 1d-only milestone: re-anchor realized target at (t, k) via log(C_{t+m}/C_t) + log(C_t/P_{t,1h})
                    for i in daily_indices:
                        if m in member_ms[i]:
                            m_col = member_ms[i].index(m)
                            y_1d_t = np.full(len(common_sorted), np.nan, dtype=np.float64)
                            for row_idx, key_tk in enumerate(common_sorted):
                                pos_tk = key_maps[i].get(key_tk)
                                if pos_tk is not None:
                                    y_1d_t[row_idx] = float(t_raw_list[i][pos_tk, m_col])
                            aligned_targets[:, j] = (y_1d_t + log_eod_over_h1).astype(np.float32)
                            break
        else:
            common_keys = set(key_maps[0].keys())
            for km in key_maps[1:]:
                common_keys &= set(km.keys())
            common_sorted = sorted(common_keys)
            if not common_sorted:
                raise RuntimeError("No overlapping (date, ticker) samples found across ensemble members.")

            # Filter out macro context-only / index tickers from common_sorted
            filtered_common = [
                (ds, sym)
                for (ds, sym) in common_sorted
                if sym.startswith("slot")
                or sym.startswith("id")
                or not self._is_context_only_symbol(sym)
            ]
            if filtered_common:
                common_sorted = filtered_common

            idx_per_member = [np.array([km[k] for k in common_sorted], dtype=np.int64) for km in key_maps]
            aligned_p = [p_raw_list[i][idx_per_member[i]] for i in range(M)]
            aligned_hits = [
                hit_raw_list[i][idx_per_member[i]] if hit_raw_list[i] is not None else None
                for i in range(M)
            ]
            aligned_short_hits = [
                short_hit_raw_list[i][idx_per_member[i]] if short_hit_raw_list[i] is not None else None
                for i in range(M)
            ]
            aligned_signs = [
                sign_raw_list[i][idx_per_member[i]] if sign_raw_list[i] is not None else None
                for i in range(M)
            ]
            aligned_dates = np.array([k[0] for k in common_sorted], dtype=object)
            aligned_tickers = np.array([k[1] for k in common_sorted], dtype=object)

            # Targets on the superset milestone grid
            aligned_targets = np.full((len(common_sorted), len(target_milestones)), np.nan, dtype=np.float32)
            for j, m in enumerate(target_milestones):
                for i in range(M):
                    if m in member_ms[i]:
                        aligned_targets[:, j] = t_raw_list[i][idx_per_member[i], member_ms[i].index(m)]
                        break
        valid_rows = ~np.isnan(aligned_targets).any(axis=1)
        if not valid_rows.all():
            aligned_p = [p[valid_rows] for p in aligned_p]
            aligned_hits = [h[valid_rows] if h is not None else None for h in aligned_hits]
            aligned_short_hits = [h[valid_rows] if h is not None else None for h in aligned_short_hits]
            aligned_signs = [s[valid_rows] if s is not None else None for s in aligned_signs]
            aligned_targets = aligned_targets[valid_rows]
            aligned_dates = aligned_dates[valid_rows]
            aligned_tickers = aligned_tickers[valid_rows]
        if len(aligned_dates) == 0:
            raise RuntimeError("No realized targets available across ensemble members' common samples.")

        aligned_unique_dates = sorted({str(d)[:10] for d in aligned_dates})
        effective_window_start = aligned_unique_dates[0]
        effective_window_end = aligned_unique_dates[-1]
        effective_trading_days = len(aligned_unique_dates)

        # Run Purged Walk-Forward Optimizer
        if job_ctx and hasattr(job_ctx, "update"):
            job_ctx.update(progress=0.60, message="Optimizing ensemble weights with Purged CV...")

        norm_manual_weights: Optional[List[float]] = None
        if manual_weights is not None:
            if isinstance(manual_weights, dict):
                norm_manual_weights = [
                    float(manual_weights.get(ev["run_id"], manual_weights.get(member_run_ids[i], 1.0)))
                    for i, ev in enumerate(member_evals)
                ]
            elif isinstance(manual_weights, (list, tuple)):
                norm_manual_weights = [float(x) for x in manual_weights]

        opt_result = optimize_ensemble_weights(
            member_preds=aligned_p,
            targets=aligned_targets,
            dates=aligned_dates,
            quantiles=quantiles,
            milestones=target_milestones,
            mode=optimizer_mode,
            manual_weights=norm_manual_weights,
            top_k=max(1, eff_long_k if eff_long_k > 0 else 5),
            member_milestones=effective_member_ms,
            member_quantiles=member_quantiles,
            long_k=eff_long_k,
            short_k=eff_short_k,
            short_borrow_rate=eff_borrow,
        )

        weights = opt_result["weights"]
        equal_weights = opt_result["equal_weights"]

        # Evaluate headline metrics/curves on strictly out-of-fold blended predictions
        blended_eval = opt_result.get("oof_blended")
        if blended_eval is None:
            blended_eval, _ = blend_aligned_quantiles(
                member_preds=aligned_p,
                weights=weights,
                member_milestones=effective_member_ms,
                target_milestones=target_milestones,
                member_quantiles=member_quantiles,
                target_quantiles=quantiles,
            )

        # Blend with equal weights
        blended_eq, _ = blend_aligned_quantiles(
            member_preds=aligned_p,
            weights=equal_weights,
            member_milestones=effective_member_ms,
            target_milestones=target_milestones,
            member_quantiles=member_quantiles,
            target_quantiles=quantiles,
        )

        def _blend_consensus_matrix(
            mats: List[Optional[np.ndarray]], w_spec: Union[List[float], np.ndarray]
        ) -> Optional[np.ndarray]:
            if not any(m_arr is not None for m_arr in mats):
                return None
            N_s = len(aligned_dates)
            H_t = len(target_milestones)
            w_arr = np.asarray(w_spec, dtype=np.float64)
            if w_arr.ndim == 1:
                w_2d = np.broadcast_to(w_arr.reshape(1, M), (N_s, M))
            else:
                w_2d = w_arr
            out_m = np.zeros((N_s, H_t), dtype=np.float64)
            w_sum = np.zeros((N_s, H_t), dtype=np.float64)
            for m_i in range(M):
                arr = mats[m_i]
                if arr is None:
                    continue
                w_col = w_2d[:, m_i]
                for h_j, m_val in enumerate(target_milestones):
                    src_m = (int(m_val) + 1) if (is_mixed_dual and not member_is_dual[m_i]) else int(m_val)
                    if src_m in member_ms[m_i]:
                        src_col = member_ms[m_i].index(src_m)
                        out_m[:, h_j] += w_col * arr[:, src_col].astype(np.float64)
                        w_sum[:, h_j] += w_col
            mask = w_sum > 1e-12
            out_m[mask] /= w_sum[mask]
            return out_m.astype(np.float32)

        eval_w_spec = opt_result.get("oof_row_weights")
        if eval_w_spec is None:
            eval_w_spec = weights

        blended_hits_eval = _blend_consensus_matrix(aligned_hits, eval_w_spec)
        blended_short_hits_eval = _blend_consensus_matrix(aligned_short_hits, eval_w_spec)
        blended_signs_eval = _blend_consensus_matrix(aligned_signs, eval_w_spec)
        blended_hits_eq = _blend_consensus_matrix(aligned_hits, equal_weights)
        blended_short_hits_eq = _blend_consensus_matrix(aligned_short_hits, equal_weights)
        blended_signs_eq = _blend_consensus_matrix(aligned_signs, equal_weights)

        any_dual = any(member_is_dual)
        spy_fwd = (
            self.get_spy_forward_returns(target_milestones, intraday_anchor=True)
            if any_dual
            else self.get_spy_forward_returns(target_milestones)
        )

        # Evaluate ensemble metrics
        ens_metrics_top5 = compute_quantile_metrics(
            y_pred=blended_eval,
            y_true=aligned_targets,
            quantiles=quantiles,
            milestones=target_milestones,
            dates=aligned_dates,
            backtest_top_k=max(1, eff_long_k if eff_long_k > 0 else eff_short_k),
        ) if compute_quantile_metrics is not None else {}

        ens_curves_top5 = compute_portfolio_curve_and_risk(
            y_pred=blended_eval,
            y_true=aligned_targets,
            dates=aligned_dates,
            quantiles=quantiles,
            milestones=target_milestones,
            top_k=max(1, eff_long_k if eff_long_k > 0 else 5),
            spy_forward_returns=spy_fwd,
            risk_free_rate=eff_rf,
            ranking_mode=eff_ranking,
            hit_rates=blended_hits_eval,
            sign_consistency=blended_signs_eval,
            long_k=eff_long_k,
            short_k=eff_short_k,
            short_borrow_rate=eff_borrow,
            short_hit_rates=blended_short_hits_eval,
        )

        ens_metrics_top10 = compute_quantile_metrics(
            y_pred=blended_eval,
            y_true=aligned_targets,
            quantiles=quantiles,
            milestones=target_milestones,
            dates=aligned_dates,
            backtest_top_k=10,
        ) if compute_quantile_metrics is not None else {}

        ens_curves_top10 = compute_portfolio_curve_and_risk(
            y_pred=blended_eval,
            y_true=aligned_targets,
            dates=aligned_dates,
            quantiles=quantiles,
            milestones=target_milestones,
            top_k=10,
            spy_forward_returns=spy_fwd,
            risk_free_rate=eff_rf,
            ranking_mode=eff_ranking,
            hit_rates=blended_hits_eval,
            sign_consistency=blended_signs_eval,
            long_k=10 if eff_long_k > 0 else 0,
            short_k=10 if eff_short_k > 0 else 0,
            short_borrow_rate=eff_borrow,
            short_hit_rates=blended_short_hits_eval,
        )

        eq_metrics_top5 = compute_quantile_metrics(
            y_pred=blended_eq,
            y_true=aligned_targets,
            quantiles=quantiles,
            milestones=target_milestones,
            dates=aligned_dates,
            backtest_top_k=max(1, eff_long_k if eff_long_k > 0 else eff_short_k),
        ) if compute_quantile_metrics is not None else {}

        eq_curves_top5 = compute_portfolio_curve_and_risk(
            y_pred=blended_eq,
            y_true=aligned_targets,
            dates=aligned_dates,
            quantiles=quantiles,
            milestones=target_milestones,
            top_k=max(1, eff_long_k if eff_long_k > 0 else 5),
            spy_forward_returns=spy_fwd,
            risk_free_rate=eff_rf,
            ranking_mode=eff_ranking,
            hit_rates=blended_hits_eq,
            sign_consistency=blended_signs_eq,
            long_k=eff_long_k,
            short_k=eff_short_k,
            short_borrow_rate=eff_borrow,
            short_hit_rates=blended_short_hits_eq,
        )

        ens_per_horizon = self._format_per_horizon(ens_metrics_top5, ens_curves_top5, ens_curves_top10, target_milestones)

        # Score every constituent on the SAME aligned samples (apples-to-apples lifts & curves)
        t_index = {m: j for j, m in enumerate(target_milestones)}
        common_ms = [m for m in target_milestones if all(m in ms for ms in effective_member_ms)] or list(target_milestones)
        primary_h = "2d" if 2 in common_ms else f"{common_ms[0]}d"
        constituents: List[Dict[str, Any]] = []
        member_curves: Dict[str, Any] = {}
        member_common_ic: List[float] = []
        member_primary_alpha: List[float] = []
        member_primary_capm_alpha: List[float] = []

        def _remap_member_consensus(
            arr: Optional[np.ndarray], orig_ms: List[int], eff_ms: List[int], shift_1d: bool
        ) -> Optional[np.ndarray]:
            if arr is None:
                return None
            if not shift_1d and orig_ms == eff_ms:
                return arr
            out = np.zeros((arr.shape[0], len(eff_ms)), dtype=arr.dtype)
            for h_j, m_val in enumerate(eff_ms):
                src_m = (int(m_val) + 1) if shift_1d else int(m_val)
                if src_m in orig_ms:
                    out[:, h_j] = arr[:, orig_ms.index(src_m)]
            return out

        eff_backtest_k = max(1, eff_long_k if eff_long_k > 0 else eff_short_k)
        for i, ev in enumerate(member_evals):
            eff_ms_i = effective_member_ms[i]
            shift_1d_i = is_mixed_dual and not member_is_dual[i]
            cols = [t_index[m] for m in eff_ms_i]
            m_targets = aligned_targets[:, cols]
            m_met = compute_quantile_metrics(
                y_pred=aligned_p[i], y_true=m_targets, quantiles=member_quantiles[i],
                milestones=eff_ms_i, dates=aligned_dates, backtest_top_k=eff_backtest_k,
            ) if compute_quantile_metrics is not None else {}
            m_curves = compute_portfolio_curve_and_risk(
                y_pred=aligned_p[i], y_true=m_targets, dates=aligned_dates,
                quantiles=member_quantiles[i], milestones=eff_ms_i, top_k=max(1, eff_long_k if eff_long_k > 0 else 5),
                spy_forward_returns=spy_fwd, risk_free_rate=eff_rf,
                ranking_mode=eff_ranking,
                hit_rates=_remap_member_consensus(aligned_hits[i], member_ms[i], eff_ms_i, shift_1d_i),
                sign_consistency=_remap_member_consensus(aligned_signs[i], member_ms[i], eff_ms_i, shift_1d_i),
                long_k=eff_long_k, short_k=eff_short_k, short_borrow_rate=eff_borrow,
                short_hit_rates=_remap_member_consensus(aligned_short_hits[i], member_ms[i], eff_ms_i, shift_1d_i),
            )
            ic_vals = [m_met.get(f"ic_h{eff_ms_i.index(m) + 1}", 0.0) for m in common_ms if m in eff_ms_i]
            ic_common = float(np.mean(ic_vals)) if ic_vals else float(m_met.get("ic_median", 0.0))
            mh = primary_h if primary_h in m_curves else (f"{eff_ms_i[0]}d" if eff_ms_i else primary_h)
            m_prim = m_curves.get(mh, {})
            alpha_primary = float(m_prim.get("excess_return", 0.0))
            capm_alpha_primary = float(m_prim.get("alpha", 0.0))
            member_common_ic.append(ic_common)
            member_primary_alpha.append(alpha_primary)
            member_primary_capm_alpha.append(capm_alpha_primary)
            res_tag = "dual_1d_1h" if member_is_dual[i] else "1d"
            constituents.append({
                "run_id": ev["run_id"],
                "weight": weights[i],
                "equal_weight": equal_weights[i],
                "resolution": res_tag,
                "milestones": member_ms[i],
                "ic": float(m_met.get("ic_median", 0.0)),
                "ic_median": float(m_met.get("ic_median", 0.0)),
                "ic_common_horizons": ic_common,
                "actual_return": float(m_prim.get("actual_return", 0.0)),
                "benchmark_return": float(m_prim.get("benchmark_return", 0.0)),
                "excess_return": alpha_primary,
                "excess_return_primary": alpha_primary,
                "alpha": capm_alpha_primary,
                "alpha_annualized": float(m_prim.get("alpha_annualized", 0.0)),
                "beta": float(m_prim.get("beta", 0.0)),
                "sharpe": float(m_prim.get("sharpe", 0.0)),
                "sharpe_primary": float(m_prim.get("sharpe", 0.0)),
                "information_ratio": float(m_prim.get("information_ratio", 0.0)),
                "sortino": float(m_prim.get("sortino", 0.0)),
                "max_drawdown": float(m_prim.get("max_drawdown", 0.0)),
                "own_window_ic_median": float(ev["metrics_top5"].get("ic_median", 0.0)),
            })
            m_curve_obj = m_curves.get(mh, {})
            member_curves[ev["run_id"]] = {
                "name": ev["run_id"],
                "nav": m_curve_obj.get("portfolio_nav", []),
                "portfolio_nav": m_curve_obj.get("portfolio_nav", []),
                "dates": m_curve_obj.get("curve_dates") or m_curve_obj.get("dates", []),
                "horizon": mh,
                "weight": weights[i],
                "actual_return": m_curve_obj.get("actual_return", 0.0),
                "alpha": m_curve_obj.get("alpha", 0.0),
                "alpha_annualized": m_curve_obj.get("alpha_annualized", 0.0),
                "beta": m_curve_obj.get("beta", 0.0),
                "sharpe": m_curve_obj.get("sharpe", 0.0),
            }

        ens_ic_common = float(np.mean([ens_metrics_top5.get(f"ic_h{t_index[m] + 1}", 0.0) for m in common_ms]))
        ic_lift_vs_best_single = round(ens_ic_common - max(member_common_ic), 5)
        ens_alpha = float(ens_curves_top5.get(primary_h, {}).get("excess_return", 0.0))
        alpha_lift_vs_best_single = round(ens_alpha - max(member_primary_alpha), 5)
        ens_capm_alpha = float(ens_curves_top5.get(primary_h, {}).get("alpha", 0.0))
        capm_alpha_lift_vs_best_single = round(ens_capm_alpha - max(member_primary_capm_alpha), 5)

        primary_ens_curve = ens_curves_top5.get(primary_h, {})
        primary_eq_curve = eq_curves_top5.get(primary_h, {})
        curve_dates = primary_ens_curve.get("curve_dates") or primary_ens_curve.get("dates", [])

        equity_curves = self._build_v2_equity_curves(primary_h, ens_curves_top5, ens_curves_top10)
        equity_curves.update({
            "ensemble_nav": primary_ens_curve.get("portfolio_nav", []),
            "equal_nav": primary_eq_curve.get("portfolio_nav", []),
            "ensemble_blend": {
                "portfolio_nav": primary_ens_curve.get("portfolio_nav", []),
                "benchmark_nav": primary_ens_curve.get("benchmark_nav", []),
                "spy_nav": primary_ens_curve.get("spy_nav", []),
                "universe_nav": primary_ens_curve.get("universe_nav", []),
                "drawdown_curve": primary_ens_curve.get("drawdown_curve", []),
                "dates": curve_dates,
                "actual_return": primary_ens_curve.get("actual_return", 0.0),
                "benchmark_return": primary_ens_curve.get("benchmark_return", 0.0),
                "excess_return": primary_ens_curve.get("excess_return", 0.0),
                "alpha": primary_ens_curve.get("alpha", 0.0),
                "alpha_annualized": primary_ens_curve.get("alpha_annualized", 0.0),
                "beta": primary_ens_curve.get("beta", 0.0),
                "sharpe": primary_ens_curve.get("sharpe", 0.0),
                "information_ratio": primary_ens_curve.get("information_ratio", 0.0),
                "max_drawdown": primary_ens_curve.get("max_drawdown", 0.0),
            },
            "equal_weight": {
                "portfolio_nav": primary_eq_curve.get("portfolio_nav", []),
                "dates": primary_eq_curve.get("curve_dates") or primary_eq_curve.get("dates", curve_dates),
                "actual_return": primary_eq_curve.get("actual_return", 0.0),
                "benchmark_return": primary_eq_curve.get("benchmark_return", 0.0),
                "excess_return": primary_eq_curve.get("excess_return", 0.0),
                "alpha": primary_eq_curve.get("alpha", 0.0),
                "alpha_annualized": primary_eq_curve.get("alpha_annualized", 0.0),
                "beta": primary_eq_curve.get("beta", 0.0),
                "sharpe": primary_eq_curve.get("sharpe", 0.0),
                "information_ratio": primary_eq_curve.get("information_ratio", 0.0),
                "max_drawdown": primary_eq_curve.get("max_drawdown", 0.0),
            },
            "members": member_curves,
            "constituents": member_curves,
        })
        for h_key in equity_curves["per_horizon"].keys():
            eq_h = eq_curves_top5.get(h_key, {})
            equity_curves["per_horizon"][h_key]["top5"]["equal_nav"] = eq_h.get("portfolio_nav", [])

        if compare_long_short and eff_short_k > 0 and not _is_comparison_subrun:
            lo_k = eff_long_k if eff_long_k > 0 else eff_short_k
            lo_ens_curves = compute_portfolio_curve_and_risk(
                y_pred=blended_eval,
                y_true=aligned_targets,
                dates=aligned_dates,
                quantiles=quantiles,
                milestones=target_milestones,
                top_k=lo_k,
                spy_forward_returns=spy_fwd,
                risk_free_rate=eff_rf,
                ranking_mode=eff_ranking,
                hit_rates=blended_hits_eval,
                sign_consistency=blended_signs_eval,
                long_k=lo_k,
                short_k=0,
                short_borrow_rate=0.0,
            )
            lo_prim = lo_ens_curves.get(primary_h, {})
            equity_curves["long_only_baseline"] = {
                "label": f"Long-Only (Top {lo_k})",
                "portfolio_nav": lo_prim.get("portfolio_nav", []),
                "dates": lo_prim.get("curve_dates") or lo_prim.get("dates", curve_dates),
                "actual_return": lo_prim.get("actual_return", 0.0),
                "alpha": lo_prim.get("alpha", 0.0),
                "alpha_annualized": lo_prim.get("alpha_annualized", 0.0),
                "beta": lo_prim.get("beta", 0.0),
                "sharpe": lo_prim.get("sharpe", 0.0),
                "max_drawdown": lo_prim.get("max_drawdown", 0.0),
            }
            for h_key in equity_curves["per_horizon"].keys():
                lo_h = lo_ens_curves.get(h_key, {})
                equity_curves["per_horizon"][h_key]["top5"]["long_only_nav"] = lo_h.get("portfolio_nav", [])

        mode_comparison: Optional[Dict[str, Any]] = None
        if compare_single_vs_multipass and not _is_comparison_subrun:
            if eff_mode == "single":
                alt_passes = max(6, int(num_passes) if int(num_passes) > 1 else 6)
                alt_cf = eff_cf if eff_cf < 0.999 else 0.50
                alt_res = self.preview_or_evaluate_ensemble(
                    db=db,
                    member_run_ids=orig_member_ids,
                    optimizer_mode=optimizer_mode,
                    manual_weights=orig_manual_weights,
                    trading_days=trading_days,
                    queries_per_date=queries_per_date,
                    full_universe=full_universe,
                    top_k=top_k,
                    save_config=None,
                    force_recompute=force_recompute,
                    job_ctx=job_ctx,
                    precomputed_evals=None,
                    screen_mode="multi_pass",
                    num_passes=alt_passes,
                    cohort_fraction=alt_cf,
                    ranking_mode=eff_ranking,
                    risk_free_rate=eff_rf,
                    compare_single_vs_multipass=False,
                    _is_comparison_subrun=True,
                    long_k=eff_long_k,
                    short_k=eff_short_k,
                    short_borrow_rate=eff_borrow,
                )
                s_prim = primary_ens_curve
                m_prim = alt_res["equity_curves"].get("primary", {})
                ss_meta = {"num_passes": 1, "cohort_fraction": eff_cf, "ranking_mode": eff_ranking}
                mp_meta = {"num_passes": alt_passes, "cohort_fraction": alt_cf, "ranking_mode": eff_ranking}
                s_per_h = equity_curves["per_horizon"]
                m_per_h = alt_res["equity_curves"].get("per_horizon", {})
            else:
                ss_ranking = "q50" if eff_ranking in ("conviction", "consensus") else eff_ranking
                alt_res = self.preview_or_evaluate_ensemble(
                    db=db,
                    member_run_ids=orig_member_ids,
                    optimizer_mode=optimizer_mode,
                    manual_weights=orig_manual_weights,
                    trading_days=trading_days,
                    queries_per_date=queries_per_date,
                    full_universe=full_universe,
                    top_k=top_k,
                    save_config=None,
                    force_recompute=force_recompute,
                    job_ctx=job_ctx,
                    precomputed_evals=None,
                    screen_mode="single",
                    num_passes=1,
                    cohort_fraction=1.0,
                    ranking_mode=ss_ranking,
                    risk_free_rate=eff_rf,
                    compare_single_vs_multipass=False,
                    _is_comparison_subrun=True,
                    long_k=eff_long_k,
                    short_k=eff_short_k,
                    short_borrow_rate=eff_borrow,
                )
                s_prim = alt_res["equity_curves"].get("primary", {})
                m_prim = primary_ens_curve
                ss_meta = {"num_passes": 1, "cohort_fraction": 1.0, "ranking_mode": ss_ranking}
                mp_meta = {"num_passes": eff_passes, "cohort_fraction": eff_cf, "ranking_mode": eff_ranking}
                s_per_h = alt_res["equity_curves"].get("per_horizon", {})
                m_per_h = equity_curves["per_horizon"]

            equity_curves["single_screen_blend"] = {
                "label": "Single Screen (1-Pass)",
                "portfolio_nav": s_prim.get("portfolio_nav", []),
                "dates": s_prim.get("curve_dates") or s_prim.get("dates", curve_dates),
                "actual_return": s_prim.get("actual_return", 0.0),
                "alpha": s_prim.get("alpha", 0.0),
                "alpha_annualized": s_prim.get("alpha_annualized", 0.0),
                "beta": s_prim.get("beta", 0.0),
                "sharpe": s_prim.get("sharpe", 0.0),
                "max_drawdown": s_prim.get("max_drawdown", 0.0),
                **ss_meta,
            }
            equity_curves["multi_pass_blend"] = {
                "label": f"Multi-Pass ({mp_meta['num_passes']}x Consensus)",
                "portfolio_nav": m_prim.get("portfolio_nav", []),
                "dates": m_prim.get("curve_dates") or m_prim.get("dates", curve_dates),
                "actual_return": m_prim.get("actual_return", 0.0),
                "alpha": m_prim.get("alpha", 0.0),
                "alpha_annualized": m_prim.get("alpha_annualized", 0.0),
                "beta": m_prim.get("beta", 0.0),
                "sharpe": m_prim.get("sharpe", 0.0),
                "max_drawdown": m_prim.get("max_drawdown", 0.0),
                **mp_meta,
            }
            for h_key in equity_curves["per_horizon"].keys():
                for tk in ("top5", "top10"):
                    s_tr = (s_per_h.get(h_key) or {}).get(tk) or {}
                    m_tr = (m_per_h.get(h_key) or {}).get(tk) or {}
                    equity_curves["per_horizon"][h_key][tk]["single_screen_nav"] = s_tr.get("portfolio_nav", [])
                    equity_curves["per_horizon"][h_key][tk]["multi_pass_nav"] = m_tr.get("portfolio_nav", [])
            mode_comparison = {
                "horizon": primary_h,
                "single_screen": equity_curves["single_screen_blend"],
                "multi_pass": equity_curves["multi_pass_blend"],
                "delta_return": round(float(m_prim.get("actual_return", 0.0)) - float(s_prim.get("actual_return", 0.0)), 6),
                "delta_alpha": round(float(m_prim.get("alpha", 0.0)) - float(s_prim.get("alpha", 0.0)), 6),
                "delta_alpha_annualized": round(float(m_prim.get("alpha_annualized", 0.0)) - float(s_prim.get("alpha_annualized", 0.0)), 6),
                "delta_sharpe": round(float(m_prim.get("sharpe", 0.0)) - float(s_prim.get("sharpe", 0.0)), 4),
                "delta_max_drawdown": round(float(m_prim.get("max_drawdown", 0.0)) - float(s_prim.get("max_drawdown", 0.0)), 6),
            }

        # Check OOS status honestly (both constituent evaluations and ensemble weight evaluation)
        members_all_oos = all(bool(ev.get("is_strictly_oos", False)) for ev in member_evals)
        weights_are_fitted = bool(
            opt_result.get("weights_are_fitted", optimizer_mode not in ("equal", "manual") and M > 1)
        )
        eval_oof_valid = bool(opt_result.get("oof_is_strictly_oos", not weights_are_fitted))
        is_strictly_oos = bool(members_all_oos and eval_oof_valid)
        weight_eval_method = (
            "fixed"
            if not weights_are_fitted
            else ("purged_cv_oof" if eval_oof_valid else "in_sample_fallback")
        )
        weights_map = {ev["run_id"]: weights[i] for i, ev in enumerate(member_evals)}

        raw_oos = dict(opt_result.get("oos_metrics") or {})
        if "ic_median" in raw_oos and "ic" not in raw_oos:
            raw_oos["ic"] = raw_oos["ic_median"]
        p_idx_1 = (target_milestones.index(int(primary_h[:-1])) + 1) if primary_h[:-1].isdigit() and int(primary_h[:-1]) in target_milestones else 1
        raw_oos.setdefault("actual_return", raw_oos.get(f"backtest_actual_return_h{p_idx_1}"))
        raw_oos.setdefault("excess_return", raw_oos.get(f"backtest_excess_return_h{p_idx_1}"))

        def _extract_capm_flat(c_obj: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "actual_return": c_obj.get("actual_return", 0.0),
                "annualized_return": c_obj.get("annualized_return", 0.0),
                "benchmark_return": c_obj.get("benchmark_return", 0.0),
                "universe_return": c_obj.get("universe_return", 0.0),
                "excess_return": c_obj.get("excess_return", 0.0),
                "excess_return_universe": c_obj.get("excess_return_universe", 0.0),
                "alpha": c_obj.get("alpha", 0.0),
                "alpha_annualized": c_obj.get("alpha_annualized", 0.0),
                "alpha_t_stat": c_obj.get("alpha_t_stat", 0.0),
                "beta": c_obj.get("beta", 0.0),
                "beta_active": c_obj.get("beta_active", 0.0),
                "r_squared": c_obj.get("r_squared", 0.0),
                "sharpe": c_obj.get("sharpe", 0.0),
                "benchmark_sharpe": c_obj.get("benchmark_sharpe", 0.0),
                "information_ratio": c_obj.get("information_ratio", 0.0),
                "sortino": c_obj.get("sortino", 0.0),
                "calmar": c_obj.get("calmar", 0.0),
                "up_capture": c_obj.get("up_capture", 0.0),
                "down_capture": c_obj.get("down_capture", 0.0),
                "max_drawdown": c_obj.get("max_drawdown", 0.0),
                "win_rate": c_obj.get("win_rate", 0.0),
                "risk_free_rate": c_obj.get("risk_free_rate", eff_rf),
                "benchmark_ticker": c_obj.get("benchmark_ticker", "SPY"),
                "position_mode": c_obj.get("position_mode", position_mode),
                "long_k": c_obj.get("long_k", eff_long_k),
                "short_k": c_obj.get("short_k", eff_short_k),
                "short_borrow_rate": c_obj.get("short_borrow_rate", eff_borrow),
                "long_leg_return": c_obj.get("long_leg_return", 0.0),
                "short_leg_return": c_obj.get("short_leg_return", 0.0),
                "long_win_rate": c_obj.get("long_win_rate", 0.0),
                "short_win_rate": c_obj.get("short_win_rate", 0.0),
            }

        ensemble_metrics_flat = {
            **ens_metrics_top5,
            "ic": ens_metrics_top5.get("ic_median"),
            **_extract_capm_flat(primary_ens_curve),
        }
        equal_metrics_flat = {
            **eq_metrics_top5,
            "ic": eq_metrics_top5.get("ic_median"),
            **_extract_capm_flat(primary_eq_curve),
        }

        ens_ticker_diag: Dict[str, Any] = {"rows": [], "summary": {"per_horizon": {}}}
        preview_ticker_token: Optional[str] = None
        if compute_diagnostics and not _is_comparison_subrun:
            ens_ticker_diag = compute_ticker_diagnostics(
                y_pred=blended_eval,
                y_true=aligned_targets,
                dates=aligned_dates,
                tickers=aligned_tickers,
                quantiles=quantiles,
                milestones=target_milestones,
                meta_lookup=self._get_meta_lookup(),
                ranking_mode=eff_ranking,
                top_k=max(1, eff_long_k if eff_long_k > 0 else 5),
                long_k=eff_long_k,
                short_k=eff_short_k,
                short_borrow_rate=eff_borrow,
                hit_rates=blended_hits_eval,
                sign_consistency=blended_signs_eval,
                short_hit_rates=blended_short_hits_eval,
            )
            if ens_ticker_diag["rows"]:
                preview_ticker_token = secrets.token_hex(12)
                self._cache_preview_ticker_rows(preview_ticker_token, ens_ticker_diag["rows"])

        constituent_attribution: Optional[Dict[str, Any]] = None
        if compute_diagnostics and not _is_comparison_subrun and M >= 2:
            # Compute constituent attribution on the aligned (dates, tickers, targets) grid over a common horizon
            attr_m = int(primary_h[:-1]) if primary_h[:-1].isdigit() else common_ms[0]
            eligible_members = [
                idx_m for idx_m in range(M)
                if attr_m in effective_member_ms[idx_m] and attr_m in t_index
            ]
            if len(eligible_members) >= 2:
                # Compare top-2 highest-weight eligible members apples-to-apples
                top2_idx = sorted(
                    eligible_members,
                    key=lambda idx_m: (-float(weights[idx_m]), idx_m),
                )[:2]
                eff_ens_min_obs = int((ens_ticker_diag.get("summary") or {}).get("min_obs") or 15)
                t_col = t_index[attr_m]
                aligned_t_slice = aligned_targets[:, [t_col]]
                meta_lkp = self._get_meta_lookup()

                aligned_member_rows: List[Tuple[str, List[Dict[str, Any]]]] = []
                for idx_m in top2_idx:
                    eff_ms_m = effective_member_ms[idx_m]
                    m_col = eff_ms_m.index(attr_m)
                    shift_1d_m = is_mixed_dual and not member_is_dual[idx_m]
                    m_hits = _remap_member_consensus(aligned_hits[idx_m], member_ms[idx_m], eff_ms_m, shift_1d_m)
                    m_signs = _remap_member_consensus(aligned_signs[idx_m], member_ms[idx_m], eff_ms_m, shift_1d_m)
                    m_shits = _remap_member_consensus(aligned_short_hits[idx_m], member_ms[idx_m], eff_ms_m, shift_1d_m)
                    m_diag = compute_ticker_diagnostics(
                        y_pred=aligned_p[idx_m][:, [m_col], :],
                        y_true=aligned_t_slice,
                        dates=aligned_dates,
                        tickers=aligned_tickers,
                        quantiles=member_quantiles[idx_m],
                        milestones=[attr_m],
                        meta_lookup=meta_lkp,
                        ranking_mode=eff_ranking,
                        top_k=max(1, eff_long_k if eff_long_k > 0 else 5),
                        long_k=eff_long_k,
                        short_k=eff_short_k,
                        short_borrow_rate=eff_borrow,
                        hit_rates=m_hits[:, [m_col]] if m_hits is not None else None,
                        sign_consistency=m_signs[:, [m_col]] if m_signs is not None else None,
                        short_hit_rates=m_shits[:, [m_col]] if m_shits is not None else None,
                        min_obs=eff_ens_min_obs,
                    )
                    m_rows = m_diag.get("rows") or []
                    if m_rows:
                        aligned_member_rows.append((member_evals[idx_m]["run_id"], m_rows))

                if len(aligned_member_rows) >= 2:
                    m_a_id, m_a_rows = aligned_member_rows[0]
                    m_b_id, m_b_rows = aligned_member_rows[1]
                    constituent_attribution = compare_model_ticker_diagnostics(
                        rows_a=m_a_rows,
                        rows_b=m_b_rows,
                        label_a=m_a_id,
                        label_b=m_b_id,
                        horizon=f"{attr_m}d",
                        min_obs=eff_ens_min_obs,
                        top_n=8,
                    )
                    constituent_attribution["compared_members"] = [m_a_id, m_b_id]
                    constituent_attribution["total_members"] = M
                    # Strip full paired_tickers from preview payload to keep it compact
                    constituent_attribution.pop("paired_tickers", None)

        ensemble_result: Dict[str, Any] = {
            "config_id": (save_config or {}).get("config_id") or f"ens_{hashlib.md5(str(sorted(member_run_ids)).encode()).hexdigest()[:8]}",
            "name": (save_config or {}).get("name") or f"Ensemble ({M} models)",
            "member_run_ids": [ev["run_id"] for ev in member_evals],
            "optimizer_mode": optimizer_mode,
            "weights": weights,
            "weights_map": weights_map,
            "equal_weights": equal_weights,
            "window_start": effective_window_start,
            "window_end": effective_window_end,
            "trading_days": trading_days,
            "effective_trading_days": effective_trading_days,
            "queries_per_date": queries_per_date,
            "screen_mode": eff_mode,
            "num_passes": eff_passes,
            "cohort_fraction": eff_cf,
            "ranking_mode": eff_ranking,
            "risk_free_rate": eff_rf,
            "position_mode": position_mode,
            "long_k": eff_long_k,
            "short_k": eff_short_k,
            "hit_rate_top_k": eff_top_k_hits,
            "long_weight": round(long_w, 4),
            "short_weight": round(short_w, 4),
            "short_borrow_rate": eff_borrow,
            "eval_source": "rolling_backtest",
            "n_aligned_samples": int(len(aligned_dates)),
            "primary_horizon": primary_h,
            "is_strictly_oos": is_strictly_oos,
            "weight_eval_method": weight_eval_method,
            "weights_are_fitted": weights_are_fitted,
            "milestones": target_milestones,
            "quantiles": quantiles,
            "ensemble_metrics": ensemble_metrics_flat,
            "ensemble_metrics_top5": ens_metrics_top5,
            "ensemble_metrics_top10": ens_metrics_top10,
            "equal_metrics": equal_metrics_flat,
            "equal_metrics_top5": eq_metrics_top5,
            "per_horizon": ens_per_horizon,
            "backtest": {
                "top5": {h: {k: v for k, v in d["top5"].items() if k not in self._CURVE_ARRAY_KEYS} for h, d in ens_per_horizon.items()},
                "top10": {h: {k: v for k, v in d["top10"].items() if k not in self._CURVE_ARRAY_KEYS} for h, d in ens_per_horizon.items()},
            },
            "constituents": constituents,
            "equity_curves": equity_curves,
            "mode_comparison": mode_comparison,
            "delta_ic": ic_lift_vs_best_single,
            "ic_lift_vs_best_single": ic_lift_vs_best_single,
            "alpha_lift_vs_best_single": alpha_lift_vs_best_single,
            "capm_alpha_lift_vs_best_single": capm_alpha_lift_vs_best_single,
            "oos_metrics": raw_oos,
            "fold_weights": opt_result.get("fold_weights", []),
            "ticker_diagnostics_summary": ens_ticker_diag["summary"],
            "constituent_attribution": constituent_attribution,
            "preview_ticker_token": preview_ticker_token,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }

        if save_config and db is not None and not _is_comparison_subrun:
            self._persist_ensemble(
                db,
                ensemble_result,
                save_config,
                member_evals,
                top_k,
                ticker_rows=ens_ticker_diag["rows"],
            )

        if job_ctx and hasattr(job_ctx, "update") and not _is_comparison_subrun:
            job_ctx.update(progress=1.0, message="Ensemble evaluation complete.")

        return ensemble_result

    # =====================================================================
    # Persistence helpers (aligned with StockAppDatabase v5 schema)
    # =====================================================================

    @classmethod
    def _flatten_eval_metrics(
        cls,
        m5: Dict[str, Any],
        m10: Dict[str, Any],
        per_horizon: Dict[str, Any],
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Builds the `metrics` payload stored in model_evaluations (flat + CAPM + per_horizon + backtest)."""
        prim_h = "2d" if "2d" in per_horizon else (next(iter(per_horizon.keys()), "1d"))
        prim_data = per_horizon.get(prim_h, {})
        payload: Dict[str, Any] = {
            **{k: v for k, v in m5.items()},
            "ic": m5.get("ic_median"),
            "test_ic": m5.get("ic_median"),
            "test_dir_acc": m5.get("directional_accuracy"),
            "test_mae": m5.get("mae_median"),
            "test_calib_mae": m5.get("calibration_mae"),
            "primary_horizon": prim_h,
            "actual_return": prim_data.get("actual_return"),
            "annualized_return": prim_data.get("annualized_return"),
            "benchmark_return": prim_data.get("benchmark_return"),
            "universe_return": prim_data.get("universe_return"),
            "excess_return": prim_data.get("excess_return"),
            "excess_return_universe": prim_data.get("excess_return_universe"),
            "alpha": prim_data.get("alpha"),
            "alpha_annualized": prim_data.get("alpha_annualized"),
            "alpha_t_stat": prim_data.get("alpha_t_stat"),
            "beta": prim_data.get("beta"),
            "beta_active": prim_data.get("beta_active"),
            "r_squared": prim_data.get("r_squared"),
            "sharpe": prim_data.get("sharpe"),
            "benchmark_sharpe": prim_data.get("benchmark_sharpe"),
            "information_ratio": prim_data.get("information_ratio"),
            "sortino": prim_data.get("sortino"),
            "calmar": prim_data.get("calmar"),
            "up_capture": prim_data.get("up_capture"),
            "down_capture": prim_data.get("down_capture"),
            "max_drawdown": prim_data.get("max_drawdown"),
            "win_rate": prim_data.get("win_rate"),
            "risk_free_rate": prim_data.get("risk_free_rate"),
            "benchmark_ticker": prim_data.get("benchmark_ticker", "SPY"),
            "position_mode": prim_data.get("position_mode", "long_only"),
            "long_k": prim_data.get("long_k", 5),
            "short_k": prim_data.get("short_k", 0),
            "short_borrow_rate": prim_data.get("short_borrow_rate", DEFAULT_SHORT_BORROW_RATE),
            "long_leg_return": prim_data.get("long_leg_return", 0.0),
            "short_leg_return": prim_data.get("short_leg_return", 0.0),
            "long_win_rate": prim_data.get("long_win_rate", 0.0),
            "short_win_rate": prim_data.get("short_win_rate", 0.0),
            "per_horizon": {
                h: {k: v for k, v in d.items() if k not in ("top5", "top10")}
                for h, d in per_horizon.items()
            },
            "backtest": {
                "top5": {
                    h: d.get("top5") and {k: v for k, v in d["top5"].items() if k not in cls._CURVE_ARRAY_KEYS}
                    for h, d in per_horizon.items()
                },
                "top10": {
                    h: d.get("top10") and {k: v for k, v in d["top10"].items() if k not in cls._CURVE_ARRAY_KEYS}
                    for h, d in per_horizon.items()
                },
                "horizons": {
                    h: d.get("top5") and {k: v for k, v in d["top5"].items() if k not in cls._CURVE_ARRAY_KEYS}
                    for h, d in per_horizon.items()
                },
            },
            "metrics_top10": m10,
        }
        if extra:
            payload.update(extra)
        return sanitize_for_json(payload)

    @staticmethod
    def _fn_accepts_kwarg(fn: Any, kw: str) -> bool:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return False
        for name, param in sig.parameters.items():
            if param.kind == inspect.Parameter.VAR_KEYWORD or name == kw:
                return True
        return False

    def _persist_single_evaluation(self, db: Any, ev: Dict[str, Any], top_k: int) -> None:
        fn = getattr(db, "save_model_evaluation", None) if db is not None else None
        if not callable(fn):
            return
        extra_meta = {
            "screen_mode": ev.get("screen_mode", "single"),
            "num_passes": ev.get("num_passes", 1),
            "cohort_fraction": ev.get("cohort_fraction", 1.0),
            "ranking_mode": ev.get("ranking_mode", "q50"),
            "risk_free_rate": ev.get("risk_free_rate", DEFAULT_RISK_FREE_RATE),
            "position_mode": ev.get("position_mode", "long_only"),
            "long_k": ev.get("long_k", top_k),
            "short_k": ev.get("short_k", 0),
            "short_borrow_rate": ev.get("short_borrow_rate", DEFAULT_SHORT_BORROW_RATE),
            "full_universe": bool(ev.get("full_universe", False)),
            "is_dual": bool(ev.get("is_dual", False)),
            "mode_comparison": ev.get("mode_comparison"),
            "ticker_diagnostics_summary": ev.get("ticker_diagnostics_summary"),
        }
        ticker_rows = ev.get("_ticker_rows") or []
        accepts_atomic_rows = self._fn_accepts_kwarg(fn, "ticker_rows")
        try:
            call_kwargs: Dict[str, Any] = dict(
                config_id=ev["run_id"],
                kind="single",
                window_start=ev["window_start"],
                window_end=ev["window_end"],
                trading_days=ev["trading_days"],
                queries_per_date=ev["queries_per_date"],
                top_k=top_k,
                is_strictly_oos=ev["is_strictly_oos"],
                metrics=self._flatten_eval_metrics(
                    ev["metrics_top5"], ev["metrics_top10"], ev["per_horizon"], extra=extra_meta
                ),
                equity_curves=sanitize_for_json(ev["equity_curves"]),
                members_snapshot=None,
                screen_mode=ev.get("screen_mode", "single"),
                num_passes=int(ev.get("num_passes", 1)),
                cohort_fraction=float(ev.get("cohort_fraction", 1.0)),
                ranking_mode=ev.get("ranking_mode", "q50"),
                risk_free_rate=float(ev.get("risk_free_rate", DEFAULT_RISK_FREE_RATE)),
                eval_source=ev.get("eval_source", "rolling_backtest"),
                position_mode=ev.get("position_mode", "long_only"),
                long_k=int(ev.get("long_k", top_k)),
                short_k=int(ev.get("short_k", 0)),
                short_borrow_rate=float(ev.get("short_borrow_rate", DEFAULT_SHORT_BORROW_RATE)),
            )
            if accepts_atomic_rows and ticker_rows:
                call_kwargs["ticker_rows"] = ticker_rows
            saved_eval = fn(**call_kwargs)
            if not accepts_atomic_rows:
                save_tm = getattr(db, "save_evaluation_ticker_metrics", None)
                if callable(save_tm) and isinstance(saved_eval, dict) and saved_eval.get("id") and ticker_rows:
                    save_tm(
                        evaluation_id=int(saved_eval["id"]),
                        config_id=ev["run_id"],
                        window_start=ev["window_start"],
                        window_end=ev["window_end"],
                        ticker_rows=ticker_rows,
                    )
        except Exception as exc:
            logger.warning("Failed saving single-model evaluation for %s: %s", ev.get("run_id"), exc)

    def _persist_ensemble(
        self,
        db: Any,
        ens: Dict[str, Any],
        save_config: Dict[str, Any],
        member_evals: List[Dict[str, Any]],
        top_k: int,
        ticker_rows: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        members = [
            {
                "run_id": c["run_id"],
                "weight": c["weight"],
                "resolution": c.get("resolution", "1d"),
                "milestones": c.get("milestones"),
            }
            for c in ens["constituents"]
        ]
        any_dual = any(c.get("resolution") == "dual_1d_1h" for c in ens["constituents"])
        cfg_fn = getattr(db, "save_model_config", None)
        if callable(cfg_fn):
            try:
                cfg_fn(
                    config_id=ens["config_id"],
                    name=ens["name"],
                    kind="ensemble",
                    resolution="dual_1d_1h" if any_dual else "1d",
                    horizon_unit="d",
                    milestones=ens["milestones"],
                    quantiles=ens["quantiles"],
                    members=members,
                    optimizer_mode=ens["optimizer_mode"],
                    notes=save_config.get("notes", ""),
                    is_pinned=bool(save_config.get("is_pinned", False)),
                )
            except Exception as exc:
                logger.warning("Failed saving ensemble config %s: %s", ens["config_id"], exc)
        ev_fn = getattr(db, "save_model_evaluation", None)
        if callable(ev_fn):
            try:
                extra_ens = {
                    "equal_metrics": ens.get("equal_metrics", ens["equal_metrics_top5"]),
                    "delta_ic": ens["ic_lift_vs_best_single"],
                    "ic_lift_vs_best_single": ens["ic_lift_vs_best_single"],
                    "alpha_lift_vs_best_single": ens["alpha_lift_vs_best_single"],
                    "capm_alpha_lift_vs_best_single": ens.get("capm_alpha_lift_vs_best_single"),
                    "oos_metrics": ens["oos_metrics"],
                    "fold_weights": ens["fold_weights"],
                    "weights": ens["weights"],
                    "weight_eval_method": ens.get("weight_eval_method", "fixed"),
                    "screen_mode": ens.get("screen_mode", "single"),
                    "num_passes": ens.get("num_passes", 1),
                    "cohort_fraction": ens.get("cohort_fraction", 1.0),
                    "ranking_mode": ens.get("ranking_mode", "q50"),
                    "risk_free_rate": ens.get("risk_free_rate", DEFAULT_RISK_FREE_RATE),
                    "position_mode": ens.get("position_mode", "long_only"),
                    "long_k": ens.get("long_k", top_k),
                    "short_k": ens.get("short_k", 0),
                    "short_borrow_rate": ens.get("short_borrow_rate", DEFAULT_SHORT_BORROW_RATE),
                    "mode_comparison": ens.get("mode_comparison"),
                    "ticker_diagnostics_summary": ens.get("ticker_diagnostics_summary"),
                }
                metrics = self._flatten_eval_metrics(
                    ens["ensemble_metrics_top5"],
                    ens["ensemble_metrics_top10"],
                    ens["per_horizon"],
                    extra=extra_ens,
                )
                rows_to_save = ticker_rows if ticker_rows is not None else (ens.get("_ticker_rows") or [])
                accepts_atomic_rows = self._fn_accepts_kwarg(ev_fn, "ticker_rows")
                call_kwargs: Dict[str, Any] = dict(
                    config_id=ens["config_id"],
                    kind="ensemble",
                    window_start=ens["window_start"],
                    window_end=ens["window_end"],
                    trading_days=ens["trading_days"],
                    queries_per_date=ens["queries_per_date"],
                    top_k=top_k,
                    is_strictly_oos=ens["is_strictly_oos"],
                    metrics=metrics,
                    equity_curves=sanitize_for_json(ens["equity_curves"]),
                    members_snapshot=sanitize_for_json(ens["constituents"]),
                    screen_mode=ens.get("screen_mode", "single"),
                    num_passes=int(ens.get("num_passes", 1)),
                    cohort_fraction=float(ens.get("cohort_fraction", 1.0)),
                    ranking_mode=ens.get("ranking_mode", "q50"),
                    risk_free_rate=float(ens.get("risk_free_rate", DEFAULT_RISK_FREE_RATE)),
                    eval_source=ens.get("eval_source", "rolling_backtest"),
                    position_mode=ens.get("position_mode", "long_only"),
                    long_k=int(ens.get("long_k", top_k)),
                    short_k=int(ens.get("short_k", 0)),
                    short_borrow_rate=float(ens.get("short_borrow_rate", DEFAULT_SHORT_BORROW_RATE)),
                )
                if accepts_atomic_rows and rows_to_save:
                    call_kwargs["ticker_rows"] = rows_to_save
                saved_eval = ev_fn(**call_kwargs)
                if not accepts_atomic_rows:
                    save_tm = getattr(db, "save_evaluation_ticker_metrics", None)
                    if callable(save_tm) and isinstance(saved_eval, dict) and saved_eval.get("id") and rows_to_save:
                        save_tm(
                            evaluation_id=int(saved_eval["id"]),
                            config_id=ens["config_id"],
                            window_start=ens["window_start"],
                            window_end=ens["window_end"],
                            ticker_rows=rows_to_save,
                        )
            except Exception as exc:
                logger.warning("Failed saving ensemble evaluation %s: %s", ens["config_id"], exc)

    def ensure_ticker_diagnostics_for_evaluation(
        self,
        db: Any,
        eval_row: Dict[str, Any],
    ) -> bool:
        """Lazily backfills persisted per-ticker diagnostics from eval_cache/*.npz for an older
        evaluation that ran before ticker-level persistence existed. Zero GPU inference.
        """
        if db is None or not isinstance(eval_row, dict) or not eval_row.get("id"):
            return False
        eval_id = int(eval_row["id"])
        if hasattr(db, "has_evaluation_ticker_metrics") and db.has_evaluation_ticker_metrics(eval_id):
            return True
        if str(eval_row.get("kind") or "single") != "single":
            return False

        config_id = str(eval_row.get("config_id") or "").strip()
        w_start = str(eval_row.get("window_start") or "").strip()
        w_end = str(eval_row.get("window_end") or "").strip()
        if not config_id or not w_start or not w_end:
            return False

        # Ensure full metrics are loaded before checking metadata or updating metrics_json
        if "metrics" not in eval_row and hasattr(db, "get_model_evaluation_by_id"):
            try:
                full_ev = db.get_model_evaluation_by_id(eval_id)
                if isinstance(full_ev, dict):
                    eval_row["metrics"] = full_ev.get("metrics") or {}
            except Exception:
                pass

        eval_metrics = eval_row.get("metrics") if isinstance(eval_row.get("metrics"), dict) else {}
        safe_id = _sanitize_slug(config_id)
        qpd = int(eval_row.get("queries_per_date") or 256)
        num_passes = max(1, int(eval_row.get("num_passes") or 1))
        cf_raw = eval_row.get("cohort_fraction")
        cf_pct = int(round(max(0.05, min(1.0, float(cf_raw if cf_raw is not None else 1.0))) * 100))
        eff_long_k = int(eval_row["long_k"]) if eval_row.get("long_k") is not None else int(eval_row.get("top_k") or 5)
        eff_short_k = int(eval_row.get("short_k") or 0)
        eff_top_k_hits = max(eff_long_k, eff_short_k, int(eval_row.get("top_k") or 5))

        # Infer expected is_dual and full_universe when present in eval_row or metrics
        expected_is_dual: Optional[bool] = None
        if eval_row.get("is_dual") is not None:
            expected_is_dual = bool(eval_row["is_dual"])
        elif eval_metrics.get("is_dual") is not None:
            expected_is_dual = bool(eval_metrics["is_dual"])
        else:
            per_h = eval_metrics.get("per_horizon")
            if isinstance(per_h, dict) and per_h:
                if "0d" in per_h:
                    expected_is_dual = True
                elif any(str(k).endswith("d") for k in per_h):
                    expected_is_dual = False

        expected_full_universe: Optional[bool] = None
        if eval_row.get("full_universe") is not None:
            expected_full_universe = bool(eval_row["full_universe"])
        elif eval_metrics.get("full_universe") is not None:
            expected_full_universe = bool(eval_metrics["full_universe"])

        # Strict anchored regex matching _get_cache_path format exactly
        cache_re = re.compile(
            rf"^{re.escape(safe_id)}_(\d+)_{re.escape(w_start)}_{re.escape(w_end)}_{qpd}_([01])(_open1h)?(?:_mpv2_p(\d+)_c(\d+)(?:_k(\d+))?)?\.npz$"
        )

        # (path, u_flag, is_dual, cand_k, mtime)
        compatible: List[Tuple[Path, int, bool, Optional[int], float]] = []
        if self.eval_cache_dir.exists():
            for cand in self.eval_cache_dir.glob(f"{safe_id}_*.npz"):
                m = cache_re.match(cand.name)
                if not m:
                    continue
                cand_u_flag = int(m.group(2))
                cand_is_dual = bool(m.group(3))
                cand_p = int(m.group(4)) if m.group(4) is not None else 1
                cand_cf = int(m.group(5)) if m.group(5) is not None else 100
                cand_k = int(m.group(6)) if m.group(6) is not None else None

                # Never mix single vs multipass or different cohort_fraction
                if cand_p != num_passes or cand_cf != cf_pct:
                    continue
                if num_passes == 1 and cand_k is not None:
                    continue
                if num_passes > 1 and cand_k is not None and cand_k != eff_top_k_hits:
                    continue
                if expected_is_dual is not None and cand_is_dual != expected_is_dual:
                    continue
                if expected_full_universe is not None and (cand_u_flag == 1) != expected_full_universe:
                    continue
                try:
                    st_mtime = cand.stat().st_mtime
                except OSError:
                    continue
                compatible.append((cand, cand_u_flag, cand_is_dual, cand_k, st_mtime))

        if not compatible:
            return False

        # For multipass, prefer exact _k{top_k} matches over legacy pre-H23 files without _k
        if num_passes > 1:
            exact_k = [c for c in compatible if c[3] == eff_top_k_hits]
            if exact_k:
                compatible = exact_k

        # Refuse ambiguous matches when is_dual or full_universe is unknown in eval_row
        if expected_is_dual is None and len({c[2] for c in compatible}) > 1:
            return False
        if expected_full_universe is None and len({c[1] for c in compatible}) > 1:
            return False

        compatible.sort(key=lambda c: c[4], reverse=True)
        chosen = compatible[0][0]

        try:
            with np.load(chosen, allow_pickle=False) as data:
                raw_preds = data["preds"]
                raw_targets = data["targets"]
                sample_dates = data["dates"]
                sample_tickers = data["tickers"] if "tickers" in data.files else None
                hit_rates = data["hit_rates"] if "hit_rates" in data.files else None
                sign_consistency = data["sign_consistency"] if "sign_consistency" in data.files else None
                short_hit_rates = data["short_hit_rates"] if "short_hit_rates" in data.files else None
                milestones = [int(x) for x in data["milestones"]]
                quantiles = [float(x) for x in data["quantiles"]]
        except Exception as exc:
            logger.debug("Backfill failed reading cache %s: %s", chosen, exc)
            return False

        if sample_tickers is None or len(sample_tickers) != len(sample_dates):
            return False

        trad_preds, trad_targets, trad_dates, trad_tickers, trad_hits, trad_signs, trad_short_hits = (
            self._filter_tradable_equities(
                raw_preds, raw_targets, sample_dates, sample_tickers, hit_rates, sign_consistency, short_hit_rates
            )
        )
        sbr_raw = eval_row.get("short_borrow_rate")
        eff_borrow = float(sbr_raw) if sbr_raw is not None else DEFAULT_SHORT_BORROW_RATE
        diag = compute_ticker_diagnostics(
            y_pred=trad_preds,
            y_true=trad_targets,
            dates=trad_dates,
            tickers=trad_tickers,
            quantiles=quantiles,
            milestones=milestones,
            meta_lookup=self._get_meta_lookup(),
            ranking_mode=str(eval_row.get("ranking_mode") or "q50"),
            top_k=int(eval_row.get("top_k") or 5),
            long_k=eff_long_k,
            short_k=eff_short_k,
            short_borrow_rate=eff_borrow,
            hit_rates=trad_hits,
            sign_consistency=trad_signs,
            short_hit_rates=trad_short_hits,
        )
        rows = diag.get("rows") or []
        if not rows:
            return False

        db.save_evaluation_ticker_metrics(
            evaluation_id=eval_id,
            config_id=config_id,
            window_start=w_start,
            window_end=w_end,
            ticker_rows=rows,
        )
        metrics_copy = dict(eval_metrics)
        metrics_copy["ticker_diagnostics_summary"] = diag["summary"]
        sanitized_metrics = sanitize_for_json(metrics_copy)
        if hasattr(db, "update_model_evaluation_metrics"):
            db.update_model_evaluation_metrics(eval_id, sanitized_metrics)
        # Refresh eval_row["metrics"] in memory so callers immediately observe updated default_min_obs
        eval_row["metrics"] = sanitized_metrics
        return True

    # =====================================================================
    # Batch Evaluation of Single Models & Saved Ensembles
    # =====================================================================

    def evaluate_models(
        self,
        db: Any,
        run_ids: List[str],
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        force_recompute: bool = False,
        job_ctx: Optional[Any] = None,
        screen_mode: str = "single",
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        ranking_mode: str = "q50",
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        compare_single_vs_multipass: bool = False,
        long_k: Optional[int] = None,
        short_k: int = 0,
        short_borrow_rate: float = DEFAULT_SHORT_BORROW_RATE,
        compare_long_short: bool = False,
        compute_diagnostics: bool = True,
    ) -> Dict[str, Any]:
        """Evaluates a mixed list of single checkpoint run_ids and saved ensemble config_ids."""
        clean_requested: List[str] = []
        for r in run_ids or []:
            c = str(r).strip()
            if c and c not in clean_requested:
                clean_requested.append(c)

        if not clean_requested:
            raise ValueError("run_ids must contain at least one model or ensemble ID.")

        def _check_and_update(progress: float, message: str, step: int = 0, total: int = 0) -> None:
            if job_ctx is not None:
                if getattr(job_ctx, "check_cancelled", None):
                    job_ctx.check_cancelled()
                if getattr(job_ctx, "update", None):
                    job_ctx.update(
                        progress=progress,
                        message=message,
                        current_step=step,
                        total_steps=total,
                    )

        requested_ensembles: List[Dict[str, Any]] = []
        requested_singles: List[str] = []
        for rid in clean_requested:
            cfg = self._lookup_saved_ensemble_config(db, rid)
            if cfg is not None:
                requested_ensembles.append(cfg)
            else:
                requested_singles.append(rid)

        requested_singles_set = set(requested_singles)

        unique_ckpt_ids: List[str] = list(requested_singles)
        for cfg in requested_ensembles:
            expanded_members, _ = self._expand_member_run_ids(db, self._cfg_member_ids(cfg))
            for m_id in expanded_members:
                if m_id not in unique_ckpt_ids:
                    unique_ckpt_ids.append(m_id)

        total_steps = max(1, len(unique_ckpt_ids) + len(requested_ensembles))

        if len(unique_ckpt_ids) > 1 or requested_ensembles:
            has_1d_ckpt = False
            for r in unique_ckpt_ids:
                try:
                    scr, _, _ = self.inference_engine.resolve_screener_and_run_id(r)
                    if not self._is_dual_checkpoint(getattr(scr, "hp", {}) or {}, scr):
                        has_1d_ckpt = True
                        break
                except Exception:
                    continue
            if has_1d_ckpt:
                _check_and_update(
                    0.02,
                    f"Preparing shared universe store for {len(unique_ckpt_ids)} checkpoints...",
                    0,
                    total_steps,
                )
                self.get_or_build_shared_universe_store(
                    force_rebuild=force_recompute, job_ctx=job_ctx
                )

        results: Dict[str, Any] = {}
        precomputed_evals: Dict[str, Dict[str, Any]] = {}
        errors: Dict[str, str] = {}
        first_exc: Optional[BaseException] = None
        step_idx = 0

        for r_id in unique_ckpt_ids:
            _check_and_update(
                step_idx / total_steps,
                f"Evaluating checkpoint {step_idx + 1}/{total_steps}: {r_id}",
                step_idx,
                total_steps,
            )
            try:
                ev = self.evaluate_single_model(
                    db=db,
                    run_id=r_id,
                    trading_days=trading_days,
                    queries_per_date=queries_per_date,
                    full_universe=full_universe,
                    top_k=top_k,
                    force_recompute=force_recompute,
                    job_ctx=job_ctx if len(clean_requested) == 1 and not requested_ensembles else None,
                    screen_mode=screen_mode,
                    num_passes=num_passes,
                    cohort_fraction=cohort_fraction,
                    ranking_mode=ranking_mode,
                    risk_free_rate=risk_free_rate,
                    compare_single_vs_multipass=bool(compare_single_vs_multipass and r_id in requested_singles_set),
                    long_k=long_k,
                    short_k=short_k,
                    short_borrow_rate=short_borrow_rate,
                    compare_long_short=bool(compare_long_short and r_id in requested_singles_set),
                    compute_diagnostics=compute_diagnostics,
                )
                precomputed_evals[r_id] = ev
                if r_id in requested_singles_set:
                    results[r_id] = sanitize_for_json(
                        {kk: vv for kk, vv in ev.items() if not kk.startswith("_")}
                    )
            except Exception as exc:
                if exc.__class__.__name__ == "JobCancelledError":
                    raise
                if first_exc is None:
                    first_exc = exc
                logger.warning("Error evaluating checkpoint %s: %s", r_id, exc)
                errors[r_id] = str(exc)
            step_idx += 1

        for cfg in requested_ensembles:
            cid = str(cfg.get("config_id") or "")
            cname = cfg.get("name") or cid
            _check_and_update(
                step_idx / total_steps,
                f"Evaluating ensemble {step_idx + 1}/{total_steps}: {cname}",
                step_idx,
                total_steps,
            )
            try:
                mode = cfg.get("optimizer_mode") or "composite_ic_calib"
                member_ids = self._cfg_member_ids(cfg)
                cfg_weights = self._cfg_weights(cfg)
                ens_ev = self.preview_or_evaluate_ensemble(
                    db=db,
                    member_run_ids=member_ids,
                    optimizer_mode=mode,
                    manual_weights=cfg_weights if mode == "manual" else None,
                    trading_days=trading_days,
                    queries_per_date=queries_per_date,
                    full_universe=full_universe,
                    top_k=top_k,
                    save_config={
                        "config_id": cid,
                        "name": cfg.get("name"),
                        "notes": cfg.get("notes", ""),
                        "is_pinned": cfg.get("is_pinned", False),
                    },
                    force_recompute=force_recompute,
                    job_ctx=None,
                    precomputed_evals=precomputed_evals,
                    screen_mode=screen_mode,
                    num_passes=num_passes,
                    cohort_fraction=cohort_fraction,
                    ranking_mode=ranking_mode,
                    risk_free_rate=risk_free_rate,
                    compare_single_vs_multipass=compare_single_vs_multipass,
                    long_k=long_k,
                    short_k=short_k,
                    short_borrow_rate=short_borrow_rate,
                    compare_long_short=compare_long_short,
                    compute_diagnostics=compute_diagnostics,
                )
                results[cid] = sanitize_for_json(ens_ev)
            except Exception as exc:
                if exc.__class__.__name__ == "JobCancelledError":
                    raise
                if first_exc is None:
                    first_exc = exc
                logger.warning("Error evaluating ensemble %s (%s): %s", cname, cid, exc)
                errors[cid] = str(exc)
            step_idx += 1

        if not results and first_exc is not None:
            raise first_exc

        _check_and_update(
            1.0,
            f"Completed evaluations for {len(results)}/{len(clean_requested)} models",
            total_steps,
            total_steps,
        )
        return {
            "ok": True,
            "evaluated_models": results,
            "count": len(results),
            "errors": errors,
        }

    # =====================================================================
    # Retest All Saved Configurations
    # =====================================================================

    def retest_all_saved_configs(
        self,
        db: Any,
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        force_recompute: bool = True,
        job_ctx: Optional[Any] = None,
        run_ids: Optional[List[str]] = None,
        screen_mode: str = "single",
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        ranking_mode: str = "q50",
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        compare_single_vs_multipass: bool = False,
        long_k: Optional[int] = None,
        short_k: int = 0,
        short_borrow_rate: float = DEFAULT_SHORT_BORROW_RATE,
        compare_long_short: bool = False,
        compute_diagnostics: bool = True,
    ) -> Dict[str, Any]:
        """Re-evaluates every saved ensemble config + designated/available checkpoints."""
        def _update(pct: float, msg: str) -> None:
            if job_ctx is not None and hasattr(job_ctx, "check_cancelled"):
                job_ctx.check_cancelled()
            if job_ctx is not None and hasattr(job_ctx, "update"):
                job_ctx.update(progress=pct, message=msg)

        saved_configs: List[Dict[str, Any]] = []
        if db is not None:
            for fn_name, kw in (("list_model_configs", {"kind": "ensemble"}), ("get_model_configs", {})):
                fn = getattr(db, fn_name, None)
                if callable(fn):
                    try:
                        saved_configs = [c for c in (fn(**kw) or []) if (c.get("kind") or "ensemble") == "ensemble"]
                        break
                    except Exception as exc:
                        logger.debug("%s failed: %s", fn_name, exc)

        def _cfg_member_ids(cfg: Dict[str, Any]) -> List[str]:
            if cfg.get("members"):
                return [m["run_id"] if isinstance(m, dict) else str(m) for m in cfg["members"]]
            return list(cfg.get("member_run_ids") or [])

        def _cfg_weights(cfg: Dict[str, Any]) -> Optional[List[float]]:
            if cfg.get("members") and all(isinstance(m, dict) and "weight" in m for m in cfg["members"]):
                return [float(m["weight"]) for m in cfg["members"]]
            return cfg.get("weights")

        candidate_ids: List[str] = []
        if run_ids:
            candidate_ids.extend(run_ids)
        else:
            candidate_ids.extend(DESIGNATED_BEST_CHECKPOINTS.keys())
            for cfg in saved_configs:
                candidate_ids.extend(_cfg_member_ids(cfg))
        unique_ids: List[str] = []
        for r in candidate_ids:
            if r in unique_ids:
                continue
            try:
                self.registry.resolve_checkpoint_path(r)
                unique_ids.append(r)
            except Exception:
                logger.debug("Skipping unavailable checkpoint %s", r)

        total_steps = len(unique_ids) + len(saved_configs)
        _update(0.02, f"Building shared universe store once for {len(unique_ids)} checkpoints...")
        has_1d_member = False
        for r in unique_ids:
            try:
                _, ck, _ = self.inference_engine.resolve_screener_and_run_id(r)
                has_1d_member = True
                break
            except Exception:
                continue
        if has_1d_member:
            self.get_or_build_shared_universe_store(force_rebuild=force_recompute, job_ctx=job_ctx)

        single_results: Dict[str, Any] = {}
        errors: Dict[str, str] = {}
        for idx, r_id in enumerate(unique_ids):
            _update(0.30 + (idx / max(1, total_steps)) * 0.55, f"Retesting checkpoint {idx + 1}/{len(unique_ids)} ({r_id})...")
            try:
                ev = self.evaluate_single_model(
                    db=db, run_id=r_id, trading_days=trading_days, queries_per_date=queries_per_date,
                    full_universe=full_universe, top_k=top_k, force_recompute=force_recompute, job_ctx=None,
                    screen_mode=screen_mode, num_passes=num_passes, cohort_fraction=cohort_fraction,
                    ranking_mode=ranking_mode, risk_free_rate=risk_free_rate,
                    compare_single_vs_multipass=compare_single_vs_multipass,
                    long_k=long_k, short_k=short_k, short_borrow_rate=short_borrow_rate,
                    compare_long_short=compare_long_short,
                    compute_diagnostics=compute_diagnostics,
                )
                single_results[r_id] = ev
            except Exception as exc:
                if exc.__class__.__name__ == "JobCancelledError":
                    raise
                logger.warning("Error evaluating checkpoint %s during retest: %s", r_id, exc)
                errors[r_id] = str(exc)

        ensemble_results: List[Dict[str, Any]] = []
        for idx, cfg in enumerate(saved_configs):
            _update(0.85 + (idx / max(1, len(saved_configs))) * 0.13, f"Retesting ensemble {idx + 1}/{len(saved_configs)} ({cfg.get('name')})...")
            try:
                mode = cfg.get("optimizer_mode") or "composite_ic_calib"
                ens_ev = self.preview_or_evaluate_ensemble(
                    db=db,
                    member_run_ids=_cfg_member_ids(cfg),
                    optimizer_mode=mode,
                    manual_weights=_cfg_weights(cfg) if mode == "manual" else None,
                    trading_days=trading_days,
                    queries_per_date=queries_per_date,
                    full_universe=full_universe,
                    top_k=top_k,
                    save_config={
                        "config_id": cfg["config_id"],
                        "name": cfg.get("name"),
                        "notes": cfg.get("notes", ""),
                        "is_pinned": cfg.get("is_pinned", False),
                    },
                    force_recompute=force_recompute,
                    job_ctx=None,
                    precomputed_evals=single_results,
                    screen_mode=screen_mode,
                    num_passes=num_passes,
                    cohort_fraction=cohort_fraction,
                    ranking_mode=ranking_mode,
                    risk_free_rate=risk_free_rate,
                    compare_single_vs_multipass=compare_single_vs_multipass,
                    long_k=long_k,
                    short_k=short_k,
                    short_borrow_rate=short_borrow_rate,
                    compare_long_short=compare_long_short,
                    compute_diagnostics=compute_diagnostics,
                )
                ensemble_results.append(ens_ev)
            except Exception as exc:
                if exc.__class__.__name__ == "JobCancelledError":
                    raise
                logger.warning("Error evaluating ensemble %s during retest: %s", cfg.get("name"), exc)
                errors[cfg.get("config_id", "?")] = str(exc)

        _update(1.0, "Retest completed.")
        return {
            "single_models_evaluated": len(single_results),
            "ensembles_evaluated": len(ensemble_results),
            "single_evaluations": {
                k: sanitize_for_json({kk: vv for kk, vv in v.items() if not kk.startswith("_")})
                for k, v in single_results.items()
            },
            "ensemble_evaluations": [sanitize_for_json(v) for v in ensemble_results],
            "errors": errors,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
