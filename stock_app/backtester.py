"""Standardized 63-Day Rolling Validation Backtester for Stock_app.

Evaluates single checkpoints (1d 10/16/20/30-feature, dual_1d_1h, legacy [1, 2])
and ensembles over the latest trading_days = 63 realized trading dates with disk caching.
"""

from __future__ import annotations

from datetime import datetime, timezone
import copy
import hashlib
import json
import logging
from pathlib import Path
import re
import sys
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
    blend_aligned_quantiles,
    compute_portfolio_curve_and_risk,
    optimize_ensemble_weights,
)
from stock_app.serialization import safe_json_dumps, sanitize_for_json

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
    FEATURE_COLUMNS = [f"feat_{i}" for i in range(20)]  # type: ignore
    ISOLATED_FEATURE_COLUMNS = [f"feat_{i}" for i in range(16)]  # type: ignore
    LEGACY_FEATURE_COLUMNS = [f"feat_{i}" for i in range(10)]  # type: ignore
    FeatureExtractor = None  # type: ignore
    compute_backtest_metrics = None  # type: ignore
    compute_quantile_metrics = None  # type: ignore
    StockMetadataRegistry = None  # type: ignore
    MarketQueryPatchTST = None  # type: ignore
    PatchTST = None  # type: ignore

logger = logging.getLogger(__name__)


def _sanitize_slug(name: str) -> str:
    """Sanitizes run_id or string for filesystem caching."""
    return re.sub(r"[^a-zA-Z0-9_\-\.]", "_", str(name)).strip("_")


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
        self._store_views: Dict[Any, Any] = {}

    def invalidate_cache(self) -> None:
        """Clears in-memory shared store and calendar caches."""
        with self._lock:
            self._shared_store = None
            self._shared_store_key = None
            self._calendar_cache = None
            self._store_views.clear()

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
    ) -> Any:
        """Builds the shared UniverseDataStore ONCE (EXTENDED 30-feature columns, superset milestones).

        Uses ``FeatureExtractor.transform_universe`` so cross-sectional features (ranks, sector/universe
        excess, beta, dollar-volume rank, ...) match training. All 10/16/20/30-feature models and all
        milestone sets are evaluated from this single store (per-model views are built lazily).
        """
        if UniverseDataStore is None or FeatureExtractor is None:
            return None

        with self._lock:
            if not force_rebuild and self._shared_store is not None:
                return self._shared_store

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
                    progress=int(5 + (i / total_t) * 20),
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
        feature_cols = list(EXTENDED_FEATURE_COLUMNS)

        store = UniverseDataStore(feature_cols=feature_cols, target_cols=target_cols)
        extractor = FeatureExtractor(
            feature_cols=feature_cols,
            milestones=superset_milestones,
            target_cols=target_cols,
        )
        if job_ctx is not None and hasattr(job_ctx, "update"):
            job_ctx.update(progress=28, message=f"Featurizing {len(raw_dfs)} tickers (cross-sectional)...")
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
        key = (id(store), tuple(milestones))
        with self._lock:
            view = self._store_views.get(key)
            if view is not None:
                return view
        sup = list(self.SUPERSET_MILESTONES)
        idxs = [sup.index(m) for m in milestones]
        view = copy.copy(store)
        view.targets = [t[:, idxs] for t in store.targets]
        view.target_cols = [f"target_ret_{m}" for m in milestones]
        with self._lock:
            self._store_views[key] = view
        return view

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
    ) -> Path:
        """Computes cache file path keyed by evaluation parameters."""
        safe_id = _sanitize_slug(run_id)
        mtime_int = int(ckpt_mtime)
        u_flag = 1 if full_universe else 0
        fname = f"{safe_id}_{mtime_int}_{window_start}_{window_end}_{queries_per_date}_{u_flag}.npz"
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
        model: torch.nn.Module,
    ) -> List[str]:
        """Determines required feature column subset for a checkpoint."""
        if hp.get("feature_cols"):
            return list(hp["feature_cols"])
        num_f = hp.get("num_features")
        if num_f is None and hasattr(model, "revin") and hasattr(model.revin, "affine_weight"):
            num_f = int(model.revin.affine_weight.shape[-1])
        if num_f == len(LEGACY_FEATURE_COLUMNS):
            return list(LEGACY_FEATURE_COLUMNS)
        if num_f == len(ISOLATED_FEATURE_COLUMNS):
            return list(ISOLATED_FEATURE_COLUMNS)
        if num_f == len(EXTENDED_FEATURE_COLUMNS):
            return list(EXTENDED_FEATURE_COLUMNS)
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
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Runs forward passes through MultiQueryMarketDataset.

        Returns (preds [N, H, Q], targets [N, H], dates [N], tickers [N]).
        """
        model = screener.model
        hp = screener.hp
        lookback = screener.lookback

        view = self._get_model_store_view(store, milestones)
        model_feature_cols = self._infer_feature_cols_for_checkpoint(hp, model)
        col_indices = [store.feature_cols.index(c) for c in model_feature_cols]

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
            seed=42,
            is_train=False,
        )
        if len(dataset) == 0:
            raise RuntimeError("Rolling evaluation dataset is empty for the requested window.")

        loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)

        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []
        all_dates: List[np.ndarray] = []
        all_tickers: List[np.ndarray] = []

        total_batches = len(loader)
        meta_lut = self._build_ckpt_meta_lut(
            store, hp, getattr(self.market_data, "config_dir", ML_STOCK_CONFIG_DIR), device
        )
        model.eval()
        with torch.no_grad():
            for b_idx, batch in enumerate(loader):
                if job_ctx is not None and hasattr(job_ctx, "update"):
                    job_ctx.update(
                        progress=0.50 + (b_idx / max(1, total_batches)) * 0.30,
                        message=f"Evaluating batch {b_idx + 1}/{total_batches}...",
                    )
                x_m = batch["x_market"].to(device)[..., col_indices]
                x_q = batch["x_queries"].to(device)[..., col_indices]
                y = batch["y"].to(device)
                mask = batch.get("key_padding_mask")
                mask = mask.to(device) if mask is not None else None
                q_mask = batch.get("query_padding_mask")
                q_mask = q_mask.to(device) if q_mask is not None else None
                meta_m = batch.get("meta_market")
                meta_m = meta_m.to(device) if meta_m is not None else None
                meta_q = batch.get("meta_queries")
                meta_q_dev = meta_q.to(device) if meta_q is not None else None

                if meta_lut is not None:
                    if meta_m is not None:
                        m_tid = meta_m[..., 0].clamp(0, meta_lut.shape[0] - 1)
                        meta_m = meta_lut[m_tid]
                        if mask is not None:
                            meta_m = meta_m.masked_fill(mask.unsqueeze(-1), 0)
                    if meta_q_dev is not None:
                        q_tid = meta_q_dev[..., 0].clamp(0, meta_lut.shape[0] - 1)
                        meta_q_dev = meta_lut[q_tid]
                        if q_mask is not None:
                            meta_q_dev = meta_q_dev.masked_fill(q_mask.unsqueeze(-1), 0)

                B, M, H = y.shape
                batch_dates = [str(d)[:10] for d in batch["date"]]
                expanded_dates = np.repeat(np.array(batch_dates, dtype=object), M)
                if meta_q is not None:
                    tick_syms = self._ticker_symbols_from_meta(store, meta_q[..., 0].numpy())
                else:
                    tick_syms = np.array([f"slot{j}" for _ in range(B) for j in range(M)], dtype=object)

                if hasattr(model, "encode_market"):
                    h_m = model.encode_market(x_m, key_padding_mask=mask, meta_market=meta_m)
                    preds = model.forward_with_market_state(
                        x_q, h_m, key_padding_mask=mask, meta_queries=meta_q_dev, query_padding_mask=q_mask
                    )
                else:
                    preds = model(x_q.reshape(B * M, x_q.shape[2], x_q.shape[3])).reshape(B, M, H, -1)

                p_flat = preds.reshape(B * M, H, -1).float().cpu().numpy()
                y_flat = y.reshape(B * M, H).float().cpu().numpy()
                if q_mask is not None and q_mask.any():
                    valid_np = (~q_mask.reshape(-1)).cpu().numpy()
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
        daily_cols = list(hp.get("daily_feature_cols", hp.get("feature_cols", FEATURE_COLUMNS)))
        hourly_cols = list(hp.get("hourly_feature_cols", HOURLY_FEATURE_COLUMNS))
        milestones = [int(m) for m in hp.get("milestones", [0, 1, 2, 3, 5])]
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

    def _compute_raw_predictions_dual(
        self,
        screener: Any,
        eval_dates: List[str],
        milestones: List[int],
        queries_per_date: int,
        full_universe: bool,
        device: torch.device,
        job_ctx: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluates a dual_1d_1h checkpoint at the EOD closing hourly bar of each trading date."""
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
            seed=42,
            is_train=False,
        )
        # Keep only the EOD closing timestamp (max UTC tau) of each trading session date
        day_last: Dict[int, int] = {}
        for tau in ds.valid_utc_timestamps:
            d = int(datetime.fromtimestamp(tau, tz=timezone.utc).strftime("%Y%m%d"))
            if tau > day_last.get(d, -1):
                day_last[d] = tau
        keep = set(day_last.values())
        ds._sample_buckets = [b for b in ds._sample_buckets if int(b[0]) in keep]
        if len(ds) == 0:
            raise RuntimeError("Dual-resolution rolling evaluation dataset is empty.")

        loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
        sym_of = {int(meta[0]): store.tickers[i] for i, meta in enumerate(store.ticker_meta)}
        meta_lut = self._build_ckpt_meta_lut(
            store, hp, getattr(self.market_data, "config_dir", ML_STOCK_CONFIG_DIR), device
        )
        P, T, D, K = [], [], [], []
        model.eval()
        with torch.no_grad():
            for batch in loader:
                g = lambda k: batch[k].to(device)  # noqa: E731
                mask_d = g("key_padding_mask")
                q_mask_d = g("query_padding_mask")
                mm_d = g("meta_market")
                mq_d = g("meta_queries")
                if meta_lut is not None:
                    mm_d = meta_lut[mm_d[..., 0].clamp(0, meta_lut.shape[0] - 1)].masked_fill(mask_d.unsqueeze(-1), 0)
                    mq_d = meta_lut[mq_d[..., 0].clamp(0, meta_lut.shape[0] - 1)].masked_fill(q_mask_d.unsqueeze(-1), 0)
                h_m = model.encode_market(
                    g("x_market_daily"), g("x_market_hourly"),
                    session_market=g("session_market"),
                    key_padding_mask=mask_d,
                    meta_market=mm_d,
                )
                preds = model.forward_with_market_state(
                    g("x_queries_daily"), g("x_queries_hourly"), h_m,
                    session_queries=g("session_queries"),
                    rem_session_frac=g("rem_session_frac"),
                    key_padding_mask=mask_d,
                    meta_queries=mq_d,
                    query_padding_mask=q_mask_d,
                )
                B, M, H, Qn = preds.shape
                valid = (~batch["query_padding_mask"].reshape(-1)).numpy()
                dates_b = np.repeat(np.array([str(x)[:10] for x in batch["date"]], dtype=object), M)
                ticks = np.array([sym_of.get(int(t), f"id{int(t)}") for t in batch["meta_queries"][..., 0].reshape(-1).numpy()], dtype=object)
                P.append(preds.reshape(B * M, H, Qn).float().cpu().numpy()[valid])
                T.append(batch["y"].reshape(B * M, H).float().numpy()[valid])
                D.append(dates_b[valid])
                K.append(ticks[valid])
        p_cat = np.sort(np.concatenate(P, axis=0), axis=-1)
        return p_cat.astype(np.float32), np.concatenate(T).astype(np.float32), np.concatenate(D), np.concatenate(K)

    @staticmethod
    def _format_per_horizon(
        metrics: Dict[str, Any],
        curves5: Dict[str, Any],
        curves10: Dict[str, Any],
        milestones: List[int],
    ) -> Dict[str, Dict[str, Any]]:
        """Formats per-horizon keys (`1d`, `2d`, ...) combining quantile metrics + Top-5/Top-10 curves."""
        out: Dict[str, Dict[str, Any]] = {}
        risk_keys = (
            "actual_return", "benchmark_return", "excess_return", "win_rate", "active_days",
            "total_days", "max_drawdown", "sharpe", "sortino", "portfolio_nav", "benchmark_nav",
        )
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
                "top5": {k: c5.get(k, [] if k.endswith("_nav") else 0.0) for k in risk_keys},
                "top10": {k: c10.get(k, [] if k.endswith("_nav") else 0.0) for k in risk_keys},
            }
            for k in risk_keys:
                if not k.endswith("_nav"):
                    entry[k] = c5.get(k, 0.0)
            out[h_key] = entry
        return out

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
    ) -> Dict[str, Any]:
        """Evaluates a single model checkpoint over the latest realized 63 trading days.

        Caches raw predictions and targets in eval_cache_dir. Computes comprehensive
        quantile metrics and NAV portfolio curves for both top_k=5 and top_k=10.
        Persists evaluation to db.save_model_evaluation if available.
        """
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

        cache_path = self._get_cache_path(
            run_id=resolved_id,
            ckpt_mtime=ckpt_mtime,
            window_start=window_start,
            window_end=window_end,
            queries_per_date=queries_per_date,
            full_universe=full_universe,
        )

        loaded_from_cache = False
        raw_preds: Optional[np.ndarray] = None
        raw_targets: Optional[np.ndarray] = None
        sample_dates: Optional[np.ndarray] = None
        sample_tickers: Optional[np.ndarray] = None

        if not force_recompute and cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as data:
                    raw_preds = data["preds"]
                    raw_targets = data["targets"]
                    sample_dates = data["dates"]
                    sample_tickers = data["tickers"] if "tickers" in data.files else None
                    milestones = [int(x) for x in data["milestones"]]
                    quantiles = [float(x) for x in data["quantiles"]]
                    loaded_from_cache = True
                    logger.debug("Loaded cached 63d predictions for %s from %s", resolved_id, cache_path)
            except Exception as e:
                logger.debug("Failed loading cache at %s: %s", cache_path, e)
                loaded_from_cache = False

        if not loaded_from_cache:
            if job_ctx and hasattr(job_ctx, "update"):
                job_ctx.update(progress=10, message=f"Loading data store for {resolved_id}...")

            if is_dual:
                raw_preds, raw_targets, sample_dates, sample_tickers = self._compute_raw_predictions_dual(
                    screener=screener,
                    eval_dates=eval_dates,
                    milestones=milestones,
                    queries_per_date=queries_per_date,
                    full_universe=full_universe,
                    device=screener.device,
                    job_ctx=job_ctx,
                )
            else:
                store = self.get_or_build_shared_universe_store(force_rebuild=False, job_ctx=job_ctx)
                if store is None:
                    raise RuntimeError("Failed to build UniverseDataStore for rolling backtester.")
                raw_preds, raw_targets, sample_dates, sample_tickers = self._compute_raw_predictions_1d(
                    screener=screener,
                    store=store,
                    eval_dates=eval_dates,
                    milestones=milestones,
                    queries_per_date=queries_per_date,
                    full_universe=full_universe,
                    device=screener.device,
                    job_ctx=job_ctx,
                )

            # Persist to disk cache
            try:
                np.savez_compressed(
                    cache_path,
                    preds=raw_preds,
                    targets=raw_targets,
                    dates=np.asarray(sample_dates, dtype=str),
                    tickers=np.asarray(sample_tickers if sample_tickers is not None else [""] * len(sample_dates), dtype=str),
                    milestones=np.array(milestones, dtype=np.int32),
                    quantiles=np.array(quantiles, dtype=np.float32),
                )
            except Exception as e:
                logger.warning("Could not save evaluation cache to %s: %s", cache_path, e)

        # Compute comprehensive metrics for top_k = 5 and top_k = 10
        metrics_top5 = compute_quantile_metrics(
            y_pred=raw_preds,
            y_true=raw_targets,
            quantiles=quantiles,
            milestones=milestones,
            dates=sample_dates,
            backtest_top_k=5,
        ) if compute_quantile_metrics is not None else {}

        curves_top5 = compute_portfolio_curve_and_risk(
            y_pred=raw_preds,
            y_true=raw_targets,
            dates=sample_dates,
            quantiles=quantiles,
            milestones=milestones,
            top_k=5,
        )

        metrics_top10 = compute_quantile_metrics(
            y_pred=raw_preds,
            y_true=raw_targets,
            quantiles=quantiles,
            milestones=milestones,
            dates=sample_dates,
            backtest_top_k=10,
        ) if compute_quantile_metrics is not None else {}

        curves_top10 = compute_portfolio_curve_and_risk(
            y_pred=raw_preds,
            y_true=raw_targets,
            dates=sample_dates,
            quantiles=quantiles,
            milestones=milestones,
            top_k=10,
        )

        per_horizon = self._format_per_horizon(metrics_top5, curves_top5, curves_top10, milestones)

        primary_h = "2d" if 2 in milestones else f"{milestones[0]}d"
        primary_curve = curves_top5.get(primary_h, {})

        eval_result: Dict[str, Any] = {
            "run_id": resolved_id,
            "checkpoint_path": str(ckpt_path),
            "ckpt_mtime": ckpt_mtime,
            "window_start": window_start,
            "window_end": window_end,
            "trading_days": trading_days,
            "queries_per_date": queries_per_date,
            "full_universe": full_universe,
            "is_strictly_oos": is_strictly_oos,
            "loaded_from_cache": loaded_from_cache,
            "milestones": milestones,
            "quantiles": quantiles,
            "metrics_top5": metrics_top5,
            "metrics_top10": metrics_top10,
            "per_horizon": per_horizon,
            "primary_horizon": primary_h,
            "equity_curves": {
                "dates": primary_curve.get("dates", []),
                "curve_dates": primary_curve.get("curve_dates", []),
                "portfolio_nav": primary_curve.get("portfolio_nav", []),
                "benchmark_nav": primary_curve.get("benchmark_nav", []),
                "horizon": primary_h,
            },
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "_raw_preds": raw_preds,
            "_raw_targets": raw_targets,
            "_dates": sample_dates,
            "_tickers": sample_tickers,
        }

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
    ) -> Dict[str, Any]:
        """Loads cached 63d predictions for members, aligns samples, optimizes weights, and evaluates."""
        member_run_ids, manual_weights = self._expand_member_run_ids(
            db=db, member_run_ids=member_run_ids, manual_weights=manual_weights
        )
        M = len(member_run_ids)
        if M == 0:
            raise ValueError("member_run_ids cannot be empty.")

        member_evals: List[Dict[str, Any]] = []
        for i, r_id in enumerate(member_run_ids):
            if job_ctx and hasattr(job_ctx, "update"):
                pct = int((i / M) * 40)
                job_ctx.update(progress=pct, message=f"Evaluating constituent {i+1}/{M} ({r_id})...")
            if precomputed_evals is not None and r_id in precomputed_evals:
                ev = precomputed_evals[r_id]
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
                )
            member_evals.append(ev)

        # Extract predictions, targets, dates, milestones
        p_raw_list = [ev["_raw_preds"] for ev in member_evals]
        t_raw_list = [ev["_raw_targets"] for ev in member_evals]
        d_raw_list = [ev["_dates"] for ev in member_evals]
        member_ms = [ev["milestones"] for ev in member_evals]
        quantiles = member_evals[0]["quantiles"]

        # Target milestones: superset of all member milestones
        all_ms = set()
        for ms in member_ms:
            all_ms.update(ms)
        target_milestones = sorted(all_ms)

        # Align on common (date, ticker) pairs across members (ticker-level alignment so that every
        # member scores exactly the same stock on the same date, regardless of sampling differences)
        key_maps: List[Dict[Tuple[str, str], int]] = []
        for ev in member_evals:
            d_arr = ev["_dates"]
            k_arr = ev.get("_tickers")
            if k_arr is None or len(k_arr) != len(d_arr) or (len(k_arr) and str(k_arr[0]) == ""):
                # Legacy cache without tickers: fall back to per-date slot index
                counters: Dict[str, int] = {}
                k_arr = []
                for d in d_arr:
                    d = str(d)[:10]
                    counters[d] = counters.get(d, -1) + 1
                    k_arr.append(f"slot{counters[d]}")
            key_maps.append({(str(d)[:10], str(k)): i for i, (d, k) in enumerate(zip(d_arr, k_arr))})

        common_keys = set(key_maps[0].keys())
        for km in key_maps[1:]:
            common_keys &= set(km.keys())
        common_sorted = sorted(common_keys)
        if not common_sorted:
            raise RuntimeError("No overlapping (date, ticker) samples found across ensemble members.")

        idx_per_member = [np.array([km[k] for k in common_sorted], dtype=np.int64) for km in key_maps]
        aligned_p = [p_raw_list[i][idx_per_member[i]] for i in range(M)]
        aligned_dates = np.array([k[0] for k in common_sorted], dtype=object)

        # Targets on the superset milestone grid: take from the first member that covers each milestone
        aligned_targets = np.full((len(common_sorted), len(target_milestones)), np.nan, dtype=np.float32)
        for j, m in enumerate(target_milestones):
            for i in range(M):
                if m in member_ms[i]:
                    aligned_targets[:, j] = t_raw_list[i][idx_per_member[i], member_ms[i].index(m)]
                    break
        valid_rows = ~np.isnan(aligned_targets).any(axis=1)
        if not valid_rows.all():
            aligned_p = [p[valid_rows] for p in aligned_p]
            aligned_targets = aligned_targets[valid_rows]
            aligned_dates = aligned_dates[valid_rows]
        if len(aligned_dates) == 0:
            raise RuntimeError("No realized targets available across ensemble members' common samples.")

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
            top_k=top_k,
            member_milestones=member_ms,
        )

        weights = opt_result["weights"]
        equal_weights = opt_result["equal_weights"]

        # Blend with optimized weights
        blended_opt, med_std_opt = blend_aligned_quantiles(
            member_preds=aligned_p,
            weights=weights,
            member_milestones=member_ms,
            target_milestones=target_milestones,
        )

        # Blend with equal weights
        blended_eq, med_std_eq = blend_aligned_quantiles(
            member_preds=aligned_p,
            weights=equal_weights,
            member_milestones=member_ms,
            target_milestones=target_milestones,
        )

        # Evaluate ensemble metrics
        ens_metrics_top5 = compute_quantile_metrics(
            y_pred=blended_opt,
            y_true=aligned_targets,
            quantiles=quantiles,
            milestones=target_milestones,
            dates=aligned_dates,
            backtest_top_k=5,
        ) if compute_quantile_metrics is not None else {}

        ens_curves_top5 = compute_portfolio_curve_and_risk(
            y_pred=blended_opt,
            y_true=aligned_targets,
            dates=aligned_dates,
            quantiles=quantiles,
            milestones=target_milestones,
            top_k=5,
        )

        ens_metrics_top10 = compute_quantile_metrics(
            y_pred=blended_opt,
            y_true=aligned_targets,
            quantiles=quantiles,
            milestones=target_milestones,
            dates=aligned_dates,
            backtest_top_k=10,
        ) if compute_quantile_metrics is not None else {}

        ens_curves_top10 = compute_portfolio_curve_and_risk(
            y_pred=blended_opt,
            y_true=aligned_targets,
            dates=aligned_dates,
            quantiles=quantiles,
            milestones=target_milestones,
            top_k=10,
        )

        eq_metrics_top5 = compute_quantile_metrics(
            y_pred=blended_eq,
            y_true=aligned_targets,
            quantiles=quantiles,
            milestones=target_milestones,
            dates=aligned_dates,
            backtest_top_k=5,
        ) if compute_quantile_metrics is not None else {}

        eq_curves_top5 = compute_portfolio_curve_and_risk(
            y_pred=blended_eq,
            y_true=aligned_targets,
            dates=aligned_dates,
            quantiles=quantiles,
            milestones=target_milestones,
            top_k=5,
        )

        ens_per_horizon = self._format_per_horizon(ens_metrics_top5, ens_curves_top5, ens_curves_top10, target_milestones)

        # Score every constituent on the SAME aligned samples (apples-to-apples lifts & curves)
        t_index = {m: j for j, m in enumerate(target_milestones)}
        common_ms = [m for m in target_milestones if all(m in ms for ms in member_ms)] or list(target_milestones)
        primary_h = "2d" if 2 in common_ms else f"{common_ms[0]}d"
        constituents: List[Dict[str, Any]] = []
        member_curves: Dict[str, Any] = {}
        member_common_ic: List[float] = []
        member_primary_alpha: List[float] = []
        for i, ev in enumerate(member_evals):
            cols = [t_index[m] for m in member_ms[i]]
            m_targets = aligned_targets[:, cols]
            m_met = compute_quantile_metrics(
                y_pred=aligned_p[i], y_true=m_targets, quantiles=quantiles,
                milestones=member_ms[i], dates=aligned_dates, backtest_top_k=5,
            ) if compute_quantile_metrics is not None else {}
            m_curves = compute_portfolio_curve_and_risk(
                y_pred=aligned_p[i], y_true=m_targets, dates=aligned_dates,
                quantiles=quantiles, milestones=member_ms[i], top_k=5,
            )
            ic_common = float(np.mean([m_met.get(f"ic_h{member_ms[i].index(m) + 1}", 0.0) for m in common_ms]))
            alpha_primary = float(m_curves.get(primary_h, {}).get("excess_return", 0.0))
            member_common_ic.append(ic_common)
            member_primary_alpha.append(alpha_primary)
            res_tag = "dual_1d_1h" if 0 in member_ms[i] else "1d"
            m_prim = m_curves.get(primary_h, {})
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
                "excess_return": alpha_primary,
                "excess_return_primary": alpha_primary,
                "sharpe": float(m_prim.get("sharpe", 0.0)),
                "sharpe_primary": float(m_prim.get("sharpe", 0.0)),
                "max_drawdown": float(m_prim.get("max_drawdown", 0.0)),
                "own_window_ic_median": float(ev["metrics_top5"].get("ic_median", 0.0)),
            })
            mh = primary_h if primary_h in m_curves else f"{member_ms[i][0]}d"
            m_curve_obj = m_curves.get(mh, {})
            member_curves[ev["run_id"]] = {
                "name": ev["run_id"],
                "nav": m_curve_obj.get("portfolio_nav", []),
                "portfolio_nav": m_curve_obj.get("portfolio_nav", []),
                "dates": m_curve_obj.get("curve_dates") or m_curve_obj.get("dates", []),
                "horizon": mh,
                "weight": weights[i],
            }

        ens_ic_common = float(np.mean([ens_metrics_top5.get(f"ic_h{t_index[m] + 1}", 0.0) for m in common_ms]))
        ic_lift_vs_best_single = round(ens_ic_common - max(member_common_ic), 5)
        ens_alpha = float(ens_curves_top5.get(primary_h, {}).get("excess_return", 0.0))
        alpha_lift_vs_best_single = round(ens_alpha - max(member_primary_alpha), 5)

        primary_ens_curve = ens_curves_top5.get(primary_h, {})
        primary_eq_curve = eq_curves_top5.get(primary_h, {})
        curve_dates = primary_ens_curve.get("curve_dates") or primary_ens_curve.get("dates", [])

        equity_curves = {
            "dates": curve_dates,
            "curve_dates": curve_dates,
            "ensemble_nav": primary_ens_curve.get("portfolio_nav", []),
            "equal_nav": primary_eq_curve.get("portfolio_nav", []),
            "benchmark_nav": primary_ens_curve.get("benchmark_nav", []),
            "ensemble_blend": {
                "portfolio_nav": primary_ens_curve.get("portfolio_nav", []),
                "benchmark_nav": primary_ens_curve.get("benchmark_nav", []),
                "dates": curve_dates,
                "actual_return": primary_ens_curve.get("actual_return", 0.0),
                "excess_return": primary_ens_curve.get("excess_return", 0.0),
                "sharpe": primary_ens_curve.get("sharpe", 0.0),
                "max_drawdown": primary_ens_curve.get("max_drawdown", 0.0),
            },
            "equal_weight": {
                "portfolio_nav": primary_eq_curve.get("portfolio_nav", []),
                "dates": primary_eq_curve.get("curve_dates") or primary_eq_curve.get("dates", curve_dates),
                "actual_return": primary_eq_curve.get("actual_return", 0.0),
                "excess_return": primary_eq_curve.get("excess_return", 0.0),
                "sharpe": primary_eq_curve.get("sharpe", 0.0),
                "max_drawdown": primary_eq_curve.get("max_drawdown", 0.0),
            },
            "horizon": primary_h,
            "members": member_curves,
            "constituents": member_curves,
        }

        # Check OOS status
        all_oos = all(ev["is_strictly_oos"] for ev in member_evals)
        weights_map = {ev["run_id"]: weights[i] for i, ev in enumerate(member_evals)}

        raw_oos = dict(opt_result.get("oos_metrics") or {})
        if "ic_median" in raw_oos and "ic" not in raw_oos:
            raw_oos["ic"] = raw_oos["ic_median"]
        # Attach primary horizon backtest stats on OOS metrics if present
        p_idx_1 = (target_milestones.index(int(primary_h[:-1])) + 1) if primary_h[:-1].isdigit() and int(primary_h[:-1]) in target_milestones else 1
        raw_oos.setdefault("actual_return", raw_oos.get(f"backtest_actual_return_h{p_idx_1}"))
        raw_oos.setdefault("excess_return", raw_oos.get(f"backtest_excess_return_h{p_idx_1}"))

        ensemble_metrics_flat = {
            **ens_metrics_top5,
            "ic": ens_metrics_top5.get("ic_median"),
            "actual_return": primary_ens_curve.get("actual_return", 0.0),
            "excess_return": primary_ens_curve.get("excess_return", 0.0),
            "sharpe": primary_ens_curve.get("sharpe", 0.0),
            "sortino": primary_ens_curve.get("sortino", 0.0),
            "max_drawdown": primary_ens_curve.get("max_drawdown", 0.0),
            "win_rate": primary_ens_curve.get("win_rate", 0.0),
        }
        equal_metrics_flat = {
            **eq_metrics_top5,
            "ic": eq_metrics_top5.get("ic_median"),
            "actual_return": primary_eq_curve.get("actual_return", 0.0),
            "excess_return": primary_eq_curve.get("excess_return", 0.0),
            "sharpe": primary_eq_curve.get("sharpe", 0.0),
            "sortino": primary_eq_curve.get("sortino", 0.0),
            "max_drawdown": primary_eq_curve.get("max_drawdown", 0.0),
            "win_rate": primary_eq_curve.get("win_rate", 0.0),
        }

        ensemble_result: Dict[str, Any] = {
            "config_id": (save_config or {}).get("config_id") or f"ens_{hashlib.md5(str(sorted(member_run_ids)).encode()).hexdigest()[:8]}",
            "name": (save_config or {}).get("name") or f"Ensemble ({M} models)",
            "member_run_ids": [ev["run_id"] for ev in member_evals],
            "optimizer_mode": optimizer_mode,
            "weights": weights,
            "weights_map": weights_map,
            "equal_weights": equal_weights,
            "window_start": member_evals[0]["window_start"],
            "window_end": member_evals[0]["window_end"],
            "trading_days": trading_days,
            "queries_per_date": queries_per_date,
            "n_aligned_samples": int(len(aligned_dates)),
            "primary_horizon": primary_h,
            "is_strictly_oos": all_oos,
            "milestones": target_milestones,
            "quantiles": quantiles,
            "ensemble_metrics": ensemble_metrics_flat,
            "ensemble_metrics_top5": ens_metrics_top5,
            "ensemble_metrics_top10": ens_metrics_top10,
            "equal_metrics": equal_metrics_flat,
            "equal_metrics_top5": eq_metrics_top5,
            "per_horizon": ens_per_horizon,
            "backtest": {
                "top5": {h: {k: v for k, v in d["top5"].items() if not k.endswith("_nav")} for h, d in ens_per_horizon.items()},
                "top10": {h: {k: v for k, v in d["top10"].items() if not k.endswith("_nav")} for h, d in ens_per_horizon.items()},
            },
            "constituents": constituents,
            "equity_curves": equity_curves,
            "delta_ic": ic_lift_vs_best_single,
            "ic_lift_vs_best_single": ic_lift_vs_best_single,
            "alpha_lift_vs_best_single": alpha_lift_vs_best_single,
            "oos_metrics": raw_oos,
            "fold_weights": opt_result.get("fold_weights", []),
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }

        if save_config and db is not None:
            self._persist_ensemble(db, ensemble_result, save_config, member_evals, top_k)

        if job_ctx and hasattr(job_ctx, "update"):
            job_ctx.update(progress=1.0, message="Ensemble evaluation complete.")

        return ensemble_result

    # =====================================================================
    # Persistence helpers (aligned with StockAppDatabase v4 schema)
    # =====================================================================

    @staticmethod
    def _flatten_eval_metrics(m5: Dict[str, Any], m10: Dict[str, Any], per_horizon: Dict[str, Any]) -> Dict[str, Any]:
        """Builds the `metrics` payload stored in model_evaluations (flat + per_horizon + backtest)."""
        prim_h = "2d" if "2d" in per_horizon else (next(iter(per_horizon.keys()), "1d"))
        prim_data = per_horizon.get(prim_h, {})
        return sanitize_for_json({
            **{k: v for k, v in m5.items()},
            "ic": m5.get("ic_median"),
            "test_ic": m5.get("ic_median"),
            "test_dir_acc": m5.get("directional_accuracy"),
            "test_mae": m5.get("mae_median"),
            "test_calib_mae": m5.get("calibration_mae"),
            "primary_horizon": prim_h,
            "actual_return": prim_data.get("actual_return"),
            "excess_return": prim_data.get("excess_return"),
            "sharpe": prim_data.get("sharpe"),
            "sortino": prim_data.get("sortino"),
            "max_drawdown": prim_data.get("max_drawdown"),
            "win_rate": prim_data.get("win_rate"),
            "per_horizon": {
                h: {k: v for k, v in d.items() if k not in ("top5", "top10")}
                for h, d in per_horizon.items()
            },
            "backtest": {
                "top5": {h: d.get("top5") and {k: v for k, v in d["top5"].items() if not k.endswith("_nav")}
                         for h, d in per_horizon.items()},
                "top10": {h: d.get("top10") and {k: v for k, v in d["top10"].items() if not k.endswith("_nav")}
                          for h, d in per_horizon.items()},
                "horizons": {h: d.get("top5") and {k: v for k, v in d["top5"].items() if not k.endswith("_nav")}
                             for h, d in per_horizon.items()},
            },
            "metrics_top10": m10,
        })

    def _persist_single_evaluation(self, db: Any, ev: Dict[str, Any], top_k: int) -> None:
        fn = getattr(db, "save_model_evaluation", None) if db is not None else None
        if not callable(fn):
            return
        curves = {
            "primary": ev["equity_curves"],
            "per_horizon": {
                h: {
                    "top5": {"portfolio_nav": d["top5"]["portfolio_nav"], "benchmark_nav": d["top5"]["benchmark_nav"]},
                    "top10": {"portfolio_nav": d["top10"]["portfolio_nav"], "benchmark_nav": d["top10"]["benchmark_nav"]},
                }
                for h, d in ev["per_horizon"].items()
            },
        }
        try:
            fn(
                config_id=ev["run_id"],
                kind="single",
                window_start=ev["window_start"],
                window_end=ev["window_end"],
                trading_days=ev["trading_days"],
                queries_per_date=ev["queries_per_date"],
                top_k=top_k,
                is_strictly_oos=ev["is_strictly_oos"],
                metrics=self._flatten_eval_metrics(ev["metrics_top5"], ev["metrics_top10"], ev["per_horizon"]),
                equity_curves=sanitize_for_json(curves),
                members_snapshot=None,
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
                prim_h = ens.get("primary_horizon", "2d")
                prim_data = ens.get("per_horizon", {}).get(prim_h, {})
                bt_with_horizons = {
                    **ens["backtest"],
                    "horizons": ens["backtest"].get("top5", {}),
                }
                metrics = sanitize_for_json({
                    **ens["ensemble_metrics_top5"],
                    "ic": ens["ensemble_metrics_top5"].get("ic_median"),
                    "test_ic": ens["ensemble_metrics_top5"].get("ic_median"),
                    "test_dir_acc": ens["ensemble_metrics_top5"].get("directional_accuracy"),
                    "test_mae": ens["ensemble_metrics_top5"].get("mae_median"),
                    "test_calib_mae": ens["ensemble_metrics_top5"].get("calibration_mae"),
                    "primary_horizon": prim_h,
                    "actual_return": prim_data.get("actual_return"),
                    "excess_return": prim_data.get("excess_return"),
                    "sharpe": prim_data.get("sharpe"),
                    "sortino": prim_data.get("sortino"),
                    "max_drawdown": prim_data.get("max_drawdown"),
                    "win_rate": prim_data.get("win_rate"),
                    "per_horizon": ens["per_horizon"],
                    "backtest": bt_with_horizons,
                    "metrics_top10": ens["ensemble_metrics_top10"],
                    "equal_metrics": ens.get("equal_metrics", ens["equal_metrics_top5"]),
                    "delta_ic": ens["ic_lift_vs_best_single"],
                    "ic_lift_vs_best_single": ens["ic_lift_vs_best_single"],
                    "alpha_lift_vs_best_single": ens["alpha_lift_vs_best_single"],
                    "oos_metrics": ens["oos_metrics"],
                    "fold_weights": ens["fold_weights"],
                    "weights": ens["weights"],
                })
                ev_fn(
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
                )
            except Exception as exc:
                logger.warning("Failed saving ensemble evaluation %s: %s", ens["config_id"], exc)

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
    ) -> Dict[str, Any]:
        """Evaluates a mixed list of single checkpoint run_ids and saved ensemble config_ids.

        Deduplicates constituent checkpoints across requested single models and ensembles so
        each checkpoint is evaluated at most once, builds the shared UniverseDataStore once,
        and isolates per-model errors unless every requested model fails.
        """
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

        # Deduplicated union of directly requested checkpoints + constituent checkpoints of requested ensembles
        unique_ckpt_ids: List[str] = list(requested_singles)
        for cfg in requested_ensembles:
            expanded_members, _ = self._expand_member_run_ids(db, self._cfg_member_ids(cfg))
            for m_id in expanded_members:
                if m_id not in unique_ckpt_ids:
                    unique_ckpt_ids.append(m_id)

        total_steps = max(1, len(unique_ckpt_ids) + len(requested_ensembles))

        # Pre-build shared 1d UniverseDataStore once if any valid 1d checkpoint is involved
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
                    force_recompute=False,
                    job_ctx=None,
                    precomputed_evals=precomputed_evals,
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
    ) -> Dict[str, Any]:
        """Re-evaluates every saved ensemble config + designated/available checkpoints.

        The shared UniverseDataStore is built ONCE; each unique checkpoint is evaluated once (its raw
        predictions cached to disk), then every saved ensemble is recomputed from those cached
        predictions and persisted. ``run_ids`` optionally restricts the checkpoints evaluated.
        """
        def _update(pct: int, msg: str) -> None:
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
        _update(2, f"Building shared universe store once for {len(unique_ids)} checkpoints...")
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
            _update(int(30 + (idx / max(1, total_steps)) * 55), f"Retesting checkpoint {idx + 1}/{len(unique_ids)} ({r_id})...")
            try:
                ev = self.evaluate_single_model(
                    db=db, run_id=r_id, trading_days=trading_days, queries_per_date=queries_per_date,
                    full_universe=full_universe, top_k=top_k, force_recompute=force_recompute, job_ctx=None,
                )
                single_results[r_id] = ev
            except Exception as exc:
                if exc.__class__.__name__ == "JobCancelledError":
                    raise
                logger.warning("Error evaluating checkpoint %s during retest: %s", r_id, exc)
                errors[r_id] = str(exc)

        ensemble_results: List[Dict[str, Any]] = []
        for idx, cfg in enumerate(saved_configs):
            _update(int(85 + (idx / max(1, len(saved_configs))) * 13), f"Retesting ensemble {idx + 1}/{len(saved_configs)} ({cfg.get('name')})...")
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
                    force_recompute=False,  # member predictions were just recomputed above
                    job_ctx=None,
                )
                ensemble_results.append(ens_ev)
            except Exception as exc:
                if exc.__class__.__name__ == "JobCancelledError":
                    raise
                logger.warning("Error evaluating ensemble %s during retest: %s", cfg.get("name"), exc)
                errors[cfg.get("config_id", "?")] = str(exc)

        _update(100, "Retest completed.")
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
