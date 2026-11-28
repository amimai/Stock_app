"""Market data service for Stock_app.

Manages data loading, caching, parquet ticker discovery, bar serialization,
and cross-sectional market context pool construction.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import math
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from stock_app.cones import (
    enrich_prediction_with_realized,
    to_iso_timestamp,
    to_yyyy_mm_dd,
)
from stock_app.config import (
    ML_STOCK_CONFIG_DIR,
    ML_STOCK_DATA_DIR,
    ML_STOCK_DIR,
)

# Ensure ML_stock is importable without modifying its repository
if str(ML_STOCK_DIR) not in sys.path:
    sys.path.insert(0, str(ML_STOCK_DIR))

import src.metadata as ml_metadata  # noqa: E402
import src.universe as ml_universe  # noqa: E402
from predict import load_cached_market_context_pool  # noqa: E402
from screen import load_universe_metadata  # noqa: E402
from src.data_loader import YahooParquetDataLoader  # noqa: E402
from src.features import (  # noqa: E402
    CROSS_SECTIONAL_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    FeatureExtractor,
)
from src.universe import UniverseManager  # noqa: E402

# Point ML_stock default config dirs to absolute paths
ml_universe.DEFAULT_CONFIG_DIR = ML_STOCK_CONFIG_DIR
ml_metadata.DEFAULT_CONFIG_DIR = ML_STOCK_CONFIG_DIR

logger = logging.getLogger(__name__)


class MarketDataService:
    """Provides thread-safe market data access, parquet lookups, and feature caching."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        config_dir: Optional[Path] = None,
    ) -> None:
        self.data_dir: Path = (data_dir or ML_STOCK_DATA_DIR).resolve()
        self.config_dir: Path = (config_dir or ML_STOCK_CONFIG_DIR).resolve()

        self.loader: YahooParquetDataLoader = YahooParquetDataLoader(
            data_dir=self.data_dir
        )
        self.universe_mgr: UniverseManager = UniverseManager(
            config_dir=self.config_dir
        )
        self.meta_lookup: Dict[str, Dict[str, str]] = load_universe_metadata(
            self.config_dir
        )

        self._lock = threading.RLock()
        self._market_pool_cache: Dict[
            Tuple[str, Tuple[str, ...]], List[Tuple[str, np.ndarray]]
        ] = {}
        self._featurized_pool_cache: Dict[
            Tuple[str, Tuple[str, ...]], Dict[str, pd.DataFrame]
        ] = {}
        self._raw_pool_dfs_cache: Dict[str, Dict[str, pd.DataFrame]] = {}
        self._legacy_pool_slot: Optional[List[Tuple[str, np.ndarray]]] = None

    @property
    def _legacy_market_pool_cache(self) -> Optional[List[Tuple[str, np.ndarray]]]:
        with self._lock:
            if self._legacy_pool_slot is not None:
                return self._legacy_pool_slot
            for v in self._market_pool_cache.values():
                return v
            return None

    @_legacy_market_pool_cache.setter
    def _legacy_market_pool_cache(
        self, val: Optional[List[Tuple[str, np.ndarray]]]
    ) -> None:
        with self._lock:
            self._legacy_pool_slot = val
            if val is None or len(val) == 0:
                self._market_pool_cache.clear()
            else:
                self._market_pool_cache[("1d", ())] = val

    @property
    def _legacy_raw_pool_dfs_cache(self) -> Optional[Dict[str, pd.DataFrame]]:
        with self._lock:
            return self._raw_pool_dfs_cache.get("1d")

    @_legacy_raw_pool_dfs_cache.setter
    def _legacy_raw_pool_dfs_cache(
        self, val: Optional[Dict[str, pd.DataFrame]]
    ) -> None:
        with self._lock:
            if val is None:
                self._raw_pool_dfs_cache.pop("1d", None)
            else:
                self._raw_pool_dfs_cache["1d"] = val

    @property
    def _legacy_featurized_pool_cache(
        self,
    ) -> Optional[Tuple[Tuple[str, ...], Dict[str, pd.DataFrame]]]:
        with self._lock:
            for (interval, cols), dfs in self._featurized_pool_cache.items():
                if interval == "1d":
                    return (cols, dfs)
            return None

    @_legacy_featurized_pool_cache.setter
    def _legacy_featurized_pool_cache(
        self, val: Optional[Tuple[Tuple[str, ...], Dict[str, pd.DataFrame]]]
    ) -> None:
        with self._lock:
            if val is None:
                to_remove = [k for k in self._featurized_pool_cache if k[0] == "1d"]
                for k in to_remove:
                    self._featurized_pool_cache.pop(k, None)
            else:
                cols, dfs = val
                self._featurized_pool_cache[("1d", cols)] = dfs

    def invalidate_caches(self) -> None:
        """Clears all in-memory market context pools and feature caches."""
        with self._lock:
            self._market_pool_cache.clear()
            self._featurized_pool_cache.clear()
            self._raw_pool_dfs_cache.clear()
            self._legacy_pool_slot = None

    def get_ticker_info(self, ticker: str) -> Dict[str, Any]:
        """Looks up company name, sector, universe, and index flag."""
        sym = ticker.upper().strip()
        meta = self.meta_lookup.get(sym, {})
        return {
            "ticker": sym,
            "name": meta.get("name", sym),
            "sector": meta.get(
                "sector", "Aggregate Index" if sym.startswith("^") else "Equities"
            ),
            "universe": meta.get(
                "universe", "indexes" if sym.startswith("^") else "custom"
            ),
            "is_index": sym.startswith("^") or meta.get("universe") == "indexes",
        }

    def search_parquet_tickers(
        self,
        db: Any,
        query: str = "",
        universe: str = "all",
        limit: int = 100,
        interval: str = "1d",
    ) -> List[Dict[str, Any]]:
        """Searches tickers stored in Parquet cache matching query and universe filters."""
        list_fn = getattr(self.loader, "list_stored_tickers", None)
        stored = list_fn(interval=interval) if callable(list_fn) else []
        stored_set = set(stored)

        tracked_map: Dict[str, Dict[str, Any]] = {}
        if db is not None and hasattr(db, "get_tracked_stocks"):
            try:
                tracked_map = {
                    item["ticker"]: item for item in db.get_tracked_stocks()
                }
            except Exception:
                tracked_map = {}

        q = query.strip().upper()
        u_filter = universe.strip().lower()

        results: List[Dict[str, Any]] = []
        for sym in sorted(stored_set):
            info = self.get_ticker_info(sym)
            if u_filter and u_filter != "all" and info["universe"].lower() != u_filter:
                continue
            if q:
                name_upper = info["name"].upper()
                sec_upper = info["sector"].upper()
                if q not in sym and q not in name_upper and q not in sec_upper:
                    continue

            t_stat = tracked_map.get(sym)
            results.append(
                {
                    **info,
                    "in_parquet": True,
                    "has_predictions": t_stat is not None,
                    "total_predictions": t_stat["total_predictions"] if t_stat else 0,
                    "screen_hit_count": t_stat["screen_hit_count"] if t_stat else 0,
                    "latest_anchor_date": t_stat["latest_anchor_date"] if t_stat else None,
                }
            )
            if len(results) >= limit:
                break

        if q:
            results.sort(
                key=lambda x: (
                    0 if x["ticker"] == q else (1 if x["ticker"].startswith(q) else 2),
                    x["ticker"],
                )
            )
        return results

    def update_cached_data(
        self,
        tickers: List[str],
        interval: str = "1d",
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Delegates cache updates strictly to ML_stock's YahooParquetDataLoader."""
        cleaned = [t.upper().strip() for t in tickers if t and t.strip()]
        if not cleaned:
            raise ValueError("No ticker symbols provided for cache update.")

        self.invalidate_caches()

        if len(cleaned) == 1:
            sym = cleaned[0]
            df = self.loader.fetch_and_save(
                ticker=sym, interval=interval, force_refresh=force_refresh
            )
            meta = (
                self.loader.get_metadata(sym, interval=interval)
                if not df.empty
                else {}
            )
            return {
                "updated": [sym] if not df.empty else [],
                "rows": len(df),
                "metadata": meta,
            }

        dfs = self.loader.fetch_multiple(
            tickers=cleaned, interval=interval, force_refresh=force_refresh
        )
        updated = [k for k, v in dfs.items() if v is not None and not v.empty]
        return {
            "requested": len(cleaned),
            "updated_count": len(updated),
            "updated": updated,
        }

    def serialize_ohlcv_bars(
        self,
        df: pd.DataFrame,
        bars_limit: int = 320,
        interval: str = "1d",
    ) -> List[Dict[str, Any]]:
        """Vectorized OHLCV extraction replacing df.iterrows() for peak JSON throughput."""
        if df is None or df.empty:
            return []

        close_c = "Close" if "Close" in df.columns else df.columns[0]
        valid_df = df.dropna(subset=[close_c])
        if valid_df.empty:
            return []

        sub_df = valid_df.iloc[-bars_limit:] if bars_limit > 0 else valid_df
        n_rows = len(sub_df)
        if n_rows == 0:
            return []

        close_s = sub_df[close_c].astype(float)
        open_s = sub_df["Open"].astype(float) if "Open" in sub_df.columns else close_s
        open_s = open_s.fillna(close_s)

        high_s = sub_df["High"].astype(float) if "High" in sub_df.columns else close_s
        max_oc = np.maximum(open_s.values, close_s.values)
        high_s = high_s.fillna(pd.Series(max_oc, index=sub_df.index))

        low_s = sub_df["Low"].astype(float) if "Low" in sub_df.columns else close_s
        min_oc = np.minimum(open_s.values, close_s.values)
        low_s = low_s.fillna(pd.Series(min_oc, index=sub_df.index))

        if "Volume" in sub_df.columns:
            vol_s = sub_df["Volume"].astype(float).fillna(0.0)
            vol_raw = vol_s.values
            vol_vals = np.where(np.isfinite(vol_raw), vol_raw, 0.0).astype(int)
        else:
            vol_vals = np.zeros(n_rows, dtype=int)

        dates = [to_yyyy_mm_dd(ts) for ts in sub_df.index]
        include_ts = (interval != "1d")
        timestamps = (
            [to_iso_timestamp(ts) for ts in sub_df.index] if include_ts else None
        )

        open_vals = np.round(open_s.values, 4)
        high_vals = np.round(high_s.values, 4)
        low_vals = np.round(low_s.values, 4)
        close_vals = np.round(close_s.values, 4)

        bars: List[Dict[str, Any]] = []
        for i in range(n_rows):
            bar: Dict[str, Any] = {
                "date": dates[i],
                "open": float(open_vals[i]),
                "high": float(high_vals[i]),
                "low": float(low_vals[i]),
                "close": float(close_vals[i]),
                "volume": int(vol_vals[i]),
            }
            if timestamps is not None:
                bar["timestamp"] = timestamps[i]
            bars.append(bar)

        return bars

    def get_candidate_pool_tickers(
        self,
        target_sym: str,
        max_pool_size: int = 260,
        interval: str = "1d",
    ) -> List[str]:
        """Selects candidate ticker pool prioritizing anchor names + deterministic shuffle."""
        list_fn = getattr(self.loader, "list_stored_tickers", None)
        stored = list_fn(interval=interval) if callable(list_fn) else []
        if not stored:
            return []
        stored_set = set(stored)
        anchors = [
            "SPY", "QQQ", "IWM", "DIA", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
            "META", "TSLA", "BRK-B", "JPM", "LLY", "AVGO", "V", "XOM", "UNH", "MA", "HD",
            "^GSPC", "^NDX", "^DJI", "^VIX",
        ]
        candidates = [s for s in anchors if s in stored_set and s != target_sym]
        rng = np.random.default_rng(42)
        rem = [s for s in stored if s not in candidates and s != target_sym]
        if rem:
            candidates.extend(rng.permutation(rem).tolist())
        return candidates[:max_pool_size]

    def _load_raw_pool_dfs(
        self,
        candidates: List[str],
        min_bars: int = 60,
        tail_bars: int = 220,
        interval: str = "1d",
    ) -> Dict[str, pd.DataFrame]:
        """Loads and caches raw OHLCV tail DataFrames for candidate market tickers."""
        with self._lock:
            cached_dfs = self._raw_pool_dfs_cache.get(interval)
            if cached_dfs is not None and len(cached_dfs) >= min(32, len(candidates)):
                return cached_dfs

        raw_dfs: Dict[str, pd.DataFrame] = {}

        def _load_one(sym: str) -> Tuple[str, Optional[pd.DataFrame]]:
            try:
                df_c = self.loader.load(ticker=sym, interval=interval, auto_fetch=False)
                if df_c is not None and not df_c.empty and len(df_c) >= min_bars:
                    return sym, (df_c.iloc[-tail_bars:] if len(df_c) > tail_bars else df_c)
            except Exception:
                pass
            return sym, None

        with ThreadPoolExecutor(max_workers=8) as executor:
            for sym, df_c in executor.map(_load_one, candidates):
                if df_c is not None:
                    raw_dfs[sym] = df_c

        with self._lock:
            if raw_dfs:
                self._raw_pool_dfs_cache[interval] = raw_dfs
        return raw_dfs

    def load_market_pool_as_of(
        self,
        target_ticker: str,
        lookback: int,
        fe: Any,
        as_of_date: Optional[str] = None,
        max_pool_size: int = 260,
        target_eval_df: Optional[pd.DataFrame] = None,
        interval: str = "1d",
    ) -> List[Tuple[str, np.ndarray]]:
        """Loads market context pool with cross-sectional support, optionally sliced to as_of_date."""
        target_sym = target_ticker.upper().strip()
        active_cols = list(getattr(fe, "feature_cols", []))
        cache_key = (interval, tuple(active_cols))
        tail_bars = max(220, lookback + 60)

        with self._lock:
            cached_pool = self._market_pool_cache.get(cache_key)
            if not as_of_date and cached_pool is not None and len(cached_pool) > 0:
                if cached_pool[0][1].shape == (lookback, len(active_cols)):
                    return [item for item in cached_pool if item[0] != target_sym]

        candidates = self.get_candidate_pool_tickers(
            target_sym, max_pool_size=max_pool_size, interval=interval
        )
        if not candidates:
            return []

        has_cs = any(col in active_cols for col in CROSS_SECTIONAL_FEATURE_COLUMNS)

        if has_cs:
            base_raw = self._load_raw_pool_dfs(
                candidates,
                min_bars=lookback,
                tail_bars=tail_bars if not as_of_date else 4000,
                interval=interval,
            )
            panel_raw: Dict[str, pd.DataFrame] = {}
            filter_fn = getattr(self.loader, "_filter_date_range", None)
            for sym, df_c in base_raw.items():
                if as_of_date:
                    df_sliced = (
                        filter_fn(df_c, start=None, end=as_of_date)
                        if callable(filter_fn)
                        else df_c.loc[:as_of_date]
                    )
                else:
                    df_sliced = df_c
                if not df_sliced.empty and len(df_sliced) >= lookback:
                    panel_raw[sym] = (
                        df_sliced.iloc[-tail_bars:]
                        if len(df_sliced) > tail_bars
                        else df_sliced
                    )

            if target_eval_df is not None and not target_eval_df.empty:
                panel_raw[target_sym] = (
                    target_eval_df.iloc[-tail_bars:]
                    if len(target_eval_df) > tail_bars
                    else target_eval_df
                )

            if len(panel_raw) > 1:
                feat_dfs = fe.transform_universe(panel_raw, include_targets=False)
                with self._lock:
                    if not as_of_date:
                        self._featurized_pool_cache[cache_key] = feat_dfs

                pool: List[Tuple[str, np.ndarray]] = []
                for sym in candidates:
                    f_df = feat_dfs.get(sym)
                    if f_df is None or f_df.empty:
                        continue
                    clean_c = f_df.dropna(subset=active_cols)
                    if len(clean_c) >= lookback:
                        arr = clean_c.iloc[-lookback:][active_cols].values.astype(np.float32)
                        pool.append((sym, arr))

                with self._lock:
                    if not as_of_date:
                        self._market_pool_cache[cache_key] = pool
                return [item for item in pool if item[0] != target_sym]

        if not as_of_date and interval == "1d":
            loaded_pool = load_cached_market_context_pool(
                loader=self.loader,
                target_ticker=target_sym,
                lookback=lookback,
                fe=fe,
                max_pool_size=max_pool_size,
            )
            with self._lock:
                self._market_pool_cache[cache_key] = loaded_pool
            return [item for item in loaded_pool if item[0] != target_sym]

        pool_iso: List[Tuple[str, np.ndarray]] = []
        for sym in candidates[:max_pool_size]:
            try:
                df_c = self.loader.load(
                    ticker=sym, interval=interval, end=as_of_date, auto_fetch=False
                )
                if df_c.empty or len(df_c) < lookback:
                    continue
                feat_c = fe.transform(df_c, include_targets=False)
                clean_c = feat_c.dropna(subset=active_cols)
                if len(clean_c) >= lookback:
                    arr = clean_c.iloc[-lookback:][active_cols].values.astype(np.float32)
                    pool_iso.append((sym, arr))
            except Exception:
                continue
        return pool_iso

    def prepare_target_features(
        self,
        ticker: str,
        eval_df: pd.DataFrame,
        feature_cols: List[str],
        lookback: int,
        is_market_query: bool,
        market_context_size: int,
        as_of_date: Optional[str] = None,
        interval: str = "1d",
    ) -> Tuple[pd.DataFrame, List[Tuple[str, np.ndarray]]]:
        """Computes features for target ticker and loads market context pool."""
        sym = ticker.upper().strip()
        fe = FeatureExtractor(feature_cols=feature_cols)
        has_cs = any(col in feature_cols for col in CROSS_SECTIONAL_FEATURE_COLUMNS)
        pool_target_size = max(140, market_context_size + 32)
        cache_key = (interval, tuple(feature_cols))

        market_pool: List[Tuple[str, np.ndarray]] = []
        feat_df: Optional[pd.DataFrame] = None

        if is_market_query or has_cs:
            market_pool = self.load_market_pool_as_of(
                target_ticker=sym,
                lookback=lookback,
                fe=fe,
                as_of_date=as_of_date,
                max_pool_size=pool_target_size,
                target_eval_df=eval_df,
                interval=interval,
            )
            with self._lock:
                cached_feat = self._featurized_pool_cache.get(cache_key)
            if (
                not as_of_date
                and cached_feat is not None
                and sym in cached_feat
            ):
                feat_df = cached_feat[sym]
            elif has_cs:
                tail_bars = max(220, lookback + 60)
                candidates = self.get_candidate_pool_tickers(
                    sym, max_pool_size=min(80, pool_target_size), interval=interval
                )
                base_raw = self._load_raw_pool_dfs(
                    candidates,
                    min_bars=lookback,
                    tail_bars=tail_bars if not as_of_date else 4000,
                    interval=interval,
                )
                panel_raw: Dict[str, pd.DataFrame] = {}
                filter_fn = getattr(self.loader, "_filter_date_range", None)
                for c_sym, df_c in list(base_raw.items())[:80]:
                    df_s = (
                        filter_fn(df_c, start=None, end=as_of_date)
                        if as_of_date and callable(filter_fn)
                        else (df_c.loc[:as_of_date] if as_of_date else df_c)
                    )
                    if not df_s.empty and len(df_s) >= lookback:
                        panel_raw[c_sym] = (
                            df_s.iloc[-tail_bars:] if len(df_s) > tail_bars else df_s
                        )
                panel_raw[sym] = (
                    eval_df.iloc[-tail_bars:] if len(eval_df) > tail_bars else eval_df
                )
                if len(panel_raw) > 1:
                    feat_dfs = fe.transform_universe(panel_raw, include_targets=False)
                    feat_df = feat_dfs.get(sym)

        if feat_df is None or feat_df.empty:
            bench_df = None
            if has_cs:
                try:
                    bench_df = self.loader.load(
                        ticker="SPY", interval=interval, end=as_of_date, auto_fetch=False
                    )
                except Exception:
                    bench_df = None
            feat_df = fe.transform(eval_df, include_targets=False, benchmark_df=bench_df)

        return feat_df, market_pool

    def get_stock_detail(
        self,
        db: Any,
        ticker: str,
        bars_limit: int = 320,
        auto_fetch: bool = False,
        model_run: Optional[str] = None,
        interval: str = "1d",
    ) -> Dict[str, Any]:
        """Loads OHLCV bars, calculates day change, and enriches historical predictions."""
        sym = ticker.upper().strip()
        info = self.get_ticker_info(sym)

        df = pd.DataFrame()
        parquet_meta: Dict[str, Any] = {}
        try:
            df = self.loader.load(ticker=sym, interval=interval, auto_fetch=auto_fetch)
            parquet_meta = self.loader.get_metadata(ticker=sym, interval=interval)
        except FileNotFoundError:
            if auto_fetch:
                df = self.loader.fetch_and_save(ticker=sym, interval=interval)
                if not df.empty:
                    parquet_meta = self.loader.get_metadata(ticker=sym, interval=interval)

        bars = self.serialize_ohlcv_bars(df, bars_limit=bars_limit, interval=interval)

        raw_preds: List[Dict[str, Any]] = []
        if db is not None and hasattr(db, "get_stock_predictions"):
            try:
                raw_preds = db.get_stock_predictions(
                    sym, limit=200, model_run=model_run
                )
            except Exception:
                raw_preds = []

        enriched_preds = [
            enrich_prediction_with_realized(p, df) for p in raw_preds
        ]

        latest_bar = bars[-1] if bars else None
        prev_bar = bars[-2] if len(bars) >= 2 else None
        day_change_pct = None
        if latest_bar and prev_bar and prev_bar["close"] > 0:
            day_change_pct = round(
                (latest_bar["close"] - prev_bar["close"]) / prev_bar["close"], 6
            )

        return {
            **info,
            "in_parquet": not df.empty,
            "parquet_metadata": parquet_meta,
            "latest_bar": latest_bar,
            "day_change_pct": day_change_pct,
            "bars": bars,
            "predictions": enriched_preds,
        }
