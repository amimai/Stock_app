"""Market data service for Stock_app.

Manages data loading, caching, parquet ticker discovery, bar serialization,
and cross-sectional market context pool construction.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import math
from pathlib import Path
import re
import sys
import threading
import time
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
from screen import load_universe_metadata  # noqa: E402
from src.data_loader import YahooParquetDataLoader  # noqa: E402
from src.features import (  # noqa: E402
    CROSS_SECTIONAL_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    FeatureExtractor,
)
from src.run_manager import filter_completed_daily_bars  # noqa: E402
from src.universe import UniverseManager  # noqa: E402


def load_cached_market_context_pool(
    loader: YahooParquetDataLoader,
    target_ticker: str,
    lookback: int,
    fe: FeatureExtractor,
    max_pool_size: int = 150,
    as_of_utc: Optional[Any] = None,
    allow_partial_daily: bool = False,
) -> List[Tuple[str, np.ndarray]]:
    """Loads a pool of candidate cross-sectional stock windows from disk for market context."""
    pool: List[Tuple[str, np.ndarray]] = []
    target_sym = target_ticker.upper().strip()
    stored = loader.list_stored_tickers(interval="1d")

    # Prioritize key anchors
    anchors = ["SPY", "QQQ", "IWM", "DIA", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]
    candidate_tickers = [sym for sym in anchors if sym in stored and sym != target_sym]

    # Add other stored tickers
    rng = np.random.default_rng(42)
    remaining = [sym for sym in stored if sym not in candidate_tickers and sym != target_sym]
    if remaining:
        shuffled = rng.permutation(remaining).tolist()
        candidate_tickers.extend(shuffled)

    active_cols = fe.feature_cols
    for sym in candidate_tickers[:max_pool_size]:
        df = loader.load(ticker=sym, interval="1d", auto_fetch=False)
        df, _ = filter_completed_daily_bars(
            sym, df, as_of_utc=as_of_utc, allow_partial_daily=allow_partial_daily
        )
        if df is None or df.empty or len(df) < lookback:
            continue
        feat_df = fe.transform(df, include_targets=False)
        valid_mask = feat_df[active_cols].notna().all(axis=1)
        clean = feat_df.loc[valid_mask]
        if len(clean) >= lookback:
            arr = clean.iloc[-lookback:][active_cols].values.astype(np.float32)
            pool.append((sym, arr))

    return pool

# Point ML_stock default config dirs to absolute paths
ml_universe.DEFAULT_CONFIG_DIR = ML_STOCK_CONFIG_DIR
ml_metadata.DEFAULT_CONFIG_DIR = ML_STOCK_CONFIG_DIR

logger = logging.getLogger(__name__)

VALID_INTERVALS: frozenset[str] = frozenset({"1d", "1h"})

# Allows valid Yahoo Finance symbols:
#   AAPL, V, BRK-B, BRK.B, ^GSPC, ^VIX, 0005.HK, 005930.KS, BTC-USD,
#   EURUSD=X, CL=F, DX-Y.NYB, 000001.SS, PE&OLES.MX, M&M.NS
# Rejects: empty, "/", "\", "..", "&&", leading/trailing "." or "&", NUL, whitespace, globs.
_VALID_TICKER_RE = re.compile(
    r"^(?:\^[A-Z0-9][A-Z0-9.\-=&]{0,30}|[A-Z0-9][A-Z0-9.\-=&]{0,31})$"
)
_VALID_UNIVERSE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def validate_ticker(ticker: str) -> str:
    """Validates and normalizes a ticker symbol, rejecting path-traversal characters."""
    sym = str(ticker or "").strip().upper()
    if (
        not sym
        or ".." in sym
        or "&&" in sym
        or "/" in sym
        or "\\" in sym
        or "\x00" in sym
        or sym.endswith(".")
        or sym.endswith("&")
        or not _VALID_TICKER_RE.fullmatch(sym)
    ):
        raise ValueError(f"Invalid ticker symbol: '{ticker}'")
    return sym


def validate_interval(
    interval: str,
    *,
    allow_auto: bool = False,
    allow_both: bool = False,
) -> str:
    """Validates a market data interval against the allowed whitelist."""
    clean = str(interval or "").strip().lower()
    allowed = set(VALID_INTERVALS)
    if allow_auto:
        allowed.add("auto")
    if allow_both:
        allowed.add("both")
    if clean not in allowed:
        raise ValueError(
            f"Invalid interval '{interval}'. Allowed values: {sorted(allowed)}."
        )
    return clean


def validate_universe_name(name: str) -> str:
    """Rejects path-traversal sequences in universe identifiers."""
    clean = str(name or "").strip()
    if not clean or ".." in clean or "/" in clean or "\\" in clean or "\x00" in clean:
        raise ValueError(f"Path traversal detected in universe name: '{name}'")
    return clean

DEFAULT_FX_TO_USD: Dict[str, float] = {
    "USD": 1.0,
    "GBP": 1.27,
    "GBp": 0.0127,
    "EUR": 1.06,
    "CHF": 1.13,
    "JPY": 0.0066,
    "KRW": 0.00072,
    "HKD": 0.128,
    "AUD": 0.65,
    "CAD": 0.71,
    "CNH": 0.14,
}

_FX_CACHE_TTL_SECONDS: float = 600.0
_fx_cache: Dict[Path, Tuple[float, Dict[str, float]]] = {}
_fx_lock = threading.Lock()


def invalidate_fx_cache(data_dir: Optional[Path] = None) -> None:
    """Clears cached FX rates for a specific data_dir, or all entries when None."""
    with _fx_lock:
        if data_dir is None:
            _fx_cache.clear()
        else:
            _fx_cache.pop(data_dir.resolve(), None)


def get_fx_to_usd_rates(
    data_dir: Optional[Path] = None,
    force_refresh: bool = False,
) -> Dict[str, float]:
    """Reads latest close from cached FX Parquet files with 10-minute in-memory caching."""
    d_dir = (data_dir or ML_STOCK_DATA_DIR).resolve()
    now = time.time()
    with _fx_lock:
        entry = _fx_cache.get(d_dir)
        if not force_refresh and entry is not None:
            cached_ts, cached_rates = entry
            if now - cached_ts < _FX_CACHE_TTL_SECONDS:
                return dict(cached_rates)

    rates = dict(DEFAULT_FX_TO_USD)

    fx_files = {
        "EURUSD=X": ("EUR", False),
        "GBPUSD=X": ("GBP", False),
        "JPY=X": ("JPY", True),
        "KRW=X": ("KRW", True),
        "CHF=X": ("CHF", True),
        "HKD=X": ("HKD", True),
        "AUDUSD=X": ("AUD", False),
        "CAD=X": ("CAD", True),
        "CNH=X": ("CNH", True),
    }

    for pair, (ccy, invert) in fx_files.items():
        cand_files = [
            d_dir / f"{pair}.parquet",
            d_dir / "1d" / f"{pair}.parquet",
        ]
        found_file = next((f for f in cand_files if f.exists()), None)
        if found_file:
            try:
                df = pd.read_parquet(found_file)
                if not df.empty and "Close" in df.columns:
                    c_valid = df["Close"].dropna()
                    if not c_valid.empty:
                        last_c = float(c_valid.iloc[-1])
                        if math.isfinite(last_c) and last_c > 0:
                            rate = (1.0 / last_c) if invert else last_c
                            rates[ccy] = rate
                            if ccy == "GBP":
                                rates["GBp"] = rate / 100.0
            except Exception:
                pass

    with _fx_lock:
        _fx_cache[d_dir] = (now, dict(rates))

    return dict(rates)


def infer_ticker_currency(ticker: str) -> str:
    """Infers ticker currency code from symbol suffix."""
    sym = (ticker or "").upper().strip()
    if sym.endswith(".L"):
        return "GBp"
    if sym.endswith(".T"):
        return "JPY"
    if sym.endswith(".KS"):
        return "KRW"
    if sym.endswith(".HK"):
        return "HKD"
    if sym.endswith(".SW"):
        return "CHF"
    if any(sym.endswith(sfx) for sfx in (".DE", ".PA", ".AS", ".MC", ".MI", ".FI")):
        return "EUR"
    return "USD"


def compute_ticker_quant_stats(
    df: pd.DataFrame,
    ticker: str,
    fx_rates: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Computes FX-normalized price, 20d median ADV ($ USD), and 20d realized volatility."""
    ccy = infer_ticker_currency(ticker)
    rates = fx_rates or get_fx_to_usd_rates()
    rate = float(rates.get(ccy, 1.0))

    if df is None or df.empty:
        return {
            "currency": ccy,
            "fx_to_usd": rate,
            "price_usd": 0.0,
            "adv_20d_usd": 0.0,
            "realized_vol_20d": 0.0,
        }

    close_col = "Close" if "Close" in df.columns else df.columns[0]
    valid_close = df[close_col].dropna()
    last_close = float(valid_close.iloc[-1]) if not valid_close.empty else 0.0
    price_usd = round(last_close * rate, 4)

    adv_20d_usd = 0.0
    if "Volume" in df.columns:
        valid_df = df.dropna(subset=[close_col, "Volume"])
        tail_20 = valid_df.iloc[-20:]
        if not tail_20.empty:
            dollar_vol = tail_20[close_col] * tail_20["Volume"]
            med_vol = float(dollar_vol.median())
            if math.isfinite(med_vol):
                adv_20d_usd = round(med_vol * rate, 2)

    realized_vol_20d = 0.0
    if len(valid_close) >= 2:
        tail_21 = valid_close.iloc[-21:]
        log_rets = np.log(tail_21 / tail_21.shift(1)).dropna()
        if len(log_rets) >= 1:
            std_vol = float(log_rets.std())
            if math.isfinite(std_vol):
                realized_vol_20d = round(std_vol, 6)

    return {
        "currency": ccy,
        "fx_to_usd": rate,
        "price_usd": price_usd,
        "adv_20d_usd": adv_20d_usd,
        "realized_vol_20d": realized_vol_20d,
    }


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
        self._raw_pool_dfs_cache: Dict[
            Tuple[str, int], Dict[str, pd.DataFrame]
        ] = {}
        self._raw_pool_pool_size_cache: Dict[Tuple[str, int], int] = {}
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
            matches = [
                (cached_tail, dfs)
                for (iv, cached_tail), dfs in self._raw_pool_dfs_cache.items()
                if iv == "1d"
            ]
            if not matches:
                return None
            matches.sort(key=lambda item: item[0], reverse=True)
            return matches[0][1]

    @_legacy_raw_pool_dfs_cache.setter
    def _legacy_raw_pool_dfs_cache(
        self, val: Optional[Dict[str, pd.DataFrame]]
    ) -> None:
        with self._lock:
            to_remove = [k for k in self._raw_pool_dfs_cache if k[0] == "1d"]
            for k in to_remove:
                self._raw_pool_dfs_cache.pop(k, None)
            if val is not None:
                inferred_tail = max(
                    (len(df) for df in val.values() if df is not None),
                    default=0,
                )
                self._raw_pool_dfs_cache[("1d", inferred_tail)] = val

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
            self._raw_pool_pool_size_cache.clear()
            self._legacy_pool_slot = None
        invalidate_fx_cache(self.data_dir)

    def get_fx_to_usd_rates(self, force_refresh: bool = False) -> Dict[str, float]:
        """Returns FX conversion rates to USD with in-memory caching."""
        return get_fx_to_usd_rates(data_dir=self.data_dir, force_refresh=force_refresh)

    def infer_ticker_currency(self, ticker: str) -> str:
        """Infers currency for a given ticker."""
        return infer_ticker_currency(ticker)

    def compute_ticker_quant_stats(
        self,
        df: pd.DataFrame,
        ticker: str,
        fx_rates: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Computes FX-normalized price, 20d ADV ($ USD), and 20d realized volatility."""
        rates = fx_rates or self.get_fx_to_usd_rates()
        return compute_ticker_quant_stats(df, ticker, fx_rates=rates)

    def list_universe_catalog(self, db: Optional[Any] = None) -> Dict[str, Any]:
        """Dynamically discovers all universe configurations in config_dir and presets."""
        universes: List[Dict[str, Any]] = []
        if self.config_dir.exists():
            for f in sorted(self.config_dir.glob("*.json")):
                u_id = f.stem.lower()
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                    tickers = data.get("tickers", [])
                    desc = data.get("description", u_id)
                    universes.append(
                        {
                            "id": u_id,
                            "name": desc,
                            "description": desc,
                            "count": len(tickers),
                            "tickers": tickers,
                        }
                    )
                except Exception as exc:
                    logger.debug("Failed reading universe config %s: %s", f, exc)

        shortlist_tickers: List[str] = []
        if db is not None and hasattr(db, "list_shortlist"):
            try:
                shortlist_tickers = [
                    str(it["ticker"]).strip().upper()
                    for it in db.list_shortlist()
                    if it.get("ticker")
                ]
            except Exception:
                shortlist_tickers = []

        presets = [
            {
                "id": "global_all",
                "name": "Global All",
                "description": "All tradable equities & indexes across US, European, and Asian markets",
                "universes": [
                    "sp500", "nasdaq100", "us_extended", "ftse100", "dax40",
                    "cac40", "smi20", "euro_leaders", "nikkei225", "kospi200",
                    "hangseng", "etf_proxies", "indexes",
                ],
            },
            {
                "id": "shortlist",
                "name": "My Shortlist",
                "description": "Pinned shortlist stocks saved in Stock_app",
                "universes": ["shortlist"],
                "count": len(shortlist_tickers),
                "tickers": shortlist_tickers,
            },
            {
                "id": "us_core",
                "name": "US Core",
                "description": "S&P 500 & Nasdaq 100",
                "universes": ["sp500", "nasdaq100"],
            },
            {
                "id": "us_broad",
                "name": "US Broad",
                "description": "S&P 500, Nasdaq 100, & US Extended",
                "universes": ["sp500", "nasdaq100", "us_extended"],
            },
            {
                "id": "europe",
                "name": "Europe",
                "description": "FTSE 100, DAX 40, CAC 40, SMI 20, & Euro Leaders",
                "universes": ["ftse100", "dax40", "cac40", "smi20", "euro_leaders"],
            },
            {
                "id": "asia",
                "name": "Asia",
                "description": "Nikkei 225, KOSPI 200, & Hang Seng",
                "universes": ["nikkei225", "kospi200", "hangseng"],
            },
            {
                "id": "etfs_and_indexes",
                "name": "ETFs & Indexes",
                "description": "ETF proxies and global market benchmark indexes",
                "universes": ["etf_proxies", "indexes"],
            },
        ]

        list_fn = getattr(self.loader, "list_stored_tickers", None)
        stored_1d = list_fn(interval="1d") if callable(list_fn) else []
        stored_1h = list_fn(interval="1h") if callable(list_fn) else []

        return {
            "universes": universes,
            "presets": presets,
            "counts": {
                "1d": len(stored_1d),
                "1h": len(stored_1h),
                "shortlist": len(shortlist_tickers),
            },
        }

    def resolve_universe_selection(
        self,
        universes: str | List[str],
        interval: str = "1d",
        db: Optional[Any] = None,
    ) -> List[str]:
        """Resolves 'all' / 'global_all', 'shortlist', any preset ID, or comma-separated list into deduplicated sorted tickers."""
        validate_interval(interval, allow_auto=True)
        config_dir_resolved = self.config_dir.resolve()
        preset_map = {
            "global_all": [
                "sp500", "nasdaq100", "us_extended", "ftse100", "dax40",
                "cac40", "smi20", "euro_leaders", "nikkei225", "kospi200",
                "hangseng", "etf_proxies", "indexes",
            ],
            "all": [
                "sp500", "nasdaq100", "us_extended", "ftse100", "dax40",
                "cac40", "smi20", "euro_leaders", "nikkei225", "kospi200",
                "hangseng", "etf_proxies", "indexes",
            ],
            "us_core": ["sp500", "nasdaq100"],
            "us_broad": ["sp500", "nasdaq100", "us_extended"],
            "europe": ["ftse100", "dax40", "cac40", "smi20", "euro_leaders"],
            "asia": ["nikkei225", "kospi200", "hangseng"],
            "etfs_and_indexes": ["etf_proxies", "indexes"],
        }

        u_list: List[str] = []
        if isinstance(universes, str):
            raw = universes.strip()
            if "," in raw:
                u_list = [item.strip() for item in raw.split(",") if item.strip()]
            else:
                u_list = [raw]
        elif isinstance(universes, (list, tuple, set)):
            u_list = [str(item).strip() for item in universes if str(item).strip()]
        else:
            u_list = ["all"]

        expanded_universes: List[str] = []
        for item in u_list:
            clean_item = str(item).strip()
            lower_item = clean_item.lower()
            if lower_item in preset_map:
                expanded_universes.extend(preset_map[lower_item])
            else:
                expanded_universes.append(clean_item)

        selected_tickers: set[str] = set()
        shortlist_requested = False
        for u_name in expanded_universes:
            u_clean = validate_universe_name(u_name)
            u_lower = u_clean.lower()
            if u_lower == "shortlist":
                shortlist_requested = True
                if db is not None and hasattr(db, "list_shortlist"):
                    for it in db.list_shortlist():
                        raw_sym = it.get("ticker")
                        if not raw_sym or not str(raw_sym).strip():
                            continue
                        try:
                            selected_tickers.add(validate_ticker(str(raw_sym)))
                        except ValueError as exc:
                            logger.debug("Skipping invalid shortlist ticker %r: %s", raw_sym, exc)
                continue

            loaded_from_universe = False
            if _VALID_UNIVERSE_ID_RE.fullmatch(u_lower):
                u_file = (self.config_dir / f"{u_lower}.json").resolve()
                if not u_file.is_relative_to(config_dir_resolved):
                    raise ValueError(f"Path traversal detected in universe name: '{u_name}'")
                if u_file.is_file():
                    try:
                        data = json.loads(u_file.read_text(encoding="utf-8"))
                        for t in data.get("tickers", []):
                            if t and str(t).strip():
                                selected_tickers.add(validate_ticker(str(t)))
                        loaded_from_universe = True
                    except ValueError:
                        raise
                    except Exception:
                        pass
                else:
                    mgr_tickers = None
                    try:
                        mgr_tickers = self.universe_mgr.load_universe_tickers(u_lower)
                    except Exception:
                        mgr_tickers = None
                    if mgr_tickers:
                        for t in mgr_tickers:
                            selected_tickers.add(validate_ticker(str(t)))
                        loaded_from_universe = True

            if not loaded_from_universe:
                selected_tickers.add(validate_ticker(u_clean))

        if shortlist_requested and not selected_tickers:
            raise ValueError(
                "Shortlist is empty. Add stocks to your Shortlist (★) before running a Shortlist screen."
            )

        return sorted(list(selected_tickers))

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
        sector: str = "all",
        tickers: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Searches tickers stored in Parquet cache matching query, universe, sector, and ticker filters."""
        interval = validate_interval(interval)
        if limit <= 0:
            return []

        list_fn = getattr(self.loader, "list_stored_tickers", None)
        stored = list_fn(interval=interval) if callable(list_fn) else []
        stored_set = set(stored)

        if tickers is not None:
            allowed_tickers = {
                str(t or "").strip().upper()
                for t in tickers
                if str(t or "").strip()
            }
            stored_set = {s for s in stored_set if s.upper() in allowed_tickers}
            if not stored_set:
                return []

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
        s_filter = (sector or "all").strip().lower()

        matches: List[Tuple[int, str, Dict[str, Any]]] = []
        for sym in sorted(stored_set):
            info = self.get_ticker_info(sym)
            if u_filter and u_filter != "all" and info["universe"].lower() != u_filter:
                continue
            if s_filter and s_filter != "all" and info["sector"].lower() != s_filter:
                continue
            if q:
                name_upper = info["name"].upper()
                sec_upper = info["sector"].upper()
                if q not in sym and q not in name_upper and q not in sec_upper:
                    continue
                rank = 0 if sym == q else (1 if sym.startswith(q) else 2)
                matches.append((rank, sym, info))
            else:
                matches.append((0, sym, info))
                if len(matches) >= limit:
                    break

        if q:
            matches.sort(key=lambda item: (item[0], item[1]))
            matches = matches[:limit]

        results: List[Dict[str, Any]] = []
        for _, sym, info in matches:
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
        return results

    def update_cached_data(
        self,
        tickers: List[str],
        interval: str = "1d",
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Delegates cache updates strictly to ML_stock's YahooParquetDataLoader."""
        interval = validate_interval(interval, allow_both=True)
        cleaned = [validate_ticker(t) for t in tickers if t and str(t).strip()]
        if not cleaned:
            raise ValueError("No ticker symbols provided for cache update.")

        self.invalidate_caches()

        if interval == "both":
            res_1d = self.update_cached_data(
                cleaned, interval="1d", force_refresh=force_refresh
            )
            res_1h = self.update_cached_data(
                cleaned, interval="1h", force_refresh=force_refresh
            )
            up_1d = res_1d.get("updated", [])
            up_1h = res_1h.get("updated", [])
            all_updated = sorted(list(set(up_1d).union(set(up_1h))))
            return {
                "interval": "both",
                "requested": len(cleaned),
                "updated_count": len(all_updated),
                "updated": all_updated,
                "summary_1d": res_1d,
                "summary_1h": res_1h,
            }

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
        interval = validate_interval(interval)
        target_sym = (
            validate_ticker(target_sym)
            if (target_sym and str(target_sym).strip())
            else ""
        )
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
        interval = validate_interval(interval)
        req_min_bars = max(1, int(min_bars))
        req_tail_bars = max(req_min_bars, int(tail_bars))
        req_pool_size = len(candidates)
        min_required_pool = min(32, req_pool_size)

        with self._lock:
            matching_entries = sorted(
                (
                    (cached_tail, dfs)
                    for (iv, cached_tail), dfs in self._raw_pool_dfs_cache.items()
                    if iv == interval and cached_tail >= req_tail_bars
                ),
                key=lambda item: item[0],
            )
            for cached_tail, cached_dfs in matching_entries:
                cached_pool_size = self._raw_pool_pool_size_cache.get(
                    (interval, cached_tail), len(cached_dfs)
                )
                if cached_pool_size < req_pool_size:
                    continue
                if cached_tail == req_tail_bars:
                    eligible = {
                        sym: df
                        for sym, df in cached_dfs.items()
                        if df is not None and len(df) >= req_min_bars
                    }
                else:
                    eligible = {
                        sym: (
                            df.iloc[-req_tail_bars:]
                            if len(df) > req_tail_bars
                            else df
                        )
                        for sym, df in cached_dfs.items()
                        if df is not None and len(df) >= req_min_bars
                    }
                if len(eligible) >= min_required_pool:
                    return eligible

        raw_dfs: Dict[str, pd.DataFrame] = {}

        def _load_one(sym: str) -> Tuple[str, Optional[pd.DataFrame]]:
            try:
                df_c = self.loader.load(ticker=sym, interval=interval, auto_fetch=False)
                if interval == "1d" and df_c is not None and not df_c.empty:
                    df_c, _ = filter_completed_daily_bars(
                        sym, df_c, allow_partial_daily=False
                    )
                if df_c is not None and not df_c.empty and len(df_c) >= req_min_bars:
                    return sym, (
                        df_c.iloc[-req_tail_bars:]
                        if len(df_c) > req_tail_bars
                        else df_c
                    )
            except Exception:
                pass
            return sym, None

        with ThreadPoolExecutor(max_workers=8) as executor:
            for sym, df_c in executor.map(_load_one, candidates):
                if df_c is not None:
                    raw_dfs[sym] = df_c

        with self._lock:
            if raw_dfs:
                has_larger_superset = any(
                    iv == interval
                    and cached_tail > req_tail_bars
                    and len(dfs) >= min_required_pool
                    and self._raw_pool_pool_size_cache.get((iv, cached_tail), len(dfs)) >= req_pool_size
                    for (iv, cached_tail), dfs in self._raw_pool_dfs_cache.items()
                )
                existing_same_size = self._raw_pool_pool_size_cache.get(
                    (interval, req_tail_bars), 0
                )
                if not has_larger_superset and req_pool_size >= existing_same_size:
                    smaller_keys = [
                        k
                        for k in self._raw_pool_dfs_cache
                        if k[0] == interval
                        and k[1] < req_tail_bars
                        and self._raw_pool_pool_size_cache.get(k, len(self._raw_pool_dfs_cache[k])) <= req_pool_size
                    ]
                    for k in smaller_keys:
                        self._raw_pool_dfs_cache.pop(k, None)
                        self._raw_pool_pool_size_cache.pop(k, None)
                    self._raw_pool_dfs_cache[(interval, req_tail_bars)] = raw_dfs
                    self._raw_pool_pool_size_cache[(interval, req_tail_bars)] = req_pool_size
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
        interval = validate_interval(interval)
        target_sym = (
            validate_ticker(target_ticker)
            if (target_ticker and str(target_ticker).strip())
            else ""
        )
        active_cols = list(getattr(fe, "feature_cols", []))
        cache_key = (interval, tuple(active_cols))
        tail_bars = max(220, lookback + 60)
        pool_fetch_size = max_pool_size + (1 if target_sym else 0)

        with self._lock:
            cached_pool = self._market_pool_cache.get(cache_key)
            if not as_of_date and cached_pool is not None and len(cached_pool) > 0:
                if cached_pool[0][1].shape == (lookback, len(active_cols)):
                    return [
                        item for item in cached_pool if item[0] != target_sym
                    ][:max_pool_size]

        candidates = self.get_candidate_pool_tickers(
            "", max_pool_size=pool_fetch_size, interval=interval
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

            if target_sym and target_eval_df is not None and not target_eval_df.empty:
                panel_raw[target_sym] = (
                    target_eval_df.iloc[-tail_bars:]
                    if len(target_eval_df) > tail_bars
                    else target_eval_df
                )

            if len(panel_raw) > 1:
                meta_reg = ml_metadata.StockMetadataRegistry(config_dir=self.config_dir)
                feat_dfs = fe.transform_universe(
                    panel_raw, include_targets=False, meta_registry=meta_reg
                )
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
                return [item for item in pool if item[0] != target_sym][:max_pool_size]

        if not as_of_date and interval == "1d":
            loaded_pool = load_cached_market_context_pool(
                loader=self.loader,
                target_ticker="",
                lookback=lookback,
                fe=fe,
                max_pool_size=pool_fetch_size,
            )
            with self._lock:
                self._market_pool_cache[cache_key] = loaded_pool
            return [
                item for item in loaded_pool if item[0] != target_sym
            ][:max_pool_size]

        pool_iso: List[Tuple[str, np.ndarray]] = []
        for sym in candidates:
            if sym == target_sym:
                continue
            if len(pool_iso) >= max_pool_size:
                break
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
        interval = validate_interval(interval)
        sym = validate_ticker(ticker)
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
                cand_feat = cached_feat[sym]
                if (
                    cand_feat is not None
                    and not cand_feat.empty
                    and not eval_df.empty
                    and cand_feat.index[-1] == eval_df.index[-1]
                    and (
                        "Close" not in cand_feat.columns
                        or "Close" not in eval_df.columns
                        or abs(float(cand_feat["Close"].iloc[-1]) - float(eval_df["Close"].iloc[-1])) <= 1e-6
                    )
                ):
                    feat_df = cand_feat
            if (feat_df is None or feat_df.empty) and has_cs:
                tail_bars = max(220, lookback + 60)
                candidates = self.get_candidate_pool_tickers(
                    "", max_pool_size=min(80, pool_target_size), interval=interval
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
                    meta_reg = ml_metadata.StockMetadataRegistry(config_dir=self.config_dir)
                    feat_dfs = fe.transform_universe(
                        panel_raw, include_targets=False, meta_registry=meta_reg
                    )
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
        """Loads OHLCV bars, calculates bar and daily change, and enriches historical predictions."""
        sym = validate_ticker(ticker)
        interval = validate_interval(interval)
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

        # Check if 1h parquet exists
        has_1h_data = False
        try:
            p_1h = self.loader.get_file_path(sym, interval="1h")
            has_1h_data = bool(p_1h and p_1h.exists())
        except Exception:
            cand_1h = (self.data_dir / "1h" / f"{sym}.parquet").resolve()
            has_1h_data = cand_1h.is_relative_to(self.data_dir.resolve()) and cand_1h.is_file()

        # Load 1d df for quant stats and daily prediction enrichment if interval == "1h"
        df_1d = df if interval == "1d" else pd.DataFrame()
        if interval != "1d":
            try:
                df_1d = self.loader.load(ticker=sym, interval="1d", auto_fetch=False)
            except Exception:
                df_1d = pd.DataFrame()

        quant_df = df_1d if (not df_1d.empty) else df
        q_stats = self.compute_ticker_quant_stats(quant_df, ticker=sym)

        raw_preds: List[Dict[str, Any]] = []
        if db is not None and hasattr(db, "get_stock_predictions"):
            try:
                raw_preds = db.get_stock_predictions(
                    sym, limit=200, model_run=model_run
                )
            except Exception:
                raw_preds = []

        enriched_preds = []
        for p in raw_preds:
            p_unit = (
                p.get("horizon_unit")
                or (
                    p.get("cone", {}).get("horizon_unit")
                    if isinstance(p.get("cone"), dict)
                    else "d"
                )
                or "d"
            )
            target_df = df_1d if (p_unit == "d" and not df_1d.empty) else df
            enriched_preds.append(enrich_prediction_with_realized(p, target_df))

        latest_bar = bars[-1] if bars else None
        prev_bar = bars[-2] if len(bars) >= 2 else None
        bar_change_pct = None
        if (
            latest_bar
            and prev_bar
            and math.isfinite(latest_bar["close"])
            and math.isfinite(prev_bar["close"])
            and prev_bar["close"] > 0
        ):
            bar_change_pct = round(
                (latest_bar["close"] - prev_bar["close"]) / prev_bar["close"], 6
            )

        if interval == "1d":
            day_change_pct = bar_change_pct
        else:
            day_change_pct = None
            if df_1d is not None and not df_1d.empty:
                close_col_1d = "Close" if "Close" in df_1d.columns else df_1d.columns[0]
                closes_1d = pd.to_numeric(df_1d[close_col_1d], errors="coerce").dropna()
                closes_1d = closes_1d[np.isfinite(closes_1d.values)]
                if len(closes_1d) >= 2:
                    prev_1d = float(closes_1d.iloc[-2])
                    latest_1d = float(closes_1d.iloc[-1])
                    if prev_1d > 0:
                        day_change_pct = round((latest_1d - prev_1d) / prev_1d, 6)

        return {
            **info,
            "in_parquet": not df.empty,
            "parquet_metadata": parquet_meta,
            "has_1h_data": has_1h_data,
            "currency": q_stats["currency"],
            "price_usd": q_stats["price_usd"],
            "adv_20d_usd": q_stats["adv_20d_usd"],
            "realized_vol_20d": q_stats["realized_vol_20d"],
            "interval": interval,
            "latest_bar": latest_bar,
            "bar_change_pct": bar_change_pct,
            "day_change_pct": day_change_pct,
            "bars": bars,
            "predictions": enriched_preds,
        }


def list_universe_catalog(
    config_dir: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    db: Optional[Any] = None,
) -> Dict[str, Any]:
    """Module-level helper to list the universe catalog."""
    md = MarketDataService(config_dir=config_dir, data_dir=data_dir)
    return md.list_universe_catalog(db=db)


def resolve_universe_selection(
    universes: str | List[str],
    interval: str = "1d",
    config_dir: Optional[Path] = None,
    db: Optional[Any] = None,
) -> List[str]:
    """Module-level helper to resolve universe selection to tickers."""
    md = MarketDataService(config_dir=config_dir)
    return md.resolve_universe_selection(universes=universes, interval=interval, db=db)

