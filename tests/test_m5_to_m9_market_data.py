"""Unit tests for Medium fixes M5, M6, M7, M8, and M9 (backend) in stock_app/market_data.py."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional
import unittest
from unittest.mock import patch

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import numpy as np
import pandas as pd

from stock_app.market_data import (
    CROSS_SECTIONAL_FEATURE_COLUMNS,
    DEFAULT_FX_TO_USD,
    FEATURE_COLUMNS,
    FeatureExtractor,
    MarketDataService,
    compute_ticker_quant_stats,
    get_fx_to_usd_rates,
    invalidate_fx_cache,
)


def _write_fx_parquet(directory: Path, pair: str, close_values: List[float]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    idx = pd.date_range("2025-01-01", periods=len(close_values), freq="B")
    df = pd.DataFrame({"Close": close_values}, index=idx)
    df.to_parquet(directory / f"{pair}.parquet")


def _make_ohlcv(
    n_bars: int,
    seed: int,
    start: str = "2022-01-03",
    freq: str = "B",
    closes: Optional[List[float]] = None,
) -> pd.DataFrame:
    if closes is not None:
        idx = pd.date_range(start=start, periods=len(closes), freq=freq)
        close = np.array(closes, dtype=float)
        return pd.DataFrame(
            {
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": np.full(len(closes), 1_000_000.0),
            },
            index=idx,
        )
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=n_bars, freq=freq)
    rets = rng.normal(loc=0.0005 + (seed % 7 - 3) * 0.0003, scale=0.015, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = close * (1.0 + rng.normal(0.0, 0.003, size=n_bars))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.005, size=n_bars)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.005, size=n_bars)))
    vol = rng.integers(500_000, 5_000_000, size=n_bars).astype(float)
    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


class _FakeLoader:
    def __init__(self, data_by_interval: Dict[str, Dict[str, pd.DataFrame]]) -> None:
        self._data = data_by_interval
        self.load_calls: List[tuple[str, str, Optional[str]]] = []

    def list_stored_tickers(self, interval: str = "1d") -> List[str]:
        return sorted(self._data.get(interval, {}).keys())

    def load(
        self,
        ticker: str,
        interval: str = "1d",
        start: Optional[str] = None,
        end: Optional[str] = None,
        auto_fetch: bool = False,
    ) -> pd.DataFrame:
        self.load_calls.append((ticker, interval, end))
        df = self._data.get(interval, {}).get(ticker)
        if df is None:
            raise FileNotFoundError(f"No parquet for {ticker} ({interval})")
        if end is not None:
            return self._filter_date_range(df, start=start, end=end)
        return df.copy()

    def get_metadata(self, ticker: str, interval: str = "1d") -> Dict[str, Any]:
        return {"ticker": ticker, "interval": interval}

    def get_file_path(self, ticker: str, interval: str = "1d") -> Optional[Path]:
        return None

    @staticmethod
    def _filter_date_range(
        df: pd.DataFrame, start: Optional[str] = None, end: Optional[str] = None
    ) -> pd.DataFrame:
        out = df
        if start is not None:
            out = out.loc[out.index >= pd.Timestamp(start)]
        if end is not None:
            out = out.loc[out.index <= pd.Timestamp(end)]
        return out


class TestM5FxInversionAndHkd(unittest.TestCase):
    """M5: Unconditional FX inversion across parity and HKD=X pair support."""

    def setUp(self) -> None:
        invalidate_fx_cache()

    def tearDown(self) -> None:
        invalidate_fx_cache()

    def test_chf_across_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for close_val in (0.88, 1.05, 1.00):
                _write_fx_parquet(d, "CHF=X", [close_val])
                rates = get_fx_to_usd_rates(data_dir=d, force_refresh=True)
                self.assertAlmostEqual(rates["CHF"], 1.0 / close_val, places=6)

    def test_cad_and_cnh_across_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_fx_parquet(d, "CAD=X", [0.95])
            _write_fx_parquet(d, "CNH=X", [0.90])
            rates = get_fx_to_usd_rates(data_dir=d, force_refresh=True)
            self.assertAlmostEqual(rates["CAD"], 1.0 / 0.95, places=6)
            self.assertAlmostEqual(rates["CNH"], 1.0 / 0.90, places=6)

            _write_fx_parquet(d, "CAD=X", [1.38])
            rates2 = get_fx_to_usd_rates(data_dir=d, force_refresh=True)
            self.assertAlmostEqual(rates2["CAD"], 1.0 / 1.38, places=6)

    def test_hkd_pair_and_quant_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_fx_parquet(d, "HKD=X", [7.80])
            rates = get_fx_to_usd_rates(data_dir=d, force_refresh=True)
            self.assertAlmostEqual(rates["HKD"], 1.0 / 7.80, places=6)

            df_hk = _make_ohlcv(5, seed=1, closes=[78.0, 78.0, 78.0, 78.0, 78.0])
            stats = compute_ticker_quant_stats(df_hk, "0005.HK", fx_rates=rates)
            self.assertEqual(stats["currency"], "HKD")
            self.assertAlmostEqual(stats["price_usd"], 10.0, places=4)

    def test_direct_pairs_and_gbp_pence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_fx_parquet(d, "EURUSD=X", [0.95])
            _write_fx_parquet(d, "GBPUSD=X", [1.30])
            _write_fx_parquet(d, "AUDUSD=X", [0.66])
            rates = get_fx_to_usd_rates(data_dir=d, force_refresh=True)
            self.assertAlmostEqual(rates["EUR"], 0.95, places=6)
            self.assertAlmostEqual(rates["GBP"], 1.30, places=6)
            self.assertAlmostEqual(rates["GBp"], 0.0130, places=6)
            self.assertAlmostEqual(rates["AUD"], 0.66, places=6)

    def test_invalid_closes_fall_back_to_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for bad_val in (0.0, -1.0, float("inf"), float("nan")):
                _write_fx_parquet(d, "CHF=X", [bad_val])
                rates = get_fx_to_usd_rates(data_dir=d, force_refresh=True)
                self.assertAlmostEqual(rates["CHF"], DEFAULT_FX_TO_USD["CHF"], places=6)


class TestM6FxCacheKeyedByDataDir(unittest.TestCase):
    """M6: _fx_cache keyed by resolved data_dir with scoped invalidation."""

    def setUp(self) -> None:
        invalidate_fx_cache()

    def tearDown(self) -> None:
        invalidate_fx_cache()

    def test_cross_directory_isolation_and_path_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "a"
            dir_b = Path(tmp) / "b"
            _write_fx_parquet(dir_a, "EURUSD=X", [1.10])
            _write_fx_parquet(dir_b, "EURUSD=X", [1.25])

            rates_a = get_fx_to_usd_rates(data_dir=dir_a, force_refresh=False)
            rates_b = get_fx_to_usd_rates(data_dir=dir_b, force_refresh=False)
            self.assertAlmostEqual(rates_a["EUR"], 1.10, places=6)
            self.assertAlmostEqual(rates_b["EUR"], 1.25, places=6)

            # Mutate dir_a on disk; calling with dir_a / "." should hit the same cache entry
            _write_fx_parquet(dir_a, "EURUSD=X", [1.99])
            rates_a_norm = get_fx_to_usd_rates(data_dir=dir_a / ".", force_refresh=False)
            self.assertAlmostEqual(rates_a_norm["EUR"], 1.10, places=6)

            # force_refresh reloads dir_a without affecting dir_b
            rates_a_ref = get_fx_to_usd_rates(data_dir=dir_a, force_refresh=True)
            self.assertAlmostEqual(rates_a_ref["EUR"], 1.99, places=6)
            self.assertAlmostEqual(
                get_fx_to_usd_rates(data_dir=dir_b, force_refresh=False)["EUR"],
                1.25,
                places=6,
            )

    def test_ttl_expiry_and_scoped_service_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "a"
            dir_b = Path(tmp) / "b"
            cfg = Path(tmp) / "cfg"
            cfg.mkdir()
            _write_fx_parquet(dir_a, "EURUSD=X", [1.10])
            _write_fx_parquet(dir_b, "EURUSD=X", [1.25])

            svc_a = MarketDataService(data_dir=dir_a, config_dir=cfg)
            svc_b = MarketDataService(data_dir=dir_b, config_dir=cfg)

            with patch("stock_app.market_data.time.time", return_value=1000.0):
                self.assertAlmostEqual(svc_a.get_fx_to_usd_rates()["EUR"], 1.10, places=6)
                self.assertAlmostEqual(svc_b.get_fx_to_usd_rates()["EUR"], 1.25, places=6)

            _write_fx_parquet(dir_a, "EURUSD=X", [1.15])
            _write_fx_parquet(dir_b, "EURUSD=X", [1.30])

            # Scoped invalidation on svc_a only evicts dir_a
            svc_a.invalidate_caches()
            with patch("stock_app.market_data.time.time", return_value=1100.0):
                self.assertAlmostEqual(svc_a.get_fx_to_usd_rates()["EUR"], 1.15, places=6)
                self.assertAlmostEqual(svc_b.get_fx_to_usd_rates()["EUR"], 1.25, places=6)

            # TTL expiry (>= 600s) reloads dir_b
            with patch("stock_app.market_data.time.time", return_value=1600.0):
                self.assertAlmostEqual(svc_b.get_fx_to_usd_rates()["EUR"], 1.30, places=6)


class TestM7TargetAgnosticMarketPoolCache(unittest.TestCase):
    """M7: _market_pool_cache and _raw_pool_dfs_cache must not permanently exclude first target."""

    def _build_service(self, n_bars: int = 300) -> tuple[MarketDataService, _FakeLoader]:
        tickers = ["SPY", "AAPL", "MSFT", "NVDA", "QQQ", "IWM"]
        data_1d = {sym: _make_ohlcv(n_bars=n_bars, seed=10 + i) for i, sym in enumerate(tickers)}
        data_1h = {
            sym: _make_ohlcv(n_bars=n_bars, seed=100 + i, start="2024-01-02", freq="h")
            for i, sym in enumerate(tickers)
        }
        loader = _FakeLoader({"1d": data_1d, "1h": data_1h})
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        md = MarketDataService(data_dir=root / "data", config_dir=root / "config")
        md.loader = loader
        return md, loader

    def test_cs_first_query_spy_not_excluded_for_aapl(self) -> None:
        md, _ = self._build_service()
        fe = FeatureExtractor(feature_cols=list(FEATURE_COLUMNS))

        pool_spy = md.load_market_pool_as_of("SPY", lookback=60, fe=fe, max_pool_size=5, interval="1d")
        spy_syms = [s for s, _ in pool_spy]
        self.assertNotIn("SPY", spy_syms)
        self.assertEqual(len(spy_syms), 5)

        cache_key = ("1d", tuple(FEATURE_COLUMNS))
        cached_syms = [s for s, _ in md._market_pool_cache[cache_key]]
        self.assertIn("SPY", cached_syms)
        self.assertIn("SPY", md._raw_pool_dfs_cache[("1d", 220)])

        pool_aapl = md.load_market_pool_as_of("AAPL", lookback=60, fe=fe, max_pool_size=5, interval="1d")
        aapl_syms = [s for s, _ in pool_aapl]
        self.assertIn("SPY", aapl_syms)
        self.assertNotIn("AAPL", aapl_syms)
        self.assertEqual(len(aapl_syms), 5)

    def test_non_cs_live_1d_first_query_spy_not_excluded_for_aapl(self) -> None:
        md, _ = self._build_service()
        non_cs_cols = [c for c in FEATURE_COLUMNS if c not in CROSS_SECTIONAL_FEATURE_COLUMNS][:3]
        fe = FeatureExtractor(feature_cols=non_cs_cols)

        pool_spy = md.load_market_pool_as_of("SPY", lookback=30, fe=fe, max_pool_size=5, interval="1d")
        self.assertNotIn("SPY", [s for s, _ in pool_spy])
        self.assertEqual(len(pool_spy), 5)

        pool_aapl = md.load_market_pool_as_of("AAPL", lookback=30, fe=fe, max_pool_size=5, interval="1d")
        aapl_syms = [s for s, _ in pool_aapl]
        self.assertIn("SPY", aapl_syms)
        self.assertNotIn("AAPL", aapl_syms)
        self.assertEqual(len(aapl_syms), 5)

    def test_pool_iso_fallback_excludes_target_and_respects_max_pool_size(self) -> None:
        md, loader = self._build_service()
        non_cs_cols = [c for c in FEATURE_COLUMNS if c not in CROSS_SECTIONAL_FEATURE_COLUMNS][:3]
        fe = FeatureExtractor(feature_cols=non_cs_cols)
        as_of = str(loader._data["1d"]["SPY"].index[150].strftime("%Y-%m-%d"))

        pool = md.load_market_pool_as_of(
            "SPY", lookback=30, fe=fe, as_of_date=as_of, max_pool_size=3, interval="1d"
        )
        syms = [s for s, _ in pool]
        self.assertNotIn("SPY", syms)
        self.assertEqual(len(syms), 3)

        with self.assertRaises(ValueError):
            md.load_market_pool_as_of("../EVIL", lookback=30, fe=fe, interval="1d")


class TestM8SearchParquetTickers(unittest.TestCase):
    """M8: search_parquet_tickers ranks relevance before truncating to limit."""

    def _build_service(self, meta: Dict[str, Dict[str, str]]) -> MarketDataService:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        md = MarketDataService(data_dir=root / "data", config_dir=root / "config")
        md.meta_lookup = meta
        md.loader = _FakeLoader({"1d": {sym: pd.DataFrame() for sym in meta}})
        return md

    def test_exact_short_ticker_not_hidden_by_alphabetical_truncation(self) -> None:
        meta = {
            f"A{i:02d}V": {"name": f"Alpha {i}", "sector": "Financial Services", "universe": "sp500"}
            for i in range(10)
        }
        meta["V"] = {"name": "Visa Inc.", "sector": "Financial Services", "universe": "sp500"}
        meta["VZ"] = {"name": "Verizon", "sector": "Communication Services", "universe": "sp500"}
        md = self._build_service(meta)

        res = md.search_parquet_tickers(db=None, query="V", limit=5)
        tickers = [r["ticker"] for r in res]
        self.assertEqual(len(tickers), 5)
        self.assertEqual(tickers[0], "V")
        self.assertEqual(tickers[1], "VZ")

    def test_prefix_ranked_ahead_of_substring_and_universe_filter(self) -> None:
        meta = {
            "AIG": {"name": "AIG Corp", "sector": "Financials", "universe": "sp500"},
            "AIR": {"name": "Air Corp", "sector": "Industrials", "universe": "sp500"},
            "BAIDU": {"name": "Baidu", "sector": "Tech", "universe": "sp500"},
            "MA": {"name": "Retail Corp", "sector": "Financials", "universe": "sp500"},
            "AI": {"name": "C3.ai", "sector": "Tech", "universe": "sp500"},
        }
        md = self._build_service(meta)

        res = md.search_parquet_tickers(db=None, query="AI", limit=3)
        self.assertEqual([r["ticker"] for r in res], ["AI", "AIG", "AIR"])

        # Empty query preserves alphabetical order & limit
        res_empty = md.search_parquet_tickers(db=None, query="", limit=3)
        self.assertEqual([r["ticker"] for r in res_empty], ["AI", "AIG", "AIR"])

        # Universe filter excludes out-of-universe exact match
        meta["AI"]["universe"] = "us_extended"
        res_u = md.search_parquet_tickers(db=None, query="AI", universe="sp500", limit=3)
        self.assertEqual([r["ticker"] for r in res_u], ["AIG", "AIR", "BAIDU"])

    def test_non_positive_limit_and_invalid_interval(self) -> None:
        md = self._build_service({"AAPL": {"name": "Apple", "sector": "Tech", "universe": "sp500"}})
        self.assertEqual(md.search_parquet_tickers(db=None, query="AAPL", limit=0), [])
        self.assertEqual(md.search_parquet_tickers(db=None, query="", limit=-5), [])
        with self.assertRaises(ValueError):
            md.search_parquet_tickers(db=None, query="AAPL", limit=0, interval="../bad")


class TestM9StockDetailBarAndDayChange(unittest.TestCase):
    """M9 (backend): bar_change_pct vs day_change_pct in get_stock_detail."""

    def _build_service(
        self,
        df_1d: Optional[pd.DataFrame],
        df_1h: Optional[pd.DataFrame],
    ) -> MarketDataService:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        md = MarketDataService(data_dir=root / "data", config_dir=root / "config")
        data: Dict[str, Dict[str, pd.DataFrame]] = {"1d": {}, "1h": {}}
        if df_1d is not None:
            data["1d"]["AAPL"] = df_1d
        if df_1h is not None:
            data["1h"]["AAPL"] = df_1h
        md.loader = _FakeLoader(data)
        return md

    def test_1d_interval_matches_bar_and_day_change(self) -> None:
        df_1d = _make_ohlcv(3, seed=1, closes=[95.0, 100.0, 110.0])
        md = self._build_service(df_1d=df_1d, df_1h=None)
        detail = md.get_stock_detail(db=None, ticker="AAPL", interval="1d")
        self.assertAlmostEqual(detail["bar_change_pct"], 0.10, places=6)
        self.assertAlmostEqual(detail["day_change_pct"], 0.10, places=6)

    def test_1h_interval_separates_bar_change_from_day_change(self) -> None:
        df_1d = _make_ohlcv(3, seed=1, closes=[95.0, 100.0, 110.0])
        df_1h = _make_ohlcv(3, seed=2, freq="h", closes=[108.0, 109.0, 110.09])
        md = self._build_service(df_1d=df_1d, df_1h=df_1h)
        detail = md.get_stock_detail(db=None, ticker="AAPL", interval="1h")
        self.assertAlmostEqual(detail["bar_change_pct"], 0.01, places=6)
        self.assertAlmostEqual(detail["day_change_pct"], 0.10, places=6)

    def test_1h_interval_without_1d_returns_none_for_day_change(self) -> None:
        df_1h = _make_ohlcv(3, seed=2, freq="h", closes=[108.0, 109.0, 110.09])
        md = self._build_service(df_1d=None, df_1h=df_1h)
        detail = md.get_stock_detail(db=None, ticker="AAPL", interval="1h")
        self.assertAlmostEqual(detail["bar_change_pct"], 0.01, places=6)
        self.assertIsNone(detail["day_change_pct"])

    def test_1h_interval_handles_nan_and_zero_prev_close_in_1d(self) -> None:
        df_1d_nan = _make_ohlcv(4, seed=1, closes=[100.0, float("nan"), 110.0, float("nan")])
        df_1h = _make_ohlcv(3, seed=2, freq="h", closes=[108.0, 109.0, 110.09])
        md = self._build_service(df_1d=df_1d_nan, df_1h=df_1h)
        detail = md.get_stock_detail(db=None, ticker="AAPL", interval="1h")
        self.assertAlmostEqual(detail["day_change_pct"], 0.10, places=6)

        df_1d_zero = _make_ohlcv(2, seed=1, closes=[0.0, 10.0])
        md_zero = self._build_service(df_1d=df_1d_zero, df_1h=df_1h)
        detail_zero = md_zero.get_stock_detail(db=None, ticker="AAPL", interval="1h")
        self.assertIsNone(detail_zero["day_change_pct"])


if __name__ == "__main__":
    unittest.main()
