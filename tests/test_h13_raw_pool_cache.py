"""Unit tests for H13 (_load_raw_pool_dfs superset cache), H1 (cones horizon parser),
and H5 (market_data ticker/interval/universe validators).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional
import unittest

# Ensure Stock_app root is in sys.path
APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import numpy as np
import pandas as pd

from stock_app.cones import parse_horizon_spec, parse_target_horizon
from stock_app.market_data import (
    CROSS_SECTIONAL_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    FeatureExtractor,
    MarketDataService,
    VALID_INTERVALS,
    validate_interval,
    validate_ticker,
    validate_universe_name,
)


def _make_ohlcv(n_bars: int, seed: int, start: str = "2022-01-03", freq: str = "B") -> pd.DataFrame:
    """Generates a deterministic synthetic OHLCV DataFrame with unique returns per ticker."""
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


class _FakeParquetLoader:
    """In-memory fake YahooParquetDataLoader with per-ticker/interval call tracking."""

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


class TestH13RawPoolCache(unittest.TestCase):
    """Tests for H13: (interval, tail_bars) superset-aware caching in _load_raw_pool_dfs."""

    def _build_service(
        self,
        n_tickers: int = 40,
        n_bars: int = 1000,
        custom_1d: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> tuple[MarketDataService, _FakeParquetLoader, List[str]]:
        if custom_1d is not None:
            data_1d = custom_1d
            tickers = sorted(data_1d.keys())
        else:
            tickers = ["SPY"] + [f"TK{i:02d}" for i in range(1, n_tickers)]
            data_1d = {
                sym: _make_ohlcv(n_bars=n_bars, seed=100 + i)
                for i, sym in enumerate(tickers)
            }
        data_1h = {
            sym: _make_ohlcv(n_bars=n_bars, seed=500 + i, start="2024-01-02", freq="h")
            for i, sym in enumerate(tickers)
        }
        loader = _FakeParquetLoader({"1d": data_1d, "1h": data_1h})

        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        tmp_path = Path(tmp_dir.name)
        md = MarketDataService(data_dir=tmp_path / "data", config_dir=tmp_path / "config")
        md.loader = loader
        return md, loader, tickers

    def test_live_then_historical_as_of_date_reloads_and_evicts(self) -> None:
        md, loader, tickers = self._build_service(n_tickers=40, n_bars=1000)
        fe = FeatureExtractor(feature_cols=list(FEATURE_COLUMNS))
        target = "TK01"
        # ~2 years before end of 1000 business days (~4 years from 2022-01-03 -> ~2025-11)
        hist_date = str(loader._data["1d"][target].index[450].strftime("%Y-%m-%d"))

        # 1. Live call (caches tail_bars=220)
        live_pool = md.load_market_pool_as_of(
            target_ticker=target, lookback=60, fe=fe, as_of_date=None, interval="1d"
        )
        self.assertGreaterEqual(len(live_pool), 32)
        self.assertIn(("1d", 220), md._raw_pool_dfs_cache)
        calls_after_live = len(loader.load_calls)
        self.assertGreater(calls_after_live, 0)

        # 2. Historical call (requests tail_bars=4000) must miss 220-bar cache & reload
        hist_pool = md.load_market_pool_as_of(
            target_ticker=target, lookback=60, fe=fe, as_of_date=hist_date, interval="1d"
        )
        self.assertGreater(len(loader.load_calls), calls_after_live)
        self.assertGreaterEqual(len(hist_pool), 32)

        # Verify cross-sectional features are non-zero (computed via transform_universe, not isolated fallback)
        cs_indices = [
            FEATURE_COLUMNS.index(col)
            for col in ("excess_return_1d", "return_rank_1d")
            if col in FEATURE_COLUMNS
        ]
        self.assertTrue(len(cs_indices) > 0)
        for cs_idx in cs_indices:
            vals = np.concatenate([arr[:, cs_idx] for _, arr in hist_pool])
            self.assertGreater(float(np.abs(vals).max()), 1e-6)

        # Smaller ("1d", 220) entry must be evicted; only ("1d", 4000) remains
        self.assertEqual(set(md._raw_pool_dfs_cache.keys()), {("1d", 4000)})

    def test_historical_then_live_superset_reuse_no_extra_load(self) -> None:
        md, loader, tickers = self._build_service(n_tickers=40, n_bars=1000)

        # Populate superset with tail_bars=4000
        hist_dfs = md._load_raw_pool_dfs(tickers, min_bars=60, tail_bars=4000, interval="1d")
        self.assertEqual(len(hist_dfs), 40)
        self.assertEqual(len(hist_dfs["TK01"]), 1000)
        calls_after_hist = len(loader.load_calls)

        # Live request with tail_bars=220 should hit the 4000-bar superset with zero extra loads
        live_dfs = md._load_raw_pool_dfs(tickers, min_bars=60, tail_bars=220, interval="1d")
        self.assertEqual(len(loader.load_calls), calls_after_hist)
        self.assertEqual(len(live_dfs), 40)
        for sym, df in live_dfs.items():
            self.assertEqual(len(df), 220, f"{sym} should be sliced to 220 bars")

        # Mutating returned dict wrapper must not mutate cached dict, and cached DFs retain 1000 bars
        live_dfs.clear()
        self.assertEqual(len(md._raw_pool_dfs_cache[("1d", 4000)]), 40)
        self.assertEqual(len(md._raw_pool_dfs_cache[("1d", 4000)]["TK01"]), 1000)

    def test_live_small_lookback_then_larger_lookback_reloads(self) -> None:
        md, loader, tickers = self._build_service(n_tickers=40, n_bars=1000)

        dfs_220 = md._load_raw_pool_dfs(tickers, min_bars=60, tail_bars=220, interval="1d")
        self.assertEqual(len(dfs_220["TK01"]), 220)
        calls_first = len(loader.load_calls)

        dfs_312 = md._load_raw_pool_dfs(tickers, min_bars=252, tail_bars=312, interval="1d")
        self.assertGreater(len(loader.load_calls), calls_first)
        self.assertEqual(len(dfs_312["TK01"]), 312)
        self.assertEqual(set(md._raw_pool_dfs_cache.keys()), {("1d", 312)})

    def test_min_bars_filtering_on_superset_hit(self) -> None:
        custom_1d: Dict[str, pd.DataFrame] = {}
        for i in range(35):
            custom_1d[f"SHORT{i:02d}"] = _make_ohlcv(n_bars=100, seed=10 + i)
        for i in range(5):
            custom_1d[f"LONG{i:02d}"] = _make_ohlcv(n_bars=300, seed=200 + i)

        md, loader, tickers = self._build_service(custom_1d=custom_1d)

        # Load with min_bars=60, tail_bars=400 -> caches all 40 tickers
        dfs_first = md._load_raw_pool_dfs(tickers, min_bars=60, tail_bars=400, interval="1d")
        self.assertEqual(len(dfs_first), 40)
        calls_first = len(loader.load_calls)

        # Request min_bars=200, tail_bars=300 -> only 5 eligible (< 32), must check loader
        dfs_second = md._load_raw_pool_dfs(tickers, min_bars=200, tail_bars=300, interval="1d")
        self.assertGreater(len(loader.load_calls), calls_first)
        self.assertEqual(len(dfs_second), 5)
        for sym, df in dfs_second.items():
            self.assertGreaterEqual(len(df), 200)

    def test_interval_isolation_and_memory_bound(self) -> None:
        md, _, tickers = self._build_service(n_tickers=40, n_bars=1000)

        md._load_raw_pool_dfs(tickers, min_bars=60, tail_bars=220, interval="1d")
        md._load_raw_pool_dfs(tickers, min_bars=60, tail_bars=4000, interval="1d")
        md._load_raw_pool_dfs(tickers, min_bars=60, tail_bars=220, interval="1h")
        md._load_raw_pool_dfs(tickers, min_bars=60, tail_bars=4000, interval="1h")

        self.assertEqual(len(md._raw_pool_dfs_cache), 2)
        self.assertEqual(set(md._raw_pool_dfs_cache.keys()), {("1d", 4000), ("1h", 4000)})

        md.invalidate_caches()
        self.assertEqual(len(md._raw_pool_dfs_cache), 0)

    def test_prepare_target_features_historical_after_live_cache(self) -> None:
        md, loader, _ = self._build_service(n_tickers=40, n_bars=1000)
        target = "TK01"
        full_df = loader._data["1d"][target]
        hist_date = str(full_df.index[450].strftime("%Y-%m-%d"))
        eval_df_hist = full_df.loc[:hist_date]

        # Warm live cache
        md.prepare_target_features(
            ticker=target,
            eval_df=full_df,
            feature_cols=list(FEATURE_COLUMNS),
            lookback=60,
            is_market_query=True,
            market_context_size=64,
            as_of_date=None,
            interval="1d",
        )
        self.assertIn(("1d", 220), md._raw_pool_dfs_cache)

        # Historical call must not degrade to isolated single-ticker fallback
        feat_df, market_pool = md.prepare_target_features(
            ticker=target,
            eval_df=eval_df_hist,
            feature_cols=list(FEATURE_COLUMNS),
            lookback=60,
            is_market_query=True,
            market_context_size=64,
            as_of_date=hist_date,
            interval="1d",
        )
        self.assertGreaterEqual(len(market_pool), 32)
        self.assertIsNotNone(feat_df)
        self.assertFalse(feat_df.empty)
        for col in ("excess_return_1d", "return_rank_1d"):
            if col in feat_df.columns:
                valid = feat_df[col].dropna()
                self.assertFalse(valid.empty)
                self.assertGreater(float(valid.abs().max()), 1e-6)

    def test_legacy_raw_pool_dfs_cache_compat(self) -> None:
        md, loader, tickers = self._build_service(n_tickers=40, n_bars=1000)
        injected = {
            sym: loader._data["1d"][sym].iloc[-220:] for sym in tickers
        }
        md._legacy_raw_pool_dfs_cache = injected
        self.assertIs(md._legacy_raw_pool_dfs_cache, injected)
        self.assertIn(("1d", 220), md._raw_pool_dfs_cache)

        # A 220-bar injected cache must NOT satisfy a tail_bars=4000 request
        calls_before = len(loader.load_calls)
        dfs_4000 = md._load_raw_pool_dfs(tickers, min_bars=60, tail_bars=4000, interval="1d")
        self.assertGreater(len(loader.load_calls), calls_before)
        self.assertEqual(len(dfs_4000["TK01"]), 1000)

        # Setting to None clears "1d" entries
        md._legacy_raw_pool_dfs_cache = None
        self.assertIsNone(md._legacy_raw_pool_dfs_cache)


class TestH1HorizonParser(unittest.TestCase):
    """Tests for H1: parse_horizon_spec and parse_target_horizon in stock_app/cones.py."""

    def test_valid_horizon_specs(self) -> None:
        self.assertEqual(parse_horizon_spec(None), (None, None))
        self.assertEqual(parse_horizon_spec(""), (None, None))
        self.assertEqual(parse_horizon_spec("auto"), (None, None))
        self.assertEqual(parse_horizon_spec("AUTO"), (None, None))
        self.assertEqual(parse_horizon_spec("none"), (None, None))
        self.assertEqual(parse_horizon_spec("null"), (None, None))

        self.assertEqual(parse_horizon_spec(0), (0, None))
        self.assertEqual(parse_horizon_spec(5), (5, None))
        self.assertEqual(parse_horizon_spec(np.int64(20)), (20, None))

        self.assertEqual(parse_horizon_spec("0"), (0, None))
        self.assertEqual(parse_horizon_spec("0d"), (0, "d"))
        self.assertEqual(parse_horizon_spec("0D"), (0, "d"))
        self.assertEqual(parse_horizon_spec("0h"), (0, "h"))
        self.assertEqual(parse_horizon_spec("1d"), (1, "d"))
        self.assertEqual(parse_horizon_spec("2d"), (2, "d"))
        self.assertEqual(parse_horizon_spec("3d"), (3, "d"))
        self.assertEqual(parse_horizon_spec("5d"), (5, "d"))
        self.assertEqual(parse_horizon_spec("20d"), (20, "d"))
        self.assertEqual(parse_horizon_spec("1h"), (1, "h"))
        self.assertEqual(parse_horizon_spec("4H"), (4, "h"))

        self.assertEqual(parse_target_horizon("0d"), 0)
        self.assertEqual(parse_target_horizon("5d"), 5)
        self.assertEqual(parse_target_horizon("20d"), 20)
        self.assertEqual(parse_target_horizon("1h"), 1)
        self.assertIsNone(parse_target_horizon("auto"))
        self.assertIsNone(parse_target_horizon(None))

    def test_invalid_horizon_specs_raise_value_error(self) -> None:
        invalid_inputs = [
            True,
            False,
            -1,
            "-1",
            "-1d",
            "1w",
            "2.5d",
            2.5,
            "foo",
            "invalid",
            ["1d"],
            {"h": 1},
        ]
        for bad in invalid_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_target_horizon(bad)


class TestH5MarketDataValidators(unittest.TestCase):
    """Tests for H5: validate_ticker, validate_interval, validate_universe_name & MarketDataService."""

    def test_validate_ticker_accepts_valid_yahoo_symbols(self) -> None:
        valid_symbols = [
            "AAPL",
            "aapl",
            "V",
            "BRK-B",
            "BRK.B",
            "^GSPC",
            "^VIX",
            "0005.HK",
            "005930.KS",
            "BTC-USD",
            "EURUSD=X",
            "CL=F",
            "DX-Y.NYB",
            "000001.SS",
            "PE&OLES.MX",
            "M&M.NS",
        ]
        for sym in valid_symbols:
            with self.subTest(sym=sym):
                self.assertEqual(validate_ticker(sym), sym.strip().upper())

    def test_validate_ticker_rejects_traversal_and_malformed(self) -> None:
        invalid_symbols = [
            "",
            "   ",
            ".",
            "..",
            "../AAPL",
            "../../etc/passwd",
            "AAPL/B",
            "AAPL\\B",
            "AAPL..HK",
            "AAPL&&B",
            "&AAPL",
            "AAPL&",
            ".AAPL",
            "AAPL.",
            "^",
            "AAPL\x00",
            "A" * 40,
            "AAPL;rm -rf",
        ]
        for sym in invalid_symbols:
            with self.subTest(sym=sym):
                with self.assertRaises(ValueError):
                    validate_ticker(sym)

    def test_validate_interval(self) -> None:
        self.assertEqual(VALID_INTERVALS, frozenset({"1d", "1h"}))
        self.assertEqual(validate_interval("1d"), "1d")
        self.assertEqual(validate_interval("1H"), "1h")
        self.assertEqual(validate_interval("auto", allow_auto=True), "auto")
        self.assertEqual(validate_interval("both", allow_both=True), "both")

        with self.assertRaises(ValueError):
            validate_interval("auto")
        with self.assertRaises(ValueError):
            validate_interval("both")
        for bad in ("../1d", "1d/..", "5m", "", "1d\x00"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_interval(bad)

    def test_validate_universe_name(self) -> None:
        self.assertEqual(validate_universe_name("sp500"), "sp500")
        self.assertEqual(validate_universe_name("BRK-B"), "BRK-B")
        self.assertEqual(validate_universe_name("^GSPC"), "^GSPC")
        for bad in ("", "  ", "../outside", "a/b", "a\\b", "sp500\x00"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_universe_name(bad)

    def test_resolve_universe_selection_blocks_traversal_and_allows_valid_tickers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_dir = root / "config"
            config_dir.mkdir()
            (config_dir / "custom_u.json").write_text(
                json.dumps({"tickers": ["AAPL", "BRK-B", "^GSPC"]}), encoding="utf-8"
            )
            # Sibling file outside config_dir
            (root / "outside.json").write_text(
                json.dumps({"tickers": ["LEAKED"]}), encoding="utf-8"
            )

            md = MarketDataService(data_dir=root / "data", config_dir=config_dir)

            # Valid universe file
            self.assertEqual(
                md.resolve_universe_selection(["custom_u"]),
                ["AAPL", "BRK-B", "^GSPC"],
            )
            # Valid single-ticker fallback with special chars
            self.assertEqual(
                md.resolve_universe_selection(["BRK-B", "^GSPC", "0005.HK", "EURUSD=X", "CL=F"]),
                ["0005.HK", "BRK-B", "CL=F", "EURUSD=X", "^GSPC"],
            )
            # Path traversal must raise ValueError and never return LEAKED
            with self.assertRaises(ValueError):
                md.resolve_universe_selection(["../outside"])
            with self.assertRaises(ValueError):
                md.resolve_universe_selection(["sp500"], interval="../1d")

    def test_market_data_service_entry_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            md = MarketDataService(data_dir=root / "data", config_dir=root / "config")

            with self.assertRaises(ValueError):
                md.search_parquet_tickers(db=None, interval="../checkpoints")
            with self.assertRaises(ValueError):
                md.update_cached_data(["../../evil"], interval="1d")
            with self.assertRaises(ValueError):
                md.update_cached_data(["AAPL"], interval="../1d")
            with self.assertRaises(ValueError):
                md.get_candidate_pool_tickers("../EVIL", interval="1d")
            with self.assertRaises(ValueError):
                md.get_candidate_pool_tickers("AAPL", interval="../1d")
            with self.assertRaises(ValueError):
                md.get_stock_detail(db=None, ticker="../../etc/passwd", interval="1d")
            with self.assertRaises(ValueError):
                md.get_stock_detail(db=None, ticker="AAPL", interval="../1d")


if __name__ == "__main__":
    unittest.main()
