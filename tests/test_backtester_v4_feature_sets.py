"""Tests for superset daily feature support (extended + v3_clean + v4_tier1 + v4_tier2) in RollingBacktester."""

from __future__ import annotations

import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import torch

from stock_app.backtester import (
    CLEAN_EXTENDED_FEATURE_COLUMNS,
    EXTENDED_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    ISOLATED_FEATURE_COLUMNS,
    LEGACY_FEATURE_COLUMNS,
    SUPERSET_FEATURE_COLUMNS,
    V4_TIER1_FEATURE_COLUMNS,
    V4_TIER2_FEATURE_COLUMNS,
    RollingBacktester,
)


def _make_ohlcv_df(seed: int, n_bars: int = 260) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_bars, tz="America/New_York")
    rets = rng.normal(0.0005, 0.015, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.004, size=n_bars))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.015, size=n_bars))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.015, size=n_bars))
    volume = rng.integers(500_000, 5_000_000, size=n_bars).astype(np.float64)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


class _DummyLoader:
    def __init__(self, dfs: dict[str, pd.DataFrame]) -> None:
        self._dfs = dfs

    def list_stored_tickers(self, interval: str = "1d") -> list[str]:
        return list(self._dfs.keys())

    def load(self, ticker: str, interval: str = "1d", auto_fetch: bool = False) -> pd.DataFrame:
        return self._dfs[ticker]


class _DummyLinearModel(torch.nn.Module):
    def __init__(self, num_features: int, horizon: int = 3, num_quantiles: int = 7) -> None:
        super().__init__()
        self.num_features = num_features
        self.horizon = horizon
        self.num_quantiles = num_quantiles
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[-1] == self.num_features, f"Expected {self.num_features} features, got {x.shape[-1]}"
        b = x.shape[0]
        return torch.zeros((b, self.horizon, self.num_quantiles), dtype=x.dtype, device=x.device)


class TestBacktesterV4FeatureSets(unittest.TestCase):
    def _make_backtester(self, loader: _DummyLoader | None = None) -> RollingBacktester:
        market_data = MagicMock()
        market_data.loader = loader
        market_data.config_dir = Path("/tmp")
        inference_engine = MagicMock()
        inference_engine.inference_lock = None
        return RollingBacktester(
            registry=MagicMock(),
            market_data=market_data,
            inference_engine=inference_engine,
        )

    def test_superset_contains_all_canonical_feature_sets_without_duplicates(self) -> None:
        self.assertEqual(len(SUPERSET_FEATURE_COLUMNS), len(set(SUPERSET_FEATURE_COLUMNS)))
        for name, cols in [
            ("legacy", LEGACY_FEATURE_COLUMNS),
            ("isolated", ISOLATED_FEATURE_COLUMNS),
            ("standard", FEATURE_COLUMNS),
            ("v3_clean", CLEAN_EXTENDED_FEATURE_COLUMNS),
            ("extended", EXTENDED_FEATURE_COLUMNS),
            ("v4_tier1", V4_TIER1_FEATURE_COLUMNS),
            ("v4_tier2", V4_TIER2_FEATURE_COLUMNS),
        ]:
            missing = [c for c in cols if c not in SUPERSET_FEATURE_COLUMNS]
            self.assertEqual(missing, [], f"SUPERSET_FEATURE_COLUMNS missing {name} columns: {missing}")

        # Verify both legacy extended-only and v4_tier2-only columns coexist
        self.assertIn("universe_excess_1d", SUPERSET_FEATURE_COLUMNS)
        self.assertIn("universe_excess_5d", SUPERSET_FEATURE_COLUMNS)
        self.assertIn("skip_month_mom_120d", SUPERSET_FEATURE_COLUMNS)
        self.assertIn("downside_beta_60d", SUPERSET_FEATURE_COLUMNS)

    def test_infer_feature_cols_supports_all_feature_sets_and_counts(self) -> None:
        bt = self._make_backtester()
        cases = [
            ({"feature_cols": list(V4_TIER2_FEATURE_COLUMNS)}, V4_TIER2_FEATURE_COLUMNS),
            ({"feature_set": "v4_tier2"}, V4_TIER2_FEATURE_COLUMNS),
            ({"feature_set": "v4_tier1"}, V4_TIER1_FEATURE_COLUMNS),
            ({"feature_set": "v3_clean"}, CLEAN_EXTENDED_FEATURE_COLUMNS),
            ({"feature_set": "extended"}, EXTENDED_FEATURE_COLUMNS),
            ({"num_features": len(LEGACY_FEATURE_COLUMNS)}, LEGACY_FEATURE_COLUMNS),
            ({"num_features": len(ISOLATED_FEATURE_COLUMNS)}, ISOLATED_FEATURE_COLUMNS),
            ({"num_features": len(FEATURE_COLUMNS)}, FEATURE_COLUMNS),
            ({"num_features": len(CLEAN_EXTENDED_FEATURE_COLUMNS)}, CLEAN_EXTENDED_FEATURE_COLUMNS),
            ({"num_features": len(EXTENDED_FEATURE_COLUMNS)}, EXTENDED_FEATURE_COLUMNS),
            ({"num_features": len(V4_TIER1_FEATURE_COLUMNS)}, V4_TIER1_FEATURE_COLUMNS),
            ({"num_features": len(V4_TIER2_FEATURE_COLUMNS)}, V4_TIER2_FEATURE_COLUMNS),
        ]
        for hp, expected in cases:
            self.assertEqual(bt._infer_feature_cols_for_checkpoint(hp, None), list(expected), msg=str(hp))

    def test_shared_store_evaluates_both_v4_tier2_and_extended_models(self) -> None:
        tickers = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMD", "META", "GOOGL"]
        dfs = {sym: _make_ohlcv_df(seed=100 + i, n_bars=260) for i, sym in enumerate(tickers)}
        bt = self._make_backtester(loader=_DummyLoader(dfs))

        store = bt.get_or_build_shared_universe_store(
            force_rebuild=True,
            required_feature_cols=list(V4_TIER2_FEATURE_COLUMNS),
        )
        self.assertIsNotNone(store)
        self.assertEqual(list(store.feature_cols), list(SUPERSET_FEATURE_COLUMNS))
        self.assertGreater(len(store.tickers), 0)

        # Pick 2 valid evaluation dates near the end (leaving room for milestones [1, 2, 3])
        sample_dates = store.date_strings[0]
        eval_dates = sample_dates[-10:-7]

        for label, fcols in [
            ("v4_tier2", list(V4_TIER2_FEATURE_COLUMNS)),
            ("extended", list(EXTENDED_FEATURE_COLUMNS)),
        ]:
            model = _DummyLinearModel(num_features=len(fcols), horizon=3, num_quantiles=7)
            screener = types.SimpleNamespace(
                model=model,
                hp={"feature_cols": fcols, "market_context_size": 4},
                lookback=20,
                device=torch.device("cpu"),
            )
            preds, targets, dates, ticks = bt._compute_raw_predictions_1d(
                screener=screener,
                store=store,
                eval_dates=eval_dates,
                milestones=[1, 2, 3],
                queries_per_date=4,
                full_universe=False,
                device=torch.device("cpu"),
                force_device=True,
            )
            self.assertGreater(preds.shape[0], 0, f"No predictions returned for {label}")
            self.assertEqual(preds.shape[1:], (3, 7))
            self.assertEqual(targets.shape, (preds.shape[0], 3))
            self.assertEqual(len(dates), preds.shape[0])
            self.assertEqual(len(ticks), preds.shape[0])

    def test_cached_store_rebuilds_when_missing_required_columns(self) -> None:
        tickers = ["SPY", "QQQ", "AAPL", "MSFT"]
        dfs = {sym: _make_ohlcv_df(seed=200 + i, n_bars=260) for i, sym in enumerate(tickers)}
        bt = self._make_backtester(loader=_DummyLoader(dfs))

        # Simulate a stale cached store containing only EXTENDED_FEATURE_COLUMNS (30)
        stale_store = types.SimpleNamespace(feature_cols=list(EXTENDED_FEATURE_COLUMNS))
        bt._shared_store = stale_store

        rebuilt = bt.get_or_build_shared_universe_store(
            force_rebuild=False,
            required_feature_cols=list(V4_TIER2_FEATURE_COLUMNS),
        )
        self.assertIsNot(rebuilt, stale_store)
        for col in V4_TIER2_FEATURE_COLUMNS:
            self.assertIn(col, rebuilt.feature_cols)

    def test_missing_columns_error_message_is_descriptive(self) -> None:
        bt = self._make_backtester()
        fake_store = types.SimpleNamespace(
            feature_cols=["return_1d", "return_5d"],
            targets=[],
            tickers=["AAPL"],
        )
        screener = types.SimpleNamespace(
            model=_DummyLinearModel(num_features=2),
            hp={"feature_cols": ["return_1d", "nonexistent_feature_xyz"]},
            lookback=10,
        )
        with self.assertRaises(ValueError) as ctx:
            bt._compute_raw_predictions_1d(
                screener=screener,
                store=fake_store,
                eval_dates=["2025-10-01"],
                milestones=[1],
                queries_per_date=1,
                full_universe=False,
                device=torch.device("cpu"),
            )
        self.assertIn("nonexistent_feature_xyz", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
