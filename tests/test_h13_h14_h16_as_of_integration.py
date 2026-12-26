"""Combined historical as_of_date integration smoke test covering:
- H13: MarketDataService._load_raw_pool_dfs live-220 -> historical-4000 cache reload & eviction
- H14: as_of_date slicing in InferenceEngine (preserving full realized_df, no future leakage)
- H16: Mixed dual+daily ensemble gracefully skipping dual member when sliced eval_1h is empty
       for a historical as_of_date, renormalizing remaining daily weights, and never falling through
       to _execute_daily_forward on a dual screener.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import types
from typing import Dict, List, Optional
import unittest
from unittest.mock import MagicMock

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from stock_app.inference import InferenceEngine
from stock_app.market_data import (
    CROSS_SECTIONAL_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    MarketDataService,
)


def _make_ohlcv(
    n_bars: int,
    seed: int,
    start: str = "2022-01-03",
    freq: str = "B",
    tz: Optional[str] = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=n_bars, freq=freq, tz=tz)
    rets = rng.normal(loc=0.0004 + (seed % 7 - 3) * 0.0002, scale=0.014, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = close * (1.0 + rng.normal(0.0, 0.002, size=n_bars))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.004, size=n_bars)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.004, size=n_bars)))
    vol = rng.integers(500_000, 5_000_000, size=n_bars).astype(float)
    return pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=idx,
    )


class _FakeParquetLoader:
    """In-memory YahooParquetDataLoader with load-call tracking."""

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
        if start is not None or end is not None:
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


class _ConstantForecastModel(nn.Module):
    """Minimal nn.Module returning a fixed [1, M, Q] quantile return tensor while recording inputs."""

    def __init__(self, return_matrix: np.ndarray) -> None:
        super().__init__()
        self._tensor = torch.tensor(return_matrix, dtype=torch.float32).unsqueeze(0)
        self.seen_inputs: List[np.ndarray] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_inputs.append(x.detach().cpu().numpy().copy())
        return self._tensor.to(x.device)


class TestH13H14H16AsOfIntegration(unittest.TestCase):
    """End-to-end smoke test combining H13 cache reload, H14 as_of_date slicing, and H16 dual-skip."""

    def _build_stack(self):
        # 40 tickers with 1000 business days of 1d data (~4 years from 2022-01-03 -> ~2025-11)
        tickers = ["SPY", "AAPL"] + [f"TK{i:02d}" for i in range(1, 39)]
        data_1d = {
            sym: _make_ohlcv(n_bars=1000, seed=100 + i, start="2022-01-03", freq="B")
            for i, sym in enumerate(tickers)
        }
        # 1h data only exists in recent history (2025-09-01 onwards), simulating Yahoo's 730d cap
        data_1h = {
            sym: _make_ohlcv(n_bars=300, seed=500 + i, start="2025-09-01 09:30", freq="h", tz="UTC")
            for i, sym in enumerate(tickers)
        }
        loader = _FakeParquetLoader({"1d": data_1d, "1h": data_1h})

        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        tmp_path = Path(tmp_dir.name)
        md = MarketDataService(data_dir=tmp_path / "data", config_dir=tmp_path / "config")
        md.loader = loader

        q7 = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
        # Member A: 1d q50 = +0.03, 2d q50 = +0.06
        mat_a = np.array(
            [
                [-0.03, -0.01, 0.01, 0.03, 0.05, 0.07, 0.09],
                [-0.04, -0.01, 0.02, 0.06, 0.09, 0.12, 0.15],
            ],
            dtype=np.float32,
        )
        # Member B: 1d q50 = +0.09, 2d q50 = +0.12
        mat_b = np.array(
            [
                [0.01, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18],
                [0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.24],
            ],
            dtype=np.float32,
        )
        model_a = _ConstantForecastModel(mat_a)
        model_b = _ConstantForecastModel(mat_b)

        dual_scr = types.SimpleNamespace(
            is_dual=True,
            model=MagicMock(),
            hp={"milestones": [0, 1, 2], "market_context_size": 32, "use_metadata": False},
            milestones=[0, 1, 2],
            quantiles=q7,
            lookback_daily=60,
            lookback_hourly=40,
            daily_feature_cols=list(FEATURE_COLUMNS),
            hourly_feature_cols=list(FEATURE_COLUMNS),
            device=torch.device("cpu"),
        )
        daily_a = types.SimpleNamespace(
            is_dual=False,
            model=model_a,
            hp={"milestones": [1, 2], "market_context_size": 32, "use_metadata": False},
            milestones=[1, 2],
            quantiles=q7,
            lookback=60,
            feature_cols=list(FEATURE_COLUMNS),
            device=torch.device("cpu"),
        )
        daily_b = types.SimpleNamespace(
            is_dual=False,
            model=model_b,
            hp={"milestones": [1, 2], "market_context_size": 32, "use_metadata": False},
            milestones=[1, 2],
            quantiles=q7,
            lookback=60,
            feature_cols=list(FEATURE_COLUMNS),
            device=torch.device("cpu"),
        )

        engine = InferenceEngine(
            registry=MagicMock(),
            market_data=md,
            device_pref="cpu",
        )
        scr_map = {
            "dual_member": dual_scr,
            "daily_member_a": daily_a,
            "daily_member_b": daily_b,
        }
        engine.resolve_screener_and_run_id = MagicMock(
            side_effect=lambda m_id, active_run_id="default": (
                scr_map[m_id],
                Path(f"/tmp/{m_id}.pt"),
                m_id,
            )
        )
        engine._execute_dual_forward = MagicMock()

        db = MagicMock()
        db.get_model_config.side_effect = lambda cfg_id: (
            {
                "config_id": "ens_mixed_hist",
                "name": "Mixed Dual+Daily Historical Test",
                "members": [
                    {"run_id": "dual_member", "weight": 0.4},
                    {"run_id": "daily_member_a", "weight": 0.2},
                    {"run_id": "daily_member_b", "weight": 0.4},
                ],
            }
            if cfg_id == "ens_mixed_hist"
            else None
        )
        db.save_prediction.side_effect = lambda **kwargs: dict(kwargs)

        return engine, md, loader, db, model_a, model_b, data_1d

    def test_live_220_then_historical_as_of_mixed_ensemble_h13_h14_h16(self) -> None:
        engine, md, loader, db, model_a, model_b, data_1d = self._build_stack()
        aapl_1d = data_1d["AAPL"]
        # Pick historical date ~2 years before end (index 450 of 1000 business days, ~2023-09)
        hist_ts = aapl_1d.index[450]
        hist_date = hist_ts.strftime("%Y-%m-%d")
        expected_hist_close = float(aapl_1d.loc[hist_ts, "Close"])

        # ------------------------------------------------------------------
        # Step 1 (H13 precondition): Warm live cache with tail_bars=220
        # ------------------------------------------------------------------
        live_saved = engine.run_stock_prediction(
            db=db, ticker="AAPL", as_of_date=None, model_run="daily_member_a"
        )
        self.assertEqual(live_saved["anchor_date"], aapl_1d.index[-1].strftime("%Y-%m-%d"))
        self.assertIn(("1d", 220), md._raw_pool_dfs_cache)
        calls_after_live = len(loader.load_calls)
        self.assertGreater(calls_after_live, 0)

        # ------------------------------------------------------------------
        # Step 2 (H13 + H14 + H16): Historical as_of_date on mixed ensemble
        # ------------------------------------------------------------------
        model_a.seen_inputs.clear()
        model_b.seen_inputs.clear()

        saved = engine.run_stock_prediction(
            db=db,
            ticker="AAPL",
            as_of_date=hist_date,
            model_run="ens_mixed_hist",
        )

        # H13 assertions: 220-bar cache missed & reloaded to 4000 bars; old 220 entry evicted
        self.assertGreater(len(loader.load_calls), calls_after_live)
        self.assertEqual(set(md._raw_pool_dfs_cache.keys()), {("1d", 4000)})

        # Cross-sectional features fed to daily models must be non-zero (universe transform succeeded)
        cs_indices = [
            FEATURE_COLUMNS.index(col)
            for col in CROSS_SECTIONAL_FEATURE_COLUMNS
            if col in FEATURE_COLUMNS
        ]
        self.assertTrue(cs_indices)
        self.assertEqual(len(model_a.seen_inputs), 1)
        self.assertEqual(len(model_b.seen_inputs), 1)
        for seen in (model_a.seen_inputs[0], model_b.seen_inputs[0]):
            cs_vals = seen[0, :, cs_indices]
            self.assertGreater(float(np.abs(cs_vals).max()), 1e-6)

        # H14 assertions: anchor matches hist_date & post-hoc realized enrichment preserves future history
        self.assertEqual(saved["anchor_date"], hist_date)
        self.assertAlmostEqual(saved["anchor_close"], expected_hist_close, places=6)
        future_pts = [pt for pt in saved["cone"]["daily_cone"] if pt.get("step", 0) > 0]
        self.assertTrue(len(future_pts) >= 2)
        self.assertTrue(all(pt.get("actual_close") is not None for pt in future_pts))
        expected_step1_close = float(aapl_1d.iloc[451]["Close"])
        self.assertAlmostEqual(future_pts[0]["actual_close"], expected_step1_close, places=4)

        # H16 assertions: dual member skipped cleanly on empty sliced eval_1h; no fallthrough
        engine._execute_dual_forward.assert_not_called()
        self.assertEqual(saved["summary"]["skipped_members"], ["dual_member"])
        self.assertEqual(saved["cone"]["skipped_members"], ["dual_member"])
        self.assertEqual(saved["resolution"], "1d")
        self.assertIsNone(saved["anchor_timestamp"])
        self.assertNotIn(0, saved["milestones"])
        self.assertEqual(saved["milestones"], [1, 2])

        # Renormalized weights: daily_member_a = 0.2/0.6 = 1/3, daily_member_b = 0.4/0.6 = 2/3
        # Expected 1d ret_50 = (1/3)*0.03 + (2/3)*0.09 = 0.07
        # Expected 2d ret_50 = (1/3)*0.06 + (2/3)*0.12 = 0.10
        self.assertAlmostEqual(saved["summary"]["horizons"]["1d"]["ret_50"], 0.07, places=5)
        self.assertAlmostEqual(saved["summary"]["horizons"]["2d"]["ret_50"], 0.10, places=5)

    def test_subsequent_live_call_reuses_historical_4000_superset_cache(self) -> None:
        engine, md, loader, db, _, _, data_1d = self._build_stack()
        hist_date = data_1d["AAPL"].index[450].strftime("%Y-%m-%d")

        # Populate 4000-bar superset via historical call
        engine.run_stock_prediction(
            db=db, ticker="AAPL", as_of_date=hist_date, model_run="ens_mixed_hist"
        )
        self.assertEqual(set(md._raw_pool_dfs_cache.keys()), {("1d", 4000)})

        # Pool load with tail_bars=220 should now be served from the 4000-bar superset with 0 extra loads
        calls_before = len(loader.load_calls)
        pool_dfs = md._load_raw_pool_dfs(
            sorted(data_1d.keys()), min_bars=60, tail_bars=220, interval="1d"
        )
        self.assertEqual(len(loader.load_calls), calls_before)
        self.assertIn("TK01", pool_dfs)
        self.assertEqual(len(pool_dfs["TK01"]), 220)


if __name__ == "__main__":
    unittest.main()
