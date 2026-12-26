"""Unit tests for High Bug H22 — Dual_1d_1h Hour-1 SPY Benchmark Alignment & 0d Borrow Fee."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
from typing import Any, Dict, List
import unittest

import numpy as np
import pandas as pd

from stock_app.backtester import RollingBacktester
from stock_app.optimizer import (
    build_spy_forward_returns,
    compute_portfolio_curve_and_risk,
)


def _make_synthetic_spy_series(n_days: int = 35, seed: int = 22) -> tuple[List[str], np.ndarray, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    dates = [f"2026-01-{i + 1:02d}" if i < 31 else f"2026-02-{i - 30:02d}" for i in range(n_days)]
    # Generate distinct overnight gaps and intraday moves so C_t / P_{t,1h} != C_{t+1} / C_t
    eod_closes = np.empty(n_days, dtype=np.float64)
    h1_map: Dict[str, float] = {}
    price = 500.0
    for i, d_str in enumerate(dates):
        overnight_ret = float(rng.normal(0.0005, 0.008))
        intraday_ret = float(rng.normal(0.0008, 0.010))
        p_h1 = price * math.exp(overnight_ret)
        c_eod = p_h1 * math.exp(intraday_ret)
        h1_map[d_str] = p_h1
        eod_closes[i] = c_eod
        price = c_eod
    return dates, eod_closes, h1_map


class _StubLoader:
    def __init__(self, df_1d: pd.DataFrame, df_1h: pd.DataFrame) -> None:
        self.df_1d = df_1d
        self.df_1h = df_1h
        self.calls: List[tuple[str, str]] = []

    def load(self, symbol: str, interval: str = "1d", auto_fetch: bool = False) -> pd.DataFrame:
        self.calls.append((symbol, interval))
        if symbol == "SPY" and interval == "1d":
            return self.df_1d.copy()
        if symbol == "SPY" and interval == "1h":
            return self.df_1h.copy()
        return pd.DataFrame()


class TestH22DualSpyAndBorrow(unittest.TestCase):
    """Tests for H22 across optimizer.py and backtester.py."""

    def test_hour1_spy_identity_for_dual_milestones(self) -> None:
        dates, eod_closes, h1_map = _make_synthetic_spy_series(n_days=35, seed=22)
        milestones = [0, 1, 2, 5]
        spy_fwd = build_spy_forward_returns(
            dates, eod_closes, milestones, spy_anchor_closes=h1_map
        )

        # Build a strategy that holds SPY from P_{t,1h} to C_{t+m} on dates 0..28 (all maturities valid)
        eval_n = 28
        eval_dates = np.array(dates[:eval_n], dtype=object)
        H = len(milestones)
        Q = 3
        y_true = np.zeros((eval_n, H), dtype=np.float32)
        for i in range(eval_n):
            p0 = h1_map[dates[i]]
            for h_i, m in enumerate(milestones):
                y_true[i, h_i] = float(math.log(eod_closes[i + m] / p0))

        # Positive predictions so the single stock (SPY) is always selected long
        y_pred = np.zeros((eval_n, H, Q), dtype=np.float32)
        y_pred[:, :, 0] = 0.005
        y_pred[:, :, 1] = 0.020
        y_pred[:, :, 2] = 0.040

        curves = compute_portfolio_curve_and_risk(
            y_pred=y_pred,
            y_true=y_true,
            dates=eval_dates,
            quantiles=[0.1, 0.5, 0.9],
            milestones=milestones,
            top_k=1,
            spy_forward_returns=spy_fwd,
            risk_free_rate=0.0,
        )

        for m in milestones:
            key = f"{m}d"
            with self.subTest(horizon=key):
                c = curves[key]
                self.assertEqual(c["benchmark_ticker"], "SPY")
                self.assertAlmostEqual(c["beta"], 1.0, places=4)
                self.assertAlmostEqual(c["alpha"], 0.0, places=4)
                self.assertAlmostEqual(c["r_squared"], 1.0, places=4)
                self.assertAlmostEqual(c["excess_return"], 0.0, places=4)
                self.assertEqual(len(c["portfolio_nav"]), len(c["spy_nav"]))
                np.testing.assert_allclose(c["portfolio_nav"], c["spy_nav"], atol=1e-4)

    def test_no_1h_fallback_safety(self) -> None:
        dates, eod_closes, _ = _make_synthetic_spy_series(n_days=20, seed=7)
        spy_fwd = build_spy_forward_returns(dates, eod_closes, [0, 1], spy_anchor_closes=None)

        # 0d must be empty (never aliased to t+1 SPY!)
        self.assertEqual(spy_fwd[0], {})
        # 1d must match exact close-to-close return
        for i in range(len(dates) - 1):
            expected = (eod_closes[i + 1] / eod_closes[i]) - 1.0
            self.assertAlmostEqual(spy_fwd[1][dates[i]], expected, places=10)

        eval_n = 15
        eval_dates = np.array(dates[:eval_n], dtype=object)
        y_true = np.full((eval_n, 2), 0.01, dtype=np.float32)
        y_pred = np.full((eval_n, 2, 3), 0.02, dtype=np.float32)

        curves = compute_portfolio_curve_and_risk(
            y_pred=y_pred,
            y_true=y_true,
            dates=eval_dates,
            quantiles=[0.1, 0.5, 0.9],
            milestones=[0, 1],
            top_k=1,
            spy_forward_returns=spy_fwd,
            risk_free_rate=0.0,
        )
        self.assertEqual(curves["0d"]["benchmark_ticker"], "UNIVERSE_EW")
        self.assertEqual(curves["0d"]["spy_nav"], [])
        self.assertEqual(curves["1d"]["benchmark_ticker"], "SPY")
        self.assertGreater(len(curves["1d"]["spy_nav"]), 0)

    def test_partial_1h_coverage(self) -> None:
        dates, eod_closes, full_h1 = _make_synthetic_spy_series(n_days=12, seed=11)
        partial_h1 = {d: full_h1[d] for d in dates[6:]}
        spy_fwd = build_spy_forward_returns(
            dates, eod_closes, [0, 1], spy_anchor_closes=partial_h1
        )

        # m=0 only includes dates covered by partial_h1 (including the final bar!)
        self.assertEqual(set(spy_fwd[0].keys()), set(dates[6:]))
        for i in range(6, 12):
            d = dates[i]
            self.assertAlmostEqual(spy_fwd[0][d], (eod_closes[i] / partial_h1[d]) - 1.0, places=10)

        # m=1 uses C_t on uncovered dates (0..5) and P_{t,1h} on covered dates (6..10)
        for i in range(6):
            d = dates[i]
            self.assertAlmostEqual(spy_fwd[1][d], (eod_closes[i + 1] / eod_closes[i]) - 1.0, places=10)
        for i in range(6, 11):
            d = dates[i]
            self.assertAlmostEqual(spy_fwd[1][d], (eod_closes[i + 1] / partial_h1[d]) - 1.0, places=10)

    def test_zero_overnight_borrow_fee_for_0d_shorts(self) -> None:
        n_days = 15
        stocks_per_day = 6
        N = n_days * stocks_per_day
        milestones = [0, 1, 5]
        dates = np.array(
            [f"2026-03-{d + 1:02d}" for d in range(n_days) for _ in range(stocks_per_day)],
            dtype=object,
        )
        # Zero realized stock returns, negative predicted returns -> pure short-only book
        y_true = np.zeros((N, len(milestones)), dtype=np.float32)
        y_pred = np.full((N, len(milestones), 3), -0.03, dtype=np.float32)

        # short_borrow_rate = 0.252 -> 0.001 (10 bps) per overnight day
        curves = compute_portfolio_curve_and_risk(
            y_pred=y_pred,
            y_true=y_true,
            dates=dates,
            quantiles=[0.1, 0.5, 0.9],
            milestones=milestones,
            top_k=5,
            long_k=0,
            short_k=5,
            short_borrow_rate=0.252,
            risk_free_rate=0.0,
        )

        # 0d intraday short pays zero overnight borrow
        self.assertAlmostEqual(curves["0d"]["short_leg_return"], 0.0, places=8)
        self.assertAlmostEqual(curves["0d"]["actual_return"], 0.0, places=8)

        # 1d short pays 1 overnight day (0.001 per step), compounded across n_days
        # (compute_portfolio_curve_and_risk rounds reported returns to 4 decimals)
        expected_1d = (1.0 - 0.001) ** n_days - 1.0
        self.assertAlmostEqual(curves["1d"]["short_leg_return"], expected_1d, places=4)
        self.assertAlmostEqual(curves["1d"]["actual_return"], expected_1d, places=4)

        # 5d short pays 5 overnight days (0.005 per step) across staggered tranches
        self.assertLess(curves["5d"]["short_leg_return"], curves["1d"]["short_leg_return"])
        self.assertAlmostEqual(curves["5d"]["short_leg_return"], curves["5d"]["actual_return"], places=6)

    def test_backtester_get_spy_forward_returns_intraday_anchor_and_cache_invalidation(self) -> None:
        df_1d = pd.DataFrame(
            {"Close": [100.0, 102.0, 105.0]},
            index=pd.to_datetime(["2026-04-01", "2026-04-02", "2026-04-03"]),
        )
        # Intentionally out-of-order multi-bar-per-day UTC timestamps
        df_1h = pd.DataFrame(
            {"Close": [99.5, 98.0, 101.5, 101.0, 104.5, 103.0]},
            index=pd.to_datetime(
                [
                    "2026-04-01T15:30:00Z",
                    "2026-04-01T14:30:00Z",  # earliest on Apr 1 -> 98.0
                    "2026-04-02T16:30:00Z",
                    "2026-04-02T14:30:00Z",  # earliest on Apr 2 -> 101.0
                    "2026-04-03T15:30:00Z",
                    "2026-04-03T14:30:00Z",  # earliest on Apr 3 -> 103.0
                ]
            ),
        )
        loader = _StubLoader(df_1d, df_1h)
        with tempfile.TemporaryDirectory() as tmpdir:
            bt = RollingBacktester(
                registry=None,
                market_data=SimpleNamespace(loader=loader, data_dir=Path(tmpdir)),
                inference_engine=None,
                eval_cache_dir=Path(tmpdir) / "cache",
            )

            # Non-dual call (intraday_anchor=False) must NOT load 1h SPY and must return empty 0d
            res_eod = bt.get_spy_forward_returns([0, 1])
            self.assertEqual(res_eod[0], {})
            self.assertAlmostEqual(res_eod[1]["2026-04-01"], (102.0 / 100.0) - 1.0, places=10)
            self.assertNotIn(("SPY", "1h"), loader.calls)

            # Dual call (intraday_anchor=True) loads 1h SPY and selects earliest UTC bar per day
            res_dual = bt.get_spy_forward_returns([0, 1], intraday_anchor=True)
            self.assertIn(("SPY", "1h"), loader.calls)
            self.assertAlmostEqual(res_dual[0]["2026-04-01"], (100.0 / 98.0) - 1.0, places=10)
            self.assertAlmostEqual(res_dual[0]["2026-04-02"], (102.0 / 101.0) - 1.0, places=10)
            self.assertAlmostEqual(res_dual[0]["2026-04-03"], (105.0 / 103.0) - 1.0, places=10)
            self.assertAlmostEqual(res_dual[1]["2026-04-01"], (102.0 / 98.0) - 1.0, places=10)
            self.assertAlmostEqual(res_dual[1]["2026-04-02"], (105.0 / 101.0) - 1.0, places=10)

            # Cached on second call
            h1_calls_before = sum(1 for c in loader.calls if c == ("SPY", "1h"))
            bt.get_spy_forward_returns([0, 1], intraday_anchor=True)
            self.assertEqual(sum(1 for c in loader.calls if c == ("SPY", "1h")), h1_calls_before)

            # invalidate_cache clears _spy_h1_anchor_cache
            bt.invalidate_cache()
            self.assertIsNone(bt._spy_h1_anchor_cache)
            bt.get_spy_forward_returns([0, 1], intraday_anchor=True)
            self.assertEqual(sum(1 for c in loader.calls if c == ("SPY", "1h")), h1_calls_before + 1)

    def test_evaluate_ensemble_passes_intraday_anchor_only_when_any_dual(self) -> None:
        class _RecordingBacktester(RollingBacktester):
            def __init__(self) -> None:
                self._lock = threading.RLock()
                self.inference_engine = None
                self.market_data = None
                self.spy_calls: List[tuple[List[int], Dict[str, Any]]] = []

            def get_spy_forward_returns(self, milestones: List[int], **kwargs: Any) -> Dict[int, Dict[str, float]]:
                self.spy_calls.append((list(milestones), dict(kwargs)))
                return {}

        rng = np.random.default_rng(99)
        n_days = 10
        stocks = 5
        N = n_days * stocks
        dates = np.array([f"2026-05-{d + 1:02d}" for d in range(n_days) for _ in range(stocks)], dtype=object)
        tickers = np.array([f"S{s}" for _ in range(n_days) for s in range(stocks)], dtype=object)
        preds = np.sort(rng.normal(0.0, 0.02, size=(N, 2, 3)).astype(np.float32), axis=-1)
        targets = rng.normal(0.0, 0.02, size=(N, 2)).astype(np.float32)

        def _ev(run_id: str, is_dual: bool, ms: List[int]) -> Dict[str, Any]:
            return {
                "run_id": run_id,
                "checkpoint_path": f"/tmp/{run_id}.pt",
                "window_start": str(dates[0]),
                "window_end": str(dates[-1]),
                "is_strictly_oos": True,
                "is_dual": is_dual,
                "num_passes": 1,
                "cohort_fraction": 1.0,
                "milestones": ms,
                "quantiles": [0.1, 0.5, 0.9],
                "metrics_top5": {},
                "_raw_preds": preds,
                "_raw_targets": targets,
                "_dates": dates,
                "_tickers": tickers,
            }

        # Non-dual ensemble -> 1-arg call (no kwargs)
        bt_1d = _RecordingBacktester()
        bt_1d.preview_or_evaluate_ensemble(
            db=None,
            member_run_ids=["a", "b"],
            optimizer_mode="equal",
            precomputed_evals={"a": _ev("a", False, [1, 2]), "b": _ev("b", False, [1, 2])},
        )
        self.assertEqual(len(bt_1d.spy_calls), 1)
        self.assertEqual(bt_1d.spy_calls[0][1], {})

        # Pure-dual ensemble -> intraday_anchor=True
        bt_dual = _RecordingBacktester()
        bt_dual.preview_or_evaluate_ensemble(
            db=None,
            member_run_ids=["da", "db"],
            optimizer_mode="equal",
            precomputed_evals={"da": _ev("da", True, [0, 1]), "db": _ev("db", True, [0, 1])},
        )
        self.assertEqual(len(bt_dual.spy_calls), 1)
        self.assertEqual(bt_dual.spy_calls[0][1], {"intraday_anchor": True})


if __name__ == "__main__":
    unittest.main()
