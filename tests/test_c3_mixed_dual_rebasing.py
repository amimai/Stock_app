"""Unit tests for Critical Bug C3: Mixed 1d + dual_1d_1h intraday anchor re-basing."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import threading
from typing import Any, Dict, List, Optional
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from stock_app.backtester import RollingBacktester
from stock_app.db import StockAppDatabase
from stock_app.market_data import MarketDataService
from stock_app.multi_pass_screener import MultiPassScreener
from stock_app.optimizer import (
    realign_daily_batch_to_intraday,
    realign_daily_to_intraday_anchor,
)


def _make_dummy_ohlcv(periods: int = 70, close_val: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range("2026-06-01", periods=periods, freq="B")
    return pd.DataFrame(
        {
            "Open": np.full(periods, close_val),
            "High": np.full(periods, close_val * 1.01),
            "Low": np.full(periods, close_val * 0.99),
            "Close": np.full(periods, close_val),
            "Volume": np.full(periods, 2_000_000.0),
        },
        index=idx,
    )


class _MixedBacktestLoader:
    """In-memory 1d + 1h parquet loader stub for backtester mixed-ensemble tests."""

    def __init__(
        self,
        daily_map: Dict[str, pd.DataFrame],
        hourly_map: Dict[str, pd.DataFrame],
    ) -> None:
        self._daily = daily_map
        self._hourly = hourly_map

    def list_stored_tickers(self, interval: str = "1d") -> List[str]:
        return sorted(self._hourly.keys() if interval == "1h" else self._daily.keys())

    def load(self, ticker: str, interval: str = "1d", auto_fetch: bool = False) -> pd.DataFrame:
        src = self._hourly if interval == "1h" else self._daily
        if ticker in src:
            return src[ticker]
        return pd.DataFrame()


class _MultiScreenerFakeEngine:
    """InferenceEngine stub resolving multiple named screeners for ensemble tests."""

    def __init__(self, screeners: Dict[str, Any]) -> None:
        self.device = torch.device("cpu")
        self.inference_lock = threading.RLock()
        self._screeners = dict(screeners)

    def resolve_screener_and_run_id(
        self, model_run: Optional[str] = None, active_run_id: str = "default"
    ) -> tuple[Any, Path, str]:
        key = str(model_run or active_run_id)
        if key not in self._screeners:
            key = next(iter(self._screeners.keys()))
        return self._screeners[key], Path(f"/tmp/{key}.pt"), key


class _RecordingScreener:
    """Fake screener that records allow_partial_daily and returns configured rows."""

    def __init__(
        self,
        rows: List[Dict[str, Any]],
        milestones: List[int],
        is_dual: bool,
        quantiles: Optional[List[float]] = None,
    ) -> None:
        self.device = torch.device("cpu")
        self.model = torch.nn.Linear(4, 2)
        self.hp = {"milestones": list(milestones), "market_context_size": 4}
        self.quantiles = list(quantiles or [0.10, 0.50, 0.90])
        self.lookback = 60
        self.is_dual = bool(is_dual)
        self.allow_partial_daily = False
        self.observed_allow_partial_daily: List[bool] = []
        self._rows = [dict(r) for r in rows]

    def screen(self, tickers: List[str], **kwargs: Any) -> pd.DataFrame:
        self.observed_allow_partial_daily.append(bool(self.allow_partial_daily))
        t_set = {str(t).upper().strip() for t in tickers}
        out = [dict(r) for r in self._rows if str(r["ticker"]).upper().strip() in t_set]
        return pd.DataFrame(out)


class TestC3MixedDualRebasing(unittest.TestCase):
    """Tests for Critical Bug C3 across optimizer, backtester, and multi-pass screener."""

    def test_realign_daily_batch_validation(self) -> None:
        rng = np.random.default_rng(7)
        N, H, Q = 5, 3, 3
        daily_ms = [1, 2, 5]
        target_ms = [0, 1, 2, 3, 5]
        raw = np.sort(rng.normal(0.01, 0.03, size=(N, H, Q)), axis=-1).astype(np.float32)
        prior_c = np.array([100.0, 50.0, 200.0, 75.0, 120.0], dtype=np.float64)
        live_c = np.array([103.0, 48.0, 204.0, 75.0, 126.0], dtype=np.float64)

        batch_out = realign_daily_batch_to_intraday(raw, daily_ms, prior_c, live_c, target_ms)
        self.assertEqual(batch_out.shape, (N, len(target_ms), Q))
        self.assertEqual(batch_out.dtype, np.float32)

        # Exact numeric parity with scalar realign_daily_to_intraday_anchor
        for i in range(N):
            scalar_out = realign_daily_to_intraday_anchor(
                raw[i], daily_ms, float(prior_c[i]), float(live_c[i]), target_ms
            )
            np.testing.assert_allclose(batch_out[i], scalar_out, atol=1e-6, rtol=1e-6)

        # Clean empty handling
        empty_n = realign_daily_batch_to_intraday(
            np.zeros((0, H, Q), dtype=np.float32),
            daily_ms,
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            target_ms,
        )
        self.assertEqual(empty_n.shape, (0, len(target_ms), Q))

        empty_m = realign_daily_batch_to_intraday(raw, daily_ms, prior_c, live_c, [])
        self.assertEqual(empty_m.shape, (N, 0, Q))

        # Validation errors
        with self.assertRaises(ValueError):
            realign_daily_batch_to_intraday(raw[0], daily_ms, prior_c, live_c, target_ms)  # 2D
        with self.assertRaises(ValueError):
            realign_daily_batch_to_intraday(raw, [1, 2], prior_c, live_c, target_ms)  # wrong H
        with self.assertRaises(ValueError):
            realign_daily_batch_to_intraday(raw, [2, 1, 5], prior_c, live_c, target_ms)  # unsorted
        with self.assertRaises(ValueError):
            realign_daily_batch_to_intraday(raw, [0, 2, 5], prior_c, live_c, target_ms)  # non-positive
        with self.assertRaises(ValueError):
            realign_daily_batch_to_intraday(raw, daily_ms, prior_c, live_c, [-1, 0, 1])  # negative target
        with self.assertRaises(ValueError):
            realign_daily_batch_to_intraday(raw, daily_ms, prior_c[:-1], live_c, target_ms)  # shape mismatch
        with self.assertRaises(ValueError):
            bad_prior = prior_c.copy()
            bad_prior[2] = 0.0
            realign_daily_batch_to_intraday(raw, daily_ms, bad_prior, live_c, target_ms)
        with self.assertRaises(ValueError):
            bad_live = live_c.copy()
            bad_live[1] = -5.0
            realign_daily_batch_to_intraday(raw, daily_ms, prior_c, bad_live, target_ms)
        with self.assertRaises(ValueError):
            nan_live = live_c.copy()
            nan_live[0] = np.nan
            realign_daily_batch_to_intraday(raw, daily_ms, prior_c, nan_live, target_ms)
        with self.assertRaises(ValueError):
            inf_prior = prior_c.copy()
            inf_prior[0] = np.inf
            realign_daily_batch_to_intraday(raw, daily_ms, inf_prior, live_c, target_ms)

    def test_backtest_mixed_ensemble_zero_lookahead_and_order_invariance(self) -> None:
        # 6 consecutive business days, 2 tradable tickers
        dates = pd.date_range("2026-10-05", periods=6, freq="B")
        date_strs = [d.strftime("%Y-%m-%d") for d in dates]
        tickers = ["AAPL", "MSFT"]

        # Deterministic closes: C_t and first-1h bar P_{t,1h} with known intraday jump
        daily_map: Dict[str, pd.DataFrame] = {}
        hourly_map: Dict[str, pd.DataFrame] = {}
        c_daily: Dict[str, Dict[str, float]] = {}
        c_h1: Dict[str, Dict[str, float]] = {}

        for sym_idx, sym in enumerate(tickers):
            base_px = 100.0 + 20.0 * sym_idx
            d_closes = [base_px * (1.01 ** i) for i in range(len(dates))]
            c_daily[sym] = {ds: px for ds, px in zip(date_strs, d_closes)}
            daily_map[sym] = pd.DataFrame(
                {"Close": d_closes, "Open": d_closes, "High": d_closes, "Low": d_closes, "Volume": 1e6},
                index=dates,
            )

            h_rows = []
            h_idx = []
            c_h1[sym] = {}
            for i, (d_ts, ds) in enumerate(zip(dates, date_strs)):
                prev_c = d_closes[i - 1] if i > 0 else d_closes[0]
                # First hourly bar (14:30 UTC) has +4% jump from prior close; later bar (19:30 UTC) is different
                h1_px = prev_c * (1.04 if sym_idx == 0 else 0.97)
                later_px = prev_c * 1.15
                c_h1[sym][ds] = h1_px
                h_idx.append(pd.Timestamp(f"{ds}T14:30:00Z"))
                h_rows.append({"Close": h1_px, "Open": h1_px, "High": h1_px, "Low": h1_px, "Volume": 1e5})
                h_idx.append(pd.Timestamp(f"{ds}T19:30:00Z"))
                h_rows.append({"Close": later_px, "Open": later_px, "High": later_px, "Low": later_px, "Volume": 1e5})
            hourly_map[sym] = pd.DataFrame(h_rows, index=pd.DatetimeIndex(h_idx))

        # SPY daily bars for benchmark lookup
        daily_map["SPY"] = _make_dummy_ohlcv(periods=20, close_val=500.0)

        quantiles = [0.10, 0.50, 0.90]
        ms_1d = [1, 2, 5, 20]
        ms_dual = [0, 1, 2, 3, 5]

        # Build 1d eval covering all 6 dates; plant canary on date_strs[-1] (which is NEVER t_prev!)
        # and make each date's prediction uniquely identifiable by date index.
        d_dates, d_tickers, d_preds, d_targets, d_hits = [], [], [], [], []
        for t_i, ds in enumerate(date_strs):
            for sym_idx, sym in enumerate(tickers):
                d_dates.append(ds)
                d_tickers.append(sym)
                if t_i == len(date_strs) - 1:
                    # Canary on last date: if backtester ever joins 1d on (t, k) instead of (t_prev, k),
                    # this 999.0 leaks into blended predictions!
                    p_row = np.full((len(ms_1d), len(quantiles)), 999.0, dtype=np.float32)
                else:
                    # Distinct per-horizon cumulative log-returns for each (t_i, sym)
                    base = 0.02 * (t_i + 1) + 0.005 * sym_idx
                    p_row = np.array(
                        [
                            [base - 0.01, base, base + 0.01],              # m=1
                            [base + 0.01, base + 0.02, base + 0.03],       # m=2
                            [base + 0.04, base + 0.05, base + 0.06],       # m=5
                            [base + 0.09, base + 0.10, base + 0.11],       # m=20
                        ],
                        dtype=np.float32,
                    )
                d_preds.append(p_row)
                # Realized targets anchored at C_t: log(C_{t+m} / C_t)
                t_row = np.array([0.01, 0.02, 0.05, 0.15 + 0.01 * sym_idx], dtype=np.float32)
                d_targets.append(t_row)
                d_hits.append(np.array([0.8, 0.6, 0.4, 0.2], dtype=np.float32))

        # Build dual eval covering date_strs[1:] (5 dates, each has t_prev = date_strs[i-1])
        u_dates, u_tickers, u_preds, u_targets, u_hits = [], [], [], [], []
        for t_i in range(1, len(date_strs)):
            ds = date_strs[t_i]
            for sym_idx, sym in enumerate(tickers):
                u_dates.append(ds)
                u_tickers.append(sym)
                base_u = 0.01 * t_i - 0.003 * sym_idx
                p_row = np.array(
                    [
                        [base_u - 0.005, base_u, base_u + 0.005],          # m=0
                        [base_u + 0.005, base_u + 0.01, base_u + 0.015],   # m=1
                        [base_u + 0.015, base_u + 0.02, base_u + 0.025],   # m=2
                        [base_u + 0.025, base_u + 0.03, base_u + 0.035],   # m=3
                        [base_u + 0.045, base_u + 0.05, base_u + 0.055],   # m=5
                    ],
                    dtype=np.float32,
                )
                u_preds.append(p_row)
                log_eod_h1 = math.log(c_daily[sym][ds] / c_h1[sym][ds])
                t_row = np.array(
                    [log_eod_h1, log_eod_h1 + 0.01, log_eod_h1 + 0.02, log_eod_h1 + 0.03, log_eod_h1 + 0.05],
                    dtype=np.float32,
                )
                u_targets.append(t_row)
                u_hits.append(np.array([0.2, 0.4, 0.6, 0.7, 0.9], dtype=np.float32))

        ev_1d = {
            "run_id": "run_1d",
            "is_dual": False,
            "is_strictly_oos": True,
            "num_passes": 1,
            "cohort_fraction": 1.0,
            "milestones": ms_1d,
            "quantiles": quantiles,
            "window_start": date_strs[0],
            "window_end": date_strs[-1],
            "metrics": {"overall": {"rank_ic": 0.1}},
            "metrics_top5": {"ic_median": 0.1},
            "_raw_preds": np.stack(d_preds, axis=0),
            "_raw_targets": np.stack(d_targets, axis=0),
            "_dates": np.array(d_dates, dtype=object),
            "_tickers": np.array(d_tickers, dtype=object),
            "_hit_rates": np.stack(d_hits, axis=0),
        }
        ev_dual = {
            "run_id": "run_dual",
            "is_dual": True,
            "is_strictly_oos": True,
            "num_passes": 1,
            "cohort_fraction": 1.0,
            "milestones": ms_dual,
            "quantiles": quantiles,
            "window_start": date_strs[1],
            "window_end": date_strs[-1],
            "metrics": {"overall": {"rank_ic": 0.15}},
            "metrics_top5": {"ic_median": 0.15},
            "_raw_preds": np.stack(u_preds, axis=0),
            "_raw_targets": np.stack(u_targets, axis=0),
            "_dates": np.array(u_dates, dtype=object),
            "_tickers": np.array(u_tickers, dtype=object),
            "_hit_rates": np.stack(u_hits, axis=0),
        }

        with tempfile.TemporaryDirectory() as tmp:
            db = StockAppDatabase(Path(tmp) / "c3_bt.db")
            mds = MarketDataService(data_dir=Path(tmp))
            mds.loader = _MixedBacktestLoader(daily_map, hourly_map)
            bt = RollingBacktester(registry=None, inference_engine=object(), market_data=mds)

            captured: Dict[str, Dict[str, Any]] = {}

            def _run_order(order_key: str, member_ids: List[str]) -> Dict[str, Any]:
                orig_blend = __import__("stock_app.backtester", fromlist=["blend_aligned_quantiles"]).blend_aligned_quantiles
                orig_opt = __import__("stock_app.backtester", fromlist=["optimize_ensemble_weights"]).optimize_ensemble_weights

                def _spy_opt(*args: Any, **kwargs: Any) -> Dict[str, Any]:
                    captured[order_key] = {
                        "member_preds": [p.copy() for p in kwargs["member_preds"]],
                        "targets": kwargs["targets"].copy(),
                        "dates": kwargs["dates"].copy(),
                        "member_milestones": [list(ms) for ms in kwargs["member_milestones"]],
                        "milestones": list(kwargs["milestones"]),
                    }
                    return orig_opt(*args, **kwargs)

                def _spy_blend(*args: Any, **kwargs: Any) -> Any:
                    out = orig_blend(*args, **kwargs)
                    if "blended_opt" not in captured[order_key]:
                        captured[order_key]["blended_opt"] = out[0].copy()
                    return out

                with patch("stock_app.backtester.optimize_ensemble_weights", side_effect=_spy_opt), \
                     patch("stock_app.backtester.blend_aligned_quantiles", side_effect=_spy_blend):
                    return bt.preview_or_evaluate_ensemble(
                        db=db,
                        member_run_ids=member_ids,
                        optimizer_mode="manual",
                        manual_weights=[0.5, 0.5],
                        precomputed_evals={"run_1d": ev_1d, "run_dual": ev_dual},
                    )

            res_dual_first = _run_order("dual_first", ["run_dual", "run_1d"])
            res_1d_first = _run_order("1d_first", ["run_1d", "run_dual"])

            # 1. Order invariance: aligned_targets, blended_opt, weights, and metrics must be identical
            np.testing.assert_allclose(
                captured["dual_first"]["targets"],
                captured["1d_first"]["targets"],
                atol=1e-6,
            )
            np.testing.assert_allclose(
                captured["dual_first"]["blended_opt"],
                captured["1d_first"]["blended_opt"],
                atol=1e-6,
            )
            self.assertEqual(
                res_dual_first["ensemble_metrics"].get("pinball_loss"),
                res_1d_first["ensemble_metrics"].get("pinball_loss"),
            )

            # 2. Zero lookahead: canary value 999.0 from date_strs[-1] must NEVER appear
            blended = captured["dual_first"]["blended_opt"]
            self.assertTrue(np.all(np.abs(blended) < 10.0), f"Canary leaked into blended predictions: {blended}")

            # 3. Exact numeric check for m=0 and m=1 on every aligned row (date_strs[1:], 2 tickers)
            target_ms = captured["dual_first"]["milestones"]
            self.assertEqual(target_ms, [0, 1, 2, 3, 5, 20])
            self.assertEqual(captured["dual_first"]["member_milestones"][0], [0, 1, 2, 3, 5])
            self.assertEqual(captured["dual_first"]["member_milestones"][1], [0, 1, 2, 3, 5, 20])

            # Check row-by-row: common_sorted is sorted by (date, ticker)
            expected_keys = sorted((ds, sym) for ds in date_strs[1:] for sym in tickers)
            self.assertEqual(len(captured["dual_first"]["dates"]), len(expected_keys))
            idx_m0 = target_ms.index(0)
            idx_m1 = target_ms.index(1)
            idx_m20 = target_ms.index(20)
            q50 = 1

            for row_i, (ds, sym) in enumerate(expected_keys):
                t_i = date_strs.index(ds)
                t_prev = date_strs[t_i - 1]
                sym_idx = tickers.index(sym)
                delta = math.log(c_h1[sym][ds] / c_daily[sym][t_prev])

                # Expected 1d(t_prev) predictions for m_daily=1 (shifts to m=0) and m_daily=2 (shifts to m=1)
                base_1d_prev = 0.02 * ((t_i - 1) + 1) + 0.005 * sym_idx
                rebased_1d_m0 = base_1d_prev - delta
                rebased_1d_m1 = (base_1d_prev + 0.02) - delta

                # Expected dual(t) predictions for m=0 and m=1
                base_u = 0.01 * t_i - 0.003 * sym_idx
                dual_m0 = base_u
                dual_m1 = base_u + 0.01

                self.assertAlmostEqual(
                    float(blended[row_i, idx_m0, q50]),
                    0.5 * dual_m0 + 0.5 * rebased_1d_m0,
                    places=5,
                )
                self.assertAlmostEqual(
                    float(blended[row_i, idx_m1, q50]),
                    0.5 * dual_m1 + 0.5 * rebased_1d_m1,
                    places=5,
                )

                # 4. 1d-only milestone (m=20) target must be re-anchored to log(C_{t+20} / P_{t,1h})
                expected_y20 = (0.15 + 0.01 * sym_idx) + math.log(c_daily[sym][ds] / c_h1[sym][ds])
                self.assertAlmostEqual(
                    float(captured["dual_first"]["targets"][row_i, idx_m20]),
                    expected_y20,
                    places=5,
                )

    def test_multipass_mixed_ensemble_rebases_open_and_preserves_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = StockAppDatabase(Path(tmp) / "c3_mp.db")
            mds = MarketDataService(data_dir=Path(tmp))
            dummy_1d = _make_dummy_ohlcv(periods=70, close_val=100.0)
            mds.loader = _MixedBacktestLoader(
                daily_map={"AAPL": dummy_1d, "005930.KS": dummy_1d, "SPY": dummy_1d},
                hourly_map={"AAPL": dummy_1d, "005930.KS": dummy_1d},
            )

            # Member 0 = 1d (anchored at prior completed close C_{t-1} = 100.0)
            # Also includes stale price_50 / spread_1d / volatility_spread to verify §1.3 drop!
            scr_1d = _RecordingScreener(
                rows=[
                    {
                        "ticker": "AAPL",
                        "name": "Apple",
                        "sector": "Technology",
                        "universe": "shortlist",
                        "is_index": False,
                        "last_date": "2026-11-19",
                        "last_close": 100.0,
                        "ret_1d_10": 0.05,
                        "ret_1d_50": 0.08,
                        "ret_1d_90": 0.11,
                        "ret_2d_10": 0.09,
                        "ret_2d_50": 0.12,
                        "ret_2d_90": 0.15,
                        "price_50": 999.99,
                        "spread_1d": 0.99,
                        "volatility_spread": 0.88,
                    },
                    {
                        "ticker": "005930.KS",
                        "name": "Samsung",
                        "sector": "Technology",
                        "universe": "shortlist",
                        "is_index": False,
                        "last_date": "2026-11-20",
                        "last_close": 100.0,
                        "ret_1d_10": 0.01,
                        "ret_1d_50": 0.03,
                        "ret_1d_90": 0.05,
                        "ret_2d_10": 0.02,
                        "ret_2d_50": 0.06,
                        "ret_2d_90": 0.10,
                        "price_50": 888.88,
                        "spread_1d": 0.77,
                        "volatility_spread": 0.66,
                    },
                ],
                milestones=[1, 2],
                is_dual=False,
            )

            # Member 1 = dual_1d_1h:
            # AAPL is open session (rem_session_frac=0.6, live_close=105.0)
            # 005930.KS is closed session (rem_session_frac=0.0, live_close=100.0)
            scr_dual = _RecordingScreener(
                rows=[
                    {
                        "ticker": "AAPL",
                        "name": "Apple",
                        "sector": "Technology",
                        "universe": "shortlist",
                        "is_index": False,
                        "last_date": "2026-11-20T16:30:00Z",
                        "last_close": 105.0,
                        "rem_session_frac": 0.6,
                        "bar_end_utc": 1795105800,
                        "ret_0d_10": -0.01,
                        "ret_0d_50": 0.01,
                        "ret_0d_90": 0.03,
                        "ret_1d_10": 0.00,
                        "ret_1d_50": 0.02,
                        "ret_1d_90": 0.04,
                        "ret_2d_10": 0.01,
                        "ret_2d_50": 0.04,
                        "ret_2d_90": 0.07,
                        "price_50": 777.77,
                        "spread_1d": 0.55,
                        "volatility_spread": 0.44,
                    },
                    {
                        "ticker": "005930.KS",
                        "name": "Samsung",
                        "sector": "Technology",
                        "universe": "shortlist",
                        "is_index": False,
                        "last_date": "2026-11-20T06:30:00Z",
                        "last_close": 100.0,
                        "rem_session_frac": 0.0,
                        "bar_end_utc": 1795069800,
                        "ret_0d_10": -0.05,
                        "ret_0d_50": 0.09,
                        "ret_0d_90": 0.15,
                        "ret_1d_10": 0.01,
                        "ret_1d_50": 0.05,
                        "ret_1d_90": 0.09,
                        "ret_2d_10": 0.02,
                        "ret_2d_50": 0.08,
                        "ret_2d_90": 0.14,
                        "price_50": 666.66,
                        "spread_1d": 0.33,
                        "volatility_spread": 0.22,
                    },
                ],
                milestones=[0, 1, 2],
                is_dual=True,
            )

            for t in ("AAPL", "005930.KS"):
                db.upsert_shortlist_item(ticker=t, name=t, sector="Technology")
            engine = _MultiScreenerFakeEngine({"m_1d": scr_1d, "m_dual": scr_dual})
            mps = MultiPassScreener(registry=None, inference_engine=engine, market_data=mds)

            # Member 0 is 1d, member 1 is dual; caller passes allow_partial_daily=True
            res = mps.run_screen(
                db=db,
                universes="shortlist",
                ranking_mode="q50",
                target_horizon=1,
                num_passes=1,
                cohort_fraction=1.0,
                top_n=10,
                min_price=0.0,
                min_adv_usd=0.0,
                ensemble_members=[
                    {"run_id": "m_1d", "weight": 0.5},
                    {"run_id": "m_dual", "weight": 0.5},
                ],
                allow_partial_daily=True,
            )

            # 1d member must have been forced to allow_partial_daily=False; dual keeps True
            self.assertEqual(scr_1d.observed_allow_partial_daily, [False])
            self.assertEqual(scr_dual.observed_allow_partial_daily, [True])

            by_sym = {r["ticker"]: r for r in res["results_payload"]["top_bullish"]}
            self.assertIn("AAPL", by_sym)
            self.assertIn("005930.KS", by_sym)

            # AAPL (open session): base_df must come from dual (live last_close=105.0)
            aapl = by_sym["AAPL"]
            self.assertAlmostEqual(float(aapl["last_close"]), 105.0, places=5)
            delta = math.log(105.0 / 100.0)
            # ret_0d_50 = 0.5 * dual(0.01) + 0.5 * (1d_m1(0.08) - delta)
            expected_aapl_0d = 0.5 * 0.01 + 0.5 * (0.08 - delta)
            # ret_1d_50 = 0.5 * dual(0.02) + 0.5 * (1d_m2(0.12) - delta)
            expected_aapl_1d = 0.5 * 0.02 + 0.5 * (0.12 - delta)
            self.assertAlmostEqual(float(aapl["ret_0d_50"]), expected_aapl_0d, places=5)
            self.assertAlmostEqual(float(aapl["ret_1d_50"]), expected_aapl_1d, places=5)

            # Verify §1.3: stale price_50 / volatility_spread were dropped and recomputed from live close + blended returns
            expected_aapl_1d_10 = 0.5 * 0.00 + 0.5 * (0.09 - delta)
            expected_aapl_1d_90 = 0.5 * 0.04 + 0.5 * (0.15 - delta)
            expected_aapl_spread = expected_aapl_1d_90 - expected_aapl_1d_10
            self.assertAlmostEqual(
                float(aapl["price_50"]),
                round(105.0 * math.exp(expected_aapl_1d), 4),
                places=3,
            )
            self.assertAlmostEqual(float(aapl["volatility_spread"]), expected_aapl_spread, places=5)
            self.assertNotAlmostEqual(float(aapl["volatility_spread"]), 0.44, places=2)
            self.assertNotAlmostEqual(float(aapl["volatility_spread"]), 0.88, places=2)

            # 005930.KS (closed session): dual ret_0d_* zeroed, 1d NOT shifted
            kr = by_sym["005930.KS"]
            self.assertAlmostEqual(float(kr["last_close"]), 100.0, places=5)
            self.assertAlmostEqual(float(kr["ret_0d_50"]), 0.0, places=6)
            self.assertAlmostEqual(float(kr["ret_0d_10"]), 0.0, places=6)
            self.assertAlmostEqual(float(kr["ret_0d_90"]), 0.0, places=6)
            # ret_1d_50 = 0.5 * dual(0.05) + 0.5 * 1d_m1(0.03) (no shift!)
            self.assertAlmostEqual(float(kr["ret_1d_50"]), 0.5 * 0.05 + 0.5 * 0.03, places=5)
            # ret_2d_50 = 0.5 * dual(0.08) + 0.5 * 1d_m2(0.06) (no shift!)
            self.assertAlmostEqual(float(kr["ret_2d_50"]), 0.5 * 0.08 + 0.5 * 0.06, places=5)


if __name__ == "__main__":
    unittest.main()
