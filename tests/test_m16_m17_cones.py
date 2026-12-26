"""Unit tests for M16 (clamped exp in cones.py) and M17 (non-finite Close handling in cones.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest
import warnings

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import numpy as np
import pandas as pd

from stock_app.cones import (
    _MAX_ABS_LOG_RETURN,
    _safe_exp_price,
    build_cone_and_summary,
    enrich_prediction_with_realized,
)


class TestM16SafeExpPrice(unittest.TestCase):
    """Tests for M16: unbounded math.exp/np.exp clamping in stock_app/cones.py."""

    def test_build_cone_extreme_positive_log_return_no_overflow(self) -> None:
        anchor_close = 100.0
        pred_rets = np.array([[1000.0, 1000.0, 1000.0]], dtype=np.float64)
        cone, summary = build_cone_and_summary(
            anchor_date="2026-01-05",
            anchor_close=anchor_close,
            milestones=[1],
            quantiles=[0.10, 0.50, 0.90],
            pred_cum_returns=pred_rets,
        )
        expected_max = round(anchor_close * math.exp(_MAX_ABS_LOG_RETURN), 4)
        prices = cone["milestones"][0]["prices"]
        for k, v in prices.items():
            self.assertTrue(math.isfinite(v), f"{k} price not finite: {v}")
            self.assertEqual(v, expected_max)
        json.dumps(cone, allow_nan=False)
        json.dumps(summary, allow_nan=False)

    def test_build_cone_extreme_negative_log_return_finite_non_negative(self) -> None:
        anchor_close = 100.0
        pred_rets = np.array([[-1000.0, -1000.0, -1000.0]], dtype=np.float64)
        cone, summary = build_cone_and_summary(
            anchor_date="2026-01-05",
            anchor_close=anchor_close,
            milestones=[1],
            quantiles=[0.10, 0.50, 0.90],
            pred_cum_returns=pred_rets,
        )
        prices = cone["milestones"][0]["prices"]
        for k, v in prices.items():
            self.assertTrue(math.isfinite(v), f"{k} price not finite: {v}")
            self.assertGreaterEqual(v, 0.0)
        json.dumps(cone, allow_nan=False)
        json.dumps(summary, allow_nan=False)

    def test_enrich_extreme_milestone_returns_no_warning_or_inf(self) -> None:
        dates = pd.bdate_range("2026-01-01", periods=6)
        closes = [98.0, 99.0, 100.0, 101.0, 102.0, 103.0]
        df = pd.DataFrame(
            {"Open": closes, "High": closes, "Low": closes, "Close": closes},
            index=dates,
        )
        pred = {
            "anchor_date": "2026-01-05",
            "anchor_close": 100.0,
            "cone": {
                "milestones": [
                    {
                        "step": 2,
                        "horizon_days": 2,
                        "prices": {"q10": 50.0, "q50": 100.0, "q90": 200.0},
                        "returns": {"q10": -1000.0, "q50": 0.0, "q90": 1000.0},
                    }
                ]
            },
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            enriched = enrich_prediction_with_realized(pred, df)
        runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warnings, [])
        for pt in enriched["cone"]["daily_cone"]:
            for k, v in pt["prices"].items():
                self.assertTrue(math.isfinite(v), f"step {pt['step']} {k} not finite: {v}")
        json.dumps(enriched, allow_nan=False)

    def test_normal_log_returns_exact_match_and_monotonicity(self) -> None:
        anchor_close = 123.45
        for r in [-0.1, -0.02, 0.0, 0.03, 0.1]:
            self.assertEqual(
                _safe_exp_price(anchor_close, r),
                round(anchor_close * math.exp(r), 4),
            )
        pred_rets = np.array([[-0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1]], dtype=np.float64)
        cone, _ = build_cone_and_summary(
            anchor_date="2026-01-05",
            anchor_close=anchor_close,
            milestones=[1],
            quantiles=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
            pred_cum_returns=pred_rets,
        )
        p = cone["milestones"][0]["prices"]
        q_order = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]
        for i in range(len(q_order) - 1):
            self.assertLessEqual(p[q_order[i]], p[q_order[i + 1]])


class TestM17NonFiniteCloseHandling(unittest.TestCase):
    """Tests for M17: non-finite (±inf) Close prices do not leak into daily_cone or context_bars."""

    def setUp(self) -> None:
        self.anchor_date = "2026-01-05"
        self.anchor_close = 100.0
        dates = pd.bdate_range("2026-01-01", periods=8)
        closes = [98.0, 99.0, 100.0, 101.5, 103.0, 104.5, 106.0, 107.0]
        self.df = pd.DataFrame(
            {
                "Open": [c - 0.5 for c in closes],
                "High": [c + 1.0 for c in closes],
                "Low": [c - 1.0 for c in closes],
                "Close": closes,
            },
            index=dates,
        )
        self.pred = {
            "anchor_date": self.anchor_date,
            "anchor_close": self.anchor_close,
            "cone": {
                "milestones": [
                    {
                        "step": 1,
                        "horizon_days": 1,
                        "prices": {"q10": 98.0, "q50": 101.0, "q90": 104.0},
                        "returns": {"q10": -0.02, "q50": 0.01, "q90": 0.04},
                    },
                    {
                        "step": 2,
                        "horizon_days": 2,
                        "prices": {"q10": 97.0, "q50": 102.0, "q90": 107.0},
                        "returns": {"q10": -0.03, "q50": 0.02, "q90": 0.07},
                    },
                ]
            },
        }

    def test_pos_and_neg_inf_close_do_not_leak_json_serializable(self) -> None:
        df_bad = self.df.copy()
        df_bad.loc[df_bad.index[3], "Close"] = float("inf")
        df_bad.loc[df_bad.index[4], "Close"] = float("-inf")
        df_bad.loc[df_bad.index[3], "Open"] = float("nan")
        df_bad.loc[df_bad.index[4], "High"] = float("inf")

        for lightweight in (False, True):
            enriched = enrich_prediction_with_realized(self.pred, df_bad, lightweight=lightweight)
            # Must be strictly JSON serializable with allow_nan=False
            json.dumps(enriched, allow_nan=False)

            # daily_cone step 1 and 2 have None actuals instead of ±inf
            dc_by_step = {pt["step"]: pt for pt in enriched["cone"]["daily_cone"]}
            for s in (1, 2):
                self.assertIsNone(dc_by_step[s]["actual_close"])
                self.assertIsNone(dc_by_step[s]["actual_open"])
                self.assertIsNone(dc_by_step[s]["actual_high"])
                self.assertIsNone(dc_by_step[s]["actual_low"])
                self.assertIsNone(dc_by_step[s]["actual_return"])

            # context_bars excludes ±inf rows
            if not lightweight:
                ctx_dates = {cb["date"] for cb in enriched["context_bars"]}
                self.assertNotIn("2026-01-06", ctx_dates)
                self.assertNotIn("2026-01-07", ctx_dates)

    def test_all_inf_and_nan_close_returns_no_data(self) -> None:
        df_all_bad = self.df.copy()
        df_all_bad["Close"] = [float("inf"), float("-inf"), float("nan")] * 2 + [float("inf"), float("-inf")]
        enriched = enrich_prediction_with_realized(self.pred, df_all_bad)
        self.assertEqual(enriched["realized"], {"has_data": False, "elapsed_trading_days": 0})
        json.dumps(enriched, allow_nan=False)

    def test_finite_close_with_inf_ohl_falls_back_to_close(self) -> None:
        df_ohl = self.df.copy()
        df_ohl.loc[df_ohl.index[3], "Open"] = float("inf")
        df_ohl.loc[df_ohl.index[3], "High"] = float("-inf")
        df_ohl.loc[df_ohl.index[3], "Low"] = float("nan")

        enriched = enrich_prediction_with_realized(self.pred, df_ohl, lightweight=False)
        json.dumps(enriched, allow_nan=False)

        dc_step1 = [pt for pt in enriched["cone"]["daily_cone"] if pt["step"] == 1][0]
        self.assertEqual(dc_step1["actual_close"], 101.5)
        self.assertEqual(dc_step1["actual_open"], 101.5)
        self.assertEqual(dc_step1["actual_high"], 101.5)
        self.assertEqual(dc_step1["actual_low"], 101.5)

        ctx_bar = [cb for cb in enriched["context_bars"] if cb["date"] == "2026-01-06"][0]
        self.assertEqual(ctx_bar["close"], 101.5)
        self.assertEqual(ctx_bar["open"], 101.5)
        self.assertEqual(ctx_bar["high"], 101.5)
        self.assertEqual(ctx_bar["low"], 101.5)

    def test_nullable_float64_with_pd_na_and_inf(self) -> None:
        df_nullable = self.df.copy()
        df_nullable["Close"] = pd.Series(
            [98.0, pd.NA, 100.0, np.inf, 103.0, 104.5, 106.0, 107.0],
            index=self.df.index,
            dtype="Float64",
        )
        enriched = enrich_prediction_with_realized(self.pred, df_nullable, lightweight=False)
        json.dumps(enriched, allow_nan=False)
        self.assertTrue(enriched["realized"]["has_data"])


if __name__ == "__main__":
    unittest.main()
