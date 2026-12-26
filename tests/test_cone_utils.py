"""Comprehensive automated tests for cone_utils and stock_app.cones.

Tests:
1. Safe handling of legacy 3-quantile predictions in enrich_prediction_with_realized without KeyError.
2. Safe handling of None/NaN quantile values without TypeError.
3. Quantile crossing / inversion rearrangement and non-negative spreads in build_cone_and_summary.
4. Proper synthesis of 7 quantiles from 3-quantile model outputs.
5. Index collision guarding in resolve_quantile_indices for custom quantiles.
6. Milestone indexing safety when milestones do not start with 1 or have arbitrary orders.
7. Support for T+0 milestones ([0, 1, 2, 3, 5]) without duplicate interpolation.
8. Support for hourly resolution (horizon_unit='h') and timestamp matching.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List
import unittest

# Ensure Stock_app root is in sys.path
APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import numpy as np
import pandas as pd

from stock_app.cones import (
    _check_in_band,
    build_cone_and_summary,
    enrich_prediction_with_realized,
    format_horizon_key,
    resolve_quantile_indices,
    to_iso_timestamp,
    to_yyyy_mm_dd,
)


class TestResolveQuantileIndices(unittest.TestCase):
    """Tests for resolve_quantile_indices and index collision protection."""

    def test_standard_7_quantiles(self) -> None:
        quantiles = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        q_idx = resolve_quantile_indices(quantiles)
        expected = {
            "q05": 0,
            "q10": 1,
            "q25": 2,
            "q50": 3,
            "q75": 4,
            "q90": 5,
            "q95": 6,
        }
        self.assertEqual(q_idx, expected)

    def test_standard_3_quantiles(self) -> None:
        quantiles = [0.10, 0.50, 0.90]
        q_idx = resolve_quantile_indices(quantiles)
        self.assertEqual(q_idx["q10"], 0)
        self.assertEqual(q_idx["q50"], 1)
        self.assertEqual(q_idx["q90"], 2)
        self.assertIsNone(q_idx["q05"])
        self.assertIsNone(q_idx["q25"])
        self.assertIsNone(q_idx["q75"])
        self.assertIsNone(q_idx["q95"])

    def test_guard_against_collisions_custom_quantiles(self) -> None:
        # Case 1: Custom quantiles [0.05, 0.50, 0.95]
        q_idx = resolve_quantile_indices([0.05, 0.50, 0.95])
        assigned_indices = [idx for idx in q_idx.values() if idx is not None]
        self.assertEqual(len(assigned_indices), len(set(assigned_indices)))
        self.assertEqual(q_idx["q05"], 0)
        self.assertEqual(q_idx["q50"], 1)
        self.assertEqual(q_idx["q95"], 2)
        self.assertIsNone(q_idx["q10"])
        self.assertIsNone(q_idx["q90"])

        # Case 2: Custom quantiles [0.25, 0.75]
        q_idx2 = resolve_quantile_indices([0.25, 0.75])
        assigned_indices2 = [idx for idx in q_idx2.values() if idx is not None]
        self.assertEqual(len(assigned_indices2), len(set(assigned_indices2)))
        self.assertEqual(q_idx2["q25"], 0)
        self.assertEqual(q_idx2["q75"], 1)

        # Case 3: Single quantile [0.50]
        q_idx3 = resolve_quantile_indices([0.50])
        assigned_indices3 = [idx for idx in q_idx3.values() if idx is not None]
        self.assertEqual(len(assigned_indices3), len(set(assigned_indices3)))
        self.assertEqual(q_idx3["q50"], 0)
        self.assertIsNone(q_idx3["q10"])
        self.assertIsNone(q_idx3["q90"])

        # Case 4: Empty quantiles
        q_idx_empty = resolve_quantile_indices([])
        self.assertTrue(all(v is None for v in q_idx_empty.values()))


class TestEnrichPredictionWithRealized(unittest.TestCase):
    """Tests for enrich_prediction_with_realized focusing on KeyError and TypeError fixes."""

    def setUp(self) -> None:
        self.anchor_date = "2026-01-05"
        self.anchor_close = 100.0
        dates = pd.bdate_range("2026-01-01", periods=10)
        closes = [98.0, 99.0, 100.0, 101.5, 103.0, 104.5, 106.0, 107.0, 108.0, 109.0]
        self.df = pd.DataFrame(
            {
                "Open": [c - 0.5 for c in closes],
                "High": [c + 1.0 for c in closes],
                "Low": [c - 1.0 for c in closes],
                "Close": closes,
                "Volume": [1000] * 10,
            },
            index=dates,
        )

    def test_legacy_3_quantile_prediction_no_keyerror(self) -> None:
        legacy_pred: Dict[str, Any] = {
            "anchor_date": self.anchor_date,
            "anchor_close": self.anchor_close,
            "cone": {
                "milestones": [
                    {
                        "horizon_days": 1,
                        "prices": {"q10": 98.0, "q50": 101.0, "q90": 104.0},
                        "returns": {"q10": -0.02, "q50": 0.01, "q90": 0.04},
                    },
                    {
                        "horizon_days": 2,
                        "prices": {"q10": 97.0, "q50": 102.0, "q90": 107.0},
                        "returns": {"q10": -0.03, "q50": 0.02, "q90": 0.07},
                    },
                ]
            },
        }

        enriched = enrich_prediction_with_realized(legacy_pred, self.df)
        self.assertTrue(enriched["realized"]["has_data"])
        self.assertGreater(enriched["realized"]["elapsed_trading_days"], 0)

        milestones = enriched["cone"]["milestones"]
        self.assertEqual(len(milestones), 2)

        # Day 1 milestone
        m1 = milestones[0]
        self.assertTrue(m1["is_realized"])
        self.assertEqual(m1["actual_close"], 101.5)
        self.assertIsNone(m1["in_50_band"])
        self.assertIsNone(m1["in_90_band"])
        self.assertIs(m1["in_80_band"], True)
        self.assertIs(m1["direction_correct"], True)

        # Day 2 milestone
        m2 = milestones[1]
        self.assertTrue(m2["is_realized"])
        self.assertEqual(m2["actual_close"], 103.0)
        self.assertIsNone(m2["in_50_band"])
        self.assertIsNone(m2["in_90_band"])
        self.assertIs(m2["in_80_band"], True)

    def test_prediction_with_none_values_no_typeerror(self) -> None:
        none_pred: Dict[str, Any] = {
            "anchor_date": self.anchor_date,
            "anchor_close": self.anchor_close,
            "cone": {
                "milestones": [
                    {
                        "horizon_days": 1,
                        "prices": {
                            "q05": None,
                            "q10": 98.0,
                            "q25": None,
                            "q50": None,
                            "q75": 105.0,
                            "q90": 107.0,
                            "q95": None,
                        },
                        "returns": {
                            "q05": None,
                            "q10": -0.02,
                            "q25": None,
                            "q50": None,
                            "q75": 0.05,
                            "q90": 0.07,
                            "q95": None,
                        },
                    }
                ]
            },
        }

        enriched = enrich_prediction_with_realized(none_pred, self.df)
        m1 = enriched["cone"]["milestones"][0]
        self.assertIsNone(m1["in_50_band"])
        self.assertIsNone(m1["in_90_band"])
        self.assertIs(m1["in_80_band"], True)

        daily_cone = enriched["cone"]["daily_cone"]
        self.assertGreater(len(daily_cone), 0)
        for pt in daily_cone:
            self.assertIn("prices", pt)
            self.assertIn("returns", pt)
            for k in ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]:
                self.assertIsInstance(pt["returns"][k], float)
                self.assertIsInstance(pt["prices"][k], float)

    def test_enrich_with_none_or_nan_actual_close(self) -> None:
        df_inf = self.df.copy()
        df_inf.loc[df_inf.index[3], "Close"] = float("inf")

        pred = {
            "anchor_date": self.anchor_date,
            "anchor_close": self.anchor_close,
            "cone": {
                "milestones": [
                    {
                        "horizon_days": 1,
                        "prices": {
                            "q05": 97.0,
                            "q10": 98.0,
                            "q25": 99.0,
                            "q50": 100.0,
                            "q75": 102.0,
                            "q90": 104.0,
                            "q95": 105.0,
                        },
                        "returns": {
                            "q05": -0.03,
                            "q10": -0.02,
                            "q25": -0.01,
                            "q50": 0.0,
                            "q75": 0.02,
                            "q90": 0.04,
                            "q95": 0.05,
                        },
                    },
                    {
                        "horizon_days": 50,
                        "prices": {"q10": 95.0, "q50": 105.0, "q90": 115.0},
                        "returns": {"q10": -0.05, "q50": 0.05, "q90": 0.15},
                    },
                ]
            },
        }

        enriched = enrich_prediction_with_realized(pred, df_inf)
        m1 = enriched["cone"]["milestones"][0]
        self.assertIsNone(m1["actual_close"])
        self.assertIsNone(m1["in_50_band"])
        self.assertIsNone(m1["in_80_band"])
        self.assertIsNone(m1["in_90_band"])

        m2 = enriched["cone"]["milestones"][1]
        self.assertFalse(m2["is_realized"])
        self.assertIsNone(m2["actual_close"])
        self.assertIsNone(m2["in_50_band"])
        self.assertIsNone(m2["in_80_band"])
        self.assertIsNone(m2["in_90_band"])

    def test_check_in_band_helper(self) -> None:
        self.assertIsNone(_check_in_band(None, 100.0, 110.0))
        self.assertIsNone(_check_in_band(90.0, None, 110.0))
        self.assertIsNone(_check_in_band(90.0, 100.0, None))
        self.assertIsNone(_check_in_band(None, None, None))
        self.assertIsNone(_check_in_band(float("nan"), 100.0, 110.0))
        self.assertIsNone(_check_in_band(90.0, float("nan"), 110.0))
        self.assertIsNone(_check_in_band(90.0, 100.0, float("nan")))
        self.assertIsNone(_check_in_band(float("inf"), 100.0, 110.0))
        self.assertTrue(_check_in_band(90.0, 100.0, 110.0))
        self.assertFalse(_check_in_band(90.0, 120.0, 110.0))


class TestBuildConeAndSummary(unittest.TestCase):
    """Tests for build_cone_and_summary: inversion handling, 3-quantile synthesis, and milestone indexing."""

    def setUp(self) -> None:
        self.anchor_date = "2026-01-05"
        self.anchor_close = 100.0

    def test_quantile_crossing_inversion_handled_7_quantiles(self) -> None:
        milestones = [1, 2]
        quantiles = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        pred_rets = np.array(
            [
                [0.08, 0.05, 0.02, 0.00, -0.01, -0.04, -0.07],
                [0.12, 0.08, 0.04, 0.01, -0.02, -0.06, -0.10],
            ],
            dtype=np.float64,
        )

        cone, summary = build_cone_and_summary(
            anchor_date=self.anchor_date,
            anchor_close=self.anchor_close,
            milestones=milestones,
            quantiles=quantiles,
            pred_cum_returns=pred_rets,
        )

        for entry in cone["milestones"]:
            r = entry["returns"]
            p = entry["prices"]
            q_order = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]
            for i in range(len(q_order) - 1):
                self.assertLessEqual(r[q_order[i]], r[q_order[i + 1]])
                self.assertLessEqual(p[q_order[i]], p[q_order[i + 1]])

            self.assertGreaterEqual(entry["spread_50"], 0.0)
            self.assertGreaterEqual(entry["spread_80"], 0.0)
            self.assertGreaterEqual(entry["spread_90"], 0.0)
            self.assertLessEqual(entry["spread_50"], entry["spread_80"])
            self.assertLessEqual(entry["spread_80"], entry["spread_90"])

        self.assertEqual(cone["milestones"][0]["returns"]["q05"], -0.07)
        self.assertEqual(cone["milestones"][0]["returns"]["q95"], 0.08)

        self.assertGreaterEqual(summary["volatility_spread_2d"], 0.0)
        self.assertGreater(summary["skew_2d"], 0.0)

    def test_3_quantile_checkpoint_synthesis(self) -> None:
        milestones = [1, 2, 5, 20]
        quantiles = [0.10, 0.50, 0.90]
        pred_rets = np.array(
            [
                [-0.02, 0.005, 0.03],
                [-0.03, 0.010, 0.05],
                [-0.05, 0.020, 0.08],
                [-0.08, 0.030, 0.12],
            ],
            dtype=np.float64,
        )

        cone, summary = build_cone_and_summary(
            anchor_date=self.anchor_date,
            anchor_close=self.anchor_close,
            milestones=milestones,
            quantiles=quantiles,
            pred_cum_returns=pred_rets,
        )

        self.assertEqual(len(cone["milestones"]), 4)
        for entry in cone["milestones"]:
            r = entry["returns"]
            p = entry["prices"]
            q_order = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]
            for q_k in q_order:
                self.assertIn(q_k, r)
                self.assertIn(q_k, p)

            for i in range(len(q_order) - 1):
                self.assertLessEqual(r[q_order[i]], r[q_order[i + 1]])
                self.assertLessEqual(p[q_order[i]], p[q_order[i + 1]])

            self.assertGreaterEqual(entry["spread_50"], 0.0)
            self.assertGreaterEqual(entry["spread_80"], 0.0)
            self.assertGreaterEqual(entry["spread_90"], 0.0)
            self.assertLessEqual(entry["spread_50"], entry["spread_80"])
            self.assertLessEqual(entry["spread_80"], entry["spread_90"])

        dumped_cone = json.dumps(cone, allow_nan=False)
        dumped_summary = json.dumps(summary, allow_nan=False)
        self.assertNotIn("NaN", dumped_cone)
        self.assertNotIn("NaN", dumped_summary)

    def test_milestone_indexing_safety(self) -> None:
        # Case A: Milestones [5, 10, 20]
        milestones = [5, 10, 20]
        quantiles = [0.10, 0.50, 0.90]
        pred_rets = np.array(
            [
                [-0.05, 0.02, 0.08],
                [-0.07, 0.03, 0.10],
                [-0.10, 0.05, 0.15],
            ],
            dtype=np.float64,
        )

        cone, summary = build_cone_and_summary(
            anchor_date=self.anchor_date,
            anchor_close=self.anchor_close,
            milestones=milestones,
            quantiles=quantiles,
            pred_cum_returns=pred_rets,
        )

        self.assertIsNone(summary["day1_ret_50"])
        self.assertIsNone(summary["day1_price_50"])
        self.assertIsNone(summary["cum2d_ret_50"])
        self.assertIsNone(summary["price_2d_50"])
        self.assertIsNone(summary["volatility_spread_2d"])
        self.assertEqual(summary["cum5d_ret_50"], 0.02)
        self.assertEqual(summary["cum20d_ret_50"], 0.05)

        # Case B: Milestones [2, 1, 5]
        milestones_perm = [2, 1, 5]
        pred_rets_perm = np.array(
            [
                [-0.03, 0.015, 0.05],  # 2d return
                [-0.01, 0.008, 0.03],  # 1d return
                [-0.06, 0.025, 0.09],  # 5d return
            ],
            dtype=np.float64,
        )

        cone_b, summary_b = build_cone_and_summary(
            anchor_date=self.anchor_date,
            anchor_close=self.anchor_close,
            milestones=milestones_perm,
            quantiles=quantiles,
            pred_cum_returns=pred_rets_perm,
        )

        self.assertAlmostEqual(summary_b["day1_ret_50"], 0.008, places=4)
        self.assertAlmostEqual(summary_b["cum2d_ret_50"], 0.015, places=4)


class TestHourlyAndT0ConeSupport(unittest.TestCase):
    """Test suite for T+0 intraday milestones and hourly resolution support in cones.py."""

    def setUp(self) -> None:
        self.anchor_date = "2026-03-02"
        self.anchor_close = 150.0

    def test_build_cone_and_summary_t0_milestone(self) -> None:
        milestones = [0, 1, 2, 3, 5]
        quantiles = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        pred_rets = np.array(
            [
                [-0.005, -0.003, -0.001, 0.002, 0.005, 0.008, 0.012],  # T+0 (anchor day close)
                [-0.015, -0.010, -0.005, 0.008, 0.015, 0.025, 0.035],  # 1d
                [-0.025, -0.018, -0.009, 0.015, 0.028, 0.042, 0.058],  # 2d
                [-0.035, -0.025, -0.012, 0.022, 0.038, 0.055, 0.075],  # 3d
                [-0.050, -0.035, -0.018, 0.030, 0.050, 0.075, 0.100],  # 5d
            ],
            dtype=np.float64,
        )

        cone, summary = build_cone_and_summary(
            anchor_date=self.anchor_date,
            anchor_close=self.anchor_close,
            milestones=milestones,
            quantiles=quantiles,
            pred_cum_returns=pred_rets,
            horizon_unit="d",
        )

        self.assertEqual(len(cone["milestones"]), 5)
        m0 = cone["milestones"][0]
        self.assertEqual(m0["step"], 0)
        self.assertEqual(m0["horizon_days"], 0)
        self.assertEqual(m0["horizon_key"], "0d")
        self.assertAlmostEqual(m0["returns"]["q50"], 0.002, places=4)
        self.assertAlmostEqual(m0["prices"]["q50"], 150.0 * math.exp(0.002), places=4)

        # Horizons map in summary
        self.assertIn("0d", summary["horizons"])
        self.assertIn("1d", summary["horizons"])
        self.assertEqual(summary["horizons"]["0d"]["horizon_key"], "0d")
        self.assertAlmostEqual(summary["horizons"]["0d"]["ret_50"], 0.002, places=4)

    def test_enrich_prediction_with_t0_milestone_no_duplicate_interpolation(self) -> None:
        """Ensures keyframes_steps does not prepend duplicate step 0 when 0 is already in milestones."""
        dates = pd.bdate_range("2026-03-02", periods=7)
        closes = [150.0, 151.0, 153.0, 155.0, 157.0, 159.0, 161.0]
        df = pd.DataFrame(
            {
                "Open": [c - 0.5 for c in closes],
                "High": [c + 1.0 for c in closes],
                "Low": [c - 1.0 for c in closes],
                "Close": closes,
                "Volume": [100000] * len(closes),
            },
            index=dates,
        )

        pred = {
            "anchor_date": "2026-03-02",
            "anchor_close": 150.0,
            "horizon_unit": "d",
            "cone": {
                "horizon_unit": "d",
                "milestones": [
                    {
                        "step": 0,
                        "horizon_days": 0,
                        "horizon_key": "0d",
                        "prices": {"q10": 149.0, "q50": 150.5, "q90": 152.0},
                        "returns": {"q10": -0.006, "q50": 0.003, "q90": 0.013},
                    },
                    {
                        "step": 1,
                        "horizon_days": 1,
                        "horizon_key": "1d",
                        "prices": {"q10": 148.0, "q50": 151.5, "q90": 154.0},
                        "returns": {"q10": -0.013, "q50": 0.010, "q90": 0.026},
                    },
                ],
            },
        }

        enriched = enrich_prediction_with_realized(pred, df)
        self.assertTrue(enriched["realized"]["has_data"])
        ms = enriched["cone"]["milestones"]
        self.assertEqual(len(ms), 2)
        m0 = ms[0]
        self.assertEqual(m0["step"], 0)
        self.assertTrue(m0["is_realized"])
        self.assertEqual(m0["actual_close"], 150.0)
        self.assertEqual(ms[1]["actual_close"], 151.0)

        daily_cone = enriched["cone"]["daily_cone"]
        self.assertEqual(len(daily_cone), 2)
        self.assertEqual([p["step"] for p in daily_cone], [0, 1])
        self.assertEqual([p["date"] for p in daily_cone], ["2026-03-02", "2026-03-03"])

    def test_build_cone_and_summary_hourly_horizon(self) -> None:
        milestones = [1, 2, 4, 8]
        quantiles = [0.10, 0.50, 0.90]
        pred_rets = np.array(
            [
                [-0.005, 0.002, 0.008],  # 1h
                [-0.008, 0.004, 0.014],  # 2h
                [-0.012, 0.007, 0.022],  # 4h
                [-0.018, 0.012, 0.035],  # 8h
            ],
            dtype=np.float64,
        )

        anchor_ts = "2026-03-02T10:30:00"
        cone, summary = build_cone_and_summary(
            anchor_date="2026-03-02",
            anchor_close=100.0,
            milestones=milestones,
            quantiles=quantiles,
            pred_cum_returns=pred_rets,
            horizon_unit="h",
            anchor_timestamp=anchor_ts,
        )

        self.assertEqual(cone["horizon_unit"], "h")
        self.assertEqual(cone["anchor_timestamp"], anchor_ts)
        self.assertEqual(summary["horizon_unit"], "h")

        # Flat daily keys should be None for hourly forecasts
        self.assertIsNone(summary.get("day1_ret_50"))
        self.assertIsNone(summary.get("cum2d_ret_50"))

        # Hourly horizons dictionary should be populated
        self.assertIn("1h", summary["horizons"])
        self.assertIn("2h", summary["horizons"])
        self.assertIn("4h", summary["horizons"])
        self.assertIn("8h", summary["horizons"])
        self.assertAlmostEqual(summary["horizons"]["1h"]["ret_50"], 0.002, places=4)

    def test_enrich_prediction_hourly_timestamp_matching(self) -> None:
        timestamps = pd.date_range("2026-03-02 09:30:00", periods=6, freq="h")
        closes = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
        df = pd.DataFrame(
            {
                "Open": [c - 0.2 for c in closes],
                "High": [c + 0.5 for c in closes],
                "Low": [c - 0.5 for c in closes],
                "Close": closes,
                "Volume": [5000] * len(closes),
            },
            index=timestamps,
        )

        pred = {
            "anchor_date": "2026-03-02",
            "anchor_timestamp": "2026-03-02T10:30:00",
            "anchor_close": 101.0,
            "horizon_unit": "h",
            "cone": {
                "horizon_unit": "h",
                "anchor_timestamp": "2026-03-02T10:30:00",
                "milestones": [
                    {
                        "step": 1,
                        "horizon_days": 1,
                        "horizon_key": "1h",
                        "horizon_unit": "h",
                        "prices": {"q10": 100.0, "q50": 102.0, "q90": 104.0},
                        "returns": {"q10": -0.01, "q50": 0.01, "q90": 0.03},
                    }
                ],
            },
        }

        enriched = enrich_prediction_with_realized(pred, df, lightweight=False)
        self.assertTrue(enriched["realized"]["has_data"])
        daily_cone = enriched["cone"]["daily_cone"]
        self.assertGreaterEqual(len(daily_cone), 2)
        self.assertEqual(daily_cone[0]["timestamp"], "2026-03-02T10:30:00")
        self.assertEqual(daily_cone[1]["timestamp"], "2026-03-02T11:30:00")
        self.assertEqual(enriched["cone"]["milestones"][0]["actual_close"], 102.0)

    def test_daily_cone_omits_timestamp_matching_1d_bars(self) -> None:
        from stock_app.market_data import MarketDataService

        dates = pd.bdate_range("2026-03-02", periods=6)
        closes = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
        df_1d = pd.DataFrame(
            {
                "Open": [c - 0.5 for c in closes],
                "High": [c + 1.0 for c in closes],
                "Low": [c - 1.0 for c in closes],
                "Close": closes,
                "Volume": [10000] * len(closes),
            },
            index=dates,
        )

        pred_1d = {
            "anchor_date": "2026-03-02",
            "anchor_close": 100.0,
            "horizon_unit": "d",
            "cone": {
                "horizon_unit": "d",
                "milestones": [
                    {
                        "step": 1,
                        "horizon_days": 1,
                        "horizon_key": "1d",
                        "prices": {"q10": 98.0, "q50": 101.0, "q90": 104.0},
                        "returns": {"q10": -0.02, "q50": 0.01, "q90": 0.04},
                    },
                    {
                        "step": 5,
                        "horizon_days": 5,
                        "horizon_key": "5d",
                        "prices": {"q10": 95.0, "q50": 105.0, "q90": 115.0},
                        "returns": {"q10": -0.05, "q50": 0.05, "q90": 0.15},
                    },
                ],
            },
        }

        enriched = enrich_prediction_with_realized(pred_1d, df_1d, lightweight=False)
        bars_1d = MarketDataService.__new__(MarketDataService).serialize_ohlcv_bars(
            df_1d, interval="1d"
        )
        bar_keys_1d = {b.get("timestamp") or b.get("date") for b in bars_1d}

        daily_cone = enriched["cone"]["daily_cone"]
        self.assertEqual(len(daily_cone), 6)
        for pt in daily_cone:
            self.assertNotIn("timestamp", pt)
            self.assertIn(pt["date"], bar_keys_1d)

        context_bars = enriched["context_bars"]
        self.assertGreater(len(context_bars), 0)
        for cb in context_bars:
            self.assertNotIn("timestamp", cb)
            self.assertIn(cb["date"], bar_keys_1d)

        for m in enriched["cone"]["milestones"]:
            self.assertIsNone(m["target_timestamp"])
            self.assertIn(m["target_date"], bar_keys_1d)

    def test_dual_1d_1h_cone_omits_daily_timestamp_preserves_anchor_timestamp(self) -> None:
        dates = pd.bdate_range("2026-03-02", periods=7)
        closes = [150.0, 151.0, 153.0, 155.0, 157.0, 159.0, 161.0]
        df_1d = pd.DataFrame(
            {
                "Open": [c - 0.5 for c in closes],
                "High": [c + 1.0 for c in closes],
                "Low": [c - 1.0 for c in closes],
                "Close": closes,
                "Volume": [100000] * len(closes),
            },
            index=dates,
        )

        anchor_ts = "2026-03-02T15:30:00+00:00"
        pred_dual = {
            "anchor_date": "2026-03-02",
            "anchor_timestamp": anchor_ts,
            "anchor_close": 150.0,
            "horizon_unit": "d",
            "cone": {
                "horizon_unit": "d",
                "anchor_timestamp": anchor_ts,
                "milestones": [
                    {
                        "step": s,
                        "horizon_days": s,
                        "horizon_key": f"{s}d",
                        "prices": {"q10": 148.0, "q50": 150.0 + s, "q90": 155.0 + s},
                        "returns": {"q10": -0.013, "q50": 0.005 * s, "q90": 0.03 + 0.005 * s},
                    }
                    for s in [0, 1, 2, 3, 5]
                ],
            },
        }

        enriched = enrich_prediction_with_realized(pred_dual, df_1d, lightweight=False)
        self.assertEqual(enriched["anchor_timestamp"], anchor_ts)
        self.assertEqual(enriched["cone"]["anchor_timestamp"], anchor_ts)
        for pt in enriched["cone"]["daily_cone"]:
            self.assertNotIn("timestamp", pt)
            self.assertEqual(len(pt["date"]), 10)
        for cb in enriched["context_bars"]:
            self.assertNotIn("timestamp", cb)
        for m in enriched["cone"]["milestones"]:
            self.assertIsNone(m["target_timestamp"])

    def test_hourly_cone_preserves_timestamp_matching_1h_bars(self) -> None:
        from stock_app.market_data import MarketDataService

        timestamps = pd.date_range("2026-03-02 09:30:00", periods=6, freq="h")
        closes = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
        df_1h = pd.DataFrame(
            {
                "Open": [c - 0.2 for c in closes],
                "High": [c + 0.5 for c in closes],
                "Low": [c - 0.5 for c in closes],
                "Close": closes,
                "Volume": [5000] * len(closes),
            },
            index=timestamps,
        )

        pred_1h = {
            "anchor_date": "2026-03-02",
            "anchor_timestamp": "2026-03-02T10:30:00",
            "anchor_close": 101.0,
            "horizon_unit": "h",
            "cone": {
                "horizon_unit": "h",
                "anchor_timestamp": "2026-03-02T10:30:00",
                "milestones": [
                    {
                        "step": 1,
                        "horizon_days": 1,
                        "horizon_key": "1h",
                        "horizon_unit": "h",
                        "prices": {"q10": 100.0, "q50": 102.0, "q90": 104.0},
                        "returns": {"q10": -0.01, "q50": 0.01, "q90": 0.03},
                    },
                    {
                        "step": 3,
                        "horizon_days": 3,
                        "horizon_key": "3h",
                        "horizon_unit": "h",
                        "prices": {"q10": 99.0, "q50": 104.0, "q90": 108.0},
                        "returns": {"q10": -0.02, "q50": 0.03, "q90": 0.07},
                    },
                ],
            },
        }

        enriched = enrich_prediction_with_realized(pred_1h, df_1h, lightweight=False)
        bars_1h = MarketDataService.__new__(MarketDataService).serialize_ohlcv_bars(
            df_1h, interval="1h"
        )
        bar_ts_1h = {b["timestamp"] for b in bars_1h}

        daily_cone = enriched["cone"]["daily_cone"]
        self.assertEqual(len(daily_cone), 4)
        for pt in daily_cone:
            self.assertIn("timestamp", pt)
            self.assertIn(pt["timestamp"], bar_ts_1h)

        context_bars = enriched["context_bars"]
        self.assertGreater(len(context_bars), 0)
        for cb in context_bars:
            self.assertIn("timestamp", cb)
            self.assertIn(cb["timestamp"], bar_ts_1h)

        for m in enriched["cone"]["milestones"]:
            self.assertIsNotNone(m["target_timestamp"])
            self.assertIn(m["target_timestamp"], bar_ts_1h)


if __name__ == "__main__":
    unittest.main()
