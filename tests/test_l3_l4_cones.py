"""Unit tests for L3 (q_std_map core quantile synthesis) and L4 (hourly market-hours projection & split-adjusted anchor_close)."""

import json
import math
import unittest

import numpy as np
import pandas as pd

from stock_app.cones import (
    _project_future_hourly_timestamps,
    build_cone_and_summary,
    enrich_prediction_with_realized,
)


ALL_SEVEN_KEYS = {"q05", "q10", "q25", "q50", "q75", "q90", "q95"}


class TestL3QStdMapSynthesis(unittest.TestCase):
    def test_single_quantile_q50_synthesizes_all_seven_stds(self):
        cone, _ = build_cone_and_summary(
            anchor_date="2026-03-06",
            anchor_close=100.0,
            milestones=[1],
            quantiles=[0.50],
            pred_cum_returns=np.array([[0.01]]),
            sample_std=np.array([[0.04]]),
        )
        stds = cone["milestones"][0]["stds"]
        self.assertEqual(set(stds.keys()), ALL_SEVEN_KEYS)
        for k in ALL_SEVEN_KEYS:
            self.assertAlmostEqual(stds[k], 0.04, places=6)

    def test_single_quantile_q25_synthesizes_all_seven_stds(self):
        cone, _ = build_cone_and_summary(
            anchor_date="2026-03-06",
            anchor_close=100.0,
            milestones=[1],
            quantiles=[0.25],
            pred_cum_returns=np.array([[-0.01]]),
            sample_std=np.array([[0.03]]),
        )
        stds = cone["milestones"][0]["stds"]
        self.assertEqual(set(stds.keys()), ALL_SEVEN_KEYS)
        for k in ALL_SEVEN_KEYS:
            self.assertAlmostEqual(stds[k], 0.03, places=6)

    def test_two_quantile_q10_q90_synthesizes_core_and_derived_stds(self):
        cone, _ = build_cone_and_summary(
            anchor_date="2026-03-06",
            anchor_close=100.0,
            milestones=[1],
            quantiles=[0.10, 0.90],
            pred_cum_returns=np.array([[-0.02, 0.02]]),
            sample_std=np.array([[0.02, 0.06]]),
        )
        stds = cone["milestones"][0]["stds"]
        self.assertEqual(set(stds.keys()), ALL_SEVEN_KEYS)
        self.assertAlmostEqual(stds["q05"], 0.02, places=6)
        self.assertAlmostEqual(stds["q10"], 0.02, places=6)
        self.assertAlmostEqual(stds["q25"], 0.03, places=6)
        self.assertAlmostEqual(stds["q50"], 0.04, places=6)
        self.assertAlmostEqual(stds["q75"], 0.05, places=6)
        self.assertAlmostEqual(stds["q90"], 0.06, places=6)
        self.assertAlmostEqual(stds["q95"], 0.06, places=6)


class TestL4HourlyMarketHoursProjection(unittest.TestCase):
    def test_naive_friday_rollover_skips_overnight_and_weekend(self):
        idx = pd.to_datetime(["2026-03-06 14:30:00", "2026-03-06 15:30:00"])
        df = pd.DataFrame({"Close": [100.0, 101.0]}, index=idx)
        cone, _ = build_cone_and_summary(
            anchor_date="2026-03-06",
            anchor_close=100.0,
            milestones=[1, 2, 3, 8],
            quantiles=[0.10, 0.50, 0.90],
            pred_cum_returns=np.array(
                [
                    [-0.01, 0.005, 0.02],
                    [-0.02, 0.01, 0.03],
                    [-0.03, 0.015, 0.04],
                    [-0.05, 0.02, 0.06],
                ]
            ),
            horizon_unit="h",
            anchor_timestamp="2026-03-06T14:30:00",
        )
        pred = {
            "anchor_date": "2026-03-06",
            "anchor_timestamp": "2026-03-06T14:30:00",
            "anchor_close": 100.0,
            "horizon_unit": "h",
            "cone": cone,
        }
        enriched = enrich_prediction_with_realized(pred, df)
        daily_cone = enriched["cone"]["daily_cone"]

        # step 0 = Fri 14:30 (realized), step 1 = Fri 15:30 (realized)
        self.assertEqual(daily_cone[0]["timestamp"], "2026-03-06T14:30:00")
        self.assertEqual(daily_cone[1]["timestamp"], "2026-03-06T15:30:00")
        # step 2 = Mon 09:30, step 3 = Mon 10:30, ..., step 8 = Mon 15:30
        self.assertEqual(daily_cone[2]["timestamp"], "2026-03-09T09:30:00")
        self.assertEqual(daily_cone[3]["timestamp"], "2026-03-09T10:30:00")
        self.assertEqual(daily_cone[8]["timestamp"], "2026-03-09T15:30:00")

        for pt in daily_cone[2:]:
            ts = pd.to_datetime(pt["timestamp"])
            self.assertLess(ts.weekday(), 5)
            self.assertGreaterEqual(ts.hour, 9)
            self.assertLessEqual(ts.hour, 15)

    def test_tz_aware_eastern_and_utc_rollover_across_dst(self):
        # 2026-03-08 is US DST spring-forward
        last_et = pd.Timestamp("2026-03-06 15:30:00", tz="America/New_York")
        proj_et = _project_future_hourly_timestamps(last_et, 3)
        self.assertEqual(proj_et[0], pd.Timestamp("2026-03-09 09:30:00", tz="America/New_York"))
        self.assertEqual(proj_et[1], pd.Timestamp("2026-03-09 10:30:00", tz="America/New_York"))
        self.assertEqual(proj_et[2], pd.Timestamp("2026-03-09 11:30:00", tz="America/New_York"))

        # Same instant in UTC (15:30 EST = 20:30 UTC; Mon 09:30 EDT = 13:30 UTC)
        last_utc = last_et.tz_convert("UTC")
        proj_utc = _project_future_hourly_timestamps(last_utc, 2)
        self.assertEqual(str(proj_utc[0].tz), "UTC")
        self.assertEqual(proj_utc[0], pd.Timestamp("2026-03-09 13:30:00", tz="UTC"))
        self.assertEqual(proj_utc[1], pd.Timestamp("2026-03-09 14:30:00", tz="UTC"))

    def test_top_of_hour_session_preserved(self):
        last_ts = pd.Timestamp("2026-03-06 16:00:00")
        proj = _project_future_hourly_timestamps(last_ts, 2)
        self.assertEqual(proj[0], pd.Timestamp("2026-03-09 10:00:00"))
        self.assertEqual(proj[1], pd.Timestamp("2026-03-09 11:00:00"))


class TestL4SplitAdjustedAnchorClose(unittest.TestCase):
    def test_post_split_realized_metrics_and_no_mutation(self):
        # Stored prediction on pre-split 1000.0 scale
        rets = {
            "q05": -0.03,
            "q10": -0.02,
            "q25": -0.01,
            "q50": 0.01,
            "q75": 0.02,
            "q90": 0.03,
            "q95": 0.04,
        }
        prices = {k: round(1000.0 * math.exp(v), 4) for k, v in rets.items()}
        pred = {
            "anchor_date": "2026-03-05",
            "anchor_close": 1000.0,
            "horizon_unit": "d",
            "cone": {
                "anchor_date": "2026-03-05",
                "anchor_close": 1000.0,
                "horizon_unit": "d",
                "milestones": [
                    {
                        "step": 1,
                        "horizon_days": 1,
                        "horizon_unit": "d",
                        "horizon_key": "1d",
                        "returns": dict(rets),
                        "prices": dict(prices),
                    }
                ],
            },
        }
        # Post 10:1 split df: anchor bar is 100.0, next bar is 101.005 (log ret ≈ +0.01)
        idx = pd.to_datetime(["2026-03-05", "2026-03-06"])
        df = pd.DataFrame({"Close": [100.0, 101.005]}, index=idx)

        enriched = enrich_prediction_with_realized(pred, df)

        # Stored pred["anchor_close"] must not be mutated
        self.assertEqual(pred["anchor_close"], 1000.0)
        self.assertEqual(enriched["anchor_close"], 1000.0)
        self.assertEqual(enriched["cone"]["effective_anchor_close"], 100.0)

        m1 = enriched["cone"]["milestones"][0]
        self.assertAlmostEqual(m1["actual_return"], math.log(101.005 / 100.0), places=5)
        self.assertAlmostEqual(m1["error_pct"], 0.0, places=4)
        self.assertIs(m1["in_50_band"], True)
        self.assertIs(m1["in_80_band"], True)
        self.assertIs(m1["in_90_band"], True)
        self.assertIs(m1["direction_correct"], True)

        self.assertAlmostEqual(
            enriched["realized"]["latest_return_since_anchor"],
            math.log(101.005 / 100.0),
            places=5,
        )
        # daily_cone prices should align with 100.0 scale
        self.assertAlmostEqual(
            enriched["cone"]["daily_cone"][1]["prices"]["q50"],
            round(100.0 * math.exp(0.01), 4),
            places=3,
        )
        json.dumps(enriched, allow_nan=False)

    def test_non_finite_or_zero_df_anchor_close_falls_back_to_stored(self):
        cone, _ = build_cone_and_summary(
            anchor_date="2026-03-05",
            anchor_close=100.0,
            milestones=[1],
            quantiles=[0.10, 0.50, 0.90],
            pred_cum_returns=np.array([[-0.02, 0.01, 0.03]]),
        )
        pred = {
            "anchor_date": "2026-03-05",
            "anchor_close": 100.0,
            "horizon_unit": "d",
            "cone": cone,
        }
        idx = pd.to_datetime(["2026-03-05", "2026-03-06"])
        df = pd.DataFrame({"Close": [float("inf"), 101.0]}, index=idx)

        enriched = enrich_prediction_with_realized(pred, df)
        self.assertEqual(enriched["cone"]["effective_anchor_close"], 100.0)
        self.assertAlmostEqual(
            enriched["cone"]["milestones"][0]["actual_return"],
            math.log(101.0 / 100.0),
            places=5,
        )
        json.dumps(enriched, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
