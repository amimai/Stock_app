"""Unit tests for M24, M26, M27, M28, and M29 (screener) in stock_app.multi_pass_screener."""

from __future__ import annotations

from collections import Counter
import math
import unittest

import numpy as np

from stock_app.multi_pass_screener import (
    MultiPassScreener,
    _DEFAULT_DAILY_REALIZED_VOL,
    _DEFAULT_INTRADAY_0D_DAYS,
    _TRADING_HOURS_PER_DAY,
)
from stock_app.optimizer import compute_conviction_score


class TestM24SigmaMoveAndRealizedVol(unittest.TestCase):
    def test_default_daily_realized_vol_constant(self) -> None:
        self.assertAlmostEqual(_DEFAULT_DAILY_REALIZED_VOL, 0.25 / math.sqrt(252.0), places=10)

    def test_daily_scaling(self) -> None:
        vol = 0.02
        ret = 0.04
        self.assertAlmostEqual(
            MultiPassScreener._compute_sigma_move(ret, vol, 1, "d"),
            ret / vol,
            places=8,
        )
        self.assertAlmostEqual(
            MultiPassScreener._compute_sigma_move(ret, vol, 5, "d"),
            ret / (vol * math.sqrt(5.0)),
            places=8,
        )
        self.assertAlmostEqual(
            MultiPassScreener._compute_sigma_move(ret, vol, None, "d"),
            ret / (vol * math.sqrt(5.0)),
            places=8,
        )

    def test_hourly_scaling(self) -> None:
        vol = 0.02
        ret = 0.04
        s_1h = MultiPassScreener._compute_sigma_move(ret, vol, 1, "h")
        expected_1h = ret / (vol * math.sqrt(1.0 / _TRADING_HOURS_PER_DAY))
        self.assertAlmostEqual(s_1h, expected_1h, places=8)
        s_6h = MultiPassScreener._compute_sigma_move(ret, vol, 6, "h")
        expected_6h = ret / (vol * math.sqrt(6.0 / _TRADING_HOURS_PER_DAY))
        self.assertAlmostEqual(s_6h, expected_6h, places=8)
        # 1h sigma_move should be ~sqrt(6.5)x larger than 1d for identical ret_50
        s_1d = MultiPassScreener._compute_sigma_move(ret, vol, 1, "d")
        self.assertAlmostEqual(s_1h / s_1d, math.sqrt(_TRADING_HOURS_PER_DAY), places=8)

    def test_intraday_0d_scaling(self) -> None:
        vol = 0.02
        ret = 0.04
        s_0d = MultiPassScreener._compute_sigma_move(ret, vol, 0, "d")
        expected = ret / (vol * math.sqrt(_DEFAULT_INTRADAY_0D_DAYS))
        self.assertAlmostEqual(s_0d, expected, places=8)

    def test_invalid_vol_falls_back_to_daily_default(self) -> None:
        ret = 0.03
        expected = ret / (_DEFAULT_DAILY_REALIZED_VOL * math.sqrt(5.0))
        for bad_vol in (0.0, -0.02, float("nan"), float("inf"), float("-inf")):
            self.assertAlmostEqual(
                MultiPassScreener._compute_sigma_move(ret, bad_vol, 5, "d"),
                expected,
                places=8,
            )


class TestM26AggregatePassRows(unittest.TestCase):
    def test_all_nan_and_inf_becomes_none(self) -> None:
        rows = [
            {"ticker": "AAPL", "ensemble_sign_agreement": float("nan"), "x": float("inf")},
            {"ticker": "AAPL", "ensemble_sign_agreement": float("nan"), "x": float("-inf")},
        ]
        agg = MultiPassScreener._aggregate_pass_rows(rows)
        self.assertIsNone(agg["ensemble_sign_agreement"])
        self.assertIsNone(agg["x"])
        self.assertEqual(
            MultiPassScreener._first_finite_float(agg, ("ensemble_sign_agreement",), 1.0),
            1.0,
        )

    def test_pass0_none_or_missing_is_averaged(self) -> None:
        rows = [
            {"ticker": "MSFT", "ret_2d_50": None},
            {"ticker": "MSFT", "ret_2d_50": 0.04, "extra_metric": 10.0},
            {"ticker": "MSFT", "ret_2d_50": 0.06, "extra_metric": 20.0},
        ]
        agg = MultiPassScreener._aggregate_pass_rows(rows)
        self.assertAlmostEqual(agg["ret_2d_50"], 0.05, places=8)
        self.assertAlmostEqual(agg["extra_metric"], 15.0, places=8)

    def test_preserves_booleans_and_backfills_pass0_none_bool(self) -> None:
        rows = [
            {"ticker": "NVDA", "is_top_hit": np.bool_(True), "aligned": None, "is_index": False},
            {"ticker": "NVDA", "is_top_hit": False, "aligned": np.bool_(True), "is_index": False},
        ]
        agg = MultiPassScreener._aggregate_pass_rows(rows)
        self.assertIsInstance(agg["is_top_hit"], (bool, np.bool_))
        self.assertIsInstance(agg["aligned"], bool)
        self.assertTrue(agg["aligned"])
        self.assertIs(agg["is_index"], False)


class TestM27FalsyZeroAndNanSanitization(unittest.TestCase):
    def setUp(self) -> None:
        self.screener = MultiPassScreener(registry=None, market_data=None, inference_engine=None)

    def test_zero_value_preservation_no_hourly_fallthrough(self) -> None:
        row = {
            "ticker": "AAPL",
            "last_date": "2026-01-15",
            "last_close": 100.0,
            "ret_1d_10": 0.0,
            "ret_1d_25": 0.0,
            "ret_1d_50": 0.0,
            "ret_1d_75": 0.0,
            "ret_1d_90": 0.0,
            "ret_1h_10": -0.05,
            "ret_1h_25": -0.02,
            "ret_1h_50": 0.03,
            "ret_1h_75": 0.05,
            "ret_1h_90": 0.08,
        }
        payload = self.screener.screen_row_to_prediction_payload(
            row=row,
            milestones=[1],
            quantiles=[0.10, 0.25, 0.50, 0.75, 0.90],
            screen_category="bull",
            model_type="dual",
            lookback=60,
            horizon_unit="d",
        )
        cone = payload["cone"]
        # At anchor_close=100.0 and all log-returns 0.0, all predicted prices should be 100.0
        for q_key in ("p10", "p25", "p50", "p75", "p90"):
            if q_key in cone:
                self.assertAlmostEqual(cone[q_key][-1], 100.0, places=4)

    def test_legacy_zero_preservation(self) -> None:
        row = {
            "ticker": "MSFT",
            "last_date": "2026-01-15",
            "last_close": 100.0,
            "day1_ret_50": 0.02,
            "day1_ret_10": 0.0,
            "day1_ret_90": 0.05,
        }
        payload = self.screener.screen_row_to_prediction_payload(
            row=row,
            milestones=[1],
            quantiles=[0.10, 0.50, 0.90],
            screen_category="bull",
            model_type="legacy",
            lookback=60,
        )
        # r10 must remain 0.0 (price 100.0), not r50 - 0.01 = 0.01 (price ~101.005)
        cone = payload["cone"]
        if "p10" in cone:
            self.assertAlmostEqual(cone["p10"][-1], 100.0, places=3)

    def test_nan_sanitization_and_fallback(self) -> None:
        row = {
            "ticker": "NVDA",
            "last_date": "2026-01-15",
            "last_close": float("nan"),
            "price_usd": 50.0,
            "ret_1d_10": float("nan"),
            "ret_1h_10": -0.02,
            "ret_1d_25": float("nan"),
            "ret_1d_50": 0.01,
            "ret_1d_90": 0.04,
        }
        payload = self.screener.screen_row_to_prediction_payload(
            row=row,
            milestones=[1],
            quantiles=[0.10, 0.25, 0.50, 0.90],
            screen_category="bull",
            model_type="daily",
            lookback=60,
        )
        cone = payload["cone"]
        for vals in cone.values():
            if isinstance(vals, list):
                for v in vals:
                    if isinstance(v, (int, float)):
                        self.assertTrue(math.isfinite(v))

    def test_apply_term_alignment_filter_with_nan(self) -> None:
        candidates = [
            {"ticker": "A", "ret_50": float("nan"), "aligned": True, "term_aligned": "mixed"},
            {"ticker": "B", "ret_50": 0.02, "aligned": True, "term_aligned": "bull_aligned"},
            {"ticker": "C", "ret_50": -0.02, "aligned": True, "term_aligned": "bear_aligned"},
        ]
        bull = MultiPassScreener.apply_term_alignment_filter(candidates, direction="bull")
        bear = MultiPassScreener.apply_term_alignment_filter(candidates, direction="bear")
        self.assertEqual([c["ticker"] for c in bull], ["B"])
        self.assertEqual([c["ticker"] for c in bear], ["C"])


class TestM28BalancedCohorts(unittest.TestCase):
    def test_boundary_straddling_sizes_are_exact_and_balanced(self) -> None:
        for n_eq, cf, num_passes, expected_c_size in [
            (7, 0.5, 5, 4),
            (5, 0.6, 5, 3),
            (10, 0.5, 4, 5),
        ]:
            tickers = [f"T{i}" for i in range(n_eq)]
            cohorts = MultiPassScreener._build_balanced_cohorts(
                tickers, num_passes=num_passes, cohort_fraction=cf, rng=np.random.default_rng(42)
            )
            self.assertEqual(len(cohorts), num_passes)
            counts: Counter[str] = Counter()
            for c in cohorts:
                self.assertEqual(len(c), expected_c_size)
                self.assertEqual(len(set(c)), expected_c_size)
                counts.update(c)
            self.assertEqual(sum(counts.values()), num_passes * expected_c_size)
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_edge_cases_and_determinism(self) -> None:
        self.assertEqual(
            MultiPassScreener._build_balanced_cohorts([], 3, 0.5, np.random.default_rng(1)),
            [[], [], []],
        )
        self.assertEqual(
            MultiPassScreener._build_balanced_cohorts(["T0"], 3, 0.5, np.random.default_rng(1)),
            [["T0"], ["T0"], ["T0"]],
        )
        self.assertEqual(
            MultiPassScreener._build_balanced_cohorts(["A", "B", "C"], 1, 1.0, np.random.default_rng(1)),
            [["A", "B", "C"]],
        )
        # Auto-subsample when num_passes > 1, cohort_fraction=1.0, n_eq >= 4
        tickers = [f"S{i}" for i in range(6)]
        c1 = MultiPassScreener._build_balanced_cohorts(tickers, 3, 1.0, np.random.default_rng(42))
        c2 = MultiPassScreener._build_balanced_cohorts(tickers, 3, 1.0, np.random.default_rng(42))
        self.assertEqual(c1, c2)
        for c in c1:
            self.assertEqual(len(c), 3)


class TestM29ConvictionScoreParity(unittest.TestCase):
    def test_stock_and_pool_conviction_scores(self) -> None:
        # Stock score with hit_rate=1.0, p_win=1.0, cone_sharpe=2.0, sc=1.0, ens=1.0 -> 100.0
        self.assertAlmostEqual(
            float(
                compute_conviction_score(
                    p_win=1.0,
                    cone_sharpe=2.0,
                    sign_consistency=1.0,
                    hit_rate=1.0,
                    ensemble_sign_agreement=1.0,
                )
            ),
            100.0,
            places=6,
        )
        # Pool score (hit_rate=None) renormalizes 65-point budget to 100.0
        self.assertAlmostEqual(
            float(
                compute_conviction_score(
                    p_win=1.0,
                    cone_sharpe=2.0,
                    sign_consistency=1.0,
                    hit_rate=None,
                    ensemble_sign_agreement=1.0,
                )
            ),
            100.0,
            places=6,
        )
        self.assertAlmostEqual(
            float(
                compute_conviction_score(
                    p_win=0.5,
                    cone_sharpe=0.0,
                    sign_consistency=0.0,
                    hit_rate=None,
                    ensemble_sign_agreement=0.0,
                )
            ),
            0.0,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
