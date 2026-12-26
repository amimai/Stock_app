"""Unit tests for Low Bugs L8 and L9 in stock_app/backtester.py."""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from stock_app.backtester import FEATURE_COLUMNS, RollingBacktester


def _make_backtester(tmp_dir: str) -> RollingBacktester:
    market_data = SimpleNamespace(loader=None, data_dir=Path(tmp_dir))
    return RollingBacktester(
        registry=SimpleNamespace(),
        market_data=market_data,
        inference_engine=SimpleNamespace(),
        eval_cache_dir=Path(tmp_dir) / "eval_cache",
    )


class TestL8CurveArrayKeys(unittest.TestCase):
    def test_curve_array_keys_include_leg_navs(self) -> None:
        self.assertIn("long_leg_nav", RollingBacktester._CURVE_ARRAY_KEYS)
        self.assertIn("short_leg_nav", RollingBacktester._CURVE_ARRAY_KEYS)

    def test_format_per_horizon_excludes_leg_navs_from_top_level_and_defaults_to_list(self) -> None:
        curves5 = {
            "1d": {
                "actual_return": 0.05,
                "portfolio_nav": [1.0, 1.05],
                "long_leg_nav": [1.0, 1.08],
                "short_leg_nav": [1.0, 0.97],
            },
            "2d": {},
        }
        curves10 = {
            "1d": {
                "actual_return": 0.03,
                "portfolio_nav": [1.0, 1.03],
                "long_leg_nav": [1.0, 1.04],
                "short_leg_nav": [1.0, 0.99],
            },
            "2d": {},
        }
        out = RollingBacktester._format_per_horizon(
            metrics={},
            curves5=curves5,
            curves10=curves10,
            milestones=[1, 2],
        )

        # Populated horizon: leg NAV arrays live under top5/top10, not top-level entry
        self.assertEqual(out["1d"]["top5"]["long_leg_nav"], [1.0, 1.08])
        self.assertEqual(out["1d"]["top5"]["short_leg_nav"], [1.0, 0.97])
        self.assertEqual(out["1d"]["top10"]["long_leg_nav"], [1.0, 1.04])
        self.assertEqual(out["1d"]["top10"]["short_leg_nav"], [1.0, 0.99])
        self.assertNotIn("long_leg_nav", out["1d"])
        self.assertNotIn("short_leg_nav", out["1d"])

        # Empty horizon: missing leg NAV arrays default to [] (not 0.0) and do not leak to top-level
        self.assertEqual(out["2d"]["top5"]["long_leg_nav"], [])
        self.assertEqual(out["2d"]["top5"]["short_leg_nav"], [])
        self.assertEqual(out["2d"]["top10"]["long_leg_nav"], [])
        self.assertEqual(out["2d"]["top10"]["short_leg_nav"], [])
        self.assertNotIn("long_leg_nav", out["2d"])
        self.assertNotIn("short_leg_nav", out["2d"])

    def test_flatten_eval_metrics_strips_leg_navs_from_persisted_payload(self) -> None:
        curves5 = {
            "1d": {
                "actual_return": 0.05,
                "portfolio_nav": [1.0, 1.05],
                "long_leg_nav": [1.0, 1.08],
                "short_leg_nav": [1.0, 0.97],
            }
        }
        curves10 = {
            "1d": {
                "actual_return": 0.03,
                "portfolio_nav": [1.0, 1.03],
                "long_leg_nav": [1.0, 1.04],
                "short_leg_nav": [1.0, 0.99],
            }
        }
        per_horizon = RollingBacktester._format_per_horizon(
            metrics={},
            curves5=curves5,
            curves10=curves10,
            milestones=[1],
        )
        payload = RollingBacktester._flatten_eval_metrics(
            m5={"ic_median": 0.1},
            m10={"ic_median": 0.08},
            per_horizon=per_horizon,
        )

        for section in (
            payload["per_horizon"]["1d"],
            payload["backtest"]["top5"]["1d"],
            payload["backtest"]["top10"]["1d"],
            payload["backtest"]["horizons"]["1d"],
        ):
            self.assertNotIn("long_leg_nav", section)
            self.assertNotIn("short_leg_nav", section)


class TestL9DualStoreAndEvalWindow(unittest.TestCase):
    def test_get_or_build_dual_store_guards_explicit_none_and_empty_hp(self) -> None:
        from src.features import HOURLY_FEATURE_COLUMNS

        expected_key = (
            "dual",
            tuple(FEATURE_COLUMNS),
            tuple(HOURLY_FEATURE_COLUMNS),
            (0, 1, 2, 3, 5),
            160,
        )
        sentinel = object()

        with tempfile.TemporaryDirectory() as tmp_dir:
            bt = _make_backtester(tmp_dir)
            bt._store_views[expected_key] = sentinel

            for hp in (
                {"milestones": None},
                {"milestones": []},
                {
                    "daily_feature_cols": None,
                    "feature_cols": None,
                    "hourly_feature_cols": None,
                    "milestones": None,
                },
            ):
                screener = SimpleNamespace(hp=hp)
                result = bt.get_or_build_dual_store(screener)
                self.assertIs(result, sentinel)

    def test_determine_eval_window_clamps_non_positive_trading_days_and_negative_milestone(self) -> None:
        calendar = [f"2025-01-{i:02d}" for i in range(1, 101)]
        with tempfile.TemporaryDirectory() as tmp_dir:
            bt = _make_backtester(tmp_dir)
            bt.get_trading_calendar = MagicMock(return_value=calendar)

            for td in (0, -5):
                eval_dates, start, end = bt.determine_eval_window(trading_days=td, max_milestone=5)
                self.assertEqual(len(eval_dates), 1)
                self.assertEqual(start, eval_dates[0])
                self.assertEqual(end, eval_dates[-1])
                self.assertEqual(end, calendar[-6])

            eval_dates, start, end = bt.determine_eval_window(trading_days=10, max_milestone=-1)
            self.assertEqual(len(eval_dates), 10)
            self.assertEqual(start, eval_dates[0])
            self.assertEqual(end, eval_dates[-1])
            self.assertEqual(end, calendar[-1])


if __name__ == "__main__":
    unittest.main()
