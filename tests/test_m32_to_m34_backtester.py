"""Unit tests for Medium Bugs M32 (backtester), M33, and M34 in stock_app/backtester.py."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import stock_app.backtester as backtester_mod
from stock_app.backtester import RollingBacktester


def _make_member_eval(
    run_id: str,
    dates: List[str],
    tickers: List[str],
    milestones: List[int],
    seed: int = 0,
    nan_dates: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Builds a synthetic precomputed_eval dict for RollingBacktester.preview_or_evaluate_ensemble."""
    rng = np.random.default_rng(seed)
    quantiles = [0.1, 0.5, 0.9]
    H = len(milestones)
    Q = len(quantiles)

    sample_dates: List[str] = []
    sample_tickers: List[str] = []
    for d in dates:
        for t in tickers:
            sample_dates.append(d)
            sample_tickers.append(t)

    N = len(sample_dates)
    targets = rng.normal(0.015, 0.02, size=(N, H)).astype(np.float32)
    # Give predictions positive correlation with targets so returns/sharpe are non-zero
    q50 = targets * 0.6 + rng.normal(0.005, 0.005, size=(N, H)).astype(np.float32)
    preds = np.stack([q50 - 0.02, q50, q50 + 0.02], axis=-1).astype(np.float32)

    if nan_dates:
        nan_set = set(nan_dates)
        for idx, d in enumerate(sample_dates):
            if d in nan_set:
                targets[idx, :] = np.nan

    return {
        "run_id": run_id,
        "window_start": dates[0],
        "window_end": dates[-1],
        "milestones": list(milestones),
        "quantiles": list(quantiles),
        "is_dual": False,
        "metrics_top5": {"ic_median": 0.12},
        "_raw_preds": preds,
        "_raw_targets": targets,
        "_dates": np.array(sample_dates, dtype=object),
        "_tickers": np.array(sample_tickers, dtype=object),
    }


def _make_backtester(tmp_dir: str) -> RollingBacktester:
    market_data = SimpleNamespace(loader=None, data_dir=Path(tmp_dir))
    bt = RollingBacktester(
        registry=SimpleNamespace(),
        market_data=market_data,
        inference_engine=SimpleNamespace(),
        eval_cache_dir=Path(tmp_dir) / "eval_cache",
    )
    # Avoid touching real SPY parquet files
    bt.get_spy_forward_returns = MagicMock(return_value={})
    return bt


class TestM32NormalizeBacktestMode(unittest.TestCase):
    """M32: _normalize_backtest_mode canonicalizes all ranking_mode aliases via optimizer.normalize_ranking_mode."""

    def test_aliases_canonicalized(self) -> None:
        cases = [
            ("median", "q50"),
            ("sharpe", "cone_sharpe"),
            (" Sharpe ", "cone_sharpe"),
            ("prob_positive", "win_prob"),
            ("PROB_POSITIVE", "win_prob"),
            ("consensus", "conviction"),
            ("q50", "q50"),
            ("cone_sharpe", "cone_sharpe"),
            ("win_prob", "win_prob"),
            ("convexity", "convexity"),
            ("conviction", "conviction"),
            (None, "q50"),
            ("", "q50"),
            ("unknown_mode", "q50"),
        ]
        for raw, expected in cases:
            with self.subTest(ranking_mode=raw):
                _, _, _, eff_ranking, _ = RollingBacktester._normalize_backtest_mode(
                    ranking_mode=raw
                )
                self.assertEqual(eff_ranking, expected)


class TestM33DisjointMilestonesAndTopK(unittest.TestCase):
    """M33: Disjoint ensemble milestones fallback & non-hardcoded constituent backtest_top_k."""

    def test_disjoint_milestones_no_crash_and_nonzero_fallback_metrics(self) -> None:
        dates = [f"2026-01-{i + 1:02d}" for i in range(20)]
        tickers = [f"T{k}" for k in range(8)]
        ev_a = _make_member_eval("model_a", dates, tickers, milestones=[1, 2], seed=101)
        ev_b = _make_member_eval("model_b", dates, tickers, milestones=[5, 10], seed=202)

        with tempfile.TemporaryDirectory() as tmp:
            bt = _make_backtester(tmp)
            res = bt.preview_or_evaluate_ensemble(
                member_run_ids=["model_a", "model_b"],
                db=None,
                optimizer_mode="equal",
                trading_days=20,
                precomputed_evals={"model_a": ev_a, "model_b": ev_b},
                long_k=3,
                short_k=0,
            )

        self.assertEqual(len(res["constituents"]), 2)
        c_b = res["constituents"][1]
        self.assertEqual(c_b["run_id"], "model_b")
        self.assertTrue(math.isfinite(c_b["ic_common_horizons"]))

        mc_b = res["equity_curves"]["members"]["model_b"]
        self.assertEqual(mc_b["horizon"], "5d")
        self.assertAlmostEqual(c_b["actual_return"], float(mc_b["actual_return"]), places=6)
        self.assertAlmostEqual(c_b["sharpe"], float(mc_b["sharpe"]), places=6)
        self.assertNotEqual(c_b["actual_return"], 0.0)

    def test_constituent_compute_quantile_metrics_receives_effective_top_k(self) -> None:
        dates = [f"2026-01-{i + 1:02d}" for i in range(15)]
        tickers = [f"T{k}" for k in range(12)]
        ev_a = _make_member_eval("model_a", dates, tickers, milestones=[1, 2], seed=11)
        ev_b = _make_member_eval("model_b", dates, tickers, milestones=[1, 2], seed=22)

        for long_k, short_k, expected_k in [(10, 0, 10), (0, 7, 7)]:
            with self.subTest(long_k=long_k, short_k=short_k):
                recorded_k: List[int] = []
                real_fn = backtester_mod.compute_quantile_metrics

                def _spy_qm(*args: Any, **kwargs: Any) -> Dict[str, Any]:
                    recorded_k.append(int(kwargs.get("backtest_top_k", -1)))
                    if real_fn is not None:
                        return real_fn(*args, **kwargs)
                    return {"ic_median": 0.1, "ic_h1": 0.1, "ic_h2": 0.1}

                with tempfile.TemporaryDirectory() as tmp:
                    bt = _make_backtester(tmp)
                    with patch.object(backtester_mod, "compute_quantile_metrics", side_effect=_spy_qm):
                        bt.preview_or_evaluate_ensemble(
                            member_run_ids=["model_a", "model_b"],
                            db=None,
                            optimizer_mode="equal",
                            trading_days=15,
                            precomputed_evals={"model_a": ev_a, "model_b": ev_b},
                            long_k=long_k,
                            short_k=short_k,
                        )

                # Last 2 calls are the 2 constituents
                self.assertGreaterEqual(len(recorded_k), 2)
                self.assertEqual(recorded_k[-2:], [expected_k, expected_k])


class TestM34AlignedWindowMetadata(unittest.TestCase):
    """M34: Ensemble window_start/window_end/effective_trading_days reflect post-filter aligned_dates."""

    def test_cross_milestone_shifted_windows_and_order_invariance(self) -> None:
        dates_a = [f"2026-01-{i:02d}" for i in range(5, 21)]  # 2026-01-05 .. 2026-01-20
        dates_b = [f"2026-01-{i:02d}" for i in range(1, 16)]  # 2026-01-01 .. 2026-01-15
        tickers = [f"T{k}" for k in range(6)]

        ev_a = _make_member_eval("model_a", dates_a, tickers, milestones=[1, 2], seed=31)
        ev_b = _make_member_eval("model_b", dates_b, tickers, milestones=[1, 2, 5], seed=32)

        with tempfile.TemporaryDirectory() as tmp:
            bt = _make_backtester(tmp)
            res_ab = bt.preview_or_evaluate_ensemble(
                member_run_ids=["model_a", "model_b"],
                db=None,
                optimizer_mode="equal",
                trading_days=16,
                precomputed_evals={"model_a": ev_a, "model_b": ev_b},
            )
            res_ba = bt.preview_or_evaluate_ensemble(
                member_run_ids=["model_b", "model_a"],
                db=None,
                optimizer_mode="equal",
                trading_days=16,
                precomputed_evals={"model_a": ev_a, "model_b": ev_b},
            )

        self.assertEqual(res_ab["window_start"], "2026-01-05")
        self.assertEqual(res_ab["window_end"], "2026-01-15")
        self.assertEqual(res_ab["trading_days"], 16)
        self.assertEqual(res_ab["effective_trading_days"], 11)

        # Invariant to member ordering
        self.assertEqual(res_ba["window_start"], res_ab["window_start"])
        self.assertEqual(res_ba["window_end"], res_ab["window_end"])
        self.assertEqual(res_ba["effective_trading_days"], res_ab["effective_trading_days"])

    def test_nan_target_filtering_updates_window_bounds_and_persistence(self) -> None:
        dates_a = [f"2026-01-{i:02d}" for i in range(5, 21)]
        dates_b = [f"2026-01-{i:02d}" for i in range(1, 16)]
        tickers = [f"T{k}" for k in range(6)]

        # Drop first and last overlapping dates via NaN targets
        ev_a = _make_member_eval(
            "model_a", dates_a, tickers, milestones=[1, 2], seed=41,
            nan_dates=["2026-01-05", "2026-01-15"],
        )
        ev_b = _make_member_eval("model_b", dates_b, tickers, milestones=[1, 2, 5], seed=42)

        mock_db = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            bt = _make_backtester(tmp)
            res = bt.preview_or_evaluate_ensemble(
                member_run_ids=["model_a", "model_b"],
                optimizer_mode="equal",
                trading_days=16,
                precomputed_evals={"model_a": ev_a, "model_b": ev_b},
                save_config={"config_id": "ens_test_m34", "name": "M34 Test"},
                db=mock_db,
            )

        self.assertEqual(res["window_start"], "2026-01-06")
        self.assertEqual(res["window_end"], "2026-01-14")
        self.assertEqual(res["effective_trading_days"], 9)

        # Verify _persist_ensemble passed the aligned window bounds to db.save_model_evaluation
        mock_db.save_model_evaluation.assert_called_once()
        _, kwargs = mock_db.save_model_evaluation.call_args
        self.assertEqual(kwargs["window_start"], "2026-01-06")
        self.assertEqual(kwargs["window_end"], "2026-01-14")


if __name__ == "__main__":
    unittest.main()
