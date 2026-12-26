"""Unit tests for Critical Bug C2: Strictly OOF ensemble weight evaluation & honest is_strictly_oos."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import unittest
from unittest.mock import patch

import numpy as np

from stock_app.backtester import RollingBacktester
from stock_app.optimizer import (
    compute_portfolio_curve_and_risk,
    optimize_ensemble_weights,
)


def _make_regime_flip_dataset(
    n_days_a: int = 16,
    n_days_b: int = 14,
    stocks_per_day: int = 10,
    seed: int = 42,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, np.ndarray, List[float], List[int]]:
    """Builds a 2-member regime-flip dataset.

    - Days [0, n_days_a): Member A predicts +targets, Member B predicts -targets.
    - Days [n_days_a, n_days_a + n_days_b): Member A predicts -targets, Member B predicts +targets.
    With n_days_a > n_days_b, full-window weights favor Member A (> 0.5), whereas
    out-of-fold CV weights trained on the opposite regime produce negative OOF IC.
    """
    rng = np.random.default_rng(seed)
    total_days = n_days_a + n_days_b
    quantiles = [0.10, 0.50, 0.90]
    milestones = [1]
    q_offsets = np.array([-0.005, 0.0, 0.005], dtype=np.float64)

    dates_list: List[str] = []
    tickers_list: List[str] = []
    targets_rows: List[np.ndarray] = []
    pred_a_rows: List[np.ndarray] = []
    pred_b_rows: List[np.ndarray] = []

    for d_idx in range(total_days):
        month = 1 + (d_idx // 20)
        day = 1 + (d_idx % 20)
        d_str = f"2026-{month:02d}-{day:02d}"
        y_day = rng.normal(0.0, 0.05, size=(stocks_per_day, 1))
        # Ensure equal cross-sectional dispersion on every day so day-count dominance is exact
        y_day = y_day - np.mean(y_day, axis=0, keepdims=True)
        y_day = (y_day / (np.std(y_day, axis=0, keepdims=True) + 1e-12)) * 0.05
        sign_a = 1.0 if d_idx < n_days_a else -1.0
        for s_idx in range(stocks_per_day):
            dates_list.append(d_str)
            tickers_list.append(f"STK{s_idx:02d}")
            y_val = y_day[s_idx]
            targets_rows.append(y_val)
            pred_a_rows.append(sign_a * y_val[:, None] + q_offsets[None, :])
            pred_b_rows.append(-sign_a * y_val[:, None] + q_offsets[None, :])

    preds_a = np.asarray(pred_a_rows, dtype=np.float64)
    preds_b = np.asarray(pred_b_rows, dtype=np.float64)
    targets = np.asarray(targets_rows, dtype=np.float64)
    dates = np.asarray(dates_list, dtype=object)
    tickers = np.asarray(tickers_list, dtype=object)
    return [preds_a, preds_b], targets, dates, tickers, quantiles, milestones


def _make_precomputed_eval(
    run_id: str,
    preds: np.ndarray,
    targets: np.ndarray,
    dates: np.ndarray,
    tickers: np.ndarray,
    quantiles: List[float],
    milestones: List[int],
    is_strictly_oos: bool = True,
    hit_rates: Optional[np.ndarray] = None,
    short_hit_rates: Optional[np.ndarray] = None,
    sign_consistency: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "is_dual": False,
        "is_strictly_oos": is_strictly_oos,
        "window_start": str(dates[0]),
        "window_end": str(dates[-1]),
        "milestones": list(milestones),
        "quantiles": list(quantiles),
        "num_passes": 1,
        "cohort_fraction": 1.0,
        "metrics_top5": {"ic_median": 0.0},
        "_raw_preds": preds,
        "_raw_targets": targets,
        "_dates": dates,
        "_tickers": tickers,
        "_hit_rates": hit_rates,
        "_short_hit_rates": short_hit_rates,
        "_sign_consistency": sign_consistency,
    }


class _NoSpyBacktester(RollingBacktester):
    """RollingBacktester subclass stubbing SPY lookup for pure synthetic unit tests."""

    def __init__(self) -> None:
        self._lock = None  # type: ignore[assignment]
        self.inference_engine = None
        self.market_data = None

    def get_spy_forward_returns(self, milestones: List[int]) -> Dict[str, Dict[int, float]]:
        return {}


class TestC2EnsembleOOF(unittest.TestCase):
    """Tests for Critical Bug C2 across optimizer.py and backtester.py."""

    def test_optimize_ensemble_weights_oof_no_insample_leakage(self) -> None:
        member_preds, targets, dates, _tickers, quantiles, milestones = _make_regime_flip_dataset(
            n_days_a=16, n_days_b=14, stocks_per_day=10, seed=42
        )

        for mode in ("composite_ic_calib", "top_k_sharpe", "min_pinball", "ic_weighted"):
            with self.subTest(mode=mode):
                res = optimize_ensemble_weights(
                    member_preds=member_preds,
                    targets=targets,
                    dates=dates,
                    quantiles=quantiles,
                    milestones=milestones,
                    mode=mode,
                    n_folds=2,
                    top_k=5,
                )
                # Final production weights fit on full 16-vs-14 window must favor Member A
                self.assertGreater(
                    res["weights"][0],
                    0.5,
                    f"{mode}: expected final production weights[0] > 0.5, got {res['weights']}",
                )
                self.assertTrue(res["weights_are_fitted"])
                self.assertTrue(res["oof_is_strictly_oos"])
                self.assertTrue(bool(np.all(res["oof_valid_mask"])))
                self.assertEqual(res["oof_blended"].shape, (len(targets), len(milestones), len(quantiles)))
                self.assertEqual(res["oof_row_weights"].shape, (len(targets), 2))

                # OOF predictions must NOT leak in-sample targets (negative OOF IC under regime flip)
                oos_ic = float(res["oos_metrics"]["ic_median"])
                self.assertLess(
                    oos_ic,
                    -0.5,
                    f"{mode}: expected negative OOF IC < -0.5 under regime flip, got {oos_ic}",
                )

    def test_preview_ensemble_uses_oof_predictions_and_honest_oos_flag(self) -> None:
        # 20 days regime A + 16 days regime B => 36 days total (3 folds of 12 days):
        # Fold 0 (12 A): train has 7 A + 16 B -> favors B -> OOF IC ~ -1.0
        # Fold 2 (12 B): train has 20 A + 3 B -> favors A -> OOF IC ~ -1.0
        # Full window: 20 A vs 16 B -> final weights favor A (> 0.5)
        member_preds, targets, dates, tickers, quantiles, milestones = _make_regime_flip_dataset(
            n_days_a=20, n_days_b=16, stocks_per_day=10, seed=101
        )
        bt = _NoSpyBacktester()

        for mode in ("composite_ic_calib", "ic_weighted"):
            with self.subTest(mode=mode):
                precomputed = {
                    "run_a": _make_precomputed_eval(
                        "run_a", member_preds[0], targets, dates, tickers, quantiles, milestones, is_strictly_oos=True
                    ),
                    "run_b": _make_precomputed_eval(
                        "run_b", member_preds[1], targets, dates, tickers, quantiles, milestones, is_strictly_oos=True
                    ),
                }
                preview = bt.preview_or_evaluate_ensemble(
                    db=None,
                    member_run_ids=["run_a", "run_b"],
                    optimizer_mode=mode,
                    precomputed_evals=precomputed,
                    top_k=5,
                )

                # Headline IC reflects OOF predictions (negative), NOT in-sample final_weights
                self.assertLess(
                    float(preview["ensemble_metrics"]["ic"]),
                    -0.5,
                    f"{mode}: headline ensemble IC leaked in-sample weights: {preview['ensemble_metrics']['ic']}",
                )
                # Deployment weights still reflect full-window fit favoring A
                self.assertGreater(preview["weights"][0], 0.5)
                self.assertEqual(preview["weight_eval_method"], "purged_cv_oof")
                self.assertTrue(preview["weights_are_fitted"])
                self.assertTrue(preview["is_strictly_oos"])

                # Flipping one member's is_strictly_oos=False must force ensemble is_strictly_oos=False
                precomputed["run_b"]["is_strictly_oos"] = False
                preview_non_oos = bt.preview_or_evaluate_ensemble(
                    db=None,
                    member_run_ids=["run_a", "run_b"],
                    optimizer_mode=mode,
                    precomputed_evals=precomputed,
                    top_k=5,
                )
                self.assertFalse(preview_non_oos["is_strictly_oos"])
                self.assertEqual(preview_non_oos["weight_eval_method"], "purged_cv_oof")

        # Fixed mode ('equal') must report weight_eval_method='fixed' and weights_are_fitted=False
        precomputed_eq = {
            "run_a": _make_precomputed_eval(
                "run_a", member_preds[0], targets, dates, tickers, quantiles, milestones, is_strictly_oos=True
            ),
            "run_b": _make_precomputed_eval(
                "run_b", member_preds[1], targets, dates, tickers, quantiles, milestones, is_strictly_oos=True
            ),
        }
        preview_eq = bt.preview_or_evaluate_ensemble(
            db=None,
            member_run_ids=["run_a", "run_b"],
            optimizer_mode="equal",
            precomputed_evals=precomputed_eq,
            top_k=5,
        )
        self.assertEqual(preview_eq["weight_eval_method"], "fixed")
        self.assertFalse(preview_eq["weights_are_fitted"])
        self.assertTrue(preview_eq["is_strictly_oos"])

    def test_optimize_and_preview_single_date_fallback_marks_not_strictly_oos(self) -> None:
        member_preds, targets, dates, tickers, quantiles, milestones = _make_regime_flip_dataset(
            n_days_a=1, n_days_b=0, stocks_per_day=10, seed=7
        )
        self.assertEqual(len(np.unique(dates)), 1)

        res = optimize_ensemble_weights(
            member_preds=member_preds,
            targets=targets,
            dates=dates,
            quantiles=quantiles,
            milestones=milestones,
            mode="composite_ic_calib",
            n_folds=3,
            top_k=5,
        )
        self.assertFalse(res["oof_is_strictly_oos"])
        self.assertTrue(res["weights_are_fitted"])
        self.assertFalse(bool(np.any(res["oof_valid_mask"])))
        self.assertEqual(res["fold_weights"], [])
        self.assertEqual(res["oof_blended"].shape, (len(targets), len(milestones), len(quantiles)))
        self.assertEqual(res["oof_row_weights"].shape, (len(targets), 2))

        bt = _NoSpyBacktester()
        precomputed = {
            "run_a": _make_precomputed_eval(
                "run_a", member_preds[0], targets, dates, tickers, quantiles, milestones, is_strictly_oos=True
            ),
            "run_b": _make_precomputed_eval(
                "run_b", member_preds[1], targets, dates, tickers, quantiles, milestones, is_strictly_oos=True
            ),
        }
        preview = bt.preview_or_evaluate_ensemble(
            db=None,
            member_run_ids=["run_a", "run_b"],
            optimizer_mode="composite_ic_calib",
            precomputed_evals=precomputed,
            top_k=5,
        )
        self.assertFalse(preview["is_strictly_oos"])
        self.assertEqual(preview["weight_eval_method"], "in_sample_fallback")
        self.assertTrue(preview["weights_are_fitted"])

    def test_preview_ensemble_multipass_consensus_uses_oof_row_weights(self) -> None:
        member_preds, targets, dates, tickers, quantiles, milestones = _make_regime_flip_dataset(
            n_days_a=20, n_days_b=16, stocks_per_day=10, seed=123
        )
        N = len(targets)
        # Member A has consensus = 1.0, Member B has consensus = 0.0 => blended value == weight_A(row)
        hit_a = np.ones((N, 1), dtype=np.float32)
        hit_b = np.zeros((N, 1), dtype=np.float32)
        short_hit_a = np.full((N, 1), 0.8, dtype=np.float32)
        short_hit_b = np.full((N, 1), 0.2, dtype=np.float32)
        sign_a = np.ones((N, 1), dtype=np.float32)
        sign_b = np.zeros((N, 1), dtype=np.float32)

        # Compute expected oof_row_weights directly
        opt_expected = optimize_ensemble_weights(
            member_preds=member_preds,
            targets=targets,
            dates=dates,
            quantiles=quantiles,
            milestones=milestones,
            mode="ic_weighted",
            top_k=5,
        )
        expected_w0 = opt_expected["oof_row_weights"][:, 0]
        global_w0 = float(opt_expected["weights"][0])
        # Sanity check: fold weights actually differ from global deployment weight
        self.assertGreater(float(np.max(np.abs(expected_w0 - global_w0))), 0.2)

        bt = _NoSpyBacktester()
        precomputed = {
            "run_a": _make_precomputed_eval(
                "run_a",
                member_preds[0],
                targets,
                dates,
                tickers,
                quantiles,
                milestones,
                is_strictly_oos=True,
                hit_rates=hit_a,
                short_hit_rates=short_hit_a,
                sign_consistency=sign_a,
            ),
            "run_b": _make_precomputed_eval(
                "run_b",
                member_preds[1],
                targets,
                dates,
                tickers,
                quantiles,
                milestones,
                is_strictly_oos=True,
                hit_rates=hit_b,
                short_hit_rates=short_hit_b,
                sign_consistency=sign_b,
            ),
        }

        captured_calls: List[Dict[str, Any]] = []

        def _recording_curve(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            captured_calls.append(
                {
                    "hit_rates": kwargs.get("hit_rates"),
                    "short_hit_rates": kwargs.get("short_hit_rates"),
                    "sign_consistency": kwargs.get("sign_consistency"),
                }
            )
            return compute_portfolio_curve_and_risk(*args, **kwargs)

        with patch("stock_app.backtester.compute_portfolio_curve_and_risk", side_effect=_recording_curve):
            bt.preview_or_evaluate_ensemble(
                db=None,
                member_run_ids=["run_a", "run_b"],
                optimizer_mode="ic_weighted",
                precomputed_evals=precomputed,
                top_k=5,
            )

        # Call 0 = ens_curves_top5, Call 1 = ens_curves_top10
        self.assertGreaterEqual(len(captured_calls), 2)
        for idx in (0, 1):
            obs_hits = captured_calls[idx]["hit_rates"]
            obs_short_hits = captured_calls[idx]["short_hit_rates"]
            obs_signs = captured_calls[idx]["sign_consistency"]
            self.assertIsNotNone(obs_hits)
            self.assertIsNotNone(obs_short_hits)
            self.assertIsNotNone(obs_signs)

            np.testing.assert_allclose(obs_hits[:, 0], expected_w0, atol=1e-5)
            np.testing.assert_allclose(obs_signs[:, 0], expected_w0, atol=1e-5)
            expected_short = 0.8 * expected_w0 + 0.2 * (1.0 - expected_w0)
            np.testing.assert_allclose(obs_short_hits[:, 0], expected_short, atol=1e-5)
            # Confirm it is NOT using constant global_w0
            self.assertGreater(float(np.max(np.abs(obs_hits[:, 0] - global_w0))), 0.2)


if __name__ == "__main__":
    unittest.main()
