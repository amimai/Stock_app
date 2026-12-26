"""Unit tests for M29 (unified conviction_score), M30 (NaN handling in short ranking & simplex weights),
and M32 (ranking_mode alias normalization) in stock_app/optimizer.py.
"""

from __future__ import annotations

import logging
import unittest

import numpy as np

from stock_app.optimizer import (
    CONVICTION_W_ENS,
    CONVICTION_W_HIT,
    CONVICTION_W_SHARPE,
    CONVICTION_W_STAB,
    CONVICTION_W_WIN,
    _compute_fast_calib_mae,
    _compute_fast_mean_ic,
    _compute_fast_pinball,
    _fit_simplex_weights,
    compute_backtest_ranking_scores,
    compute_conviction_score,
    compute_portfolio_curve_and_risk,
    compute_short_ranking_scores,
    interpolate_win_probability,
    normalize_ranking_mode,
)


QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def _make_sample_preds() -> np.ndarray:
    """Returns [4, 2, 7] non-trivial predictions where q50/cone_sharpe/win_prob/conviction differ."""
    # Row 0: high median, wide spread
    # Row 1: moderate median, tight spread (high cone_sharpe)
    # Row 2: negative median, wide spread
    # Row 3: negative median, tight spread (high short cone_sharpe)
    h0 = np.array(
        [
            [-0.08, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20],
            [0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035],
            [-0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.08],
            [-0.035, -0.030, -0.025, -0.020, -0.015, -0.010, -0.005],
        ],
        dtype=np.float64,
    )
    h1 = h0 * 1.5
    return np.stack([h0, h1], axis=1)


class TestM32RankingModeNormalization(unittest.TestCase):
    def test_normalize_ranking_mode_aliases(self) -> None:
        self.assertEqual(normalize_ranking_mode("median"), "q50")
        self.assertEqual(normalize_ranking_mode("sharpe"), "cone_sharpe")
        self.assertEqual(normalize_ranking_mode(" Sharpe "), "cone_sharpe")
        self.assertEqual(normalize_ranking_mode("prob_positive"), "win_prob")
        self.assertEqual(normalize_ranking_mode("PROB_POSITIVE"), "win_prob")
        self.assertEqual(normalize_ranking_mode("consensus"), "conviction")
        self.assertEqual(normalize_ranking_mode("convexity"), "convexity")
        self.assertEqual(normalize_ranking_mode("q50"), "q50")
        self.assertEqual(normalize_ranking_mode("cone_sharpe"), "cone_sharpe")
        self.assertEqual(normalize_ranking_mode("win_prob"), "win_prob")
        self.assertEqual(normalize_ranking_mode("conviction"), "conviction")
        self.assertEqual(normalize_ranking_mode(None), "q50")
        self.assertEqual(normalize_ranking_mode(""), "q50")
        self.assertEqual(normalize_ranking_mode("unknown_mode"), "q50")

    def test_long_and_short_scoring_alias_parity(self) -> None:
        yp = _make_sample_preds()
        hr = np.full((4, 2), 0.7, dtype=np.float64)
        sc = np.full((4, 2), 0.8, dtype=np.float64)

        q50_l, _ = compute_backtest_ranking_scores(yp, QUANTILES, ranking_mode="q50", hit_rates=hr, sign_consistency=sc)
        q50_s, _ = compute_short_ranking_scores(yp, QUANTILES, ranking_mode="q50", short_hit_rates=hr, sign_consistency=sc)

        for alias, canon in (
            ("median", "q50"),
            ("sharpe", "cone_sharpe"),
            ("prob_positive", "win_prob"),
            ("consensus", "conviction"),
        ):
            sc_a, g_a = compute_backtest_ranking_scores(yp, QUANTILES, ranking_mode=alias, hit_rates=hr, sign_consistency=sc)
            sc_c, g_c = compute_backtest_ranking_scores(yp, QUANTILES, ranking_mode=canon, hit_rates=hr, sign_consistency=sc)
            np.testing.assert_allclose(sc_a, sc_c)
            np.testing.assert_array_equal(g_a, g_c)

            ssc_a, sg_a = compute_short_ranking_scores(yp, QUANTILES, ranking_mode=alias, short_hit_rates=hr, sign_consistency=sc)
            ssc_c, sg_c = compute_short_ranking_scores(yp, QUANTILES, ranking_mode=canon, short_hit_rates=hr, sign_consistency=sc)
            np.testing.assert_allclose(ssc_a, ssc_c)
            np.testing.assert_array_equal(sg_a, sg_c)

            if canon != "q50":
                self.assertFalse(np.allclose(sc_a, q50_l), f"long alias {alias} unexpectedly matched q50")
                self.assertFalse(np.allclose(ssc_a, q50_s), f"short alias {alias} unexpectedly matched q50")


class TestM29ConvictionScore(unittest.TestCase):
    def test_weights_sum_to_100(self) -> None:
        self.assertAlmostEqual(
            CONVICTION_W_HIT + CONVICTION_W_WIN + CONVICTION_W_SHARPE + CONVICTION_W_STAB + CONVICTION_W_ENS,
            100.0,
        )

    def test_scalar_and_renormalization_when_hit_rate_none(self) -> None:
        # Perfect signal with hit_rate=None should renormalize 65 -> 100
        perfect = compute_conviction_score(
            p_win=1.0,
            cone_sharpe=2.0,
            sign_consistency=1.0,
            hit_rate=None,
            ensemble_sign_agreement=1.0,
        )
        self.assertIsInstance(perfect, float)
        self.assertAlmostEqual(perfect, 100.0, places=6)

        # Neutral/zero signal with hit_rate=None -> 0.0
        zero = compute_conviction_score(
            p_win=0.5,
            cone_sharpe=0.0,
            sign_consistency=0.0,
            hit_rate=None,
            ensemble_sign_agreement=0.0,
        )
        self.assertIsInstance(zero, float)
        self.assertAlmostEqual(zero, 0.0, places=6)

        # Out-of-range inputs clamped to [0, 100]
        clamped = compute_conviction_score(
            p_win=1.5,
            cone_sharpe=10.0,
            sign_consistency=2.0,
            hit_rate=2.0,
            ensemble_sign_agreement=2.0,
        )
        self.assertAlmostEqual(clamped, 100.0, places=6)

    def test_bull_bear_symmetry(self) -> None:
        bull = compute_conviction_score(
            p_win=0.8, cone_sharpe=1.5, sign_consistency=0.75, hit_rate=0.6, ensemble_sign_agreement=0.8
        )
        bear = compute_conviction_score(
            p_win=0.2, cone_sharpe=-1.5, sign_consistency=0.75, hit_rate=0.6, ensemble_sign_agreement=0.8
        )
        self.assertAlmostEqual(bull, bear, places=6)

    def test_parity_with_ranking_scores(self) -> None:
        yp = _make_sample_preds()
        hr = np.array([[0.8, 0.6], [0.5, 0.9], [0.4, 0.7], [0.9, 0.3]], dtype=np.float64)
        sc = np.array([[0.6, 0.7], [0.8, 0.5], [0.7, 0.9], [0.5, 0.6]], dtype=np.float64)
        ens = np.array([[0.9, 0.5], [0.7, 0.8], [0.6, 0.4], [1.0, 0.7]], dtype=np.float64)

        scores_l, _ = compute_backtest_ranking_scores(
            yp, QUANTILES, ranking_mode="conviction", hit_rates=hr, sign_consistency=sc, ensemble_sign_agreement=ens
        )
        p_win = interpolate_win_probability(QUANTILES, yp)
        r50 = yp[:, :, 3]
        spread = np.maximum(1e-4, yp[:, :, 5] - yp[:, :, 1])
        expected_l = compute_conviction_score(
            p_win=p_win, cone_sharpe=r50 / spread, sign_consistency=sc, hit_rate=hr, ensemble_sign_agreement=ens
        )
        np.testing.assert_allclose(scores_l, expected_l)

        scores_s, _ = compute_short_ranking_scores(
            yp, QUANTILES, ranking_mode="conviction", short_hit_rates=hr, sign_consistency=sc, ensemble_sign_agreement=ens
        )
        expected_s = compute_conviction_score(
            p_win=1.0 - p_win, cone_sharpe=(-r50) / spread, sign_consistency=sc, hit_rate=hr, ensemble_sign_agreement=ens
        )
        np.testing.assert_allclose(scores_s, expected_s)


class TestM30NaNHandling(unittest.TestCase):
    def test_short_ranking_excludes_nan_short_scores(self) -> None:
        # 2 bearish stocks on 1 date, 1 horizon
        # Stock 0: short_hit_rates = NaN -> short_scores = NaN, realized return = +0.50 (terrible short)
        # Stock 1: short_hit_rates = 0.8 -> finite short_scores, realized return = -0.10 (good short)
        yp = np.array(
            [
                [[-0.10, -0.08, -0.06, -0.04, -0.02, 0.00, 0.02]],
                [[-0.08, -0.06, -0.04, -0.02, -0.01, 0.00, 0.01]],
            ],
            dtype=np.float64,
        )
        yt = np.array([[0.50], [-0.10]], dtype=np.float64)
        dates = np.array(["2025-01-02", "2025-01-02"])
        short_hr = np.array([[np.nan], [0.8]], dtype=np.float64)

        res = compute_portfolio_curve_and_risk(
            y_pred=yp,
            y_true=yt,
            dates=dates,
            quantiles=QUANTILES,
            milestones=[1],
            long_k=0,
            short_k=1,
            short_borrow_rate=0.0,
            ranking_mode="conviction",
            short_hit_rates=short_hr,
        )
        # Must select Stock 1 (realized short return = -expm1(-0.10) > 0), NOT Stock 0
        expected_short_ret = float(-np.expm1(-0.10))
        self.assertAlmostEqual(res["1d"]["short_leg_return"], expected_short_ret, places=4)
        self.assertGreater(res["1d"]["actual_return"], 0.0)

    def test_fast_metrics_mask_nans(self) -> None:
        rng = np.random.default_rng(7)
        y_clean = rng.normal(0.0, 0.05, size=(20, 2))
        offsets = np.array([-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06])
        p_clean = y_clean[:, :, None] + offsets[None, None, :]
        q_arr = np.array(QUANTILES, dtype=np.float64)

        # Append 4 rows containing NaN/Inf
        y_dirty = np.vstack([y_clean, np.full((4, 2), np.nan)])
        p_dirty = np.concatenate([p_clean, np.full((4, 2, 7), np.nan)], axis=0)
        p_dirty[20, 0, :] = np.inf

        self.assertAlmostEqual(
            _compute_fast_pinball(p_dirty, y_dirty, q_arr),
            _compute_fast_pinball(p_clean, y_clean, q_arr),
            places=10,
        )
        self.assertAlmostEqual(
            _compute_fast_mean_ic(p_dirty, y_dirty, 3),
            _compute_fast_mean_ic(p_clean, y_clean, 3),
            places=10,
        )
        self.assertAlmostEqual(
            _compute_fast_calib_mae(p_dirty, y_dirty, QUANTILES),
            _compute_fast_calib_mae(p_clean, y_clean, QUANTILES),
            places=10,
        )

    def test_simplex_weights_ignores_sparse_nan_in_targets_and_preds(self) -> None:
        rng = np.random.default_rng(123)
        N, H = 80, 2
        signal = rng.normal(0.0, 0.05, size=(N, H))
        noise_std = 0.02
        targets = signal + rng.normal(0.0, noise_std, size=(N, H))
        # Standard normal z-scores for QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        z_scores = np.array([-1.645, -1.282, -0.674, 0.0, 0.674, 1.282, 1.645])
        # Member 0: well-calibrated & accurate; Member 1: noisy & miscalibrated
        pred0 = signal[:, :, None] + noise_std * z_scores[None, None, :]
        pred1 = rng.normal(0.0, 0.20, size=(N, H, 7))
        pred1 = np.sort(pred1, axis=-1)

        # Inject sparse NaNs into targets and member 1
        targets_nan = targets.copy()
        targets_nan[0, 0] = np.nan
        targets_nan[5, 1] = np.nan
        pred1_nan = pred1.copy()
        pred1_nan[3, 0, 3] = np.nan

        dates = np.array([f"2025-01-{(i % 20) + 1:02d}" for i in range(N)])
        for mode in ("composite_ic_calib", "min_pinball"):
            w = _fit_simplex_weights(
                member_preds=[pred0, pred1_nan],
                targets=targets_nan,
                dates=dates,
                quantiles=QUANTILES,
                milestones=[1, 2],
                mode=mode,
                shrinkage_lambda=0.01,
            )
            self.assertGreater(w[0], 0.70, f"Expected accurate member 0 to dominate in {mode}, got {w}")

    def test_simplex_weights_all_nan_logs_warning_and_returns_uniform(self) -> None:
        N, H = 10, 2
        targets = np.full((N, H), np.nan, dtype=np.float64)
        pred0 = np.zeros((N, H, 7), dtype=np.float64)
        pred1 = np.ones((N, H, 7), dtype=np.float64) * 0.01
        dates = np.array([f"2025-01-{i + 1:02d}" for i in range(N)])

        with self.assertLogs("stock_app.optimizer", level=logging.WARNING) as cm:
            w = _fit_simplex_weights(
                member_preds=[pred0, pred1],
                targets=targets,
                dates=dates,
                quantiles=QUANTILES,
                milestones=[1, 2],
                mode="min_pinball",
            )
        np.testing.assert_allclose(w, np.array([0.5, 0.5]))
        self.assertTrue(any("non-finite" in msg for msg in cm.output))


if __name__ == "__main__":
    unittest.main()
