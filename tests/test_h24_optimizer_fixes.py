"""Unit tests for the atomic stock_app/optimizer.py cluster (H17 + H22 + H24 + H25)."""

from __future__ import annotations

import math
import unittest
import warnings

import numpy as np

from stock_app.optimizer import (
    _fit_ic_weights,
    _fit_simplex_weights,
    align_quantiles_to_grid,
    blend_aligned_quantiles,
    build_spy_forward_returns,
    compute_portfolio_curve_and_risk,
    interpolate_win_probability,
    optimize_ensemble_weights,
    resolve_common_quantile_grid,
    resolve_quantile_index,
)


class TestH24OptimizerFixes(unittest.TestCase):
    """H24: Reachable tail-anchoring, zero-weight layer fallback, and M==0 / N==0 guards."""

    def test_blend_tail_anchoring_is_reached_and_continuous(self) -> None:
        # Member 0: [1, 2, 3, 5], constant +0.02 at 5d
        # Member 1: [1, 2, 5, 20], +0.10 at 5d and +0.16 at 20d (forward increment = +0.06)
        # With weights [0.5, 0.5]: blended[5d] = 0.06, blended[20d] = 0.06 + 0.06 = 0.12
        q_offsets = np.array([-0.01, 0.0, 0.01], dtype=np.float32)

        p0_2d = np.array(
            [
                0.005 + q_offsets,
                0.010 + q_offsets,
                0.015 + q_offsets,
                0.020 + q_offsets,
            ],
            dtype=np.float32,
        )
        p1_2d = np.array(
            [
                0.020 + q_offsets,
                0.040 + q_offsets,
                0.100 + q_offsets,
                0.160 + q_offsets,
            ],
            dtype=np.float32,
        )

        blended_2d, _ = blend_aligned_quantiles(
            member_preds=[p0_2d, p1_2d],
            weights=[0.5, 0.5],
            member_milestones=[[1, 2, 3, 5], [1, 2, 5, 20]],
            target_milestones=[1, 2, 3, 5, 20],
        )
        np.testing.assert_allclose(blended_2d[3], 0.06 + q_offsets, atol=1e-5)
        np.testing.assert_allclose(blended_2d[4], 0.12 + q_offsets, atol=1e-5)

        # 3D batch [N, H, Q]
        p0_3d = np.stack([p0_2d, p0_2d * 1.5], axis=0)
        p1_3d = np.stack([p1_2d, p1_2d * 1.5], axis=0)
        blended_3d, _ = blend_aligned_quantiles(
            member_preds=[p0_3d, p1_3d],
            weights=[0.5, 0.5],
            member_milestones=[[1, 2, 3, 5], [1, 2, 5, 20]],
            target_milestones=[1, 2, 3, 5, 20],
        )
        np.testing.assert_allclose(blended_3d[0, 4], 0.12 + q_offsets, atol=1e-5)
        np.testing.assert_allclose(blended_3d[1, 4], (0.12 + q_offsets) * 1.5, atol=1e-5)

        # Multi-step tail telescoping: [1, 5] + [1, 5, 10, 20]
        m0 = np.array([0.01 + q_offsets, 0.02 + q_offsets], dtype=np.float32)
        m1 = np.array(
            [
                0.01 + q_offsets,
                0.10 + q_offsets,
                0.13 + q_offsets,
                0.18 + q_offsets,
            ],
            dtype=np.float32,
        )
        blended_multi, _ = blend_aligned_quantiles(
            member_preds=[m0, m1],
            weights=[0.5, 0.5],
            member_milestones=[[1, 5], [1, 5, 10, 20]],
            target_milestones=[1, 5, 10, 20],
        )
        # blended[5] = 0.06; 5->10 inc = +0.03 -> 0.09; 10->20 inc = +0.05 -> 0.14
        np.testing.assert_allclose(blended_multi[1], 0.06 + q_offsets, atol=1e-5)
        np.testing.assert_allclose(blended_multi[2], 0.09 + q_offsets, atol=1e-5)
        np.testing.assert_allclose(blended_multi[3], 0.14 + q_offsets, atol=1e-5)
        # Non-crossing monotonicity
        self.assertTrue(np.all(np.diff(blended_multi, axis=-1) >= -1e-7))

        # m = 0 stays on direct active-blend path (not tail-anchored)
        dual_0 = np.array(
            [
                0.004 + q_offsets,
                0.010 + q_offsets,
                0.020 + q_offsets,
                0.030 + q_offsets,
                0.050 + q_offsets,
            ],
            dtype=np.float32,
        )
        daily_1 = np.array(
            [
                0.020 + q_offsets,
                0.040 + q_offsets,
                0.080 + q_offsets,
                0.140 + q_offsets,
            ],
            dtype=np.float32,
        )
        blended_0, _ = blend_aligned_quantiles(
            member_preds=[dual_0, daily_1],
            weights=[0.5, 0.5],
            member_milestones=[[0, 1, 2, 3, 5], [1, 2, 5, 20]],
            target_milestones=[0, 1, 2, 3, 5, 20],
        )
        np.testing.assert_allclose(blended_0[0], 0.004 + q_offsets, atol=1e-5)

    def test_blend_zero_weight_active_and_tail_layers_do_not_zero_out(self) -> None:
        q_offsets = np.array([-0.01, 0.0, 0.01], dtype=np.float32)

        # Case A (tail layer): [1, 2, 3, 5] (w=1.0) + [1, 2, 5, 20] (w=0.0)
        p0 = np.array(
            [0.01 + q_offsets, 0.02 + q_offsets, 0.03 + q_offsets, 0.04 + q_offsets],
            dtype=np.float32,
        )
        p1 = np.array(
            [0.02 + q_offsets, 0.04 + q_offsets, 0.10 + q_offsets, 0.17 + q_offsets],
            dtype=np.float32,
        )
        blended_a, _ = blend_aligned_quantiles(
            member_preds=[p0, p1],
            weights=[1.0, 0.0],
            member_milestones=[[1, 2, 3, 5], [1, 2, 5, 20]],
            target_milestones=[1, 2, 3, 5, 20],
        )
        # blended[5] = r0(5) = 0.04; r1(20) - r1(5) = 0.07 -> blended[20] = 0.11 (not 0.0!)
        np.testing.assert_allclose(blended_a[3], 0.04 + q_offsets, atol=1e-5)
        np.testing.assert_allclose(blended_a[4], 0.11 + q_offsets, atol=1e-5)

        # Case B (head/0d layer): [0, 1, 2, 3, 5] (w=0.0) + [1, 2, 3, 5] (w=1.0)
        p0_0d = np.array(
            [
                0.007 + q_offsets,
                0.01 + q_offsets,
                0.02 + q_offsets,
                0.03 + q_offsets,
                0.04 + q_offsets,
            ],
            dtype=np.float32,
        )
        blended_b, _ = blend_aligned_quantiles(
            member_preds=[p0_0d, p0],
            weights=[0.0, 1.0],
            member_milestones=[[0, 1, 2, 3, 5], [1, 2, 3, 5]],
            target_milestones=[0, 1, 2, 3, 5],
        )
        np.testing.assert_allclose(blended_b[0], 0.007 + q_offsets, atol=1e-5)

        # Case C (2+ zero-weight covering members): uniform average across covering members
        p2 = np.array(
            [0.02 + q_offsets, 0.04 + q_offsets, 0.10 + q_offsets, 0.19 + q_offsets],
            dtype=np.float32,
        )
        blended_c, _ = blend_aligned_quantiles(
            member_preds=[p0, p1, p2],
            weights=[1.0, 0.0, 0.0],
            member_milestones=[[1, 2, 3, 5], [1, 2, 5, 20], [1, 2, 5, 20]],
            target_milestones=[1, 2, 3, 5, 20],
        )
        # r1 inc = 0.07, r2 inc = 0.09 -> uniform avg inc = 0.08 -> 0.04 + 0.08 = 0.12
        np.testing.assert_allclose(blended_c[4], 0.12 + q_offsets, atol=1e-5)

    def test_optimize_ensemble_weights_m0_and_empty_milestones_raise_value_error(self) -> None:
        targets = np.zeros((10, 2), dtype=np.float64)
        dates = np.array([f"2025-01-{i + 1:02d}" for i in range(10)])
        quantiles = [0.10, 0.50, 0.90]

        for mode in ("composite_ic_calib", "top_k_sharpe", "min_pinball", "ic_weighted", "equal", "manual"):
            with self.assertRaises(ValueError):
                optimize_ensemble_weights(
                    member_preds=[],
                    targets=targets,
                    dates=dates,
                    quantiles=quantiles,
                    milestones=[1, 5],
                    mode=mode,
                    manual_weights=[] if mode == "manual" else None,
                )

        # Direct helper guards
        with self.assertRaises(ValueError):
            _fit_simplex_weights([], targets, dates, quantiles, [1, 5])
        with self.assertRaises(ValueError):
            _fit_ic_weights([], targets, [1, 5], med_idx=1)

        # Empty milestones guard
        p = np.zeros((10, 2, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            optimize_ensemble_weights(
                member_preds=[p, p],
                targets=targets,
                dates=dates,
                quantiles=quantiles,
                milestones=[],
                mode="composite_ic_calib",
            )

    def test_optimize_ensemble_weights_zero_and_one_unique_date(self) -> None:
        quantiles = [0.10, 0.50, 0.90]
        milestones = [1, 5]

        # N == 0 (num_unique_dates == 0): no crash, no NumPy RuntimeWarning
        p0_empty = np.zeros((0, 2, 3), dtype=np.float32)
        p1_empty = np.zeros((0, 2, 3), dtype=np.float32)
        y_empty = np.zeros((0, 2), dtype=np.float64)
        d_empty = np.array([], dtype=str)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            res_empty = optimize_ensemble_weights(
                member_preds=[p0_empty, p1_empty],
                targets=y_empty,
                dates=d_empty,
                quantiles=quantiles,
                milestones=milestones,
                mode="composite_ic_calib",
            )
        runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warnings, [])
        self.assertEqual(res_empty["weights"], [0.5, 0.5])
        self.assertEqual(res_empty["oof_blended"].shape, (0, 2, 3))
        self.assertFalse(res_empty["weights_are_fitted"])
        self.assertFalse(res_empty["oof_is_strictly_oos"])
        self.assertEqual(res_empty["fold_weights"], [])

        # num_unique_dates == 1 (N = 10): preserves C2 contract
        rng = np.random.default_rng(7)
        y_one = rng.normal(0.0, 0.02, size=(10, 2))
        p0_one = np.stack([y_one - 0.02, y_one + rng.normal(0, 0.005, size=(10, 2)), y_one + 0.02], axis=-1).astype(np.float32)
        p1_one = np.stack([y_one - 0.03, rng.normal(0, 0.02, size=(10, 2)), y_one + 0.03], axis=-1).astype(np.float32)
        d_one = np.array(["2025-02-03"] * 10)

        res_one = optimize_ensemble_weights(
            member_preds=[p0_one, p1_one],
            targets=y_one,
            dates=d_one,
            quantiles=quantiles,
            milestones=milestones,
            mode="composite_ic_calib",
        )
        self.assertTrue(res_one["weights_are_fitted"])
        self.assertFalse(res_one["oof_is_strictly_oos"])
        self.assertEqual(res_one["fold_weights"], [])
        self.assertEqual(res_one["oof_blended"].shape, (10, 2, 3))
        self.assertFalse(bool(res_one["oof_valid_mask"].any()))


class TestH17OptimizerQuantileAlignment(unittest.TestCase):
    """H17 (optimizer.py): Heterogeneous member quantile grid alignment."""

    def test_align_quantiles_to_grid_exact_interp_extrap_and_monotonicity(self) -> None:
        q3 = [0.10, 0.50, 0.90]
        q7 = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

        self.assertEqual(resolve_quantile_index(q7, 0.50), 3)
        self.assertEqual(resolve_quantile_index(q3, 0.50), 1)
        self.assertEqual(resolve_common_quantile_grid([q3, q7]), q7)
        self.assertEqual(resolve_common_quantile_grid([q7, q3]), q7)

        # Fast-path identity
        arr_same = np.array([[[-0.04, 0.0, 0.04]]], dtype=np.float32)
        aligned_same = align_quantiles_to_grid(arr_same, q3, q3)
        self.assertIs(aligned_same, arr_same)

        # 2D [H, Q] 3q -> 7q
        p2d = np.array([[-0.04, 0.0, 0.08], [-0.02, 0.02, 0.06]], dtype=np.float32)
        out2d = align_quantiles_to_grid(p2d, q3, q7)
        self.assertEqual(out2d.shape, (2, 7))
        # Exact at 0.10, 0.50, 0.90
        np.testing.assert_allclose(out2d[:, [1, 3, 5]], p2d, atol=1e-6)
        # Interior linear interp for row 0: 0.25 is 3/8 from 0.10 to 0.50 -> -0.04 + 0.375*0.04 = -0.025
        np.testing.assert_allclose(out2d[0, 2], -0.025, atol=1e-6)
        # 0.75 is 5/8 from 0.50 to 0.90 -> 0.0 + 0.625*0.08 = 0.05
        np.testing.assert_allclose(out2d[0, 4], 0.05, atol=1e-6)
        # Tail extrapolation: 0.05 -> -0.04 - 0.05 * (0.04 / 0.40) = -0.045; 0.95 -> 0.08 + 0.05 * (0.08 / 0.40) = 0.09
        np.testing.assert_allclose(out2d[0, 0], -0.045, atol=1e-6)
        np.testing.assert_allclose(out2d[0, 6], 0.09, atol=1e-6)
        self.assertTrue(np.all(np.diff(out2d, axis=-1) >= -1e-7))

        # 3D [N, H, Q]
        p3d = np.stack([p2d, p2d * 2.0], axis=0)
        out3d = align_quantiles_to_grid(p3d, q3, q7)
        self.assertEqual(out3d.shape, (2, 2, 7))
        np.testing.assert_allclose(out3d[0], out2d, atol=1e-6)
        np.testing.assert_allclose(out3d[1], out2d * 2.0, atol=1e-6)

    def test_blend_aligned_quantiles_heterogeneous_and_order_invariant(self) -> None:
        q7 = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        q3 = [0.10, 0.50, 0.90]
        p7 = np.array(
            [
                [-0.06, -0.04, -0.02, 0.01, 0.03, 0.05, 0.07],
                [-0.10, -0.07, -0.03, 0.02, 0.06, 0.09, 0.12],
            ],
            dtype=np.float32,
        )
        p3 = np.array(
            [
                [-0.02, 0.03, 0.08],
                [-0.04, 0.05, 0.14],
            ],
            dtype=np.float32,
        )

        # Identical milestones, both orders
        b_73, s_73 = blend_aligned_quantiles(
            member_preds=[p7, p3],
            weights=[0.6, 0.4],
            member_milestones=[[1, 5], [1, 5]],
            member_quantiles=[q7, q3],
        )
        b_37, s_37 = blend_aligned_quantiles(
            member_preds=[p3, p7],
            weights=[0.4, 0.6],
            member_milestones=[[1, 5], [1, 5]],
            member_quantiles=[q3, q7],
        )
        self.assertEqual(b_73.shape, (2, 7))
        np.testing.assert_allclose(b_73, b_37, atol=1e-6)
        np.testing.assert_allclose(s_73, s_37, atol=1e-6)
        self.assertTrue(np.all(np.diff(b_73, axis=-1) >= -1e-7))

        # Same-length differing grids [0.05, 0.5, 0.95] + [0.1, 0.5, 0.9] -> union of 5 quantiles
        b_diff, _ = blend_aligned_quantiles(
            member_preds=[p3, p3 * 1.1],
            weights=[0.5, 0.5],
            member_quantiles=[[0.05, 0.50, 0.95], [0.10, 0.50, 0.90]],
        )
        self.assertEqual(b_diff.shape, (2, 5))

        # Missing member_quantiles with mismatched Q raises descriptive ValueError
        with self.assertRaises(ValueError):
            blend_aligned_quantiles(member_preds=[p7, p3], weights=[0.5, 0.5])

    def test_optimize_ensemble_weights_heterogeneous_quantiles(self) -> None:
        rng = np.random.default_rng(123)
        q7 = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        q3 = [0.10, 0.50, 0.90]
        milestones = [1, 5]

        # 12 dates x 6 stocks = 72 samples
        dates = np.repeat([f"2025-03-{d:02d}" for d in range(1, 13)], 6)
        N = len(dates)
        y = rng.normal(0.0, 0.03, size=(N, 2))

        base_7 = y[:, :, None] * 0.8 + rng.normal(0.0, 0.01, size=(N, 2, 1))
        offs_7 = np.array([-0.05, -0.03, -0.015, 0.0, 0.015, 0.03, 0.05])
        p7 = np.sort(base_7 + offs_7[None, None, :], axis=-1).astype(np.float32)

        base_3 = y[:, :, None] * 0.4 + rng.normal(0.0, 0.02, size=(N, 2, 1))
        offs_3 = np.array([-0.03, 0.0, 0.03])
        p3 = np.sort(base_3 + offs_3[None, None, :], axis=-1).astype(np.float32)

        for mode in ("composite_ic_calib", "ic_weighted", "min_pinball", "equal", "manual"):
            mw_73 = [0.7, 0.3] if mode == "manual" else None
            mw_37 = [0.3, 0.7] if mode == "manual" else None

            res_73 = optimize_ensemble_weights(
                member_preds=[p7, p3],
                targets=y,
                dates=dates,
                quantiles=q7,
                milestones=milestones,
                mode=mode,
                manual_weights=mw_73,
                member_quantiles=[q7, q3],
            )
            res_37 = optimize_ensemble_weights(
                member_preds=[p3, p7],
                targets=y,
                dates=dates,
                quantiles=q7,
                milestones=milestones,
                mode=mode,
                manual_weights=mw_37,
                member_quantiles=[q3, q7],
            )
            self.assertEqual(res_73["oof_blended"].shape, (N, 2, 7))
            self.assertEqual(res_37["oof_blended"].shape, (N, 2, 7))
            if mode in ("ic_weighted", "equal", "manual"):
                np.testing.assert_allclose(res_73["weights"], list(reversed(res_37["weights"])), atol=1e-5)
            else:
                # Simplex Dirichlet warm-starts + coordinate order are index-dependent;
                # verify both orderings converge to consistent weights and non-NaN OOF predictions.
                np.testing.assert_allclose(res_73["weights"], list(reversed(res_37["weights"])), atol=0.10)


class TestH22OptimizerSpyAndBorrow(unittest.TestCase):
    """H22 (optimizer.py): Hour-1 SPY anchor returns and zero 0d overnight short borrow."""

    def test_build_spy_forward_returns_anchored_and_unanchored(self) -> None:
        dates = [f"2025-04-{d:02d}" for d in range(1, 21)]
        rng = np.random.default_rng(99)
        # Synthetic EOD closes and distinct Hour-1 closes (with overnight gaps)
        eod_closes = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.01, size=len(dates)))
        h1_closes = eod_closes / (1.0 + rng.normal(0.0005, 0.006, size=len(dates)))
        h1_map = {d: float(p) for d, p in zip(dates, h1_closes)}

        milestones = [0, 1, 2, 5]
        spy_fwd = build_spy_forward_returns(dates, eod_closes, milestones, spy_anchor_closes=h1_map)

        # Build a strategy holding SPY from P_{t,1h} to C_{t+m}
        eval_dates = dates[:-5]
        N = len(eval_dates)
        y_true = np.zeros((N, len(milestones)), dtype=np.float64)
        for i in range(N):
            p_anchor = h1_closes[i]
            for h, m in enumerate(milestones):
                y_true[i, h] = math.log(eod_closes[i + m] / p_anchor)
        # Positive predictions so the single stock is always selected
        y_pred = np.stack([np.full((N, len(milestones)), 0.01), np.full((N, len(milestones)), 0.05), np.full((N, len(milestones)), 0.09)], axis=-1)

        risk = compute_portfolio_curve_and_risk(
            y_pred=y_pred,
            y_true=y_true,
            dates=np.array(eval_dates),
            quantiles=[0.10, 0.50, 0.90],
            milestones=milestones,
            top_k=1,
            spy_forward_returns=spy_fwd,
            risk_free_rate=0.0,
        )
        for m in milestones:
            entry = risk[f"{m}d"]
            self.assertEqual(entry["benchmark_ticker"], "SPY")
            self.assertAlmostEqual(entry["beta"], 1.0, places=3)
            self.assertAlmostEqual(entry["alpha"], 0.0, places=3)
            self.assertAlmostEqual(entry["r_squared"], 1.0, places=3)
            self.assertAlmostEqual(entry["excess_return"], 0.0, places=4)
            np.testing.assert_allclose(entry["portfolio_nav"], entry["spy_nav"], atol=1e-4)

        # Unanchored m=0 returns empty map -> UNIVERSE_EW fallback, never t+1 SPY
        spy_unanchored = build_spy_forward_returns(dates, eod_closes, [0, 1], spy_anchor_closes=None)
        self.assertEqual(spy_unanchored[0], {})
        self.assertAlmostEqual(spy_unanchored[1][dates[0]], (eod_closes[1] / eod_closes[0]) - 1.0, places=10)

        risk_unanchored = compute_portfolio_curve_and_risk(
            y_pred=y_pred[:, :2, :],
            y_true=y_true[:, :2],
            dates=np.array(eval_dates),
            quantiles=[0.10, 0.50, 0.90],
            milestones=[0, 1],
            top_k=1,
            spy_forward_returns=spy_unanchored,
            risk_free_rate=0.0,
        )
        self.assertEqual(risk_unanchored["0d"]["benchmark_ticker"], "UNIVERSE_EW")
        self.assertEqual(risk_unanchored["0d"]["spy_nav"], [])
        self.assertEqual(risk_unanchored["1d"]["benchmark_ticker"], "SPY")

        # Partial 1h coverage: second half only
        partial_map = {d: h1_map[d] for d in dates[10:]}
        spy_partial = build_spy_forward_returns(dates, eod_closes, [0, 1], spy_anchor_closes=partial_map)
        self.assertEqual(set(spy_partial[0].keys()), set(dates[10:]))
        # Uncovered date falls back to EOD C_t for m=1; covered date uses P_{t,1h}
        self.assertAlmostEqual(spy_partial[1][dates[0]], (eod_closes[1] / eod_closes[0]) - 1.0, places=10)
        self.assertAlmostEqual(spy_partial[1][dates[10]], (eod_closes[11] / h1_closes[10]) - 1.0, places=10)

    def test_zero_overnight_borrow_fee_for_0d_shorts(self) -> None:
        dates = np.repeat([f"2025-05-{d:02d}" for d in range(1, 11)], 5)
        N = len(dates)
        milestones = [0, 1, 5]
        y_true = np.zeros((N, 3), dtype=np.float64)
        # Negative predictions so all 5 stocks pass short gate
        y_pred = np.stack(
            [
                np.full((N, 3), -0.05),
                np.full((N, 3), -0.02),
                np.full((N, 3), 0.01),
            ],
            axis=-1,
        )

        # short_borrow_rate = 0.252 -> 0.001 per overnight day
        risk = compute_portfolio_curve_and_risk(
            y_pred=y_pred,
            y_true=y_true,
            dates=dates,
            quantiles=[0.10, 0.50, 0.90],
            milestones=milestones,
            long_k=0,
            short_k=5,
            short_borrow_rate=0.252,
            risk_free_rate=0.0,
        )
        # 0d pays zero borrow
        self.assertAlmostEqual(risk["0d"]["short_leg_return"], 0.0, places=6)
        self.assertAlmostEqual(risk["0d"]["actual_return"], 0.0, places=6)
        # 1d pays 0.001 per day for 10 days -> (1 - 0.001)^10 - 1
        expected_1d = (1.0 - 0.001) ** 10 - 1.0
        self.assertAlmostEqual(risk["1d"]["short_leg_return"], expected_1d, places=4)
        # 5d pays 0.005 per tranche step (each of 5 tranches steps twice over 10 days) -> (1 - 0.005)^2 - 1
        expected_5d = (1.0 - 0.005) ** 2 - 1.0
        self.assertAlmostEqual(risk["5d"]["short_leg_return"], expected_5d, places=4)


class TestH25OptimizerWinProb(unittest.TestCase):
    """H25 (optimizer.py): Canonical piecewise-linear CDF win probability."""

    def test_interpolate_win_probability_canonical_edge_cases(self) -> None:
        q3 = [0.10, 0.50, 0.90]
        # Symmetric cones
        self.assertAlmostEqual(float(interpolate_win_probability(q3, np.array([-0.04, 0.0, 0.04]))), 0.50, places=12)
        self.assertAlmostEqual(float(interpolate_win_probability(q3, np.array([0.0, 0.04, 0.08]))), 0.90, places=12)
        self.assertAlmostEqual(float(interpolate_win_probability(q3, np.array([-0.08, -0.04, 0.0]))), 0.10, places=12)
        # Skewed cone
        self.assertAlmostEqual(float(interpolate_win_probability(q3, np.array([0.0, 0.01, 0.10]))), 0.90, places=12)

        # Missing 0.50 quantile grid: F(0) = 0.75 -> P(R > 0) = 0.25 (not 0.50!)
        q_no50 = [0.10, 0.25, 0.75, 0.90]
        self.assertAlmostEqual(
            float(interpolate_win_probability(q_no50, np.array([-0.05, -0.02, 0.0, 0.04]))),
            0.25,
            places=12,
        )

        # Unsorted quantile levels & crossing returns
        self.assertAlmostEqual(
            float(interpolate_win_probability([0.90, 0.10, 0.50], np.array([0.08, 0.0, 0.04]))),
            0.90,
            places=12,
        )
        p_crossed = float(interpolate_win_probability(q3, np.array([0.02, -0.01, 0.05])))
        p_sorted = float(interpolate_win_probability(q3, np.array([-0.01, 0.02, 0.05])))
        self.assertAlmostEqual(p_crossed, p_sorted, places=12)

        # Zero-tie symmetry
        self.assertAlmostEqual(float(interpolate_win_probability(q3, np.array([-0.02, 0.0, 0.0]))), 0.30, places=12)
        self.assertAlmostEqual(float(interpolate_win_probability(q3, np.array([0.0, 0.0, 0.02]))), 0.70, places=12)
        self.assertAlmostEqual(float(interpolate_win_probability(q3, np.array([0.0, 0.0, 0.0]))), 0.50, places=12)

        # Tail clamping [0.01, 0.99] and NaN fallback 0.50
        self.assertAlmostEqual(float(interpolate_win_probability(q3, np.array([0.50, 0.51, 0.52]))), 0.99, places=12)
        self.assertAlmostEqual(float(interpolate_win_probability(q3, np.array([-0.52, -0.51, -0.50]))), 0.01, places=12)
        self.assertAlmostEqual(float(interpolate_win_probability(q3, np.array([np.nan, 0.01, 0.02]))), 0.50, places=12)


if __name__ == "__main__":
    unittest.main()
