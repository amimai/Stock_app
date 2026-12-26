"""Unit tests for High Bug H17 — Heterogeneous Member Quantile Grids."""

from __future__ import annotations

from typing import Any, Dict, List
import unittest
from unittest.mock import patch

import numpy as np

from stock_app.backtester import RollingBacktester
from stock_app.optimizer import (
    align_quantiles_to_grid,
    blend_aligned_quantiles,
    optimize_ensemble_weights,
    resolve_common_quantile_grid,
    resolve_quantile_index,
)

Q3 = [0.1, 0.5, 0.9]
Q7 = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]


class _NoSpyBacktester(RollingBacktester):
    """Lightweight RollingBacktester stub for pure synthetic ensemble tests."""

    def __init__(self) -> None:
        self._lock = None  # type: ignore[assignment]
        self.inference_engine = None
        self.market_data = None

    def get_spy_forward_returns(self, milestones: List[int]) -> Dict[int, Dict[str, float]]:
        return {}


def _make_member_preds(
    rng: np.random.Generator,
    n_samples: int,
    milestones: List[int],
    quantiles: List[float],
    signal: np.ndarray,
    noise_scale: float = 0.005,
) -> np.ndarray:
    H = len(milestones)
    Q = len(quantiles)
    out = np.zeros((n_samples, H, Q), dtype=np.float32)
    for h_i in range(H):
        base = signal[:, h_i] + rng.normal(0.0, noise_scale, size=n_samples)
        for q_i, q in enumerate(quantiles):
            offset = (q - 0.5) * 0.08
            out[:, h_i, q_i] = (base + offset).astype(np.float32)
    return np.sort(out, axis=-1)


def _make_precomputed_eval(
    run_id: str,
    preds: np.ndarray,
    targets: np.ndarray,
    dates: np.ndarray,
    tickers: np.ndarray,
    milestones: List[int],
    quantiles: List[float],
) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "checkpoint_path": f"/tmp/{run_id}.pt",
        "window_start": str(dates[0]),
        "window_end": str(dates[-1]),
        "is_strictly_oos": True,
        "is_dual": False,
        "num_passes": 1,
        "cohort_fraction": 1.0,
        "milestones": list(milestones),
        "quantiles": list(quantiles),
        "metrics_top5": {},
        "_raw_preds": preds,
        "_raw_targets": targets,
        "_dates": dates,
        "_tickers": tickers,
    }


class TestH17HeterogeneousQuantiles(unittest.TestCase):
    """Tests for H17 across optimizer.py and backtester.py."""

    def test_align_quantiles_to_grid_exact_interp_extrap_and_monotonicity(self) -> None:
        # 2D [H, Q] fast-path identity
        p_2d = np.array([[-0.04, 0.00, 0.04], [-0.08, 0.02, 0.12]], dtype=np.float32)
        same = align_quantiles_to_grid(p_2d, Q3, Q3)
        self.assertIs(same, p_2d)

        # 3q -> 7q on 2D [H, Q]
        aligned_2d = align_quantiles_to_grid(p_2d, Q3, Q7)
        self.assertEqual(aligned_2d.shape, (2, 7))
        # Exact match at overlapping levels {0.1, 0.5, 0.9} -> indices {1, 3, 5}
        np.testing.assert_allclose(aligned_2d[:, 1], p_2d[:, 0], atol=1e-6)
        np.testing.assert_allclose(aligned_2d[:, 3], p_2d[:, 1], atol=1e-6)
        np.testing.assert_allclose(aligned_2d[:, 5], p_2d[:, 2], atol=1e-6)
        # Linear interior interpolation at 0.25 (frac = 0.15/0.40 = 0.375) and 0.75 (0.625)
        expected_q25 = p_2d[:, 0] + 0.375 * (p_2d[:, 1] - p_2d[:, 0])
        expected_q75 = p_2d[:, 1] + 0.625 * (p_2d[:, 2] - p_2d[:, 1])
        np.testing.assert_allclose(aligned_2d[:, 2], expected_q25, atol=1e-6)
        np.testing.assert_allclose(aligned_2d[:, 4], expected_q75, atol=1e-6)
        # Monotonicity preserved across all quantiles including extrapolated tails
        self.assertTrue(np.all(np.diff(aligned_2d, axis=-1) >= -1e-7))
        self.assertTrue(np.all(aligned_2d[:, 0] <= aligned_2d[:, 1]))
        self.assertTrue(np.all(aligned_2d[:, 6] >= aligned_2d[:, 5]))

        # 3D [N, H, Q]
        p_3d = np.stack([p_2d, p_2d * 1.5], axis=0)
        aligned_3d = align_quantiles_to_grid(p_3d, Q3, Q7)
        self.assertEqual(aligned_3d.shape, (2, 2, 7))
        np.testing.assert_allclose(aligned_3d[0], aligned_2d, atol=1e-6)
        self.assertTrue(np.all(np.diff(aligned_3d, axis=-1) >= -1e-7))

    def test_blend_aligned_quantiles_heterogeneous_and_order_invariant(self) -> None:
        rng = np.random.default_rng(7)
        N = 24
        ms_a = [1, 2, 5]
        ms_b = [1, 2, 3, 5]
        sig_a = rng.normal(0.0, 0.02, size=(N, len(ms_a)))
        sig_b = rng.normal(0.0, 0.02, size=(N, len(ms_b)))
        p7 = _make_member_preds(rng, N, ms_a, Q7, sig_a)
        p3 = _make_member_preds(rng, N, ms_b, Q3, sig_b)

        # Identical milestones case
        p3_same = p3[:, [0, 1, 3], :]
        b_73, std_73 = blend_aligned_quantiles(
            member_preds=[p7, p3_same],
            weights=[0.6, 0.4],
            member_milestones=[ms_a, ms_a],
            target_milestones=ms_a,
            member_quantiles=[Q7, Q3],
        )
        b_37, std_37 = blend_aligned_quantiles(
            member_preds=[p3_same, p7],
            weights=[0.4, 0.6],
            member_milestones=[ms_a, ms_a],
            target_milestones=ms_a,
            member_quantiles=[Q3, Q7],
        )
        self.assertEqual(b_73.shape, (N, len(ms_a), 7))
        self.assertEqual(b_37.shape, (N, len(ms_a), 7))
        np.testing.assert_allclose(b_73, b_37, atol=1e-5)
        np.testing.assert_allclose(std_73, std_37, atol=1e-5)
        self.assertTrue(np.all(np.diff(b_73, axis=-1) >= -1e-7))

        # Differing milestones case
        b_diff_73, std_diff_73 = blend_aligned_quantiles(
            member_preds=[p7, p3],
            weights=[0.55, 0.45],
            member_milestones=[ms_a, ms_b],
            target_milestones=ms_b,
            member_quantiles=[Q7, Q3],
        )
        b_diff_37, std_diff_37 = blend_aligned_quantiles(
            member_preds=[p3, p7],
            weights=[0.45, 0.55],
            member_milestones=[ms_b, ms_a],
            target_milestones=ms_b,
            member_quantiles=[Q3, Q7],
        )
        self.assertEqual(b_diff_73.shape, (N, len(ms_b), 7))
        np.testing.assert_allclose(b_diff_73, b_diff_37, atol=1e-5)
        np.testing.assert_allclose(std_diff_73, std_diff_37, atol=1e-5)
        self.assertTrue(np.all(np.diff(b_diff_73, axis=-1) >= -1e-7))

        # Same-length differing quantile levels -> union grid [0.05, 0.1, 0.5, 0.9, 0.95]
        q_wide = [0.05, 0.50, 0.95]
        q_std = [0.10, 0.50, 0.90]
        p_wide = _make_member_preds(rng, N, ms_a, q_wide, sig_a)
        p_std = _make_member_preds(rng, N, ms_a, q_std, sig_a)
        union_q = resolve_common_quantile_grid([q_wide, q_std])
        self.assertEqual(union_q, [0.05, 0.10, 0.50, 0.90, 0.95])
        b_union, _ = blend_aligned_quantiles(
            member_preds=[p_wide, p_std],
            weights=[0.5, 0.5],
            member_milestones=[ms_a, ms_a],
            target_milestones=ms_a,
            member_quantiles=[q_wide, q_std],
        )
        self.assertEqual(b_union.shape, (N, len(ms_a), 5))

        # Missing member_quantiles with mismatched Q raises ValueError
        with self.assertRaises(ValueError):
            blend_aligned_quantiles(
                member_preds=[p7, p3_same],
                weights=[0.5, 0.5],
                member_milestones=[ms_a, ms_a],
                target_milestones=ms_a,
            )

    def test_optimize_ensemble_weights_heterogeneous_quantiles(self) -> None:
        rng = np.random.default_rng(17)
        n_days = 16
        stocks_per_day = 8
        N = n_days * stocks_per_day
        milestones = [1, 2]
        dates = np.array(
            [f"2026-01-{d + 1:02d}" for d in range(n_days) for _ in range(stocks_per_day)],
            dtype=object,
        )
        targets = rng.normal(0.0, 0.03, size=(N, len(milestones))).astype(np.float32)
        p7 = _make_member_preds(rng, N, milestones, Q7, targets * 0.8, noise_scale=0.01)
        p3 = _make_member_preds(rng, N, milestones, Q3, targets * 0.4, noise_scale=0.015)

        union_q = resolve_common_quantile_grid([Q7, Q3])
        self.assertEqual(union_q, Q7)
        self.assertEqual(resolve_quantile_index(union_q, 0.50), 3)

        for mode in ("composite_ic_calib", "ic_weighted", "min_pinball", "equal", "manual"):
            with self.subTest(mode=mode):
                manual_73 = [0.7, 0.3] if mode == "manual" else None
                manual_37 = [0.3, 0.7] if mode == "manual" else None
                res_73 = optimize_ensemble_weights(
                    member_preds=[p7, p3],
                    targets=targets,
                    dates=dates,
                    quantiles=union_q,
                    milestones=milestones,
                    mode=mode,
                    manual_weights=manual_73,
                    member_milestones=[milestones, milestones],
                    member_quantiles=[Q7, Q3],
                )
                res_37 = optimize_ensemble_weights(
                    member_preds=[p3, p7],
                    targets=targets,
                    dates=dates,
                    quantiles=union_q,
                    milestones=milestones,
                    mode=mode,
                    manual_weights=manual_37,
                    member_milestones=[milestones, milestones],
                    member_quantiles=[Q3, Q7],
                )
                self.assertEqual(res_73["oof_blended"].shape, (N, len(milestones), 7))
                self.assertEqual(res_37["oof_blended"].shape, (N, len(milestones), 7))
                np.testing.assert_allclose(res_73["weights"], list(reversed(res_37["weights"])), atol=2e-2)
                np.testing.assert_allclose(res_73["oof_blended"], res_37["oof_blended"], atol=2e-2)

    def test_backtester_evaluate_ensemble_heterogeneous_quantiles(self) -> None:
        rng = np.random.default_rng(42)
        n_days = 14
        stocks_per_day = 8
        N = n_days * stocks_per_day
        milestones = [1, 2]
        dates = np.array(
            [f"2026-02-{d + 1:02d}" for d in range(n_days) for _ in range(stocks_per_day)],
            dtype=object,
        )
        tickers = np.array(
            [f"STK{s}" for _ in range(n_days) for s in range(stocks_per_day)],
            dtype=object,
        )
        targets = rng.normal(0.0, 0.025, size=(N, len(milestones))).astype(np.float32)
        p7 = _make_member_preds(rng, N, milestones, Q7, targets * 0.75, noise_scale=0.008)
        p3 = _make_member_preds(rng, N, milestones, Q3, targets * 0.55, noise_scale=0.012)

        ev7 = _make_precomputed_eval("m_7q", p7, targets, dates, tickers, milestones, Q7)
        ev3 = _make_precomputed_eval("m_3q", p3, targets, dates, tickers, milestones, Q3)

        bt = _NoSpyBacktester()

        # Spy on compute_portfolio_curve_and_risk to confirm constituents use native member_quantiles[i]
        from stock_app import backtester as bt_mod

        orig_curve_fn = bt_mod.compute_portfolio_curve_and_risk
        recorded_calls: List[tuple[int, List[float]]] = []

        def _spy_curve(*args: Any, **kwargs: Any) -> Any:
            yp = kwargs.get("y_pred", args[0] if args else None)
            qs = kwargs.get("quantiles")
            if yp is not None and qs is not None:
                recorded_calls.append((int(yp.shape[-1]), list(qs)))
            return orig_curve_fn(*args, **kwargs)

        with patch.object(bt_mod, "compute_portfolio_curve_and_risk", side_effect=_spy_curve):
            res_73 = bt.preview_or_evaluate_ensemble(
                db=None,
                member_run_ids=["m_7q", "m_3q"],
                optimizer_mode="composite_ic_calib",
                precomputed_evals={"m_7q": ev7, "m_3q": ev3},
            )
            res_37 = bt.preview_or_evaluate_ensemble(
                db=None,
                member_run_ids=["m_3q", "m_7q"],
                optimizer_mode="composite_ic_calib",
                precomputed_evals={"m_7q": ev7, "m_3q": ev3},
            )

        # Union quantile grid has length 7 regardless of member order
        self.assertEqual(res_73["quantiles"], Q7)
        self.assertEqual(res_37["quantiles"], Q7)
        self.assertEqual(len(res_73["constituents"]), 2)
        self.assertEqual(len(res_37["constituents"]), 2)

        # Every compute_portfolio_curve_and_risk call must have matching y_pred.shape[-1] == len(quantiles),
        # and native Q3 must have been passed when scoring the 3-quantile constituent!
        self.assertTrue(all(q_dim == len(qs) for q_dim, qs in recorded_calls))
        self.assertTrue(any(qs == Q3 for _, qs in recorded_calls))
        self.assertTrue(any(qs == Q7 for _, qs in recorded_calls))


if __name__ == "__main__":
    unittest.main()
