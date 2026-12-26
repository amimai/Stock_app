"""Unit tests for Critical Bug C1: Staggered-Tranche Overlapping-Return Volatility Shrinkage.

Verifies:
1. m=1 bit-for-bit parity (and m=0 hold_steps=1 safety).
2. Overlap-adjusted invariance of benchmark_sharpe, sharpe, sortino, information_ratio,
   and alpha_t_stat across m=[1, 5, 20] on synthetic i.i.d. daily returns (no sqrt(m) inflation),
   plus zero-alpha t-stat calibration.
3. top_k_sharpe ensemble optimization has no long-horizon bias on milestones=[1, 20].
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.optimizer import (
    build_spy_forward_returns,
    compute_portfolio_curve_and_risk,
    optimize_ensemble_weights,
)


def _build_synthetic_iid_panel(
    seed: int = 2026,
    n_bars: int = 1200,
    eval_len: int = 1000,
    milestones: list[int] | None = None,
    spy_mu: float = 0.0003,
    spy_sigma: float = 0.010,
    alpha_daily: float = 0.0005,
    beta_true: float = 1.0,
    idio_sigma: float = 0.005,
    q_per_date: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float], list[int], dict[int, dict[str, float]]]:
    """Generates an i.i.d. daily return panel and exact m-day compounded forward log-returns."""
    if milestones is None:
        milestones = [1, 5, 20]

    rng = np.random.default_rng(seed)
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-02", periods=n_bars)]

    spy_daily = rng.normal(spy_mu, spy_sigma, size=n_bars)
    spy_closes = 400.0 * np.cumprod(1.0 + spy_daily)
    spy_fwd = build_spy_forward_returns(dates, spy_closes, milestones)

    # Portfolio daily return: r_p = alpha_daily + beta_true * r_spy + eps
    port_daily = alpha_daily + beta_true * spy_daily + rng.normal(0.0, idio_sigma, size=n_bars)
    port_closes = 100.0 * np.cumprod(1.0 + port_daily)

    eval_dates = dates[:eval_len]
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    dates_vec = np.repeat(np.asarray(eval_dates, dtype=object), q_per_date)
    n_rows = len(dates_vec)
    n_h = len(milestones)

    y_true = np.zeros((n_rows, n_h), dtype=np.float64)
    y_pred = np.zeros((n_rows, n_h, len(quantiles)), dtype=np.float64)

    for d_idx in range(eval_len):
        sl = slice(d_idx * q_per_date, (d_idx + 1) * q_per_date)
        for h_i, m_val in enumerate(milestones):
            step = max(1, m_val)
            log_ret = float(np.log(port_closes[d_idx + step] / port_closes[d_idx]))
            y_true[sl, h_i] = log_ret
            # Positive forecast across all candidates so 100% of each 1/m tranche is invested
            y_pred[sl, h_i, :] = np.array([0.002, 0.006, 0.010, 0.015, 0.020], dtype=np.float64)

    return y_pred, y_true, dates_vec, quantiles, milestones, spy_fwd


class TestC1OverlapScaling(unittest.TestCase):
    """Tests for C1 overlap-adjusted risk scaling in compute_portfolio_curve_and_risk."""

    def test_m1_bit_for_bit_parity_and_m0_safety(self) -> None:
        """m=1 must be bit-for-bit identical to unscaled sqrt(252) formulas, and m=0 must be safe."""
        y_pred, y_true, dates_vec, quantiles, _, spy_fwd = _build_synthetic_iid_panel(
            seed=7,
            n_bars=120,
            eval_len=80,
            milestones=[1],
            alpha_daily=0.0006,
            beta_true=1.1,
            idio_sigma=0.004,
        )
        rf_ann = 0.04
        res_m1 = compute_portfolio_curve_and_risk(
            y_pred=y_pred,
            y_true=y_true,
            dates=dates_vec,
            quantiles=quantiles,
            milestones=[1],
            top_k=5,
            spy_forward_returns=spy_fwd,
            risk_free_rate=rf_ann,
        )["1d"]

        # Recompute exact m=1 unscaled reference directly from exact daily returns
        # (reconstruct exact unrounded navs from the 1d step returns)
        num_dates = res_m1["total_days"]
        rf_daily = float((1.0 + rf_ann) ** (1.0 / 252.0) - 1.0)
        sorted_dates = res_m1["dates"]
        port_step = np.array(
            [math.expm1(float(y_true[t * 6, 0])) for t in range(num_dates)], dtype=np.float64
        )
        bench_step = np.array(
            [float(spy_fwd[1][d]) for d in sorted_dates], dtype=np.float64
        )
        port_nav = np.concatenate([[1.0], np.cumprod(1.0 + port_step)])
        bench_nav = np.concatenate([[1.0], np.cumprod(1.0 + bench_step)])

        port_daily_ret = np.diff(port_nav) / np.maximum(1e-8, port_nav[:-1])
        bench_daily_ret = np.diff(bench_nav) / np.maximum(1e-8, bench_nav[:-1])

        rp_ex = port_daily_ret - rf_daily
        rm_ex = bench_daily_ret - rf_daily

        mean_rp_ex = float(np.mean(rp_ex))
        mean_rm_ex = float(np.mean(rm_ex))
        std_rp_ex = float(np.std(rp_ex, ddof=1))
        std_rm_ex = float(np.std(rm_ex, ddof=1))

        ref_sharpe = round(float(math.sqrt(252.0) * mean_rp_ex / std_rp_ex), 4)
        ref_bench_sharpe = round(float(math.sqrt(252.0) * mean_rm_ex / std_rm_ex), 4)
        downside_std = float(np.sqrt(np.mean(np.minimum(0.0, rp_ex) ** 2)))
        ref_sortino = round(float(math.sqrt(252.0) * mean_rp_ex / downside_std), 4)

        cov_pm = float(np.cov(rp_ex, rm_ex, ddof=1)[0, 1])
        var_m = float(np.var(rm_ex, ddof=1))
        beta = cov_pm / var_m
        alpha_d = mean_rp_ex - beta * mean_rm_ex
        resid = rp_ex - (alpha_d + beta * rm_ex)
        s2 = float(np.sum(resid ** 2) / (num_dates - 2))
        ssx = float(np.sum((rm_ex - mean_rm_ex) ** 2))
        se_alpha = math.sqrt(s2 * (1.0 / num_dates + (mean_rm_ex ** 2) / ssx))
        ref_t_stat = round(float(alpha_d / se_alpha), 3)

        active_diff = port_daily_ret - bench_daily_ret
        te_d = float(np.std(active_diff, ddof=1))
        ref_ir = round(float(math.sqrt(252.0) * float(np.mean(active_diff)) / te_d), 4)

        self.assertEqual(res_m1["sharpe"], ref_sharpe)
        self.assertEqual(res_m1["benchmark_sharpe"], ref_bench_sharpe)
        self.assertEqual(res_m1["sortino"], ref_sortino)
        self.assertEqual(res_m1["information_ratio"], ref_ir)
        self.assertEqual(res_m1["alpha_t_stat"], ref_t_stat)

        # m=0 (dual intraday milestone) uses hold_steps = max(1, 0) = 1 safely
        spy_fwd_0 = {0: spy_fwd[1]}
        res_m0 = compute_portfolio_curve_and_risk(
            y_pred=y_pred,
            y_true=y_true,
            dates=dates_vec,
            quantiles=quantiles,
            milestones=[0],
            top_k=5,
            spy_forward_returns=spy_fwd_0,
            risk_free_rate=rf_ann,
        )["0d"]
        self.assertEqual(res_m0["sharpe"], res_m1["sharpe"])
        self.assertEqual(res_m0["benchmark_sharpe"], res_m1["benchmark_sharpe"])
        self.assertEqual(res_m0["sortino"], res_m1["sortino"])
        self.assertEqual(res_m0["information_ratio"], res_m1["information_ratio"])
        self.assertEqual(res_m0["alpha_t_stat"], res_m1["alpha_t_stat"])

    def test_staggered_tranche_overlap_risk_invariance_across_horizons(self) -> None:
        """Risk ratios and alpha t-stat must be scale-invariant across m=[1, 5, 20] on i.i.d. daily returns."""
        y_pred, y_true, dates_vec, quantiles, milestones, spy_fwd = _build_synthetic_iid_panel(
            seed=2026,
            n_bars=1200,
            eval_len=1000,
            milestones=[1, 5, 20],
            spy_mu=0.0004,
            spy_sigma=0.010,
            alpha_daily=0.0005,
            beta_true=1.0,
            idio_sigma=0.005,
        )

        res = compute_portfolio_curve_and_risk(
            y_pred=y_pred,
            y_true=y_true,
            dates=dates_vec,
            quantiles=quantiles,
            milestones=milestones,
            top_k=5,
            spy_forward_returns=spy_fwd,
            risk_free_rate=0.0,
        )

        r1, r5, r20 = res["1d"], res["5d"], res["20d"]

        # Without the C1 fix, m=5 metrics inflate by ~sqrt(5)=2.24x and m=20 by ~sqrt(20)=4.47x.
        # With the fix, all five dispersion-based metrics remain within 25% of the 1d baseline.
        for metric in ("sharpe", "benchmark_sharpe", "sortino", "information_ratio", "alpha_t_stat"):
            base = r1[metric]
            self.assertGreater(abs(base), 0.1, f"Expected non-trivial 1d {metric}, got {base}")
            for hk, r_m in (("5d", r5), ("20d", r20)):
                rel_err = abs(r_m[metric] - base) / abs(base)
                self.assertLess(
                    rel_err,
                    0.25,
                    f"{hk} {metric}={r_m[metric]} drifted {rel_err:.1%} from 1d={base}",
                )

        # Scale-invariant CAPM parameters must also remain consistent
        for hk, r_m in (("5d", r5), ("20d", r20)):
            self.assertAlmostEqual(r_m["beta"], r1["beta"], delta=0.15)
            self.assertAlmostEqual(r_m["alpha_annualized"], r1["alpha_annualized"], delta=0.05)

        # Zero-alpha sanity check: with zero true daily alpha, m=20 alpha_t_stat must not be ~4.47x inflated
        y_pred0, y_true0, dates0, q0, ms0, spy_fwd0 = _build_synthetic_iid_panel(
            seed=99,
            n_bars=1200,
            eval_len=1000,
            milestones=[1, 5, 20],
            spy_mu=0.0003,
            spy_sigma=0.010,
            alpha_daily=0.0,
            beta_true=1.0,
            idio_sigma=0.006,
        )
        res0 = compute_portfolio_curve_and_risk(
            y_pred=y_pred0,
            y_true=y_true0,
            dates=dates0,
            quantiles=q0,
            milestones=ms0,
            top_k=5,
            spy_forward_returns=spy_fwd0,
            risk_free_rate=0.0,
        )
        self.assertLess(abs(res0["1d"]["alpha_t_stat"]), 2.5)
        self.assertLess(abs(res0["5d"]["alpha_t_stat"]), 2.5)
        self.assertLess(abs(res0["20d"]["alpha_t_stat"]), 2.5)

    def test_top_k_sharpe_no_long_horizon_bias(self) -> None:
        """top_k_sharpe optimization on milestones=[1, 20] must not favor a weak model via sqrt(20) inflation."""
        rng = np.random.default_rng(31415)
        n_bars = 280
        eval_len = 240
        n_stocks = 10
        milestones = [1, 20]
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-02", periods=n_bars)]
        eval_dates = dates[:eval_len]

        # Generate independent i.i.d. daily stock returns for 10 stocks:
        # - Stocks 0..2: strong positive daily drift (+0.0014/day) -> Model A picks these on 1d
        # - Stocks 3..5: moderate positive daily drift (+0.0005/day) -> Model A picks these on 20d
        # - Stocks 6..7: slightly higher daily drift (+0.0009/day) -> Model B picks these on 20d
        # - Stocks 8..9: zero drift (0.0/day) -> Model B picks these on 1d
        # True daily Sharpe (sigma=0.010):
        #   Model A: 1d ~ +2.22, 20d ~ +0.79 -> true mean ~ 1.51
        #   Model B: 1d ~  0.00, 20d ~ +1.43 -> true mean ~ 0.71
        # Under buggy sqrt(20) inflation:
        #   Model A: (2.22 + 0.79*4.47)/2 = 2.88
        #   Model B: (0.00 + 1.43*4.47)/2 = 3.20 (buggy optimizer wrongly picked Model B!)
        drifts = np.array(
            [0.0014, 0.0014, 0.0014, 0.0005, 0.0005, 0.0005, 0.0009, 0.0009, 0.0, 0.0],
            dtype=np.float64,
        )
        daily_rets = rng.normal(drifts[None, :], 0.010, size=(n_bars, n_stocks))
        closes = 100.0 * np.cumprod(1.0 + daily_rets, axis=0)

        dates_vec = np.repeat(np.asarray(eval_dates, dtype=object), n_stocks)
        n_rows = len(dates_vec)
        targets = np.zeros((n_rows, 2), dtype=np.float64)
        pred_a = np.zeros((n_rows, 2, len(quantiles)), dtype=np.float64)
        pred_b = np.zeros((n_rows, 2, len(quantiles)), dtype=np.float64)

        q_offsets = np.array([-0.02, -0.01, 0.0, 0.01, 0.02], dtype=np.float64)

        for d_idx in range(eval_len):
            for s_idx in range(n_stocks):
                row = d_idx * n_stocks + s_idx
                for h_i, m_val in enumerate(milestones):
                    targets[row, h_i] = float(np.log(closes[d_idx + m_val, s_idx] / closes[d_idx, s_idx]))

                # Model A: ranks stocks 0..2 highest on 1d, stocks 3..5 highest on 20d
                score_a_1d = 0.020 if s_idx in (0, 1, 2) else -0.010
                score_a_20d = 0.020 if s_idx in (3, 4, 5) else -0.010
                pred_a[row, 0, :] = score_a_1d + q_offsets
                pred_a[row, 1, :] = score_a_20d + q_offsets

                # Model B: ranks stocks 8..9 highest on 1d, stocks 6..7 highest on 20d
                score_b_1d = 0.020 if s_idx in (8, 9) else -0.010
                score_b_20d = 0.020 if s_idx in (6, 7) else -0.010
                pred_b[row, 0, :] = score_b_1d + q_offsets
                pred_b[row, 1, :] = score_b_20d + q_offsets

        # Verify precondition: Model B beats Model A on 20d, but Model A has higher true mean Sharpe
        risk_a = compute_portfolio_curve_and_risk(
            y_pred=pred_a, y_true=targets, dates=dates_vec, quantiles=quantiles,
            milestones=milestones, top_k=2, risk_free_rate=0.0,
        )
        risk_b = compute_portfolio_curve_and_risk(
            y_pred=pred_b, y_true=targets, dates=dates_vec, quantiles=quantiles,
            milestones=milestones, top_k=2, risk_free_rate=0.0,
        )
        self.assertGreater(risk_b["20d"]["sharpe"], risk_a["20d"]["sharpe"])
        mean_sharpe_a = 0.5 * (risk_a["1d"]["sharpe"] + risk_a["20d"]["sharpe"])
        mean_sharpe_b = 0.5 * (risk_b["1d"]["sharpe"] + risk_b["20d"]["sharpe"])
        self.assertGreater(mean_sharpe_a, mean_sharpe_b)

        # Optimize ensemble weights with top_k_sharpe: must prefer Model A over Model B
        opt = optimize_ensemble_weights(
            member_preds=[pred_a, pred_b],
            targets=targets,
            dates=dates_vec,
            quantiles=quantiles,
            milestones=milestones,
            mode="top_k_sharpe",
            shrinkage_lambda=0.05,
            top_k=2,
            n_folds=3,
        )
        weights = opt["weights"]
        self.assertEqual(len(weights), 2)
        self.assertGreater(
            weights[0],
            weights[1],
            f"Expected Model A to receive higher weight than Model B, got {weights}",
        )


if __name__ == "__main__":
    unittest.main()
