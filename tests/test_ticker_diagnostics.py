"""Tests for per-ticker backtest accuracy diagnostics, SQLite history persistence,
lazy cache backfill, Model-vs-Model attribution, and REST API endpoints.
"""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock

import numpy as np

from stock_app.backtester import RollingBacktester, _atomic_savez_compressed
from stock_app.bridge import MLStockBridge
from stock_app.db import StockAppDatabase
from stock_app.model_registry import ModelRegistry
from stock_app.server import create_server
from stock_app.ticker_diagnostics import (
    build_horizon_summary_from_rows,
    compare_model_ticker_diagnostics,
    compute_ticker_diagnostics,
    infer_ticker_region,
    reclassify_rows_for_min_obs,
    ticker_rows_to_csv,
)


def _make_synthetic_backtest_arrays(
    n_dates: int = 30,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float], list[int], dict]:
    """Builds deterministic synthetic predictions where:
    - GOOD_TECH: strong positive IC & high balanced hit rate (Tech / AMER)
    - BAD_FIN: strong negative IC & low hit rate, frequently predicted high (Portfolio Drag)
    - DRIFT_EN: strong uptrend (85% positive actuals), always predicted +0.01 (high raw HR, 50% balanced HR)
    - LOW_N: only 4 observations (should be classified as 'insufficient')
    - APAC_OK: positive IC in APAC (.T suffix)
    """
    rng = np.random.default_rng(seed)
    quantiles = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    milestones = [1, 2]
    dates = [f"2026-10-{d + 1:02d}" for d in range(n_dates)]

    preds_list = []
    targets_list = []
    dates_list = []
    tickers_list = []

    for t_idx, d_str in enumerate(dates):
        # 1. GOOD_TECH: accurate forecast with well-calibrated cone
        y1 = float(rng.normal(0.0, 0.02))
        y2 = float(rng.normal(0.0, 0.03))
        p1 = y1 * 0.85 + float(rng.normal(0.0, 0.004))
        p2 = y2 * 0.85 + float(rng.normal(0.0, 0.005))
        preds_list.append([
            [p1 - 0.04, p1 - 0.03, p1 - 0.015, p1, p1 + 0.015, p1 + 0.03, p1 + 0.04],
            [p2 - 0.05, p2 - 0.04, p2 - 0.02, p2, p2 + 0.02, p2 + 0.04, p2 + 0.05],
        ])
        targets_list.append([y1, y2])
        dates_list.append(d_str)
        tickers_list.append("GOOD_TECH")

        # 2. BAD_FIN: anti-predictive AND overconfident narrow cone AND picked often (high q50)
        y1_b = float(rng.normal(-0.015, 0.025))
        y2_b = float(rng.normal(-0.02, 0.035))
        p1_b = -y1_b * 0.7 + 0.04  # Always high positive prediction -> gets picked Top-K & loses
        p2_b = -y2_b * 0.7 + 0.05
        preds_list.append([
            [p1_b - 0.003, p1_b - 0.002, p1_b - 0.001, p1_b, p1_b + 0.001, p1_b + 0.002, p1_b + 0.003],
            [p2_b - 0.003, p2_b - 0.002, p2_b - 0.001, p2_b, p2_b + 0.001, p2_b + 0.002, p2_b + 0.003],
        ])
        targets_list.append([y1_b, y2_b])
        dates_list.append(d_str)
        tickers_list.append("BAD_FIN")

        # 3. DRIFT_EN: 80% up days, model always predicts slightly positive -> raw HR ~80%, balanced HR = 50%
        y1_d = 0.012 if (t_idx % 5 != 0) else -0.012
        y2_d = 0.018 if (t_idx % 5 != 0) else -0.018
        p1_d = 0.005 + 0.0001 * (t_idx % 3)
        p2_d = 0.008 + 0.0001 * (t_idx % 3)
        preds_list.append([
            [p1_d - 0.03, p1_d - 0.02, p1_d - 0.01, p1_d, p1_d + 0.01, p1_d + 0.02, p1_d + 0.03],
            [p2_d - 0.04, p2_d - 0.03, p2_d - 0.015, p2_d, p2_d + 0.015, p2_d + 0.03, p2_d + 0.04],
        ])
        targets_list.append([y1_d, y2_d])
        dates_list.append(d_str)
        tickers_list.append("DRIFT_EN")

        # 4. APAC_OK (.T suffix -> APAC region)
        y1_a = float(rng.normal(0.0, 0.018))
        y2_a = float(rng.normal(0.0, 0.025))
        p1_a = y1_a * 0.65 + float(rng.normal(0.0, 0.008))
        p2_a = y2_a * 0.65 + float(rng.normal(0.0, 0.010))
        preds_list.append([
            [p1_a - 0.03, p1_a - 0.02, p1_a - 0.01, p1_a, p1_a + 0.01, p1_a + 0.02, p1_a + 0.03],
            [p2_a - 0.04, p2_a - 0.03, p2_a - 0.015, p2_a, p2_a + 0.015, p2_a + 0.03, p2_a + 0.04],
        ])
        targets_list.append([y1_a, y2_a])
        dates_list.append(d_str)
        tickers_list.append("7203.T")

        # 5. LOW_N: only appears on first 4 dates
        if t_idx < 4:
            y1_l = 0.01 * (t_idx + 1)
            y2_l = 0.015 * (t_idx + 1)
            preds_list.append([
                [0.0, 0.002, 0.005, y1_l, y1_l + 0.01, y1_l + 0.02, y1_l + 0.03],
                [0.0, 0.002, 0.005, y2_l, y2_l + 0.01, y2_l + 0.02, y2_l + 0.03],
            ])
            targets_list.append([y1_l, y2_l])
            dates_list.append(d_str)
            tickers_list.append("LOW_N")

    meta_lookup = {
        "GOOD_TECH": {"name": "Good Tech Corp", "sector": "Technology", "universe": "nasdaq100"},
        "BAD_FIN": {"name": "Bad Finance Inc", "sector": "Financials", "universe": "sp500"},
        "DRIFT_EN": {"name": "Drift Energy Co", "sector": "Energy", "universe": "sp500"},
        "7203.T": {"name": "Toyota Motor", "sector": "Consumer Discretionary", "universe": "nikkei225"},
        "LOW_N": {"name": "Sparse Ticker", "sector": "Healthcare", "universe": "sp500"},
    }
    return (
        np.asarray(preds_list, dtype=np.float32),
        np.asarray(targets_list, dtype=np.float32),
        np.asarray(dates_list, dtype=object),
        np.asarray(tickers_list, dtype=object),
        quantiles,
        milestones,
        meta_lookup,
    )


class TestTickerDiagnosticsEngine(unittest.TestCase):
    def test_region_inference(self) -> None:
        self.assertEqual(infer_ticker_region("7203.T", "nikkei225"), "APAC")
        self.assertEqual(infer_ticker_region("SAP.DE", "dax40"), "EMEA")
        self.assertEqual(infer_ticker_region("NVDA", "nasdaq100"), "AMER")
        self.assertEqual(infer_ticker_region("CUSTOM", "", "EMEA"), "EMEA")

    def test_compute_full_diagnostics_metrics_and_tiers(self) -> None:
        yp, yt, dates, tickers, quantiles, milestones, meta = _make_synthetic_backtest_arrays(n_dates=30)
        res = compute_ticker_diagnostics(
            y_pred=yp,
            y_true=yt,
            dates=dates,
            tickers=tickers,
            quantiles=quantiles,
            milestones=milestones,
            meta_lookup=meta,
            top_k=1,
            long_k=1,
            short_k=0,
            min_obs=10,
        )
        rows_2d = {r["ticker"]: r for r in res["per_horizon_rows"]["2d"]}
        self.assertEqual(set(rows_2d.keys()), {"GOOD_TECH", "BAD_FIN", "DRIFT_EN", "7203.T", "LOW_N"})

        # GOOD_TECH should be strong with positive IC, high hit rate, high coverage, overlap n_eff = 15.0
        gt = rows_2d["GOOD_TECH"]
        self.assertEqual(gt["n_obs"], 30)
        self.assertAlmostEqual(gt["n_eff"], 15.0, places=2)
        self.assertGreater(gt["ts_ic_spearman"], 0.75)
        self.assertGreater(gt["dir_hit_rate"], 0.75)
        self.assertGreater(gt["balanced_hit_rate"], 0.75)
        self.assertEqual(gt["accuracy_tier"], "strong")
        self.assertEqual(gt["region"], "AMER")
        self.assertEqual(gt["sector"], "Technology")

        # BAD_FIN should be weak, low cone coverage, and a top-k portfolio drag
        bf = rows_2d["BAD_FIN"]
        self.assertLess(bf["ts_ic_spearman"], -0.5)
        self.assertEqual(bf["accuracy_tier"], "weak")
        self.assertLess(bf["cov_80"], 0.25)
        self.assertGreater(bf["topk_picks"], 10)
        self.assertLess(bf["topk_pnl_contrib"], 0.0)

        # DRIFT_EN: raw hit rate ~80%, but balanced hit rate = 50% (always predicted positive)
        de = rows_2d["DRIFT_EN"]
        self.assertAlmostEqual(de["dir_hit_rate"], 0.80, places=2)
        self.assertAlmostEqual(de["balanced_hit_rate"], 0.50, places=2)
        self.assertAlmostEqual(de["hit_rate_lift"], 0.0, places=2)
        self.assertGreater(de["sign_bias"], 0.15)

        # LOW_N: below min_obs -> insufficient tier, and shrunk IC heavily pulled toward prior
        ln = rows_2d["LOW_N"]
        self.assertEqual(ln["n_obs"], 4)
        self.assertEqual(ln["accuracy_tier"], "insufficient")
        self.assertLess(abs(ln["ic_shrunk"]), abs(ln["ts_ic_spearman"]))

        # APAC_OK: APAC region inferred
        self.assertEqual(rows_2d["7203.T"]["region"], "APAC")

        # Summary should list BAD_FIN in portfolio_drags and GOOD_TECH in most_accurate
        sum_2d = res["summary"]["per_horizon"]["2d"]
        self.assertEqual(sum_2d["most_accurate"][0]["ticker"], "GOOD_TECH")
        self.assertEqual(sum_2d["least_accurate"][0]["ticker"], "BAD_FIN")
        self.assertTrue(any(d["ticker"] == "BAD_FIN" for d in sum_2d["portfolio_drags"]))
        self.assertTrue(len(sum_2d["cohorts"]["sector"]) >= 4)
        self.assertTrue(len(sum_2d["cohorts"]["region"]) >= 2)

        # CSV serialization
        csv_text = ticker_rows_to_csv(res["rows"])
        self.assertIn("ts_ic_spearman", csv_text)
        self.assertIn("GOOD_TECH", csv_text)
        self.assertIn("BAD_FIN", csv_text)

    def test_model_vs_model_comparison_complementarity(self) -> None:
        yp_a, yt, dates, tickers, quantiles, milestones, meta = _make_synthetic_backtest_arrays(n_dates=25, seed=1)
        # Flip predictions on GOOD_TECH vs BAD_FIN for model B so models are complementary
        yp_b = yp_a.copy()
        for i, sym in enumerate(tickers):
            if sym == "GOOD_TECH":
                yp_b[i] = -yp_b[i]
            elif sym == "BAD_FIN":
                yp_b[i] = -yp_b[i]

        diag_a = compute_ticker_diagnostics(yp_a, yt, dates, tickers, quantiles, milestones, meta_lookup=meta, min_obs=10)
        diag_b = compute_ticker_diagnostics(yp_b, yt, dates, tickers, quantiles, milestones, meta_lookup=meta, min_obs=10)

        comp = compare_model_ticker_diagnostics(
            rows_a=diag_a["per_horizon_rows"]["2d"],
            rows_b=diag_b["per_horizon_rows"]["2d"],
            label_a="model_A",
            label_b="model_B",
            horizon="2d",
            min_obs=10,
        )
        self.assertEqual(comp["common_qualified_tickers"], 4)
        self.assertEqual(comp["model_a_edges"][0]["ticker"], "GOOD_TECH")
        self.assertEqual(comp["model_b_edges"][0]["ticker"], "BAD_FIN")
        self.assertLess(comp["ic_profile_correlation"], 0.0)
        self.assertTrue(any("complementarity" in t.lower() for t in comp["takeaways"]))

    def test_h1_retains_idxx_and_excludes_synthetic_placeholders_before_topk(self) -> None:
        """H1: Real tickers like IDXX stay in output & Top-K; slot0/id123 are excluded before Top-K."""
        n_dates = 15
        quantiles = [0.10, 0.50, 0.90]
        milestones = [1]
        preds, targets, dates, tickers = [], [], [], []
        for t in range(n_dates):
            d_str = f"2026-10-{t + 1:02d}"
            y_idxx = 0.01 + 0.002 * (t % 5)
            # Synthetic placeholders have huge positive q50 that would steal Top-1 slot if not filtered first
            for fake in ("slot0", "id123"):
                preds.append([[0.50, 0.90, 1.20]])
                targets.append([-0.05])
                dates.append(d_str)
                tickers.append(fake)
            preds.append([[y_idxx - 0.02, y_idxx + 0.01, y_idxx + 0.03]])
            targets.append([y_idxx])
            dates.append(d_str)
            tickers.append("IDXX")

        res = compute_ticker_diagnostics(
            y_pred=np.asarray(preds, dtype=np.float32),
            y_true=np.asarray(targets, dtype=np.float32),
            dates=dates,
            tickers=tickers,
            quantiles=quantiles,
            milestones=milestones,
            top_k=1,
            long_k=1,
            short_k=0,
            min_obs=5,
        )
        rows = {r["ticker"]: r for r in res["per_horizon_rows"]["1d"]}
        self.assertIn("IDXX", rows)
        self.assertNotIn("SLOT0", rows)
        self.assertNotIn("ID123", rows)
        # Because slot0/id123 were excluded BEFORE Top-K attribution, IDXX wins all 15 Top-1 picks
        self.assertEqual(rows["IDXX"]["topk_picks"], n_dates)
        self.assertGreater(rows["IDXX"]["topk_pnl_contrib"], 0.0)

    def test_h2_20d_low_neff_sign_consistency_in_shrinkage_and_tiers(self) -> None:
        """H2: 20d low-n_eff negative-IC ticker never labeled 'strong'; positive-IC never labeled 'weak'."""
        rng = np.random.default_rng(77)
        n_dates = 63  # 20d horizon -> n_eff = 3.15
        quantiles = [0.10, 0.50, 0.90]
        milestones = [20]

        def _run_cohort(majority_sign: float) -> dict:
            preds, targets, dates, tickers = [], [], [], []
            for t in range(n_dates):
                d_str = f"2026-{(t // 28) + 7:02d}-{(t % 28) + 1:02d}"
                # 10 majority tickers drive cross-sectional prior strongly in majority_sign direction
                for m_i in range(10):
                    y_m = float(rng.normal(0.0, 0.04))
                    p_m = majority_sign * (y_m * 0.9 + float(rng.normal(0.0, 0.005)))
                    preds.append([[p_m - 0.05, p_m, p_m + 0.05]])
                    targets.append([y_m])
                    dates.append(d_str)
                    tickers.append(f"MAJ_{m_i}")
                # 1 opposite-sign outlier ticker
                y_o = float(rng.normal(0.0, 0.04))
                p_o = -majority_sign * (y_o * 0.9 + float(rng.normal(0.0, 0.005)))
                preds.append([[p_o - 0.05, p_o, p_o + 0.05]])
                targets.append([y_o])
                dates.append(d_str)
                tickers.append("OUTLIER")
            res = compute_ticker_diagnostics(
                y_pred=np.asarray(preds, dtype=np.float32),
                y_true=np.asarray(targets, dtype=np.float32),
                dates=dates,
                tickers=tickers,
                quantiles=quantiles,
                milestones=milestones,
                min_obs=15,
            )
            return {r["ticker"]: r for r in res["per_horizon_rows"]["20d"]}

        pos_prior_rows = _run_cohort(+1.0)
        neg_outlier = pos_prior_rows["OUTLIER"]
        self.assertLess(neg_outlier["ts_ic_spearman"], -0.5)
        self.assertLess(neg_outlier["ic_shrunk"], 0.0)
        self.assertNotEqual(neg_outlier["accuracy_tier"], "strong")
        for r in pos_prior_rows.values():
            if r["ts_ic_spearman"] is not None and r["ts_ic_spearman"] <= 0:
                self.assertNotEqual(r["accuracy_tier"], "strong")

        neg_prior_rows = _run_cohort(-1.0)
        pos_outlier = neg_prior_rows["OUTLIER"]
        self.assertGreater(pos_outlier["ts_ic_spearman"], 0.5)
        self.assertGreater(pos_outlier["ic_shrunk"], 0.0)
        self.assertNotEqual(pos_outlier["accuracy_tier"], "weak")
        for r in neg_prior_rows.values():
            if r["ts_ic_spearman"] is not None and r["ts_ic_spearman"] >= 0:
                self.assertNotEqual(r["accuracy_tier"], "weak")

    def test_m2_dynamic_min_obs_disjoint_lists_and_zero_qualified_guard(self) -> None:
        """M2: Dynamic min_obs tier reclassification, disjoint summary lists, zero-qualified callout guard."""
        yp, yt, dates, tickers, quantiles, milestones, meta = _make_synthetic_backtest_arrays(n_dates=20)
        res = compute_ticker_diagnostics(yp, yt, dates, tickers, quantiles, milestones, meta_lookup=meta, min_obs=10)
        rows_2d = res["per_horizon_rows"]["2d"]

        # Reclassify with min_obs=30 (> n_obs=20) -> all insufficient, 0 qualified, no broken callout
        recl = reclassify_rows_for_min_obs(rows_2d, min_obs=30)
        self.assertTrue(all(r["accuracy_tier"] == "insufficient" for r in recl))
        sum_zero = build_horizon_summary_from_rows(rows_2d, horizon="2d", min_obs=30)
        self.assertEqual(sum_zero["breadth"]["qualified_tickers"], 0)
        self.assertEqual(sum_zero["breadth"]["strong_count"], 0)
        self.assertEqual(sum_zero["breadth"]["insufficient_count"], len(rows_2d))
        all_callouts = " ".join(sum_zero["accurate_callouts"] + sum_zero["inaccurate_callouts"])
        self.assertNotIn("of 0 qualified", all_callouts)

        # Disjoint most_accurate vs least_accurate and portfolio_drags vs portfolio_winners
        sum_10 = build_horizon_summary_from_rows(rows_2d, horizon="2d", min_obs=10, top_n=15)
        most_syms = {r["ticker"] for r in sum_10["most_accurate"]}
        least_syms = {r["ticker"] for r in sum_10["least_accurate"]}
        self.assertEqual(most_syms & least_syms, set())
        drag_syms = {r["ticker"] for r in sum_10["portfolio_drags"]}
        win_syms = {r["ticker"] for r in sum_10["portfolio_winners"]}
        self.assertEqual(drag_syms & win_syms, set())

    def test_m3_missing_q10_q90_quantiles_and_mismatched_shape(self) -> None:
        """M3: [0.25, 0.50, 0.75] produces cov_80=None, mean_width_80=None; shape mismatch safe."""
        yp, yt, dates, tickers, quantiles, milestones, meta = _make_synthetic_backtest_arrays(n_dates=15)
        # Slice only q25 (idx 2), q50 (idx 3), q75 (idx 4)
        yp_narrow = yp[:, :, [2, 3, 4]]
        res = compute_ticker_diagnostics(
            y_pred=yp_narrow,
            y_true=yt,
            dates=dates,
            tickers=tickers,
            quantiles=[0.25, 0.50, 0.75],
            milestones=milestones,
            meta_lookup=meta,
            min_obs=5,
        )
        rows = res["per_horizon_rows"]["2d"]
        self.assertTrue(len(rows) > 0)
        for r in rows:
            self.assertIsNone(r["cov_80"])
            self.assertIsNone(r["mean_width_80"])

        # Mismatched quantiles length should return empty cleanly without raising
        bad_res = compute_ticker_diagnostics(
            y_pred=yp_narrow,
            y_true=yt,
            dates=dates,
            tickers=tickers,
            quantiles=[0.10, 0.50],
            milestones=milestones,
        )
        self.assertEqual(bad_res["rows"], [])

    def test_m4_compare_filters_horizon_excludes_wrong_sign_and_symmetric_vol_bucket(self) -> None:
        """M4: compare_model_ticker_diagnostics filters by horizon, excludes wrong-sign edges, symmetric vol_bucket."""
        rows_a = [
            {"horizon": "2d", "ticker": "AAA", "sector": "Tech", "region": "AMER", "vol_bucket": "high", "n_obs": 20, "ts_ic_spearman": 0.40, "dir_hit_rate": 0.65},
            {"horizon": "5d", "ticker": "AAA", "sector": "Tech", "region": "AMER", "vol_bucket": "high", "n_obs": 20, "ts_ic_spearman": -0.90, "dir_hit_rate": 0.20},
            {"horizon": "2d", "ticker": "BBB", "sector": "Tech", "region": "AMER", "vol_bucket": "low", "n_obs": 20, "ts_ic_spearman": 0.25, "dir_hit_rate": 0.60},
        ]
        rows_b = [
            {"horizon": "2d", "ticker": "AAA", "sector": "Tech", "region": "AMER", "vol_bucket": "low", "n_obs": 20, "ts_ic_spearman": 0.10, "dir_hit_rate": 0.55},
            {"horizon": "5d", "ticker": "AAA", "sector": "Tech", "region": "AMER", "vol_bucket": "low", "n_obs": 20, "ts_ic_spearman": 0.80, "dir_hit_rate": 0.80},
            {"horizon": "2d", "ticker": "BBB", "sector": "Tech", "region": "AMER", "vol_bucket": "high", "n_obs": 20, "ts_ic_spearman": 0.05, "dir_hit_rate": 0.52},
        ]
        comp_ab = compare_model_ticker_diagnostics(rows_a, rows_b, "A", "B", horizon="2d", min_obs=10)
        comp_ba = compare_model_ticker_diagnostics(rows_b, rows_a, "B", "A", horizon="2d", min_obs=10)

        # Filtered to 2d (not overwritten by 5d!)
        self.assertAlmostEqual(comp_ab["mean_ic_a"], 0.325, places=3)
        # All delta_ic > 0 -> model_b_edges must be EMPTY (no wrong-sign edges)
        self.assertEqual(len(comp_ab["model_a_edges"]), 2)
        self.assertEqual(len(comp_ab["model_b_edges"]), 0)
        self.assertEqual(len(comp_ba["model_a_edges"]), 0)
        self.assertEqual(len(comp_ba["model_b_edges"]), 2)
        # Symmetric vol_bucket resolution under A <-> B swap
        vb_ab = {p["ticker"]: p["vol_bucket"] for p in comp_ab["paired_tickers"]}
        vb_ba = {p["ticker"]: p["vol_bucket"] for p in comp_ba["paired_tickers"]}
        self.assertEqual(vb_ab, vb_ba)

    def test_m7_all_positive_drift_returns_none_balanced_hit_rate(self) -> None:
        """M7: 100%-up realized drift sets balanced_hit_rate=None instead of 1.0."""
        n_dates = 15
        quantiles = [0.10, 0.50, 0.90]
        preds = [[[0.001, 0.01, 0.02]] for _ in range(n_dates)]
        targets = [[0.01 + 0.001 * i] for i in range(n_dates)]  # 100% strictly positive
        dates = [f"2026-10-{i + 1:02d}" for i in range(n_dates)]
        tickers = ["ALL_UP"] * n_dates
        res = compute_ticker_diagnostics(
            y_pred=np.asarray(preds, dtype=np.float32),
            y_true=np.asarray(targets, dtype=np.float32),
            dates=dates,
            tickers=tickers,
            quantiles=quantiles,
            milestones=[1],
            min_obs=5,
        )
        row = res["per_horizon_rows"]["1d"][0]
        self.assertAlmostEqual(row["dir_hit_rate"], 1.0, places=4)
        self.assertIsNone(row["balanced_hit_rate"])

    def test_l1_csv_formula_injection_and_non_finite_floats(self) -> None:
        """L1: CSV neutralizes CWE-1236 formula prefixes and emits '' for nan/inf floats."""
        csv_text = ticker_rows_to_csv(
            [
                {
                    "horizon": "2d",
                    "ticker": "=CMD|'/C calc'!A0",
                    "name": "+SUM(A1:A10)",
                    "sector": "@HYPERLINK(\"http://evil\")",
                    "region": "AMER",
                    "universe": "-2+3",
                    "vol_bucket": "mid",
                    "n_obs": 20,
                    "n_eff": float("nan"),
                    "ts_ic_spearman": float("inf"),
                    "ic_shrunk": -0.123,
                    "accuracy_tier": "neutral",
                }
            ]
        )
        self.assertIn("'=CMD", csv_text)
        self.assertIn("'+SUM(A1:A10)", csv_text)
        self.assertIn("'@HYPERLINK", csv_text)
        self.assertIn("'-2+3", csv_text)
        self.assertNotIn("nan", csv_text.lower())
        self.assertNotIn("inf", csv_text.lower())
        # Negative numeric floats remain unquoted numeric values
        self.assertIn("-0.123", csv_text)


class TestTickerDiagnosticsPersistenceAndAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.db = StockAppDatabase(self.root / "test.db")
        self.cache_dir = self.root / "eval_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_sqlite_history_persistence_batch_and_cascade(self) -> None:
        yp, yt, dates, tickers, quantiles, milestones, meta = _make_synthetic_backtest_arrays(n_dates=25)
        diag = compute_ticker_diagnostics(yp, yt, dates, tickers, quantiles, milestones, meta_lookup=meta, min_obs=10)

        # Persist two historical evaluations for the same ensemble config
        self.db.save_model_config(
            config_id="ens_hist_test",
            name="Test Ensemble",
            kind="ensemble",
            milestones=milestones,
            quantiles=quantiles,
            members=[{"run_id": "m1", "weight": 1.0}],
        )
        ev1 = self.db.save_model_evaluation(
            config_id="ens_hist_test",
            kind="ensemble",
            window_start="2026-07-01",
            window_end="2026-09-30",
            trading_days=63,
            queries_per_date=256,
            top_k=5,
            is_strictly_oos=True,
            metrics={"ic": 0.04},
            equity_curves={},
        )
        n1 = self.db.save_evaluation_ticker_metrics(
            evaluation_id=ev1["id"],
            config_id="ens_hist_test",
            window_start="2026-07-01",
            window_end="2026-09-30",
            ticker_rows=diag["rows"],
        )
        self.assertEqual(n1, len(diag["rows"]))

        ev2 = self.db.save_model_evaluation(
            config_id="ens_hist_test",
            kind="ensemble",
            window_start="2026-09-01",
            window_end="2026-12-01",
            trading_days=63,
            queries_per_date=256,
            top_k=5,
            is_strictly_oos=True,
            metrics={"ic": 0.06},
            equity_curves={},
        )
        self.db.save_evaluation_ticker_metrics(
            evaluation_id=ev2["id"],
            config_id="ens_hist_test",
            window_start="2026-09-01",
            window_end="2026-12-01",
            ticker_rows=diag["rows"],
        )

        # Single-ticker reliability history should report 2 persisted windows & overfitting caveat
        rel = self.db.get_ticker_reliability_history("GOOD_TECH", config_id="ens_hist_test", horizon="2d")
        self.assertTrue(rel["available"])
        self.assertEqual(rel["windows_count"], 2)
        self.assertEqual(rel["latest"]["accuracy_tier"], "strong")
        self.assertIn("overfitting", rel["caveat"].lower())

        # Batch reliability lookup for Screener
        batch = self.db.get_tickers_reliability_batch(["GOOD_TECH", "BAD_FIN", "UNKNOWN_X"], config_id="ens_hist_test")
        self.assertIn("GOOD_TECH", batch)
        self.assertIn("BAD_FIN", batch)
        self.assertNotIn("UNKNOWN_X", batch)
        self.assertEqual(batch["GOOD_TECH"]["windows_count"], 2)

        # Deleting ensemble config should cascade-delete model_evaluations AND model_evaluation_ticker_metrics
        self.assertTrue(self.db.delete_model_config("ens_hist_test"))
        self.assertFalse(self.db.has_evaluation_ticker_metrics(ev1["id"]))
        self.assertFalse(self.db.has_evaluation_ticker_metrics(ev2["id"]))

    def test_lazy_cache_backfill_and_http_endpoints(self) -> None:
        yp, yt, dates, tickers, quantiles, milestones, meta = _make_synthetic_backtest_arrays(n_dates=25)

        # Write a real eval_cache .npz file for model_A (simulating an older run before ticker persistence)
        cache_file = self.cache_dir / "model_A_1700000000_2026-10-01_2026-10-30_256_1.npz"
        _atomic_savez_compressed(
            cache_file,
            preds=yp,
            targets=yt,
            dates=np.asarray(dates, dtype=str),
            tickers=np.asarray(tickers, dtype=str),
            milestones=np.asarray(milestones, dtype=np.int32),
            quantiles=np.asarray(quantiles, dtype=np.float32),
        )

        # Create evaluation row for model_A WITHOUT ticker metrics yet
        ev_a = self.db.save_model_evaluation(
            config_id="model_A",
            kind="single",
            window_start="2026-10-01",
            window_end="2026-10-30",
            trading_days=25,
            queries_per_date=256,
            top_k=5,
            is_strictly_oos=True,
            metrics={"ic": 0.05},
            equity_curves={},
        )
        self.assertFalse(self.db.has_evaluation_ticker_metrics(ev_a["id"]))

        # Persist model_B directly for Model-vs-Model comparison
        diag_b = compute_ticker_diagnostics(-yp, yt, dates, tickers, quantiles, milestones, meta_lookup=meta, min_obs=10)
        ev_b = self.db.save_model_evaluation(
            config_id="model_B",
            kind="single",
            window_start="2026-10-01",
            window_end="2026-10-30",
            trading_days=25,
            queries_per_date=256,
            top_k=5,
            is_strictly_oos=True,
            metrics={"ic": -0.02},
            equity_curves={},
        )
        self.db.save_evaluation_ticker_metrics(
            evaluation_id=ev_b["id"],
            config_id="model_B",
            window_start="2026-10-01",
            window_end="2026-10-30",
            ticker_rows=diag_b["rows"],
        )

        # Build lightweight mock bridge with real DB + RollingBacktester pointing to temp cache_dir
        mock_market = MagicMock()
        mock_market.meta_lookup = meta
        bt = RollingBacktester(
            registry=MagicMock(),
            market_data=mock_market,
            inference_engine=MagicMock(),
            eval_cache_dir=self.cache_dir,
        )

        bridge = object.__new__(MLStockBridge)
        bridge._db = self.db
        bridge._backtester = bt
        bridge._lock = threading.RLock()
        bridge._active_run_id = "model_A"
        bridge.market_data = mock_market
        bridge.registry = MagicMock()
        bridge.inference = MagicMock()

        # Persist a screening run to test GET /api/screen/<id> reliability enrichment
        scr = self.db.save_screening_run(
            universe="sp500",
            top_n=5,
            min_price=5.0,
            interval="1d",
            total_candidates=5,
            total_screened=5,
            checkpoint_path="/tmp/model_A.pt",
            duration_sec=0.5,
            results_payload={
                "top_bullish": [{"ticker": "GOOD_TECH", "last_close": 100.0}],
                "top_bearish": [{"ticker": "BAD_FIN", "last_close": 50.0}],
            },
            hit_predictions=[],
            run_id="model_A",
        )

        server = create_server(host="127.0.0.1", port=0, db=self.db, bridge=bridge)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            def _get(path: str) -> tuple[int, str, bytes]:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", path)
                resp = conn.getresponse()
                body = resp.read()
                ctype = resp.getheader("Content-Type", "")
                conn.close()
                return resp.status, ctype, body

            # 1. GET /api/models/model_A/ticker-diagnostics triggers lazy backfill from .npz!
            status, _ct, body = _get("/api/models/model_A/ticker-diagnostics?horizon=2d&min_obs=10")
            self.assertEqual(status, 200)
            payload = json.loads(body.decode("utf-8"))
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["available"])
            self.assertEqual(payload["horizon"], "2d")
            self.assertEqual(payload["total_rows"], 5)
            self.assertTrue(self.db.has_evaluation_ticker_metrics(ev_a["id"]))

            # 2. CSV export endpoint
            status, ct, body = _get("/api/models/model_A/ticker-diagnostics?horizon=2d&format=csv")
            self.assertEqual(status, 200)
            self.assertIn("text/csv", ct)
            self.assertIn("GOOD_TECH", body.decode("utf-8"))

            # 3. GET /api/models/compare-tickers
            status, _ct, body = _get("/api/models/compare-tickers?run_a=model_A&run_b=model_B&horizon=2d&min_obs=10")
            self.assertEqual(status, 200)
            comp = json.loads(body.decode("utf-8"))
            self.assertTrue(comp["ok"])
            self.assertEqual(comp["comparison"]["common_qualified_tickers"], 4)

            # 4. GET /api/tickers/reliability batch
            status, _ct, body = _get("/api/tickers/reliability?tickers=GOOD_TECH,BAD_FIN&config_id=model_A")
            self.assertEqual(status, 200)
            rel_res = json.loads(body.decode("utf-8"))
            self.assertTrue(rel_res["ok"])
            self.assertEqual(rel_res["reliability"]["GOOD_TECH"]["accuracy_tier"], "strong")
            self.assertEqual(rel_res["reliability"]["BAD_FIN"]["accuracy_tier"], "weak")

            # 5. GET /api/screen/<id> enriches ticker_reliability automatically
            status, _ct, body = _get(f"/api/screen/{scr['id']}")
            self.assertEqual(status, 200)
            scr_res = json.loads(body.decode("utf-8"))
            rel_map = scr_res["screening_run"].get("ticker_reliability") or {}
            self.assertIn("GOOD_TECH", rel_map)
            self.assertIn("BAD_FIN", rel_map)

            # 6. M2 CSV min_obs filtering + L1 security headers + 404 on unavailable CSV
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/models/model_A/ticker-diagnostics?horizon=2d&min_obs=10&format=csv")
            resp = conn.getresponse()
            csv_body = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("Cache-Control"), "no-store")
            self.assertEqual(resp.getheader("X-Content-Type-Options"), "nosniff")
            self.assertIn("GOOD_TECH", csv_body)
            self.assertNotIn("LOW_N", csv_body)  # n_obs=4 filtered out by min_obs=10
            conn.close()

            status, _ct, _body = _get("/api/models/no_such_model/ticker-diagnostics?format=csv")
            self.assertEqual(status, 404)

            # 7. M6 invalid explicit evaluation_id returns 404 (not silent fallback)
            status, _ct, _body = _get("/api/models/model_A/ticker-diagnostics?evaluation_id=999999")
            self.assertEqual(status, 404)
            status, _ct, _body = _get(f"/api/models/model_A/ticker-diagnostics?evaluation_id={ev_b['id']}")
            self.assertEqual(status, 404)

            # 8. M4 window_mismatch in compare-tickers
            ev_c = self.db.save_model_evaluation(
                config_id="model_C",
                kind="single",
                window_start="2026-08-01",
                window_end="2026-08-30",
                trading_days=25,
                queries_per_date=256,
                top_k=5,
                is_strictly_oos=True,
                metrics={"ic": 0.01},
                equity_curves={},
                ticker_rows=diag_b["rows"],
            )
            self.assertTrue(self.db.has_evaluation_ticker_metrics(ev_c["id"]))
            status, _ct, body = _get("/api/models/compare-tickers?run_a=model_A&run_b=model_B&horizon=2d&min_obs=10")
            self.assertEqual(status, 200)
            self.assertFalse(json.loads(body.decode("utf-8"))["window_mismatch"])
            status, _ct, body = _get("/api/models/compare-tickers?run_a=model_A&run_b=model_C&horizon=2d&min_obs=10")
            self.assertEqual(status, 200)
            self.assertTrue(json.loads(body.decode("utf-8"))["window_mismatch"])

            # 9. M1 POST /api/screen attaches ticker_reliability on 1d and skips on 1h
            def _post_screen(interval_val: str) -> dict:
                bridge.run_market_screening = MagicMock(
                    return_value={
                        "id": 99,
                        "interval": interval_val,
                        "resolution": interval_val,
                        "horizon_unit": "h" if interval_val == "1h" else "d",
                        "run_id": "model_A",
                        "results": {"top_bullish": [{"ticker": "GOOD_TECH", "last_close": 100.0}]},
                    }
                )
                conn_p = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                payload_b = json.dumps({"universe": "sp500", "interval": interval_val, "async_job": False}).encode("utf-8")
                conn_p.request(
                    "POST",
                    "/api/screen",
                    body=payload_b,
                    headers={"Content-Type": "application/json", "Content-Length": str(len(payload_b))},
                )
                r = conn_p.getresponse()
                data_r = json.loads(r.read().decode("utf-8"))
                self.assertEqual(r.status, 200)
                conn_p.close()
                return data_r["screening_run"]

            scr_1d = _post_screen("1d")
            self.assertIn("GOOD_TECH", scr_1d.get("ticker_reliability") or {})
            scr_1h = _post_screen("1h")
            self.assertEqual(scr_1h.get("ticker_reliability"), {})
        finally:
            server.shutdown()
            server.server_close()

    def test_c1_new_constructed_backtester_preview_cache_safe(self) -> None:
        """C1: __new__-constructed RollingBacktester (_lock=None, no cache attr) works safely."""
        bt = object.__new__(RollingBacktester)
        bt._lock = None
        rows = [{"horizon": "2d", "ticker": "AAPL", "n_obs": 20}]
        bt._cache_preview_ticker_rows("tok_c1", rows)
        self.assertEqual(bt.pop_or_get_preview_ticker_rows("tok_c1"), rows)

    def test_h3_strict_npz_cache_matching_borrow_zero_and_metrics_refresh(self) -> None:
        """H3: Rejects prefix collision, cross-mode, ambiguous _0/_1; preserves borrow=0.0; refreshes eval_row['metrics']."""
        yp, yt, dates, tickers, quantiles, milestones, meta = _make_synthetic_backtest_arrays(n_dates=20)
        bt = RollingBacktester(
            registry=MagicMock(),
            market_data=MagicMock(meta_lookup=meta),
            inference_engine=MagicMock(),
            eval_cache_dir=self.cache_dir,
        )

        def _write_npz(fname: str) -> None:
            _atomic_savez_compressed(
                self.cache_dir / fname,
                preds=yp,
                targets=yt,
                dates=np.asarray(dates, dtype=str),
                tickers=np.asarray(tickers, dtype=str),
                milestones=np.asarray(milestones, dtype=np.int32),
                quantiles=np.asarray(quantiles, dtype=np.float32),
            )

        # 1. Prefix collision: model_A_v2 must NOT match model_A
        _write_npz("model_A_v2_1700000000_2026-10-01_2026-10-20_256_1.npz")
        ev_prefix = self.db.save_model_evaluation(
            config_id="model_A", kind="single", window_start="2026-10-01", window_end="2026-10-20",
            trading_days=20, queries_per_date=256, top_k=5, is_strictly_oos=True, metrics={"ic": 0.05}, equity_curves={},
        )
        self.assertFalse(bt.ensure_ticker_diagnostics_for_evaluation(self.db, ev_prefix))

        # 2. Cross-mode: mpv2 cache must NOT match single num_passes=1
        _write_npz("model_A_1700000001_2026-10-01_2026-10-20_256_1_mpv2_p6_c50_k5.npz")
        self.assertFalse(bt.ensure_ticker_diagnostics_for_evaluation(self.db, ev_prefix))

        # 3. Ambiguous _0 and _1 when full_universe is unknown in eval_row
        _write_npz("model_B_1700000002_2026-10-01_2026-10-20_256_0.npz")
        _write_npz("model_B_1700000003_2026-10-01_2026-10-20_256_1.npz")
        ev_ambig = self.db.save_model_evaluation(
            config_id="model_B", kind="single", window_start="2026-10-01", window_end="2026-10-20",
            trading_days=20, queries_per_date=256, top_k=5, is_strictly_oos=True, metrics={"ic": 0.04}, equity_curves={},
        )
        self.assertFalse(bt.ensure_ticker_diagnostics_for_evaluation(self.db, ev_ambig))

        # 4. Exact match with short_borrow_rate=0.0 preserved & eval_row['metrics'] refreshed in memory
        _write_npz("model_C_1700000004_2026-10-01_2026-10-20_256_1.npz")
        ev_zero_borrow = self.db.save_model_evaluation(
            config_id="model_C", kind="single", window_start="2026-10-01", window_end="2026-10-20",
            trading_days=20, queries_per_date=256, top_k=1, long_k=0, short_k=1, short_borrow_rate=0.0,
            is_strictly_oos=True, metrics={"ic": 0.05, "full_universe": True}, equity_curves={},
        )
        ev_def_borrow = self.db.save_model_evaluation(
            config_id="model_C", kind="single", window_start="2026-10-01", window_end="2026-10-20",
            trading_days=20, queries_per_date=256, top_k=1, long_k=0, short_k=1, short_borrow_rate=0.50,
            is_strictly_oos=True, metrics={"ic": 0.05, "full_universe": True}, equity_curves={},
        )
        self.assertTrue(bt.ensure_ticker_diagnostics_for_evaluation(self.db, ev_zero_borrow))
        self.assertTrue(bt.ensure_ticker_diagnostics_for_evaluation(self.db, ev_def_borrow))
        # In-memory eval_row['metrics'] refreshed with ticker_diagnostics_summary (and retains original keys)
        self.assertIn("ticker_diagnostics_summary", ev_zero_borrow["metrics"])
        self.assertEqual(ev_zero_borrow["metrics"]["ic"], 0.05)
        self.assertEqual(ev_zero_borrow["metrics"]["ticker_diagnostics_summary"]["min_obs"], 7)

        # Verify short_borrow_rate=0.0 produced strictly higher short PnL than 0.50
        rows_z = self.db.get_evaluation_ticker_metrics(ev_zero_borrow["id"], horizon="2d")
        rows_h = self.db.get_evaluation_ticker_metrics(ev_def_borrow["id"], horizon="2d")
        pnl_z = sum(float(r["topk_pnl_contrib"] or 0.0) for r in rows_z)
        pnl_h = sum(float(r["topk_pnl_contrib"] or 0.0) for r in rows_h)
        self.assertGreater(pnl_z, pnl_h)

    def test_h4_registry_strips_heavy_summary_and_db_metadata_has_flag(self) -> None:
        """H4: ModelRegistry strips heavy ticker_diagnostics_summary; db metadata reports has_ticker_metrics."""
        stripped = ModelRegistry._strip_heavy_eval_fields(
            {"id": 1, "metrics": {"ic": 0.05, "ticker_diagnostics_summary": {"per_horizon": {"2d": {"big": True}}}}}
        )
        self.assertNotIn("ticker_diagnostics_summary", stripped["metrics"])
        self.assertTrue(stripped["metrics"]["has_ticker_diagnostics_summary"])
        self.assertEqual(stripped["metrics"]["ic"], 0.05)

        ev1 = self.db.save_model_evaluation(
            config_id="m_meta", kind="single", window_start="2026-09-01", window_end="2026-10-01",
            trading_days=20, queries_per_date=256, top_k=5, is_strictly_oos=True,
            metrics={"ic": 0.04, "ticker_diagnostics_summary": {"huge": [1, 2, 3]}}, equity_curves={"nav": [1.0]},
        )
        ev2 = self.db.save_model_evaluation(
            config_id="m_meta", kind="single", window_start="2026-10-01", window_end="2026-11-01",
            trading_days=20, queries_per_date=256, top_k=5, is_strictly_oos=True,
            metrics={"ic": 0.06}, equity_curves={"nav": [1.1]},
            ticker_rows=[{"horizon": "2d", "ticker": "NVDA", "n_obs": 20, "ts_ic_spearman": 0.2, "ic_shrunk": 0.1}],
        )
        meta_list = self.db.get_model_evaluations_metadata("m_meta", limit=10)
        by_id = {m["id"]: m for m in meta_list}
        self.assertFalse(by_id[ev1["id"]]["has_ticker_metrics"])
        self.assertTrue(by_id[ev2["id"]]["has_ticker_metrics"])
        self.assertNotIn("metrics", by_id[ev2["id"]])
        self.assertNotIn("equity_curves", by_id[ev2["id"]])

    def test_h5_reliability_history_fallback_locking_dedup_caveat_and_clamp(self) -> None:
        """H5: Preserves requested_config_id on fallback, locks model+horizon before LIMIT, dedups windows, dynamic caveat, clamps limit."""
        # Model 1 has two evaluations on the SAME window (duplicate single/multipass) + a second window, with 1d & 2d
        for w_s, w_e, td, ic_val in [
            ("2026-08-01", "2026-09-01", 20, 0.10),
            ("2026-08-01", "2026-09-01", 20, 0.30),  # duplicate window (newer) -> should win dedup
            ("2026-09-01", "2026-10-01", 20, 0.50),
        ]:
            self.db.save_model_evaluation(
                config_id="m_hist_a", kind="single", window_start=w_s, window_end=w_e,
                trading_days=td, queries_per_date=256, top_k=5, is_strictly_oos=True,
                metrics={}, equity_curves={},
                ticker_rows=[
                    {"horizon": "1d", "ticker": "NVDA", "n_obs": 20, "ts_ic_spearman": -0.50, "dir_hit_rate": 0.30},
                    {"horizon": "2d", "ticker": "NVDA", "n_obs": 20, "ts_ic_spearman": ic_val, "dir_hit_rate": 0.60},
                ],
            )
        # Model 2 also has NVDA so fallback must lock to ONE model only (not mix m_hist_a and m_hist_b)
        self.db.save_model_evaluation(
            config_id="m_hist_b", kind="single", window_start="2026-07-01", window_end="2026-08-01",
            trading_days=45, queries_per_date=256, top_k=5, is_strictly_oos=True,
            metrics={}, equity_curves={},
            ticker_rows=[{"horizon": "2d", "ticker": "NVDA", "n_obs": 45, "ts_ic_spearman": -0.80, "dir_hit_rate": 0.25}],
        )

        # Fallback from non-evaluated config_id preserves requested_config_id & locks to one model and one horizon
        rel = self.db.get_ticker_reliability_history("NVDA", config_id="untested_model", horizon=None, limit=10)
        self.assertTrue(rel["available"])
        self.assertEqual(rel["requested_config_id"], "untested_model")
        self.assertFalse(rel["is_active_model_match"])
        self.assertEqual(rel["horizon"], "2d")
        self.assertTrue(all(h["horizon"] == "2d" for h in rel["history"]))
        self.assertEqual({h["config_id"] for h in rel["history"]}, {rel["matched_config_id"]})

        # Direct query on m_hist_a checks dedup (2 unique windows, avg IC = (0.50 + 0.30)/2 = 0.40) and 20-day caveat
        rel_a = self.db.get_ticker_reliability_history("NVDA", config_id="m_hist_a", horizon=None, limit=10)
        self.assertEqual(rel_a["windows_count"], 2)
        self.assertAlmostEqual(rel_a["avg_ic_across_history"], 0.40, places=3)
        self.assertIn("20-day", rel_a["caveat"])

        # Negative limit clamped to 1 (never SQLite LIMIT -1 unlimited)
        rel_clamped = self.db.get_ticker_reliability_history("NVDA", config_id="m_hist_a", horizon="2d", limit=-5)
        self.assertEqual(len(rel_clamped["history"]), 1)

    def test_h6_distinct_preview_ticker_tokens(self) -> None:
        """H6: Two preview calls produce distinct preview_ticker_tokens without colliding."""
        yp, yt, dates, tickers, quantiles, milestones, meta = _make_synthetic_backtest_arrays(n_dates=15)
        bt = object.__new__(RollingBacktester)
        bt._lock = threading.RLock()
        bt._preview_ticker_rows_cache = {}
        bt.market_data = MagicMock(meta_lookup=meta)
        bt.get_spy_forward_returns = MagicMock(return_value={})
        bt.eval_cache_dir = self.cache_dir

        def _make_ev(run_id: str, scale: float) -> dict:
            return {
                "run_id": run_id,
                "is_dual": False,
                "resolution": "1d",
                "milestones": milestones,
                "quantiles": quantiles,
                "num_passes": 1,
                "cohort_fraction": 1.0,
                "window_start": dates[0],
                "window_end": dates[-1],
                "trading_days": 15,
                "is_strictly_oos": True,
                "metrics_top5": {"ic_median": 0.05},
                "metrics_top10": {"ic_median": 0.05},
                "per_horizon": {},
                "_raw_preds": yp * scale,
                "_raw_targets": yt,
                "_dates": np.asarray(dates, dtype=object),
                "_tickers": np.asarray(tickers, dtype=object),
                "_hit_rates": None,
                "_short_hit_rates": None,
                "_sign_consistency": None,
            }

        pre = {"m1": _make_ev("m1", 1.0), "m2": _make_ev("m2", 0.5)}
        r1 = bt.preview_or_evaluate_ensemble(
            db=None, member_run_ids=["m1", "m2"], optimizer_mode="manual", manual_weights=[0.8, 0.2],
            precomputed_evals=pre, trading_days=15,
        )
        r2 = bt.preview_or_evaluate_ensemble(
            db=None, member_run_ids=["m1", "m2"], optimizer_mode="manual", manual_weights=[0.2, 0.8],
            precomputed_evals=pre, trading_days=15,
        )
        tok1 = r1.get("preview_ticker_token")
        tok2 = r2.get("preview_ticker_token")
        self.assertTrue(tok1 and tok2)
        self.assertNotEqual(tok1, tok2)
        self.assertIsNotNone(bt.pop_or_get_preview_ticker_rows(tok1))
        self.assertIsNotNone(bt.pop_or_get_preview_ticker_rows(tok2))

    def test_m6_l2_l4_batch_gt500_atomic_save_sanitization_and_like_escape(self) -> None:
        """M6/L2/L4: >500 ticker batch lookup, atomic save_model_evaluation, inf/numpy sanitization, LIKE escape."""
        # Build 550 tickers including wildcard chars and numpy/inf values
        rows = [
            {
                "horizon": "2d",
                "ticker": f"T{i:04d}",
                "name": f"Ticker {i}",
                "sector": "Tech",
                "n_obs": np.int64(20),
                "ts_ic_spearman": np.float64(0.15),
                "ic_shrunk": float("inf") if i == 0 else np.float64(0.10),
                "dir_hit_rate": float("nan") if i == 0 else 0.60,
                "accuracy_tier": "strong",
            }
            for i in range(550)
        ]
        rows.append(
            {
                "horizon": "2d",
                "ticker": "A_B%C",
                "name": "Special 100% Corp",
                "sector": "Tech",
                "n_obs": 20,
                "ts_ic_spearman": 0.20,
                "ic_shrunk": 0.12,
                "dir_hit_rate": 0.62,
                "accuracy_tier": "strong",
            }
        )
        ev = self.db.save_model_evaluation(
            config_id="m_bulk", kind="single", window_start="2026-10-01", window_end="2026-11-01",
            trading_days=20, queries_per_date=256, top_k=5, is_strictly_oos=True,
            metrics={"ic": 0.1}, equity_curves={}, ticker_rows=rows,
        )
        self.assertTrue(self.db.has_evaluation_ticker_metrics(ev["id"]))

        # Verify SQLite column types: no BLOB from numpy scalars, inf/nan converted to NULL
        with self.db._connection() as conn:
            t_row = conn.execute(
                """
                SELECT typeof(n_obs), typeof(ts_ic_spearman), typeof(ic_shrunk), typeof(dir_hit_rate)
                FROM model_evaluation_ticker_metrics
                WHERE evaluation_id = ? AND ticker = 'T0000'
                """,
                (ev["id"],),
            ).fetchone()
            self.assertEqual(tuple(t_row), ("integer", "real", "null", "null"))

        # Batch lookup > 500 tickers works across chunks
        batch = self.db.get_tickers_reliability_batch([f"T{i:04d}" for i in range(550)], config_id="m_bulk", horizon="2d")
        self.assertEqual(len(batch), 550)

        # LIKE escape: searching "%" or "_" must ONLY match literal "A_B%C", not all 551 rows
        pct_matches = self.db.get_evaluation_ticker_metrics(ev["id"], horizon="2d", search="%")
        self.assertEqual([r["ticker"] for r in pct_matches], ["A_B%C"])
        und_matches = self.db.get_evaluation_ticker_metrics(ev["id"], horizon="2d", search="_")
        self.assertEqual([r["ticker"] for r in und_matches], ["A_B%C"])

    def test_reliability_pre_filter_and_overview_and_screen_api(self) -> None:
        """Tests filter_tickers_by_reliability, GET /api/overview reliability attachment, and POST /api/screen params."""
        from stock_app.ticker_diagnostics import filter_tickers_by_reliability

        rows = [
            {
                "horizon": "2d", "ticker": "HIGH_BOTH", "n_obs": 60, "n_eff": 30.0,
                "ts_ic_spearman": 0.22, "dir_hit_rate": 0.62, "accuracy_tier": "strong",
            },
            {
                "horizon": "2d", "ticker": "LOW_IC", "n_obs": 60, "n_eff": 30.0,
                "ts_ic_spearman": -0.08, "dir_hit_rate": 0.60, "accuracy_tier": "weak",
            },
            {
                "horizon": "2d", "ticker": "LOW_HR", "n_obs": 60, "n_eff": 30.0,
                "ts_ic_spearman": 0.15, "dir_hit_rate": 0.44, "accuracy_tier": "neutral",
            },
        ]
        self.db.save_model_evaluation(
            config_id="m_rel", kind="single",
            window_start="2026-09-01", window_end="2026-12-01",
            trading_days=60, queries_per_date=256, top_k=5, is_strictly_oos=True,
            metrics={"ic": 0.08}, equity_curves={}, ticker_rows=rows,
        )

        # No thresholds -> no-op
        kept, meta = filter_tickers_by_reliability(self.db, ["HIGH_BOTH", "LOW_IC", "UNRATED"], config_id="m_rel")
        self.assertEqual(kept, ["HIGH_BOTH", "LOW_IC", "UNRATED"])
        self.assertFalse(meta["active"])

        # Min IC + Min HR without keep_unrated
        kept, meta = filter_tickers_by_reliability(
            self.db, ["HIGH_BOTH", "LOW_IC", "LOW_HR", "UNRATED"],
            config_id="m_rel", min_ticker_ic=0.05, min_ticker_hit_rate=0.52, keep_unrated=False,
        )
        self.assertEqual(kept, ["HIGH_BOTH"])
        self.assertTrue(meta["active"])
        self.assertEqual(meta["excluded_count"], 3)

        # With keep_unrated=True -> UNRATED retained
        kept2, _ = filter_tickers_by_reliability(
            self.db, ["HIGH_BOTH", "LOW_IC", "LOW_HR", "UNRATED"],
            config_id="m_rel", min_ticker_ic=0.05, min_ticker_hit_rate=0.52, keep_unrated=True,
        )
        self.assertEqual(kept2, ["HIGH_BOTH", "UNRATED"])

        # Out-of-bounds thresholds rejected
        with self.assertRaises(ValueError):
            filter_tickers_by_reliability(self.db, ["HIGH_BOTH"], config_id="m_rel", min_ticker_ic=1.5)
        with self.assertRaises(ValueError):
            filter_tickers_by_reliability(self.db, ["HIGH_BOTH"], config_id="m_rel", min_ticker_hit_rate=1.2)

        # All candidates excluded raises helpful error
        with self.assertRaises(ValueError):
            filter_tickers_by_reliability(self.db, ["LOW_IC"], config_id="m_rel", min_ticker_ic=0.50)

        # Save a prediction so GET /api/overview includes tracked_stocks with reliability attached
        self.db.save_prediction(
            ticker="HIGH_BOTH", name="High Both Corp", sector="Technology", universe="sp500",
            is_index=False, anchor_date="2026-12-01", anchor_close=100.0, source="manual",
            milestones=[1, 2], quantiles=[0.1, 0.5, 0.9], cone=[], summary={"cum2d_ret_50": 0.02},
            run_id="m_rel",
        )

        bridge = object.__new__(MLStockBridge)
        bridge._db = self.db
        bridge._backtester = None
        bridge._lock = threading.RLock()
        bridge._active_run_id = "m_rel"
        bridge.get_system_status = lambda: {"active_run_id": "m_rel"}
        captured_screen_kwargs: dict = {}

        def _fake_screen(**kwargs):
            captured_screen_kwargs.update(kwargs)
            return {
                "id": 99, "universe": "sp500", "run_id": "m_rel",
                "results": {"top_bullish": [{"ticker": "HIGH_BOTH", "last_close": 100.0}]},
            }

        bridge.run_market_screening = _fake_screen
        bridge.search_parquet_tickers = lambda **kwargs: [
            {"ticker": "HIGH_BOTH", "name": "High Both", "sector": "Tech", "universe": "sp500", "total_predictions": 1},
            {"ticker": "LOW_IC", "name": "Low IC", "sector": "Energy", "universe": "sp500", "total_predictions": 0},
        ]
        server = create_server(host="127.0.0.1", port=0, db=self.db, bridge=bridge)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/overview")
            resp = conn.getresponse()
            ov = json.loads(resp.read().decode("utf-8"))
            conn.close()
            self.assertEqual(resp.status, 200)
            ts = {s["ticker"]: s for s in ov["tracked_stocks"]}
            self.assertIn("HIGH_BOTH", ts)
            self.assertAlmostEqual(ts["HIGH_BOTH"]["reliability"]["ts_ic_spearman"], 0.22, places=3)
            # Prediction history also receives reliability & metadata enrichment
            ph = {p["ticker"]: p for p in ov["prediction_history"]}
            self.assertIn("HIGH_BOTH", ph)
            self.assertAlmostEqual(ph["HIGH_BOTH"]["reliability"]["ts_ic_spearman"], 0.22, places=3)
            self.assertEqual(ph["HIGH_BOTH"]["sector"], "Technology")
            self.assertEqual(ph["HIGH_BOTH"]["universe"], "sp500")

            # GET /api/parquet/search attaches reliability batch for unified dashboard filter
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/parquet/search?q=&universe=sp500&model_run=m_rel")
            resp = conn.getresponse()
            pq = json.loads(resp.read().decode("utf-8"))
            conn.close()
            self.assertEqual(resp.status, 200)
            pq_by_sym = {x["ticker"]: x for x in pq["tickers"]}
            self.assertAlmostEqual(pq_by_sym["HIGH_BOTH"]["reliability"]["ts_ic_spearman"], 0.22, places=3)
            self.assertAlmostEqual(pq_by_sym["LOW_IC"]["reliability"]["ts_ic_spearman"], -0.08, places=3)

            # POST /api/screen passes min_ticker_ic, min_ticker_hit_rate, keep_unrated_reliability
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            payload = json.dumps({
                "universe": "sp500", "min_ticker_ic": 0.05,
                "min_ticker_hit_rate": 0.55, "keep_unrated_reliability": True, "async_job": False,
            })
            conn.request(
                "POST", "/api/screen", body=payload,
                headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
            )
            resp = conn.getresponse()
            resp.read()
            conn.close()
            self.assertEqual(resp.status, 200)
            self.assertAlmostEqual(captured_screen_kwargs["min_ticker_ic"], 0.05)
            self.assertAlmostEqual(captured_screen_kwargs["min_ticker_hit_rate"], 0.55)
            self.assertTrue(captured_screen_kwargs["keep_unrated_reliability"])

            # Invalid bounds -> 400
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST", "/api/screen",
                body=json.dumps({"universe": "sp500", "min_ticker_ic": 2.0, "async_job": False}),
                headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
            )
            resp = conn.getresponse()
            resp.read()
            conn.close()
            self.assertEqual(resp.status, 400)
        finally:
            server.shutdown()
            server.server_close()

    def test_l1_rejects_bool_reliability_thresholds(self) -> None:
        """L1: filter_tickers_by_reliability rejects bool values for min_ticker_ic and min_ticker_hit_rate."""
        from stock_app.ticker_diagnostics import filter_tickers_by_reliability

        for bad_bool in (True, False, np.bool_(True), np.bool_(False)):
            with self.assertRaises(ValueError):
                filter_tickers_by_reliability(self.db, ["AAPL"], config_id="m_rel", min_ticker_ic=bad_bool)
            with self.assertRaises(ValueError):
                filter_tickers_by_reliability(self.db, ["AAPL"], config_id="m_rel", min_ticker_hit_rate=bad_bool)

    def test_h6_partial_null_metric_rows_parity_with_keep_unrated(self) -> None:
        """H6: Partial/null metric rows respect keep_unrated while STILL enforcing the other threshold."""
        from stock_app.ticker_diagnostics import filter_tickers_by_reliability

        rows = [
            {"horizon": "2d", "ticker": "EXACT_57", "n_obs": 30, "ts_ic_spearman": 0.10, "dir_hit_rate": 0.57},
            {"horizon": "2d", "ticker": "NULL_IC_LOW_HR", "n_obs": 30, "ts_ic_spearman": None, "dir_hit_rate": 0.10},
            {"horizon": "2d", "ticker": "NULL_IC_HIGH_HR", "n_obs": 30, "ts_ic_spearman": None, "dir_hit_rate": 0.65},
            {"horizon": "2d", "ticker": "HIGH_IC_NULL_HR", "n_obs": 30, "ts_ic_spearman": 0.25, "dir_hit_rate": None},
            {"horizon": "2d", "ticker": "LOW_IC_NULL_HR", "n_obs": 30, "ts_ic_spearman": -0.10, "dir_hit_rate": None},
            {"horizon": "2d", "ticker": "BOTH_NULL", "n_obs": 30, "ts_ic_spearman": None, "dir_hit_rate": None},
        ]
        self.db.save_model_evaluation(
            config_id="m_h6", kind="single",
            window_start="2026-09-01", window_end="2026-12-01",
            trading_days=30, queries_per_date=256, top_k=5, is_strictly_oos=True,
            metrics={"ic": 0.05}, equity_curves={}, ticker_rows=rows,
        )
        cands = [
            "EXACT_57", "NULL_IC_LOW_HR", "NULL_IC_HIGH_HR",
            "HIGH_IC_NULL_HR", "LOW_IC_NULL_HR", "BOTH_NULL", "UNRATED",
        ]

        # keep_unrated=False: any missing metric or missing row is excluded; exact 0.57 passes
        kept_strict, meta_strict = filter_tickers_by_reliability(
            self.db, cands, config_id="m_h6", horizon="2d",
            min_ticker_ic=0.05, min_ticker_hit_rate=0.57, keep_unrated=False,
        )
        self.assertEqual(kept_strict, ["EXACT_57"])
        self.assertEqual(meta_strict["matched_config_id"], "m_h6")
        self.assertEqual(meta_strict["horizon"], "2d")

        # keep_unrated=True: missing IC does NOT bypass min_ticker_hit_rate (NULL_IC_LOW_HR excluded),
        # and missing HR does NOT bypass min_ticker_ic (LOW_IC_NULL_HR excluded).
        kept_unrated, _ = filter_tickers_by_reliability(
            self.db, cands, config_id="m_h6", horizon="2d",
            min_ticker_ic=0.05, min_ticker_hit_rate=0.57, keep_unrated=True,
        )
        self.assertEqual(
            kept_unrated,
            ["EXACT_57", "NULL_IC_HIGH_HR", "HIGH_IC_NULL_HR", "BOTH_NULL", "UNRATED"],
        )

    def test_h4_screening_forwards_reliability_filters_to_multipass(self) -> None:
        """H4: ScreeningService.run_market_screening forwards reliability filter args to MultiPassScreener."""
        from unittest.mock import patch
        from stock_app.screening import ScreeningService

        svc = ScreeningService(registry=MagicMock(), market_data=MagicMock(), inference_engine=MagicMock())
        captured: dict = {}

        def _fake_mps_run_screen(self_mps, **kwargs):
            captured.update(kwargs)
            return {"id": 1, "results": {}}

        with patch("stock_app.multi_pass_screener.MultiPassScreener.run_screen", new=_fake_mps_run_screen):
            svc.run_market_screening(
                db=self.db,
                universe="sp500",
                num_passes=3,
                ranking_mode="cone_sharpe",
                target_horizon=5,
                min_ticker_ic=0.07,
                min_ticker_hit_rate=0.56,
                keep_unrated_reliability=True,
            )

        self.assertAlmostEqual(captured["min_ticker_ic"], 0.07)
        self.assertAlmostEqual(captured["min_ticker_hit_rate"], 0.56)
        self.assertTrue(captured["keep_unrated_reliability"])
        self.assertEqual(captured["target_horizon"], 5)

    def test_h5_active_model_strictness_horizon_and_pure_1h_rejection(self) -> None:
        """H5: Require active-model match, honor target horizon, and reject pure 1h reliability pre-filtering."""
        import pandas as pd
        from unittest.mock import patch
        from stock_app.multi_pass_screener import MultiPassScreener
        from stock_app.screening import ScreeningService
        from stock_app.ticker_diagnostics import filter_tickers_by_reliability

        # Persist diagnostics ONLY for m_other (2d) and m_horiz (different 2d vs 5d stats)
        self.db.save_model_evaluation(
            config_id="m_other", kind="single",
            window_start="2026-09-01", window_end="2026-12-01",
            trading_days=60, queries_per_date=256, top_k=5, is_strictly_oos=True,
            metrics={"ic": 0.1}, equity_curves={},
            ticker_rows=[
                {"horizon": "2d", "ticker": "AAPL", "n_obs": 60, "ts_ic_spearman": 0.30, "dir_hit_rate": 0.65},
            ],
        )
        self.db.save_model_evaluation(
            config_id="m_horiz", kind="single",
            window_start="2026-09-01", window_end="2026-12-01",
            trading_days=60, queries_per_date=256, top_k=5, is_strictly_oos=True,
            metrics={"ic": 0.1}, equity_curves={},
            ticker_rows=[
                {"horizon": "2d", "ticker": "HORIZ_5D_ONLY", "n_obs": 60, "ts_ic_spearman": -0.25, "dir_hit_rate": 0.40},
                {"horizon": "5d", "ticker": "HORIZ_5D_ONLY", "n_obs": 60, "ts_ic_spearman": 0.35, "dir_hit_rate": 0.68},
            ],
        )

        # 1. Untested model must NOT silently fall back to m_other when keep_unrated=False
        with self.assertRaises(ValueError) as ctx:
            filter_tickers_by_reliability(
                self.db, ["AAPL"], config_id="m_untested", min_ticker_ic=0.05, keep_unrated=False,
            )
        self.assertIn("m_untested", str(ctx.exception))

        # With keep_unrated=True on untested model, matched_config_id stays None (never m_other)
        kept_u, meta_u = filter_tickers_by_reliability(
            self.db, ["AAPL"], config_id="m_untested", min_ticker_ic=0.05, keep_unrated=True,
        )
        self.assertEqual(kept_u, ["AAPL"])
        self.assertIsNone(meta_u["matched_config_id"])

        # 2. Stub DB accepting allow_model_fallback receives allow_model_fallback=False
        called_kwargs: dict = {}

        class _StubFallbackDb:
            def get_tickers_reliability_batch(self, tickers, config_id=None, horizon=None, allow_model_fallback=True):
                called_kwargs.update(
                    config_id=config_id, horizon=horizon, allow_model_fallback=allow_model_fallback
                )
                return {
                    "AAPL": {
                        "ticker": "AAPL", "config_id": config_id, "is_active_model_match": True,
                        "horizon": horizon or "2d", "ts_ic_spearman": 0.20, "dir_hit_rate": 0.60,
                    }
                }

        kept_s, meta_s = filter_tickers_by_reliability(
            _StubFallbackDb(), ["AAPL"], config_id="m_exact", horizon="5d", min_ticker_ic=0.05
        )
        self.assertEqual(kept_s, ["AAPL"])
        self.assertFalse(called_kwargs["allow_model_fallback"])
        self.assertEqual(meta_s["matched_config_id"], "m_exact")
        self.assertEqual(meta_s["horizon"], "5d")

        # 3. Defense-in-depth rejects rows with is_active_model_match=False even on legacy DB stub
        class _LegacyDbStub:
            def get_tickers_reliability_batch(self, tickers, config_id=None, horizon=None):
                return {
                    "AAPL": {
                        "ticker": "AAPL", "config_id": "m_other", "is_active_model_match": False,
                        "horizon": "2d", "ts_ic_spearman": 0.40, "dir_hit_rate": 0.70,
                    }
                }

        with self.assertRaises(ValueError):
            filter_tickers_by_reliability(
                _LegacyDbStub(), ["AAPL"], config_id="m_untested", min_ticker_ic=0.05, keep_unrated=False
            )

        # 4. Target horizon selection: HORIZ_5D_ONLY passes on 5d, excluded on 2d
        kept_5d, meta_5d = filter_tickers_by_reliability(
            self.db, ["HORIZ_5D_ONLY"], config_id="m_horiz", horizon="5d", min_ticker_ic=0.10,
        )
        self.assertEqual(kept_5d, ["HORIZ_5D_ONLY"])
        self.assertEqual(meta_5d["matched_config_id"], "m_horiz")
        self.assertEqual(meta_5d["horizon"], "5d")
        with self.assertRaises(ValueError):
            filter_tickers_by_reliability(
                self.db, ["HORIZ_5D_ONLY"], config_id="m_horiz", horizon="2d", min_ticker_ic=0.10,
            )

        # 5. Pure 1h screen raises clear ValueError in BOTH ScreeningService and MultiPassScreener
        import torch

        class _HourlyScreener:
            device = torch.device("cpu")
            model = torch.nn.Linear(2, 2)
            hp = {"resolution": "1h", "interval": "1h", "horizon_unit": "h", "milestones": [1, 2]}
            quantiles = [0.1, 0.5, 0.9]
            lookback = 60
            is_dual = False

            def resolve_tickers(self, u):
                return ["AAPL"]

        class _HourlyEngine:
            device = torch.device("cpu")
            inference_lock = threading.RLock()

            def resolve_screener_and_run_id(self, model_run=None, active_run_id="default"):
                return _HourlyScreener(), Path("/tmp/hourly.pt"), "m_hourly"

        svc_1h = ScreeningService(registry=MagicMock(), market_data=MagicMock(), inference_engine=_HourlyEngine())
        with self.assertRaises(ValueError) as ctx_s1h:
            svc_1h.run_market_screening(
                db=self.db, universe="sp500", interval="auto", min_ticker_ic=0.05,
            )
        self.assertIn("1h", str(ctx_s1h.exception).lower())

        mps_1h = MultiPassScreener(registry=MagicMock(), market_data=MagicMock(), inference_engine=_HourlyEngine())
        with self.assertRaises(ValueError) as ctx_m1h:
            mps_1h.run_screen(
                db=self.db, universes="sp500", interval="auto", min_ticker_hit_rate=0.55,
            )
        self.assertIn("1h", str(ctx_m1h.exception).lower())

        # 6. MultiPassScreener passes normalized used_run_id (not 'active') and target_horizon '5d'
        class _Daily5dScreener:
            device = torch.device("cpu")
            model = torch.nn.Linear(2, 2)
            hp = {"milestones": [1, 2, 5]}
            quantiles = [0.1, 0.5, 0.9]
            lookback = 5
            is_dual = False

            def screen(self, tickers, interval="1d", batch_size=128, min_price=0.0):
                return pd.DataFrame([
                    {
                        "ticker": t, "name": t, "sector": "Tech", "universe": "sp500",
                        "is_index": False, "last_date": "2026-12-01", "last_close": 100.0,
                        "ret_1d_10": -0.01, "ret_1d_50": 0.01, "ret_1d_90": 0.03,
                        "ret_2d_10": -0.02, "ret_2d_50": 0.02, "ret_2d_90": 0.05,
                        "ret_5d_10": -0.03, "ret_5d_50": 0.05, "ret_5d_90": 0.09,
                    }
                    for t in tickers
                ])

        class _Daily5dEngine:
            device = torch.device("cpu")
            inference_lock = threading.RLock()

            def resolve_screener_and_run_id(self, model_run=None, active_run_id="default"):
                return _Daily5dScreener(), Path("/tmp/m_horiz.pt"), "m_horiz"

        fake_md = MagicMock()
        fake_md.data_dir = self.root
        fake_md.resolve_universe_selection.return_value = ["HORIZ_5D_ONLY"]
        df_ohlcv = pd.DataFrame(
            {
                "Close": [100.0 + i for i in range(30)],
                "Volume": [1_000_000.0] * 30,
            },
            index=pd.date_range("2026-10-01", periods=30, freq="B"),
        )
        fake_md.loader.load.return_value = df_ohlcv
        fake_md.loader.list_stored_tickers.return_value = []

        mps_5d = MultiPassScreener(registry=MagicMock(), market_data=fake_md, inference_engine=_Daily5dEngine())
        with patch("stock_app.multi_pass_screener.get_fx_to_usd_rates", return_value={"USD": 1.0}):
            saved_5d = mps_5d.run_screen(
                db=self.db,
                universes="sp500",
                target_horizon=5,
                model_run="active",
                active_run_id="m_horiz",
                min_ticker_ic=0.10,
                keep_unrated_reliability=False,
            )
        rf_meta = saved_5d["results"]["reliability_filter"]
        self.assertEqual(rf_meta["matched_config_id"], "m_horiz")
        self.assertEqual(rf_meta["horizon"], "5d")
        self.assertEqual(rf_meta["after_count"], 1)

    def test_m6_single_pass_preserves_macro_anchors_candidates_and_indexes_only(self) -> None:
        """M6: Single-pass screening preserves macro context anchors, pre-filter total_candidates, and indexes-only universes."""
        import pandas as pd
        from unittest.mock import patch
        from stock_app.screening import ScreeningService
        from stock_app.ticker_diagnostics import filter_tickers_by_reliability

        # 1. Empty equity list (indexes-only) must NOT raise ValueError even on untested model
        kept_empty, meta_empty = filter_tickers_by_reliability(
            self.db, [], config_id="no_such_model", min_ticker_ic=0.10, keep_unrated=False,
        )
        self.assertEqual(kept_empty, [])
        self.assertTrue(meta_empty["active"])
        self.assertEqual(meta_empty["before_count"], 0)
        self.assertEqual(meta_empty["after_count"], 0)

        # 2. Single-pass ScreeningService preserves EURUSD=X, GC=F, BZ=F, TLT, SPY, ^GSPC and records pre-filter total_candidates
        self.db.save_model_evaluation(
            config_id="m_m6", kind="single",
            window_start="2026-09-01", window_end="2026-12-01",
            trading_days=60, queries_per_date=256, top_k=5, is_strictly_oos=True,
            metrics={"ic": 0.08}, equity_curves={},
            ticker_rows=[
                {"horizon": "2d", "ticker": "GOOD_EQ", "n_obs": 60, "ts_ic_spearman": 0.25, "dir_hit_rate": 0.62},
                {"horizon": "2d", "ticker": "BAD_EQ", "n_obs": 60, "ts_ic_spearman": -0.15, "dir_hit_rate": 0.42},
            ],
        )

        import torch

        class _SingleScreener:
            def __init__(self, universe_tickers):
                self.device = torch.device("cpu")
                self.model = torch.nn.Linear(2, 2)
                self.hp = {"milestones": [1, 2]}
                self.quantiles = [0.1, 0.5, 0.9]
                self.lookback = 60
                self.is_dual = False
                self._universe_tickers = list(universe_tickers)
                self.received_tickers = []

            def resolve_tickers(self, u):
                return list(self._universe_tickers)

            def screen(self, tickers, interval="1d", batch_size=128, min_price=0.0):
                self.received_tickers = list(tickers)
                return pd.DataFrame([
                    {
                        "ticker": t, "name": t, "sector": "Index" if t.startswith("^") else "Tech",
                        "universe": "indexes" if t.startswith("^") else "sp500",
                        "is_index": t.startswith("^"),
                        "last_date": "2026-12-01", "last_close": 100.0,
                        "ret_1d_10": -0.01, "ret_1d_50": 0.01, "ret_1d_90": 0.03,
                        "ret_2d_10": -0.02, "ret_2d_50": 0.02, "ret_2d_90": 0.05,
                    }
                    for t in tickers
                ])

        class _SingleEngine:
            def __init__(self, scr):
                self.device = torch.device("cpu")
                self.inference_lock = threading.RLock()
                self._scr = scr

            def resolve_screener_and_run_id(self, model_run=None, active_run_id="default"):
                return self._scr, Path("/tmp/m_m6.pt"), "m_m6"

        all_syms = ["GOOD_EQ", "BAD_EQ", "EURUSD=X", "GC=F", "BZ=F", "TLT", "SPY", "^GSPC"]
        scr = _SingleScreener(all_syms)
        md = MagicMock(data_dir=self.root)
        svc = ScreeningService(registry=MagicMock(), market_data=md, inference_engine=_SingleEngine(scr))

        with patch("stock_app.screening.get_fx_to_usd_rates", return_value={"USD": 1.0}):
            saved = svc.run_market_screening(
                db=self.db,
                universe="all",
                model_run="active",
                active_run_id="m_m6",
                min_ticker_ic=0.05,
                keep_unrated_reliability=False,
            )

        self.assertIn("GOOD_EQ", scr.received_tickers)
        self.assertNotIn("BAD_EQ", scr.received_tickers)
        for anchor in ("EURUSD=X", "GC=F", "BZ=F", "TLT", "SPY", "^GSPC"):
            self.assertIn(anchor, scr.received_tickers, f"Macro/index anchor {anchor} was stripped!")
        # Pre-filter total_candidates must reflect all 8 resolved tickers, not post-filter 7
        self.assertEqual(saved["total_candidates"], len(all_syms))
        self.assertEqual(saved["results"]["reliability_filter"]["matched_config_id"], "m_m6")
        self.assertEqual(saved["results"]["reliability_filter"]["horizon"], "2d")

        # 3. Indexes-only universe succeeds without crashing when reliability filter is active
        idx_scr = _SingleScreener(["^GSPC", "^N225"])
        svc_idx = ScreeningService(registry=MagicMock(), market_data=md, inference_engine=_SingleEngine(idx_scr))
        with patch("stock_app.screening.get_fx_to_usd_rates", return_value={"USD": 1.0}):
            saved_idx = svc_idx.run_market_screening(
                db=self.db,
                universe="indexes",
                model_run="active",
                active_run_id="m_m6",
                min_ticker_ic=0.10,
                keep_unrated_reliability=False,
            )
        self.assertEqual(saved_idx["total_candidates"], 2)
        self.assertEqual(set(idx_scr.received_tickers), {"^GSPC", "^N225"})

    def test_h2_single_pass_excludes_macro_context_from_stocks_df(self) -> None:
        """High #2: Macro/context-only tickers stay in model context but do NOT leak into stocks_df."""
        import pandas as pd
        import torch
        from unittest.mock import patch
        from stock_app.screening import ScreeningService

        self.db.save_model_evaluation(
            config_id="m_h2_ctx", kind="single",
            window_start="2026-09-01", window_end="2026-12-01",
            trading_days=60, queries_per_date=256, top_k=5, is_strictly_oos=True,
            metrics={"ic": 0.08}, equity_curves={},
            ticker_rows=[
                {"horizon": "2d", "ticker": "GOOD_EQ", "n_obs": 60, "ts_ic_spearman": 0.25, "dir_hit_rate": 0.62},
                {"horizon": "2d", "ticker": "BAD_EQ", "n_obs": 60, "ts_ic_spearman": -0.20, "dir_hit_rate": 0.40},
            ],
        )

        class _CtxScreener:
            def __init__(self, universe_tickers):
                self.device = torch.device("cpu")
                self.model = torch.nn.Linear(2, 2)
                self.hp = {"milestones": [1, 2]}
                self.quantiles = [0.1, 0.5, 0.9]
                self.lookback = 60
                self.is_dual = False
                self._universe_tickers = list(universe_tickers)
                self.received_tickers = []

            def resolve_tickers(self, u):
                return list(self._universe_tickers)

            def screen(self, tickers, interval="1d", batch_size=128, min_price=0.0):
                self.received_tickers = list(tickers)
                return pd.DataFrame([
                    {
                        "ticker": t, "name": t,
                        "sector": "Index" if t.startswith("^") else "Tech",
                        "universe": "indexes" if t.startswith("^") else "sp500",
                        "is_index": t.startswith("^"),
                        "last_date": "2026-12-01", "last_close": 100.0,
                        "ret_1d_10": -0.01, "ret_1d_50": 0.01, "ret_1d_90": 0.03,
                        "ret_2d_10": -0.02, "ret_2d_50": 0.09 if t != "GOOD_EQ" else 0.02, "ret_2d_90": 0.12,
                        "volatility_spread": 0.10,
                    }
                    for t in tickers
                ])

        class _CtxEngine:
            def __init__(self, scr):
                self.device = torch.device("cpu")
                self.inference_lock = threading.RLock()
                self._scr = scr

            def resolve_screener_and_run_id(self, model_run=None, active_run_id="default"):
                return self._scr, Path("/tmp/m_h2_ctx.pt"), "m_h2_ctx"

        all_syms = ["GOOD_EQ", "BAD_EQ", "EURUSD=X", "GC=F", "BZ=F", "TLT", "SPY", "^GSPC"]
        scr = _CtxScreener(all_syms)
        md = MagicMock(data_dir=self.root)
        svc = ScreeningService(registry=MagicMock(), market_data=md, inference_engine=_CtxEngine(scr))

        with patch("stock_app.screening.get_fx_to_usd_rates", return_value={"USD": 1.0}):
            saved = svc.run_market_screening(
                db=self.db,
                universe="all",
                model_run="active",
                active_run_id="m_h2_ctx",
                min_ticker_ic=0.05,
                keep_unrated_reliability=False,
                save_all_screened=True,
            )

        # Context tickers were passed to screener.screen() for market context
        for anchor in ("EURUSD=X", "GC=F", "BZ=F", "TLT", "SPY", "^GSPC"):
            self.assertIn(anchor, scr.received_tickers)

        # None of the macro/context tickers may leak into equity lists
        res = saved["results"]
        for key in ("top_bullish", "top_bearish", "top_volatility"):
            syms = [r["ticker"] for r in res[key]]
            self.assertEqual(syms, ["GOOD_EQ"], f"Context ticker leaked into {key}: {syms}")
        self.assertEqual([r["ticker"] for r in res["indexes"]], ["^GSPC"])

    def test_h3_resolve_ensemble_models_single_config_and_adhoc_active(self) -> None:
        """High #3: _resolve_ensemble_models respects kind='single' and normalizes ad-hoc 'active' run_id."""
        from stock_app.multi_pass_screener import MultiPassScreener

        mps = MultiPassScreener(registry=MagicMock(), market_data=MagicMock(), inference_engine=MagicMock())

        class _ConfigDbStub:
            def __init__(self, cfgs):
                self._cfgs = cfgs

            def get_model_config(self, config_id):
                return self._cfgs.get(config_id)

        db_stub = _ConfigDbStub({
            "saved_single": {"config_id": "saved_single", "kind": "single", "members": []},
            "saved_ens": {
                "config_id": "saved_ens",
                "kind": "ensemble",
                "members": [{"run_id": "m1", "weight": 0.5}, {"run_id": "m2", "weight": 0.5}],
            },
        })

        # 1. Saved kind="single" config must NOT be misclassified as an ensemble
        is_ens, members, run_id = mps._resolve_ensemble_models(
            db=db_stub, model_run="saved_single", active_run_id="default"
        )
        self.assertFalse(is_ens)
        self.assertEqual(members, [])
        self.assertEqual(run_id, "saved_single")

        # 2. Saved kind="ensemble" config without "ens" prefix resolves as ensemble
        is_ens, members, run_id = mps._resolve_ensemble_models(
            db=db_stub, model_run="saved_ens", active_run_id="default"
        )
        self.assertTrue(is_ens)
        self.assertEqual(len(members), 2)
        self.assertEqual(run_id, "saved_ens")

        # 3. Ad-hoc ensemble_members with model_run="active" / "default" / "root" / None -> "ad_hoc_ensemble"
        adhoc = [{"run_id": "m1", "weight": 1.0}]
        for sentinel in ("active", "default", "root", "", None):
            is_ens, members, run_id = mps._resolve_ensemble_models(
                db=db_stub, model_run=sentinel, ensemble_members=adhoc, active_run_id="saved_single"
            )
            self.assertTrue(is_ens)
            self.assertEqual(members, adhoc)
            self.assertEqual(run_id, "ad_hoc_ensemble")

        # 4. Explicit custom run_id with ensemble_members is preserved
        is_ens, members, run_id = mps._resolve_ensemble_models(
            db=db_stub, model_run="custom_ens_run", ensemble_members=adhoc, active_run_id="saved_single"
        )
        self.assertTrue(is_ens)
        self.assertEqual(run_id, "custom_ens_run")

    def test_m7_legacy_1_2_term_alignment_in_multipass_screener(self) -> None:
        """Medium #7: Legacy [1, 2] models (day1_ret_50/cum2d_ret_50) compute term_aligned properly."""
        import pandas as pd
        import torch
        from unittest.mock import patch
        from stock_app.multi_pass_screener import MultiPassScreener

        class _LegacyScreener:
            device = torch.device("cpu")
            model = torch.nn.Linear(2, 2)
            hp = {"milestones": [1, 2]}
            quantiles = [0.1, 0.5, 0.9]
            lookback = 5
            is_dual = False

            def screen(self, tickers, interval="1d", batch_size=128, min_price=0.0):
                rows_map = {
                    "BULL_EQ": (0.01, 0.03, 0.00, 0.06, False),
                    "BEAR_EQ": (-0.01, -0.03, -0.06, 0.00, False),
                    "MIX_EQ": (0.02, -0.01, -0.04, 0.02, False),
                    "^GSPC": (0.005, 0.015, -0.01, 0.04, True),
                }
                out = []
                for t in tickers:
                    d1, c2, c2_10, c2_90, is_idx = rows_map[t]
                    out.append({
                        "ticker": t, "name": t,
                        "sector": "Index" if is_idx else "Tech",
                        "universe": "indexes" if is_idx else "sp500",
                        "is_index": is_idx,
                        "last_date": "2026-12-01", "last_close": 100.0,
                        "day1_ret_50": d1,
                        "cum2d_ret_10": c2_10, "cum2d_ret_50": c2, "cum2d_ret_90": c2_90,
                    })
                return pd.DataFrame(out)

        class _LegacyEngine:
            device = torch.device("cpu")
            inference_lock = threading.RLock()

            def resolve_screener_and_run_id(self, model_run=None, active_run_id="default"):
                return _LegacyScreener(), Path("/tmp/legacy.pt"), "m_legacy"

        fake_md = MagicMock(data_dir=self.root)
        fake_md.resolve_universe_selection.return_value = ["BULL_EQ", "BEAR_EQ", "MIX_EQ", "^GSPC"]
        fake_md.loader.load.return_value = pd.DataFrame(
            {"Close": [100.0 + i for i in range(30)], "Volume": [1_000_000.0] * 30},
            index=pd.date_range("2026-10-01", periods=30, freq="B"),
        )
        fake_md.loader.list_stored_tickers.return_value = []

        mps = MultiPassScreener(registry=MagicMock(), market_data=fake_md, inference_engine=_LegacyEngine())
        with patch("stock_app.multi_pass_screener.get_fx_to_usd_rates", return_value={"USD": 1.0}):
            saved = mps.run_screen(
                db=self.db,
                universes="sp500",
                cohort_fraction=1.0,
                require_term_alignment=True,
                model_run="m_legacy",
                active_run_id="m_legacy",
            )

        res = saved["results"]
        self.assertEqual([r["ticker"] for r in res["top_bullish"]], ["BULL_EQ"])
        self.assertEqual(res["top_bullish"][0]["term_aligned"], "bull_aligned")
        self.assertEqual([r["ticker"] for r in res["top_bearish"]], ["BEAR_EQ"])
        self.assertEqual(res["top_bearish"][0]["term_aligned"], "bear_aligned")
        self.assertEqual(res["indexes"][0]["ticker"], "^GSPC")
        self.assertEqual(res["indexes"][0]["term_aligned"], "bull_aligned")

    def test_l10_non_finite_floats_and_bool_preservation(self) -> None:
        """Low #10: clean_records preserves bools and sanitizes ±inf; ensemble blend ignores ±inf."""
        import math
        import pandas as pd
        import torch
        from unittest.mock import patch
        from stock_app.multi_pass_screener import MultiPassScreener
        from stock_app.screening import ScreeningService

        # 1. Single-pass clean_records preserves bool (not coerced to int) and sanitizes ±inf -> 0.0
        class _InfSingleScreener:
            device = torch.device("cpu")
            model = torch.nn.Linear(2, 2)
            hp = {"milestones": [1, 2]}
            quantiles = [0.1, 0.5, 0.9]
            lookback = 60
            is_dual = False

            def resolve_tickers(self, u):
                return ["AAPL"]

            def screen(self, tickers, interval="1d", batch_size=128, min_price=0.0):
                return pd.DataFrame([{
                    "ticker": "AAPL", "name": "Apple", "sector": "Tech", "universe": "sp500",
                    "is_index": False, "last_date": "2026-12-01", "last_close": 150.0,
                    "ret_1d_10": float("-inf"), "ret_1d_50": 0.01, "ret_1d_90": float("inf"),
                    "ret_2d_10": -0.02, "ret_2d_50": 0.03, "ret_2d_90": 0.05,
                    "volatility_spread": float("inf"),
                }])

        class _InfSingleEngine:
            device = torch.device("cpu")
            inference_lock = threading.RLock()

            def resolve_screener_and_run_id(self, model_run=None, active_run_id="default"):
                return _InfSingleScreener(), Path("/tmp/inf.pt"), "m_inf"

        svc = ScreeningService(
            registry=MagicMock(), market_data=MagicMock(data_dir=self.root), inference_engine=_InfSingleEngine()
        )
        with patch("stock_app.screening.get_fx_to_usd_rates", return_value={"USD": 1.0}):
            saved_single = svc.run_market_screening(
                db=self.db, universe="sp500", model_run="m_inf", active_run_id="m_inf"
            )
        row_s = saved_single["results"]["top_bullish"][0]
        self.assertIs(type(row_s["is_index"]), bool)
        self.assertFalse(row_s["is_index"])
        self.assertEqual(row_s["ret_1d_10"], 0.0)
        self.assertEqual(row_s["ret_1d_90"], 0.0)
        self.assertEqual(row_s["volatility_spread"], 0.0)

        # 2. Ensemble blend excludes ±inf members via isfinite() and clean_records sanitizes ±inf
        class _EnsMemberScreener:
            def __init__(self, r2_50, extra_inf=False):
                self.device = torch.device("cpu")
                self.model = torch.nn.Linear(2, 2)
                self.hp = {"milestones": [1, 2]}
                self.quantiles = [0.1, 0.5, 0.9]
                self.lookback = 5
                self.is_dual = False
                self._r2_50 = r2_50
                self._extra_inf = extra_inf

            def screen(self, tickers, interval="1d", batch_size=128, min_price=0.0):
                return pd.DataFrame([{
                    "ticker": t, "name": t, "sector": "Tech", "universe": "sp500",
                    "is_index": False, "last_date": "2026-12-01", "last_close": 100.0,
                    "ret_1d_10": -0.01, "ret_1d_50": 0.01, "ret_1d_90": 0.03,
                    "ret_2d_10": -0.02, "ret_2d_50": self._r2_50, "ret_2d_90": 0.08,
                    "custom_metric": float("inf") if self._extra_inf else 1.5,
                } for t in tickers])

        m_inf_scr = _EnsMemberScreener(float("inf"), extra_inf=True)
        m_ok_scr = _EnsMemberScreener(0.04, extra_inf=False)

        class _EnsInfEngine:
            device = torch.device("cpu")
            inference_lock = threading.RLock()

            def resolve_screener_and_run_id(self, model_run=None, active_run_id="default"):
                if model_run == "m_inf":
                    return m_inf_scr, Path("/tmp/m_inf.pt"), "m_inf"
                return m_ok_scr, Path("/tmp/m_ok.pt"), "m_ok"

        fake_md = MagicMock(data_dir=self.root)
        fake_md.resolve_universe_selection.return_value = ["AAPL"]
        fake_md.loader.load.return_value = pd.DataFrame(
            {"Close": [100.0 + i for i in range(30)], "Volume": [1_000_000.0] * 30},
            index=pd.date_range("2026-10-01", periods=30, freq="B"),
        )
        fake_md.loader.list_stored_tickers.return_value = []

        mps = MultiPassScreener(registry=MagicMock(), market_data=fake_md, inference_engine=_EnsInfEngine())
        with patch("stock_app.multi_pass_screener.get_fx_to_usd_rates", return_value={"USD": 1.0}):
            saved_ens = mps.run_screen(
                db=self.db,
                universes="sp500",
                model_run="active",
                active_run_id="m_ok",
                ensemble_members=[
                    {"run_id": "m_inf", "weight": 0.5},
                    {"run_id": "m_ok", "weight": 0.5},
                ],
            )
        row_e = saved_ens["results"]["top_bullish"][0]
        self.assertAlmostEqual(row_e["ret_2d_50"], 0.04, places=5)
        self.assertTrue(math.isfinite(row_e["ret_50"]))
        self.assertIsNone(row_e["custom_metric"])
        # Entire single-pass and multi-pass payloads must serialize cleanly with strict RFC JSON (no NaN/Inf)
        json.dumps(saved_single, allow_nan=False)
        json.dumps(saved_ens, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
