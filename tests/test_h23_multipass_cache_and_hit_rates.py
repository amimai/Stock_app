"""Unit tests for High Bug H23 — Multi-Pass Cache Key top_k & Pre-Ranking Context Filtering."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
from typing import Any, Dict, List, Tuple
import unittest

import numpy as np

from stock_app.backtester import RollingBacktester


def _make_bt(cache_dir: Path) -> RollingBacktester:
    return RollingBacktester(
        registry=None,
        market_data=None,
        inference_engine=None,
        eval_cache_dir=cache_dir,
    )


class TestH23MultipassCacheAndHitRates(unittest.TestCase):
    """Tests for H23 in stock_app/backtester.py."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.bt = _make_bt(self.tmp / "eval_cache")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_cache_path_includes_top_k_for_multipass_only(self) -> None:
        p_mp_k5 = self.bt._get_cache_path(
            run_id="run_a",
            ckpt_mtime=1700000000.0,
            window_start="2026-01-01",
            window_end="2026-03-01",
            queries_per_date=256,
            full_universe=True,
            num_passes=6,
            cohort_fraction=0.5,
            is_dual=False,
            top_k=5,
        )
        p_mp_k10 = self.bt._get_cache_path(
            run_id="run_a",
            ckpt_mtime=1700000000.0,
            window_start="2026-01-01",
            window_end="2026-03-01",
            queries_per_date=256,
            full_universe=True,
            num_passes=6,
            cohort_fraction=0.5,
            is_dual=False,
            top_k=10,
        )
        self.assertNotEqual(p_mp_k5, p_mp_k10)
        self.assertIn("_mpv2_p6_c50", p_mp_k5.name)
        self.assertTrue(p_mp_k5.name.endswith("_mpv2_p6_c50_k5.npz"))
        self.assertTrue(p_mp_k10.name.endswith("_mpv2_p6_c50_k10.npz"))

        # Single-pass (100% and sub-cohort) must NOT vary by top_k
        p_sp_full_k5 = self.bt._get_cache_path(
            run_id="run_a",
            ckpt_mtime=1700000000.0,
            window_start="2026-01-01",
            window_end="2026-03-01",
            queries_per_date=256,
            full_universe=True,
            num_passes=1,
            cohort_fraction=1.0,
            top_k=5,
        )
        p_sp_full_k10 = self.bt._get_cache_path(
            run_id="run_a",
            ckpt_mtime=1700000000.0,
            window_start="2026-01-01",
            window_end="2026-03-01",
            queries_per_date=256,
            full_universe=True,
            num_passes=1,
            cohort_fraction=1.0,
            top_k=10,
        )
        self.assertEqual(p_sp_full_k5, p_sp_full_k10)

        p_sp_sub_k5 = self.bt._get_cache_path(
            run_id="run_a",
            ckpt_mtime=1700000000.0,
            window_start="2026-01-01",
            window_end="2026-03-01",
            queries_per_date=256,
            full_universe=True,
            num_passes=1,
            cohort_fraction=0.5,
            top_k=5,
        )
        p_sp_sub_k10 = self.bt._get_cache_path(
            run_id="run_a",
            ckpt_mtime=1700000000.0,
            window_start="2026-01-01",
            window_end="2026-03-01",
            queries_per_date=256,
            full_universe=True,
            num_passes=1,
            cohort_fraction=0.5,
            top_k=10,
        )
        self.assertEqual(p_sp_sub_k5, p_sp_sub_k10)

    def test_load_or_compute_cache_isolates_hit_rates_across_top_k(self) -> None:
        tickers = [f"EQ{i:02d}" for i in range(10)]
        dates_list = ["2026-02-01", "2026-02-02"]
        milestones = [1]
        quantiles = [0.1, 0.5, 0.9]

        def _stub_raw_pass(**kwargs: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            rows_p = []
            rows_t = []
            rows_d = []
            rows_k = []
            for ds in dates_list:
                for idx, sym in enumerate(tickers):
                    med = 0.01 * (10 - idx)  # EQ00 highest (+0.10) .. EQ09 lowest (+0.01)
                    rows_p.append([[med - 0.01, med, med + 0.01]])
                    rows_t.append([0.005])
                    rows_d.append(ds)
                    rows_k.append(sym)
            return (
                np.asarray(rows_p, dtype=np.float32),
                np.asarray(rows_t, dtype=np.float32),
                np.asarray(rows_d, dtype=object),
                np.asarray(rows_k, dtype=object),
            )

        self.bt.get_or_build_shared_universe_store = lambda **kw: object()  # type: ignore[method-assign]
        self.bt._run_raw_pass_with_oom_recovery = _stub_raw_pass  # type: ignore[method-assign]

        common_kwargs: Dict[str, Any] = dict(
            screener=None,
            resolved_id="run_mp",
            ckpt_mtime=1700000100.0,
            is_dual=False,
            eval_dates=dates_list,
            window_start=dates_list[0],
            window_end=dates_list[-1],
            milestones=milestones,
            quantiles=quantiles,
            queries_per_date=10,
            full_universe=False,
            num_passes=3,
            cohort_fraction=0.5,
            force_recompute=False,
        )

        # First call: top_k=2 -> cache miss, 2 positive hit-rate tickers per date
        _, _, d2, _, hr2, _, _, _, _, from_cache_1 = self.bt._load_or_compute_cached_pass_arrays(
            top_k=2, **common_kwargs
        )
        self.assertFalse(from_cache_1)
        for ds in dates_list:
            mask = np.array([str(x) == ds for x in d2])
            self.assertEqual(int(np.sum(hr2[mask, 0] > 0.0)), 2)

        # Second call: top_k=2 -> cache hit, identical hit_rates
        _, _, _, _, hr2_cached, _, _, _, _, from_cache_2 = self.bt._load_or_compute_cached_pass_arrays(
            top_k=2, **common_kwargs
        )
        self.assertTrue(from_cache_2)
        np.testing.assert_allclose(hr2_cached, hr2)

        # Third call: top_k=5 -> cache miss (NOT stale Top-2 reuse!), 5 positive hit-rate tickers per date
        _, _, d5, _, hr5, _, _, _, _, from_cache_3 = self.bt._load_or_compute_cached_pass_arrays(
            top_k=5, **common_kwargs
        )
        self.assertFalse(from_cache_3)
        for ds in dates_list:
            mask = np.array([str(x) == ds for x in d5])
            self.assertEqual(int(np.sum(hr5[mask, 0] > 0.0)), 5)

    def test_multipass_hit_rates_exclude_context_and_index_symbols(self) -> None:
        dates_list = ["2026-03-01", "2026-03-02"]
        milestones = [1]
        quantiles = [0.1, 0.5, 0.9]

        # ^VIX has extreme positive median (+0.50) and ^GSPC has extreme negative (-0.50).
        # Tradable equities have smaller magnitudes.
        entries = [
            ("^VIX", 0.50),
            ("^GSPC", -0.50),
            ("AAPL", 0.05),
            ("MSFT", 0.04),
            ("NVDA", 0.01),
            ("META", -0.05),
            ("AMZN", -0.04),
            ("GOOG", -0.01),
        ]

        def _stub_raw_pass(**kwargs: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            rows_p, rows_t, rows_d, rows_k = [], [], [], []
            for ds in dates_list:
                for sym, med in entries:
                    rows_p.append([[med - 0.01, med, med + 0.01]])
                    rows_t.append([0.0])
                    rows_d.append(ds)
                    rows_k.append(sym)
            return (
                np.asarray(rows_p, dtype=np.float32),
                np.asarray(rows_t, dtype=np.float32),
                np.asarray(rows_d, dtype=object),
                np.asarray(rows_k, dtype=object),
            )

        self.bt.get_or_build_shared_universe_store = lambda **kw: object()  # type: ignore[method-assign]
        self.bt._run_raw_pass_with_oom_recovery = _stub_raw_pass  # type: ignore[method-assign]

        _, _, out_dates, out_tickers, out_hr, _, out_shr = self.bt._compute_single_or_multipass_predictions(
            screener=None,
            is_dual=False,
            eval_dates=dates_list,
            milestones=milestones,
            quantiles=quantiles,
            queries_per_date=8,
            full_universe=False,
            num_passes=3,
            cohort_fraction=0.5,
            top_k=2,
        )

        # Non-tradable indices must not appear in output
        out_sym_set = {str(s) for s in out_tickers}
        self.assertNotIn("^VIX", out_sym_set)
        self.assertNotIn("^GSPC", out_sym_set)

        # For each date, BOTH AAPL and MSFT must receive positive long hit_rates,
        # and BOTH META and AMZN must receive positive short_hit_rates.
        for ds in dates_list:
            long_winners = {
                str(sym)
                for d, sym, hr in zip(out_dates, out_tickers, out_hr[:, 0])
                if str(d) == ds and float(hr) > 0.0
            }
            short_winners = {
                str(sym)
                for d, sym, shr in zip(out_dates, out_tickers, out_shr[:, 0])
                if str(d) == ds and float(shr) > 0.0
            }
            self.assertEqual(long_winners, {"AAPL", "MSFT"})
            self.assertEqual(short_winners, {"META", "AMZN"})

    def test_multipass_all_context_pass_handled_gracefully(self) -> None:
        dates_list = ["2026-03-01"]
        milestones = [1]
        quantiles = [0.1, 0.5, 0.9]

        def _stub_all_ctx(**kwargs: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            return (
                np.array([[[0.01, 0.02, 0.03]], [[-0.03, -0.02, -0.01]]], dtype=np.float32),
                np.array([[0.0], [0.0]], dtype=np.float32),
                np.array(["2026-03-01", "2026-03-01"], dtype=object),
                np.array(["^VIX", "^GSPC"], dtype=object),
            )

        self.bt.get_or_build_shared_universe_store = lambda **kw: object()  # type: ignore[method-assign]
        self.bt._run_raw_pass_with_oom_recovery = _stub_all_ctx  # type: ignore[method-assign]

        out_p, out_t, out_d, out_k, out_hr, out_sc, out_shr = self.bt._compute_single_or_multipass_predictions(
            screener=None,
            is_dual=False,
            eval_dates=dates_list,
            milestones=milestones,
            quantiles=quantiles,
            queries_per_date=4,
            full_universe=False,
            num_passes=2,
            cohort_fraction=0.5,
            top_k=2,
        )
        self.assertEqual(len(out_d), 0)
        self.assertEqual(out_p.shape, (0, 1, 3))
        self.assertEqual(out_t.shape, (0, 1))
        self.assertEqual(len(out_k), 0)
        self.assertEqual(out_hr.shape, (0, 1))
        self.assertEqual(out_sc.shape, (0, 1))
        self.assertEqual(out_shr.shape, (0, 1))

    def test_evaluate_ensemble_precomputed_evals_respects_hit_rate_top_k(self) -> None:
        rng = np.random.default_rng(23)
        n_days = 10
        stocks = 6
        N = n_days * stocks
        dates = np.array([f"2026-04-{d + 1:02d}" for d in range(n_days) for _ in range(stocks)], dtype=object)
        tickers = np.array([f"T{s}" for _ in range(n_days) for s in range(stocks)], dtype=object)
        preds = np.sort(rng.normal(0.0, 0.02, size=(N, 1, 3)).astype(np.float32), axis=-1)
        targets = rng.normal(0.0, 0.02, size=(N, 1)).astype(np.float32)

        def _make_ev(run_id: str, hit_rate_top_k: int) -> Dict[str, Any]:
            return {
                "run_id": run_id,
                "checkpoint_path": f"/tmp/{run_id}.pt",
                "window_start": str(dates[0]),
                "window_end": str(dates[-1]),
                "is_strictly_oos": True,
                "is_dual": False,
                "num_passes": 4,
                "cohort_fraction": 0.5,
                "hit_rate_top_k": hit_rate_top_k,
                "milestones": [1],
                "quantiles": [0.1, 0.5, 0.9],
                "metrics_top5": {},
                "_raw_preds": preds,
                "_raw_targets": targets,
                "_dates": dates,
                "_tickers": tickers,
            }

        recomputed_calls: List[tuple[str, int]] = []

        class _TrackingBacktester(RollingBacktester):
            def __init__(self) -> None:
                self._lock = threading.RLock()
                self.inference_engine = None
                self.market_data = None

            def get_spy_forward_returns(self, milestones: List[int]) -> Dict[int, Dict[str, float]]:
                return {}

            def evaluate_single_model(self, **kwargs: Any) -> Dict[str, Any]:
                rid = str(kwargs["run_id"])
                tk = int(kwargs.get("top_k", 5))
                recomputed_calls.append((rid, tk))
                return _make_ev(rid, hit_rate_top_k=tk)

        bt = _TrackingBacktester()
        precomputed = {
            "m1": _make_ev("m1", hit_rate_top_k=5),
            "m2": _make_ev("m2", hit_rate_top_k=10),
        }

        bt.preview_or_evaluate_ensemble(
            db=None,
            member_run_ids=["m1", "m2"],
            optimizer_mode="equal",
            screen_mode="multipass",
            num_passes=4,
            cohort_fraction=0.5,
            top_k=10,
            precomputed_evals=precomputed,
        )

        # m1 had hit_rate_top_k=5 != 10 -> MUST be recomputed with top_k=10
        # m2 had hit_rate_top_k=10 == 10 -> reused without recomputing
        self.assertEqual(recomputed_calls, [("m1", 10)])


if __name__ == "__main__":
    unittest.main()
