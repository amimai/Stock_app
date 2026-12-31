"""Regression tests for Phase 2 Quant & ML Engine audit fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
import unittest
from unittest.mock import patch

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import numpy as np
import pandas as pd
import torch

from stock_app.backtester import RollingBacktester
from stock_app.cones import enrich_prediction_with_realized
from stock_app.db import StockAppDatabase
from stock_app.inference import InferenceEngine
from stock_app.market_data import (
    FEATURE_COLUMNS,
    FeatureExtractor,
    MarketDataService,
)
from stock_app.model_registry import ModelRegistry
from stock_app.multi_pass_screener import MultiPassScreener
from stock_app.optimizer import (
    build_spy_forward_returns,
    optimize_ensemble_weights,
)
from stock_app.screening import ScreeningService


def _make_ohlcv(n_bars: int = 80, seed: int = 1, start: str = "2024-01-02") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=n_bars, freq="B")
    rets = rng.normal(0.0005, 0.012, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(rets))
    return pd.DataFrame(
        {
            "Open": close * 0.998,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(n_bars, 2_000_000.0),
        },
        index=idx,
    )


class _StubScreener:
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        milestones: List[int] = (1, 2),
        quantiles: List[float] = (0.10, 0.50, 0.90),
        is_dual: bool = False,
        hp_extra: Optional[Dict[str, Any]] = None,
        lookback: int = 60,
    ) -> None:
        self.device = torch.device("cpu")
        self.model = torch.nn.Linear(4, 2)
        self.hp: Dict[str, Any] = {"milestones": list(milestones), "market_context_size": 4}
        if hp_extra:
            self.hp.update(hp_extra)
        self.quantiles = list(quantiles)
        self.lookback = lookback
        self.is_dual = is_dual
        self._rows = list(rows)
        self.allow_partial_daily = False

    def screen(self, tickers: List[str], interval: str = "1d", **kwargs: Any) -> pd.DataFrame:
        tset = {str(t).upper().strip() for t in tickers}
        return pd.DataFrame(
            [dict(r) for r in self._rows if str(r["ticker"]).upper().strip() in tset]
        )


class _StubEngine:
    def __init__(self, screeners: Dict[str, Any]) -> None:
        self.device = torch.device("cpu")
        self.inference_lock = threading.RLock()
        self._screeners = screeners

    def switch_to_cpu_on_oom(self) -> None:
        self.device = torch.device("cpu")

    def resolve_screener_and_run_id(self, model_run: Optional[str] = None, active_run_id: str = "default"):
        key = model_run or active_run_id
        scr = self._screeners.get(key) or next(iter(self._screeners.values()))
        return scr, f"/fake/{key}.pt", key


class _StubLoader:
    def __init__(self, data: Dict[str, pd.DataFrame]) -> None:
        self._data = data
        self.calls: List[str] = []

    def list_stored_tickers(self, interval: str = "1d") -> List[str]:
        return sorted(self._data.keys())

    def load(self, ticker: str, interval: str = "1d", end: Optional[str] = None, auto_fetch: bool = False) -> pd.DataFrame:
        self.calls.append(ticker)
        df = self._data.get(ticker)
        if df is None:
            return pd.DataFrame()
        if end is not None:
            return df.loc[df.index <= pd.Timestamp(end)].copy()
        return df.copy()


class TestWiderAuditQuant(unittest.TestCase):
    """Covers all SAFE Quant & ML Engine audit fixes."""

    def test_c1_ensemble_monotonic_quantiles_and_common_grid(self) -> None:
        """C1: Mixed 7-q + 3-q ensemble resolves common grid and prevents quantile crossing."""
        with tempfile.TemporaryDirectory() as tmp:
            db = StockAppDatabase(Path(tmp) / "c1.db")
            db.upsert_shortlist_item(ticker="AAPL", name="Apple", sector="Tech")
            md = MarketDataService(data_dir=Path(tmp) / "data", config_dir=Path(tmp) / "cfg")
            md.loader = _StubLoader({"AAPL": _make_ohlcv(80, seed=1)})

            # Member A (7q): individually monotonic; Member B (3q): much lower q10/q50/q90
            # Blending only common cols (q10/q50/q90) with B pulls blended q50 (-0.04) below A-only q25 (+0.02),
            # isolating cross-member quantile crossing without any single-member inversion.
            row_a = {
                "ticker": "AAPL", "name": "Apple", "sector": "Tech", "universe": "shortlist",
                "is_index": False, "last_date": "2024-04-20", "last_close": 100.0,
                "ret_2d_05": -0.05, "ret_2d_10": -0.01, "ret_2d_25": 0.02, "ret_2d_50": 0.04,
                "ret_2d_75": 0.09, "ret_2d_90": 0.12, "ret_2d_95": 0.15,
            }
            row_b = {
                "ticker": "AAPL", "name": "Apple", "sector": "Tech", "universe": "shortlist",
                "is_index": False, "last_date": "2024-04-20", "last_close": 100.0,
                "ret_2d_10": -0.20, "ret_2d_50": -0.12, "ret_2d_90": -0.02,
            }
            m_a = _StubScreener([row_a], milestones=[2], quantiles=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
            m_b = _StubScreener([row_b], milestones=[2], quantiles=[0.10, 0.50, 0.90])
            mps = MultiPassScreener(registry=None, market_data=md, inference_engine=_StubEngine({"a": m_a, "b": m_b}))

            saved = mps.run_screen(
                db=db, universes=["shortlist"], target_horizon=2, num_passes=1,
                cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
                ensemble_members=[{"run_id": "b", "weight": 0.5}, {"run_id": "a", "weight": 0.5}],
            )
            res = saved["results"]
            # Even with 3-q member listed first, resolve_common_quantile_grid yields the unified 7-q grid
            self.assertEqual(res["quantiles"], [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
            row = res["top_bullish"][0]
            # Quantiles must be monotonically non-decreasing (no inversion!)
            qs = [row["ret_2d_05"], row["ret_2d_10"], row["ret_2d_25"], row["ret_2d_50"], row["ret_2d_75"], row["ret_2d_90"], row["ret_2d_95"]]
            self.assertEqual(qs, sorted(qs))
            self.assertGreaterEqual(row["spread_2d"], 0.0)

    def test_c2_raw_pool_filters_partial_daily_bars(self) -> None:
        """C2a: _load_raw_pool_dfs filters incomplete today daily bars."""
        with tempfile.TemporaryDirectory() as tmp:
            md = MarketDataService(data_dir=Path(tmp) / "data", config_dir=Path(tmp) / "cfg")
            df = _make_ohlcv(80, seed=2)
            md.loader = _StubLoader({"AAPL": df})

            called_syms: List[str] = []

            def _fake_filter(sym: str, df_in: pd.DataFrame, allow_partial_daily: bool = False, **kwargs: Any):
                called_syms.append(sym)
                return df_in.iloc[:-1], True

            with patch("stock_app.market_data.filter_completed_daily_bars", side_effect=_fake_filter):
                out = md._load_raw_pool_dfs(["AAPL"], min_bars=60, tail_bars=220, interval="1d")
            self.assertEqual(called_syms, ["AAPL"])
            self.assertEqual(len(out["AAPL"]), 79)

    def test_h3_rank_candidates_conviction_mode(self) -> None:
        """H3: rank_candidates supports conviction and consensus modes for bull and bear."""
        cands = [
            {"ticker": "A", "ret_50": 0.05, "spread_80": 0.04, "conviction_score": 40.0, "bear_conviction_score": 20.0},
            {"ticker": "B", "ret_50": 0.02, "spread_80": 0.02, "conviction_score": 92.0, "bear_conviction_score": 15.0},
            {"ticker": "C", "ret_50": -0.04, "spread_80": 0.03, "conviction_score": 30.0, "bear_conviction_score": 88.0},
            {"ticker": "D", "ret_50": -0.06, "spread_80": 0.05, "conviction_score": 25.0, "bear_conviction_score": 55.0},
        ]
        for mode in ("conviction", "consensus"):
            bull = MultiPassScreener.rank_candidates(cands, ranking_mode=mode, ascending=False)
            self.assertEqual(bull[0]["ticker"], "B")
            bear = MultiPassScreener.rank_candidates(cands, ranking_mode=mode, ascending=True, direction="bear")
            self.assertEqual(bear[0]["ticker"], "C")

    def test_h4_bearish_hit_rate_and_bear_conviction_score(self) -> None:
        """H4: Bearish picks earn bear_hit_rate=1.0 and non-penalized bear_conviction_score."""
        with tempfile.TemporaryDirectory() as tmp:
            db = StockAppDatabase(Path(tmp) / "h4.db")
            tickers = ["BULL1", "MID1", "BEAR1"]
            for t in tickers:
                db.upsert_shortlist_item(ticker=t, name=t, sector="Tech")
            md = MarketDataService(data_dir=Path(tmp) / "data", config_dir=Path(tmp) / "cfg")
            md.loader = _StubLoader({t: _make_ohlcv(80, seed=i + 1) for i, t in enumerate(tickers)})
            rows = [
                {"ticker": "BULL1", "name": "BULL1", "sector": "Tech", "universe": "shortlist", "is_index": False,
                 "last_date": "2024-04-20", "last_close": 100.0, "ret_2d_10": 0.02, "ret_2d_50": 0.05, "ret_2d_90": 0.08},
                {"ticker": "MID1", "name": "MID1", "sector": "Tech", "universe": "shortlist", "is_index": False,
                 "last_date": "2024-04-20", "last_close": 100.0, "ret_2d_10": -0.01, "ret_2d_50": 0.00, "ret_2d_90": 0.01},
                {"ticker": "BEAR1", "name": "BEAR1", "sector": "Tech", "universe": "shortlist", "is_index": False,
                 "last_date": "2024-04-20", "last_close": 100.0, "ret_2d_10": -0.08, "ret_2d_50": -0.05, "ret_2d_90": -0.02},
            ]
            scr = _StubScreener(rows, milestones=[2])
            mps = MultiPassScreener(registry=None, market_data=md, inference_engine=_StubEngine({"m": scr}))
            saved = mps.run_screen(
                db=db, universes=["shortlist"], target_horizon=2, num_passes=2,
                cohort_fraction=1.0, top_n=1, min_price=0.0, min_adv_usd=0.0,
            )
            bear = saved["results"]["top_bearish"][0]
            self.assertEqual(bear["ticker"], "BEAR1")
            self.assertAlmostEqual(bear["bear_hit_rate"], 1.0, places=6)
            self.assertGreater(bear["bear_conviction_score"], bear["conviction_score"] + 30.0)

    def test_h5_raw_pool_no_truncation_and_stale_feat_cache_bypass(self) -> None:
        """H5: Small pool request must not truncate larger pool request; fresher eval_df bypasses stale feature cache."""
        with tempfile.TemporaryDirectory() as tmp:
            md = MarketDataService(data_dir=Path(tmp) / "data", config_dir=Path(tmp) / "cfg")
            tickers = [f"TK{i:03d}" for i in range(60)]
            data = {t: _make_ohlcv(100, seed=i + 1) for i, t in enumerate(tickers)}
            md.loader = _StubLoader(data)

            # 1. Request 35 tickers first, then 60 tickers -> must NOT truncate to 35
            small_out = md._load_raw_pool_dfs(tickers[:35], min_bars=60, tail_bars=220, interval="1d")
            self.assertEqual(len(small_out), 35)
            large_out = md._load_raw_pool_dfs(tickers, min_bars=60, tail_bars=220, interval="1d")
            self.assertEqual(len(large_out), 60)

            # 2. Stale _featurized_pool_cache must be bypassed when eval_df has a newer bar
            fe = FeatureExtractor(feature_cols=list(FEATURE_COLUMNS))
            old_df = data["TK000"].iloc[:-1].copy()
            new_df = data["TK000"].copy()
            cache_key = ("1d", tuple(FEATURE_COLUMNS))
            stale_feat = fe.transform(old_df, include_targets=False)
            md._featurized_pool_cache[cache_key] = {"TK000": stale_feat}
            # Pre-populate _market_pool_cache so load_market_pool_as_of doesn't overwrite _featurized_pool_cache
            md._market_pool_cache[cache_key] = [("TK001", np.zeros((60, len(FEATURE_COLUMNS)), dtype=np.float32))]

            feat_df, _ = md.prepare_target_features(
                ticker="TK000", eval_df=new_df, feature_cols=list(FEATURE_COLUMNS),
                lookback=60, is_market_query=True, market_context_size=32, as_of_date=None, interval="1d",
            )
            self.assertEqual(feat_df.index[-1], new_df.index[-1])

    def test_h6_optimize_ensemble_weights_all_fallback_marks_not_strictly_oos(self) -> None:
        """H6: When embargo empties all CV train folds, oof_is_strictly_oos must be False."""
        # 6 unique dates with milestone=20 -> embargo=20 empties every CV fold's train_mask
        n_dates = 6
        per_day = 6
        N = n_dates * per_day
        dates = np.array([f"2026-01-{d + 1:02d}" for d in range(n_dates) for _ in range(per_day)], dtype=object)
        rng = np.random.default_rng(7)
        p1 = rng.normal(0.0, 0.02, size=(N, 1, 3))
        p2 = rng.normal(0.0, 0.02, size=(N, 1, 3))
        targets = rng.normal(0.0, 0.02, size=(N, 1))
        res = optimize_ensemble_weights(
            member_preds=[p1, p2], targets=targets, dates=dates,
            quantiles=[0.1, 0.5, 0.9], milestones=[20], mode="composite_ic_calib", n_folds=3,
        )
        self.assertFalse(res["oof_is_strictly_oos"])
        self.assertEqual(res["cv_fitted_folds"], 0)
        self.assertGreater(res["cv_fallback_folds"], 0)

    def test_h8_build_spy_forward_returns_no_truncated_tail_fallback(self) -> None:
        """H8: Tail dates without full m-step forward bar are omitted instead of truncated."""
        dates = [f"2026-01-{i + 1:02d}" for i in range(10)]
        closes = np.linspace(100.0, 109.0, 10)
        fwd = build_spy_forward_returns(dates, closes, milestones=[5])
        # Only indices 0..4 have a full 5-step forward close (indices 5..9)
        self.assertEqual(len(fwd[5]), 5)
        self.assertIn("2026-01-05", fwd[5])
        self.assertNotIn("2026-01-06", fwd[5])
        self.assertNotIn("2026-01-09", fwd[5])

    def test_h9_model_type_persisted_for_dual_and_ensemble(self) -> None:
        """H9: Dual models persist 'dual_market_query' and ensembles persist 'ensemble'."""
        with tempfile.TemporaryDirectory() as tmp:
            db = StockAppDatabase(Path(tmp) / "h9.db")
            db.upsert_shortlist_item(ticker="AAPL", name="Apple", sector="Tech")
            md = MarketDataService(data_dir=Path(tmp) / "data", config_dir=Path(tmp) / "cfg")
            md.loader = _StubLoader({"AAPL": _make_ohlcv(80, seed=3)})
            row = {
                "ticker": "AAPL", "name": "Apple", "sector": "Tech", "universe": "shortlist",
                "is_index": False, "last_date": "2024-04-20", "last_close": 100.0,
                "ret_1d_10": -0.01, "ret_1d_50": 0.02, "ret_1d_90": 0.05,
                "ret_2d_10": -0.02, "ret_2d_50": 0.04, "ret_2d_90": 0.09,
            }
            dual_scr = _StubScreener([row], milestones=[1, 2], is_dual=True)
            mps = MultiPassScreener(registry=None, market_data=md, inference_engine=_StubEngine({"dual": dual_scr}))

            # 1. Single dual model via MultiPassScreener
            mps.run_screen(
                db=db, universes=["shortlist"], model_run="dual", target_horizon=2,
                num_passes=1, cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
            )
            preds = db.get_stock_predictions(ticker="AAPL", limit=5)
            self.assertEqual(preds[0]["model_type"], "dual_market_query")

            # 2. Ensemble via MultiPassScreener
            mps.run_screen(
                db=db, universes=["shortlist"], target_horizon=2, num_passes=1,
                cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
                ensemble_members=[{"run_id": "dual", "weight": 1.0}],
            )
            preds2 = db.get_stock_predictions(ticker="AAPL", limit=5)
            self.assertEqual(preds2[0]["model_type"], "ensemble")

            # 3. Single dual model via ScreeningService
            ss = ScreeningService(registry=None, market_data=md, inference_engine=_StubEngine({"dual": dual_scr}))
            ss.run_market_screening(db=db, universe="shortlist", model_run="dual", top_n=5, min_price=0.0)
            preds3 = db.get_stock_predictions(ticker="AAPL", limit=5)
            self.assertEqual(preds3[0]["model_type"], "dual_market_query")

    def test_m1_m2_l3_multipass_get_model_detail_exp_clamp_and_pure_1h_prefilter(self) -> None:
        """M1: get_model_detail called; M2: extreme ret clamped; L3: pure-1h pre-filter uses daily-scaled bars."""
        class _Reg:
            def get_model_detail(self, run_id: str) -> Dict[str, Any]:
                return {"resolution": "1h", "horizon_unit": "h"}

        scr = _StubScreener([], milestones=[1, 2], lookback=120)
        mps_reg = MultiPassScreener(registry=_Reg(), market_data=None, inference_engine=None)
        self.assertTrue(mps_reg._is_pure_hourly_screener(scr, run_id="pure1h_run"))

        # M2 + L3: 30 daily bars passes pure-1h lookback=120 pre-filter, and extreme ret=1000.0 does not raise OverflowError
        with tempfile.TemporaryDirectory() as tmp:
            db = StockAppDatabase(Path(tmp) / "m2l3.db")
            db.upsert_shortlist_item(ticker="NEWIPO", name="NewIPO", sector="Tech")
            md = MarketDataService(data_dir=Path(tmp) / "data", config_dir=Path(tmp) / "cfg")
            md.loader = _StubLoader({"NEWIPO": _make_ohlcv(30, seed=9)})  # 30 < 120, but >= ceil(120/7)=18
            row_1h = {
                "ticker": "NEWIPO", "name": "NewIPO", "sector": "Tech", "universe": "shortlist",
                "is_index": False, "last_date": "2024-02-15T15:00:00Z", "last_close": 50.0,
                "ret_1h_10": -1000.0, "ret_1h_50": 1000.0, "ret_1h_90": 1000.0,
            }
            scr_1h = _StubScreener([row_1h], milestones=[1], hp_extra={"interval": "1h"}, lookback=120)
            mps = MultiPassScreener(registry=None, market_data=md, inference_engine=_StubEngine({"p1h": scr_1h}))
            saved = mps.run_screen(
                db=db, universes=["shortlist"], interval="auto", target_horizon=1,
                num_passes=1, cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
            )
            top = saved["results"]["top_bullish"][0]
            self.assertEqual(top["ticker"], "NEWIPO")
            self.assertTrue(math.isfinite(top["price_50"]))

    def test_m3_l2_backtester_compute_diagnostics_false_and_progress_scale(self) -> None:
        """M3: compute_diagnostics=False skips ticker diagnostics; L2: progress values are in [0, 1]."""
        rng = np.random.default_rng(11)
        dates = np.array([f"2026-01-{d + 1:02d}" for d in range(12) for _ in range(6)], dtype=object)
        tickers = np.array([f"S{s}" for _ in range(12) for s in range(6)], dtype=object)
        preds = rng.normal(0.0, 0.02, size=(len(dates), 1, 3))
        targets = rng.normal(0.0, 0.02, size=(len(dates), 1))
        pre = {
            "m1": {
                "run_id": "m1", "is_dual": False, "is_strictly_oos": True,
                "window_start": "2026-01-01", "window_end": "2026-01-12",
                "milestones": [1], "quantiles": [0.1, 0.5, 0.9],
                "num_passes": 1, "cohort_fraction": 1.0, "metrics_top5": {"ic_median": 0.0},
                "_raw_preds": preds, "_raw_targets": targets, "_dates": dates, "_tickers": tickers,
            },
            "m2": {
                "run_id": "m2", "is_dual": False, "is_strictly_oos": True,
                "window_start": "2026-01-01", "window_end": "2026-01-12",
                "milestones": [1], "quantiles": [0.1, 0.5, 0.9],
                "num_passes": 1, "cohort_fraction": 1.0, "metrics_top5": {"ic_median": 0.0},
                "_raw_preds": preds * 0.5, "_raw_targets": targets, "_dates": dates, "_tickers": tickers,
            },
        }
        progress_vals: List[float] = []

        class _JobCtx:
            def update(self, progress: float, message: str = "", **kwargs: Any) -> None:
                progress_vals.append(float(progress))

            def check_cancelled(self) -> None:
                pass

        class _NoSpyBT(RollingBacktester):
            def __init__(self) -> None:
                self._lock = threading.RLock()
                self.inference_engine = None
                self.market_data = None

            def get_spy_forward_returns(self, milestones: List[int], **kwargs: Any) -> Dict[int, Dict[str, float]]:
                return {}

        bt = _NoSpyBT()
        with patch("stock_app.backtester.compute_ticker_diagnostics") as mock_diag:
            bt.preview_or_evaluate_ensemble(
                db=None, member_run_ids=["m1", "m2"], optimizer_mode="equal",
                precomputed_evals=pre, job_ctx=_JobCtx(), compute_diagnostics=False,
            )
            mock_diag.assert_not_called()

        self.assertTrue(len(progress_vals) > 0)
        for p in progress_vals:
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_m4_m5_model_registry_fabricated_oos_and_allow_default(self) -> None:
        """M4: Fabricated NPZ dates -> is_strictly_oos=False; M5: default/root pass allow_default."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_dir = root / "checkpoints"
            ckpt_dir.mkdir()
            # Place default_checkpoint outside checkpoints_dir to exercise allow_default=True
            ext_default = root / "external_default.pt"
            ext_default.write_bytes(b"stub")

            reg = ModelRegistry(checkpoints_dir=ckpt_dir, default_checkpoint=ext_default)
            for rid in ("default", "root"):
                detail = reg.get_model_detail(rid)
                self.assertTrue(detail["exists"], f"Expected exists=True for {rid!r}")

            # M4: NPZ without real dates & without SPY series -> fabricated bdate_range -> is_strictly_oos=False
            run_dir = ckpt_dir / "2026-01-01_00-00-00_synth_run"
            run_dir.mkdir()
            npz_path = run_dir / "test_predictions.npz"
            np.savez(
                npz_path,
                preds=np.zeros((30, 1, 3), dtype=np.float32),
                targets=np.zeros((30, 1), dtype=np.float32),
            )
            with patch.object(reg, "_get_spy_series", return_value=([], np.array([]))):
                info = reg.inspect_test_predictions_npz(
                    run_dir,
                    hp={"milestones": [1], "quantiles": [0.1, 0.5, 0.9], "queries_per_date": 5},
                )
            self.assertIsNotNone(info)
            synth = info["_synthesized_eval"]
            self.assertIsNotNone(synth)
            self.assertFalse(synth["is_strictly_oos"])

    def test_m6_cones_mixed_tz_hourly_and_bad_r_q50(self) -> None:
        """M6: UTC anchor_timestamp aligns with naive America/New_York df.index; non-numeric r_q50 does not crash."""
        # Naive America/New_York hourly bars: 10:30, 11:30, 12:30 EST (= 15:30, 16:30, 17:30 UTC)
        idx = pd.to_datetime(["2026-01-05 10:30:00", "2026-01-05 11:30:00", "2026-01-05 12:30:00"])
        df = pd.DataFrame(
            {"Open": [100.0, 101.0, 102.0], "High": [101.0, 102.0, 103.0],
             "Low": [99.0, 100.0, 101.0], "Close": [100.0, 101.5, 103.0]},
            index=idx,
        )
        pred = {
            "horizon_unit": "h",
            "anchor_date": "2026-01-05",
            "anchor_timestamp": "2026-01-05T15:30:00Z",  # 10:30 AM EST in UTC
            "anchor_close": 100.0,
            "cone": {
                "horizon_unit": "h",
                "milestones": [
                    {
                        "step": 1,
                        "horizon_days": 1,
                        "prices": {"q10": 99.0, "q50": 101.0, "q90": 103.0},
                        "returns": {"q10": -0.01, "q50": "not_a_number", "q90": 0.03},
                    }
                ],
            },
        }
        enriched = enrich_prediction_with_realized(pred, df)
        json.dumps(enriched, allow_nan=False)
        self.assertTrue(enriched["realized"]["has_data"])
        # Anchor must match index 0 (10:30 EST = 15:30 UTC), so step 1 actual_close is 101.5 (index 1)
        m0 = enriched["cone"]["milestones"][0]
        self.assertEqual(m0["actual_close"], 101.5)

    def test_h3_rank_candidates_mixed_finite_and_missing_conviction_no_typeerror(self) -> None:
        """H3 edge case: mixing finite and missing/NaN conviction_score rows must not raise TypeError."""
        cands = [
            {"ticker": "A", "ret_5d_50": 0.04, "spread_5d": 0.05, "conviction_score": 82.0},
            {"ticker": "B", "ret_5d_50": 0.06, "spread_5d": 0.05, "conviction_score": None},
            {"ticker": "C", "ret_5d_50": 0.03, "spread_5d": 0.05, "conviction_score": float("nan")},
            {"ticker": "D", "ret_5d_50": 0.02, "spread_5d": 0.05, "conviction_score": 90.0},
        ]
        ranked = MultiPassScreener.rank_candidates(cands, ranking_mode="conviction", direction="bull")
        self.assertEqual([r["ticker"] for r in ranked[:2]], ["D", "A"])
        self.assertEqual(set(r["ticker"] for r in ranked[2:]), {"B", "C"})

    def test_h5_stale_cache_still_rebuilds_via_cross_sectional_transform_universe(self) -> None:
        """H5 regression: stale _featurized_pool_cache entry on has_cs=True must still run transform_universe."""
        from stock_app import market_data as md_mod

        cs_col = next(iter(md_mod.CROSS_SECTIONAL_FEATURE_COLUMNS))
        feature_cols = ["Close", cs_col]

        with tempfile.TemporaryDirectory() as tmp:
            md = MarketDataService(data_dir=Path(tmp) / "data", config_dir=Path(tmp) / "cfg")
            df_old = _make_ohlcv(80, seed=10)
            df_new = _make_ohlcv(82, seed=10)
            md.loader = _StubLoader({"AAPL": df_new, "MSFT": df_new})

            created: List[Any] = []

            class _FakeCSFeatureEng:
                def __init__(self, feature_cols: List[str]) -> None:
                    self.feature_cols = list(feature_cols)
                    self.universe_calls = 0
                    self.single_calls = 0
                    created.append(self)

                def transform(self, df: pd.DataFrame, include_targets: bool = False) -> pd.DataFrame:
                    self.single_calls += 1
                    out = df.copy()
                    out[cs_col] = 0.0
                    return out

                def transform_universe(
                    self, raw_map: Dict[str, pd.DataFrame], include_targets: bool = False, **kwargs: Any
                ) -> Dict[str, pd.DataFrame]:
                    self.universe_calls += 1
                    res: Dict[str, pd.DataFrame] = {}
                    for k, v in raw_map.items():
                        out = v.copy()
                        out[cs_col] = 1.0
                        res[k] = out
                    return res

            # Pre-seed stale cache entry (older last timestamp)
            cache_key = ("1d", tuple(feature_cols))
            md._featurized_pool_cache[cache_key] = {"AAPL": df_old.copy()}
            md.load_market_pool_as_of = lambda **kw: []  # type: ignore[method-assign]

            with patch.object(md_mod, "FeatureExtractor", _FakeCSFeatureEng):
                feat_df, _ = md.prepare_target_features(
                    ticker="AAPL",
                    eval_df=df_new,
                    feature_cols=feature_cols,
                    lookback=30,
                    is_market_query=True,
                    market_context_size=16,
                    as_of_date=None,
                    interval="1d",
                )
            self.assertEqual(len(created), 1)
            self.assertGreaterEqual(created[0].universe_calls, 1)
            self.assertEqual(created[0].single_calls, 0)
            self.assertEqual(feat_df.index[-1], df_new.index[-1])
            self.assertEqual(float(feat_df[cs_col].iloc[-1]), 1.0)



if __name__ == "__main__":
    unittest.main()
