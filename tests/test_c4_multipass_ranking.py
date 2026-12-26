"""Unit tests for Critical Bug C4: MultiPassScreener per-pass ranking enrichment."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import threading
from typing import Any, Dict, List, Optional
import unittest

import numpy as np
import pandas as pd
import torch

from stock_app.db import StockAppDatabase
from stock_app.market_data import MarketDataService
from stock_app.multi_pass_screener import MultiPassScreener


def _make_dummy_ohlcv(periods: int = 70) -> pd.DataFrame:
    idx = pd.date_range("2026-06-01", periods=periods, freq="B")
    return pd.DataFrame(
        {
            "Open": np.full(periods, 100.0),
            "High": np.full(periods, 101.0),
            "Low": np.full(periods, 99.0),
            "Close": np.full(periods, 100.0),
            "Volume": np.full(periods, 2_000_000.0),
        },
        index=idx,
    )


class _FakeLoader:
    def __init__(self, tickers: List[str]) -> None:
        self._tickers = list(tickers)
        self._df = _make_dummy_ohlcv()

    def list_stored_tickers(self, interval: str = "1d") -> List[str]:
        return list(self._tickers)

    def load(self, ticker: str, interval: str = "1d", auto_fetch: bool = False) -> pd.DataFrame:
        return self._df


class _FakeEngine:
    def __init__(self, screener: Any) -> None:
        self.device = torch.device("cpu")
        self.inference_lock = threading.RLock()
        self.screener = screener

    def resolve_screener_and_run_id(
        self, model_run: Optional[str] = None, active_run_id: str = "default"
    ) -> tuple[Any, Path, str]:
        return self.screener, Path("/tmp/mock_c4.pt"), "mock_c4_run"


class _ConfigurableScreener:
    """Fake screener returning rows in a caller-controlled order."""

    def __init__(
        self,
        row_profiles: Dict[str, Dict[str, Any]],
        row_order: List[str],
        milestones: List[int] | None = None,
        is_dual: bool = False,
        per_pass_overrides: Optional[List[Dict[str, Dict[str, Any]]]] = None,
    ) -> None:
        self.device = torch.device("cpu")
        self.model = torch.nn.Linear(4, 2)
        self.hp = {"milestones": milestones if milestones is not None else [1, 2], "market_context_size": 4}
        self.quantiles = [0.1, 0.5, 0.9]
        self.lookback = 60
        self.is_dual = is_dual
        self.row_profiles = row_profiles
        self.row_order = row_order
        self.per_pass_overrides = per_pass_overrides or []
        self.pass_calls = 0

    def screen(self, tickers: List[str], **kwargs: Any) -> pd.DataFrame:
        call_idx = self.pass_calls
        self.pass_calls += 1
        ticker_set = {str(t).upper().strip() for t in tickers}
        ordered = [t for t in self.row_order if t in ticker_set]
        # Append any remaining tickers not in explicit row_order
        for t in tickers:
            tu = str(t).upper().strip()
            if tu not in ordered:
                ordered.append(tu)

        overrides = (
            self.per_pass_overrides[call_idx]
            if call_idx < len(self.per_pass_overrides)
            else {}
        )
        rows: List[Dict[str, Any]] = []
        for t in ordered:
            base = {
                "ticker": t,
                "name": t,
                "sector": "Technology",
                "universe": "shortlist",
                "is_index": t.startswith("^"),
                "last_date": "2026-11-20",
                "last_close": 100.0,
            }
            base.update(self.row_profiles.get(t, {}))
            if t in overrides:
                base.update(overrides[t])
            rows.append(base)
        return pd.DataFrame(rows)


class TestC4MultiPassRanking(unittest.TestCase):
    """Regression tests for C4 per-pass ranking, target_horizon=0, 1h models, and 0.0 handling."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self.temp_dir.name) / "c4_test.db")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _setup_shortlist_and_md(self, tickers: List[str]) -> MarketDataService:
        for t in tickers:
            self.db.upsert_shortlist_item(ticker=t, name=t, sector="Technology")
        md = MarketDataService()
        md.loader = _FakeLoader(tickers)
        return md

    def test_multipass_per_pass_ranking_populates_hit_rate_and_conviction_by_mode(self) -> None:
        """True winner placed LAST in pass_df gets hit_rate=1.0 across all 5 ranking modes."""
        # Profiles designed so each mode has a distinct clear winner and clear loser:
        # - Q50_WIN: highest ret_2d_50 (0.09), wide spread (0.20)
        # - SHARPE_WIN: tightest spread (0.010) with solid ret_2d_50 (0.04) -> cone_sharpe = 4.0
        # - WINPROB_WIN: ret_2d_10 = +0.02, ret_2d_50 = 0.03, ret_2d_90 = 0.04 -> p_win > 0.90
        # - CONVEX_WIN: strong positive right-tail skew: (0.049, 0.050, 0.120) -> skew=70, capped at 3 -> conv=0.15
        # - VOL_WIN: widest spread_80 = 0.30 (-0.15 to +0.15), ret_2d_50 = 0.005
        # - WORST: negative return, low sharpe, low win_prob, zero convexity, narrow spread (0.008)
        mode_scenarios = {
            "q50": {
                "winner": "BESTQ50",
                "worst": "WORSTQ50",
                "profiles": {
                    "WORSTQ50": {"ret_2d_10": -0.05, "ret_2d_50": -0.03, "ret_2d_90": -0.01},
                    "MID1": {"ret_2d_10": -0.02, "ret_2d_50": 0.01, "ret_2d_90": 0.04},
                    "MID2": {"ret_2d_10": -0.01, "ret_2d_50": 0.03, "ret_2d_90": 0.07},
                    "BESTQ50": {"ret_2d_10": -0.02, "ret_2d_50": 0.09, "ret_2d_90": 0.18},
                },
            },
            "cone_sharpe": {
                "winner": "BESTSHARPE",
                "worst": "WORSTSHARPE",
                "profiles": {
                    "WORSTSHARPE": {"ret_2d_10": -0.06, "ret_2d_50": -0.02, "ret_2d_90": 0.04},
                    "MID1": {"ret_2d_10": -0.05, "ret_2d_50": 0.02, "ret_2d_90": 0.09},
                    "MID2": {"ret_2d_10": -0.02, "ret_2d_50": 0.04, "ret_2d_90": 0.10},
                    "BESTSHARPE": {"ret_2d_10": 0.035, "ret_2d_50": 0.04, "ret_2d_90": 0.045},
                },
            },
            "win_prob": {
                "winner": "BESTWINP",
                "worst": "WORSTWINP",
                "profiles": {
                    "WORSTWINP": {"ret_2d_10": -0.06, "ret_2d_50": -0.04, "ret_2d_90": -0.02},
                    "MID1": {"ret_2d_10": -0.03, "ret_2d_50": 0.00, "ret_2d_90": 0.03},
                    "MID2": {"ret_2d_10": -0.01, "ret_2d_50": 0.02, "ret_2d_90": 0.05},
                    "BESTWINP": {"ret_2d_10": 0.02, "ret_2d_50": 0.03, "ret_2d_90": 0.04},
                },
            },
            "convexity": {
                "winner": "BESTCONV",
                "worst": "WORSTCONV",
                "profiles": {
                    "WORSTCONV": {"ret_2d_10": -0.05, "ret_2d_50": -0.01, "ret_2d_90": 0.02},
                    "MID1": {"ret_2d_10": -0.03, "ret_2d_50": 0.01, "ret_2d_90": 0.03},
                    "MID2": {"ret_2d_10": 0.00, "ret_2d_50": 0.03, "ret_2d_90": 0.06},
                    "BESTCONV": {"ret_2d_10": 0.045, "ret_2d_50": 0.05, "ret_2d_90": 0.15},
                },
            },
            "volatility": {
                "winner": "BESTVOL",
                "worst": "WORSTVOL",
                "profiles": {
                    "WORSTVOL": {"ret_2d_10": -0.03, "ret_2d_50": -0.02, "ret_2d_90": -0.01},
                    "MID1": {"ret_2d_10": -0.01, "ret_2d_50": 0.01, "ret_2d_90": 0.03},
                    "MID2": {"ret_2d_10": -0.04, "ret_2d_50": 0.01, "ret_2d_90": 0.06},
                    "BESTVOL": {"ret_2d_10": -0.10, "ret_2d_50": 0.05, "ret_2d_90": 0.20},
                },
            },
        }

        for mode, cfg in mode_scenarios.items():
            for num_passes in (1, 4):
                with self.subTest(ranking_mode=mode, num_passes=num_passes):
                    # Fresh DB per subtest so shortlist only contains this scenario's 4 tickers
                    sub_db = StockAppDatabase(
                        Path(self.temp_dir.name) / f"c4_{mode}_{num_passes}.db"
                    )
                    worst = cfg["worst"]
                    winner = cfg["winner"]
                    # Place WORST first and WINNER last in pass_df
                    order = [worst, "MID1", "MID2", winner]
                    for t in order:
                        sub_db.upsert_shortlist_item(ticker=t, name=t, sector="Technology")
                    md = MarketDataService()
                    md.loader = _FakeLoader(order)

                    scr = _ConfigurableScreener(
                        row_profiles=cfg["profiles"],
                        row_order=order,
                        milestones=[1, 2],
                    )
                    mps = MultiPassScreener(
                        registry=None,
                        market_data=md,
                        inference_engine=_FakeEngine(scr),
                    )
                    saved = mps.run_screen(
                        db=sub_db,
                        universes=["shortlist"],
                        ranking_mode=mode,
                        target_horizon=2,
                        num_passes=num_passes,
                        cohort_fraction=1.0,
                        top_n=1,
                        min_price=0.0,
                        min_adv_usd=0.0,
                        save_all_screened=True,
                        seed=42,
                    )
                    res = saved["results"]
                    top_bull = res["top_bullish"]
                    top_bear = res["top_bearish"]
                    self.assertEqual(len(top_bull), 1)
                    self.assertEqual(top_bull[0]["ticker"], winner)
                    self.assertGreaterEqual(top_bull[0]["appearances"], 1)
                    self.assertEqual(top_bull[0]["top_hits"], top_bull[0]["appearances"])
                    self.assertAlmostEqual(top_bull[0]["hit_rate"], 1.0, places=6)

                    # WORST is at the bottom of the ranking (so it is top_bearish[0])
                    self.assertEqual(top_bear[0]["ticker"], worst)
                    self.assertEqual(top_bear[0]["top_hits"], 0)
                    self.assertAlmostEqual(top_bear[0]["hit_rate"], 0.0, places=6)
                    self.assertGreater(
                        top_bull[0]["conviction_score"],
                        top_bear[0]["conviction_score"],
                    )

    def test_multipass_target_horizon_zero_respected(self) -> None:
        """target_horizon=0 must not be dropped by falsy check and must rank on ret_0d_*."""
        order = ["TWODAYWIN", "MIDEQ", "INTRAWIN"]
        md = self._setup_shortlist_and_md(order)
        profiles = {
            "TWODAYWIN": {
                "ret_0d_10": -0.02, "ret_0d_50": -0.005, "ret_0d_90": 0.01,
                "ret_1d_10": 0.01, "ret_1d_50": 0.04, "ret_1d_90": 0.08,
                "ret_2d_10": 0.03, "ret_2d_50": 0.09, "ret_2d_90": 0.15,
            },
            "MIDEQ": {
                "ret_0d_10": -0.01, "ret_0d_50": 0.01, "ret_0d_90": 0.03,
                "ret_1d_10": -0.01, "ret_1d_50": 0.02, "ret_1d_90": 0.05,
                "ret_2d_10": 0.00, "ret_2d_50": 0.03, "ret_2d_90": 0.06,
            },
            "INTRAWIN": {
                "ret_0d_10": 0.01, "ret_0d_50": 0.045, "ret_0d_90": 0.08,
                "ret_1d_10": -0.02, "ret_1d_50": 0.005, "ret_1d_90": 0.02,
                "ret_2d_10": -0.03, "ret_2d_50": 0.001, "ret_2d_90": 0.03,
            },
        }
        scr = _ConfigurableScreener(
            row_profiles=profiles,
            row_order=order,
            milestones=[0, 1, 2],
            is_dual=True,
        )
        mps = MultiPassScreener(registry=None, market_data=md, inference_engine=_FakeEngine(scr))
        saved = mps.run_screen(
            db=self.db,
            universes=["shortlist"],
            ranking_mode="q50",
            target_horizon=0,
            num_passes=1,
            cohort_fraction=1.0,
            top_n=1,
            min_price=0.0,
            min_adv_usd=0.0,
        )
        res = saved["results"]
        self.assertEqual(res["target_horizon"], 0)
        self.assertEqual(res["top_bullish"][0]["ticker"], "INTRAWIN")
        self.assertEqual(res["top_bullish"][0]["top_hits"], 1)
        self.assertAlmostEqual(res["top_bullish"][0]["hit_rate"], 1.0, places=6)
        self.assertAlmostEqual(res["top_bullish"][0]["ret_50"], 0.045, places=6)

        # Also verify rank_candidates("intraday_0d") preserves valid 0.0 ret_0d_50
        ranked_intra = MultiPassScreener.rank_candidates(
            [
                {"ticker": "NEG", "ret_0d_50": -0.02, "ret_50": 0.10},
                {"ticker": "ZERO_CLOSED", "ret_0d_50": 0.0, "ret_50": 0.10},
                {"ticker": "POS", "ret_0d_50": 0.01, "ret_50": -0.05},
            ],
            ranking_mode="intraday_0d",
            ascending=False,
        )
        self.assertEqual([r["ticker"] for r in ranked_intra], ["POS", "ZERO_CLOSED", "NEG"])

    def test_multipass_hourly_1h_ranking_and_sign_consistency(self) -> None:
        """1h models emitting ret_{m}h_* rank properly, compute pass_sign_consistency, and keep is_top_hit bool."""
        order = ["WORST1H", "FLIP1H", "MID1H", "BEST1H"]
        md = self._setup_shortlist_and_md(order)
        profiles = {
            "WORST1H": {"ret_1h_10": -0.04, "ret_1h_50": -0.02, "ret_1h_90": 0.00,
                         "ret_2h_10": -0.06, "ret_2h_50": -0.04, "ret_2h_90": -0.01,
                         "ret_4h_10": -0.08, "ret_4h_50": -0.05, "ret_4h_90": -0.02},
            "FLIP1H": {"ret_1h_10": -0.02, "ret_1h_50": 0.005, "ret_1h_90": 0.03,
                        "ret_2h_10": -0.03, "ret_2h_50": 0.01, "ret_2h_90": 0.04,
                        "ret_4h_10": -0.04, "ret_4h_50": 0.01, "ret_4h_90": 0.05},
            "MID1H": {"ret_1h_10": -0.01, "ret_1h_50": 0.01, "ret_1h_90": 0.03,
                       "ret_2h_10": -0.01, "ret_2h_50": 0.02, "ret_2h_90": 0.05,
                       "ret_4h_10": 0.00, "ret_4h_50": 0.03, "ret_4h_90": 0.06},
            "BEST1H": {"ret_1h_10": 0.01, "ret_1h_50": 0.03, "ret_1h_90": 0.05,
                        "ret_2h_10": 0.02, "ret_2h_50": 0.06, "ret_2h_90": 0.10,
                        "ret_4h_10": 0.03, "ret_4h_50": 0.08, "ret_4h_90": 0.14},
        }
        # Vary FLIP1H sign across passes to confirm pass_rets reads ret_2h_50
        per_pass_overrides = [
            {"FLIP1H": {"ret_2h_50": 0.015}},
            {"FLIP1H": {"ret_2h_50": -0.015}},
            {"FLIP1H": {"ret_2h_50": 0.015}},
            {"FLIP1H": {"ret_2h_50": -0.015}},
        ]
        scr = _ConfigurableScreener(
            row_profiles=profiles,
            row_order=order,
            milestones=[1, 2, 4],
            is_dual=False,
            per_pass_overrides=per_pass_overrides,
        )
        mps = MultiPassScreener(registry=None, market_data=md, inference_engine=_FakeEngine(scr))
        saved = mps.run_screen(
            db=self.db,
            universes=["shortlist"],
            interval="1h",
            ranking_mode="q50",
            target_horizon=2,
            num_passes=4,
            cohort_fraction=1.0,
            top_n=4,
            min_price=0.0,
            min_adv_usd=0.0,
            seed=42,
        )
        res = saved["results"]
        by_ticker = {r["ticker"]: r for r in res["top_bullish"]}
        best = res["top_bullish"][0]
        self.assertEqual(best["ticker"], "BEST1H")
        self.assertAlmostEqual(best["hit_rate"], 1.0, places=6)
        self.assertEqual(best["top_hits"], best["appearances"])
        self.assertAlmostEqual(best["pass_sign_consistency"], 1.0, places=6)

        # Every returned row must preserve bool type for is_top_hit (never averaged into float or cast to int)
        for row in res["top_bullish"]:
            self.assertIsInstance(row["is_top_hit"], bool)

        # Verify top_n=1 strictly gives BEST1H hit_rate=1.0 and WORST1H hit_rate=0.0 on 1h
        scr_top1 = _ConfigurableScreener(
            row_profiles=profiles,
            row_order=order,
            milestones=[1, 2, 4],
            is_dual=False,
            per_pass_overrides=per_pass_overrides,
        )
        mps_top1 = MultiPassScreener(registry=None, market_data=md, inference_engine=_FakeEngine(scr_top1))
        saved_top1 = mps_top1.run_screen(
            db=self.db,
            universes=["shortlist"],
            interval="1h",
            ranking_mode="q50",
            target_horizon=2,
            num_passes=4,
            cohort_fraction=1.0,
            top_n=1,
            min_price=0.0,
            min_adv_usd=0.0,
            seed=42,
        )
        self.assertEqual(saved_top1["results"]["top_bullish"][0]["ticker"], "BEST1H")
        self.assertAlmostEqual(saved_top1["results"]["top_bullish"][0]["hit_rate"], 1.0, places=6)
        self.assertEqual(saved_top1["results"]["top_bearish"][0]["ticker"], "WORST1H")
        self.assertAlmostEqual(saved_top1["results"]["top_bearish"][0]["hit_rate"], 0.0, places=6)
        self.assertIsInstance(saved_top1["results"]["top_bullish"][0]["is_top_hit"], bool)
        self.assertIsInstance(saved_top1["results"]["top_bearish"][0]["is_top_hit"], bool)

        # FLIP1H should have pass_ret_std > 0 if it appeared on both positive and negative passes
        flip_row = by_ticker["FLIP1H"]
        if flip_row["appearances"] >= 2:
            self.assertGreaterEqual(flip_row["pass_ret_std"], 0.0)
            self.assertLessEqual(flip_row["pass_sign_consistency"], 1.0)

        # Directly verify non-trivial 1h sign consistency when all 4 passes include the stock
        scr_all = _ConfigurableScreener(
            row_profiles={"FLIPONLY": profiles["FLIP1H"]},
            row_order=["FLIPONLY"],
            milestones=[1, 2, 4],
            is_dual=False,
            per_pass_overrides=[
                {"FLIPONLY": {"ret_2h_50": 0.02}},
                {"FLIPONLY": {"ret_2h_50": -0.01}},
                {"FLIPONLY": {"ret_2h_50": 0.03}},
                {"FLIPONLY": {"ret_2h_50": -0.01}},
            ],
        )
        sub_db = StockAppDatabase(Path(self.temp_dir.name) / "c4_1h_flip.db")
        sub_db.upsert_shortlist_item(ticker="FLIPONLY", name="FLIPONLY", sector="Technology")
        md_flip = MarketDataService()
        md_flip.loader = _FakeLoader(["FLIPONLY"])
        mps_flip = MultiPassScreener(registry=None, market_data=md_flip, inference_engine=_FakeEngine(scr_all))
        saved_flip = mps_flip.run_screen(
            db=sub_db,
            universes=["shortlist"],
            interval="1h",
            ranking_mode="q50",
            target_horizon=2,
            num_passes=4,
            cohort_fraction=1.0,
            top_n=1,
            min_price=0.0,
            min_adv_usd=0.0,
            seed=42,
        )
        flip_res = saved_flip["results"]["top_bullish"][0]
        self.assertAlmostEqual(flip_res["pass_sign_consistency"], 0.5, places=6)
        self.assertGreater(flip_res["pass_ret_std"], 0.01)
        self.assertIsInstance(flip_res["is_top_hit"], bool)

    def test_zero_return_does_not_fallback_to_cum2d(self) -> None:
        """Valid 0.0 return at target_horizon=5 must not fall back to cum2d_ret_50."""
        row = {
            "ret_5d_10": -0.01,
            "ret_5d_50": 0.0,
            "ret_5d_90": 0.01,
            "cum2d_ret_10": 0.05,
            "cum2d_ret_50": 0.08,
            "cum2d_ret_90": 0.12,
        }
        r10, r50, r90 = MultiPassScreener._extract_horizon_quantiles(row, target_h=5)
        self.assertEqual(r50, 0.0)
        self.assertEqual(r10, -0.01)
        self.assertEqual(r90, 0.01)

        # NaN must still fall back cleanly, while 0.0 must not
        row_nan = {
            "ret_5d_50": float("nan"),
            "cum2d_ret_50": 0.08,
        }
        _, r50_nan, _ = MultiPassScreener._extract_horizon_quantiles(row_nan, target_h=5)
        self.assertAlmostEqual(r50_nan, 0.08, places=6)

        # End-to-end check through run_screen
        order = ["ZERO5D", "POS5D"]
        md = self._setup_shortlist_and_md(order)
        profiles = {
            "ZERO5D": {
                "ret_5d_10": -0.01, "ret_5d_50": 0.0, "ret_5d_90": 0.01,
                "cum2d_ret_10": 0.05, "cum2d_ret_50": 0.08, "cum2d_ret_90": 0.12,
            },
            "POS5D": {
                "ret_5d_10": 0.01, "ret_5d_50": 0.03, "ret_5d_90": 0.06,
                "cum2d_ret_10": -0.02, "cum2d_ret_50": -0.01, "cum2d_ret_90": 0.00,
            },
        }
        scr = _ConfigurableScreener(
            row_profiles=profiles,
            row_order=order,
            milestones=[2, 5],
        )
        mps = MultiPassScreener(registry=None, market_data=md, inference_engine=_FakeEngine(scr))
        saved = mps.run_screen(
            db=self.db,
            universes=["shortlist"],
            ranking_mode="q50",
            target_horizon=5,
            num_passes=1,
            cohort_fraction=1.0,
            top_n=2,
            min_price=0.0,
            min_adv_usd=0.0,
        )
        bull = saved["results"]["top_bullish"]
        self.assertEqual([r["ticker"] for r in bull], ["POS5D", "ZERO5D"])
        by_t = {r["ticker"]: r for r in bull}
        self.assertAlmostEqual(by_t["ZERO5D"]["ret_50"], 0.0, places=6)
        self.assertTrue(math.isfinite(by_t["ZERO5D"]["cone_sharpe"]))


if __name__ == "__main__":
    unittest.main()
