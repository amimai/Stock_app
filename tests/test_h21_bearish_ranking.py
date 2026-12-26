"""Unit tests for H21 (bearish convexity & volatility ranking) and H25 (7-quantile win_prob in MultiPassScreener)."""

from __future__ import annotations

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
from stock_app.optimizer import interpolate_win_probability


def _make_dummy_ohlcv(periods: int = 70) -> pd.DataFrame:
    idx = pd.bdate_range("2026-06-01", periods=periods)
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
        return self.screener, Path("/tmp/mock_h21.pt"), "mock_h21"


class _ConfigurableScreener:
    def __init__(self, profiles: Dict[str, Dict[str, Any]], row_order: List[str], milestones: List[int] | None = None) -> None:
        self.device = torch.device("cpu")
        self.model = torch.nn.Linear(4, 2)
        self.hp = {"milestones": milestones or [1, 2], "market_context_size": 4}
        self.quantiles = [0.1, 0.5, 0.9]
        self.lookback = 60
        self.is_dual = False
        self.profiles = profiles
        self.row_order = row_order

    def screen(self, tickers: List[str], **kwargs: Any) -> pd.DataFrame:
        tset = {str(t).upper().strip() for t in tickers}
        ordered = [t for t in self.row_order if t in tset]
        rows = []
        for t in ordered:
            base = {
                "ticker": t,
                "name": t,
                "sector": "Technology",
                "universe": "shortlist",
                "is_index": False,
                "last_date": "2026-11-20",
                "last_close": 100.0,
            }
            base.update(self.profiles[t])
            rows.append(base)
        return pd.DataFrame(rows)


class TestH21BearishRankingAndH25WinProb(unittest.TestCase):
    """Tests for H21 bearish convexity/volatility ranking and H25 7-quantile win probability."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self.temp_dir.name) / "h21_test.db")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _run(
        self,
        profiles: Dict[str, Dict[str, Any]],
        order: List[str],
        ranking_mode: str,
        top_n: int = 10,
        milestones: Optional[List[int]] = None,
        target_horizon: int = 2,
    ) -> Dict[str, Any]:
        sub_db = StockAppDatabase(
            Path(self.temp_dir.name) / f"h21_{ranking_mode}_{'_'.join(order)}.db"
        )
        for t in order:
            sub_db.upsert_shortlist_item(ticker=t, name=t, sector="Technology")
        md = MarketDataService(data_dir=Path(self.temp_dir.name))
        md.loader = _FakeLoader(order)
        scr = _ConfigurableScreener(profiles=profiles, row_order=order, milestones=milestones)
        mps = MultiPassScreener(registry=None, market_data=md, inference_engine=_FakeEngine(scr))
        return mps.run_screen(
            db=sub_db,
            universes=["shortlist"],
            ranking_mode=ranking_mode,
            target_horizon=target_horizon,
            num_passes=1,
            cohort_fraction=1.0,
            top_n=top_n,
            min_price=0.0,
            min_adv_usd=0.0,
        )["results"]

    def test_bearish_convexity_ranks_by_downside_skew_and_drop_magnitude(self) -> None:
        """top_bearish in convexity mode orders by (-ret_50)*clamp(down_skew,0,3) regardless of input order."""
        # A: r10=-0.12, r50=-0.04, r90=-0.02 -> down_skew=0.08/0.02=4.0 (cap 3.0) -> bear_conv=0.12
        # C: r10=-0.04, r50=-0.02, r90=-0.01 -> down_skew=0.02/0.01=2.0 -> bear_conv=0.04
        # B: r10=-0.06, r50=-0.04, r90=0.04  -> down_skew=0.02/0.08=0.25 -> bear_conv=0.01
        # BULL: r10=0.03, r50=0.05, r90=0.15 -> bull_conv=0.15, bear_conv=0.0
        profiles = {
            "A": {"ret_2d_10": -0.12, "ret_2d_50": -0.04, "ret_2d_90": -0.02},
            "B": {"ret_2d_10": -0.06, "ret_2d_50": -0.04, "ret_2d_90": 0.04},
            "C": {"ret_2d_10": -0.04, "ret_2d_50": -0.02, "ret_2d_90": -0.01},
            "BULL": {"ret_2d_10": 0.03, "ret_2d_50": 0.05, "ret_2d_90": 0.15},
        }
        for order in (["BULL", "B", "C", "A"], ["A", "C", "B", "BULL"], ["B", "BULL", "A", "C"]):
            with self.subTest(order=order):
                res = self._run(profiles, order, ranking_mode="convexity", top_n=4)
                bear_tickers = [r["ticker"] for r in res["top_bearish"]]
                self.assertEqual(bear_tickers[:3], ["A", "C", "B"])
                self.assertEqual(res["top_bullish"][0]["ticker"], "BULL")
                # Check persisted fields
                by_t = {r["ticker"]: r for r in res["top_bearish"]}
                self.assertAlmostEqual(by_t["A"]["bearish_convexity_score"], 0.12, places=6)
                self.assertAlmostEqual(by_t["C"]["bearish_convexity_score"], 0.04, places=6)
                self.assertAlmostEqual(by_t["B"]["bearish_convexity_score"], 0.01, places=6)

    def test_bearish_convexity_direct_rank_candidates_fallback(self) -> None:
        """Direct rank_candidates handles down_skew, ret_10/ret_90, skew reciprocal, and all-positive tie-break."""
        # 1. Raw dicts with only ret_10/ret_50/ret_90
        raw = [
            {"ticker": "WEAK", "ret_50": -0.04, "ret_10": -0.06, "ret_90": 0.04},
            {"ticker": "STRONG", "ret_50": -0.04, "ret_10": -0.12, "ret_90": -0.02},
        ]
        for kwargs in ({"ascending": True}, {"direction": "bear"}):
            ranked = MultiPassScreener.rank_candidates(raw, ranking_mode="convexity", **kwargs)
            self.assertEqual([r["ticker"] for r in ranked], ["STRONG", "WEAK"])

        # 2. Reciprocal skew fallback (no down_skew, no ret_10/ret_90)
        raw_skew = [
            {"ticker": "HIGH_UP_SKEW", "ret_50": -0.04, "skew": 4.0},   # d_skew = 0.25 -> 0.01
            {"ticker": "LOW_UP_SKEW", "ret_50": -0.04, "skew": 0.5},    # d_skew = 2.0  -> 0.08
        ]
        ranked_skew = MultiPassScreener.rank_candidates(raw_skew, ranking_mode="convexity", direction="bear")
        self.assertEqual([r["ticker"] for r in ranked_skew], ["LOW_UP_SKEW", "HIGH_UP_SKEW"])

        # 3. All-positive edge case tie-breaks by -r50 (least bullish first)
        all_pos = [
            {"ticker": "VERY_BULL", "ret_50": 0.09, "down_skew": 1.0},
            {"ticker": "MILD_BULL", "ret_50": 0.01, "down_skew": 1.0},
            {"ticker": "MID_BULL", "ret_50": 0.04, "down_skew": 1.0},
        ]
        ranked_pos = MultiPassScreener.rank_candidates(all_pos, ranking_mode="convexity", ascending=True)
        self.assertEqual([r["ticker"] for r in ranked_pos], ["MILD_BULL", "MID_BULL", "VERY_BULL"])

    def test_bearish_volatility_picks_high_vol_bearish_not_lowest_vol(self) -> None:
        """top_bearish in volatility mode picks high-vol bearish stocks first, never tight-spread bullish stocks."""
        profiles = {
            "LOVOLBULL": {"ret_2d_10": 0.005, "ret_2d_50": 0.01, "ret_2d_90": 0.015},   # sp=0.01
            "HIVOLBULL": {"ret_2d_10": -0.10, "ret_2d_50": 0.05, "ret_2d_90": 0.20},   # sp=0.30
            "LOVOLBEAR": {"ret_2d_10": -0.065, "ret_2d_50": -0.05, "ret_2d_90": -0.035},# sp=0.03
            "HIVOLBEAR": {"ret_2d_10": -0.155, "ret_2d_50": -0.03, "ret_2d_90": 0.095},# sp=0.25
        }
        order = ["LOVOLBULL", "LOVOLBEAR", "HIVOLBULL", "HIVOLBEAR"]
        res = self._run(profiles, order, ranking_mode="volatility", top_n=4)

        bear_tickers = [r["ticker"] for r in res["top_bearish"]]
        self.assertEqual(bear_tickers[0], "HIVOLBEAR")
        self.assertEqual(bear_tickers[1], "LOVOLBEAR")
        # Bullish & volatility lists still pick HIVOLBULL (sp=0.30) first
        self.assertEqual(res["top_bullish"][0]["ticker"], "HIVOLBULL")
        self.assertEqual(res["top_volatility"][0]["ticker"], "HIVOLBULL")

    def test_bearish_volatility_all_bullish_fallback(self) -> None:
        """When all stocks have ret_50 >= 0, top_bearish picks least-bullish first, tie-breaking by higher sp80."""
        candidates = [
            {"ticker": "TIGHT_LOW", "ret_50": 0.01, "spread_80": 0.02},
            {"ticker": "WIDE_LOW", "ret_50": 0.01, "spread_80": 0.15},
            {"ticker": "HIGH_BULL", "ret_50": 0.08, "spread_80": 0.30},
        ]
        ranked = MultiPassScreener.rank_candidates(candidates, ranking_mode="volatility", direction="bear")
        self.assertEqual([r["ticker"] for r in ranked], ["WIDE_LOW", "TIGHT_LOW", "HIGH_BULL"])

    def test_other_modes_unchanged_for_bull_and_bear(self) -> None:
        """q50, cone_sharpe, win_prob, intraday_0d preserve exact bull & bear rankings."""
        cands = [
            {"ticker": "BEAR", "ret_50": -0.05, "spread_80": 0.05, "p_win": 0.15, "ret_0d_50": -0.03},
            {"ticker": "MID", "ret_50": 0.00, "spread_80": 0.05, "p_win": 0.50, "ret_0d_50": 0.00},
            {"ticker": "BULL", "ret_50": 0.05, "spread_80": 0.05, "p_win": 0.85, "ret_0d_50": 0.03},
        ]
        for mode in ("q50", "cone_sharpe", "win_prob", "intraday_0d"):
            bull = MultiPassScreener.rank_candidates(cands, ranking_mode=mode, ascending=False)
            bear = MultiPassScreener.rank_candidates(cands, ranking_mode=mode, ascending=True, direction="bear")
            self.assertEqual([r["ticker"] for r in bull], ["BULL", "MID", "BEAR"])
            self.assertEqual([r["ticker"] for r in bear], ["BEAR", "MID", "BULL"])

    def test_h25_seven_quantile_win_prob_in_compute_horizon_ranking_features(self) -> None:
        """_compute_horizon_ranking_features uses all 7 quantiles when present, falling back to 3 quantiles."""
        row_7q = {
            "ret_2d_05": -0.005,
            "ret_2d_10": 0.010,
            "ret_2d_25": 0.025,
            "ret_2d_50": 0.040,
            "ret_2d_75": 0.060,
            "ret_2d_90": 0.080,
            "ret_2d_95": 0.100,
        }
        feats_7q = MultiPassScreener._compute_horizon_ranking_features(row_7q, target_h=2)
        expected_7q = float(
            interpolate_win_probability(
                [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
                np.array([-0.005, 0.010, 0.025, 0.040, 0.060, 0.080, 0.100], dtype=np.float64),
            )
        )
        self.assertAlmostEqual(feats_7q["p_win"], expected_7q, places=10)
        self.assertAlmostEqual(feats_7q["win_prob"], expected_7q, places=10)
        # Verify 7q differs from old 3q-only result (0.9333... vs ~0.99)
        expected_3q = float(
            interpolate_win_probability(
                [0.10, 0.50, 0.90],
                np.array([0.010, 0.040, 0.080], dtype=np.float64),
            )
        )
        self.assertNotAlmostEqual(feats_7q["p_win"], expected_3q, places=2)

        # 3-quantile fallback row
        row_3q = {"ret_2d_10": 0.010, "ret_2d_50": 0.040, "ret_2d_90": 0.080}
        feats_3q = MultiPassScreener._compute_horizon_ranking_features(row_3q, target_h=2)
        self.assertAlmostEqual(feats_3q["p_win"], expected_3q, places=10)


if __name__ == "__main__":
    unittest.main()
