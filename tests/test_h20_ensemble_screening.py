"""Unit tests for H20: Multi-pass ensemble ticker union, index-safe sign agreement, pure 1h resolution, and blended derived columns."""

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


def _make_dummy_ohlcv(periods: int = 70, close_val: float = 100.0) -> pd.DataFrame:
    idx = pd.bdate_range("2026-06-01", periods=periods)
    return pd.DataFrame(
        {
            "Open": np.full(periods, close_val),
            "High": np.full(periods, close_val * 1.01),
            "Low": np.full(periods, close_val * 0.99),
            "Close": np.full(periods, close_val),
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


class _RecordingMarketData(MarketDataService):
    def __init__(self, data_dir: Path, tickers: List[str]) -> None:
        super().__init__(data_dir=data_dir)
        self.loader = _FakeLoader(tickers)
        self.refresh_calls: List[str] = []

    def update_cached_data(self, tickers: List[str], interval: str = "1d", force_refresh: bool = False) -> Any:
        self.refresh_calls.append(interval)
        return {}


class _RecordingScreener:
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        milestones: List[int],
        is_dual: bool = False,
        hp_extra: Optional[Dict[str, Any]] = None,
        oom_once: bool = False,
    ) -> None:
        self.device = torch.device("cpu")
        self.model = torch.nn.Linear(4, 2)
        self.hp: Dict[str, Any] = {"milestones": list(milestones), "market_context_size": 4}
        if hp_extra:
            self.hp.update(hp_extra)
        self.quantiles = [0.1, 0.5, 0.9]
        self.lookback = 60
        self.is_dual = is_dual
        self._rows = list(rows)
        self.observed_intervals: List[str] = []
        self._oom_once = oom_once

    def screen(self, tickers: List[str], interval: str = "1d", **kwargs: Any) -> pd.DataFrame:
        self.observed_intervals.append(interval)
        if self._oom_once:
            self._oom_once = False
            raise RuntimeError("CUDA out of memory")
        tset = {str(t).upper().strip() for t in tickers}
        filtered = [dict(r) for r in self._rows if str(r["ticker"]).upper().strip() in tset]
        return pd.DataFrame(filtered)


class _MultiEngine:
    def __init__(self, screeners: Dict[str, Any]) -> None:
        self.device = torch.device("cpu")
        self.inference_lock = threading.RLock()
        self._screeners = screeners
        self.oom_switched = False

    def switch_to_cpu_on_oom(self) -> None:
        self.oom_switched = True
        self.device = torch.device("cpu")

    def resolve_screener_and_run_id(
        self, model_run: Optional[str] = None, active_run_id: str = "default"
    ) -> tuple[Any, Path, str]:
        key = model_run if model_run in self._screeners else next(iter(self._screeners))
        return self._screeners[key], Path(f"/tmp/{key}.pt"), key


class TestH20EnsembleScreening(unittest.TestCase):
    """Regression tests for H20 multi-pass ensemble blending & pure 1h resolution."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self.temp_dir.name) / "h20_test.db")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _setup_md(self, tickers: List[str]) -> _RecordingMarketData:
        for t in tickers:
            self.db.upsert_shortlist_item(ticker=t, name=t, sector="Technology")
        return _RecordingMarketData(Path(self.temp_dir.name), tickers)

    def test_non_member_0_ticker_retention_homogeneous(self) -> None:
        """Member 1-only ticker CCC is retained with its metadata and normalized weight 1.0."""
        md = self._setup_md(["AAA", "BBB", "CCC"])
        m0 = _RecordingScreener(
            rows=[
                {"ticker": "AAA", "name": "Alpha", "sector": "Tech", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-20", "last_close": 100.0,
                 "ret_2d_10": 0.01, "ret_2d_50": 0.04, "ret_2d_90": 0.07},
                {"ticker": "BBB", "name": "Beta", "sector": "Tech", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-20", "last_close": 50.0,
                 "ret_2d_10": 0.00, "ret_2d_50": 0.02, "ret_2d_90": 0.04},
            ],
            milestones=[1, 2],
        )
        m1 = _RecordingScreener(
            rows=[
                {"ticker": "BBB", "name": "Beta", "sector": "Tech", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-20", "last_close": 50.0,
                 "ret_2d_10": 0.02, "ret_2d_50": 0.06, "ret_2d_90": 0.10},
                {"ticker": "CCC", "name": "GammaCorp", "sector": "Healthcare", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-20", "last_close": 75.0,
                 "ret_2d_10": 0.03, "ret_2d_50": 0.09, "ret_2d_90": 0.15},
            ],
            milestones=[1, 2],
        )
        mps = MultiPassScreener(registry=None, market_data=md, inference_engine=_MultiEngine({"m0": m0, "m1": m1}))
        saved = mps.run_screen(
            db=self.db, universes=["shortlist"], target_horizon=2,
            num_passes=1, cohort_fraction=1.0, top_n=10, min_price=0.0, min_adv_usd=0.0,
            ensemble_members=[{"run_id": "m0", "weight": 0.5}, {"run_id": "m1", "weight": 0.5}],
        )
        by_t = {r["ticker"]: r for r in saved["results"]["top_bullish"]}
        self.assertEqual(set(by_t.keys()), {"AAA", "BBB", "CCC"})
        ccc = by_t["CCC"]
        self.assertEqual(ccc["name"], "GammaCorp")
        self.assertEqual(ccc["sector"], "Healthcare")
        self.assertAlmostEqual(ccc["last_close"], 75.0, places=5)
        # Normalized weight 1.0 -> exact Member 1 return (0.09, not halved to 0.045)
        self.assertAlmostEqual(ccc["ret_2d_50"], 0.09, places=6)
        self.assertAlmostEqual(by_t["BBB"]["ret_2d_50"], 0.04, places=6)

    def test_non_member_0_ticker_retention_mixed_dual_and_1d(self) -> None:
        """In mixed dual + 1d ensemble, 1d-only ticker NO_1H is preserved unshifted while AAPL is rebased."""
        md = self._setup_md(["AAPL", "NO1H"])
        m_dual = _RecordingScreener(
            rows=[
                {"ticker": "AAPL", "name": "Apple", "sector": "Tech", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-20T16:30:00Z", "last_close": 105.0,
                 "rem_session_frac": 0.6,
                 "ret_0d_10": -0.01, "ret_0d_50": 0.01, "ret_0d_90": 0.03,
                 "ret_1d_10": 0.00, "ret_1d_50": 0.02, "ret_1d_90": 0.04,
                 "ret_2d_10": 0.01, "ret_2d_50": 0.04, "ret_2d_90": 0.07},
            ],
            milestones=[0, 1, 2],
            is_dual=True,
        )
        m_1d = _RecordingScreener(
            rows=[
                {"ticker": "AAPL", "name": "Apple", "sector": "Tech", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-19", "last_close": 100.0,
                 "ret_1d_10": 0.05, "ret_1d_50": 0.08, "ret_1d_90": 0.11,
                 "ret_2d_10": 0.09, "ret_2d_50": 0.12, "ret_2d_90": 0.15},
                {"ticker": "NO1H", "name": "DailyOnly", "sector": "Energy", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-19", "last_close": 42.0,
                 "ret_1d_10": 0.01, "ret_1d_50": 0.03, "ret_1d_90": 0.05,
                 "ret_2d_10": 0.02, "ret_2d_50": 0.06, "ret_2d_90": 0.10},
            ],
            milestones=[1, 2],
            is_dual=False,
        )
        mps = MultiPassScreener(
            registry=None, market_data=md,
            inference_engine=_MultiEngine({"m_dual": m_dual, "m_1d": m_1d}),
        )
        saved = mps.run_screen(
            db=self.db, universes=["shortlist"], target_horizon=1,
            num_passes=1, cohort_fraction=1.0, top_n=10, min_price=0.0, min_adv_usd=0.0,
            ensemble_members=[{"run_id": "m_dual", "weight": 0.5}, {"run_id": "m_1d", "weight": 0.5}],
        )
        by_t = {r["ticker"]: r for r in saved["results"]["top_bullish"]}
        self.assertIn("AAPL", by_t)
        self.assertIn("NO1H", by_t)

        # AAPL rebased onto live_close = 105.0
        delta = math.log(105.0 / 100.0)
        self.assertAlmostEqual(by_t["AAPL"]["last_close"], 105.0, places=5)
        self.assertAlmostEqual(by_t["AAPL"]["ret_1d_50"], 0.5 * 0.02 + 0.5 * (0.12 - delta), places=5)

        # NO1H preserved unshifted with 1d metadata and exact 1d returns
        no_1h = by_t["NO1H"]
        self.assertEqual(no_1h["name"], "DailyOnly")
        self.assertAlmostEqual(no_1h["last_close"], 42.0, places=5)
        self.assertAlmostEqual(no_1h["ret_1d_50"], 0.03, places=6)
        self.assertAlmostEqual(no_1h["ret_2d_50"], 0.06, places=6)

    def test_ensemble_sign_agreement_index_alignment_and_nan_handling(self) -> None:
        """Sign agreement & median std stay aligned across reordered indices and exclude NaN members."""
        md = self._setup_md(["ZZZ", "AAA", "MMM", "NOREF"])
        m0 = _RecordingScreener(
            rows=[
                # Reverse alpha order: ZZZ then AAA
                {"ticker": "ZZZ", "name": "ZZZ", "sector": "Tech", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-20", "last_close": 100.0,
                 "ret_2d_10": 0.02, "ret_2d_50": 0.05, "ret_2d_90": 0.08},
                {"ticker": "AAA", "name": "AAA", "sector": "Tech", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-20", "last_close": 100.0,
                 "ret_2d_10": 0.02, "ret_2d_50": 0.05, "ret_2d_90": 0.08},
            ],
            milestones=[1, 2],
        )
        m1 = _RecordingScreener(
            rows=[
                # Different order + extra ticker MMM
                {"ticker": "AAA", "name": "AAA", "sector": "Tech", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-20", "last_close": 100.0,
                 "ret_2d_10": -0.08, "ret_2d_50": -0.05, "ret_2d_90": -0.02},
                {"ticker": "ZZZ", "name": "ZZZ", "sector": "Tech", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-20", "last_close": 100.0,
                 "ret_2d_10": 0.02, "ret_2d_50": 0.05, "ret_2d_90": 0.08},
                {"ticker": "MMM", "name": "MMM", "sector": "Tech", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-20", "last_close": 100.0,
                 "ret_2d_10": 0.01, "ret_2d_50": 0.04, "ret_2d_90": 0.07},
            ],
            milestones=[1, 2],
        )
        # Third member covers NOREF without ret_2d_50 (only ret_1d_*) to test missing ref_col
        m2 = _RecordingScreener(
            rows=[
                {"ticker": "NOREF", "name": "NOREF", "sector": "Tech", "universe": "shortlist",
                 "is_index": False, "last_date": "2026-11-20", "last_close": 100.0,
                 "ret_1d_10": 0.01, "ret_1d_50": 0.02, "ret_1d_90": 0.03},
            ],
            milestones=[1],
        )
        mps = MultiPassScreener(
            registry=None, market_data=md,
            inference_engine=_MultiEngine({"m0": m0, "m1": m1, "m2": m2}),
        )
        saved = mps.run_screen(
            db=self.db, universes=["shortlist"], target_horizon=2,
            num_passes=1, cohort_fraction=1.0, top_n=10, min_price=0.0, min_adv_usd=0.0,
            ensemble_members=[
                {"run_id": "m0", "weight": 0.4},
                {"run_id": "m1", "weight": 0.4},
                {"run_id": "m2", "weight": 0.2},
            ],
        )
        by_t = {r["ticker"]: r for r in saved["results"]["top_bullish"]}
        # ZZZ: both +0.05 -> agreement=1.0, std=0.0
        self.assertAlmostEqual(by_t["ZZZ"]["ensemble_sign_agreement"], 1.0, places=6)
        self.assertAlmostEqual(by_t["ZZZ"]["ensemble_median_std"], 0.0, places=6)
        # AAA: +0.05 vs -0.05 -> agreement=0.5, std=0.05
        self.assertAlmostEqual(by_t["AAA"]["ensemble_sign_agreement"], 0.5, places=6)
        self.assertAlmostEqual(by_t["AAA"]["ensemble_median_std"], 0.05, places=6)
        # MMM: only m1 (+0.04), m0 is NaN -> agreement=1.0 (NOT 0.5!), std=0.0
        self.assertAlmostEqual(by_t["MMM"]["ensemble_sign_agreement"], 1.0, places=6)
        self.assertAlmostEqual(by_t["MMM"]["ensemble_median_std"], 0.0, places=6)
        # NOREF: no member has ret_2d_50 -> defaults cleanly to 1.0 / 0.0
        self.assertAlmostEqual(by_t["NOREF"]["ensemble_sign_agreement"], 1.0, places=6)
        self.assertAlmostEqual(by_t["NOREF"]["ensemble_median_std"], 0.0, places=6)

    def test_pure_1h_resolution_single_and_ensemble_including_oom_retry(self) -> None:
        """Pure 1h models use interval='1h', horizon_unit='h', refresh 'both', and keep 1h on ensemble & OOM retry."""
        md = self._setup_md(["NVDA"])
        row_1h = {
            "ticker": "NVDA", "name": "NVIDIA", "sector": "Tech", "universe": "shortlist",
            "is_index": False, "last_date": "2026-11-20T15:00:00Z", "last_close": 120.0,
            "ret_1h_10": -0.01, "ret_1h_50": 0.01, "ret_1h_90": 0.03,
            "ret_2h_10": -0.02, "ret_2h_50": 0.03, "ret_2h_90": 0.06,
            "ret_4h_10": -0.03, "ret_4h_50": 0.05, "ret_4h_90": 0.10,
        }
        # 1. Single pure-1h with interval="auto" and refresh_data=True
        scr_single = _RecordingScreener(
            rows=[row_1h], milestones=[1, 2, 4], is_dual=False, hp_extra={"interval": "1h"}
        )
        mps_single = MultiPassScreener(
            registry=None, market_data=md, inference_engine=_MultiEngine({"p1h": scr_single})
        )
        saved_single = mps_single.run_screen(
            db=self.db, universes=["shortlist"], interval="auto", target_horizon=2,
            num_passes=1, cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
            refresh_data=True,
        )
        self.assertEqual(scr_single.observed_intervals, ["1h"])
        self.assertEqual(saved_single["interval"], "1h")
        self.assertEqual(saved_single["horizon_unit"], "h")
        self.assertEqual(md.refresh_calls, ["both"])

        # 2. Two-member pure-1h ensemble with interval="auto" AND "1h" + simulated OOM retry on member 1
        for req_interval in ("auto", "1h"):
            with self.subTest(interval=req_interval):
                m0 = _RecordingScreener(
                    rows=[row_1h], milestones=[1, 2, 4], is_dual=False, hp_extra={"interval": "1h"}
                )
                row_1h_disagree = dict(row_1h, ret_2h_50=-0.03)
                m1 = _RecordingScreener(
                    rows=[row_1h_disagree], milestones=[1, 2, 4], is_dual=False,
                    hp_extra={"interval": "1h"}, oom_once=True,
                )
                eng = _MultiEngine({"m0": m0, "m1": m1})
                mps_ens = MultiPassScreener(registry=None, market_data=md, inference_engine=eng)
                saved_ens = mps_ens.run_screen(
                    db=self.db, universes=["shortlist"], interval=req_interval, target_horizon=2,
                    num_passes=1, cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
                    ensemble_members=[{"run_id": "m0", "weight": 0.5}, {"run_id": "m1", "weight": 0.5}],
                )
                self.assertEqual(m0.observed_intervals, ["1h"])
                # m1 failed once with OOM and retried -> both attempts must use "1h"
                self.assertEqual(m1.observed_intervals, ["1h", "1h"])
                self.assertTrue(eng.oom_switched)
                self.assertEqual(saved_ens["horizon_unit"], "h")
                # ref_col must have selected ret_2h_50 (+0.03 vs -0.03 -> agreement=0.5, NOT ret_1h_10 where both are -0.01)
                nvda = saved_ens["results"]["top_bullish"][0]
                self.assertAlmostEqual(nvda["ensemble_sign_agreement"], 0.5, places=6)
                self.assertAlmostEqual(nvda["ensemble_median_std"], 0.03, places=6)

    def test_blended_per_milestone_prices_and_spreads_recomputed(self) -> None:
        """Stale member-0 price_3d_50/price_5d_50/spread_2d are stripped and recomputed from blended returns."""
        md = self._setup_md(["AAPL"])
        m0 = _RecordingScreener(
            rows=[
                {
                    "ticker": "AAPL", "name": "Apple", "sector": "Tech", "universe": "shortlist",
                    "is_index": False, "last_date": "2026-11-20", "last_close": 100.0,
                    "ret_1d_10": 0.00, "ret_1d_50": 0.01, "ret_1d_90": 0.02,
                    "ret_2d_10": 0.00, "ret_2d_50": 0.02, "ret_2d_90": 0.04,
                    "ret_3d_10": 0.01, "ret_3d_50": 0.03, "ret_3d_90": 0.05,
                    "ret_5d_10": 0.02, "ret_5d_50": 0.05, "ret_5d_90": 0.08,
                    "price_3d_50": 999.0, "price_5d_50": 888.0, "spread_2d": 0.99,
                }
            ],
            milestones=[1, 2, 3, 5],
        )
        m1 = _RecordingScreener(
            rows=[
                {
                    "ticker": "AAPL", "name": "Apple", "sector": "Tech", "universe": "shortlist",
                    "is_index": False, "last_date": "2026-11-20", "last_close": 100.0,
                    "ret_1d_10": 0.02, "ret_1d_50": 0.03, "ret_1d_90": 0.06,
                    "ret_2d_10": 0.02, "ret_2d_50": 0.06, "ret_2d_90": 0.10,
                    "ret_3d_10": 0.03, "ret_3d_50": 0.07, "ret_3d_90": 0.11,
                    "ret_5d_10": 0.04, "ret_5d_50": 0.09, "ret_5d_90": 0.14,
                    "price_3d_50": 777.0, "price_5d_50": 666.0, "spread_2d": 0.88,
                }
            ],
            milestones=[1, 2, 3, 5],
        )
        mps = MultiPassScreener(
            registry=None, market_data=md, inference_engine=_MultiEngine({"m0": m0, "m1": m1})
        )
        saved = mps.run_screen(
            db=self.db, universes=["shortlist"], target_horizon=2,
            num_passes=1, cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
            ensemble_members=[{"run_id": "m0", "weight": 0.5}, {"run_id": "m1", "weight": 0.5}],
        )
        row = saved["results"]["top_bullish"][0]
        # Blended ret_2d_10=0.01, ret_2d_90=0.07 -> spread_2d=0.06
        self.assertAlmostEqual(row["spread_2d"], 0.06, places=5)
        # Blended ret_3d_50=0.05 -> price_3d_50 = round(100 * exp(0.05), 4)
        self.assertIsNotNone(row["price_3d_50"])
        self.assertAlmostEqual(row["price_3d_50"], round(100.0 * math.exp(0.05), 4), places=3)
        # Blended ret_5d_50=0.07 -> price_5d_50 = round(100 * exp(0.07), 4)
        self.assertIsNotNone(row["price_5d_50"])
        self.assertAlmostEqual(row["price_5d_50"], round(100.0 * math.exp(0.07), 4), places=3)

    def test_ensemble_indexes_and_macro_recompute_derived_metrics(self) -> None:
        md = self._setup_md(["AAPL", "SPY"])
        m0 = _RecordingScreener(
            rows=[
                {
                    "ticker": "AAPL", "name": "Apple", "sector": "Tech", "universe": "shortlist",
                    "is_index": False, "last_date": "2026-11-20", "last_close": 100.0,
                    "ret_1d_10": 0.0, "ret_1d_50": 0.01, "ret_1d_90": 0.02,
                    "ret_2d_10": 0.0, "ret_2d_50": 0.02, "ret_2d_90": 0.04,
                },
                {
                    "ticker": "SPY", "name": "SPDR S&P 500", "sector": "Index", "universe": "indexes",
                    "is_index": True, "last_date": "2026-11-20", "last_close": 500.0,
                    "ret_1d_10": -0.01, "ret_1d_50": 0.01, "ret_1d_90": 0.03,
                    "ret_2d_10": -0.02, "ret_2d_50": 0.02, "ret_2d_90": 0.06,
                    "price_10": 1.0, "price_50": 1.0, "price_90": 1.0,
                    "volatility_spread": 0.99, "win_prob": 0.01, "cone_sharpe": 99.0, "conviction_score": 1.0,
                },
            ],
            milestones=[1, 2],
        )
        m1 = _RecordingScreener(
            rows=[
                {
                    "ticker": "AAPL", "name": "Apple", "sector": "Tech", "universe": "shortlist",
                    "is_index": False, "last_date": "2026-11-20", "last_close": 100.0,
                    "ret_1d_10": 0.01, "ret_1d_50": 0.02, "ret_1d_90": 0.03,
                    "ret_2d_10": 0.02, "ret_2d_50": 0.04, "ret_2d_90": 0.06,
                },
                {
                    "ticker": "SPY", "name": "SPDR S&P 500", "sector": "Index", "universe": "indexes",
                    "is_index": True, "last_date": "2026-11-20", "last_close": 500.0,
                    "ret_1d_10": 0.01, "ret_1d_50": 0.03, "ret_1d_90": 0.05,
                    "ret_2d_10": 0.02, "ret_2d_50": 0.06, "ret_2d_90": 0.10,
                    "price_10": 2.0, "price_50": 2.0, "price_90": 2.0,
                    "volatility_spread": 0.88, "win_prob": 0.02, "cone_sharpe": 88.0, "conviction_score": 2.0,
                },
            ],
            milestones=[1, 2],
        )
        mps = MultiPassScreener(
            registry=None, market_data=md, inference_engine=_MultiEngine({"m0": m0, "m1": m1})
        )
        saved = mps.run_screen(
            db=self.db, universes=["shortlist"], target_horizon=2,
            num_passes=1, cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
            ensemble_members=[{"run_id": "m0", "weight": 0.5}, {"run_id": "m1", "weight": 0.5}],
        )
        indexes = saved["results"]["indexes"]
        self.assertEqual(len(indexes), 1)
        spy = indexes[0]
        # Blended ret_2d_10=0.00, ret_2d_50=0.04, ret_2d_90=0.08 -> spread_80=0.08
        self.assertAlmostEqual(spy["volatility_spread"], 0.08, places=5)
        self.assertAlmostEqual(spy["spread_80"], 0.08, places=5)
        self.assertAlmostEqual(spy["price_50"], round(500.0 * math.exp(0.04), 4), places=3)
        self.assertIsNotNone(spy["win_prob"])
        self.assertGreater(spy["win_prob"], 0.5)
        self.assertIsNotNone(spy["cone_sharpe"])
        self.assertAlmostEqual(spy["cone_sharpe"], 0.04 / 0.08, places=4)
        self.assertIsNotNone(spy["conviction_score"])
        self.assertGreater(spy["conviction_score"], 0.0)
        self.assertEqual(spy["term_aligned"], "bull_aligned")


if __name__ == "__main__":
    unittest.main()
