"""Unit tests for H19 (dual_1d_1h horizon_unit="d" & resolution="dual_1d_1h") and H1 (target_horizon parsing) in MultiPassScreener."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
from typing import Any, Dict, List, Optional
import unittest

import numpy as np
import pandas as pd
import torch

from stock_app.cones import enrich_prediction_with_realized
from stock_app.db import StockAppDatabase
from stock_app.market_data import MarketDataService
from stock_app.multi_pass_screener import MultiPassScreener


def _make_daily_ohlcv(start: str = "2026-06-01", periods: int = 90) -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=periods)
    closes = 100.0 * np.exp(np.linspace(0.0, 0.08, periods))
    return pd.DataFrame(
        {
            "Open": closes * 0.998,
            "High": closes * 1.005,
            "Low": closes * 0.995,
            "Close": closes,
            "Volume": np.full(periods, 2_000_000.0),
        },
        index=idx,
    )


class _FakeLoader:
    def __init__(self, tickers: List[str], df_1d: pd.DataFrame) -> None:
        self._tickers = list(tickers)
        self._df_1d = df_1d

    def list_stored_tickers(self, interval: str = "1d") -> List[str]:
        return list(self._tickers)

    def load(self, ticker: str, interval: str = "1d", auto_fetch: bool = False) -> pd.DataFrame:
        return self._df_1d


class _RecordingScreener:
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        milestones: List[int],
        is_dual: bool = False,
        hp_extra: Optional[Dict[str, Any]] = None,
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

    def screen(self, tickers: List[str], interval: str = "1d", **kwargs: Any) -> pd.DataFrame:
        self.observed_intervals.append(interval)
        tset = {str(t).upper().strip() for t in tickers}
        filtered = [dict(r) for r in self._rows if str(r["ticker"]).upper().strip() in tset]
        return pd.DataFrame(filtered)


class _FakeEngine:
    def __init__(self, screeners: Dict[str, Any], default_key: str) -> None:
        self.device = torch.device("cpu")
        self.inference_lock = threading.RLock()
        self._screeners = screeners
        self._default_key = default_key

    def resolve_screener_and_run_id(
        self, model_run: Optional[str] = None, active_run_id: str = "default"
    ) -> tuple[Any, Path, str]:
        key = model_run if model_run in self._screeners else self._default_key
        return self._screeners[key], Path(f"/tmp/{key}.pt"), key


class TestH19DualHorizonUnit(unittest.TestCase):
    """Verify dual_1d_1h models emit horizon_unit='d', resolution='dual_1d_1h', and daily cones."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self.temp_dir.name) / "h19_test.db")
        self.df_1d = _make_daily_ohlcv(start="2026-06-01", periods=100)
        # Anchor at bar 65 so T+1..T+20 all have realized future bars in df_1d
        self.anchor_idx = 65
        self.anchor_date_str = self.df_1d.index[self.anchor_idx].strftime("%Y-%m-%d")
        self.anchor_ts_str = f"{self.anchor_date_str}T15:30:00Z"
        self.anchor_close = float(self.df_1d["Close"].iloc[self.anchor_idx])

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _make_dual_row(self, ticker: str = "AAPL") -> Dict[str, Any]:
        return {
            "ticker": ticker,
            "name": ticker,
            "sector": "Technology",
            "universe": "shortlist",
            "is_index": False,
            "last_date": self.anchor_ts_str,
            "last_close": self.anchor_close,
            "rem_session_frac": 0.5,
            "ret_0d_10": -0.005, "ret_0d_50": 0.004, "ret_0d_90": 0.012,
            "ret_1d_10": -0.01, "ret_1d_50": 0.015, "ret_1d_90": 0.04,
            "ret_2d_10": -0.02, "ret_2d_50": 0.025, "ret_2d_90": 0.06,
            "ret_5d_10": -0.03, "ret_5d_50": 0.045, "ret_5d_90": 0.10,
            "ret_10d_10": -0.04, "ret_10d_50": 0.060, "ret_10d_90": 0.14,
            "ret_20d_10": -0.05, "ret_20d_50": 0.090, "ret_20d_90": 0.20,
        }

    def _setup_md(self, tickers: List[str]) -> MarketDataService:
        for t in tickers:
            self.db.upsert_shortlist_item(ticker=t, name=t, sector="Technology")
        md = MarketDataService(data_dir=Path(self.temp_dir.name))
        md.loader = _FakeLoader(tickers, self.df_1d)
        return md

    def test_multipass_dual_auto_interval_uses_daily_horizon_unit(self) -> None:
        """Single dual_1d_1h screener with interval='auto' fetches 1h bars but saves horizon_unit='d' and daily cones."""
        md = self._setup_md(["AAPL"])
        scr = _RecordingScreener(
            rows=[self._make_dual_row("AAPL")],
            milestones=[0, 1, 2, 5, 10, 20],
            is_dual=True,
        )
        mps = MultiPassScreener(
            registry=None,
            market_data=md,
            inference_engine=_FakeEngine({"dual_run": scr}, "dual_run"),
        )
        saved = mps.run_screen(
            db=self.db,
            universes=["shortlist"],
            interval="auto",
            num_passes=1,
            cohort_fraction=1.0,
            top_n=5,
            min_price=0.0,
            min_adv_usd=0.0,
        )
        self.assertEqual(scr.observed_intervals, ["1h"])
        self.assertEqual(saved["horizon_unit"], "d")
        self.assertEqual(saved["resolution"], "dual_1d_1h")

        preds = self.db.get_stock_predictions("AAPL", limit=5)
        self.assertGreaterEqual(len(preds), 1)
        pred = preds[0]
        self.assertEqual(pred["horizon_unit"], "d")
        self.assertEqual(pred["resolution"], "dual_1d_1h")
        self.assertEqual(pred["cone"]["horizon_unit"], "d")
        self.assertEqual(
            [m["horizon_key"] for m in pred["cone"]["milestones"]],
            ["0d", "1d", "2d", "5d", "10d", "20d"],
        )
        self.assertIsNotNone(pred["summary"]["day1_ret_50"])
        self.assertIsNotNone(pred["summary"]["cum2d_ret_50"])
        self.assertIsNotNone(pred["summary"]["cum5d_ret_50"])
        self.assertIsNotNone(pred["summary"]["cum20d_ret_50"])

        # Enrich against daily OHLCV and verify daily alignment & exact T+1/T+5/T+20 actual closes
        enriched = enrich_prediction_with_realized(pred, self.df_1d)
        daily_cone = enriched["cone"]["daily_cone"]
        self.assertTrue(len(daily_cone) > 0)
        for pt in daily_cone:
            self.assertNotIn("timestamp", pt)
        eval_ms = {m["horizon_key"]: m for m in enriched["cone"]["milestones"]}
        for step in (1, 5, 20):
            key = f"{step}d"
            self.assertIn(key, eval_ms)
            expected_close = float(self.df_1d["Close"].iloc[self.anchor_idx + step])
            self.assertAlmostEqual(eval_ms[key]["actual_close"], expected_close, places=4)

    def test_multipass_dual_explicit_1h_interval_still_uses_daily_horizon_unit(self) -> None:
        """Dual screener called with explicit interval='1h' still emits horizon_unit='d' & resolution='dual_1d_1h'."""
        md = self._setup_md(["AAPL"])
        scr = _RecordingScreener(
            rows=[self._make_dual_row("AAPL")],
            milestones=[0, 1, 2, 5, 10, 20],
            is_dual=True,
        )
        mps = MultiPassScreener(
            registry=None,
            market_data=md,
            inference_engine=_FakeEngine({"dual_run": scr}, "dual_run"),
        )
        saved = mps.run_screen(
            db=self.db,
            universes=["shortlist"],
            interval="1h",
            num_passes=1,
            cohort_fraction=1.0,
            top_n=5,
            min_price=0.0,
            min_adv_usd=0.0,
        )
        self.assertEqual(saved["horizon_unit"], "d")
        self.assertEqual(saved["resolution"], "dual_1d_1h")
        pred = self.db.get_stock_predictions("AAPL", limit=1)[0]
        self.assertEqual(pred["horizon_unit"], "d")
        self.assertEqual(pred["cone"]["horizon_unit"], "d")
        self.assertIn("5d", [m["horizon_key"] for m in pred["cone"]["milestones"]])

    def test_multipass_mixed_1d_and_dual_ensemble_uses_daily_horizon_unit(self) -> None:
        """Mixed 1d + dual_1d_1h ensemble emits horizon_unit='d' and resolution='dual_1d_1h'."""
        md = self._setup_md(["AAPL"])
        scr_1d = _RecordingScreener(
            rows=[
                {
                    "ticker": "AAPL",
                    "name": "AAPL",
                    "sector": "Technology",
                    "universe": "shortlist",
                    "is_index": False,
                    "last_date": self.anchor_date_str,
                    "last_close": self.anchor_close,
                    "ret_1d_10": -0.01, "ret_1d_50": 0.02, "ret_1d_90": 0.05,
                    "ret_2d_10": -0.02, "ret_2d_50": 0.03, "ret_2d_90": 0.07,
                }
            ],
            milestones=[1, 2],
            is_dual=False,
        )
        scr_dual = _RecordingScreener(
            rows=[self._make_dual_row("AAPL")],
            milestones=[0, 1, 2, 5, 10, 20],
            is_dual=True,
        )
        engine = _FakeEngine({"m_1d": scr_1d, "m_dual": scr_dual}, "m_1d")
        mps = MultiPassScreener(registry=None, market_data=md, inference_engine=engine)
        saved = mps.run_screen(
            db=self.db,
            universes=["shortlist"],
            interval="auto",
            num_passes=1,
            cohort_fraction=1.0,
            top_n=5,
            min_price=0.0,
            min_adv_usd=0.0,
            ensemble_members=[
                {"run_id": "m_1d", "weight": 0.5},
                {"run_id": "m_dual", "weight": 0.5},
            ],
        )
        self.assertEqual(saved["horizon_unit"], "d")
        self.assertEqual(saved["resolution"], "dual_1d_1h")
        pred = self.db.get_stock_predictions("AAPL", limit=1)[0]
        self.assertEqual(pred["horizon_unit"], "d")
        self.assertEqual(pred["resolution"], "dual_1d_1h")
        self.assertIn("0d", [m["horizon_key"] for m in pred["cone"]["milestones"]])
        self.assertIsNotNone(pred["summary"]["day1_ret_50"])

    def test_multipass_pure_1h_preserves_hourly_horizon_unit(self) -> None:
        """Pure 1h screener preserves horizon_unit='h' and resolution='1h' for both interval='1h' and interval='auto'."""
        for req_interval, hp_extra in (("1h", {}), ("auto", {"resolution": "1h"})):
            with self.subTest(interval=req_interval, hp_extra=hp_extra):
                sub_db = StockAppDatabase(
                    Path(self.temp_dir.name) / f"h19_1h_{req_interval}.db"
                )
                sub_db.upsert_shortlist_item(ticker="MSFT", name="MSFT", sector="Technology")
                md = MarketDataService(data_dir=Path(self.temp_dir.name))
                md.loader = _FakeLoader(["MSFT"], self.df_1d)
                scr = _RecordingScreener(
                    rows=[
                        {
                            "ticker": "MSFT",
                            "name": "MSFT",
                            "sector": "Technology",
                            "universe": "shortlist",
                            "is_index": False,
                            "last_date": self.anchor_ts_str,
                            "last_close": 100.0,
                            "ret_1h_10": -0.01, "ret_1h_50": 0.01, "ret_1h_90": 0.03,
                            "ret_2h_10": -0.02, "ret_2h_50": 0.02, "ret_2h_90": 0.05,
                            "ret_4h_10": -0.03, "ret_4h_50": 0.03, "ret_4h_90": 0.08,
                        }
                    ],
                    milestones=[1, 2, 4],
                    is_dual=False,
                    hp_extra=hp_extra,
                )
                mps = MultiPassScreener(
                    registry=None,
                    market_data=md,
                    inference_engine=_FakeEngine({"pure_1h": scr}, "pure_1h"),
                )
                saved = mps.run_screen(
                    db=sub_db,
                    universes=["shortlist"],
                    interval=req_interval,
                    num_passes=1,
                    cohort_fraction=1.0,
                    top_n=5,
                    min_price=0.0,
                    min_adv_usd=0.0,
                )
                self.assertEqual(scr.observed_intervals, ["1h"])
                self.assertEqual(saved["horizon_unit"], "h")
                self.assertEqual(saved["resolution"], "1h")
                pred = sub_db.get_stock_predictions("MSFT", limit=1)[0]
                self.assertEqual(pred["horizon_unit"], "h")
                self.assertEqual(pred["resolution"], "1h")
                self.assertEqual(pred["cone"]["horizon_unit"], "h")
                self.assertEqual(
                    [m["horizon_key"] for m in pred["cone"]["milestones"]],
                    ["1h", "2h", "4h"],
                )
                self.assertIsNone(pred["summary"]["day1_ret_50"])
                self.assertIsNone(pred["summary"]["cum2d_ret_50"])

    def test_multipass_string_target_horizon_and_fallback(self) -> None:
        """H1: MultiPassScreener.run_screen parses string target_horizon ('0d', '5d', 'auto'), warns on absent step, rejects invalid."""
        md = self._setup_md(["AAPL"])
        scr = _RecordingScreener(
            rows=[self._make_dual_row("AAPL")],
            milestones=[0, 1, 2, 5],
            is_dual=True,
        )
        mps = MultiPassScreener(
            registry=None,
            market_data=md,
            inference_engine=_FakeEngine({"dual_run": scr}, "dual_run"),
        )
        saved_0d = mps.run_screen(
            db=self.db, universes=["shortlist"], target_horizon="0d",
            num_passes=1, cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
        )
        self.assertEqual(saved_0d["results"]["target_horizon"], 0)

        saved_5d = mps.run_screen(
            db=self.db, universes=["shortlist"], target_horizon="5d",
            num_passes=1, cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
        )
        self.assertEqual(saved_5d["results"]["target_horizon"], 5)

        saved_auto = mps.run_screen(
            db=self.db, universes=["shortlist"], target_horizon="auto",
            num_passes=1, cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
        )
        self.assertEqual(saved_auto["results"]["target_horizon"], 2)

        with self.assertLogs("stock_app.multi_pass_screener", level="WARNING"):
            saved_fallback = mps.run_screen(
                db=self.db, universes=["shortlist"], target_horizon="20d",
                num_passes=1, cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
            )
        self.assertEqual(saved_fallback["results"]["target_horizon"], 2)

        for bad in (True, False, "invalid", "-1d", "1w"):
            with self.assertRaises(ValueError):
                mps.run_screen(
                    db=self.db, universes=["shortlist"], target_horizon=bad,
                    num_passes=1, cohort_fraction=1.0, top_n=5, min_price=0.0, min_adv_usd=0.0,
                )


if __name__ == "__main__":
    unittest.main()
