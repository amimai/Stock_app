"""Unit tests for M22 (is_legacy hourly classification & falsy-zero quantiles) and M23 (USD min_price filtering)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
from typing import Any, Dict, List, Optional
import unittest
from unittest.mock import patch

import pandas as pd
import torch

from stock_app.db import StockAppDatabase
from stock_app.screening import ScreeningService


class _FakeScreener:
    def __init__(self, rows: List[Dict[str, Any]], milestones: Optional[List[int]] = None) -> None:
        self.device = torch.device("cpu")
        self.model = torch.nn.Linear(4, 2)
        self.hp: Dict[str, Any] = {"milestones": milestones or [1, 2]}
        self.quantiles = [0.1, 0.5, 0.9]
        self.lookback = 60
        self.is_dual = False
        self._rows = list(rows)
        self.observed_min_prices: List[float] = []

    def resolve_tickers(self, universe: str) -> List[str]:
        return [str(r["ticker"]) for r in self._rows]

    def screen(
        self,
        tickers: List[str],
        interval: str = "1d",
        batch_size: int = 128,
        min_price: float = 0.0,
    ) -> pd.DataFrame:
        self.observed_min_prices.append(float(min_price))
        filtered = [
            dict(r)
            for r in self._rows
            if bool(r.get("is_index", False)) or float(r.get("last_close", 0.0)) >= float(min_price)
        ]
        return pd.DataFrame(filtered)


class _FakeEngine:
    def __init__(self, screener: _FakeScreener) -> None:
        self.device = torch.device("cpu")
        self.inference_lock = threading.RLock()
        self._screener = screener

    def resolve_screener_and_run_id(
        self, model_run: Optional[str] = None, active_run_id: str = "default"
    ) -> tuple[Any, Path, str]:
        return self._screener, Path("/tmp/fake.pt"), "default"


class _FakeMarketData:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir


class TestM22ScreeningPayload(unittest.TestCase):
    """Regression tests for M22 in ScreeningService.screen_row_to_prediction_payload."""

    def setUp(self) -> None:
        self.svc = ScreeningService(registry=None, market_data=None, inference_engine=None)

    def test_hourly_1_2_not_misclassified_as_legacy(self) -> None:
        row = {
            "ticker": "AAPL",
            "last_date": "2026-01-02T15:00:00",
            "last_close": 100.0,
            "ret_1h_10": -0.01,
            "ret_1h_50": 0.02,
            "ret_1h_90": 0.05,
            "ret_2h_10": -0.02,
            "ret_2h_50": 0.03,
            "ret_2h_90": 0.07,
        }
        payload = self.svc.screen_row_to_prediction_payload(
            row=row,
            milestones=[1, 2],
            quantiles=[0.10, 0.50, 0.90],
            screen_category="bullish",
            model_type="patchtst",
            lookback=60,
            horizon_unit="h",
            resolution="1h",
        )
        milestones = payload["cone"]["milestones"]
        self.assertEqual(len(milestones), 2)
        self.assertAlmostEqual(milestones[0]["returns"]["q10"], -0.01, places=6)
        self.assertAlmostEqual(milestones[0]["returns"]["q50"], 0.02, places=6)
        self.assertAlmostEqual(milestones[0]["returns"]["q90"], 0.05, places=6)
        self.assertAlmostEqual(milestones[1]["returns"]["q10"], -0.02, places=6)
        self.assertAlmostEqual(milestones[1]["returns"]["q50"], 0.03, places=6)
        self.assertAlmostEqual(milestones[1]["returns"]["q90"], 0.07, places=6)

    def test_exact_zero_quantiles_preserved_for_r05_r25_r75_r95(self) -> None:
        # Case 1: ret_1d_25=0.0 with r10=-0.05, r50=0.04, r90=0.10 (linear interp would be -0.01625)
        row_q25 = {
            "ticker": "MSFT",
            "last_date": "2026-01-02",
            "last_close": 100.0,
            "ret_1d_05": -0.08,
            "ret_1d_10": -0.05,
            "ret_1d_25": 0.0,
            "ret_1d_50": 0.04,
            "ret_1d_75": 0.07,
            "ret_1d_90": 0.10,
            "ret_1d_95": 0.12,
        }
        payload_q25 = self.svc.screen_row_to_prediction_payload(
            row=row_q25,
            milestones=[1],
            quantiles=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
            screen_category="bullish",
            model_type="patchtst",
            lookback=60,
            horizon_unit="d",
        )
        h1_q25 = payload_q25["cone"]["milestones"][0]["returns"]
        self.assertAlmostEqual(h1_q25["q25"], 0.0, places=6)

        # Case 2: ret_1d_75=0.0 with r10=-0.10, r50=-0.04, r90=0.05 (linear interp would be -0.00625)
        row_q75 = {
            "ticker": "MSFT",
            "last_date": "2026-01-02",
            "last_close": 100.0,
            "ret_1d_05": -0.12,
            "ret_1d_10": -0.10,
            "ret_1d_25": -0.07,
            "ret_1d_50": -0.04,
            "ret_1d_75": 0.0,
            "ret_1d_90": 0.05,
            "ret_1d_95": 0.08,
        }
        payload_q75 = self.svc.screen_row_to_prediction_payload(
            row=row_q75,
            milestones=[1],
            quantiles=[0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
            screen_category="bearish",
            model_type="patchtst",
            lookback=60,
            horizon_unit="d",
        )
        h1_q75 = payload_q75["cone"]["milestones"][0]["returns"]
        self.assertAlmostEqual(h1_q75["q75"], 0.0, places=6)

    def test_exact_zero_preserved_in_r10_r50_r90_when_both_d_and_h_exist(self) -> None:
        row = {
            "ticker": "GOOG",
            "last_date": "2026-01-02",
            "last_close": 100.0,
            "ret_1d_10": 0.0,
            "ret_1d_50": 0.0,
            "ret_1d_90": 0.0,
            "ret_1h_10": -0.05,
            "ret_1h_50": 0.03,
            "ret_1h_90": 0.08,
        }
        payload = self.svc.screen_row_to_prediction_payload(
            row=row,
            milestones=[1],
            quantiles=[0.10, 0.50, 0.90],
            screen_category="bullish",
            model_type="patchtst",
            lookback=60,
            horizon_unit="d",
        )
        h1 = payload["cone"]["milestones"][0]["returns"]
        self.assertAlmostEqual(h1["q10"], 0.0, places=6)
        self.assertAlmostEqual(h1["q50"], 0.0, places=6)
        self.assertAlmostEqual(h1["q90"], 0.0, places=6)

    def test_legacy_fallback_preserves_zero_and_handles_none(self) -> None:
        row = {
            "ticker": "NVDA",
            "last_date": "2026-01-02",
            "last_close": 100.0,
            "day1_ret_50": 0.02,
            "day1_ret_10": 0.0,
            "day1_ret_90": None,
            "cum2d_ret_10": -0.02,
            "cum2d_ret_50": 0.03,
            "cum2d_ret_90": 0.08,
        }
        payload = self.svc.screen_row_to_prediction_payload(
            row=row,
            milestones=[1, 2],
            quantiles=[0.10, 0.50, 0.90],
            screen_category="bullish",
            model_type="patchtst",
            lookback=60,
            horizon_unit="d",
        )
        h1 = payload["cone"]["milestones"][0]["returns"]
        self.assertAlmostEqual(h1["q10"], 0.0, places=6)
        self.assertAlmostEqual(h1["q50"], 0.02, places=6)
        # half_sp = 0.5 * (0.08 - (-0.02)) = 0.05; default day1_ret_90 = 0.02 + 0.05 * 0.6 = 0.05
        self.assertAlmostEqual(h1["q90"], 0.05, places=6)


class TestM23MinPriceCurrencyFiltering(unittest.TestCase):
    """Regression tests for M23 USD min_price filtering in ScreeningService.run_market_screening."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self.temp_dir.name) / "m23_test.db")
        self.md = _FakeMarketData(Path(self.temp_dir.name))
        self.fx_map = {"USD": 1.0, "JPY": 0.0065, "KRW": 0.00072}
        self.sample_rows = [
            {
                "ticker": "7203.T",
                "name": "Toyota",
                "sector": "Auto",
                "universe": "all",
                "is_index": False,
                "last_date": "2026-01-02",
                "last_close": 500.0,  # 500 * 0.0065 = $3.25 USD (< $5)
                "ret_1d_10": -0.01,
                "ret_1d_50": 0.02,
                "ret_1d_90": 0.05,
                "ret_2d_10": -0.02,
                "ret_2d_50": 0.04,
                "ret_2d_90": 0.08,
            },
            {
                "ticker": "005930.KS",
                "name": "Samsung",
                "sector": "Tech",
                "universe": "all",
                "is_index": False,
                "last_date": "2026-01-02",
                "last_close": 50000.0,  # 50000 * 0.00072 = $36.0 USD (>= $5)
                "ret_1d_10": -0.01,
                "ret_1d_50": 0.01,
                "ret_1d_90": 0.03,
                "ret_2d_10": -0.02,
                "ret_2d_50": 0.03,
                "ret_2d_90": 0.06,
            },
            {
                "ticker": "AAPL",
                "name": "Apple",
                "sector": "Tech",
                "universe": "all",
                "is_index": False,
                "last_date": "2026-01-02",
                "last_close": 150.0,  # $150.0 USD (>= $5)
                "ret_1d_10": -0.01,
                "ret_1d_50": 0.02,
                "ret_1d_90": 0.04,
                "ret_2d_10": -0.01,
                "ret_2d_50": 0.05,
                "ret_2d_90": 0.09,
            },
            {
                "ticker": "^N225",
                "name": "Nikkei 225",
                "sector": "Index",
                "universe": "indexes",
                "is_index": True,
                "last_date": "2026-01-02",
                "last_close": 38000.0,
                "ret_1d_10": -0.01,
                "ret_1d_50": 0.01,
                "ret_1d_90": 0.03,
                "ret_2d_10": -0.02,
                "ret_2d_50": 0.02,
                "ret_2d_90": 0.05,
            },
        ]

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_usd_min_price_filters_non_usd_equities_and_keeps_indexes(self) -> None:
        screener = _FakeScreener(self.sample_rows)
        svc = ScreeningService(registry=None, market_data=self.md, inference_engine=_FakeEngine(screener))
        with patch("stock_app.screening.get_fx_to_usd_rates", return_value=self.fx_map):
            saved = svc.run_market_screening(
                db=self.db,
                universe="all",
                top_n=10,
                min_price=5.0,
                min_price_currency="usd",
            )
        self.assertEqual(screener.observed_min_prices, [0.0])
        bull_tickers = {r["ticker"] for r in saved["results"]["top_bullish"]}
        idx_tickers = {r["ticker"] for r in saved["results"]["indexes"]}
        self.assertEqual(bull_tickers, {"005930.KS", "AAPL"})
        self.assertNotIn("7203.T", bull_tickers)
        self.assertEqual(idx_tickers, {"^N225"})

    def test_local_min_price_preserves_local_currency_filtering(self) -> None:
        screener = _FakeScreener(self.sample_rows)
        svc = ScreeningService(registry=None, market_data=self.md, inference_engine=_FakeEngine(screener))
        with patch("stock_app.screening.get_fx_to_usd_rates", return_value=self.fx_map):
            saved = svc.run_market_screening(
                db=self.db,
                universe="all",
                top_n=10,
                min_price=5.0,
                min_price_currency="local",
            )
        self.assertEqual(screener.observed_min_prices, [5.0])
        bull_tickers = {r["ticker"] for r in saved["results"]["top_bullish"]}
        self.assertIn("7203.T", bull_tickers)
        self.assertEqual(bull_tickers, {"7203.T", "005930.KS", "AAPL"})

    def test_all_filtered_out_raises_value_error(self) -> None:
        screener = _FakeScreener([self.sample_rows[0]])  # Only 7203.T ($3.25 USD)
        svc = ScreeningService(registry=None, market_data=self.md, inference_engine=_FakeEngine(screener))
        with patch("stock_app.screening.get_fx_to_usd_rates", return_value=self.fx_map):
            with self.assertRaises(ValueError):
                svc.run_market_screening(
                    db=self.db,
                    universe="all",
                    top_n=10,
                    min_price=5.0,
                    min_price_currency="usd",
                )


if __name__ == "__main__":
    unittest.main()
