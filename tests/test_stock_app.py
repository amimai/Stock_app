"""Comprehensive automated test suite for Stock_app.

Tests:
1. get_stock_detail with all-NaN rows, partial-NaN rows, and JSON serialization.
2. Real data test for 000660.KS (get_stock_detail & GET /api/stock/000660.KS).
3. enrich_prediction_with_realized and build_cone_and_summary with NaN edge cases.
4. sanitize_for_json and StockAppRequestHandler._send_json strict RFC compliance.
5. StockAppDatabase CRUD operations for predictions and screening runs.
"""

from __future__ import annotations

from http import HTTPStatus
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List
import unittest
import urllib.request

# Ensure Stock_app root is in sys.path
APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import numpy as np
import pandas as pd

from stock_app.cones import build_cone_and_summary, enrich_prediction_with_realized
from stock_app.db import StockAppDatabase
from stock_app.bridge import MLStockBridge
from stock_app.multi_pass_screener import MultiPassScreener
from stock_app.serialization import (
    safe_json_dumps,
    safe_json_dumps as _safe_json_dumps,
    sanitize_for_json,
    sanitize_for_json as _sanitize_for_json,
    sanitize_for_json as _sanitize_json_value,
)
from stock_app.server import StockAppRequestHandler, create_server


class TestSanitizeJsonValue(unittest.TestCase):
    """Test suite for sanitize_for_json and JSON serialization helpers."""

    def test_primitives_preservation(self) -> None:
        self.assertIsNone(_sanitize_json_value(None))
        self.assertEqual(_sanitize_json_value(True), True)
        self.assertEqual(_sanitize_json_value(False), False)
        self.assertEqual(_sanitize_json_value(0), 0)
        self.assertEqual(_sanitize_json_value(42), 42)
        self.assertEqual(_sanitize_json_value(-100), -100)
        self.assertEqual(_sanitize_json_value(3.1415), 3.1415)
        self.assertEqual(_sanitize_json_value("hello"), "hello")

    def test_non_finite_floats_converted_to_none(self) -> None:
        self.assertIsNone(_sanitize_json_value(float("nan")))
        self.assertIsNone(_sanitize_json_value(float("inf")))
        self.assertIsNone(_sanitize_json_value(float("-inf")))
        self.assertIsNone(_sanitize_json_value(np.nan))
        self.assertIsNone(_sanitize_json_value(np.float32("nan")))
        self.assertIsNone(_sanitize_json_value(np.float64("nan")))
        self.assertIsNone(_sanitize_json_value(np.inf))
        self.assertIsNone(_sanitize_json_value(-np.inf))

    def test_numpy_and_pandas_types(self) -> None:
        self.assertEqual(_sanitize_json_value(np.int64(123)), 123)
        self.assertEqual(_sanitize_json_value(np.bool_(True)), True)
        self.assertEqual(_sanitize_json_value(np.float64(45.67)), 45.67)
        self.assertIsNone(_sanitize_json_value(pd.NA))
        self.assertIsNone(_sanitize_json_value(pd.NaT))

        arr = np.array([1.5, np.nan, 3.0])
        self.assertEqual(_sanitize_json_value(arr), [1.5, None, 3.0])

    def test_nested_structures(self) -> None:
        raw = {
            "name": "Test",
            "active": True,
            "count": 5,
            "prices": [10.0, float("nan"), 12.5, float("inf")],
            "cone": {
                "upper": float("nan"),
                "median": 10.5,
                "stds": (0.1, np.nan, 0.3),
            },
        }
        sanitized = _sanitize_json_value(raw)
        self.assertEqual(sanitized["name"], "Test")
        self.assertEqual(sanitized["active"], True)
        self.assertEqual(sanitized["count"], 5)
        self.assertEqual(sanitized["prices"], [10.0, None, 12.5, None])
        self.assertIsNone(sanitized["cone"]["upper"])
        self.assertEqual(sanitized["cone"]["median"], 10.5)
        self.assertEqual(sanitized["cone"]["stds"], [0.1, None, 0.3])

        # Strictly valid JSON without NaN
        dumped = json.dumps(sanitized, ensure_ascii=False, allow_nan=False)
        self.assertNotIn("NaN", dumped)
        self.assertNotIn("Infinity", dumped)
        loaded = json.loads(dumped)
        self.assertIsNone(loaded["cone"]["upper"])
        self.assertIsNone(loaded["prices"][1])


class DummySocket:
    """Mock socket for BaseHTTPRequestHandler testing."""

    def __init__(self) -> None:
        self.data = bytearray()

    def makefile(self, *args: Any, **kwargs: Any) -> io.BytesIO:
        return io.BytesIO(self.data)

    def sendall(self, data: bytes) -> None:
        self.data.extend(data)


class DummyHandler(StockAppRequestHandler):
    """Subclass of StockAppRequestHandler with mocked network I/O."""

    def __init__(self, response_stream: io.BytesIO) -> None:
        self.rfile = io.BytesIO()
        self.wfile = response_stream
        self._headers_buffer: List[bytes] = []

    def send_response(self, code: int, message: Optional[str] = None) -> None:
        self.response_code = code

    def send_header(self, keyword: str, value: str) -> None:
        self._headers_buffer.append(f"{keyword}: {value}\r\n".encode("latin-1"))

    def end_headers(self) -> None:
        pass


class TestRequestHandlerSendJson(unittest.TestCase):
    """Test suite for StockAppRequestHandler._send_json strict JSON compliance."""

    def test_send_json_with_nan_and_inf(self) -> None:
        out_stream = io.BytesIO()
        handler = DummyHandler(out_stream)

        payload = {
            "ok": True,
            "metric": float("nan"),
            "variance": np.nan,
            "infinity": float("inf"),
            "series": [1.0, float("nan"), 3.0],
        }

        # Must not raise ValueError: Out of range float values are not JSON compliant
        handler._send_json(payload, status=HTTPStatus.OK)

        raw_bytes = out_stream.getvalue()
        self.assertTrue(len(raw_bytes) > 0)

        raw_str = raw_bytes.decode("utf-8")
        self.assertNotIn("NaN", raw_str)
        self.assertNotIn("Infinity", raw_str)

        parsed = json.loads(raw_str)
        self.assertTrue(parsed["ok"])
        self.assertIsNone(parsed["metric"])
        self.assertIsNone(parsed["variance"])
        self.assertIsNone(parsed["infinity"])
        self.assertEqual(parsed["series"], [1.0, None, 3.0])


class TestConeUtilsNaN(unittest.TestCase):
    """Test suite for cone_utils NaN handling and edge cases."""

    def setUp(self) -> None:
        self.anchor_date = "2026-01-05"
        self.anchor_close = 100.0
        self.milestones = [1, 2, 5, 20]
        self.quantiles = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

    def test_build_cone_and_summary_clean(self) -> None:
        pred_rets = np.zeros((4, 7), dtype=np.float64)
        pred_rets[0] = [-0.03, -0.02, -0.01, 0.00, 0.01, 0.02, 0.03]
        pred_rets[1] = [-0.04, -0.03, -0.015, 0.005, 0.02, 0.035, 0.05]
        pred_rets[2] = [-0.06, -0.04, -0.02, 0.01, 0.03, 0.05, 0.07]
        pred_rets[3] = [-0.10, -0.07, -0.03, 0.02, 0.05, 0.09, 0.12]

        cone, summary = build_cone_and_summary(
            anchor_date=self.anchor_date,
            anchor_close=self.anchor_close,
            milestones=self.milestones,
            quantiles=self.quantiles,
            pred_cum_returns=pred_rets,
        )

        self.assertEqual(cone["anchor_date"], self.anchor_date)
        self.assertEqual(cone["anchor_close"], 100.0)
        self.assertEqual(len(cone["milestones"]), 4)
        self.assertIn("1d", summary["horizons"])

        # Strict JSON dump check
        json.dumps(cone, allow_nan=False)
        json.dumps(summary, allow_nan=False)

    def test_build_cone_and_summary_with_nan_inputs(self) -> None:
        pred_rets = np.zeros((4, 7), dtype=np.float64)
        pred_rets[0, 0] = np.nan
        pred_rets[1, 3] = np.nan
        stds = np.full((4, 7), np.nan)

        cone, summary = build_cone_and_summary(
            anchor_date=self.anchor_date,
            anchor_close=self.anchor_close,
            milestones=self.milestones,
            quantiles=self.quantiles,
            pred_cum_returns=pred_rets,
            sample_std=stds,
        )

        dumped_cone = json.dumps(cone, allow_nan=False)
        dumped_sum = json.dumps(summary, allow_nan=False)
        self.assertNotIn("NaN", dumped_cone)
        self.assertNotIn("NaN", dumped_sum)

    def test_enrich_prediction_with_realized_empty_or_none(self) -> None:
        pred = {
            "anchor_date": "2026-01-05",
            "anchor_close": 100.0,
            "cone": {"milestones": [{"horizon_days": 1, "returns": {}, "prices": {}}]},
        }
        res_none = enrich_prediction_with_realized(pred, None)  # type: ignore
        self.assertFalse(res_none["realized"]["has_data"])
        self.assertEqual(res_none["realized"]["elapsed_trading_days"], 0)

        res_empty = enrich_prediction_with_realized(pred, pd.DataFrame())
        self.assertFalse(res_empty["realized"]["has_data"])

    def test_enrich_prediction_with_realized_all_nan_close(self) -> None:
        pred = {
            "anchor_date": "2026-01-05",
            "anchor_close": 100.0,
            "cone": {"milestones": [{"horizon_days": 1, "returns": {}, "prices": {}}]},
        }
        dates = pd.date_range("2026-01-01", periods=5, freq="B")
        df = pd.DataFrame(
            {
                "Open": [np.nan] * 5,
                "High": [np.nan] * 5,
                "Low": [np.nan] * 5,
                "Close": [np.nan] * 5,
                "Volume": [0] * 5,
            },
            index=dates,
        )

        res = enrich_prediction_with_realized(pred, df)
        self.assertFalse(res["realized"]["has_data"])
        self.assertEqual(res["realized"]["elapsed_trading_days"], 0)

    def test_enrich_prediction_with_realized_partial_nan(self) -> None:
        pred = {
            "anchor_date": "2026-01-05",
            "anchor_close": 100.0,
            "cone": {
                "milestones": [
                    {
                        "horizon_days": 2,
                        "returns": {"q50": 0.02},
                        "prices": {"q10": 98.0, "q25": 99.0, "q50": 102.0, "q75": 104.0, "q90": 106.0, "q05": 97.0, "q95": 108.0},
                    }
                ]
            },
        }

        dates = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"])
        df = pd.DataFrame(
            {
                # 2026-01-06 has NaN open/high/low but valid close
                "Open": [100.0, np.nan, 102.0, 103.0],
                "High": [101.0, np.nan, 103.0, 104.0],
                "Low": [99.0, np.nan, 101.0, 102.0],
                "Close": [100.0, 101.5, 102.5, 103.5],
            },
            index=dates,
        )

        enriched = enrich_prediction_with_realized(pred, df)
        self.assertTrue(enriched["realized"]["has_data"])
        self.assertEqual(enriched["realized"]["elapsed_trading_days"], 3)

        # Check daily cone
        daily_cone = enriched["cone"]["daily_cone"]
        for pt in daily_cone:
            if pt["is_realized"]:
                self.assertIsNotNone(pt["actual_close"])
                self.assertFalse(math.isnan(pt["actual_open"]))
                self.assertFalse(math.isnan(pt["actual_high"]))
                self.assertFalse(math.isnan(pt["actual_low"]))
                self.assertFalse(math.isnan(pt["actual_close"]))

        # Check context bars
        for bar in enriched["context_bars"]:
            self.assertFalse(math.isnan(bar["open"]))
            self.assertFalse(math.isnan(bar["high"]))
            self.assertFalse(math.isnan(bar["low"]))
            self.assertFalse(math.isnan(bar["close"]))

        # Check serialization
        dumped = json.dumps(enriched, allow_nan=False)
        self.assertNotIn("NaN", dumped)


class MockDataLoader:
    """Mock YahooParquetDataLoader for testing MLStockBridge."""

    def __init__(self, df: pd.DataFrame, meta: Optional[Dict[str, Any]] = None) -> None:
        self.df = df
        self.meta = meta or {
            "ticker": "MOCK",
            "bars": len(df),
            "start": str(df.index[0])[:10] if not df.empty else "",
            "end": str(df.index[-1])[:10] if not df.empty else "",
        }

    def load(self, ticker: str, interval: str = "1d", auto_fetch: bool = False, end: Optional[str] = None) -> pd.DataFrame:
        return self.df.copy()

    def get_metadata(self, ticker: str, interval: str = "1d") -> Dict[str, Any]:
        return dict(self.meta)

    def fetch_and_save(self, ticker: str, interval: str = "1d") -> pd.DataFrame:
        return self.df.copy()


class TestStockBridgeDetail(unittest.TestCase):
    """Test suite for MLStockBridge.get_stock_detail with NaN data."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test.db"
        self.db = StockAppDatabase(self.db_path)
        self.bridge = MLStockBridge(self.db)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_get_stock_detail_with_all_nan_holiday_rows(self) -> None:
        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        df = pd.DataFrame(
            {
                "Open": [10.0, 11.0, np.nan, 12.0, 13.0, np.nan, 14.0, 15.0, 16.0, 17.0],
                "High": [10.5, 11.5, np.nan, 12.5, 13.5, np.nan, 14.5, 15.5, 16.5, 17.5],
                "Low": [9.5, 10.5, np.nan, 11.5, 12.5, np.nan, 13.5, 14.5, 15.5, 16.5],
                "Close": [10.0, 11.0, np.nan, 12.0, 13.0, np.nan, 14.0, 15.0, 16.0, 17.0],
                "Volume": [1000, 1100, 0, 1200, 1300, 0, 1400, 1500, 1600, 1700],
            },
            index=dates,
        )

        self.bridge.loader = MockDataLoader(df)  # type: ignore

        detail = self.bridge.get_stock_detail("TEST-NAN", bars_limit=50)

        # 2 rows with NaN close should have been dropped, leaving 8 bars
        self.assertEqual(len(detail["bars"]), 8)
        for b in detail["bars"]:
            self.assertTrue(math.isfinite(b["open"]))
            self.assertTrue(math.isfinite(b["high"]))
            self.assertTrue(math.isfinite(b["low"]))
            self.assertTrue(math.isfinite(b["close"]))
            self.assertIsInstance(b["volume"], int)

        # Check serialization with allow_nan=False
        dumped = json.dumps(detail, ensure_ascii=False, allow_nan=False)
        self.assertNotIn("NaN", dumped)
        self.assertNotIn(None, [b["close"] for b in detail["bars"]])

    def test_get_stock_detail_with_partial_nan_rows(self) -> None:
        dates = pd.date_range("2026-02-01", periods=5, freq="D")
        df = pd.DataFrame(
            {
                # Open, High, Low, Volume are NaN on row 2, but Close is valid
                "Open": [100.0, np.nan, 102.0, 103.0, 104.0],
                "High": [101.0, np.nan, 103.0, 104.0, 105.0],
                "Low": [99.0, np.nan, 101.0, 102.0, 103.0],
                "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
                "Volume": [1000, np.nan, 1200, 1300, 1400],
            },
            index=dates,
        )

        self.bridge.loader = MockDataLoader(df)  # type: ignore

        detail = self.bridge.get_stock_detail("TEST-PARTIAL", bars_limit=50)
        self.assertEqual(len(detail["bars"]), 5)

        # Row 1 (index 1) should fall back to close for open, high, low, and 0 for volume
        bar1 = detail["bars"][1]
        self.assertEqual(bar1["close"], 101.5)
        self.assertEqual(bar1["open"], 101.5)
        self.assertEqual(bar1["high"], 101.5)
        self.assertEqual(bar1["low"], 101.5)
        self.assertEqual(bar1["volume"], 0)

        dumped = json.dumps(detail, ensure_ascii=False, allow_nan=False)
        self.assertNotIn("NaN", dumped)

    def test_real_data_000660_ks(self) -> None:
        """Test on actual cached 000660.KS Parquet file which contains the 2025-09-19 holiday NaN row."""
        if "000660.KS" not in self.bridge.loader.list_stored_tickers(interval="1d"):
            self.skipTest("000660.KS Parquet file not cached locally")
        try:
            detail = self.bridge.get_stock_detail("000660.KS", bars_limit=320)
        except Exception as e:
            self.skipTest(f"000660.KS Parquet file unavailable: {e}")

        self.assertTrue(detail["in_parquet"])
        self.assertTrue(len(detail["bars"]) > 0)
        self.assertIsNotNone(detail["latest_bar"])

        # Check every bar is strictly finite
        for b in detail["bars"]:
            self.assertTrue(math.isfinite(b["open"]))
            self.assertTrue(math.isfinite(b["high"]))
            self.assertTrue(math.isfinite(b["low"]))
            self.assertTrue(math.isfinite(b["close"]))
            self.assertIsInstance(b["volume"], int)

        # Must serialize cleanly with allow_nan=False
        dumped = json.dumps(detail, ensure_ascii=False, allow_nan=False)
        self.assertNotIn("NaN", dumped)
        self.assertNotIn("Infinity", dumped)


class TestRealDataHttpEndpoint(unittest.TestCase):
    """End-to-end integration test running HTTP server and fetching /api/stock/000660.KS."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.temp_dir.name) / "test_real.db"
        cls.db = StockAppDatabase(cls.db_path)
        cls.bridge = MLStockBridge(cls.db)
        cls.server = create_server("127.0.0.1", 0, db=cls.db, bridge=cls.bridge)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.2)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.temp_dir.cleanup()

    def test_get_stock_000660_ks_http(self) -> None:
        if "000660.KS" not in self.bridge.loader.list_stored_tickers(interval="1d"):
            self.skipTest("000660.KS Parquet file not cached locally")
        url = f"http://127.0.0.1:{self.port}/api/stock/000660.KS"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            raw_bytes = resp.read()

        raw_text = raw_bytes.decode("utf-8")
        self.assertNotIn("NaN", raw_text)
        self.assertNotIn("Infinity", raw_text)

        parsed = json.loads(raw_text)
        self.assertTrue(parsed["ok"])
        self.assertIn("stock", parsed)
        stock = parsed["stock"]
        self.assertEqual(stock["ticker"], "000660.KS")
        self.assertTrue(len(stock["bars"]) > 0)


class TestDatabaseCRUD(unittest.TestCase):
    """Test suite for StockAppDatabase CRUD operations and NaN sanitization."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_app.db"
        self.db = StockAppDatabase(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_safe_json_dumps_and_sanitize(self) -> None:
        data = {
            "a": float("nan"),
            "b": [1.0, float("inf"), np.nan],
            "c": {"sub": np.float64("nan"), "valid": 42},
        }
        res_str = _safe_json_dumps(data)
        self.assertNotIn("NaN", res_str)
        self.assertNotIn("Infinity", res_str)
        loaded = json.loads(res_str)
        self.assertIsNone(loaded["a"])
        self.assertEqual(loaded["b"], [1.0, None, None])
        self.assertIsNone(loaded["c"]["sub"])
        self.assertEqual(loaded["c"]["valid"], 42)

    def test_save_and_retrieve_prediction_with_nan(self) -> None:
        cone_with_nan = {
            "anchor_date": "2026-03-01",
            "anchor_close": 150.0,
            "milestones": [
                {
                    "horizon_days": 1,
                    "returns": {"q50": float("nan"), "q10": -0.02},
                    "prices": {"q50": 150.0, "q10": float("nan")},
                }
            ],
        }
        summary_with_nan = {
            "day1_ret_50": float("nan"),
            "skew_2d": np.nan,
            "score": 0.85,
        }

        saved = self.db.save_prediction(
            ticker="AAPL",
            anchor_date="2026-03-01",
            anchor_close=150.0,
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
            cone=cone_with_nan,
            summary=summary_with_nan,
            source="manual",
        )

        self.assertIsNotNone(saved["id"])
        pred_id = saved["id"]

        # Retrieve by id
        fetched = self.db.get_prediction_by_id(pred_id)
        self.assertIsNotNone(fetched)
        assert fetched is not None
        self.assertEqual(fetched["ticker"], "AAPL")
        self.assertIsNone(fetched["cone"]["milestones"][0]["returns"]["q50"])
        self.assertIsNone(fetched["cone"]["milestones"][0]["prices"]["q10"])
        self.assertIsNone(fetched["summary"]["day1_ret_50"])
        self.assertIsNone(fetched["summary"]["skew_2d"])
        self.assertEqual(fetched["summary"]["score"], 0.85)

        # Ensure retrieved record serializes cleanly with allow_nan=False
        dumped = json.dumps(fetched, allow_nan=False)
        self.assertNotIn("NaN", dumped)

        # Test get_stock_predictions
        preds = self.db.get_stock_predictions("AAPL")
        self.assertEqual(len(preds), 1)
        self.assertEqual(preds[0]["id"], pred_id)

        # Test tracked stocks
        tracked = self.db.get_tracked_stocks()
        self.assertEqual(len(tracked), 1)
        self.assertEqual(tracked[0]["ticker"], "AAPL")
        self.assertEqual(tracked[0]["total_predictions"], 1)

        # Test delete prediction
        deleted = self.db.delete_prediction(pred_id)
        self.assertTrue(deleted)
        self.assertIsNone(self.db.get_prediction_by_id(pred_id))
        self.assertEqual(len(self.db.get_stock_predictions("AAPL")), 0)

    def test_save_and_retrieve_screening_run_with_nan(self) -> None:
        results_payload = {
            "top_bullish": [
                {
                    "ticker": "MSFT",
                    "cum2d_ret_50": 0.035,
                    "invalid_metric": float("nan"),
                }
            ],
            "top_bearish": [],
            "top_volatility": [],
        }

        hit_preds = [
            {
                "ticker": "MSFT",
                "name": "Microsoft Corp",
                "sector": "Technology",
                "universe": "sp500",
                "is_index": False,
                "anchor_date": "2026-03-01",
                "anchor_close": 400.0,
                "screen_category": "bullish",
                "milestones": [1, 2],
                "quantiles": [0.1, 0.5, 0.9],
                "cone": {"daily": [np.nan]},
                "summary": {"score": float("nan")},
            }
        ]

        run = self.db.save_screening_run(
            universe="sp500",
            top_n=10,
            min_price=10.0,
            interval="1d",
            total_candidates=500,
            total_screened=495,
            checkpoint_path="/path/to/checkpoint.pt",
            duration_sec=12.34,
            results_payload=results_payload,
            hit_predictions=hit_preds,
        )

        run_id = run["id"]
        self.assertIsNotNone(run_id)

        fetched_run = self.db.get_screening_run(run_id)
        self.assertIsNotNone(fetched_run)
        assert fetched_run is not None
        self.assertEqual(fetched_run["universe"], "sp500")
        self.assertIsNone(fetched_run["results"]["top_bullish"][0]["invalid_metric"])

        # History list
        history = self.db.get_screening_history(limit=10)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["bullish_count"], 1)

        # Hit prediction created
        preds = self.db.get_stock_predictions("MSFT")
        self.assertEqual(len(preds), 1)
        self.assertEqual(preds[0]["source"], "screen")
        self.assertEqual(preds[0]["screen_run_id"], run_id)
        self.assertIsNone(preds[0]["summary"]["score"])

        # Delete screening run
        deleted = self.db.delete_screening_run(run_id)
        self.assertTrue(deleted)
        self.assertIsNone(self.db.get_screening_run(run_id))
        self.assertEqual(len(self.db.get_stock_predictions("MSFT")), 0)

    def test_database_counts(self) -> None:
        counts_empty = self.db.get_counts()
        self.assertEqual(counts_empty["total_predictions"], 0)
        self.assertEqual(counts_empty["screening_runs"], 0)
        self.assertEqual(counts_empty["tracked_stocks"], 0)

        self.db.save_prediction(
            ticker="NVDA",
            anchor_date="2026-03-01",
            anchor_close=800.0,
            milestones=[1],
            quantiles=[0.5],
            cone={},
            summary={},
            source="manual",
        )

        counts = self.db.get_counts()
        self.assertEqual(counts["total_predictions"], 1)
        self.assertEqual(counts["manual_predictions"], 1)
        self.assertEqual(counts["screen_hit_predictions"], 0)
        self.assertEqual(counts["tracked_stocks"], 1)


class TestTrackedStocksColumnFilters(unittest.TestCase):
    """Test suite for unified top Dashboard Filters panel and 2d Median range/sorting."""

    def test_static_index_html_filter_controls(self) -> None:
        html_path = APP_ROOT / "static" / "index.html"
        self.assertTrue(html_path.exists())
        content = html_path.read_text(encoding="utf-8")

        # Unified top dashboard filter panel & active filter chips
        self.assertIn('id="dashboardFilterPanel"', content)
        self.assertIn('id="dashFilterSearch"', content)
        self.assertIn('id="dashActiveFilterChips"', content)
        self.assertIn('id="dashActiveFilterCount"', content)
        self.assertIn('id="btnToggleDashFilters"', content)
        self.assertIn('id="btnSaveDashFilters"', content)
        self.assertIn('id="dashFilterPresetSelect"', content)
        self.assertIn('id="dashPresetSaveBar"', content)

        # Scope & Identity dropdowns in unified top panel
        self.assertIn('id="trackedModelFilterSelect"', content)
        self.assertIn('id="parquetUniverseSelect"', content)
        self.assertIn('id="filterTrackedSector"', content)
        self.assertIn('id="trackedFilterSelect"', content)
        self.assertIn('id="filterTrackedAnchorDate"', content)
        self.assertIn('id="btnFilterShortlist"', content)

        # Metric range, sort, & backtest reliability controls in unified top panel
        self.assertIn('id="filterTracked2dRange"', content)
        self.assertIn('id="filterTracked2dSort"', content)
        self.assertIn('id="filterTracked2dMin"', content)
        self.assertIn('id="filterTracked2dMax"', content)
        self.assertIn('id="filterTrackedMinIc"', content)
        self.assertIn('id="filterTrackedMinHitRate"', content)
        self.assertIn('id="filterTrackedKeepUnrated"', content)
        self.assertIn('id="thTracked2dMedian"', content)

        # 0.50% to 1.00% range option specifically present
        self.assertIn("0.50% to 1.00%", content)

        # Reset button
        self.assertIn('id="btnClearTrackedFilters"', content)

        # Redundant per-panel filter bars/rows removed
        self.assertNotIn('class="table-filter-row"', content)
        self.assertNotIn('id="filterTrackedModel"', content)
        self.assertNotIn('id="predHistoryModelSelect"', content)
        self.assertNotIn('id="predHistorySourceSelect"', content)
        self.assertNotIn('id="filterScreenMinIc"', content)
        self.assertNotIn('id="parquetSearchInput"', content)
        self.assertNotIn('id="trackedSearchInput"', content)

        # Point-in-Time Date inputs must use YYYY-MM-DD placeholder and wrapper
        self.assertIn('id="detailAsOfDate"', content)
        self.assertIn('placeholder="YYYY-MM-DD"', content)
        self.assertIn('date-input-wrap', content)
        self.assertIn('id="modalPredictAsOfDate"', content)
        # Verify neither visible date input uses native type="date"
        self.assertNotIn('<input type="date" id="detailAsOfDate"', content)
        self.assertNotIn('<input type="date" id="modalPredictAsOfDate"', content)

    def test_app_js_filter_functions(self) -> None:
        js_dir = APP_ROOT / "static" / "js"
        if js_dir.exists():
            main_js = (js_dir / "main.js").read_text(encoding="utf-8") if (js_dir / "main.js").exists() else ""
            formatters_js = (js_dir / "formatters.js").read_text(encoding="utf-8") if (js_dir / "formatters.js").exists() else ""
            dashboard_js = (js_dir / "views" / "dashboard.js").read_text(encoding="utf-8") if (js_dir / "views" / "dashboard.js").exists() else ""
            all_js = main_js + "\n" + formatters_js + "\n" + dashboard_js

            self.assertTrue("setupDateInputWrappers" in main_js or "setupDateInputWrappers" in all_js)
            self.assertTrue("get2dMedianPct" in formatters_js or "get2dMedianPct" in all_js)
            self.assertTrue("populateTrackedFilterDropdowns" in dashboard_js or "populateTrackedFilterDropdowns" in all_js)
            self.assertTrue("toggleSort2d" in dashboard_js or "toggleSort2d" in all_js)
            self.assertTrue("clearTrackedTableFilters" in dashboard_js or "clearTrackedTableFilters" in all_js)
            self.assertIn("applyAllDashboardFilters", dashboard_js)
            self.assertIn("dashFilterSearch", all_js)
            self.assertIn("filterTrackedSector", all_js)
            self.assertIn("filterTracked2dRange", all_js)
            self.assertIn("filterTracked2dSort", all_js)
        else:
            js_path = APP_ROOT / "static" / "app.js"
            self.assertTrue(js_path.exists())
            content = js_path.read_text(encoding="utf-8")
            self.assertIn("setupDateInputWrappers", content)
            self.assertIn("get2dMedianPct", content)
            self.assertIn("populateTrackedFilterDropdowns", content)
            self.assertIn("toggleSort2d", content)
            self.assertIn("clearTrackedTableFilters", content)

    def test_median_2d_return_math_and_filtering(self) -> None:
        """Verifies real build_cone_and_summary -> DB round-trip and static/js/formatters.js 2d metrics."""
        anchor_close = 100.0
        quantiles = [0.10, 0.50, 0.90]
        cases = [
            ("STOCK_A", math.log(1.0 + 0.0075), 0.75),
            ("STOCK_B", math.log(1.0 + 0.0150), 1.50),
            ("STOCK_C", math.log(1.0 + 0.0050), 0.50),
            ("STOCK_D", math.log(1.0 + 0.0100), 1.00),
            ("STOCK_E", math.log(1.0 - 0.0050), -0.50),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            db = StockAppDatabase(Path(tmp_dir) / "tracked_2d.db")

            for ticker, log_ret_2d, _ in cases:
                pred_rets = np.array(
                    [
                        [log_ret_2d * 0.5 - 0.01, log_ret_2d * 0.5, log_ret_2d * 0.5 + 0.01],
                        [log_ret_2d - 0.02, log_ret_2d, log_ret_2d + 0.02],
                    ],
                    dtype=np.float64,
                )
                cone, summary = build_cone_and_summary(
                    anchor_date="2026-10-16",
                    anchor_close=anchor_close,
                    milestones=[1, 2],
                    quantiles=quantiles,
                    pred_cum_returns=pred_rets,
                )
                db.save_prediction(
                    ticker=ticker,
                    anchor_date="2026-10-16",
                    anchor_close=anchor_close,
                    milestones=[1, 2],
                    quantiles=quantiles,
                    cone=cone,
                    summary=summary,
                    source="manual",
                )

            # STOCK_F has no 2d milestone -> cum2d_ret_50 and price_2d_50 must be None
            cone_f, summary_f = build_cone_and_summary(
                anchor_date="2026-10-16",
                anchor_close=anchor_close,
                milestones=[1],
                quantiles=quantiles,
                pred_cum_returns=np.array([[-0.01, 0.005, 0.02]], dtype=np.float64),
            )
            db.save_prediction(
                ticker="STOCK_F",
                anchor_date="2026-10-16",
                anchor_close=anchor_close,
                milestones=[1],
                quantiles=quantiles,
                cone=cone_f,
                summary=summary_f,
                source="manual",
            )

            # STOCK_NAN: summary with NaN cum2d_ret_50 is sanitized to None by StockAppDatabase
            db.save_prediction(
                ticker="STOCK_NAN",
                anchor_date="2026-10-16",
                anchor_close=anchor_close,
                milestones=[1, 2],
                quantiles=quantiles,
                cone=cone_f,
                summary={**summary_f, "cum2d_ret_50": float("nan")},
                source="manual",
            )

            tracked_list = db.get_tracked_stocks()
            by_ticker = {row["ticker"]: row for row in tracked_list}

            for ticker, log_ret_2d, _ in cases:
                latest_sum = by_ticker[ticker]["latest_summary"]
                self.assertAlmostEqual(latest_sum["cum2d_ret_50"], log_ret_2d, places=5)
                expected_px = round(anchor_close * math.exp(log_ret_2d), 4)
                self.assertAlmostEqual(latest_sum["price_2d_50"], expected_px, places=3)

            self.assertIsNone(by_ticker["STOCK_F"]["latest_summary"]["cum2d_ret_50"])
            self.assertIsNone(by_ticker["STOCK_F"]["latest_summary"]["price_2d_50"])
            self.assertIsNone(by_ticker["STOCK_NAN"]["latest_summary"]["cum2d_ret_50"])

            # Verify real frontend ESM get2dMedianPct / get2dSpreadPct from static/js/formatters.js
            node_bin = shutil.which("node")
            if node_bin is not None:
                formatters_path = APP_ROOT / "static" / "js" / "formatters.js"
                js_script = (
                    "import { pathToFileURL } from 'node:url';\n"
                    "const mod = await import(pathToFileURL(process.argv[1]).href);\n"
                    "const items = JSON.parse(process.argv[2]);\n"
                    "const out = {};\n"
                    "for (const it of items) {\n"
                    "  out[it.ticker] = {\n"
                    "    med: mod.get2dMedianPct(it),\n"
                    "    spread: mod.get2dSpreadPct(it),\n"
                    "  };\n"
                    "}\n"
                    "out._nan = mod.get2dMedianPct({ latest_summary: { cum2d_ret_50: Number.NaN } });\n"
                    "out._fallback = mod.get2dMedianPct({ latest_summary: { horizons: { '2d': { ret_50: Math.log(1.0075) } } } });\n"
                    "out._spread_missing = mod.get2dSpreadPct({ latest_summary: {} });\n"
                    "out._spread_fallback = mod.get2dSpreadPct({ latest_summary: { cum2d_ret_10: -0.02, cum2d_ret_90: 0.06 } });\n"
                    "console.log(JSON.stringify(out));\n"
                )
                proc = subprocess.run(
                    [node_bin, "--input-type=module", "-e", js_script, str(formatters_path), json.dumps(tracked_list)],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=10,
                )
                js_out = json.loads(proc.stdout)
                for ticker, _, expected_pct in cases:
                    self.assertAlmostEqual(js_out[ticker]["med"], expected_pct, places=3)
                    self.assertAlmostEqual(js_out[ticker]["spread"], 4.0, places=3)
                self.assertIsNone(js_out["STOCK_F"]["med"])
                self.assertIsNone(js_out["STOCK_NAN"]["med"])
                self.assertIsNone(js_out["_nan"])
                self.assertAlmostEqual(js_out["_fallback"], 0.75, places=3)
                self.assertIsNone(js_out["_spread_missing"])
                self.assertAlmostEqual(js_out["_spread_fallback"], 8.0, places=3)

    def test_volatility_spread_and_quantile_bands(self) -> None:
        """Tests that build_cone_and_summary derives Core 50% / 80% spreads and MultiPassScreener ranks volatility."""
        anchor_close = 150.0
        milestones = [1, 2, 5, 20]
        quantiles = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        pred_rets = np.zeros((4, 7), dtype=np.float64)
        pred_rets[1] = [-0.05, -0.03, -0.01, 0.01, 0.03, 0.05, 0.07]

        cone, summary = build_cone_and_summary(
            anchor_date="2026-10-16",
            anchor_close=anchor_close,
            milestones=milestones,
            quantiles=quantiles,
            pred_cum_returns=pred_rets,
        )

        m2 = cone["milestones"][1]
        self.assertEqual(m2["horizon_days"], 2)
        self.assertAlmostEqual(m2["returns"]["q25"], -0.01, places=5)
        self.assertAlmostEqual(m2["returns"]["q75"], 0.03, places=5)
        self.assertAlmostEqual(m2["spread_50"], 0.04, places=5)
        self.assertAlmostEqual(m2["spread_80"], 0.08, places=5)

        self.assertAlmostEqual(summary["cum2d_ret_25"], -0.01, places=5)
        self.assertAlmostEqual(summary["cum2d_ret_75"], 0.03, places=5)
        self.assertAlmostEqual(summary["volatility_spread_2d"], 0.08, places=5)

        sample_candidates = [
            {"ticker": "VOL_MID", "ret_50": 0.01, "volatility_spread": 0.045},
            {"ticker": "VOL_HIGH", "ret_50": 0.02, "volatility_spread": summary["volatility_spread_2d"]},
            {"ticker": "VOL_LOW", "ret_50": -0.02, "volatility_spread": 0.021},
        ]
        ranked_desc = MultiPassScreener.rank_candidates(sample_candidates, ranking_mode="volatility")
        self.assertEqual([s["ticker"] for s in ranked_desc], ["VOL_HIGH", "VOL_MID", "VOL_LOW"])

        # Per H21, bearish volatility ranking prioritizes bearish (ret_50 < 0) high-spread stocks
        ranked_bearish = MultiPassScreener.rank_candidates(
            sample_candidates, ranking_mode="volatility", direction="bearish"
        )
        self.assertEqual([s["ticker"] for s in ranked_bearish], ["VOL_LOW", "VOL_MID", "VOL_HIGH"])


class TestDashboardFilterPersistence(unittest.TestCase):
    """Tests SQLite & HTTP API persistence of dashboard filters and named presets across restarts."""

    def test_sqlite_persistence_survives_db_reopen_and_sanitizes_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "filters_persist.db"
            db1 = StockAppDatabase(db_path)

            saved = db1.save_dashboard_filter_settings(
                {
                    "search": "NVDA",
                    "modelRun": "m_v2",
                    "universe": "nasdaq100",
                    "sector": "Technology",
                    "sourceSignal": "bullish",
                    "anchorDate": "2026-12-20",
                    "horizon": "5d",
                    "mode": "cone_sharpe",
                    "metricRange": "sharpe_gt_50",
                    "metricSort": "desc",
                    "minIc": "0.08",
                    "minHitRate": "55",
                    "keepUnrated": True,
                    "shortlistOnly": True,
                    "collapsed": True,
                }
            )
            self.assertEqual(saved["active"]["search"], "NVDA")
            self.assertEqual(saved["active"]["mode"], "cone_sharpe")
            self.assertTrue(saved["active"]["shortlistOnly"])

            # Save a named preset and update it case-insensitively
            db1.save_dashboard_filter_preset("High IC Tech", saved["active"])
            updated = db1.save_dashboard_filter_preset(
                "high ic tech", {**saved["active"], "minIc": "0.12"}
            )
            self.assertEqual(len(updated["presets"]), 1)
            self.assertEqual(updated["presets"][0]["filters"]["minIc"], "0.12")

            # Simulate app/server restart by opening a brand-new StockAppDatabase handle
            db2 = StockAppDatabase(db_path)
            reloaded = db2.get_dashboard_filter_settings()
            self.assertEqual(reloaded["active"]["search"], "NVDA")
            self.assertEqual(reloaded["active"]["modelRun"], "m_v2")
            self.assertEqual(reloaded["active"]["universe"], "nasdaq100")
            self.assertEqual(reloaded["active"]["sector"], "Technology")
            self.assertEqual(reloaded["active"]["horizon"], "5d")
            self.assertEqual(reloaded["active"]["mode"], "cone_sharpe")
            self.assertEqual(reloaded["active"]["metricRange"], "sharpe_gt_50")
            self.assertEqual(reloaded["active"]["minIc"], "0.12")
            self.assertEqual(reloaded["active"]["minHitRate"], "55")
            self.assertTrue(reloaded["active"]["keepUnrated"])
            self.assertTrue(reloaded["active"]["shortlistOnly"])
            self.assertTrue(reloaded["active"]["collapsed"])
            self.assertEqual(reloaded["activePresetName"], "high ic tech")
            self.assertEqual(len(reloaded["presets"]), 1)

            # Sanitization clamps out-of-range numbers and invalid enum values
            san = StockAppDatabase.sanitize_dashboard_filter_state(
                {
                    "horizon": "999d",
                    "mode": "bogus",
                    "sourceSignal": "drop table",
                    "metricSort": "random",
                    "minIc": "5.0",
                    "minHitRate": "180",
                }
            )
            self.assertEqual(san["horizon"], "2d")
            self.assertEqual(san["mode"], "directional")
            self.assertEqual(san["sourceSignal"], "all")
            self.assertEqual(san["metricSort"], "none")
            self.assertEqual(san["minIc"], "1.0")
            self.assertEqual(san["minHitRate"], "100.0")

            # Deleting preset clears activePresetName
            after_del = db2.delete_dashboard_filter_preset("HIGH IC TECH")
            self.assertEqual(after_del["presets"], [])
            self.assertEqual(after_del["activePresetName"], "")
            with self.assertRaises(KeyError):
                db2.delete_dashboard_filter_preset("nonexistent")

    def test_http_preferences_dashboard_filters_roundtrip(self) -> None:
        import http.client
        import threading
        from stock_app.server import create_server

        with tempfile.TemporaryDirectory() as tmp_dir:
            db = StockAppDatabase(Path(tmp_dir) / "http_filters.db")
            bridge = object.__new__(MLStockBridge)
            bridge._db = db
            bridge._backtester = None
            bridge._active_run_id = "default"
            server = create_server(host="127.0.0.1", port=0, db=db, bridge=bridge)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            origin = f"http://127.0.0.1:{port}"
            try:
                # 1. GET defaults
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/api/preferences/dashboard-filters")
                r = conn.getresponse()
                body = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 200)
                self.assertEqual(body["settings"]["active"]["horizon"], "2d")

                # 2. POST active settings
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "POST",
                    "/api/preferences/dashboard-filters",
                    body=json.dumps(
                        {"active": {"search": "AAPL", "minIc": "0.05", "minHitRate": "52", "horizon": "3d"}}
                    ),
                    headers={"Content-Type": "application/json", "Origin": origin},
                )
                r = conn.getresponse()
                body = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 200)
                self.assertEqual(body["settings"]["active"]["search"], "AAPL")
                self.assertEqual(body["settings"]["active"]["horizon"], "3d")

                # 3. POST named preset
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "POST",
                    "/api/preferences/dashboard-filters/presets",
                    body=json.dumps(
                        {"name": "Quality Momentum", "filters": {"minIc": "0.10", "mode": "win_prob"}}
                    ),
                    headers={"Content-Type": "application/json", "Origin": origin},
                )
                r = conn.getresponse()
                body = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 200)
                self.assertEqual(body["settings"]["activePresetName"], "Quality Momentum")
                self.assertEqual(len(body["settings"]["presets"]), 1)

                # 4. GET confirms persistence
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/api/preferences/dashboard-filters")
                r = conn.getresponse()
                body = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 200)
                self.assertEqual(body["settings"]["active"]["mode"], "win_prob")
                self.assertEqual(body["settings"]["presets"][0]["name"], "Quality Momentum")

                # 5. DELETE preset
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "DELETE",
                    "/api/preferences/dashboard-filters/presets/Quality%20Momentum",
                    headers={"Origin": origin},
                )
                r = conn.getresponse()
                body = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 200)
                self.assertEqual(body["settings"]["presets"], [])

                # 6. Deleting missing preset -> 404 with unquoted message (L2)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request(
                    "DELETE",
                    "/api/preferences/dashboard-filters/presets/Missing",
                    headers={"Origin": origin},
                )
                r = conn.getresponse()
                err_body = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 404)
                self.assertEqual(err_body["error"], "Filter preset 'Missing' not found.")
            finally:
                server.shutdown()
                server.server_close()


class TestPhase2BackendFixes(unittest.TestCase):
    """Targeted unit tests for H5 (DB), M1, M2, M3, M5 (parquet search), L1, L2, L3."""

    def test_h5_reliability_batch_allow_model_fallback_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = StockAppDatabase(Path(tmp_dir) / "rel_h5.db")
            db.save_model_evaluation(
                config_id="model_a",
                kind="single",
                window_start="2026-01-01",
                window_end="2026-03-31",
                trading_days=63,
                queries_per_date=64,
                top_k=5,
                is_strictly_oos=True,
                metrics={},
                equity_curves={},
                ticker_rows=[
                    {
                        "ticker": "AAPL",
                        "horizon": "2d",
                        "n_obs": 25,
                        "ts_ic_spearman": 0.15,
                        "dir_hit_rate": 0.60,
                    },
                    {
                        "ticker": "AAPL",
                        "horizon": "5d",
                        "n_obs": 25,
                        "ts_ic_spearman": 0.25,
                        "dir_hit_rate": 0.68,
                    },
                ],
            )
            db.save_model_evaluation(
                config_id="model_b",
                kind="single",
                window_start="2026-01-01",
                window_end="2026-03-31",
                trading_days=63,
                queries_per_date=64,
                top_k=5,
                is_strictly_oos=True,
                metrics={},
                equity_curves={},
                ticker_rows=[
                    {
                        "ticker": "AAPL",
                        "horizon": "2d",
                        "n_obs": 20,
                        "ts_ic_spearman": 0.09,
                        "dir_hit_rate": 0.55,
                    },
                ],
            )

            # 1. Exact model + horizon match
            res_exact = db.get_tickers_reliability_batch(
                ["AAPL"], config_id="model_a", horizon="5d", allow_model_fallback=False
            )
            self.assertIn("AAPL", res_exact)
            self.assertEqual(res_exact["AAPL"]["config_id"], "model_a")
            self.assertEqual(res_exact["AAPL"]["horizon"], "5d")
            self.assertTrue(res_exact["AAPL"]["is_active_model_match"])
            self.assertAlmostEqual(res_exact["AAPL"]["ts_ic_spearman"], 0.25)

            # 2. Same model missing requested horizon -> falls back to SAME model's preferred horizon (never model_a)
            res_same_model = db.get_tickers_reliability_batch(
                ["AAPL"], config_id="model_b", horizon="5d", allow_model_fallback=False
            )
            self.assertIn("AAPL", res_same_model)
            self.assertEqual(res_same_model["AAPL"]["config_id"], "model_b")
            self.assertEqual(res_same_model["AAPL"]["horizon"], "2d")
            self.assertTrue(res_same_model["AAPL"]["is_active_model_match"])
            self.assertAlmostEqual(res_same_model["AAPL"]["ts_ic_spearman"], 0.09)

            # 3. Untested model with allow_model_fallback=False -> {} (NEVER falls back to another model)
            res_none = db.get_tickers_reliability_batch(
                ["AAPL"], config_id="model_untested", horizon="2d", allow_model_fallback=False
            )
            self.assertEqual(res_none, {})

            # 4. Default allow_model_fallback=True preserves UI fallback behavior
            res_fallback = db.get_tickers_reliability_batch(
                ["AAPL"], config_id="model_untested", horizon="2d"
            )
            self.assertIn("AAPL", res_fallback)
            self.assertFalse(res_fallback["AAPL"]["is_active_model_match"])
            self.assertIn(res_fallback["AAPL"]["config_id"], ("model_a", "model_b"))

    def test_m1_m2_m3_l2_l3_db_filter_sanitization_and_presets(self) -> None:
        # M2: Long scientific notation & long decimals must not be truncated mid-exponent
        san_sci = StockAppDatabase.sanitize_dashboard_filter_state(
            {
                "minIc": "0.00000000000000001e5",
                "metricMin": "1.234567890123456789012345",
                "metricMax": "-0.00000000000000002e4",
            }
        )
        self.assertAlmostEqual(float(san_sci["minIc"]), 1e-12, places=18)
        self.assertAlmostEqual(float(san_sci["metricMin"]), 1.2345678901234567, places=12)
        self.assertAlmostEqual(float(san_sci["metricMax"]), -2e-13, places=18)

        # M3: String booleans coerce properly
        san_false = StockAppDatabase.sanitize_dashboard_filter_state(
            {"keepUnrated": "false", "shortlistOnly": "0", "collapsed": "no"}
        )
        self.assertFalse(san_false["keepUnrated"])
        self.assertFalse(san_false["shortlistOnly"])
        self.assertFalse(san_false["collapsed"])

        san_false2 = StockAppDatabase.sanitize_dashboard_filter_state(
            {"keepUnrated": "off", "shortlistOnly": "", "collapsed": "FALSE"}
        )
        self.assertFalse(san_false2["keepUnrated"])
        self.assertFalse(san_false2["shortlistOnly"])
        self.assertFalse(san_false2["collapsed"])

        san_true = StockAppDatabase.sanitize_dashboard_filter_state(
            {"keepUnrated": "true", "shortlistOnly": "1", "collapsed": "yes"}
        )
        self.assertTrue(san_true["keepUnrated"])
        self.assertTrue(san_true["shortlistOnly"])
        self.assertTrue(san_true["collapsed"])

        san_on = StockAppDatabase.sanitize_dashboard_filter_state(
            {"keepUnrated": "on", "shortlistOnly": True, "collapsed": "unknown"}
        )
        self.assertTrue(san_on["keepUnrated"])
        self.assertTrue(san_on["shortlistOnly"])
        self.assertFalse(san_on["collapsed"])

        # L3: ALLOWED_METRIC_RANGES allowlist per mode
        self.assertEqual(
            StockAppDatabase.sanitize_dashboard_filter_state(
                {"mode": "directional", "metricRange": "0.5_1.0"}
            )["metricRange"],
            "0.5_1.0",
        )
        self.assertEqual(
            StockAppDatabase.sanitize_dashboard_filter_state(
                {"mode": "directional", "metricRange": "sharpe_gt_50"}
            )["metricRange"],
            "all",
        )
        self.assertEqual(
            StockAppDatabase.sanitize_dashboard_filter_state(
                {"mode": "volatility", "metricRange": "vol_gt_6"}
            )["metricRange"],
            "vol_gt_6",
        )
        self.assertEqual(
            StockAppDatabase.sanitize_dashboard_filter_state(
                {"mode": "cone_sharpe", "metricRange": "sharpe_gt_50"}
            )["metricRange"],
            "sharpe_gt_50",
        )
        self.assertEqual(
            StockAppDatabase.sanitize_dashboard_filter_state(
                {"mode": "win_prob", "metricRange": "prob_gt_70"}
            )["metricRange"],
            "prob_gt_70",
        )
        self.assertEqual(
            StockAppDatabase.sanitize_dashboard_filter_state(
                {"mode": "win_prob", "metricRange": "vol_gt_6"}
            )["metricRange"],
            "all",
        )

        # M1 & L2 & L3 (BEGIN IMMEDIATE): preset validation + canonical casing + clean rollback
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = StockAppDatabase(Path(tmp_dir) / "preset_val.db")
            for bad_name in (
                ".",
                "..",
                "bad/name",
                "bad\\name",
                "bad\nname",
                "bad\r\n",
                "bad\tname",
                "bad\x00name",
                "bad\x7fname",
                "",
                "   ",
            ):
                with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_name!r}"):
                    db.save_dashboard_filter_preset(bad_name, {"mode": "directional"})

            with self.assertRaises(ValueError):
                db.save_dashboard_filter_preset(123, {"mode": "directional"})  # type: ignore[arg-type]

            db.save_dashboard_filter_preset("High IC Tech", {"minIc": "0.10"})
            # L2: save_dashboard_filter_settings stores matched preset's canonical casing
            saved = db.save_dashboard_filter_settings(
                {"minIc": "0.10"}, active_preset_name="high ic tech"
            )
            self.assertEqual(saved["activePresetName"], "High IC Tech")
            self.assertEqual(db.get_dashboard_filter_settings()["activePresetName"], "High IC Tech")

            # Missing preset KeyError triggers clean rollback and preserves existing presets
            with self.assertRaises(KeyError):
                db.delete_dashboard_filter_preset("DoesNotExist")
            self.assertEqual(len(db.get_dashboard_filter_settings()["presets"]), 1)

    def test_m1_l1_l2_l3_m5_http_endpoints(self) -> None:
        import http.client
        from unittest.mock import MagicMock

        from stock_app.market_data import MarketDataService

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            db = StockAppDatabase(root / "http_p2.db")
            db.upsert_shortlist_item("ZZZ_TECH", name="Zeta Tech", sector="Technology", universe="sp500")

            # Build lightweight MarketDataService with 130 fake stored tickers so we test beyond 120-row cutoff
            md = MarketDataService(data_dir=root / "data", config_dir=root / "cfg")
            fake_meta: Dict[str, Dict[str, str]] = {
                f"AAA{i:03d}": {
                    "name": f"Alpha {i}",
                    "sector": "Financials",
                    "universe": "sp500",
                }
                for i in range(130)
            }
            fake_meta["ZZZ_TECH"] = {
                "name": "Zeta Tech",
                "sector": "Technology",
                "universe": "sp500",
            }
            md.meta_lookup = fake_meta

            class _FakeParquetLoader:
                def list_stored_tickers(self, interval: str = "1d") -> List[str]:
                    return sorted(fake_meta.keys())

            md.loader = _FakeParquetLoader()  # type: ignore[assignment]

            bridge = object.__new__(MLStockBridge)
            bridge._db = db
            bridge._backtester = None
            bridge._active_run_id = "default"
            bridge.market_data = md
            rel_mock = MagicMock(
                return_value={"ZZZ_TECH": {"ticker": "ZZZ_TECH", "ts_ic_spearman": 0.12}}
            )
            bridge.get_tickers_reliability_batch = rel_mock  # type: ignore[method-assign]
            bridge.run_market_screening = MagicMock(return_value={"id": 1, "results": {}})  # type: ignore[method-assign]

            server = create_server(host="127.0.0.1", port=0, db=db, bridge=bridge)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            origin = f"http://127.0.0.1:{port}"

            def _req(method: str, path: str, payload: Any = None) -> tuple[int, Dict[str, Any]]:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                headers = {"Origin": origin}
                body = None
                if payload is not None:
                    headers["Content-Type"] = "application/json"
                    body = json.dumps(payload)
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                conn.close()
                return resp.status, data

            try:
                # M1: POST /api/preferences/dashboard-filters/presets rejects non-string name
                for bad_name in (True, 123, None, ["a"], {"a": 1}):
                    st, body = _req(
                        "POST",
                        "/api/preferences/dashboard-filters/presets",
                        {"name": bad_name, "filters": {"mode": "directional"}},
                    )
                    self.assertEqual(st, 400, f"Expected 400 for name={bad_name!r}")
                    self.assertFalse(body["ok"])

                # M1: DELETE trailing slash must NOT mangle and delete "foo"
                st, _ = _req(
                    "POST",
                    "/api/preferences/dashboard-filters/presets",
                    {"name": "foo", "filters": {"mode": "directional"}},
                )
                self.assertEqual(st, 200)
                st_slash, err_slash = _req("DELETE", "/api/preferences/dashboard-filters/presets/foo/")
                self.assertEqual(st_slash, 404)
                self.assertEqual(err_slash["error"], "Filter preset 'foo/' not found.")
                self.assertEqual(len(db.get_dashboard_filter_settings()["presets"]), 1)

                # Empty trailing slash preset name -> 400
                st_empty, _ = _req("DELETE", "/api/preferences/dashboard-filters/presets/")
                self.assertEqual(st_empty, 400)

                # L2: POST /api/preferences/dashboard-filters rejects non-string activePresetName
                for bad_active in (True, 42, ["foo"]):
                    st, _ = _req(
                        "POST",
                        "/api/preferences/dashboard-filters",
                        {"active": {"mode": "directional"}, "activePresetName": bad_active},
                    )
                    self.assertEqual(st, 400)

                # L1: POST /api/screen rejects JSON booleans for min_ticker_ic / min_ticker_hit_rate
                for screen_payload in (
                    {"universe": "sp500", "min_ticker_ic": True},
                    {"universe": "sp500", "min_ticker_ic": False},
                    {"universe": "sp500", "min_ticker_hit_rate": True},
                    {"universe": "sp500", "min_ticker_hit_rate": False},
                ):
                    st, body = _req("POST", "/api/screen", screen_payload)
                    self.assertEqual(st, 400, f"Expected 400 for {screen_payload!r}")
                    self.assertFalse(body["ok"])
                bridge.run_market_screening.assert_not_called()

                # M5: GET /api/parquet/search sector filter finds ZZZ_TECH beyond first 120 alphabetical rows
                rel_mock.reset_mock()
                st, body = _req("GET", "/api/parquet/search?sector=Technology&limit=10")
                self.assertEqual(st, 200)
                self.assertEqual([x["ticker"] for x in body["tickers"]], ["ZZZ_TECH"])
                self.assertEqual(body["tickers"][0]["reliability"]["ts_ic_spearman"], 0.12)
                rel_mock.assert_called_once()

                # M5: shortlist=1 filters server-side to shortlisted tickers
                st, body = _req("GET", "/api/parquet/search?shortlist=1&limit=10")
                self.assertEqual(st, 200)
                self.assertEqual([x["ticker"] for x in body["tickers"]], ["ZZZ_TECH"])

                # M5: limit safely clamped to [1, 2500]
                st, body = _req("GET", "/api/parquet/search?limit=0")
                self.assertEqual(st, 200)
                self.assertEqual(body["count"], 1)
                st, body = _req("GET", "/api/parquet/search?limit=99999")
                self.assertEqual(st, 200)
                self.assertEqual(body["count"], 131)

                # L3: GET /api/parquet/search with interval=1h skips attaching 2d reliability
                rel_mock.reset_mock()
                st, body = _req("GET", "/api/parquet/search?sector=Technology&interval=1h")
                self.assertEqual(st, 200)
                self.assertEqual([x["ticker"] for x in body["tickers"]], ["ZZZ_TECH"])
                self.assertNotIn("reliability", body["tickers"][0])
                rel_mock.assert_not_called()

                # M5: Empty shortlist returns empty result list
                db.remove_shortlist_item("ZZZ_TECH")
                st, body = _req("GET", "/api/parquet/search?shortlist=true&limit=10")
                self.assertEqual(st, 200)
                self.assertEqual(body["tickers"], [])
                self.assertEqual(body["count"], 0)
            finally:
                server.shutdown()
                server.server_close()


class TestPhase3BackendFixes(unittest.TestCase):
    """Regression tests for M4 (horizon fallback), M5 (screening badges), L8 (overview 1h),
    L9 (underscore numeric literals), plus preset cap, corrupted JSON recovery, and CSRF/400."""

    def test_m4_reliability_batch_same_model_horizon_fallback_with_allow_model_fallback_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = StockAppDatabase(Path(tmp_dir) / "rel_m4.db")
            db.save_model_evaluation(
                config_id="model_a",
                kind="single",
                window_start="2026-01-01",
                window_end="2026-03-31",
                trading_days=63,
                queries_per_date=64,
                top_k=5,
                is_strictly_oos=True,
                metrics={},
                equity_curves={},
                ticker_rows=[
                    {
                        "ticker": "AAPL",
                        "horizon": "5d",
                        "n_obs": 25,
                        "ts_ic_spearman": 0.25,
                        "dir_hit_rate": 0.68,
                    },
                ],
            )
            db.save_model_evaluation(
                config_id="model_b",
                kind="single",
                window_start="2026-01-01",
                window_end="2026-03-31",
                trading_days=63,
                queries_per_date=64,
                top_k=5,
                is_strictly_oos=True,
                metrics={},
                equity_curves={},
                ticker_rows=[
                    {
                        "ticker": "AAPL",
                        "horizon": "2d",
                        "n_obs": 20,
                        "ts_ic_spearman": 0.11,
                        "dir_hit_rate": 0.57,
                    },
                ],
            )

            # model_b lacks 5d but has 2d; even with allow_model_fallback=True, must stay on model_b (2d)
            res = db.get_tickers_reliability_batch(
                ["AAPL"], config_id="model_b", horizon="5d", allow_model_fallback=True
            )
            self.assertIn("AAPL", res)
            self.assertEqual(res["AAPL"]["config_id"], "model_b")
            self.assertEqual(res["AAPL"]["horizon"], "2d")
            self.assertTrue(res["AAPL"]["is_active_model_match"])
            self.assertAlmostEqual(res["AAPL"]["ts_ic_spearman"], 0.11)

            # When no model has 10d, model_b still falls back to its own 2d instead of returning {}
            res_10d = db.get_tickers_reliability_batch(
                ["AAPL"], config_id="model_b", horizon="10d", allow_model_fallback=True
            )
            self.assertIn("AAPL", res_10d)
            self.assertEqual(res_10d["AAPL"]["config_id"], "model_b")
            self.assertEqual(res_10d["AAPL"]["horizon"], "2d")
            self.assertTrue(res_10d["AAPL"]["is_active_model_match"])

            # Untested model with allow_model_fallback=True still falls back to model_a's 5d
            res_untested = db.get_tickers_reliability_batch(
                ["AAPL"], config_id="model_untested", horizon="5d", allow_model_fallback=True
            )
            self.assertIn("AAPL", res_untested)
            self.assertEqual(res_untested["AAPL"]["config_id"], "model_a")
            self.assertEqual(res_untested["AAPL"]["horizon"], "5d")
            self.assertFalse(res_untested["AAPL"]["is_active_model_match"])

    def test_m5_attach_screening_reliability_respects_filter_horizon_and_strict_model(self) -> None:
        from unittest.mock import MagicMock
        from stock_app.server import _attach_screening_reliability

        with tempfile.TemporaryDirectory() as tmp_dir:
            db = StockAppDatabase(Path(tmp_dir) / "rel_m5.db")
            db.save_model_evaluation(
                config_id="model_a",
                kind="single",
                window_start="2026-01-01",
                window_end="2026-03-31",
                trading_days=63,
                queries_per_date=64,
                top_k=5,
                is_strictly_oos=True,
                metrics={},
                equity_curves={},
                ticker_rows=[
                    {
                        "ticker": "NVDA",
                        "horizon": "2d",
                        "n_obs": 25,
                        "ts_ic_spearman": 0.05,
                        "dir_hit_rate": 0.51,
                    },
                    {
                        "ticker": "NVDA",
                        "horizon": "5d",
                        "n_obs": 25,
                        "ts_ic_spearman": 0.28,
                        "dir_hit_rate": 0.72,
                    },
                ],
            )
            bridge = object.__new__(MLStockBridge)
            bridge._lock = threading.Lock()
            bridge._db = db
            bridge._active_run_id = "model_a"

            # 1. Active reliability_filter with horizon=5d attaches 5d badge (not 2d)
            run_5d = {
                "run_id": "model_a",
                "resolution": "1d",
                "horizon_unit": "d",
                "results": {
                    "top_bullish": [{"ticker": "NVDA"}],
                    "target_horizon": 5,
                    "reliability_filter": {
                        "active": True,
                        "matched_config_id": "model_a",
                        "horizon": "5d",
                    },
                },
            }
            _attach_screening_reliability(bridge, run_5d)
            self.assertIn("NVDA", run_5d["ticker_reliability"])
            self.assertEqual(run_5d["ticker_reliability"]["NVDA"]["horizon"], "5d")
            self.assertAlmostEqual(run_5d["ticker_reliability"]["NVDA"]["ts_ic_spearman"], 0.28)

            # 2. Active reliability_filter on untested model (keep_unrated=True) must NOT leak model_a badges
            run_untested = {
                "run_id": "model_untested",
                "resolution": "1d",
                "horizon_unit": "d",
                "results": {
                    "top_bullish": [{"ticker": "NVDA"}],
                    "reliability_filter": {
                        "active": True,
                        "matched_config_id": None,
                        "horizon": "5d",
                        "keep_unrated": True,
                    },
                },
            }
            _attach_screening_reliability(bridge, run_untested)
            self.assertEqual(run_untested["ticker_reliability"], {})

            # 3. Verify allow_model_fallback=False and horizon are passed to bridge when supported
            mock_bridge = MagicMock()
            mock_bridge.active_run_id = "model_a"
            mock_bridge.get_tickers_reliability_batch.return_value = {}
            _attach_screening_reliability(mock_bridge, dict(run_5d))
            mock_bridge.get_tickers_reliability_batch.assert_called_once_with(
                ["NVDA"],
                config_id="model_a",
                horizon="5d",
                allow_model_fallback=False,
            )

            # 4. Without reliability_filter, target_horizon still forwards horizon and allow_model_fallback=True
            mock_bridge.get_tickers_reliability_batch.reset_mock()
            run_target_only = {
                "run_id": "model_a",
                "resolution": "1d",
                "horizon_unit": "d",
                "results": {
                    "top_bullish": [{"ticker": "NVDA"}],
                    "target_horizon": 5,
                    "reliability_filter": None,
                },
            }
            _attach_screening_reliability(mock_bridge, run_target_only)
            mock_bridge.get_tickers_reliability_batch.assert_called_once_with(
                ["NVDA"],
                config_id="model_a",
                horizon="5d",
                allow_model_fallback=True,
            )

    def test_l8_overview_skips_daily_reliability_for_1h_rows(self) -> None:
        import http.client
        from unittest.mock import MagicMock

        with tempfile.TemporaryDirectory() as tmp_dir:
            db = StockAppDatabase(Path(tmp_dir) / "overview_1h.db")
            base_pred = {
                "name": "Apple",
                "sector": "Technology",
                "universe": "sp500",
                "is_index": False,
                "anchor_date": "2026-12-20",
                "anchor_close": 200.0,
                "milestones": [1, 2],
                "quantiles": [0.1, 0.5, 0.9],
                "cone": [],
                "summary": {"cum2d_ret_50": 0.02},
                "model_type": "test",
                "lookback": 60,
            }
            db.save_prediction(
                **base_pred,
                ticker="AAPL",
                resolution="1d",
                horizon_unit="d",
                source="manual",
                run_id="model_a",
            )
            db.save_prediction(
                **{**base_pred, "name": "Tesla"},
                ticker="TSLA",
                resolution="1h",
                horizon_unit="h",
                source="manual",
                run_id="model_a",
            )

            bridge = object.__new__(MLStockBridge)
            bridge._lock = threading.Lock()
            bridge._db = db
            bridge._backtester = None
            bridge._active_run_id = "model_a"
            bridge.jobs = MagicMock()
            bridge.jobs.list_jobs.return_value = []
            bridge.get_system_status = MagicMock(return_value={"active_run_id": "model_a"})  # type: ignore[method-assign]
            rel_mock = MagicMock(
                return_value={
                    "AAPL": {"ticker": "AAPL", "horizon": "2d", "ts_ic_spearman": 0.14},
                    "TSLA": {"ticker": "TSLA", "horizon": "2d", "ts_ic_spearman": 0.19},
                }
            )
            bridge.get_tickers_reliability_batch = rel_mock  # type: ignore[method-assign]

            server = create_server(host="127.0.0.1", port=0, db=db, bridge=bridge)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                # 1. GET /api/overview?resolution=1h skips batch call and sets reliability=None
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/api/overview?resolution=1h")
                r = conn.getresponse()
                body_1h = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 200)
                rel_mock.assert_not_called()
                self.assertEqual(len(body_1h["tracked_stocks"]), 1)
                self.assertEqual(body_1h["tracked_stocks"][0]["ticker"], "TSLA")
                self.assertIsNone(body_1h["tracked_stocks"][0]["reliability"])
                self.assertIsNone(body_1h["prediction_history"][0]["reliability"])

                # 2. Mixed GET /api/overview queries only 1d ticker (AAPL) and leaves 1h ticker (TSLA) None
                rel_mock.reset_mock()
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/api/overview")
                r = conn.getresponse()
                body_all = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 200)
                rel_mock.assert_called_once_with(["AAPL"], config_id="model_a")
                by_sym = {s["ticker"]: s for s in body_all["tracked_stocks"]}
                self.assertEqual(by_sym["AAPL"]["reliability"]["ts_ic_spearman"], 0.14)
                self.assertIsNone(by_sym["TSLA"]["reliability"])
                hist_by_sym = {p["ticker"]: p for p in body_all["prediction_history"]}
                self.assertEqual(hist_by_sym["AAPL"]["reliability"]["ts_ic_spearman"], 0.14)
                self.assertIsNone(hist_by_sym["TSLA"]["reliability"])
            finally:
                server.shutdown()
                server.server_close()

    def test_l9_underscore_numeric_literals_rejected_and_corrupted_json_and_preset_cap(self) -> None:
        # L9: Python numeric-literal underscores must not be persisted (JS Number() parses as NaN)
        san = StockAppDatabase.sanitize_dashboard_filter_state(
            {
                "metricMin": "1_000",
                "metricMax": "2_500.5",
                "minIc": "0.0_5",
                "minHitRate": "5_5",
            }
        )
        self.assertEqual(san["metricMin"], "")
        self.assertEqual(san["metricMax"], "")
        self.assertEqual(san["minIc"], "")
        self.assertEqual(san["minHitRate"], "")

        # Valid numeric strings remain intact
        san_ok = StockAppDatabase.sanitize_dashboard_filter_state(
            {"metricMin": "-1.5", "metricMax": "1000", "minIc": "0.05", "minHitRate": "55"}
        )
        self.assertEqual(san_ok["metricMin"], "-1.5")
        self.assertEqual(san_ok["metricMax"], "1000")
        self.assertEqual(san_ok["minIc"], "0.05")
        self.assertEqual(san_ok["minHitRate"], "55")

        with tempfile.TemporaryDirectory() as tmp_dir:
            db = StockAppDatabase(Path(tmp_dir) / "cap_corrupt.db")

            # Corrupted JSON recovery (invalid JSON and non-dict JSON)
            for bad_json in ("{not-valid-json", "[1, 2, 3]", "null", '"just a string"'):
                with db._connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO app_settings (key, value) VALUES (?, ?)
                        ON CONFLICT(key) DO UPDATE SET value = excluded.value
                        """,
                        (db.DASHBOARD_FILTERS_SETTING_KEY, bad_json),
                    )
                    conn.commit()
                recovered = db.get_dashboard_filter_settings()
                self.assertEqual(recovered["active"], db.default_dashboard_filters())
                self.assertEqual(recovered["presets"], [])
                self.assertEqual(recovered["activePresetName"], "")

            # Subsequent write recovers storage cleanly
            saved = db.save_dashboard_filter_settings({"search": "MSFT"})
            self.assertEqual(saved["active"]["search"], "MSFT")

            # Preset cap: MAX_DASHBOARD_FILTER_PRESETS = 30
            self.assertEqual(db.MAX_DASHBOARD_FILTER_PRESETS, 30)
            for i in range(db.MAX_DASHBOARD_FILTER_PRESETS):
                db.save_dashboard_filter_preset(f"Preset {i:02d}", {"search": f"T{i}"})
            self.assertEqual(len(db.get_dashboard_filter_settings()["presets"]), 30)

            # Updating an existing preset at cap still succeeds
            updated = db.save_dashboard_filter_preset("preset 00", {"search": "UPDATED"})
            self.assertEqual(len(updated["presets"]), 30)
            self.assertEqual(updated["presets"][0]["filters"]["search"], "UPDATED")

            # Adding a 31st distinct preset raises ValueError
            with self.assertRaisesRegex(ValueError, "Maximum of 30"):
                db.save_dashboard_filter_preset("Preset 30", {"search": "OVER"})

    def test_dashboard_filters_csrf_403_and_invalid_input_400(self) -> None:
        import http.client

        with tempfile.TemporaryDirectory() as tmp_dir:
            db = StockAppDatabase(Path(tmp_dir) / "csrf_400.db")
            bridge = object.__new__(MLStockBridge)
            bridge._db = db
            bridge._backtester = None
            bridge._active_run_id = "default"
            server = create_server(host="127.0.0.1", port=0, db=db, bridge=bridge)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            good_origin = f"http://127.0.0.1:{port}"
            bad_origin = "http://evil.example.com"

            def _req(
                method: str,
                path: str,
                payload: Any = None,
                origin_hdr: Any = good_origin,
                raw_body: Any = None,
            ) -> tuple[int, Dict[str, Any]]:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                headers: Dict[str, str] = {}
                if origin_hdr is not None:
                    headers["Origin"] = origin_hdr
                body = raw_body
                if payload is not None:
                    headers["Content-Type"] = "application/json"
                    body = json.dumps(payload)
                elif raw_body is not None:
                    headers["Content-Type"] = "application/json"
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                data = json.loads(resp.read().decode("utf-8"))
                conn.close()
                return resp.status, data

            try:
                # 1. CSRF 403 on bad Origin across POST/DELETE dashboard-filters endpoints
                for method, path, payload in (
                    ("POST", "/api/preferences/dashboard-filters", {"active": {"search": "X"}}),
                    (
                        "POST",
                        "/api/preferences/dashboard-filters/presets",
                        {"name": "P1", "filters": {"search": "X"}},
                    ),
                    ("DELETE", "/api/preferences/dashboard-filters/presets/P1", None),
                ):
                    st, body = _req(method, path, payload=payload, origin_hdr=bad_origin)
                    self.assertEqual(st, 403, f"Expected 403 for {method} {path} with bad Origin")
                    self.assertFalse(body["ok"])

                # 2. Invalid inputs -> 400 on POST /api/preferences/dashboard-filters
                for bad_payload in (
                    {},
                    {"active": "not-a-dict"},
                    {"active": [1, 2]},
                    {"active": None},
                ):
                    st, body = _req("POST", "/api/preferences/dashboard-filters", payload=bad_payload)
                    self.assertEqual(st, 400, f"Expected 400 for {bad_payload!r}")
                    self.assertFalse(body["ok"])

                # Malformed JSON -> 400
                st_mal, body_mal = _req(
                    "POST", "/api/preferences/dashboard-filters", raw_body="{broken-json"
                )
                self.assertEqual(st_mal, 400)
                self.assertFalse(body_mal["ok"])

                # 3. Invalid inputs -> 400 on POST /api/preferences/dashboard-filters/presets
                for bad_preset in (
                    {"name": "Valid", "filters": "not-a-dict"},
                    {"name": "Valid"},
                    {"name": "bad/slash", "filters": {"mode": "directional"}},
                    {"name": "x" * 61, "filters": {"mode": "directional"}},
                    {"name": "   ", "filters": {"mode": "directional"}},
                ):
                    st, body = _req(
                        "POST", "/api/preferences/dashboard-filters/presets", payload=bad_preset
                    )
                    self.assertEqual(st, 400, f"Expected 400 for {bad_preset!r}")
                    self.assertFalse(body["ok"])

                # 4. Preset cap exceeded via HTTP -> 400
                for i in range(db.MAX_DASHBOARD_FILTER_PRESETS):
                    st, _ = _req(
                        "POST",
                        "/api/preferences/dashboard-filters/presets",
                        payload={"name": f"Cap {i:02d}", "filters": {"mode": "directional"}},
                    )
                    self.assertEqual(st, 200)
                st_cap, body_cap = _req(
                    "POST",
                    "/api/preferences/dashboard-filters/presets",
                    payload={"name": "Cap Over", "filters": {"mode": "directional"}},
                )
                self.assertEqual(st_cap, 400)
                self.assertIn("Maximum of 30", body_cap["error"])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
