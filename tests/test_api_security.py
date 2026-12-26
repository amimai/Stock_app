"""Security, CSRF, and Route Validation Tests for Stock_app.

Verifies:
1. Directory traversal rejection in path resolution and model selection.
2. Unknown model run_id handling (404 / FileNotFoundError) without DB misattribution.
3. Invalid route ID format integer conversion safety (400 Bad Request).
4. Market pool cache invalidation on model switching.
5. CSRF protection via Origin and Host header validation.
6. Quantile reconstruction without 0-width probability bands.
"""

from __future__ import annotations

from http import HTTPStatus
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict
import unittest
import urllib.error
import urllib.request

import numpy as np

# Ensure Stock_app root is in sys.path
APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.bridge import MLStockBridge
from stock_app.db import StockAppDatabase
from stock_app.server import StockAppRequestHandler, create_server


class TestApiSecurityAndValidation(unittest.TestCase):
    """End-to-end security and route validation test suite."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_api_sec.db"
        self.db = StockAppDatabase(self.db_path)
        self.bridge = MLStockBridge(self.db)
        self.server = create_server("127.0.0.1", 0, db=self.db, bridge=self.bridge)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.temp_dir.cleanup()

    def _make_request(
        self,
        path: str,
        method: str = "GET",
        data: Any = None,
        headers: Dict[str, str] | None = None,
    ) -> tuple[int, Dict[str, Any]]:
        url = f"http://127.0.0.1:{self.port}{path}"
        req_headers = headers.copy() if headers else {}
        body = None
        if data is not None:
            body = json.dumps(data).encode("utf-8")
            if "Content-Type" not in req_headers:
                req_headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
                return resp.status, resp_data
        except urllib.error.HTTPError as err:
            err_data = json.loads(err.read().decode("utf-8"))
            return err.code, err_data

    # 1. Invalid Route ID Format Tests
    def test_get_screen_invalid_id_format(self) -> None:
        status, data = self._make_request("/api/screen/not-an-int")
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data["ok"])
        self.assertEqual(data["error"], "Invalid ID format")

    def test_get_prediction_invalid_id_format(self) -> None:
        status, data = self._make_request("/api/prediction/abc123xyz")
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data["ok"])
        self.assertEqual(data["error"], "Invalid ID format")

    def test_delete_prediction_invalid_id_format(self) -> None:
        status, data = self._make_request("/api/prediction/invalid-id", method="DELETE")
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data["ok"])
        self.assertEqual(data["error"], "Invalid ID format")

    def test_delete_screen_invalid_id_format(self) -> None:
        status, data = self._make_request("/api/screen/invalid-id", method="DELETE")
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data["ok"])
        self.assertEqual(data["error"], "Invalid ID format")

    # 2. Directory Traversal Rejection Tests
    def test_path_traversal_in_select_model(self) -> None:
        status, data = self._make_request(
            "/api/models/select",
            method="POST",
            data={"run_id": "../../etc/passwd", "promote_to_root": False},
        )
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data["ok"])
        self.assertIn("Path traversal detected", data["error"])

    def test_path_traversal_absolute_path_in_select_model(self) -> None:
        status, data = self._make_request(
            "/api/models/select",
            method="POST",
            data={"run_id": "/tmp/malicious.pt", "promote_to_root": False},
        )
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data["ok"])
        self.assertIn("Path traversal detected", data["error"])

    def test_get_model_detail_traversal(self) -> None:
        status, data = self._make_request("/api/models/..%2F..%2Fetc%2Fpasswd")
        self.assertEqual(status, HTTPStatus.NOT_FOUND)
        self.assertFalse(data["ok"])
        self.assertIn("not found", data["error"])

    # 3. Unknown run_id Handling & DB Attribution Safety
    def test_unknown_run_id_returns_404_in_select(self) -> None:
        status, data = self._make_request(
            "/api/models/select",
            method="POST",
            data={"run_id": "totally_fake_run_12345", "promote_to_root": False},
        )
        self.assertEqual(status, HTTPStatus.NOT_FOUND)
        self.assertFalse(data["ok"])
        self.assertIn("not found", data["error"])

    def test_unknown_run_id_returns_404_in_get_detail(self) -> None:
        status, data = self._make_request("/api/models/totally_fake_run_12345")
        self.assertEqual(status, HTTPStatus.NOT_FOUND)
        self.assertFalse(data["ok"])
        self.assertIn("not found", data["error"])

    def test_unknown_run_id_in_predict_no_misattribution(self) -> None:
        fake_run = "fake_model_run_injection_attempt"
        status, data = self._make_request(
            "/api/predict",
            method="POST",
            data={"ticker": "AAPL", "model_run": fake_run},
        )
        self.assertEqual(status, HTTPStatus.NOT_FOUND)
        self.assertFalse(data["ok"])

        # Check DB to ensure no prediction was saved under the fake run_id
        saved_preds = self.db.get_prediction_history(model_run=fake_run)
        self.assertEqual(len(saved_preds), 0)

    # 4. CSRF Origin / Host Header Validation Tests
    def test_csrf_external_origin_rejected(self) -> None:
        headers = {"Origin": "http://evil.com"}
        status, data = self._make_request(
            "/api/models/select",
            method="POST",
            data={"run_id": "default", "promote_to_root": False},
            headers=headers,
        )
        self.assertEqual(status, HTTPStatus.FORBIDDEN)
        self.assertFalse(data["ok"])
        self.assertIn("CSRF check failed", data["error"])

    def test_csrf_delete_external_origin_rejected(self) -> None:
        headers = {"Origin": "https://malicious-site.org"}
        status, data = self._make_request(
            "/api/prediction/1",
            method="DELETE",
            headers=headers,
        )
        self.assertEqual(status, HTTPStatus.FORBIDDEN)
        self.assertFalse(data["ok"])
        self.assertIn("CSRF check failed", data["error"])

    def test_csrf_matching_origin_allowed(self) -> None:
        headers = {"Origin": f"http://127.0.0.1:{self.port}"}
        status, data = self._make_request(
            "/api/models/select",
            method="POST",
            data={"run_id": "default", "promote_to_root": False},
            headers=headers,
        )
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(data["ok"])

    def test_csrf_loopback_localhost_allowed(self) -> None:
        headers = {"Origin": f"http://localhost:{self.port}"}
        status, data = self._make_request(
            "/api/models/select",
            method="POST",
            data={"run_id": "default", "promote_to_root": False},
            headers=headers,
        )
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(data["ok"])

    # 5. Model Switching Cache Invalidation
    def test_market_pool_cache_invalidation_on_model_switch(self) -> None:
        self.bridge.market_data._market_pool_cache = [("DUMMY", np.ones((60, 16), dtype=np.float32))]
        self.assertIsNotNone(self.bridge.market_data._market_pool_cache)

        # Switch active model
        self.bridge.set_active_model("default")
        self.assertTrue(
            self.bridge.market_data._market_pool_cache is None
            or len(self.bridge.market_data._market_pool_cache) == 0
        )

    # 6. Quantile Non-zero Band Width Test
    def test_screen_row_to_prediction_payload_no_zero_width_bands(self) -> None:
        dummy_row = {
            "ticker": "TEST",
            "name": "Test Co",
            "sector": "Technology",
            "universe": "sp500",
            "last_date": "2026-03-01",
            "last_close": 100.0,
            "day1_ret_50": 0.02,
            "cum2d_ret_10": 0.01,
            "cum2d_ret_50": 0.03,
            "cum2d_ret_90": 0.05,
            "volatility_spread": 0.04,
        }
        milestones = [1, 2]
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        payload = self.bridge.screening.screen_row_to_prediction_payload(
            row=dummy_row,
            milestones=milestones,
            quantiles=quantiles,
            screen_category="bullish",
            model_type="patchtst",
            lookback=60,
        )

        cone = payload["cone"]
        for milestone_item in cone["milestones"]:
            returns_map = milestone_item["returns"]
            prices_map = milestone_item["prices"]

            # Verify that 50% band (q25 to q75) has non-zero width
            self.assertIn("q25", returns_map)
            self.assertIn("q75", returns_map)
            band_50_width = returns_map["q75"] - returns_map["q25"]
            self.assertGreater(band_50_width, 0.0)

            # Verify that 80% band (q10 to q90) has non-zero width
            self.assertIn("q10", returns_map)
            self.assertIn("q90", returns_map)
            band_80_width = returns_map["q90"] - returns_map["q10"]
            self.assertGreater(band_80_width, 0.0)

            # Prices should strictly ascend across quantiles
            self.assertLess(prices_map["q10"], prices_map["q50"])
            self.assertLess(prices_map["q50"], prices_map["q90"])


class TestH5PathTraversalAndValidation(unittest.TestCase):
    """H5: Path traversal hardening in _serve_static, universe config, and ticker/interval routes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        root = Path(cls.temp_dir.name)
        cls.static_dir = root / "static"
        cls.static_dir.mkdir(parents=True, exist_ok=True)
        (cls.static_dir / "index.html").write_text("<html>ok</html>", encoding="utf-8")

        # Sibling directory with matching prefix ("static_secret" starts with "static")
        cls.sibling_secret = root / "static_secret"
        cls.sibling_secret.mkdir(parents=True, exist_ok=True)
        (cls.sibling_secret / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")

        cls.db_path = root / "test_h5_sec.db"
        cls.db = StockAppDatabase(cls.db_path)
        cls.bridge = MLStockBridge(cls.db)
        cls.server = create_server(
            "127.0.0.1",
            0,
            db=cls.db,
            bridge=cls.bridge,
            static_dir=cls.static_dir,
        )
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.2)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.temp_dir.cleanup()

    def _raw_get(self, path: str) -> tuple[int, bytes]:
        url = f"http://127.0.0.1:{self.port}{path}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read()

    def _json_request(
        self, path: str, method: str = "GET", data: Any = None
    ) -> tuple[int, Dict[str, Any]]:
        url = f"http://127.0.0.1:{self.port}{path}"
        headers: Dict[str, str] = {}
        body = None
        if data is not None:
            body = json.dumps(data).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_serve_static_sibling_prefix_bypass_blocked(self) -> None:
        status, body = self._raw_get("/static/index.html")
        self.assertEqual(status, HTTPStatus.OK)
        self.assertIn(b"ok", body)

        for bad_path in (
            "/static/../static_secret/secret.txt",
            "/static/..%2Fstatic_secret%2Fsecret.txt",
            "/static//etc/passwd",
        ):
            status, body = self._raw_get(bad_path)
            self.assertEqual(status, HTTPStatus.NOT_FOUND, f"Expected 404 for {bad_path}")
            self.assertNotIn(b"TOP_SECRET", body)

    def test_universe_config_traversal_rejected_sync_and_async(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_dir = tmp_path / "configs"
            cfg_dir.mkdir()
            (tmp_path / "outside.json").write_text(
                json.dumps({"tickers": ["LEAKED"]}), encoding="utf-8"
            )
            orig_cfg = self.bridge.market_data.config_dir
            self.bridge.market_data.config_dir = cfg_dir
            try:
                with self.assertRaises(ValueError):
                    self.bridge.market_data.resolve_universe_selection(["../outside"])
            finally:
                self.bridge.market_data.config_dir = orig_cfg

        for async_flag in (False, True):
            status, data = self._json_request(
                "/api/screen",
                method="POST",
                data={"universes": ["../outside"], "async_job": async_flag},
            )
            self.assertEqual(status, HTTPStatus.BAD_REQUEST)
            self.assertFalse(data["ok"])

    def test_ticker_and_interval_traversal_rejected_on_http_routes(self) -> None:
        # GET routes
        for path in (
            "/api/stock/..%2F..%2Fetc%2Fpasswd",
            "/api/stock/AAPL?interval=..%2F..%2Fcheckpoints",
            "/api/parquet/search?interval=../../checkpoints",
        ):
            status, data = self._json_request(path, method="GET")
            self.assertEqual(status, HTTPStatus.BAD_REQUEST, f"Expected 400 for GET {path}")
            self.assertFalse(data["ok"])

        # POST routes
        post_cases = [
            ("/api/predict", {"ticker": "../secret", "interval": "1d"}),
            ("/api/predict", {"ticker": "AAPL", "interval": "../1d"}),
            ("/api/cache/refresh", {"tickers": ["../../evil"], "interval": "1d"}),
            ("/api/cache/refresh", {"tickers": ["AAPL"], "interval": "../1d"}),
            ("/api/shortlist", {"ticker": "../EVIL"}),
            ("/api/screen", {"universes": ["sp500"], "interval": "../1d"}),
        ]
        for path, payload in post_cases:
            status, data = self._json_request(path, method="POST", data=payload)
            self.assertEqual(
                status, HTTPStatus.BAD_REQUEST, f"Expected 400 for POST {path} {payload}"
            )
            self.assertFalse(data["ok"])

        # DELETE shortlist route
        status, data = self._json_request("/api/shortlist/..%2FEVIL", method="DELETE")
        self.assertEqual(status, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data["ok"])

    def test_validate_ticker_and_interval_unit_cases(self) -> None:
        from stock_app.market_data import (
            validate_interval,
            validate_ticker,
            validate_universe_name,
        )

        valid_tickers = [
            "AAPL",
            "V",
            "BRK-B",
            "BRK.B",
            "^GSPC",
            "^VIX",
            "0005.HK",
            "005930.KS",
            "BTC-USD",
            "EURUSD=X",
            "CL=F",
            "DX-Y.NYB",
            "000001.SS",
            "PE&OLES.MX",
            "M&M.NS",
        ]
        for sym in valid_tickers:
            self.assertEqual(validate_ticker(sym), sym)

        invalid_tickers = [
            "",
            ".",
            "..",
            "../AAPL",
            "AAPL/B",
            "AAPL\\B",
            "AAPL..HK",
            "AAPL&&B",
            "&AAPL",
            "AAPL&",
            ".AAPL",
            "AAPL.",
            "^",
            "AAPL\x00",
            "A" * 40,
        ]
        for sym in invalid_tickers:
            with self.assertRaises(ValueError, msg=f"Should reject ticker {sym!r}"):
                validate_ticker(sym)

        self.assertEqual(validate_interval("1d"), "1d")
        self.assertEqual(validate_interval("1h"), "1h")
        self.assertEqual(validate_interval("auto", allow_auto=True), "auto")
        self.assertEqual(validate_interval("both", allow_both=True), "both")
        with self.assertRaises(ValueError):
            validate_interval("auto")
        with self.assertRaises(ValueError):
            validate_interval("both")
        for bad_iv in ("../1d", "1d/..", "5m", ""):
            with self.assertRaises(ValueError):
                validate_interval(bad_iv, allow_auto=True, allow_both=True)

        self.assertEqual(validate_universe_name("sp500"), "sp500")
        for bad_u in ("../outside", "a/b", "a\\b", "sp500\x00", ""):
            with self.assertRaises(ValueError):
                validate_universe_name(bad_u)


if __name__ == "__main__":
    unittest.main()
