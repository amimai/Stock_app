"""Unit tests for M1, M2, and M4 fixes in stock_app/server.py."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch
import urllib.error
import urllib.request

from stock_app.db import StockAppDatabase
import stock_app.server as server_mod
from stock_app.server import create_server


class _StubBridge:
    """Minimal bridge stub for HTTP server tests."""

    def __init__(self) -> None:
        self.active_model = "model_a"
        self.get_system_status = MagicMock(return_value={"status": "ok"})
        self.set_active_model = MagicMock(return_value={"ok": True, "active_model": "model_a"})
        self.get_ticker_info = MagicMock(return_value={})
        self.save_ensemble_config = MagicMock(
            side_effect=lambda **kwargs: {
                "config_id": kwargs.get("config_id") or "ens_test_1",
                "name": kwargs.get("name", "Test Ensemble"),
            }
        )


def _http_request(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict, str]:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        headers=req_headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw), raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, json.loads(raw), raw


class TestM1ShortlistTags(unittest.TestCase):
    """M1: POST /api/shortlist preserves tags when omitted/null and validates list type."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self._tmpdir.name) / "test.db")
        self.bridge = _StubBridge()
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            db=self.db,
            bridge=self.bridge,
        )
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2)
        self._tmpdir.cleanup()

    def test_omitted_and_null_tags_preserve_existing_and_empty_clears(self) -> None:
        # 1. Create with tags
        status, data, _ = _http_request(
            self.port,
            "POST",
            "/api/shortlist",
            json.dumps({"ticker": "AAPL", "tags": ["core", "bullish"], "note": "initial"}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(data["item"]["tags"], ["core", "bullish"])

        # 2. Update without 'tags' key preserves existing tags
        status, data, _ = _http_request(
            self.port,
            "POST",
            "/api/shortlist",
            json.dumps({"ticker": "AAPL", "note": "updated", "anchor_price": 210.5}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["item"]["note"], "updated")
        self.assertEqual(data["item"]["anchor_price"], 210.5)
        self.assertEqual(data["item"]["tags"], ["core", "bullish"])

        # 3. Update with explicit tags=null preserves existing tags
        status, data, _ = _http_request(
            self.port,
            "POST",
            "/api/shortlist",
            json.dumps({"ticker": "AAPL", "tags": None, "note": "null tags"}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["item"]["tags"], ["core", "bullish"])

        # 4. Update with explicit tags=[] clears existing tags
        status, data, _ = _http_request(
            self.port,
            "POST",
            "/api/shortlist",
            json.dumps({"ticker": "AAPL", "tags": []}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["item"]["tags"], [])

    def test_new_item_with_omitted_tags_defaults_to_empty_list(self) -> None:
        status, data, _ = _http_request(
            self.port,
            "POST",
            "/api/shortlist",
            json.dumps({"ticker": "MSFT"}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["item"]["tags"], [])

    def test_non_list_tags_returns_400(self) -> None:
        for bad_tags in ("not-a-list", 123, {"a": 1}, True):
            status, data, _ = _http_request(
                self.port,
                "POST",
                "/api/shortlist",
                json.dumps({"ticker": "AAPL", "tags": bad_tags}).encode(),
            )
            self.assertEqual(status, 400, f"Expected 400 for tags={bad_tags!r}")
            self.assertFalse(data["ok"])
            self.assertIn("tags", data["error"].lower())


class TestM2ServerHardening(unittest.TestCase):
    """M2: _read_json_body 400/413 hardening and sanitized 500 responses."""

    def setUp(self) -> None:
        self.db = MagicMock()
        self.bridge = _StubBridge()
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            db=self.db,
            bridge=self.bridge,
        )
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2)

    def test_non_dict_json_bodies_return_400(self) -> None:
        for raw_body in (b"[]", b"null", b'"hello"', b"42", b"true"):
            for path in ("/api/models/select", "/api/predict"):
                status, data, _ = _http_request(self.port, "POST", path, raw_body)
                self.assertEqual(status, 400, f"Expected 400 for {path} body={raw_body!r}")
                self.assertFalse(data["ok"])
                self.assertIn("JSON object", data["error"])

    def test_invalid_or_negative_content_length_returns_400(self) -> None:
        for bad_len in ("-5", "not-a-number"):
            with socket.create_connection(("127.0.0.1", self.port), timeout=5) as sock:
                raw_req = (
                    f"POST /api/models/select HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{self.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {bad_len}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii")
                sock.sendall(raw_req)
                chunks = []
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
            resp_text = b"".join(chunks).decode("utf-8", errors="replace")
            self.assertIn("400", resp_text.splitlines()[0], f"Expected 400 for Content-Length={bad_len}")
            body_json = json.loads(resp_text.split("\r\n\r\n", 1)[1])
            self.assertFalse(body_json["ok"])
            self.assertIn("Content-Length", body_json["error"])

    def test_oversized_body_returns_413_and_within_cap_succeeds(self) -> None:
        with patch.object(server_mod, "MAX_JSON_BODY_BYTES", 64):
            oversized = json.dumps({"model_id": "x" * 100}).encode("utf-8")
            self.assertGreater(len(oversized), 64)
            status, data, _ = _http_request(self.port, "POST", "/api/models/select", oversized)
            self.assertEqual(status, 413)
            self.assertFalse(data["ok"])
            self.assertIn("exceeds", data["error"].lower())

            small = json.dumps({"run_id": "model_a"}).encode("utf-8")
            self.assertLessEqual(len(small), 64)
            status_ok, data_ok, _ = _http_request(self.port, "POST", "/api/models/select", small)
            self.assertEqual(status_ok, 200)
            self.assertTrue(data_ok["ok"])

    def test_500_responses_do_not_leak_tracebacks_or_details(self) -> None:
        secret = "secret_internal_path /etc/shadow"
        self.bridge.get_system_status.side_effect = RuntimeError(secret)
        self.bridge.set_active_model.side_effect = RuntimeError(secret)
        self.db.delete_prediction.side_effect = RuntimeError(secret)

        cases = [
            ("GET", "/api/overview", None),
            ("POST", "/api/models/select", json.dumps({"run_id": "model_a"}).encode()),
            ("DELETE", "/api/prediction/123", None),
        ]
        for method, path, body in cases:
            with self.assertLogs("stock_app", level="ERROR") as cm:
                status, data, raw = _http_request(self.port, method, path, body)
            self.assertEqual(status, 500, f"Expected 500 for {method} {path}")
            self.assertEqual(data, {"ok": False, "error": "Internal server error"})
            self.assertNotIn("details", data)
            self.assertNotIn("Traceback", raw)
            self.assertNotIn(secret, raw)
            # Server log should contain the exception traceback
            log_text = "\n".join(cm.output)
            self.assertIn(secret, log_text)


class TestM4EnsembleTopK(unittest.TestCase):
    """M4: POST /api/ensembles persists eval_res top_k and long_k without hardcoding 5."""

    def setUp(self) -> None:
        self.db = MagicMock()
        self.bridge = _StubBridge()
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            db=self.db,
            bridge=self.bridge,
        )
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2)

    def _post_ensemble(self, eval_res: dict) -> dict:
        self.db.save_model_evaluation.reset_mock()
        payload = {
            "name": "Test Ensemble",
            "members": [{"run_id": "run_1", "weight": 1.0}],
            "evaluation_result": eval_res,
        }
        status, data, _ = _http_request(
            self.port, "POST", "/api/ensembles", json.dumps(payload).encode("utf-8")
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        self.db.save_model_evaluation.assert_called_once()
        return self.db.save_model_evaluation.call_args.kwargs

    def test_explicit_top_k_without_long_k(self) -> None:
        kwargs = self._post_ensemble({"window_start": "2025-01-01", "top_k": 10})
        self.assertEqual(kwargs["top_k"], 10)
        self.assertEqual(kwargs["long_k"], 10)

    def test_explicit_top_k_and_long_k(self) -> None:
        kwargs = self._post_ensemble({"window_start": "2025-01-01", "top_k": 10, "long_k": 8})
        self.assertEqual(kwargs["top_k"], 10)
        self.assertEqual(kwargs["long_k"], 8)

    def test_omitted_top_k_falls_back_to_long_k(self) -> None:
        kwargs = self._post_ensemble({"window_start": "2025-01-01", "top_k": None, "long_k": 12})
        self.assertEqual(kwargs["top_k"], 12)
        self.assertEqual(kwargs["long_k"], 12)

    def test_neither_top_k_nor_long_k_falls_back_to_5(self) -> None:
        kwargs = self._post_ensemble({"window_start": "2025-01-01"})
        self.assertEqual(kwargs["top_k"], 5)
        self.assertEqual(kwargs["long_k"], 5)

    def test_short_only_zero_long_k_preserved(self) -> None:
        kwargs = self._post_ensemble(
            {
                "window_start": "2025-01-01",
                "position_mode": "short_only",
                "top_k": 10,
                "long_k": 0,
                "short_k": 10,
            }
        )
        self.assertEqual(kwargs["top_k"], 10)
        self.assertEqual(kwargs["long_k"], 0)
        self.assertEqual(kwargs["short_k"], 10)


if __name__ == "__main__":
    unittest.main()
