"""Unit and live HTTP tests for H6: CSRF validation on IPv6 Host headers and malformed ports."""

from __future__ import annotations

from http import HTTPStatus
import http.client
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, Optional
import unittest

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.server import StockAppRequestHandler, _parse_host_header, create_server


class _FakeHeaders(dict):
    def get(self, key: str, default: Any = None) -> Any:
        for k, v in self.items():
            if k.lower() == key.lower():
                return v
        return default


def _check_csrf(origin: Optional[str], host: Optional[str]) -> bool:
    handler = object.__new__(StockAppRequestHandler)
    hdrs: Dict[str, str] = {}
    if origin is not None:
        hdrs["Origin"] = origin
    if host is not None:
        hdrs["Host"] = host
    handler.headers = _FakeHeaders(hdrs)  # type: ignore[assignment]
    return handler._validate_csrf()


class _StubBridge:
    def set_active_model(self, run_id: str, promote_to_root: bool = False) -> Dict[str, Any]:
        return {"ok": True, "active_run_id": run_id}


class _StubDB:
    def delete_prediction(self, pred_id: int) -> bool:
        return True


class TestH6CsrfValidation(unittest.TestCase):
    """Tests RFC 3986 _parse_host_header, _validate_csrf, and live HTTP 403 behavior."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server("127.0.0.1", 0, db=_StubDB(), bridge=_StubBridge())
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.15)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def _raw_http(
        self,
        method: str,
        path: str,
        headers: Dict[str, str],
        body_obj: Optional[Dict[str, Any]] = None,
    ) -> tuple[int, Dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            payload = json.dumps(body_obj).encode("utf-8") if body_obj is not None else b""
            send_hdrs = dict(headers)
            if body_obj is not None:
                send_hdrs.setdefault("Content-Type", "application/json")
            # Put Host explicitly if provided, preventing http.client from adding a duplicate
            skip_host = any(k.lower() == "host" for k in send_hdrs)
            conn.putrequest(method, path, skip_host=skip_host)
            for k, v in send_hdrs.items():
                conn.putheader(k, v)
            conn.putheader("Content-Length", str(len(payload)))
            conn.endheaders()
            if payload:
                conn.send(payload)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    def test_parse_host_header_unit(self) -> None:
        self.assertEqual(_parse_host_header("127.0.0.1:8050"), ("127.0.0.1", 8050))
        self.assertEqual(_parse_host_header("localhost"), ("localhost", None))
        self.assertEqual(_parse_host_header("[::1]:8050"), ("::1", 8050))
        self.assertEqual(_parse_host_header("[::1]"), ("::1", None))
        self.assertEqual(_parse_host_header("[2001:DB8::1]:443"), ("2001:db8::1", 443))

        for bad in (
            "",
            "   ",
            "localhost:abc",
            "localhost:99999",
            "127.0.0.1:",
            "[::1",
            "::1",
            "127.0.0.1:8050/evil",
            "user@127.0.0.1:8050",
            "127.0.0.1:8050?q=1",
            "127.0.0.1:8050#frag",
            "a:b:c",
        ):
            self.assertIsNone(_parse_host_header(bad), f"Expected None for Host={bad!r}")

    def test_validate_csrf_ipv6_and_loopback_valid(self) -> None:
        self.assertTrue(_check_csrf("http://[::1]:8050", "[::1]:8050"))
        self.assertTrue(_check_csrf("http://localhost:8050", "[::1]:8050"))
        self.assertTrue(_check_csrf("http://[::1]:8050", "127.0.0.1:8050"))
        self.assertTrue(_check_csrf("http://localhost", "[::1]"))
        self.assertTrue(_check_csrf("http://localhost:80", "[::1]"))
        self.assertTrue(_check_csrf("http://localhost", "[::1]:80"))
        self.assertTrue(_check_csrf("https://localhost:443", "[::1]"))
        self.assertTrue(_check_csrf(None, "[::1]:8050"))

    def test_validate_csrf_mismatched_and_malformed_rejected(self) -> None:
        rejected_pairs = [
            ("http://localhost:9999", "[::1]:8050"),
            ("http://localhost:443", "[::1]"),
            ("http://evil.com", "[::1]:8050"),
            ("http://evil.com:abc", "127.0.0.1:8050"),
            ("http://evil.com:99999", "127.0.0.1:8050"),
            ("http://[::1", "127.0.0.1:8050"),
            ("http://127.0.0.1:", "127.0.0.1:8050"),
            ("NULL", "127.0.0.1:8050"),
            ("null ", "127.0.0.1:8050"),
            ("javascript://127.0.0.1:8050", "127.0.0.1:8050"),
            ("http://user@127.0.0.1:8050", "127.0.0.1:8050"),
            ("http://127.0.0.1:8050", "localhost:abc"),
            ("http://127.0.0.1:8050", "[::1"),
            ("http://127.0.0.1:8050", "127.0.0.1:"),
            ("http://127.0.0.1:8050", "127.0.0.1:8050/evil"),
            ("http://127.0.0.1:8050", "user@127.0.0.1:8050"),
            ("http://127.0.0.1:8050", "::1"),
        ]
        for origin, host in rejected_pairs:
            self.assertFalse(
                _check_csrf(origin, host),
                f"Expected False for Origin={origin!r} Host={host!r}",
            )

    def test_live_http_post_and_delete_ipv6_and_malformed_return_clean_status(self) -> None:
        # Valid IPv6 Host + matching IPv6 Origin -> 200
        status, data = self._raw_http(
            "POST",
            "/api/models/select",
            headers={"Host": f"[::1]:{self.port}", "Origin": f"http://[::1]:{self.port}"},
            body_obj={"run_id": "default"},
        )
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(data["ok"])

        # Valid IPv6 Host + localhost loopback Origin -> 200
        status, data = self._raw_http(
            "POST",
            "/api/models/select",
            headers={"Host": f"[::1]:{self.port}", "Origin": f"http://localhost:{self.port}"},
            body_obj={"run_id": "default"},
        )
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(data["ok"])

        # Malformed Origins & Hosts on POST and DELETE -> clean 403 JSON (no RemoteDisconnected)
        bad_header_cases = [
            {"Host": f"[::1]:{self.port}", "Origin": "http://evil.com"},
            {"Host": f"127.0.0.1:{self.port}", "Origin": "http://evil.com:abc"},
            {"Host": f"127.0.0.1:{self.port}", "Origin": "http://evil.com:99999"},
            {"Host": f"127.0.0.1:{self.port}", "Origin": "http://[::1"},
            {"Host": f"127.0.0.1:{self.port}", "Origin": "http://127.0.0.1:"},
            {"Host": f"127.0.0.1:{self.port}", "Origin": "NULL"},
            {"Host": "localhost:abc", "Origin": f"http://127.0.0.1:{self.port}"},
            {"Host": "[::1", "Origin": f"http://127.0.0.1:{self.port}"},
            {"Host": "::1", "Origin": f"http://127.0.0.1:{self.port}"},
        ]
        for hdrs in bad_header_cases:
            st_post, d_post = self._raw_http(
                "POST", "/api/models/select", headers=hdrs, body_obj={"run_id": "default"}
            )
            self.assertEqual(st_post, HTTPStatus.FORBIDDEN, f"POST {hdrs}")
            self.assertFalse(d_post["ok"])
            self.assertIn("CSRF", d_post["error"])

            st_del, d_del = self._raw_http("DELETE", "/api/prediction/1", headers=hdrs)
            self.assertEqual(st_del, HTTPStatus.FORBIDDEN, f"DELETE {hdrs}")
            self.assertFalse(d_del["ok"])
            self.assertIn("CSRF", d_del["error"])


if __name__ == "__main__":
    unittest.main()
