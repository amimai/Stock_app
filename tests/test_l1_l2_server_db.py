"""Unit tests for L1 (server_close job shutdown) and L2 (shortlist note clearing)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch
import urllib.error
import urllib.request

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.db import StockAppDatabase
import stock_app.server as server_mod
from stock_app.server import create_server


class _StubJobs:
    def __init__(self, *, raise_on_shutdown: bool = False) -> None:
        self.shutdown_calls: list[bool] = []
        self._raise_on_shutdown = raise_on_shutdown

    def shutdown(self, wait: bool = False) -> None:
        self.shutdown_calls.append(wait)
        if self._raise_on_shutdown:
            raise RuntimeError("boom during jobs.shutdown")


class _StubBridge:
    def __init__(self, jobs: object | None = None) -> None:
        if jobs is not None:
            self.jobs = jobs
        self.get_ticker_info = MagicMock(return_value={})
        self.data_dir = Path("/tmp/ml_stock/data/parquet")


def _http_request(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        with exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))


class TestL1ServerCloseShutdown(unittest.TestCase):
    """L1: StockAppHTTPServer.server_close() shuts down bridge.jobs and main() uses finally."""

    def test_server_close_calls_bridge_jobs_shutdown_wait_false(self) -> None:
        jobs = _StubJobs()
        bridge = _StubBridge(jobs=jobs)
        server = create_server("127.0.0.1", 0, db=MagicMock(), bridge=bridge)
        server.server_close()
        self.assertEqual(jobs.shutdown_calls, [False])

    def test_server_close_handles_bridge_without_jobs(self) -> None:
        bridge = _StubBridge(jobs=None)
        server = create_server("127.0.0.1", 0, db=MagicMock(), bridge=bridge)
        # Should not raise when bridge has no .jobs attribute
        server.server_close()

    def test_server_close_logs_warning_and_closes_socket_when_jobs_shutdown_raises(self) -> None:
        jobs = _StubJobs(raise_on_shutdown=True)
        bridge = _StubBridge(jobs=jobs)
        server = create_server("127.0.0.1", 0, db=MagicMock(), bridge=bridge)
        with self.assertLogs("stock_app", level="WARNING") as cm:
            server.server_close()
        self.assertEqual(jobs.shutdown_calls, [False])
        self.assertIn("Failed shutting down bridge job manager", "\n".join(cm.output))
        # Socket should be closed even though jobs.shutdown raised
        self.assertEqual(server.socket.fileno(), -1)

    def test_main_calls_server_close_on_keyboard_interrupt_and_error(self) -> None:
        for exc_cls in (KeyboardInterrupt, RuntimeError):
            fake_server = MagicMock()
            fake_server.bridge.data_dir = Path("/tmp/ml_stock/data/parquet")
            fake_server.serve_forever.side_effect = exc_cls("stop")
            with (
                patch.object(sys, "argv", ["server.py", "--host", "127.0.0.1", "--port", "0"]),
                patch.object(server_mod, "create_server", return_value=fake_server),
            ):
                if exc_cls is KeyboardInterrupt:
                    server_mod.main()
                else:
                    with self.assertRaises(RuntimeError):
                        server_mod.main()
            fake_server.server_close.assert_called_once()


class TestL2ShortlistNoteDb(unittest.TestCase):
    """L2: StockAppDatabase.upsert_shortlist_item distinguishes None (preserve) from '' (clear)."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self._tmpdir.name) / "test_l2.db")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_insert_omitted_note_defaults_to_empty_string(self) -> None:
        item = self.db.upsert_shortlist_item(ticker="AAPL")
        self.assertEqual(item["note"], "")

    def test_omitted_note_preserves_existing_and_empty_string_clears(self) -> None:
        created = self.db.upsert_shortlist_item(
            ticker="NVDA",
            anchor_price=120.0,
            note="Strong convexity",
        )
        self.assertEqual(created["note"], "Strong convexity")

        # Update without note (defaults to None) -> preserves existing note
        preserved = self.db.upsert_shortlist_item(
            ticker="NVDA",
            anchor_price=125.5,
        )
        self.assertEqual(preserved["anchor_price"], 125.5)
        self.assertEqual(preserved["note"], "Strong convexity")

        # Update with explicit note="" -> clears existing note
        cleared = self.db.upsert_shortlist_item(
            ticker="NVDA",
            note="",
        )
        self.assertEqual(cleared["note"], "")

        # Update with new note -> sets new note
        updated = self.db.upsert_shortlist_item(
            ticker="NVDA",
            note="Re-entered on pullback",
        )
        self.assertEqual(updated["note"], "Re-entered on pullback")


class TestL2ShortlistNoteApi(unittest.TestCase):
    """L2: POST /api/shortlist preserves note on omitted/null and clears on empty string."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self._tmpdir.name) / "test_l2_api.db")
        self.bridge = _StubBridge(jobs=_StubJobs())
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

    def test_post_shortlist_note_preserve_and_clear(self) -> None:
        # 1. Create with note and tags
        status, data = _http_request(
            self.port,
            "POST",
            "/api/shortlist",
            json.dumps(
                {"ticker": "MSFT", "note": "Initial thesis", "tags": ["core"]}
            ).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["item"]["note"], "Initial thesis")
        self.assertEqual(data["item"]["tags"], ["core"])

        # 2. Update omitting 'note' -> preserves note and tags
        status, data = _http_request(
            self.port,
            "POST",
            "/api/shortlist",
            json.dumps({"ticker": "MSFT", "anchor_price": 430.0}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["item"]["note"], "Initial thesis")
        self.assertEqual(data["item"]["tags"], ["core"])

        # 3. Update with explicit 'note': null -> preserves note
        status, data = _http_request(
            self.port,
            "POST",
            "/api/shortlist",
            json.dumps({"ticker": "MSFT", "note": None}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["item"]["note"], "Initial thesis")

        # 4. Update with explicit 'note': "" -> clears note
        status, data = _http_request(
            self.port,
            "POST",
            "/api/shortlist",
            json.dumps({"ticker": "MSFT", "note": ""}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["item"]["note"], "")

        # 5. Set note again, then clear with whitespace-only string
        status, data = _http_request(
            self.port,
            "POST",
            "/api/shortlist",
            json.dumps({"ticker": "MSFT", "note": "Temporary note"}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["item"]["note"], "Temporary note")

        status, data = _http_request(
            self.port,
            "POST",
            "/api/shortlist",
            json.dumps({"ticker": "MSFT", "note": "   "}).encode(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["item"]["note"], "")

        # 6. M1 non-list tags validation still enforced
        status, data = _http_request(
            self.port,
            "POST",
            "/api/shortlist",
            json.dumps({"ticker": "MSFT", "tags": "invalid"}).encode(),
        )
        self.assertEqual(status, 400)
        self.assertFalse(data["ok"])


if __name__ == "__main__":
    unittest.main()
