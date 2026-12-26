"""Unit and HTTP integration tests for H1: target_horizon parsing and /api/screen forwarding."""

from __future__ import annotations

from http import HTTPStatus
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional
import unittest
import urllib.error
import urllib.request

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.cones import parse_horizon_spec, parse_target_horizon
from stock_app.server import create_server


class _RecordingJobs:
    def __init__(self) -> None:
        self.submitted: List[Dict[str, Any]] = []

    def submit_job(self, job_type: str, title: str, fn: Any) -> Dict[str, Any]:
        result = fn(None)
        job = {"id": "job_1", "type": job_type, "title": title, "result": result}
        self.submitted.append(job)
        return job


class _RecordingBridge:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.jobs = _RecordingJobs()

    def run_market_screening(self, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(kwargs)
        return {"id": 1, "target_horizon": kwargs.get("target_horizon"), "results": []}


class _DummyDB:
    pass


class TestH1TargetHorizon(unittest.TestCase):
    """Verifies parse_horizon_spec, parse_target_horizon, and POST /api/screen."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = _RecordingBridge()
        cls.db = _DummyDB()
        cls.server = create_server("127.0.0.1", 0, db=cls.db, bridge=cls.bridge)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.15)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self) -> None:
        self.bridge.calls.clear()
        self.bridge.jobs.submitted.clear()

    def _post_screen(self, payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
        url = f"http://127.0.0.1:{self.port}/api/screen"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_parse_horizon_spec_and_target_horizon_valid(self) -> None:
        valid_cases: List[tuple[Any, Optional[int], Optional[str]]] = [
            (None, None, None),
            ("", None, None),
            ("auto", None, None),
            ("AUTO", None, None),
            ("none", None, None),
            ("null", None, None),
            (0, 0, None),
            (5, 5, None),
            ("0", 0, None),
            ("0d", 0, "d"),
            ("0D", 0, "d"),
            ("0h", 0, "h"),
            ("1d", 1, "d"),
            ("2d", 2, "d"),
            ("3d", 3, "d"),
            ("5d", 5, "d"),
            ("20d", 20, "d"),
            ("1h", 1, "h"),
            ("4H", 4, "h"),
        ]
        for raw, exp_step, exp_unit in valid_cases:
            self.assertEqual(parse_horizon_spec(raw), (exp_step, exp_unit), f"raw={raw!r}")
            self.assertEqual(parse_target_horizon(raw), exp_step, f"raw={raw!r}")

    def test_parse_target_horizon_invalid_raises_value_error(self) -> None:
        for bad in (True, False, -1, "-1d", "1w", "2.5d", 2.5, "invalid", "foo", []):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                parse_target_horizon(bad)

    def test_api_screen_forwards_parsed_target_horizon_sync_and_async(self) -> None:
        cases = [
            ("0d", 0),
            ("1d", 1),
            ("5d", 5),
            ("20d", 20),
            ("1h", 1),
            ("auto", None),
            (None, None),
        ]
        for raw_val, expected in cases:
            for async_job in (False, True):
                self.bridge.calls.clear()
                status, data = self._post_screen(
                    {
                        "universes": ["sp500"],
                        "target_horizon": raw_val,
                        "async_job": async_job,
                    }
                )
                self.assertEqual(
                    status,
                    HTTPStatus.OK,
                    f"raw={raw_val!r} async={async_job} resp={data}",
                )
                self.assertTrue(data["ok"])
                self.assertEqual(len(self.bridge.calls), 1)
                self.assertEqual(self.bridge.calls[0]["target_horizon"], expected)

    def test_api_screen_invalid_or_bool_target_horizon_returns_400_without_invoking_bridge(
        self,
    ) -> None:
        for bad in ("invalid", "-5d", "1w", "2.5d", True, False):
            for async_job in (False, True):
                self.bridge.calls.clear()
                status, data = self._post_screen(
                    {
                        "universes": ["sp500"],
                        "target_horizon": bad,
                        "async_job": async_job,
                    }
                )
                self.assertEqual(
                    status,
                    HTTPStatus.BAD_REQUEST,
                    f"Expected 400 for target_horizon={bad!r} async={async_job}",
                )
                self.assertFalse(data["ok"])
                self.assertEqual(
                    len(self.bridge.calls),
                    0,
                    f"Bridge must not be called on invalid target_horizon={bad!r}",
                )


if __name__ == "__main__":
    unittest.main()
