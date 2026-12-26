"""Unit and HTTP tests for H10: _filter_supported_kwargs and removal of blanket except TypeError."""

from __future__ import annotations

from http import HTTPStatus
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional
import unittest
from unittest.mock import MagicMock
import urllib.error
import urllib.request

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.server import _filter_supported_kwargs, create_server


class _SyncJobRunner:
    def __init__(self) -> None:
        self.last_error: Optional[Exception] = None

    def submit_job(self, job_type: str, title: str, fn: Any) -> Dict[str, Any]:
        self.last_error = None
        try:
            res = fn("dummy_ctx")
            return {"id": "job_ok", "status": "completed", "result": res}
        except Exception as exc:
            self.last_error = exc
            return {"id": "job_err", "status": "failed", "error": str(exc)}


class _BuggyFullSignatureBridge:
    """Bridge with full production signatures that raises an internal TypeError."""

    def __init__(self) -> None:
        self.counts: Dict[str, int] = {"preview": 0, "eval": 0, "retest": 0}
        self.jobs = _SyncJobRunner()

    def preview_ensemble(
        self,
        member_run_ids: List[str],
        optimizer_mode: str = "composite_ic_calib",
        manual_weights: Any = None,
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        save_config: Any = None,
        force_recompute: bool = False,
        screen_mode: str = "single",
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        ranking_mode: str = "q50",
        risk_free_rate: float = 0.04,
        compare_single_vs_multipass: bool = False,
        long_k: Optional[int] = None,
        short_k: int = 0,
        short_borrow_rate: float = 0.005,
        compare_long_short: bool = False,
        job_ctx: Any = None,
    ) -> Dict[str, Any]:
        self.counts["preview"] += 1
        raise TypeError("internal bug in preview_ensemble")

    def evaluate_models(
        self,
        run_ids: List[str],
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        force_recompute: bool = False,
        screen_mode: str = "single",
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        ranking_mode: str = "q50",
        risk_free_rate: float = 0.04,
        compare_single_vs_multipass: bool = False,
        long_k: Optional[int] = None,
        short_k: int = 0,
        short_borrow_rate: float = 0.005,
        compare_long_short: bool = False,
        job_ctx: Any = None,
    ) -> Dict[str, Any]:
        self.counts["eval"] += 1
        raise TypeError("internal bug in evaluate_models")

    def retest_all_configurations(
        self,
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        force_recompute: bool = True,
        screen_mode: str = "single",
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        ranking_mode: str = "q50",
        risk_free_rate: float = 0.04,
        compare_single_vs_multipass: bool = False,
        long_k: Optional[int] = None,
        short_k: int = 0,
        short_borrow_rate: float = 0.005,
        compare_long_short: bool = False,
        job_ctx: Any = None,
    ) -> Dict[str, Any]:
        self.counts["retest"] += 1
        raise TypeError("internal bug in retest_all_configurations")


class _LegacyNarrowSignatureBridge:
    """Legacy stub bridge accepting only original base_kw parameters."""

    def __init__(self) -> None:
        self.calls: Dict[str, List[Dict[str, Any]]] = {"preview": [], "eval": [], "retest": []}

    def preview_ensemble(
        self,
        member_run_ids: List[str],
        optimizer_mode: str = "composite_ic_calib",
        manual_weights: Any = None,
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        save_config: Any = None,
        force_recompute: bool = False,
    ) -> Dict[str, Any]:
        self.calls["preview"].append({"member_run_ids": member_run_ids, "top_k": top_k})
        return {"ok": True, "legacy": "preview"}

    def evaluate_models(
        self,
        run_ids: List[str],
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        force_recompute: bool = False,
    ) -> Dict[str, Any]:
        self.calls["eval"].append({"run_ids": run_ids, "trading_days": trading_days})
        return {"ok": True, "legacy": "eval"}

    def retest_all_configurations(
        self,
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        force_recompute: bool = True,
    ) -> Dict[str, Any]:
        self.calls["retest"].append({"trading_days": trading_days})
        return {"ok": True, "legacy": "retest"}


class _DummyDB:
    pass


def _post_json(port: int, path: str, payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
    url = f"http://127.0.0.1:{port}{path}"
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


class TestH10FilterSupportedKwargsAndTypeErrorPropagation(unittest.TestCase):
    def test_filter_supported_kwargs_unit(self) -> None:
        def narrow(a: int, b: int = 2) -> None:
            pass

        def var_kw(a: int, **kwargs: Any) -> None:
            pass

        self.assertEqual(
            _filter_supported_kwargs(narrow, {"a": 1, "b": 3, "extra": 9}),
            {"a": 1, "b": 3},
        )
        self.assertEqual(
            _filter_supported_kwargs(var_kw, {"a": 1, "extra": 9}),
            {"a": 1, "extra": 9},
        )
        mock_fn = MagicMock()
        self.assertEqual(
            _filter_supported_kwargs(mock_fn, {"a": 1, "b": 2, "c": 3}),
            {"a": 1, "b": 2, "c": 3},
        )

    def test_internal_typeerror_propagates_without_retry_sync_and_async(self) -> None:
        bridge = _BuggyFullSignatureBridge()
        server = create_server("127.0.0.1", 0, db=_DummyDB(), bridge=bridge)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        time.sleep(0.1)
        try:
            endpoints = [
                (
                    "/api/ensembles/preview",
                    "preview",
                    {"member_run_ids": ["r1", "r2"], "screen_mode": "multi_pass", "num_passes": 3},
                ),
                (
                    "/api/backtest/run",
                    "eval",
                    {"run_ids": ["r1"], "screen_mode": "multi_pass", "long_k": 5, "short_k": 2},
                ),
                (
                    "/api/backtest/retest-all",
                    "retest",
                    {"trading_days": 21, "screen_mode": "multi_pass", "num_passes": 2},
                ),
            ]
            # Sync path: HTTP 500 + call_count == 1
            for path, key, body in endpoints:
                bridge.counts[key] = 0
                status, data = _post_json(port, path, {**body, "async_job": False})
                self.assertEqual(status, HTTPStatus.INTERNAL_SERVER_ERROR, f"POST {path}")
                self.assertFalse(data["ok"])
                self.assertEqual(data["error"], "Internal server error")
                self.assertNotIn("internal bug", data["error"])
                self.assertEqual(
                    bridge.counts[key],
                    1,
                    f"Expected single call (no retry) for {path}, got {bridge.counts[key]}",
                )

            # Async path: TypeError propagates to job runner + call_count == 1
            for path, key, body in endpoints:
                bridge.counts[key] = 0
                status, data = _post_json(port, path, {**body, "async_job": True})
                self.assertEqual(status, HTTPStatus.OK)
                self.assertIsInstance(bridge.jobs.last_error, TypeError)
                self.assertIn("internal bug", str(bridge.jobs.last_error))
                self.assertEqual(bridge.counts[key], 1)
        finally:
            server.shutdown()
            server.server_close()

    def test_legacy_narrow_signature_stubs_succeed_in_single_call(self) -> None:
        bridge = _LegacyNarrowSignatureBridge()
        server = create_server("127.0.0.1", 0, db=_DummyDB(), bridge=bridge)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        time.sleep(0.1)
        try:
            endpoints = [
                (
                    "/api/ensembles/preview",
                    "preview",
                    {
                        "member_run_ids": ["r1", "r2"],
                        "screen_mode": "multi_pass",
                        "num_passes": 3,
                        "long_k": 5,
                        "short_k": 2,
                        "async_job": False,
                    },
                ),
                (
                    "/api/backtest/run",
                    "eval",
                    {
                        "run_ids": ["r1"],
                        "screen_mode": "multi_pass",
                        "num_passes": 3,
                        "long_k": 5,
                        "short_k": 2,
                        "async_job": False,
                    },
                ),
                (
                    "/api/backtest/retest-all",
                    "retest",
                    {
                        "trading_days": 21,
                        "screen_mode": "multi_pass",
                        "num_passes": 3,
                        "long_k": 5,
                        "short_k": 2,
                        "async_job": False,
                    },
                ),
            ]
            for path, key, body in endpoints:
                status, data = _post_json(port, path, body)
                self.assertEqual(status, HTTPStatus.OK, f"POST {path}: {data}")
                self.assertTrue(data["ok"])
                self.assertEqual(data["result"]["legacy"], key)
                self.assertEqual(len(bridge.calls[key]), 1)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
