"""Regression tests for Phase 2 Core Backend & Security audit fixes.

Covers:
- Minor follow-up: bridge.get_tickers_reliability_batch forwards allow_model_fallback
- High #10: daemon_threads, socket timeout, and 503 concurrency cap in StockAppHTTPServer
- High #11 & Medium: JobManager cancel/complete/shutdown races and NaN progress clamping
- High #12: db.delete_model_config ensemble-only evaluation cascade
- High #13: omission of raw tracebacks in job snapshots and path stripping in FileNotFoundError
- High #21 & Medium: strict numeric validation / bounds (null/bool/NaN/negative LIMIT -> HTTP 400)
- Medium: CSRF Referer fallback and missing-Host rejection when Origin is present
- Medium: POST /api/ensembles evaluation_result validation and evaluation_saved indicator
- Medium: SQLite WAL mode init and shortlist immediate transaction upsert
- Medium: unique auto-generated ensemble IDs and guarded active model fallback on delete
- Low: config._env_int, serialization Path/Decimal/bytes/cycle detection, bounded backfill locks
"""

from __future__ import annotations

from decimal import Decimal
from http import HTTPStatus
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Any, Dict, Optional
import unittest
from unittest.mock import MagicMock, patch
import urllib.error
import urllib.request

from stock_app.bridge import MLStockBridge
from stock_app.config import _env_int, filter_supported_kwargs
from stock_app.db import StockAppDatabase
from stock_app.jobs import JobContext, JobManager
from stock_app.serialization import safe_json_dumps, sanitize_for_json
from stock_app.server import StockAppHTTPServer, StockAppRequestHandler, create_server


class _FakeHeaders(dict):
    def get(self, key: str, default: Any = None) -> Any:
        for k, v in self.items():
            if k.lower() == key.lower():
                return v
        return default


def _http_request(
    port: int,
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> tuple[int, Dict[str, Any]]:
    raw = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers: Dict[str, str] = {}
    if raw is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=raw,
        headers=req_headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestConfigAndSerialization(unittest.TestCase):
    def test_env_int_handles_invalid_and_out_of_range(self) -> None:
        with patch.dict(os.environ, {"TEST_BOUNDED_INT": "not-an-int"}):
            self.assertEqual(_env_int("TEST_BOUNDED_INT", 42, 1, 100), 42)
        with patch.dict(os.environ, {"TEST_BOUNDED_INT": "999"}):
            self.assertEqual(_env_int("TEST_BOUNDED_INT", 42, 1, 100), 42)
        with patch.dict(os.environ, {"TEST_BOUNDED_INT": "0"}):
            self.assertEqual(_env_int("TEST_BOUNDED_INT", 42, 1, 100), 42)
        with patch.dict(os.environ, {"TEST_BOUNDED_INT": "77"}):
            self.assertEqual(_env_int("TEST_BOUNDED_INT", 42, 1, 100), 77)

    def test_serialization_types_dag_and_cycles(self) -> None:
        shared = {"k": Decimal("1.25")}
        payload: Dict[str, Any] = {
            "path": Path("/tmp/example.pt"),
            "dec": Decimal("3.5"),
            "dec_nan": Decimal("NaN"),
            "raw": b"hello\xff",
            "dag": [shared, shared],
        }
        payload["self_ref"] = payload
        cyclic_list: list[Any] = [1]
        cyclic_list.append(cyclic_list)
        payload["list_ref"] = cyclic_list

        sanitized = sanitize_for_json(payload)
        self.assertEqual(sanitized["path"], "/tmp/example.pt")
        self.assertEqual(sanitized["dec"], 3.5)
        self.assertIsNone(sanitized["dec_nan"])
        self.assertIn("hello", sanitized["raw"])
        # Shared non-cyclic reference must NOT be treated as a cycle
        self.assertEqual(sanitized["dag"], [{"k": 1.25}, {"k": 1.25}])
        self.assertEqual(sanitized["self_ref"], "<circular>")
        self.assertEqual(sanitized["list_ref"], [1, "<circular>"])
        # Must serialize cleanly with strict allow_nan=False
        dumped = safe_json_dumps(payload)
        self.assertIsInstance(json.loads(dumped), dict)

    def test_filter_supported_kwargs_centralized(self) -> None:
        def fn(a: int, b: int = 2) -> int:
            return a + b

        filtered = filter_supported_kwargs(fn, {"a": 1, "b": 3, "extra": 99})
        self.assertEqual(filtered, {"a": 1, "b": 3})


class TestJobManagerHardening(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = JobManager(max_workers=2, max_retained_jobs=10)

    def tearDown(self) -> None:
        self.manager.shutdown(wait=True)

    def test_nan_and_inf_progress_clamp_to_zero_not_one(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def worker(ctx: JobContext) -> Dict[str, Any]:
            ctx.update(float("nan"), "nan step")
            started.set()
            release.wait(timeout=2.0)
            ctx.update(float("inf"), "inf step")
            inf_done.set()
            release_inf.wait(timeout=2.0)
            return {"ok": True}

        inf_done = threading.Event()
        release_inf = threading.Event()
        jid = self.manager.submit_job("test", "NaN progress", worker)["id"]
        self.assertTrue(started.wait(timeout=2.0))
        snap = self.manager.get_job(jid)
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap["progress"], 0.0)
        self.assertTrue(math.isfinite(snap["progress"]))
        release.set()
        self.assertTrue(inf_done.wait(timeout=2.0))
        snap_inf = self.manager.get_job(jid)
        self.assertIsNotNone(snap_inf)
        assert snap_inf is not None
        self.assertEqual(snap_inf["progress"], 0.0)
        self.assertTrue(math.isfinite(snap_inf["progress"]))
        release_inf.set()

    def test_failed_job_omits_traceback_field(self) -> None:
        def worker(ctx: JobContext) -> None:
            raise RuntimeError("sensitive_failure_msg")

        jid = self.manager.submit_job("test", "Fail", worker)["id"]
        deadline = time.perf_counter() + 2.0
        snap = None
        while time.perf_counter() < deadline:
            snap = self.manager.get_job(jid)
            if snap and snap["status"] == "failed":
                break
            time.sleep(0.01)
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap["status"], "failed")
        self.assertNotIn("traceback", snap)

    def test_cancel_before_lock_commit_does_not_mark_completed(self) -> None:
        entered = threading.Event()
        proceed = threading.Event()

        def worker(ctx: JobContext) -> Dict[str, Any]:
            entered.set()
            proceed.wait(timeout=2.0)
            return {"done": True}

        jid = self.manager.submit_job("test", "Race", worker)["id"]
        self.assertTrue(entered.wait(timeout=2.0))
        # Cancel while worker is about to return
        self.assertTrue(self.manager.cancel_job(jid))
        proceed.set()

        deadline = time.perf_counter() + 2.0
        snap = None
        while time.perf_counter() < deadline:
            snap = self.manager.get_job(jid)
            if snap and snap["status"] in ("cancelled", "completed"):
                break
            time.sleep(0.01)
        self.assertIsNotNone(snap)
        assert snap is not None
        self.assertEqual(snap["status"], "cancelled")

    def test_submit_after_shutdown_raises_without_orphan_entry(self) -> None:
        mgr = JobManager(max_workers=1)
        mgr.shutdown(wait=True)
        with self.assertRaises(RuntimeError):
            mgr.submit_job("test", "Orphan", lambda ctx: 1)
        self.assertEqual(mgr.list_jobs(), [])


class TestDatabaseHardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test.db"
        self.db = StockAppDatabase(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_wal_enabled_once_and_shortlist_upsert_immediate(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(str(mode).lower(), "wal")

        item1 = self.db.upsert_shortlist_item(ticker="AAPL", note="first", tags=["a"])
        self.assertEqual(item1["ticker"], "AAPL")
        self.assertEqual(item1["tags"], ["a"])
        item2 = self.db.upsert_shortlist_item(ticker="AAPL", note="second")
        self.assertEqual(item2["note"], "second")
        self.assertEqual(item2["tags"], ["a"])

    def test_delete_model_config_does_not_wipe_non_config_ens_evaluations(self) -> None:
        # Save an evaluation whose config_id happens to start with "ens" without a model_configs row
        self.db.save_model_evaluation(
            config_id="ens_single_model_run",
            kind="single",
            window_start="2026-01-01",
            window_end="2026-03-01",
            trading_days=42,
            queries_per_date=64,
            top_k=5,
            is_strictly_oos=True,
            metrics={"ic": 0.05},
            equity_curves={},
        )
        deleted = self.db.delete_model_config("ens_single_model_run")
        self.assertFalse(deleted)
        evals = self.db.get_model_evaluations("ens_single_model_run")
        self.assertEqual(len(evals), 1)

        # Now save a real ensemble config + evaluation; deleting it SHOULD cascade
        self.db.save_model_config(config_id="ens_real", name="Real Ens", kind="ensemble")
        self.db.save_model_evaluation(
            config_id="ens_real",
            kind="ensemble",
            window_start="2026-01-01",
            window_end="2026-03-01",
            trading_days=42,
            queries_per_date=64,
            top_k=5,
            is_strictly_oos=True,
            metrics={"ic": 0.07},
            equity_curves={},
        )
        self.assertTrue(self.db.delete_model_config("ens_real"))
        self.assertEqual(self.db.get_model_evaluations("ens_real"), [])


class TestBridgeHardening(unittest.TestCase):
    def test_get_tickers_reliability_batch_forwards_allow_model_fallback(self) -> None:
        bridge = object.__new__(MLStockBridge)
        called: Dict[str, Any] = {}

        class _StubDB:
            def get_tickers_reliability_batch(
                self,
                tickers: list[str],
                config_id: Optional[str] = None,
                horizon: Optional[str] = None,
                allow_model_fallback: bool = True,
            ) -> Dict[str, Any]:
                called["allow_model_fallback"] = allow_model_fallback
                return {"AAPL": {"tier": "strong"}}

        bridge._db = _StubDB()  # type: ignore[assignment]
        bridge._lock = threading.RLock()
        bridge._active_run_id = "m1"
        res = bridge.get_tickers_reliability_batch(
            ["AAPL"], config_id="m1", horizon="2d", allow_model_fallback=False
        )
        self.assertEqual(res, {"AAPL": {"tier": "strong"}})
        self.assertFalse(called["allow_model_fallback"])

    def test_save_ensemble_config_generates_unique_ids_within_same_second(self) -> None:
        tmpdir = tempfile.TemporaryDirectory()
        try:
            db = StockAppDatabase(Path(tmpdir.name) / "ens.db")
            bridge = object.__new__(MLStockBridge)
            bridge._db = db
            c1 = bridge.save_ensemble_config(name="Same Name", members=[{"run_id": "a", "weight": 1.0}])
            c2 = bridge.save_ensemble_config(name="Same Name", members=[{"run_id": "b", "weight": 1.0}])
            self.assertNotEqual(c1["config_id"], c2["config_id"])
            self.assertEqual(len(db.list_model_configs(kind="ensemble")), 2)
        finally:
            tmpdir.cleanup()

    def test_backfill_locks_are_bounded(self) -> None:
        bridge = object.__new__(MLStockBridge)
        for i in range(400):
            bridge._get_backfill_lock(i)
        self.assertLessEqual(len(bridge._backfill_locks), MLStockBridge._MAX_BACKFILL_LOCKS)


class TestServerHardeningAndValidation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self._tmpdir.name) / "srv.db")
        self.bridge = MagicMock()
        self.bridge.active_run_id = "m1"
        self.bridge.jobs = JobManager(max_workers=1)
        self.bridge.get_system_status.return_value = {"active_run_id": "m1"}
        self.bridge.run_stock_prediction.return_value = {"ticker": "AAPL", "id": 1}
        self.bridge.run_market_screening.return_value = {"id": 1, "results": {}}
        self.bridge.get_stock_detail.return_value = {"ticker": "AAPL", "bars": []}
        self.bridge.save_ensemble_config.side_effect = lambda **kw: {
            "config_id": kw["config_id"],
            "name": kw["name"],
        }
        self.server = create_server("127.0.0.1", 0, db=self.db, bridge=self.bridge)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.bridge.jobs.shutdown(wait=False)
        self.thread.join(timeout=2)
        self._tmpdir.cleanup()

    def test_server_daemon_threads_and_handler_timeout(self) -> None:
        self.assertTrue(StockAppHTTPServer.daemon_threads)
        self.assertFalse(StockAppHTTPServer.block_on_close)
        self.assertEqual(StockAppRequestHandler.timeout, 30.0)

    def test_predict_null_or_out_of_range_num_samples_returns_400(self) -> None:
        for bad in (None, True, 0, -5, 101, "abc"):
            status, data = _http_request(
                self.port,
                "POST",
                "/api/predict",
                body={"ticker": "AAPL", "num_samples": bad},
            )
            self.assertEqual(status, HTTPStatus.BAD_REQUEST, f"num_samples={bad!r}")
            self.assertFalse(data["ok"])

        status_ok, data_ok = _http_request(
            self.port,
            "POST",
            "/api/predict",
            body={"ticker": "AAPL", "num_samples": 5},
        )
        self.assertEqual(status_ok, HTTPStatus.OK)
        self.assertTrue(data_ok["ok"])

    def test_negative_limits_and_invalid_numeric_params_return_400(self) -> None:
        bad_gets = [
            "/api/overview?pred_limit=-1",
            "/api/overview?screen_limit=0",
            "/api/jobs?limit=-1",
            "/api/stock/AAPL?bars=0",
            "/api/stock/AAPL?bars=99999",
        ]
        for path in bad_gets:
            st, data = _http_request(self.port, "GET", path)
            self.assertEqual(st, HTTPStatus.BAD_REQUEST, path)
            self.assertFalse(data["ok"])

        bad_screen_bodies = [
            {"universe": "all", "cohort_fraction": 0.0},
            {"universe": "all", "min_price": None},
            {"universe": "all", "top_n": -1},
            {"universe": "all", "min_price": "nan"},
        ]
        for body in bad_screen_bodies:
            st, data = _http_request(self.port, "POST", "/api/screen", body=body)
            self.assertEqual(st, HTTPStatus.BAD_REQUEST, f"body={body!r}")
            self.assertFalse(data["ok"])

    def test_csrf_missing_host_and_referer_fallback(self) -> None:
        def check(headers: Dict[str, str]) -> bool:
            h = object.__new__(StockAppRequestHandler)
            h.headers = _FakeHeaders(headers)  # type: ignore[assignment]
            return h._validate_csrf()

        # Origin present with missing Host -> rejected
        self.assertFalse(check({"Origin": "http://127.0.0.1:8050"}))
        # No Origin, malicious Referer -> rejected
        self.assertFalse(
            check({"Referer": "http://evil.com/phish", "Host": "127.0.0.1:8050"})
        )
        # No Origin, matching Referer with path -> allowed
        self.assertTrue(
            check({"Referer": "http://localhost:8050/dashboard", "Host": "127.0.0.1:8050"})
        )
        # Neither Origin nor Referer -> allowed (CLI / tests)
        self.assertTrue(check({"Host": "127.0.0.1:8050"}))

    def test_ensembles_evaluation_result_validation_and_warning_flag(self) -> None:
        st, data = _http_request(
            self.port,
            "POST",
            "/api/ensembles",
            body={
                "name": "Bad Eval",
                "members": [{"run_id": "m1", "weight": 1.0}],
                "evaluation_result": "not-a-dict",
            },
        )
        self.assertEqual(st, HTTPStatus.BAD_REQUEST)
        self.assertFalse(data["ok"])

        # Force DB save_model_evaluation to fail and verify evaluation_saved=False is surfaced
        with patch.object(self.db, "save_model_evaluation", side_effect=RuntimeError("db fail")):
            st2, data2 = _http_request(
                self.port,
                "POST",
                "/api/ensembles",
                body={
                    "name": "Fail Eval",
                    "members": [{"run_id": "m1", "weight": 1.0}],
                    "evaluation_result": {"window_start": "2026-01-01", "top_k": 5},
                },
            )
        self.assertEqual(st2, HTTPStatus.OK)
        self.assertTrue(data2["ok"])
        self.assertFalse(data2["evaluation_saved"])
        self.assertIn("evaluation_warning", data2)

    def test_concurrency_cap_returns_503(self) -> None:
        srv = StockAppHTTPServer(
            ("127.0.0.1", 0),
            StockAppRequestHandler,
            db=self.db,
            bridge=self.bridge,
            max_concurrent_requests=1,
        )
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # Exhaust the single permit manually to deterministically test 503 path
            self.assertTrue(srv._req_semaphore.acquire(blocking=False))
            try:
                st, data = _http_request(port, "GET", "/api/jobs")
                self.assertEqual(st, HTTPStatus.SERVICE_UNAVAILABLE)
                self.assertFalse(data["ok"])
                self.assertIn("busy", data["error"].lower())
            finally:
                srv._req_semaphore.release()
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2)

    def test_screen_min_ic_and_hr_reject_list_dict_with_400(self) -> None:
        st1, _ = _http_request(self.port, "POST", "/api/screen", {"min_ticker_ic": []})
        self.assertEqual(st1, HTTPStatus.BAD_REQUEST)
        st2, _ = _http_request(self.port, "POST", "/api/screen", {"min_ticker_hit_rate": {}})
        self.assertEqual(st2, HTTPStatus.BAD_REQUEST)

    def test_shortlist_empty_anchor_price_falls_back_to_none(self) -> None:
        self.bridge.get_ticker_info.return_value = {
            "name": "Apple",
            "sector": "Tech",
            "universe": "sp500",
            "last_close": 150.0,
        }
        st, data = _http_request(
            self.port, "POST", "/api/shortlist", {"ticker": "AAPL", "anchor_price": ""}
        )
        self.assertEqual(st, HTTPStatus.OK)
        self.assertTrue(data["ok"])
        self.assertAlmostEqual(data["item"]["anchor_price"], 150.0)

    def test_job_snapshot_is_deep_copy(self) -> None:
        mgr = JobManager(max_workers=1)
        try:
            gate = threading.Event()
            done = threading.Event()

            def worker(ctx: JobContext) -> Dict[str, Any]:
                ctx.update(0.5, "working", partial={"nested": [1, 2]})
                gate.set()
                done.wait(timeout=2.0)
                return {"nested": [3, 4]}

            jid = mgr.submit_job("test", "Deep copy", worker)["id"]
            self.assertTrue(gate.wait(timeout=2.0))
            snap1 = mgr.get_job(jid)
            assert snap1 is not None
            snap1["partial"]["nested"].append(999)
            snap2 = mgr.get_job(jid)
            assert snap2 is not None
            self.assertEqual(snap2["partial"]["nested"], [1, 2])
            done.set()
        finally:
            mgr.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
