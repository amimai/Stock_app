"""Concurrency tests for H12: _default_context singleton locking, /api/overview snapshot, and bridge lock ordering."""

from __future__ import annotations

from http import HTTPStatus
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Tuple
import unittest
from unittest.mock import patch
import urllib.request

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import stock_app.bridge as bridge_mod
import stock_app.db as db_mod
import stock_app.server as server_mod


class _DummyScreener:
    def __init__(self, run_label: str) -> None:
        self.hp = {
            "model_type": f"type_{run_label}",
            "milestones": [1, 2],
            "num_features": 16,
            "lookback": 60,
        }
        self.feature_cols = [f"f{i}" for i in range(16)]


class TestH12ServerAndBridgeConcurrency(unittest.TestCase):
    """Tests thread-safe singleton init, /api/overview consistency, and bridge lock hierarchy."""

    def test_get_default_context_singleton_init_thread_safe(self) -> None:
        orig_ctx = server_mod._default_context
        db_init_count = 0
        bridge_init_count = 0
        count_lock = threading.Lock()

        class _SlowDB:
            def __init__(self, path: Any) -> None:
                nonlocal db_init_count
                time.sleep(0.05)
                with count_lock:
                    db_init_count += 1

        class _SlowBridge:
            def __init__(self, db: Any) -> None:
                nonlocal bridge_init_count
                time.sleep(0.05)
                self.db = db
                with count_lock:
                    bridge_init_count += 1

        n_threads = 10
        barrier = threading.Barrier(n_threads)
        results: List[Tuple[Any, Any]] = []
        res_lock = threading.Lock()
        errors: List[Exception] = []

        def _worker() -> None:
            try:
                barrier.wait(timeout=5)
                pair = server_mod.get_default_context()
                with res_lock:
                    results.append(pair)
            except Exception as exc:
                with res_lock:
                    errors.append(exc)

        try:
            server_mod._default_context = (None, None)
            with patch.object(db_mod, "StockAppDatabase", _SlowDB), patch.object(
                bridge_mod, "MLStockBridge", _SlowBridge
            ):
                threads = [threading.Thread(target=_worker) for _ in range(n_threads)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10)

            self.assertEqual(errors, [])
            self.assertEqual(len(results), n_threads)
            self.assertEqual(db_init_count, 1)
            self.assertEqual(bridge_init_count, 1)
            first_db, first_bridge = results[0]
            for db_inst, br_inst in results[1:]:
                self.assertIs(db_inst, first_db)
                self.assertIs(br_inst, first_bridge)
        finally:
            server_mod._default_context = orig_ctx

    def test_api_overview_active_run_id_matches_status_snapshot(self) -> None:
        class _FlippingBridge:
            def __init__(self) -> None:
                self._active = "run_A"

            @property
            def active_run_id(self) -> str:
                return self._active

            def get_system_status(self) -> Dict[str, Any]:
                snap = {"active_run_id": self._active, "model_type": "patchtst"}
                # Simulate concurrent switch right after get_system_status() returns
                self._active = "run_B"
                return snap

        class _MinimalDB:
            def list_shortlist(self) -> List[Any]:
                return []

            def get_tracked_stocks(self, **kw: Any) -> List[Any]:
                return []

            def get_prediction_history(self, **kw: Any) -> List[Any]:
                return []

            def get_screening_history(self, **kw: Any) -> List[Any]:
                return []

            def get_counts(self, **kw: Any) -> Dict[str, int]:
                return {}

        srv = server_mod.create_server(
            "127.0.0.1", 0, db=_MinimalDB(), bridge=_FlippingBridge()
        )
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        time.sleep(0.1)
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/overview", timeout=5
            ) as resp:
                self.assertEqual(resp.status, HTTPStatus.OK)
                payload = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(payload["status"]["active_run_id"], "run_A")
            self.assertEqual(payload["active_run_id"], "run_A")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_bridge_no_deadlock_with_inference_lock_and_rollback_on_load_failure(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = db_mod.StockAppDatabase(tmp_path / "h12_bridge.db")
            bridge = bridge_mod.MLStockBridge(db)

            ckpt_a = tmp_path / "run_a.pt"
            ckpt_b = tmp_path / "run_b.pt"
            ckpt_a.write_bytes(b"a")
            ckpt_b.write_bytes(b"b")

            def _resolve(rid: str) -> Path:
                if rid == "run_a":
                    return ckpt_a
                if rid == "run_b":
                    return ckpt_b
                raise FileNotFoundError(rid)

            # 1. Switch to run_a successfully
            with patch.object(
                bridge.registry, "resolve_checkpoint_path", side_effect=_resolve
            ), patch.object(
                bridge.inference,
                "get_screener_for_path",
                side_effect=lambda p: _DummyScreener(Path(p).stem),
            ):
                bridge.set_active_model("run_a")
                self.assertEqual(bridge.get_active_model_snapshot(), ("run_a", ckpt_a))

                # 2. Failed switch to run_b must NOT corrupt active state or DB setting
                with patch.object(
                    bridge.inference,
                    "get_screener_for_path",
                    side_effect=RuntimeError("corrupt checkpoint"),
                ):
                    with self.assertRaises(RuntimeError):
                        bridge.set_active_model("run_b")
                self.assertEqual(bridge.get_active_model_snapshot(), ("run_a", ckpt_a))
                self.assertEqual(db.get_setting("active_run_id"), "run_a")

            # 3. Holding inference_lock while set_active_model waits on it must NOT block snapshot readers
            switch_started = threading.Event()
            switch_done = threading.Event()
            switch_err: List[Exception] = []

            def _blocking_load(p: Path) -> _DummyScreener:
                switch_started.set()
                with bridge.inference.inference_lock:
                    return _DummyScreener(Path(p).stem)

            def _do_switch() -> None:
                try:
                    with patch.object(
                        bridge.registry, "resolve_checkpoint_path", side_effect=_resolve
                    ), patch.object(
                        bridge.inference,
                        "get_screener_for_path",
                        side_effect=_blocking_load,
                    ):
                        bridge.set_active_model("run_b")
                except Exception as exc:
                    switch_err.append(exc)
                finally:
                    switch_done.set()

            with bridge.inference.inference_lock:
                t = threading.Thread(target=_do_switch)
                t.start()
                self.assertTrue(switch_started.wait(timeout=3.0))
                # Reader holding inference_lock can still read snapshot without deadlock
                snap = bridge.get_active_model_snapshot()
                self.assertEqual(snap, ("run_a", ckpt_a))
                self.assertEqual(bridge.active_run_id, "run_a")
                self.assertFalse(switch_done.is_set())

            t.join(timeout=5.0)
            self.assertTrue(switch_done.is_set())
            self.assertEqual(switch_err, [])
            self.assertEqual(bridge.get_active_model_snapshot(), ("run_b", ckpt_b))


if __name__ == "__main__":
    unittest.main()
