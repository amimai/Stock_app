"""Unit tests for H9 (screening cancellation propagation) and H12 (bridge concurrency & lock ordering)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.bridge import MLStockBridge
from stock_app.jobs import JobCancelledError, JobManager
from stock_app.screening import ScreeningService


def _make_lightweight_bridge(
    active_run_id: str = "run_a",
    checkpoint_path: Path | None = None,
) -> MLStockBridge:
    bridge = MLStockBridge.__new__(MLStockBridge)
    bridge._db = MagicMock()
    bridge._db.get_model_config.return_value = None
    bridge._db.get_counts.return_value = {}
    bridge._lock = threading.RLock()
    bridge._switch_lock = threading.RLock()
    bridge._active_run_id = active_run_id
    bridge._checkpoint_path = checkpoint_path or Path(f"/tmp/{active_run_id}.pt")
    bridge.registry = MagicMock()
    bridge.registry.default_checkpoint = Path("/tmp/default.pt")
    bridge.registry.checkpoints_dir = Path("/tmp/checkpoints")
    bridge.registry.should_prefer_champion_over_root.return_value = False
    bridge.market_data = MagicMock()
    bridge.market_data.data_dir = Path("/tmp/data")
    bridge.market_data.config_dir = Path("/tmp/config")
    bridge.market_data.loader = MagicMock()
    bridge.market_data.loader.list_stored_tickers.return_value = []
    bridge.market_data.universe_mgr = MagicMock()
    bridge.market_data.universe_mgr.list_universes.return_value = ["all"]
    bridge.inference = MagicMock()
    bridge.inference.inference_lock = threading.RLock()
    bridge.inference.device_name = "cpu"
    bridge.screening = MagicMock()
    bridge._multi_screener = MagicMock()
    bridge._jobs = None
    bridge._backtester = None
    return bridge


class TestH9BridgeScreeningCancellation(unittest.TestCase):
    """Verifies H9: JobCancelledError and real runtime errors propagate without legacy fallback."""

    def test_run_market_screening_propagates_job_cancelled_error(self) -> None:
        bridge = _make_lightweight_bridge()
        bridge._multi_screener.run_screen.side_effect = JobCancelledError("Job cancelled by user")
        ctx = MagicMock()

        with self.assertRaises(JobCancelledError):
            bridge.run_market_screening(universe="us_core", job_ctx=ctx)

        bridge.screening.run_market_screening.assert_not_called()

    def test_run_market_screening_does_not_fallback_on_value_error(self) -> None:
        bridge = _make_lightweight_bridge()
        bridge._multi_screener.run_screen.side_effect = ValueError("No candidate equities passed filters")

        with self.assertRaises(ValueError):
            bridge.run_market_screening(universe="us_core", min_adv_usd=1e7)

        bridge.screening.run_market_screening.assert_not_called()

    def test_run_market_screening_falls_back_on_not_implemented_and_forwards_job_ctx(self) -> None:
        for exc_cls in (NotImplementedError, ImportError):
            with self.subTest(exc_cls=exc_cls.__name__):
                bridge = _make_lightweight_bridge()
                bridge._multi_screener.run_screen.side_effect = exc_cls("unavailable")
                bridge.screening.run_market_screening.return_value = {"ok": True, "legacy": True}
                ctx = MagicMock()

                res = bridge.run_market_screening(
                    universe="us_core",
                    interval="auto",
                    target_horizon="5d",
                    job_ctx=ctx,
                )
                self.assertTrue(res["legacy"])
                bridge.screening.run_market_screening.assert_called_once()
                kwargs = bridge.screening.run_market_screening.call_args.kwargs
                self.assertIs(kwargs["job_ctx"], ctx)
                self.assertEqual(kwargs["target_horizon"], "5d")
                self.assertEqual(kwargs["interval"], "auto")

    def test_run_market_screening_aborts_before_execution_if_already_cancelled(self) -> None:
        bridge = _make_lightweight_bridge()
        ctx = MagicMock()
        ctx.check_cancelled.side_effect = JobCancelledError("already cancelled")

        with self.assertRaises(JobCancelledError):
            bridge.run_market_screening(universe="us_core", job_ctx=ctx)

        bridge._multi_screener.run_screen.assert_not_called()
        bridge.screening.run_market_screening.assert_not_called()

    def test_screening_service_legacy_path_checks_cancellation(self) -> None:
        registry = MagicMock()
        market_data = MagicMock()
        inference_engine = MagicMock()
        inference_engine.inference_lock = threading.RLock()
        screener = MagicMock()
        screener.is_dual = False
        screener.hp = {"milestones": [1, 2]}
        screener.resolve_tickers.return_value = ["AAPL"]
        inference_engine.resolve_screener_and_run_id.return_value = (
            screener,
            Path("/tmp/a.pt"),
            "run_a",
        )
        svc = ScreeningService(registry, market_data, inference_engine)
        db = MagicMock()
        db.get_model_config.return_value = None

        # Cancel on first check (before resolve_screener_and_run_id)
        ctx1 = MagicMock()
        ctx1.check_cancelled.side_effect = JobCancelledError("cancel 1")
        with self.assertRaises(JobCancelledError):
            svc.run_market_screening(db=db, universe="all", job_ctx=ctx1)
        inference_engine.resolve_screener_and_run_id.assert_not_called()

        # Cancel on second check (after resolve_tickers, before inference_lock / screener.screen)
        ctx2 = MagicMock()
        ctx2.check_cancelled.side_effect = [None, JobCancelledError("cancel 2")]
        with self.assertRaises(JobCancelledError):
            svc.run_market_screening(db=db, universe="all", job_ctx=ctx2)
        screener.screen.assert_not_called()

    def test_end_to_end_job_manager_cancellation(self) -> None:
        jm = JobManager(max_workers=2)
        bridge = _make_lightweight_bridge()
        started = threading.Event()
        allow_check = threading.Event()

        def fake_run_screen(**kwargs):
            job_ctx = kwargs["job_ctx"]
            started.set()
            allow_check.wait(timeout=5.0)
            job_ctx.check_cancelled()
            return {"ok": True}

        bridge._multi_screener.run_screen.side_effect = fake_run_screen

        job = jm.submit_job(
            job_type="market_screen",
            title="Test Screen Cancellation",
            fn=lambda ctx: bridge.run_market_screening(universe="us_core", job_ctx=ctx),
        )
        job_id = job["job_id"]
        self.assertTrue(started.wait(timeout=5.0))
        jm.cancel_job(job_id)
        allow_check.set()

        deadline = time.time() + 5.0
        final_job = jm.get_job(job_id)
        while final_job and final_job["status"] in ("queued", "running") and time.time() < deadline:
            time.sleep(0.02)
            final_job = jm.get_job(job_id)

        self.assertIsNotNone(final_job)
        self.assertEqual(final_job["status"], "cancelled")
        bridge.screening.run_market_screening.assert_not_called()


class TestH12BridgeConcurrency(unittest.TestCase):
    """Verifies H12: atomic (active_run_id, checkpoint_path) snapshots, lock ordering, and rollback."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path_a = Path(self.tmp.name) / "run_a.pt"
        self.path_b = Path(self.tmp.name) / "run_b.pt"
        self.path_a.write_bytes(b"a")
        self.path_b.write_bytes(b"b")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_atomic_snapshot_under_concurrent_model_switching(self) -> None:
        bridge = _make_lightweight_bridge(active_run_id="run_a", checkpoint_path=self.path_a)
        mapping = {"run_a": self.path_a, "run_b": self.path_b}
        bridge.registry.resolve_checkpoint_path.side_effect = lambda rid: mapping[rid]

        def fake_screener(path: Path) -> MagicMock:
            scr = MagicMock()
            tag = "model_a" if path == self.path_a else "model_b"
            scr.hp = {"model_type": tag, "milestones": [1, 2], "num_features": 10}
            scr.feature_cols = ["f1"]
            return scr

        bridge.inference.get_screener_for_path.side_effect = fake_screener
        bridge.inference.run_stock_prediction.side_effect = lambda **kw: kw
        bridge._multi_screener.run_screen.side_effect = lambda **kw: kw

        stop = threading.Event()
        errors: list[str] = []

        def writer() -> None:
            try:
                for i in range(60):
                    target = "run_b" if i % 2 == 0 else "run_a"
                    bridge.set_active_model(target)
            except Exception as exc:
                errors.append(f"writer: {exc!r}")
            finally:
                stop.set()

        def reader() -> None:
            try:
                while not stop.is_set():
                    rid, ckpt = bridge.get_active_model_snapshot()
                    if ckpt != mapping[rid]:
                        errors.append(f"torn snapshot: {rid} vs {ckpt}")
                    status = bridge.get_system_status()
                    s_rid = status["active_run_id"]
                    if status["checkpoint_path"] != str(mapping[s_rid]):
                        errors.append(
                            f"torn status path: {s_rid} vs {status['checkpoint_path']}"
                        )
                    expected_type = "model_a" if s_rid == "run_a" else "model_b"
                    if status["model"].get("model_type") != expected_type:
                        errors.append(
                            f"torn status model_type: {s_rid} vs {status['model'].get('model_type')}"
                        )
                    pred_kw = bridge.run_stock_prediction(ticker="AAPL")
                    if pred_kw["active_run_id"] not in mapping:
                        errors.append(f"invalid pred active_run_id: {pred_kw['active_run_id']}")
                    scr_kw = bridge.run_market_screening(universe="us_core")
                    if scr_kw["active_run_id"] not in mapping:
                        errors.append(f"invalid screen active_run_id: {scr_kw['active_run_id']}")
            except Exception as exc:
                errors.append(f"reader: {exc!r}")

        t_w = threading.Thread(target=writer)
        readers = [threading.Thread(target=reader) for _ in range(3)]
        t_w.start()
        for t in readers:
            t.start()
        t_w.join(timeout=10.0)
        for t in readers:
            t.join(timeout=10.0)

        self.assertEqual(errors, [])

    def test_no_deadlock_with_inference_lock_and_no_reader_stall(self) -> None:
        bridge = _make_lightweight_bridge(active_run_id="run_a", checkpoint_path=self.path_a)
        bridge.registry.resolve_checkpoint_path.return_value = self.path_b

        in_load = threading.Event()
        release_inf = threading.Event()

        def slow_get_screener(path: Path) -> MagicMock:
            in_load.set()
            with bridge.inference.inference_lock:
                scr = MagicMock()
                scr.hp = {"model_type": "patchtst", "milestones": [1, 2], "num_features": 8}
                scr.feature_cols = ["f1"]
                return scr

        bridge.inference.get_screener_for_path.side_effect = slow_get_screener

        reader_ok = threading.Event()
        switch_done = threading.Event()
        errors: list[Exception] = []

        def holder_thread() -> None:
            with bridge.inference.inference_lock:
                # Wait until writer is blocked trying to acquire inference_lock inside set_active_model
                in_load.wait(timeout=5.0)
                time.sleep(0.05)
                # Reading active_run_id / snapshot while holding inference_lock MUST NOT deadlock!
                rid, ckpt = bridge.get_active_model_snapshot()
                if rid == "run_a" and ckpt == self.path_a and bridge.active_run_id == "run_a":
                    reader_ok.set()
                release_inf.wait(timeout=5.0)

        def switch_thread() -> None:
            try:
                bridge.set_active_model("run_b")
                switch_done.set()
            except Exception as exc:
                errors.append(exc)

        t_hold = threading.Thread(target=holder_thread)
        t_sw = threading.Thread(target=switch_thread)
        t_hold.start()
        time.sleep(0.02)
        t_sw.start()

        self.assertTrue(reader_ok.wait(timeout=3.0), "Reader stalled or deadlocked while set_active_model waited on inference_lock")
        release_inf.set()
        t_hold.join(timeout=5.0)
        t_sw.join(timeout=5.0)

        self.assertEqual(errors, [])
        self.assertTrue(switch_done.is_set())
        self.assertEqual(bridge.get_active_model_snapshot(), ("run_b", self.path_b))

    def test_failed_set_active_model_does_not_corrupt_state(self) -> None:
        bridge = _make_lightweight_bridge(active_run_id="run_a", checkpoint_path=self.path_a)
        bridge.registry.resolve_checkpoint_path.return_value = self.path_b
        bridge.inference.get_screener_for_path.side_effect = RuntimeError("corrupt checkpoint")

        with self.assertRaises(RuntimeError):
            bridge.set_active_model("run_b")

        self.assertEqual(bridge.active_run_id, "run_a")
        self.assertEqual(bridge.checkpoint_path, self.path_a)
        bridge._db.set_setting.assert_not_called()

    def test_delete_ensemble_config_resets_active_model_under_switch_lock(self) -> None:
        bridge = _make_lightweight_bridge(
            active_run_id="ens_test_1", checkpoint_path=self.path_a
        )
        bridge.registry.default_checkpoint = self.path_a
        bridge._db.delete_model_config.return_value = True
        scr = MagicMock()
        scr.hp = {"model_type": "patchtst", "milestones": [1, 2], "num_features": 8}
        scr.feature_cols = ["f1"]
        bridge.inference.get_screener_for_path.return_value = scr

        deleted = bridge.delete_ensemble_config("ens_test_1")
        self.assertTrue(deleted)
        self.assertEqual(bridge.active_run_id, "default")
        self.assertEqual(bridge.checkpoint_path, self.path_a.resolve())


if __name__ == "__main__":
    unittest.main()
