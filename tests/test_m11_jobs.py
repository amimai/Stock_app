"""Unit tests for M11: JobManager live elapsed_sec and terminal duration_sec sync."""

from __future__ import annotations

import threading
import time
import unittest

from stock_app.jobs import JobContext, JobManager


class TestM11JobElapsedSec(unittest.TestCase):
    def setUp(self) -> None:
        self.manager = JobManager(max_workers=2, max_retained_jobs=10)

    def tearDown(self) -> None:
        self.manager.shutdown(wait=True)

    def _wait_for_status(
        self, job_id: str, expected: str, timeout: float = 3.0
    ) -> dict:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            snap = self.manager.get_job(job_id)
            if snap and snap["status"] == expected:
                return snap
            time.sleep(0.01)
        snap = self.manager.get_job(job_id)
        self.fail(
            f"Timed out waiting for job {job_id} to reach {expected!r}; "
            f"last status={snap['status'] if snap else None!r}"
        )

    def test_running_job_reports_live_elapsed_sec_and_completes_in_sync(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def worker(ctx: JobContext) -> dict:
            started.set()
            release.wait(timeout=2.0)
            return {"ok": True}

        initial = self.manager.submit_job("test", "Live elapsed", worker)
        job_id = initial["id"]

        self.assertTrue(started.wait(timeout=2.0))
        time.sleep(0.05)

        running_snap = self.manager.get_job(job_id)
        self.assertIsNotNone(running_snap)
        self.assertEqual(running_snap["status"], "running")
        self.assertGreater(running_snap["elapsed_sec"], 0.0)
        self.assertEqual(running_snap["duration_sec"], 0.0)

        listed = self.manager.list_jobs(limit=5)
        self.assertEqual(listed[0]["id"], job_id)
        self.assertGreater(listed[0]["elapsed_sec"], 0.0)
        self.assertEqual(listed[0]["duration_sec"], 0.0)

        release.set()
        done_snap = self._wait_for_status(job_id, "completed")
        self.assertGreater(done_snap["duration_sec"], 0.0)
        self.assertEqual(done_snap["elapsed_sec"], done_snap["duration_sec"])
        self.assertNotIn(job_id, self.manager._start_times)

    def test_failed_job_sets_elapsed_sec_and_cleans_start_time(self) -> None:
        def worker(ctx: JobContext) -> None:
            time.sleep(0.03)
            raise RuntimeError("boom")

        job_id = self.manager.submit_job("test", "Fail job", worker)["id"]
        failed_snap = self._wait_for_status(job_id, "failed")

        self.assertGreater(failed_snap["duration_sec"], 0.0)
        self.assertEqual(failed_snap["elapsed_sec"], failed_snap["duration_sec"])
        self.assertNotIn(job_id, self.manager._start_times)

    def test_cancelled_running_job_sets_elapsed_sec_and_cleans_start_time(self) -> None:
        started = threading.Event()

        def worker(ctx: JobContext) -> None:
            started.set()
            for _ in range(100):
                time.sleep(0.01)
                ctx.check_cancelled()

        job_id = self.manager.submit_job("test", "Cancel job", worker)["id"]
        self.assertTrue(started.wait(timeout=2.0))
        time.sleep(0.03)

        self.assertTrue(self.manager.cancel_job(job_id))
        cancelled_snap = self._wait_for_status(job_id, "cancelled")

        self.assertGreater(cancelled_snap["duration_sec"], 0.0)
        self.assertEqual(cancelled_snap["elapsed_sec"], cancelled_snap["duration_sec"])
        self.assertNotIn(job_id, self.manager._start_times)

    def test_pruning_cleans_start_times_entry(self) -> None:
        mgr = JobManager(max_workers=1, max_retained_jobs=1)
        try:
            j1 = mgr.submit_job("test", "Job 1", lambda ctx: 1)["id"]
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                snap = mgr.get_job(j1)
                if snap and snap["status"] == "completed":
                    break
                time.sleep(0.01)

            # Simulate a stale entry in _start_times to verify _prune_retained_jobs_locked cleans it
            with mgr._lock:
                mgr._start_times[j1] = 123.456

            j2 = mgr.submit_job("test", "Job 2", lambda ctx: 2)["id"]
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                snap = mgr.get_job(j2)
                if snap and snap["status"] == "completed":
                    break
                time.sleep(0.01)

            self.assertIsNone(mgr.get_job(j1))
            self.assertNotIn(j1, mgr._start_times)
        finally:
            mgr.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
