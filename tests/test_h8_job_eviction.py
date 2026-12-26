"""Unit tests for H8: JobManager retention/eviction must never evict active jobs."""

from __future__ import annotations

import threading
import unittest

from stock_app.jobs import JobContext, JobManager


class TestJobManagerEviction(unittest.TestCase):
    """Tests for active-job-safe retention and eviction in JobManager."""

    @staticmethod
    def _wait_future(manager: JobManager, job_id: str, timeout: float = 5.0) -> None:
        with manager._lock:
            fut = manager._futures.get(job_id)
        if fut is not None:
            fut.result(timeout=timeout)

    def test_active_running_job_survives_terminal_eviction_and_can_cancel(self) -> None:
        a_started = threading.Event()
        release_a = threading.Event()

        def long_job(ctx: JobContext) -> dict:
            a_started.set()
            release_a.wait(timeout=5.0)
            ctx.check_cancelled()
            return {"ok": True}

        with JobManager(max_workers=2, max_retained_jobs=2) as manager:
            job_a = manager.submit_job("long", "Job A", long_job)
            job_a_id = job_a["id"]
            self.assertTrue(a_started.wait(timeout=5.0), "Job A did not start")

            with manager._lock:
                fut_a = manager._futures[job_a_id]

            fast_ids = []
            for idx, label in enumerate(("B", "C", "D")):
                snap = manager.submit_job("fast", f"Job {label}", lambda _ctx, i=idx: {"i": i})
                jid = snap["id"]
                fast_ids.append(jid)
                self._wait_future(manager, jid)

            # Job A must still be active and tracked; B and C should be evicted, leaving A and D.
            a_state = manager.get_job(job_a_id)
            self.assertIsNotNone(a_state)
            self.assertEqual(a_state["status"], "running")

            with manager._lock:
                self.assertIn(job_a_id, manager._cancel_events)
                self.assertIn(job_a_id, manager._futures)
                self.assertEqual(len(manager._jobs), 2)
                self.assertEqual(set(manager._jobs.keys()), {job_a_id, fast_ids[-1]})
                for evicted_id in fast_ids[:-1]:
                    self.assertNotIn(evicted_id, manager._jobs)
                    self.assertNotIn(evicted_id, manager._cancel_events)
                    self.assertNotIn(evicted_id, manager._futures)

            # Cooperative cancellation of A must still work.
            self.assertTrue(manager.cancel_job(job_a_id))
            release_a.set()
            fut_a.result(timeout=5.0)

            a_final = manager.get_job(job_a_id)
            self.assertIsNotNone(a_final)
            self.assertEqual(a_final["status"], "cancelled")
            manager.shutdown(wait=True)

    def test_active_running_job_completes_after_terminal_eviction(self) -> None:
        a_started = threading.Event()
        release_a = threading.Event()

        def long_job(ctx: JobContext) -> dict:
            a_started.set()
            release_a.wait(timeout=5.0)
            ctx.update(0.5, message="Halfway")
            return {"answer": 42}

        with JobManager(max_workers=2, max_retained_jobs=2) as manager:
            job_a_id = manager.submit_job("long", "Job A", long_job)["id"]
            self.assertTrue(a_started.wait(timeout=5.0))
            with manager._lock:
                fut_a = manager._futures[job_a_id]

            for label in ("B", "C", "D"):
                jid = manager.submit_job("fast", f"Job {label}", lambda _ctx: {"done": True})["id"]
                self._wait_future(manager, jid)

            release_a.set()
            fut_a.result(timeout=5.0)

            a_final = manager.get_job(job_a_id)
            self.assertIsNotNone(a_final)
            self.assertEqual(a_final["status"], "completed")
            self.assertEqual(a_final["result"], {"answer": 42})
            manager.shutdown(wait=True)

    def test_all_active_overflow_does_not_evict_and_prunes_on_completion(self) -> None:
        j1_started = threading.Event()
        release_j1 = threading.Event()

        def blocking_j1(_ctx: JobContext) -> dict:
            j1_started.set()
            release_j1.wait(timeout=5.0)
            return {"job": 1}

        with JobManager(max_workers=1, max_retained_jobs=2) as manager:
            j1_id = manager.submit_job("t", "J1", blocking_j1)["id"]
            self.assertTrue(j1_started.wait(timeout=5.0))

            j2_id = manager.submit_job("t", "J2", lambda _ctx: {"job": 2})["id"]
            j3_id = manager.submit_job("t", "J3", lambda _ctx: {"job": 3})["id"]
            j4_id = manager.submit_job("t", "J4", lambda _ctx: {"job": 4})["id"]
            all_ids = [j1_id, j2_id, j3_id, j4_id]

            # All 4 are active (J1 running, J2..J4 queued), so none may be evicted.
            with manager._lock:
                self.assertEqual(len(manager._jobs), 4)
                self.assertEqual(set(manager._jobs.keys()), set(all_ids))
                self.assertEqual(set(manager._cancel_events.keys()), set(all_ids))
                self.assertEqual(set(manager._futures.keys()), set(all_ids))
                futures = [manager._futures[jid] for jid in all_ids]

            self.assertEqual(manager.get_job(j1_id)["status"], "running")
            for qid in (j2_id, j3_id, j4_id):
                self.assertEqual(manager.get_job(qid)["status"], "queued")

            # Release J1 and let all jobs finish; retention must prune back to 2 (J3, J4).
            release_j1.set()
            for fut in futures:
                fut.result(timeout=5.0)

            with manager._lock:
                self.assertEqual(len(manager._jobs), 2)
                self.assertEqual(list(manager._jobs.keys()), [j3_id, j4_id])
                self.assertEqual(set(manager._cancel_events.keys()), {j3_id, j4_id})
                self.assertEqual(set(manager._futures.keys()), {j3_id, j4_id})
            manager.shutdown(wait=True)

    def test_failed_and_queued_cancelled_jobs_are_evicted_while_active_survives(self) -> None:
        j1_started = threading.Event()
        release_j1 = threading.Event()

        def blocking_j1(_ctx: JobContext) -> dict:
            j1_started.set()
            release_j1.wait(timeout=5.0)
            return {"job": 1}

        def failing_job(_ctx: JobContext) -> dict:
            raise RuntimeError("boom")

        with JobManager(max_workers=1, max_retained_jobs=2) as manager:
            j1_id = manager.submit_job("t", "J1", blocking_j1)["id"]
            self.assertTrue(j1_started.wait(timeout=5.0))

            # Queue J2 and cancel it immediately while queued.
            j2_id = manager.submit_job("t", "J2", lambda _ctx: {"job": 2})["id"]
            self.assertTrue(manager.cancel_job(j2_id))
            self.assertEqual(manager.get_job(j2_id)["status"], "cancelled")

            # Submitting J3 exceeds max_retained_jobs=2 -> cancelled J2 is evicted, J1 survives.
            j3_id = manager.submit_job("t", "J3", failing_job)["id"]
            with manager._lock:
                self.assertNotIn(j2_id, manager._jobs)
                self.assertNotIn(j2_id, manager._cancel_events)
                self.assertNotIn(j2_id, manager._futures)
                self.assertEqual(set(manager._jobs.keys()), {j1_id, j3_id})

            # Submit J4 while J1 is still running (3 active jobs).
            j4_id = manager.submit_job("t", "J4", lambda _ctx: {"job": 4})["id"]
            with manager._lock:
                self.assertEqual(set(manager._jobs.keys()), {j1_id, j3_id, j4_id})
                futs = [manager._futures[jid] for jid in (j1_id, j3_id, j4_id)]

            release_j1.set()
            for fut in futs:
                fut.result(timeout=5.0)

            # J1 finished first while over cap -> evicted; J3 (failed) & J4 (completed) remain.
            self.assertIsNone(manager.get_job(j1_id))
            self.assertEqual(manager.get_job(j3_id)["status"], "failed")
            self.assertEqual(manager.get_job(j4_id)["status"], "completed")

            # Submitting J5 evicts oldest terminal job J3 (failed).
            j5_id = manager.submit_job("t", "J5", lambda _ctx: {"job": 5})["id"]
            self._wait_future(manager, j5_id)

            with manager._lock:
                self.assertEqual(list(manager._jobs.keys()), [j4_id, j5_id])
                self.assertEqual(set(manager._cancel_events.keys()), {j4_id, j5_id})
                self.assertEqual(set(manager._futures.keys()), {j4_id, j5_id})
            manager.shutdown(wait=True)

    def test_cancel_queued_job_when_over_cap_prunes_immediately(self) -> None:
        j1_started = threading.Event()
        release_j1 = threading.Event()

        def blocking_j1(_ctx: JobContext) -> dict:
            j1_started.set()
            release_j1.wait(timeout=5.0)
            return {"job": 1}

        with JobManager(max_workers=1, max_retained_jobs=1) as manager:
            j1_id = manager.submit_job("t", "J1", blocking_j1)["id"]
            self.assertTrue(j1_started.wait(timeout=5.0))

            j2_id = manager.submit_job("t", "J2", lambda _ctx: {"job": 2})["id"]
            j3_id = manager.submit_job("t", "J3", lambda _ctx: {"job": 3})["id"]
            with manager._lock:
                self.assertEqual(len(manager._jobs), 3)
                f1 = manager._futures[j1_id]
                f3 = manager._futures[j3_id]

            # Cancelling queued J2 transitions it to terminal while len(jobs) > 1 -> pruned now.
            self.assertTrue(manager.cancel_job(j2_id))
            with manager._lock:
                self.assertNotIn(j2_id, manager._jobs)
                self.assertNotIn(j2_id, manager._cancel_events)
                self.assertNotIn(j2_id, manager._futures)
                self.assertEqual(list(manager._jobs.keys()), [j1_id, j3_id])

            release_j1.set()
            f1.result(timeout=5.0)
            f3.result(timeout=5.0)

            with manager._lock:
                self.assertEqual(list(manager._jobs.keys()), [j3_id])
                self.assertEqual(set(manager._cancel_events.keys()), {j3_id})
                self.assertEqual(set(manager._futures.keys()), {j3_id})
            manager.shutdown(wait=True)

    def test_negative_max_retained_jobs_clamped_to_zero_without_future_leak(self) -> None:
        with JobManager(max_workers=1, max_retained_jobs=-5) as manager:
            self.assertEqual(manager.max_retained_jobs, 0)
            done = threading.Event()

            def fast_job(_ctx: JobContext) -> dict:
                done.set()
                return {"ok": True}

            manager.submit_job("fast", "Fast", fast_job)
            self.assertTrue(done.wait(timeout=5.0))
            manager.shutdown(wait=True)

            with manager._lock:
                self.assertEqual(len(manager._jobs), 0)
                self.assertEqual(len(manager._cancel_events), 0)
                self.assertEqual(len(manager._futures), 0)


if __name__ == "__main__":
    unittest.main()
