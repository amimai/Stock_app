"""Background job execution and management for Stock_app.

Provides asynchronous task execution using a bounded thread pool, progress tracking,
cooperative cancellation, JSON-safe result sanitization, and in-memory job retention.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import copy
import logging
import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

from stock_app.serialization import sanitize_for_json

logger = logging.getLogger(__name__)


class JobCancelledError(Exception):
    """Raised when a background job has been cancelled by the user."""


class JobContext:
    """Execution context passed to a background job callable."""

    def __init__(self, job_id: str, manager: JobManager) -> None:
        self.job_id = job_id
        self._manager = manager

    @property
    def is_cancelled(self) -> bool:
        """Indicates whether cancellation has been requested for this job."""
        return self._manager._is_job_cancelled(self.job_id)

    def check_cancelled(self) -> None:
        """Raises JobCancelledError if cancellation has been requested."""
        if self.is_cancelled:
            raise JobCancelledError("Job cancelled by user")

    def update(
        self,
        progress: float,
        message: str = "",
        current_step: int = 0,
        total_steps: int = 0,
        partial: Any = None,
    ) -> None:
        """Updates progress state safely under lock and checks for cancellation."""
        try:
            raw_p = float(progress)
        except (TypeError, ValueError):
            raw_p = 0.0
        if not math.isfinite(raw_p):
            raw_p = 0.0
        if raw_p > 1.0 and raw_p <= 100.0:
            raw_p = raw_p / 100.0
        clamped_progress = max(0.0, min(1.0, raw_p))
        self._manager._update_job_progress(
            job_id=self.job_id,
            progress=clamped_progress,
            message=message,
            current_step=int(current_step),
            total_steps=int(total_steps),
            partial=partial,
        )
        self.check_cancelled()


class JobManager:
    """Manages asynchronous background jobs using a thread pool executor."""

    _TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})

    def __init__(self, max_workers: int = 2, max_retained_jobs: int = 100) -> None:
        self.max_workers = int(max_workers)
        self.max_retained_jobs = max(0, int(max_retained_jobs))
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="stock_app_job",
        )
        self._jobs: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._cancel_events: Dict[str, threading.Event] = {}
        self._futures: Dict[str, Future[Any]] = {}
        self._start_times: Dict[str, float] = {}
        self._shutdown: bool = False
        self._lock = threading.RLock()

    def _prune_retained_jobs_locked(self) -> None:
        """Evicts oldest terminal jobs while total retained jobs exceed max_retained_jobs.

        Active ('queued' / 'running') jobs are never evicted; if all jobs are active,
        retention temporarily exceeds max_retained_jobs until jobs finish.
        Caller must hold self._lock.
        """
        excess = len(self._jobs) - self.max_retained_jobs
        if excess <= 0:
            return
        evict_ids: List[str] = []
        for jid, job in self._jobs.items():
            if job.get("status") in self._TERMINAL_STATUSES:
                evict_ids.append(jid)
                if len(evict_ids) >= excess:
                    break
        for jid in evict_ids:
            self._jobs.pop(jid, None)
            self._cancel_events.pop(jid, None)
            self._futures.pop(jid, None)
            self._start_times.pop(jid, None)

    def submit_job(
        self,
        job_type: str,
        title: str,
        fn: Callable[[JobContext], Any],
    ) -> Dict[str, Any]:
        """Submits a callable for background execution and returns initial snapshot."""
        job_id = uuid.uuid4().hex[:12]
        cancel_event = threading.Event()
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        job_snapshot: Dict[str, Any] = {
            "id": job_id,
            "job_id": job_id,
            "type": job_type,
            "job_type": job_type,
            "title": title,
            "status": "queued",
            "progress": 0.0,
            "step": "Queued",
            "message": "Queued",
            "current_step": 0,
            "total_steps": 0,
            "created_at": now_iso,
            "started_at": None,
            "completed_at": None,
            "duration_sec": 0.0,
            "elapsed_sec": 0.0,
            "result": None,
            "partial": None,
            "error": None,
        }

        ctx = JobContext(job_id=job_id, manager=self)

        def _worker() -> None:
            with self._lock:
                if cancel_event.is_set():
                    job = self._jobs.get(job_id)
                    if job:
                        job["status"] = "cancelled"
                        job["message"] = "Job cancelled by user"
                        job["completed_at"] = datetime.now(timezone.utc).isoformat(
                            timespec="seconds"
                        )
                    self._prune_retained_jobs_locked()
                    return
                job = self._jobs.get(job_id)
                start_time = time.perf_counter()
                if job:
                    job["status"] = "running"
                    job["started_at"] = datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    )
                    job["message"] = "Running"
                    self._start_times[job_id] = start_time

            try:
                ctx.check_cancelled()
                res = fn(ctx)
                ctx.check_cancelled()

                sanitized_res = sanitize_for_json(res)
                rounded_dur = round(time.perf_counter() - start_time, 3)
                now_done = datetime.now(timezone.utc).isoformat(timespec="seconds")
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job:
                        if cancel_event.is_set() or job.get("status") == "cancelled":
                            job["status"] = "cancelled"
                            job["message"] = "Job cancelled by user"
                            job["completed_at"] = now_done
                            job["duration_sec"] = rounded_dur
                            job["elapsed_sec"] = rounded_dur
                        else:
                            job["status"] = "completed"
                            job["progress"] = 1.0
                            job["message"] = "Completed"
                            job["completed_at"] = now_done
                            job["duration_sec"] = rounded_dur
                            job["elapsed_sec"] = rounded_dur
                            job["result"] = sanitized_res
                    self._start_times.pop(job_id, None)
                    self._prune_retained_jobs_locked()
            except JobCancelledError as e:
                rounded_dur = round(time.perf_counter() - start_time, 3)
                now_canc = datetime.now(timezone.utc).isoformat(timespec="seconds")
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job:
                        job["status"] = "cancelled"
                        job["message"] = str(e) or "Job cancelled by user"
                        job["completed_at"] = now_canc
                        job["duration_sec"] = rounded_dur
                        job["elapsed_sec"] = rounded_dur
                    self._start_times.pop(job_id, None)
                    self._prune_retained_jobs_locked()
            except Exception as exc:
                rounded_dur = round(time.perf_counter() - start_time, 3)
                now_fail = datetime.now(timezone.utc).isoformat(timespec="seconds")
                logger.error("Job %s (%s) failed: %s", job_id, job_type, exc, exc_info=True)
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job:
                        job["status"] = "failed"
                        job["message"] = f"Failed: {exc}"
                        job["error"] = str(exc)
                        job["completed_at"] = now_fail
                        job["duration_sec"] = rounded_dur
                        job["elapsed_sec"] = rounded_dur
                    self._start_times.pop(job_id, None)
                    self._prune_retained_jobs_locked()

        with self._lock:
            if self._shutdown:
                raise RuntimeError("JobManager has been shut down")
            self._jobs[job_id] = dict(job_snapshot)
            self._cancel_events[job_id] = cancel_event
            self._prune_retained_jobs_locked()
            try:
                future = self._executor.submit(_worker)
            except Exception:
                self._jobs.pop(job_id, None)
                self._cancel_events.pop(job_id, None)
                raise
            self._futures[job_id] = future

        return dict(job_snapshot)

    def _snapshot_job_locked(
        self, job_id: str, job: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Returns a snapshot copy with live elapsed_sec while running.

        Caller must hold self._lock.
        """
        snap = copy.deepcopy(job)
        if snap.get("status") == "running":
            started_perf = self._start_times.get(job_id)
            if started_perf is not None:
                snap["elapsed_sec"] = round(
                    max(0.0, time.perf_counter() - started_perf), 3
                )
        return snap

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves a snapshot of the current state for a job."""
        with self._lock:
            job = self._jobs.get(job_id)
            return self._snapshot_job_locked(job_id, job) if job is not None else None

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Returns recent jobs ordered newest first."""
        with self._lock:
            all_items = list(reversed(self._jobs.items()))
            return [
                self._snapshot_job_locked(jid, j) for jid, j in all_items[:limit]
            ]

    def cancel_job(self, job_id: str) -> bool:
        """Requests cooperative cancellation of a queued or running job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            if job["status"] in self._TERMINAL_STATUSES:
                return False

            # Signal cancellation to the running job
            event = self._cancel_events.get(job_id)
            if event:
                event.set()

            # Attempt to cancel from executor queue if not yet started
            future = self._futures.get(job_id)
            if future:
                future.cancel()

            # Update status immediately if queued
            if job["status"] == "queued":
                job["status"] = "cancelled"
                job["message"] = "Job cancelled by user"
                job["completed_at"] = datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                )
                self._prune_retained_jobs_locked()

            return True

    def _update_job_progress(
        self,
        job_id: str,
        progress: float,
        message: str = "",
        current_step: int = 0,
        total_steps: int = 0,
        partial: Any = None,
    ) -> None:
        sanitized_partial = sanitize_for_json(partial) if partial is not None else None
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("status") in self._TERMINAL_STATUSES:
                return
            job["progress"] = progress
            if message:
                job["message"] = message
                job["step"] = message
            job["current_step"] = current_step
            job["total_steps"] = total_steps
            if partial is not None:
                job["partial"] = sanitized_partial

    def _is_job_cancelled(self, job_id: str) -> bool:
        with self._lock:
            event = self._cancel_events.get(job_id)
            return event.is_set() if event is not None else False

    def shutdown(self, wait: bool = False) -> None:
        """Shuts down the underlying ThreadPoolExecutor."""
        with self._lock:
            self._shutdown = True
        self._executor.shutdown(wait=wait)

    def __enter__(self) -> JobManager:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown(wait=False)


_DEFAULT_JOB_MANAGER: Optional[JobManager] = None
_DEFAULT_LOCK = threading.Lock()


def get_job_manager() -> JobManager:
    """Returns the process-wide default JobManager instance."""
    global _DEFAULT_JOB_MANAGER
    with _DEFAULT_LOCK:
        if _DEFAULT_JOB_MANAGER is None:
            _DEFAULT_JOB_MANAGER = JobManager()
        return _DEFAULT_JOB_MANAGER


__all__ = [
    "JobCancelledError",
    "JobContext",
    "JobManager",
    "get_job_manager",
]
