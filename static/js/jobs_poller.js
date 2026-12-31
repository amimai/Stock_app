/**
 * Non-Blocking Live Job Progress Poller & Banner for Stock_app.
 * Monitors async background tasks (Ensemble optimization, 3M re-testing, multi-pass screening),
 * polls GET /api/jobs/<id> every 750ms, and provides live status, progress bar, elapsed timer,
 * and cancellation controls.
 */

import { apiFetch, showToast } from "./state.js";
import { escapeHtml } from "./formatters.js";

const POLL_INTERVAL_MS = 750;
const MAX_CONSECUTIVE_POLL_ERRORS = 5;

let activeSession = null;
let nextSessionId = 1;

function makeJobError(message, code, extra = {}) {
  const err = new Error(message);
  err.code = code;
  Object.assign(err, extra);
  return err;
}

function ensureJobBannerEl() {
  let banner = document.getElementById("globalJobBanner");
  if (!banner) {
    banner = document.createElement("div");
    banner.id = "globalJobBanner";
    banner.className = "job-banner hidden";
    const topbar = typeof document.querySelector === "function"
      ? document.querySelector(".topbar")
      : null;
    if (topbar && typeof topbar.insertAdjacentElement === "function") {
      topbar.insertAdjacentElement("afterend", banner);
    } else {
      document.body.prepend(banner);
    }
  }
  return banner;
}

export function hideJobBanner() {
  if (activeSession) {
    const prev = activeSession;
    activeSession = null;
    prev.dismiss();
  }
  const banner = document.getElementById("globalJobBanner");
  if (banner) {
    banner.classList.add("hidden");
    banner.innerHTML = "";
  }
}

/**
 * Renders or updates the live job progress banner.
 */
export function updateJobBannerUI(job, onCancel, uiOpts = {}) {
  const banner = ensureJobBannerEl();
  if (!job) {
    banner.classList.add("hidden");
    return;
  }

  banner.classList.remove("hidden");
  const topbar = typeof document.querySelector === "function"
    ? document.querySelector(".topbar")
    : null;
  if (topbar && typeof topbar.getBoundingClientRect === "function" && document.documentElement?.style) {
    const h = Math.ceil(topbar.getBoundingClientRect().height);
    if (h > 0) document.documentElement.style.setProperty("--topbar-height", `${h}px`);
  }
  const rawProg = Number(job.progress || 0);
  const normProg = rawProg > 1.0 ? rawProg / 100.0 : rawProg;
  const progressPct = Math.max(0, Math.min(100, Math.round(normProg * 100)));
  const stepMsg = escapeHtml(job.message || job.step || job.status || "Processing background task...");
  const isTerminal = job.status === "completed" || job.status === "failed" || job.status === "cancelled";
  const durNum = Number(job.duration_sec);
  const elapNum = Number(job.elapsed_sec);
  const hasPosDur = Number.isFinite(durNum) && durNum > 0;
  const hasPosElap = Number.isFinite(elapNum) && elapNum > 0;
  const durVal = isTerminal
    ? (hasPosDur ? durNum : (hasPosElap ? elapNum : null))
    : (hasPosElap ? elapNum : (hasPosDur ? durNum : null));
  const elapsed = durVal !== null ? `${durVal.toFixed(1)}s` : "--";
  const jobIdRaw = job.job_id || job.id || "";
  const jobId = escapeHtml(jobIdRaw);
  const jobType = job.job_type || job.type || job.title || "TASK";
  const jobTitleText = String(jobType).replace(/_/g, " ").toUpperCase();
  const stepText = String(job.message || job.step || job.status || "Processing background task...");
  const isActiveStatus = job.status === "running" || job.status === "pending" || job.status === "queued";
  const cancelling = Boolean(uiOpts?.cancelling);
  const statusCls = job.status === "failed" ? "banner-failed" : job.status === "completed" ? "banner-completed" : "banner-running";

  banner.className = `job-banner ${statusCls}`;
  banner._onCancelJob = typeof onCancel === "function" ? onCancel : null;
  banner._activeJobId = jobIdRaw;

  const canPatchInPlace = typeof banner.querySelector === "function";
  if (canPatchInPlace) {
    if (!banner._clickBound && typeof banner.addEventListener === "function") {
      banner._clickBound = true;
      banner.addEventListener("click", (e) => {
        const target = e.target?.closest ? e.target.closest("#btnCancelActiveJob, #btnDismissJobBanner") : e.target;
        if (!target) return;
        if (target.id === "btnCancelActiveJob") {
          if (typeof banner._onCancelJob === "function") {
            banner._onCancelJob(banner._activeJobId);
          }
        } else if (target.id === "btnDismissJobBanner") {
          hideJobBanner();
        }
      });
    }

    if (!banner.querySelector(".job-banner-inner")) {
      banner.innerHTML = `
        <div class="job-banner-inner">
          <div class="job-banner-left">
            <span class="job-spinner"></span>
            <div class="job-banner-text">
              <div class="job-banner-title">
                <strong data-job-el="title"></strong>
                <span class="job-id-tag" data-job-el="id"></span>
                <span class="job-elapsed font-mono" data-job-el="elapsed"></span>
              </div>
              <div class="job-banner-step" data-job-el="step" role="status" aria-live="polite"></div>
            </div>
          </div>
          <div class="job-banner-center">
            <div class="job-progress-track">
              <div class="job-progress-fill" data-job-el="fill"></div>
            </div>
            <div class="job-progress-label font-mono" data-job-el="pct"></div>
          </div>
          <div class="job-banner-right">
            <button type="button" data-job-el="action-btn"></button>
          </div>
        </div>
      `;
    }

    const spinner = banner.querySelector(".job-spinner");
    if (spinner) spinner.className = `job-spinner ${isActiveStatus ? "spinning" : ""}`.trim();
    const titleEl = banner.querySelector('[data-job-el="title"]');
    if (titleEl) titleEl.textContent = jobTitleText;
    const idEl = banner.querySelector('[data-job-el="id"]');
    if (idEl) idEl.textContent = `#${jobIdRaw}`;
    const elapsedEl = banner.querySelector('[data-job-el="elapsed"]');
    if (elapsedEl) elapsedEl.textContent = `(${elapsed})`;
    const stepEl = banner.querySelector('[data-job-el="step"]');
    if (stepEl && stepEl.textContent !== stepText) stepEl.textContent = stepText;
    const fillEl = banner.querySelector('[data-job-el="fill"]');
    if (fillEl && fillEl.style) fillEl.style.width = `${progressPct}%`;
    const pctEl = banner.querySelector('[data-job-el="pct"]');
    if (pctEl) pctEl.textContent = `${progressPct}%`;
    const actionBtn = banner.querySelector('[data-job-el="action-btn"]');
    if (actionBtn) {
      if (isActiveStatus) {
        actionBtn.id = "btnCancelActiveJob";
        actionBtn.className = "btn btn-xs btn-cancel-job";
        actionBtn.disabled = cancelling;
        actionBtn.textContent = cancelling ? "Cancelling..." : "Cancel";
      } else {
        actionBtn.id = "btnDismissJobBanner";
        actionBtn.className = "btn btn-xs btn-secondary";
        actionBtn.disabled = false;
        actionBtn.textContent = "Dismiss";
      }
    }
    return;
  }

  banner.innerHTML = `
    <div class="job-banner-inner">
      <div class="job-banner-left">
        <span class="job-spinner ${isActiveStatus ? 'spinning' : ''}"></span>
        <div class="job-banner-text">
          <div class="job-banner-title">
            <strong>${escapeHtml(jobTitleText)}</strong>
            <span class="job-id-tag">#${jobId}</span>
            <span class="job-elapsed font-mono">(${elapsed})</span>
          </div>
          <div class="job-banner-step">${stepMsg}</div>
        </div>
      </div>
      <div class="job-banner-center">
        <div class="job-progress-track">
          <div class="job-progress-fill" style="width: ${progressPct}%"></div>
        </div>
        <div class="job-progress-label font-mono">${progressPct}%</div>
      </div>
      <div class="job-banner-right">
        ${
          isActiveStatus
            ? `<button type="button" class="btn btn-xs btn-cancel-job" id="btnCancelActiveJob"${cancelling ? " disabled" : ""}>${cancelling ? "Cancelling..." : "Cancel"}</button>`
            : `<button type="button" class="btn btn-xs btn-secondary" id="btnDismissJobBanner">Dismiss</button>`
        }
      </div>
    </div>
  `;

  document.getElementById("btnCancelActiveJob")?.addEventListener("click", () => {
    if (typeof onCancel === "function") {
      onCancel(job.job_id || job.id);
    }
  });

  document.getElementById("btnDismissJobBanner")?.addEventListener("click", () => {
    hideJobBanner();
  });
}

/**
 * Core entrypoint: monitors startPromiseOrJob, polls GET /api/jobs/<jobId> until finished,
 * and calls onComplete or onError.
 * Gracefully handles immediate synchronous responses as well.
 */
export async function runTrackedJob(startPromiseOrJob, options = {}) {
  const { onComplete, onError, suppressErrorToast = false } = options;

  let initialData = null;
  try {
    // 1. Resolve startPromiseOrJob
    if (typeof startPromiseOrJob?.then === "function") {
      initialData = await startPromiseOrJob;
    } else {
      initialData = startPromiseOrJob;
    }
  } catch (err) {
    if (typeof onError === "function") onError(err);
    else if (!suppressErrorToast) showToast(`Task failed: ${err.message}`, true);
    throw err;
  }

  // 2. Check if returned an immediate synchronous result (e.g. data.result or data.screening_run)
  if (initialData && !initialData.job && (initialData.result || initialData.screening_run || initialData.config)) {
    if (typeof onComplete === "function") {
      onComplete(initialData.result || initialData.screening_run || initialData.config || initialData);
    }
    return initialData;
  }

  const job = initialData?.job || initialData;
  const resolvedJobId = job?.job_id || job?.id;
  if (!job || !resolvedJobId) {
    // Direct result without a job container
    if (typeof onComplete === "function") onComplete(initialData);
    return initialData;
  }

  const jobId = resolvedJobId;

  // Supersede any previously active polling session before starting a new one
  if (activeSession) {
    const prev = activeSession;
    activeSession = null;
    prev.supersede(jobId);
  }

  return new Promise((resolve, reject) => {
    const startTime = Date.now();
    const session = {
      id: nextSessionId++,
      jobId,
      pollTimer: null,
      hideTimer: null,
      abortController: new AbortController(),
      settled: false,
      cancelling: false,
      consecutiveErrors: 0,
      clearTimers() {
        if (this.pollTimer !== null) {
          clearTimeout(this.pollTimer);
          this.pollTimer = null;
        }
        if (this.hideTimer !== null) {
          clearTimeout(this.hideTimer);
          this.hideTimer = null;
        }
      },
      supersede(newJobId) {
        this.clearTimers();
        this.abortController.abort();
        if (!this.settled) {
          this.settled = true;
          reject(
            makeJobError(
              `Job #${this.jobId} tracking superseded by job #${newJobId}`,
              "JOB_SUPERSEDED",
              { superseded: true, jobId: this.jobId, supersededBy: newJobId }
            )
          );
        }
      },
      dismiss() {
        this.clearTimers();
        this.abortController.abort();
        if (!this.settled) {
          this.settled = true;
          reject(
            makeJobError(`Job #${this.jobId} banner dismissed`, "JOB_DISMISSED", {
              jobId: this.jobId,
            })
          );
        }
      },
    };
    activeSession = session;

    const isCurrent = () => !session.settled && activeSession === session;

    async function handleCancel(idToCancel) {
      if (!isCurrent() || session.cancelling) return;
      const targetId = idToCancel || jobId;
      session.cancelling = true;
      const cancelBtn = document.getElementById("btnCancelActiveJob");
      if (cancelBtn) {
        cancelBtn.disabled = true;
        cancelBtn.textContent = "Cancelling...";
      }
      try {
        await apiFetch(`/api/jobs/${encodeURIComponent(targetId)}/cancel`, { method: "POST" });
        if (isCurrent()) {
          showToast(`Cancellation requested for job #${targetId}`);
        }
      } catch (err) {
        if (isCurrent()) {
          session.cancelling = false;
          showToast(`Could not cancel job: ${err.message}`, true);
          const btnNow = document.getElementById("btnCancelActiveJob");
          if (btnNow) {
            btnNow.disabled = false;
            btnNow.textContent = "Cancel";
          }
        }
      }
    }

    function finishSuccess(latestJob) {
      if (session.settled) return;
      session.settled = true;
      session.clearTimers();
      showToast(`✓ Job #${jobId} completed successfully!`);
      session.hideTimer = setTimeout(() => {
        if (activeSession === session) {
          hideJobBanner();
        }
      }, 3500);
      const finalResult = latestJob.result || latestJob;
      try {
        if (typeof onComplete === "function") {
          onComplete(finalResult);
        }
      } catch (cbErr) {
        console.error(`onComplete callback failed for job #${jobId}:`, cbErr);
      } finally {
        resolve(finalResult);
      }
    }

    function finishError(err, { toastMsg = null, autoHideMs = 0, callOnError = true } = {}) {
      if (session.settled) return;
      session.settled = true;
      session.clearTimers();
      if (toastMsg && (!suppressErrorToast || err.code === "JOB_CANCELLED")) {
        showToast(toastMsg, err.code !== "JOB_CANCELLED");
      }
      if (autoHideMs > 0) {
        session.hideTimer = setTimeout(() => {
          if (activeSession === session) {
            hideJobBanner();
          }
        }, autoHideMs);
      }
      try {
        if (callOnError && typeof onError === "function") {
          onError(err);
        }
      } catch (cbErr) {
        console.error(`onError callback failed for job #${jobId}:`, cbErr);
      } finally {
        reject(err);
      }
    }

    function scheduleNext(delayMs = POLL_INTERVAL_MS) {
      if (!isCurrent()) return;
      session.pollTimer = setTimeout(poll, delayMs);
    }

    // Render initial banner state
    updateJobBannerUI(job, handleCancel, { cancelling: session.cancelling });

    async function poll() {
      session.pollTimer = null;
      if (!isCurrent()) return;

      try {
        const res = await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
          signal: session.abortController.signal,
        });
        if (!isCurrent()) return; // Post-await generation check

        const latestJob = res?.job;
        if (!latestJob) {
          const err = makeJobError(
            `Job #${jobId} details not found on server`,
            "JOB_NOT_FOUND",
            { status: 404, jobId }
          );
          updateJobBannerUI({ ...job, status: "failed", message: err.message }, handleCancel);
          finishError(err, { toastMsg: `Job #${jobId} lost: ${err.message}` });
          return;
        }

        session.consecutiveErrors = 0;

        // Live client-side elapsed clock while job is queued/running
        const isActiveJob =
          latestJob.status === "queued" ||
          latestJob.status === "pending" ||
          latestJob.status === "running";
        if (isActiveJob && !Number(latestJob.elapsed_sec)) {
          latestJob.elapsed_sec = (Date.now() - startTime) / 1000;
        }

        updateJobBannerUI(latestJob, handleCancel, { cancelling: session.cancelling });

        if (latestJob.status === "completed") {
          finishSuccess(latestJob);
        } else if (latestJob.status === "failed") {
          const errMsg = latestJob.error || "Job failed on server";
          finishError(makeJobError(errMsg, "JOB_FAILED", { jobId }), {
            toastMsg: `Job #${jobId} failed: ${errMsg}`,
          });
        } else if (latestJob.status === "cancelled") {
          finishError(makeJobError("Job cancelled", "JOB_CANCELLED", { jobId }), {
            toastMsg: `Job #${jobId} was cancelled.`,
            autoHideMs: 2500,
          });
        } else {
          scheduleNext(POLL_INTERVAL_MS);
        }
      } catch (pollErr) {
        if (pollErr?.name === "AbortError" || !isCurrent()) return;

        const status = Number(pollErr?.status || 0);
        const isFatalHttp = status === 404 || status === 400 || status === 410;
        session.consecutiveErrors += 1;

        if (isFatalHttp || session.consecutiveErrors >= MAX_CONSECUTIVE_POLL_ERRORS) {
          const reason = isFatalHttp
            ? `Job #${jobId} no longer exists on server (HTTP ${status})`
            : `Lost connection polling job #${jobId} after ${session.consecutiveErrors} errors: ${pollErr.message}`;
          const err = makeJobError(
            reason,
            isFatalHttp ? "JOB_NOT_FOUND" : "JOB_POLL_FAILED",
            { status, jobId, cause: pollErr }
          );
          updateJobBannerUI({ ...job, status: "failed", message: reason }, handleCancel);
          finishError(err, { toastMsg: reason });
          return;
        }

        console.warn(
          `Polling error (${session.consecutiveErrors}/${MAX_CONSECUTIVE_POLL_ERRORS}) for job #${jobId}:`,
          pollErr
        );
        scheduleNext(Math.min(POLL_INTERVAL_MS * session.consecutiveErrors, 3000));
      }
    }

    // Immediate first poll; subsequent polls chained via setTimeout
    poll();
  });
}
