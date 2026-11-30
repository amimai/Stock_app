/**
 * Non-Blocking Live Job Progress Poller & Banner for Stock_app.
 * Monitors async background tasks (Ensemble optimization, 3M re-testing, multi-pass screening),
 * polls GET /api/jobs/<id> every 750ms, and provides live status, progress bar, elapsed timer,
 * and cancellation controls.
 */

import { apiFetch, showToast } from "./state.js";
import { escapeHtml } from "./formatters.js";

let activePollingInterval = null;
let currentTrackingJobId = null;

function ensureJobBannerEl() {
  let banner = document.getElementById("globalJobBanner");
  if (!banner) {
    banner = document.createElement("div");
    banner.id = "globalJobBanner";
    banner.className = "job-banner hidden";
    document.body.prepend(banner);
  }
  return banner;
}

export function hideJobBanner() {
  if (activePollingInterval) {
    clearInterval(activePollingInterval);
    activePollingInterval = null;
  }
  currentTrackingJobId = null;
  const banner = document.getElementById("globalJobBanner");
  if (banner) {
    banner.classList.add("hidden");
    banner.innerHTML = "";
  }
}

/**
 * Renders or updates the live job progress banner.
 */
export function updateJobBannerUI(job, onCancel) {
  const banner = ensureJobBannerEl();
  if (!job) {
    banner.classList.add("hidden");
    return;
  }

  banner.classList.remove("hidden");
  const rawProg = Number(job.progress || 0);
  const normProg = rawProg > 1.0 ? rawProg / 100.0 : rawProg;
  const progressPct = Math.max(0, Math.min(100, Math.round(normProg * 100)));
  const stepMsg = escapeHtml(job.message || job.step || job.status || "Processing background task...");
  const durVal = job.elapsed_sec ?? job.duration_sec;
  const elapsed = durVal !== undefined && durVal !== null && Number(durVal) > 0
    ? `${Number(durVal).toFixed(1)}s`
    : "--";
  const jobId = escapeHtml(job.job_id || job.id || "");
  const jobType = job.job_type || job.type || job.title || "TASK";
  const isActiveStatus = job.status === "running" || job.status === "pending" || job.status === "queued";
  const statusCls = job.status === "failed" ? "banner-failed" : job.status === "completed" ? "banner-completed" : "banner-running";

  banner.className = `job-banner ${statusCls}`;
  banner.innerHTML = `
    <div class="job-banner-inner">
      <div class="job-banner-left">
        <span class="job-spinner ${isActiveStatus ? 'spinning' : ''}"></span>
        <div class="job-banner-text">
          <div class="job-banner-title">
            <strong>${escapeHtml(String(jobType).replace(/_/g, " ").toUpperCase())}</strong>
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
            ? `<button type="button" class="btn btn-xs btn-cancel-job" id="btnCancelActiveJob">Cancel</button>`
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
  const { onComplete, onError } = options;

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
    else showToast(`Task failed: ${err.message}`, true);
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
  currentTrackingJobId = jobId;

  async function handleCancel(idToCancel) {
    const targetId = idToCancel || jobId;
    const cancelBtn = document.getElementById("btnCancelActiveJob");
    if (cancelBtn) {
      cancelBtn.disabled = true;
      cancelBtn.textContent = "Cancelling...";
    }
    try {
      await apiFetch(`/api/jobs/${encodeURIComponent(targetId)}/cancel`, { method: "POST" });
      showToast(`Cancellation requested for job #${targetId}`);
    } catch (err) {
      showToast(`Could not cancel job: ${err.message}`, true);
      if (cancelBtn) {
        cancelBtn.disabled = false;
        cancelBtn.textContent = "Cancel";
      }
    }
  }

  // Render initial banner state
  updateJobBannerUI(job, handleCancel);

  return new Promise((resolve, reject) => {
    const startTime = Date.now();

    async function poll() {
      if (currentTrackingJobId !== jobId) {
        // A newer job superseded this one
        return;
      }
      try {
        const res = await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        const latestJob = res.job;
        if (!latestJob) {
          throw new Error("Job details not found");
        }

        // Live client-side elapsed clock while job is queued/running
        if (!Number(latestJob.elapsed_sec) && !Number(latestJob.duration_sec)) {
          latestJob.elapsed_sec = (Date.now() - startTime) / 1000;
        }

        updateJobBannerUI(latestJob, handleCancel);

        if (latestJob.status === "completed") {
          clearInterval(activePollingInterval);
          activePollingInterval = null;
          showToast(`✓ Job #${jobId} completed successfully!`);
          setTimeout(() => {
            if (currentTrackingJobId === jobId) {
              hideJobBanner();
            }
          }, 3500);

          const finalResult = latestJob.result || latestJob;
          if (typeof onComplete === "function") {
            onComplete(finalResult);
          }
          resolve(finalResult);
        } else if (latestJob.status === "failed") {
          clearInterval(activePollingInterval);
          activePollingInterval = null;
          const errMsg = latestJob.error || "Job failed on server";
          showToast(`Job #${jobId} failed: ${errMsg}`, true);
          if (typeof onError === "function") {
            onError(new Error(errMsg));
          }
          reject(new Error(errMsg));
        } else if (latestJob.status === "cancelled") {
          clearInterval(activePollingInterval);
          activePollingInterval = null;
          showToast(`Job #${jobId} was cancelled.`);
          setTimeout(() => {
            if (currentTrackingJobId === jobId) {
              hideJobBanner();
            }
          }, 2500);
          const cancelErr = new Error("Job cancelled");
          if (typeof onError === "function") onError(cancelErr);
          reject(cancelErr);
        }
      } catch (pollErr) {
        console.warn(`Polling error for job #${jobId}:`, pollErr);
      }
    }

    if (activePollingInterval) clearInterval(activePollingInterval);
    activePollingInterval = setInterval(poll, 750);
    // Immediate first poll
    poll();
  });
}
