import test from "node:test";
import assert from "node:assert/strict";

// ---------------------------------------------------------------------------
// Minimal DOM stub for running static/js/jobs_poller.js in Node ESM
// ---------------------------------------------------------------------------
function createClassList(el) {
  const set = new Set();
  const syncFromClassName = () => {
    set.clear();
    for (const c of String(el._className || "").split(/\s+/)) {
      if (c) set.add(c);
    }
  };
  const syncToClassName = () => {
    el._className = Array.from(set).join(" ");
  };
  return {
    add(...cls) {
      syncFromClassName();
      cls.forEach((c) => set.add(c));
      syncToClassName();
    },
    remove(...cls) {
      syncFromClassName();
      cls.forEach((c) => set.delete(c));
      syncToClassName();
    },
    contains(c) {
      syncFromClassName();
      return set.has(c);
    },
  };
}

function createElement(tag) {
  const el = {
    tagName: String(tag || "div").toUpperCase(),
    id: "",
    _className: "",
    _innerHTML: "",
    textContent: "",
    disabled: false,
    style: {},
    children: [],
    _listeners: new Map(),
    get className() {
      return this._className;
    },
    set className(val) {
      this._className = String(val || "");
    },
    get innerHTML() {
      return this._innerHTML;
    },
    set innerHTML(val) {
      this._innerHTML = String(val || "");
      if (this.id === "globalJobBanner") {
        domState.parseBannerButtons(this._innerHTML);
      }
    },
    appendChild(child) {
      this.children.push(child);
      if (this.id === "toastContainer") {
        domState.toasts.push({
          msg: child.textContent,
          isError: Boolean(child.style?.borderLeftColor),
        });
      }
      return child;
    },
    remove() {},
    addEventListener(evt, fn) {
      if (!this._listeners.has(evt)) this._listeners.set(evt, []);
      this._listeners.get(evt).push(fn);
    },
    click() {
      if (this.disabled) return;
      for (const fn of this._listeners.get("click") || []) {
        fn({ target: this });
      }
    },
  };
  el.classList = createClassList(el);
  return el;
}

const domState = {
  banner: null,
  toastContainer: null,
  buttons: new Map(),
  toasts: [],
  reset() {
    this.banner = null;
    this.toastContainer = createElement("div");
    this.toastContainer.id = "toastContainer";
    this.buttons.clear();
    this.toasts = [];
  },
  parseBannerButtons(html) {
    this.buttons.clear();
    for (const id of ["btnCancelActiveJob", "btnDismissJobBanner"]) {
      const re = new RegExp(`<button([^>]*id="${id}"[^>]*)>([^<]*)</button>`);
      const m = html.match(re);
      if (m) {
        const btn = createElement("button");
        btn.id = id;
        btn.disabled = /\bdisabled\b/.test(m[1]);
        btn.textContent = m[2].trim();
        this.buttons.set(id, btn);
      }
    }
  },
};

domState.reset();

globalThis.document = {
  createElement,
  body: {
    prepend(el) {
      if (el.id === "globalJobBanner") {
        domState.banner = el;
      }
    },
  },
  getElementById(id) {
    if (id === "globalJobBanner") return domState.banner;
    if (id === "toastContainer") return domState.toastContainer;
    return domState.buttons.get(id) || null;
  },
  querySelectorAll() {
    return [];
  },
};

const { runTrackedJob, hideJobBanner, updateJobBannerUI } = await import("../static/js/jobs_poller.js");

function makeJsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return body;
    },
  };
}

function makeNonJsonResponse(text, status = 503) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      throw new SyntaxError(`Unexpected token in JSON: ${text}`);
    },
  };
}

async function flushMicrotasks(count = 10) {
  for (let i = 0; i < count; i++) {
    await Promise.resolve();
  }
}

test.beforeEach(() => {
  hideJobBanner();
  domState.reset();
});

test.afterEach(() => {
  hideJobBanner();
});

// ---------------------------------------------------------------------------
// 1. Slow polls (>750ms): single in-flight, single onComplete, single toast
// ---------------------------------------------------------------------------
test("slow polls (>750ms): never overlaps requests and settles once", async () => {
  let inFlight = 0;
  let maxInFlight = 0;
  let pollCalls = 0;
  let onCompleteCalls = 0;

  globalThis.fetch = async (url) => {
    assert.equal(url, "/api/jobs/slow-A");
    pollCalls += 1;
    inFlight += 1;
    maxInFlight = Math.max(maxInFlight, inFlight);
    await new Promise((r) => setTimeout(r, 900));
    inFlight -= 1;
    return makeJsonResponse({
      ok: true,
      job: {
        job_id: "slow-A",
        status: "completed",
        progress: 1.0,
        result: { value: 42 },
      },
    });
  };

  const res = await runTrackedJob(
    { ok: true, job: { job_id: "slow-A", status: "running", progress: 0.1 } },
    {
      onComplete: (data) => {
        onCompleteCalls += 1;
        assert.deepEqual(data, { value: 42 });
      },
    }
  );

  assert.deepEqual(res, { value: 42 });
  assert.equal(maxInFlight, 1, "at most one poll should be in flight at a time");
  assert.equal(pollCalls, 1, "should not fire a second overlapping poll while slow poll is pending");
  assert.equal(onCompleteCalls, 1, "onComplete must fire exactly once");
  assert.equal(
    domState.toasts.filter((t) => !t.isError).length,
    1,
    "completion toast must fire exactly once"
  );
});

// ---------------------------------------------------------------------------
// 2. Superseded in-flight poll: abort + JOB_SUPERSEDED + no banner clobber
// ---------------------------------------------------------------------------
test("superseded in-flight poll aborts Job A, rejects with JOB_SUPERSEDED, and never clobbers Job B", async () => {
  let jobASignal = null;
  let resolveJobAFetch = null;
  let onErrorACalls = 0;

  globalThis.fetch = (url, opts = {}) => {
    if (url === "/api/jobs/job-A") {
      jobASignal = opts.signal;
      return new Promise((resolve) => {
        resolveJobAFetch = resolve;
      });
    }
    if (url === "/api/jobs/job-B") {
      return Promise.resolve(
        makeJsonResponse({
          ok: true,
          job: {
            job_id: "job-B",
            status: "completed",
            progress: 1.0,
            result: { winner: "B" },
          },
        })
      );
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const promiseA = runTrackedJob(
    { ok: true, job: { job_id: "job-A", status: "running", progress: 0.2 } },
    {
      onError: () => {
        onErrorACalls += 1;
      },
    }
  );

  // Wait for Job A's first fetch to be in-flight
  await flushMicrotasks();
  assert.ok(jobASignal, "Job A poll should have passed an AbortSignal");
  assert.equal(jobASignal.aborted, false);

  // Start Job B while Job A's poll is still pending
  const promiseB = runTrackedJob({
    ok: true,
    job: { job_id: "job-B", status: "running", progress: 0.1 },
  });

  // Job A must be aborted and rejected immediately with JOB_SUPERSEDED
  assert.equal(jobASignal.aborted, true, "Job A AbortSignal must be aborted on supersede");
  await assert.rejects(promiseA, (err) => {
    assert.equal(err.code, "JOB_SUPERSEDED");
    assert.equal(err.superseded, true);
    assert.equal(err.jobId, "job-A");
    assert.equal(err.supersededBy, "job-B");
    return true;
  });
  assert.equal(onErrorACalls, 0, "superseded job must not invoke onError");
  assert.equal(
    domState.toasts.filter((t) => t.isError).length,
    0,
    "superseded job must not show an error toast"
  );

  // Simulate Job A's fetch resolving late despite abort (worst-case clobber test)
  resolveJobAFetch(
    makeJsonResponse({
      ok: true,
      job: { job_id: "job-A", status: "failed", error: "stale A failure" },
    })
  );
  await flushMicrotasks();

  // Job B must complete cleanly and banner must still reflect Job B
  const resB = await promiseB;
  assert.deepEqual(resB, { winner: "B" });
  assert.ok(domState.banner.innerHTML.includes("#job-B"), "banner must display Job B");
  assert.ok(!domState.banner.innerHTML.includes("#job-A"), "banner must not be clobbered by Job A");
  assert.ok(domState.banner.classList.contains("banner-completed"));
});

// ---------------------------------------------------------------------------
// 3. HTTP 404 fast-fail (JOB_NOT_FOUND in 1 request)
// ---------------------------------------------------------------------------
test("HTTP 404 fast-fails in 1 request with JOB_NOT_FOUND and banner-failed", async () => {
  let pollCalls = 0;
  let onErrorCalls = 0;

  globalThis.fetch = async (url) => {
    assert.equal(url, "/api/jobs/gone-404");
    pollCalls += 1;
    return makeJsonResponse({ ok: false, error: "Job 'gone-404' not found." }, 404);
  };

  await assert.rejects(
    runTrackedJob(
      { ok: true, job: { job_id: "gone-404", status: "running" } },
      {
        onError: (err) => {
          onErrorCalls += 1;
          assert.equal(err.code, "JOB_NOT_FOUND");
        },
      }
    ),
    (err) => {
      assert.equal(err.code, "JOB_NOT_FOUND");
      assert.equal(err.status, 404);
      return true;
    }
  );

  assert.equal(pollCalls, 1, "404 must not retry");
  assert.equal(onErrorCalls, 1);
  assert.ok(domState.banner.classList.contains("banner-failed"));
});

// ---------------------------------------------------------------------------
// 4. Missing res.job fast-fails with JOB_NOT_FOUND in 1 request
// ---------------------------------------------------------------------------
test("missing res.job fast-fails in 1 request with JOB_NOT_FOUND", async () => {
  let pollCalls = 0;

  globalThis.fetch = async () => {
    pollCalls += 1;
    return makeJsonResponse({ ok: true }, 200);
  };

  await assert.rejects(
    runTrackedJob({ ok: true, job: { job_id: "no-payload", status: "running" } }),
    (err) => {
      assert.equal(err.code, "JOB_NOT_FOUND");
      assert.equal(err.status, 404);
      return true;
    }
  );

  assert.equal(pollCalls, 1);
  assert.ok(domState.banner.classList.contains("banner-failed"));
});

// ---------------------------------------------------------------------------
// 5. Transient 503 recovery (3 errors then completed)
// ---------------------------------------------------------------------------
test("transient 503 recovery: recovers after 3 consecutive 503s and resolves", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let pollCalls = 0;

  globalThis.fetch = async () => {
    pollCalls += 1;
    if (pollCalls <= 3) {
      // Also exercises safe JSON parsing on non-JSON 503 body
      return makeNonJsonResponse("<html>503 Service Unavailable</html>", 503);
    }
    return makeJsonResponse({
      ok: true,
      job: {
        job_id: "recover-503",
        status: "completed",
        progress: 1.0,
        result: { recovered: true },
      },
    });
  };

  const promise = runTrackedJob({
    ok: true,
    job: { job_id: "recover-503", status: "running" },
  });

  // Poll 1 -> 503 (backoff 750ms)
  await flushMicrotasks();
  assert.equal(pollCalls, 1);
  t.mock.timers.tick(750);

  // Poll 2 -> 503 (backoff 1500ms)
  await flushMicrotasks();
  assert.equal(pollCalls, 2);
  t.mock.timers.tick(1500);

  // Poll 3 -> 503 (backoff 2250ms)
  await flushMicrotasks();
  assert.equal(pollCalls, 3);
  t.mock.timers.tick(2250);

  // Poll 4 -> completed
  const res = await promise;
  assert.equal(pollCalls, 4);
  assert.deepEqual(res, { recovered: true });
});

// ---------------------------------------------------------------------------
// 6. Transient 503 exhaustion (5 errors -> JOB_POLL_FAILED)
// ---------------------------------------------------------------------------
test("transient 503 exhaustion: stops after 5 consecutive errors with JOB_POLL_FAILED", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let pollCalls = 0;

  globalThis.fetch = async () => {
    pollCalls += 1;
    return makeJsonResponse({ ok: false, error: "Backend restarting" }, 503);
  };

  const promise = runTrackedJob({
    ok: true,
    job: { job_id: "exhaust-503", status: "running" },
  });

  const backoffs = [750, 1500, 2250, 3000];
  for (let i = 0; i < backoffs.length; i++) {
    await flushMicrotasks();
    assert.equal(pollCalls, i + 1);
    t.mock.timers.tick(backoffs[i]);
  }

  await assert.rejects(promise, (err) => {
    assert.equal(err.code, "JOB_POLL_FAILED");
    assert.equal(err.status, 503);
    return true;
  });

  assert.equal(pollCalls, 5, "must stop polling after 5 consecutive transient errors");
  assert.ok(domState.banner.classList.contains("banner-failed"));

  // Advancing further timers must not trigger a 6th poll
  t.mock.timers.tick(10000);
  await flushMicrotasks();
  assert.equal(pollCalls, 5);
});

// ---------------------------------------------------------------------------
// 7. Server-reported failure: JOB_FAILED + suppressErrorToast
// ---------------------------------------------------------------------------
test("server-reported failed status rejects with JOB_FAILED and respects suppressErrorToast", async () => {
  globalThis.fetch = async () =>
    makeJsonResponse({
      ok: true,
      job: { job_id: "srv-fail", status: "failed", error: "CUDA OOM" },
    });

  await assert.rejects(
    runTrackedJob(
      { ok: true, job: { job_id: "srv-fail", status: "running" } },
      { suppressErrorToast: true }
    ),
    (err) => {
      assert.equal(err.code, "JOB_FAILED");
      assert.equal(err.message, "CUDA OOM");
      return true;
    }
  );

  assert.equal(
    domState.toasts.filter((t) => t.isError).length,
    0,
    "suppressErrorToast should prevent duplicate error toasts"
  );
  assert.ok(domState.banner.classList.contains("banner-failed"));
});

// ---------------------------------------------------------------------------
// 8. Cancellation: POST /cancel, disabled button persists across polls, JOB_CANCELLED
// ---------------------------------------------------------------------------
test("cancellation keeps cancel button disabled across polls and settles once with JOB_CANCELLED", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let pollCalls = 0;
  let cancelCalls = 0;
  let onErrorCalls = 0;

  globalThis.fetch = async (url, opts = {}) => {
    if (url === "/api/jobs/cancel-1/cancel" && opts.method === "POST") {
      cancelCalls += 1;
      return makeJsonResponse({ ok: true });
    }
    if (url === "/api/jobs/cancel-1") {
      pollCalls += 1;
      if (pollCalls <= 2) {
        return makeJsonResponse({
          ok: true,
          job: { job_id: "cancel-1", status: "running", progress: 0.3 * pollCalls },
        });
      }
      return makeJsonResponse({
        ok: true,
        job: { job_id: "cancel-1", status: "cancelled", progress: 0.6 },
      });
    }
    throw new Error(`Unexpected request: ${opts.method || "GET"} ${url}`);
  };

  const promise = runTrackedJob(
    { ok: true, job: { job_id: "cancel-1", status: "running", progress: 0.1 } },
    {
      onError: (err) => {
        onErrorCalls += 1;
        assert.equal(err.code, "JOB_CANCELLED");
      },
    }
  );

  // Poll 1 -> running
  await flushMicrotasks();
  assert.equal(pollCalls, 1);

  const btn1 = document.getElementById("btnCancelActiveJob");
  assert.ok(btn1, "cancel button should be rendered");
  assert.equal(btn1.disabled, false);

  // Click cancel
  btn1.click();
  await flushMicrotasks();
  assert.equal(cancelCalls, 1, "POST /api/jobs/cancel-1/cancel must be sent");
  assert.equal(btn1.disabled, true);
  assert.equal(btn1.textContent, "Cancelling...");

  // Poll 2 -> still running; re-rendered cancel button must STAY disabled
  t.mock.timers.tick(750);
  await flushMicrotasks();
  assert.equal(pollCalls, 2);
  const btn2 = document.getElementById("btnCancelActiveJob");
  assert.ok(btn2, "cancel button should still be rendered while running");
  assert.equal(btn2.disabled, true, "cancel button must stay disabled across poll re-renders");
  assert.equal(btn2.textContent, "Cancelling...");

  // Poll 3 -> cancelled
  t.mock.timers.tick(750);
  await assert.rejects(promise, (err) => {
    assert.equal(err.code, "JOB_CANCELLED");
    return true;
  });
  assert.equal(onErrorCalls, 1);

  // Auto-hide after 2500ms
  assert.equal(domState.banner.classList.contains("hidden"), false);
  t.mock.timers.tick(2500);
  assert.equal(domState.banner.classList.contains("hidden"), true);
});

// ---------------------------------------------------------------------------
// 9. hideJobBanner() while running: aborts fetch, clears timers, JOB_DISMISSED
// ---------------------------------------------------------------------------
test("hideJobBanner() while running aborts in-flight fetch and rejects with JOB_DISMISSED", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  let capturedSignal = null;
  let pollCalls = 0;

  globalThis.fetch = (url, opts = {}) => {
    assert.equal(url, "/api/jobs/dismiss-1");
    pollCalls += 1;
    capturedSignal = opts.signal;
    return new Promise(() => {}); // stays pending
  };

  const promise = runTrackedJob({
    ok: true,
    job: { job_id: "dismiss-1", status: "running", progress: 0.2 },
  });

  await flushMicrotasks();
  assert.equal(pollCalls, 1);
  assert.ok(capturedSignal);
  assert.equal(capturedSignal.aborted, false);

  hideJobBanner();

  assert.equal(capturedSignal.aborted, true, "hideJobBanner must abort in-flight poll");
  assert.equal(domState.banner.classList.contains("hidden"), true);
  assert.equal(domState.banner.innerHTML, "");

  await assert.rejects(promise, (err) => {
    assert.equal(err.code, "JOB_DISMISSED");
    assert.equal(err.jobId, "dismiss-1");
    return true;
  });

  // Advancing timers must not trigger any more polls
  t.mock.timers.tick(5000);
  await flushMicrotasks();
  assert.equal(pollCalls, 1);
});

// ---------------------------------------------------------------------------
// 10. Throwing onComplete / onError callbacks still settle the returned Promise
// ---------------------------------------------------------------------------
test("throwing onComplete still resolves the returned Promise with finalResult", async () => {
  globalThis.fetch = async () =>
    makeJsonResponse({
      ok: true,
      job: {
        job_id: "cb-ok",
        status: "completed",
        progress: 1.0,
        result: { ok: true },
      },
    });

  let callbackRan = false;
  const res = await runTrackedJob(
    { ok: true, job: { job_id: "cb-ok", status: "running" } },
    {
      onComplete: () => {
        callbackRan = true;
        throw new Error("boom in onComplete");
      },
    }
  );

  assert.equal(callbackRan, true);
  assert.deepEqual(res, { ok: true });
});

test("throwing onError still rejects the returned Promise (server failure & HTTP 404)", async () => {
  // Path A: finishError invoked from poll() try block (server status === "failed")
  globalThis.fetch = async () =>
    makeJsonResponse({
      ok: true,
      job: { job_id: "cb-err-srv", status: "failed", error: "Server failure" },
    });

  let errCbCalls = 0;
  await assert.rejects(
    runTrackedJob(
      { ok: true, job: { job_id: "cb-err-srv", status: "running" } },
      {
        onError: () => {
          errCbCalls += 1;
          throw new Error("boom in onError (server)");
        },
      }
    ),
    (err) => {
      assert.equal(err.code, "JOB_FAILED");
      assert.equal(err.message, "Server failure");
      return true;
    }
  );
  assert.equal(errCbCalls, 1);

  // Path B: finishError invoked from poll() catch block (HTTP 404)
  globalThis.fetch = async () => makeJsonResponse({ ok: false, error: "Not found" }, 404);

  await assert.rejects(
    runTrackedJob(
      { ok: true, job: { job_id: "cb-err-404", status: "running" } },
      {
        onError: () => {
          errCbCalls += 1;
          throw new Error("boom in onError (404)");
        },
      }
    ),
    (err) => {
      assert.equal(err.code, "JOB_NOT_FOUND");
      assert.equal(err.status, 404);
      return true;
    }
  );
  assert.equal(errCbCalls, 2);
});

// ---------------------------------------------------------------------------
// 11. M11: elapsed_sec / duration_sec formatting in updateJobBannerUI
// ---------------------------------------------------------------------------
test("M11: updateJobBannerUI renders terminal duration_sec without elapsed_sec=0 shadowing", () => {
  updateJobBannerUI({ id: "m11-1", status: "completed", elapsed_sec: 0, duration_sec: 4.25 });
  assert.ok(domState.banner.innerHTML.includes("(4.3s)"), `expected (4.3s), got: ${domState.banner.innerHTML}`);

  updateJobBannerUI({ id: "m11-2", status: "running", elapsed_sec: 1.5, duration_sec: 0 });
  assert.ok(domState.banner.innerHTML.includes("(1.5s)"), `expected (1.5s), got: ${domState.banner.innerHTML}`);

  updateJobBannerUI({ id: "m11-3", status: "queued", elapsed_sec: 0, duration_sec: 0 });
  assert.ok(domState.banner.innerHTML.includes("(--)"), `expected (--), got: ${domState.banner.innerHTML}`);
});

// ---------------------------------------------------------------------------
// 12. M37: inserts banner after .topbar when absent, syncs --topbar-height,
//     and reuses static #globalJobBanner without prepending to body
// ---------------------------------------------------------------------------
test("M37: ensureJobBannerEl inserts after .topbar and syncs --topbar-height", () => {
  let prependCalled = false;
  let insertedPosition = null;
  let insertedEl = null;
  const cssVars = new Map();

  const origPrepend = globalThis.document.body.prepend;
  const origQuerySelector = globalThis.document.querySelector;
  const origDocEl = globalThis.document.documentElement;

  globalThis.document.body.prepend = (el) => {
    prependCalled = true;
    return origPrepend(el);
  };
  globalThis.document.querySelector = (sel) => {
    if (sel === ".topbar") {
      return {
        insertAdjacentElement(pos, el) {
          insertedPosition = pos;
          insertedEl = el;
          domState.banner = el;
        },
        getBoundingClientRect() {
          return { height: 63.4 };
        },
      };
    }
    return null;
  };
  globalThis.document.documentElement = {
    style: {
      setProperty(k, v) {
        cssVars.set(k, v);
      },
    },
  };

  try {
    updateJobBannerUI({ id: "m37-1", status: "running", elapsed_sec: 1.0 });
    assert.equal(prependCalled, false, "must not call document.body.prepend when .topbar exists");
    assert.equal(insertedPosition, "afterend");
    assert.equal(insertedEl?.id, "globalJobBanner");
    assert.equal(cssVars.get("--topbar-height"), "64px");
  } finally {
    globalThis.document.body.prepend = origPrepend;
    globalThis.document.querySelector = origQuerySelector;
    globalThis.document.documentElement = origDocEl;
  }
});

test("M37: updateJobBannerUI reuses existing static #globalJobBanner and toggles .hidden", () => {
  const staticBanner = createElement("div");
  staticBanner.id = "globalJobBanner";
  staticBanner.className = "job-banner hidden";
  domState.banner = staticBanner;

  let prependCalled = false;
  const origPrepend = globalThis.document.body.prepend;
  globalThis.document.body.prepend = (el) => {
    prependCalled = true;
    return origPrepend(el);
  };

  try {
    updateJobBannerUI({ id: "m37-2", status: "running", elapsed_sec: 2.0 });
    assert.equal(prependCalled, false);
    assert.equal(domState.banner, staticBanner);
    assert.equal(staticBanner.classList.contains("hidden"), false);

    updateJobBannerUI(null);
    assert.equal(staticBanner.classList.contains("hidden"), true);
  } finally {
    globalThis.document.body.prepend = origPrepend;
  }
});
