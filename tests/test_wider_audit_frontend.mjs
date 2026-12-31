import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");

// ---------------------------------------------------------------------------
// Minimal DOM + Window harness for Phase 2 wider-audit frontend regression tests
// ---------------------------------------------------------------------------
function makeClassList(el) {
  const set = new Set();
  const syncFrom = () => {
    set.clear();
    for (const c of String(el._className || "").split(/\s+/)) {
      if (c) set.add(c);
    }
  };
  const syncTo = () => {
    el._className = Array.from(set).join(" ");
  };
  return {
    add(...cls) {
      syncFrom();
      cls.forEach((c) => set.add(c));
      syncTo();
    },
    remove(...cls) {
      syncFrom();
      cls.forEach((c) => set.delete(c));
      syncTo();
    },
    toggle(c, force) {
      syncFrom();
      const on = force === undefined ? !set.has(c) : Boolean(force);
      if (on) set.add(c);
      else set.delete(c);
      syncTo();
      return on;
    },
    contains(c) {
      syncFrom();
      return set.has(c);
    },
  };
}

function makeEl(tag = "div", id = "") {
  const el = {
    tagName: String(tag).toUpperCase(),
    id,
    _className: "",
    _innerHTML: "",
    _innerHTMLSetCount: 0,
    textContent: "",
    value: "",
    checked: false,
    indeterminate: false,
    disabled: false,
    href: "",
    isConnected: true,
    dataset: {},
    style: {},
    children: [],
    parentElement: null,
    _attrs: new Map(),
    _listeners: new Map(),
    _queryMap: new Map(),
    get className() {
      return this._className;
    },
    set className(v) {
      this._className = String(v || "");
    },
    get innerHTML() {
      return this._innerHTML;
    },
    set innerHTML(v) {
      this._innerHTML = String(v || "");
      this._innerHTMLSetCount += 1;
    },
    setAttribute(k, v) {
      this._attrs.set(k, String(v));
    },
    getAttribute(k) {
      return this._attrs.has(k) ? this._attrs.get(k) : null;
    },
    appendChild(child) {
      child.parentElement = this;
      this.children.push(child);
      return child;
    },
    remove() {
      this.isConnected = false;
    },
    addEventListener(evt, fn, opts) {
      if (!this._listeners.has(evt)) this._listeners.set(evt, []);
      this._listeners.get(evt).push({ fn, opts });
    },
    dispatchEvent(evt) {
      for (const { fn } of this._listeners.get(evt.type) || []) {
        fn(evt);
      }
    },
    querySelector(sel) {
      return this._queryMap.get(sel) || null;
    },
    querySelectorAll(sel) {
      const hit = this._queryMap.get(sel);
      return hit ? [hit] : [];
    },
    closest() {
      return null;
    },
    contains(node) {
      return node === this || this.children.includes(node);
    },
    getBoundingClientRect() {
      return { left: 100, top: 100, right: 120, bottom: 120, width: 20, height: 20 };
    },
    focus() {},
  };
  el.classList = makeClassList(el);
  return el;
}

const byId = new Map();
const docListeners = new Map();
const winListeners = new Map();
const allBySelector = new Map();

const toastContainer = makeEl("div", "toastContainer");
byId.set("toastContainer", toastContainer);

globalThis.document = {
  documentElement: { style: { setProperty() {} } },
  body: {
    children: [],
    appendChild(el) {
      this.children.push(el);
      if (el.id) byId.set(el.id, el);
      return el;
    },
    prepend(el) {
      this.children.unshift(el);
      if (el.id) byId.set(el.id, el);
      return el;
    },
  },
  createElement(tag) {
    return makeEl(tag);
  },
  getElementById(id) {
    return byId.get(id) || null;
  },
  querySelector(sel) {
    const arr = allBySelector.get(sel);
    return arr && arr.length ? arr[0] : null;
  },
  querySelectorAll(sel) {
    return allBySelector.get(sel) || [];
  },
  addEventListener(evt, fn, opts) {
    if (!docListeners.has(evt)) docListeners.set(evt, []);
    docListeners.get(evt).push({ fn, opts });
  },
};

globalThis.window = {
  innerWidth: 1280,
  innerHeight: 800,
  devicePixelRatio: 1,
  addEventListener(evt, fn, opts) {
    if (!winListeners.has(evt)) winListeners.set(evt, []);
    winListeners.get(evt).push({ fn, opts });
  },
};

globalThis.confirm = () => true;

const { AppState, apiFetch } = await import("../static/js/state.js");
const { updateJobBannerUI, hideJobBanner } = await import("../static/js/jobs_poller.js");
const { initTooltips, showTooltipForButton, hideTooltip } = await import("../static/js/tooltips.js");
const { openStockDetail, runDetailStockPrediction, submitPredictModal } = await import("../static/js/views/stock_detail.js");
const { loadModels, inspectModelRun, optimizeAndPreviewEnsemble, saveEnsembleToCatalog } = await import("../static/js/views/model_runs.js");
const {
  buildModelTickerDiagnosticsHtml,
  handleTickerDiagnosticsEvent,
  resetTickerDiagnosticsState,
  loadAndRenderModelTickerDiagnostics,
} = await import("../static/js/views/ticker_diagnostics.js");
const { renderScreenRunInspector, submitScreenModal } = await import("../static/js/views/screening_inspector.js");

function makeResp(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return body;
    },
  };
}

// ---------------------------------------------------------------------------
// 1. High #14: Job banner patches in-place without innerHTML thrash
// ---------------------------------------------------------------------------
test("High #14: updateJobBannerUI patches existing nodes in-place and preserves cancel clicks", () => {
  const banner = makeEl("div", "globalJobBanner");
  const inner = makeEl("div");
  const spinner = makeEl("span");
  const titleEl = makeEl("strong");
  const idEl = makeEl("span");
  const elapsedEl = makeEl("span");
  const stepEl = makeEl("div");
  const fillEl = makeEl("div");
  const pctEl = makeEl("div");
  const actionBtn = makeEl("button");

  // Simulate skeleton mounted after first innerHTML set
  const origDesc = Object.getOwnPropertyDescriptor(banner, "innerHTML");
  Object.defineProperty(banner, "innerHTML", {
    get() {
      return origDesc.get.call(this);
    },
    set(v) {
      origDesc.set.call(this, v);
      banner._queryMap.clear();
      if (v && v.includes("job-banner-inner")) {
        banner._queryMap.set(".job-banner-inner", inner);
        if (v.includes("job-spinner")) banner._queryMap.set(".job-spinner", spinner);
        if (v.includes('data-job-el="title"')) banner._queryMap.set('[data-job-el="title"]', titleEl);
        if (v.includes('data-job-el="id"')) banner._queryMap.set('[data-job-el="id"]', idEl);
        if (v.includes('data-job-el="elapsed"')) banner._queryMap.set('[data-job-el="elapsed"]', elapsedEl);
        if (v.includes('data-job-el="step"')) banner._queryMap.set('[data-job-el="step"]', stepEl);
        if (v.includes('data-job-el="fill"')) banner._queryMap.set('[data-job-el="fill"]', fillEl);
        if (v.includes('data-job-el="pct"')) banner._queryMap.set('[data-job-el="pct"]', pctEl);
        if (v.includes('data-job-el="action-btn"')) banner._queryMap.set('[data-job-el="action-btn"]', actionBtn);
      }
    },
  });
  byId.set("globalJobBanner", banner);

  let cancelledId = null;
  updateJobBannerUI(
    { job_id: "j42", job_type: "screen", status: "running", progress: 0.25, message: "Step 1", elapsed_sec: 1.2 },
    (id) => { cancelledId = id; }
  );
  assert.equal(banner._innerHTMLSetCount, 1);
  assert.equal(pctEl.textContent, "25%");
  assert.equal(stepEl.textContent, "Step 1");
  assert.equal(actionBtn.id, "btnCancelActiveJob");

  // Second poll update MUST NOT rewrite innerHTML
  updateJobBannerUI(
    { job_id: "j42", job_type: "screen", status: "running", progress: 0.75, message: "Step 2", elapsed_sec: 2.5 },
    (id) => { cancelledId = id; }
  );
  assert.equal(banner._innerHTMLSetCount, 1, "subsequent poll must patch DOM in-place");
  assert.equal(pctEl.textContent, "75%");
  assert.equal(fillEl.style.width, "75%");
  assert.equal(stepEl.textContent, "Step 2");

  // Delegated click on action button fires cancel callback
  actionBtn.closest = () => actionBtn;
  banner.dispatchEvent({ type: "click", target: actionBtn });
  assert.equal(cancelledId, "j42");

  hideJobBanner();
});

// ---------------------------------------------------------------------------
// 2. High #17: Tooltips listen on capture scroll + resize and hide detached anchors
// ---------------------------------------------------------------------------
test("High #17: tooltips attach capture scroll + resize and hide when anchor detaches", () => {
  initTooltips();
  const scrollEntries = winListeners.get("scroll") || [];
  const resizeEntries = winListeners.get("resize") || [];
  assert.ok(scrollEntries.some((e) => e.opts && e.opts.capture === true), "scroll listener must use capture: true");
  assert.ok(resizeEntries.length > 0, "resize listener must be registered");

  const btn = makeEl("button");
  btn.dataset.tooltipKey = "mode_q50";
  btn.isConnected = true;
  showTooltipForButton(btn, { pinned: true });
  const card = byId.get("strategyFloatingTooltip");
  assert.ok(card && !card.classList.contains("hidden"));

  // Detach button and trigger scroll -> tooltip must auto-hide
  btn.isConnected = false;
  for (const { fn } of scrollEntries) fn();
  assert.ok(card.classList.contains("hidden"), "tooltip must hide when anchor is detached");
  hideTooltip();
});

// ---------------------------------------------------------------------------
// 3. High #18, #21, #22: Stock Detail navigationSeq, num_samples validation, 1H 420 bars
// ---------------------------------------------------------------------------
test("High #18 & #22: openStockDetail increments navigationSeq, discards stale response, and requests 420 bars for 1h", async () => {
  const urls = [];
  let resolveFirst;
  globalThis.fetch = (url) => {
    urls.push(url);
    if (urls.length === 1) {
      return new Promise((resolve) => {
        resolveFirst = () =>
          resolve(makeResp({ ok: true, stock: { ticker: "AAPL", interval: "1h", predictions: [] } }));
      });
    }
    return Promise.resolve(makeResp({ ok: true, stock: { ticker: "NVDA", interval: "1d", predictions: [] } }));
  };

  const seq0 = AppState.navigationSeq;
  const p1 = openStockDetail("AAPL", null, "1h");
  assert.equal(AppState.navigationSeq, seq0 + 1);
  assert.ok(urls[0].includes("bars=420"), `expected bars=420 for 1h, got ${urls[0]}`);

  await openStockDetail("NVDA", null, "1d");
  assert.equal(AppState.navigationSeq, seq0 + 2);
  assert.ok(urls[1].includes("bars=360"), `expected bars=360 for 1d, got ${urls[1]}`);
  assert.equal(AppState.currentStock?.ticker, "NVDA");

  // Resolve slow Stock A response after Stock B has loaded -> must be discarded
  resolveFirst();
  await p1;
  assert.equal(AppState.currentStock?.ticker, "NVDA", "stale Stock A response must not clobber Stock B");
});

test("High #21: runDetailStockPrediction and submitPredictModal reject non-numeric num_samples before fetch", async () => {
  let fetchCalled = false;
  globalThis.fetch = async () => {
    fetchCalled = true;
    return makeResp({ ok: true, prediction: { id: 1 } });
  };

  AppState.currentStock = { ticker: "NVDA" };
  const detailSamples = makeEl("input", "detailNumSamples");
  detailSamples.value = "abc";
  byId.set("detailNumSamples", detailSamples);
  await runDetailStockPrediction();
  assert.equal(fetchCalled, false, "runDetailStockPrediction must not fetch on NaN num_samples");

  const modalTicker = makeEl("input", "modalPredictTicker");
  modalTicker.value = "NVDA";
  const modalSamples = makeEl("input", "modalPredictSamples");
  modalSamples.value = "0";
  byId.set("modalPredictTicker", modalTicker);
  byId.set("modalPredictSamples", modalSamples);
  await submitPredictModal();
  assert.equal(fetchCalled, false, "submitPredictModal must not fetch on num_samples=0");
});

// ---------------------------------------------------------------------------
// 4. High #19 & Medium #1, #2: model_runs seq guard, header rollback, fullUniverse, double-submit
// ---------------------------------------------------------------------------
test("High #19: loadModels ignores out-of-order response and inspectModelRun rolls back header on error", async () => {
  let resolveFirst;
  let resolveSecond;
  let call = 0;
  globalThis.fetch = () =>
    new Promise((resolve) => {
      call += 1;
      if (call === 1) resolveFirst = resolve;
      else resolveSecond = resolve;
    });

  const p1 = loadModels();
  const p2 = loadModels();
  resolveSecond(makeResp({ ok: true, active_run_id: "new_model", models: [{ run_id: "new_model" }] }));
  await p2;
  resolveFirst(makeResp({ ok: true, active_run_id: "stale_model", models: [{ run_id: "stale_model" }] }));
  await p1;
  assert.equal(AppState.activeModelRunId, "new_model", "stale loadModels response must be ignored");

  // inspectModelRun error rollback
  const activeBarId = makeEl("span", "activeBarRunId");
  const activeBarBadge = makeEl("span", "activeBarBadge");
  byId.set("activeBarRunId", activeBarId);
  byId.set("activeBarBadge", activeBarBadge);
  AppState.availableModels = [{ run_id: "run_A" }, { run_id: "run_B" }];
  AppState.selectedModelDetail = { run_id: "run_A" };
  AppState.selectedLeaderboardRunId = "run_A";
  globalThis.fetch = async () => makeResp({ ok: false, error: "boom" }, 500);

  await inspectModelRun("run_B", false, true);
  assert.equal(AppState.selectedLeaderboardRunId, "run_A");
  assert.equal(activeBarId.textContent, "run_A");
});

test("Medium #1 & #2: ensemble fullUniverse=false is respected and saveEnsembleToCatalog guards double-submit", async () => {
  const cohortSel = makeEl("select", "btCohortSelect");
  cohortSel.value = "full:1.0";
  const fullChk = makeEl("input", "ensembleFullUniverse");
  fullChk.checked = false;
  byId.set("btCohortSelect", cohortSel);
  byId.set("ensembleFullUniverse", fullChk);
  AppState.availableModels = [{ run_id: "m1" }, { run_id: "m2" }];
  AppState.selectedLeaderboardRunIds = new Set(["m1", "m2"]);

  let capturedPreviewBody = null;
  globalThis.fetch = async (url, opts) => {
    if (url === "/api/ensembles/preview") {
      capturedPreviewBody = JSON.parse(opts.body);
      return makeResp({ ok: true, result: { weights: { m1: 0.5, m2: 0.5 } } });
    }
    return makeResp({ ok: true });
  };
  await optimizeAndPreviewEnsemble();
  assert.equal(capturedPreviewBody.full_universe, false, "unchecked Full Universe must not be overridden by btCohortSelect");

  // Double-submit guard on saveEnsembleToCatalog
  AppState.ensemblePreviewResult = { member_run_ids: ["m1", "m2"], weights: { m1: 0.5, m2: 0.5 } };
  let saveCalls = 0;
  let releaseSave;
  globalThis.fetch = (url) => {
    if (url === "/api/ensembles") {
      saveCalls += 1;
      return new Promise((resolve) => {
        releaseSave = () => resolve(makeResp({ ok: true }));
      });
    }
    return Promise.resolve(makeResp({ ok: true, models: [], tracked_stocks: [] }));
  };
  const s1 = saveEnsembleToCatalog();
  const s2 = saveEnsembleToCatalog();
  assert.equal(saveCalls, 1, "concurrent saveEnsembleToCatalog must be ignored");
  releaseSave();
  await Promise.all([s1, s2]);
});

// ---------------------------------------------------------------------------
// 5. High #20 & Medium #8: Ticker Diagnostics targeted search update & CSV filters
// ---------------------------------------------------------------------------
test("High #20 & Medium #8: ticker diagnostics CSV includes filters and search updates tbody without pane rebuild", async () => {
  resetTickerDiagnosticsState("run_diag", { force: true });
  const payload = {
    ok: true,
    available: true,
    run_id: "run_diag",
    evaluation_id: 7,
    horizon: "2d",
    min_obs: 10,
    available_horizons: ["2d"],
    summary: { breadth: { qualified_tickers: 2, total_tickers: 2 }, cohorts: { sector: [] } },
    rows: [
      { ticker: "NVDA", name: "NVIDIA", sector: "Tech", region: "AMER", accuracy_tier: "strong", n_obs: 20, ts_ic_spearman: 0.25, ic_shrunk: 0.22 },
      { ticker: "JPM", name: "JPMorgan", sector: "Finance", region: "AMER", accuracy_tier: "neutral", n_obs: 20, ts_ic_spearman: 0.05, ic_shrunk: 0.04 },
    ],
  };

  globalThis.fetch = async () => makeResp(payload);
  const pane = makeEl("div", "runTickerAccuracyPane");
  byId.set("runTickerAccuracyPane", pane);
  await loadAndRenderModelTickerDiagnostics("run_diag");

  const initialInnerCount = pane._innerHTMLSetCount;
  const tbodyEl = makeEl("tbody");
  const titleEl = makeEl("h4");
  const csvLink = makeEl("a");
  pane._queryMap.set('[data-diag-el="table-tbody"]', tbodyEl);
  pane._queryMap.set('[data-diag-el="table-title"]', titleEl);
  pane._queryMap.set('[data-diag-el="csv-link"]', csvLink);

  const searchInp = makeEl("input");
  searchInp.dataset.diagControl = "search-input";
  searchInp.value = "NVDA";
  searchInp.closest = (sel) => (sel === "[data-diag-control]" ? searchInp : null);
  pane.appendChild(searchInp);

  await handleTickerDiagnosticsEvent({ type: "input", target: searchInp });

  assert.equal(pane._innerHTMLSetCount, initialInnerCount, "search input must NOT rebuild entire pane innerHTML");
  assert.ok(tbodyEl.innerHTML.includes("NVDA"));
  assert.ok(!tbodyEl.innerHTML.includes("JPM"));
  assert.ok(titleEl.textContent.includes("1 matching"));
  assert.ok(csvLink.href.includes("search=NVDA"), `CSV URL must include search filter, got ${csvLink.href}`);

  // Also verify buildModelTickerDiagnosticsHtml embeds active search in CSV URL
  const html = buildModelTickerDiagnosticsHtml(payload);
  assert.ok(html.includes("search=NVDA"));
});

// ---------------------------------------------------------------------------
// 6. Medium #13 & #14: apiFetch GET Content-Type + HTTP 204; Screen modal validation & $0.00/0-hits
// ---------------------------------------------------------------------------
test("Medium #14: apiFetch omits Content-Type on GET/DELETE without body and handles HTTP 204", async () => {
  let seenHeaders = null;
  globalThis.fetch = async (_url, opts) => {
    seenHeaders = opts.headers;
    return { ok: true, status: 204, async json() { throw new Error("no body"); } };
  };
  const res = await apiFetch("/api/shortlist/NVDA", { method: "DELETE" });
  assert.deepEqual(res, { ok: true });
  assert.equal(seenHeaders["Content-Type"], undefined, "DELETE without body must not send Content-Type");

  globalThis.fetch = async (_url, opts) => {
    seenHeaders = opts.headers;
    return makeResp({ ok: true }, 200);
  };
  await apiFetch("/api/shortlist", { method: "POST", body: JSON.stringify({ ticker: "NVDA" }) });
  assert.equal(seenHeaders["Content-Type"], "application/json");
});

test("Medium #13: screening_inspector validates modal numeric inputs and renders $0.00 and 0/6 hits", async () => {
  let fetchCalled = false;
  globalThis.fetch = async () => {
    fetchCalled = true;
    return makeResp({ ok: true });
  };
  const btn = makeEl("button", "btnSubmitScreenModal");
  const topN = makeEl("input", "modalScreenTopN");
  topN.value = "0";
  byId.set("btnSubmitScreenModal", btn);
  byId.set("modalScreenTopN", topN);
  await submitScreenModal();
  assert.equal(fetchCalled, false, "submitScreenModal must reject topN=0");

  // Render $0.00 and hits=0
  const panel = makeEl("div", "screenRunInspectorPanel");
  const theadRow = makeEl("tr", "screenInspectorTheadRow");
  const tbody = makeEl("tbody", "screenInspectorTbody");
  byId.set("screenRunInspectorPanel", panel);
  byId.set("screenInspectorTheadRow", theadRow);
  byId.set("screenInspectorTbody", tbody);
  AppState.activeScreenTab = "bullish";
  AppState.activeScreenRun = {
    id: 99,
    screen_mode: "multi_pass",
    num_passes: 6,
    milestones: [2],
    results: {
      top_bullish: [
        { ticker: "ZERO", name: "Zero Co", last_close: 10, price_10: 0, price_90: 0, hits: 0, appearances: 6 },
      ],
    },
  };
  renderScreenRunInspector();
  assert.ok(tbody.innerHTML.includes("$0.00–$0.00"), "price_10/price_90=0 must render $0.00");
  assert.ok(tbody.innerHTML.includes("0/6"), "hits=0 with appearances=6 must render 0/6");
});

// ---------------------------------------------------------------------------
// 7. Static checks for Medium #9 (CSS cascade), #12 (modal ARIA), High #14 (aria-live)
// ---------------------------------------------------------------------------
test("Static checks: styles.css shortlist pill specificity and index.html ARIA attributes", () => {
  const css = fs.readFileSync(path.join(ROOT, "static/styles.css"), "utf8");
  assert.ok(css.includes(".preset-pill.preset-pill-shortlist.active"), "shortlist pill must out-specify .preset-pill.active");

  const html = fs.readFileSync(path.join(ROOT, "static/index.html"), "utf8");
  assert.ok(html.includes('id="globalJobBanner" class="job-banner hidden">'), "#globalJobBanner must not carry role=status or aria-live");
  assert.ok(html.includes('id="screenModal" class="modal-backdrop hidden" role="dialog" aria-modal="true"'));
  assert.ok(html.includes('id="predictModal" class="modal-backdrop hidden" role="dialog" aria-modal="true"'));

  const pollerSrc = fs.readFileSync(path.join(ROOT, "static/js/jobs_poller.js"), "utf8");
  assert.ok(pollerSrc.includes('data-job-el="step" role="status"'), "step element should own role=status");
});
