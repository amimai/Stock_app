import test from "node:test";
import assert from "node:assert/strict";

// ---------------------------------------------------------------------------
// Minimal DOM & Fetch stub for testing M9, M56, M57, M58, M59, M60
// ---------------------------------------------------------------------------
const domState = {
  elements: new Map(),
  toasts: [],
};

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
    toggle(c, force) {
      syncFromClassName();
      if (force === undefined) {
        if (set.has(c)) set.delete(c);
        else set.add(c);
      } else if (force) {
        set.add(c);
      } else {
        set.delete(c);
      }
      syncToClassName();
      return set.has(c);
    },
    contains(c) {
      syncFromClassName();
      return set.has(c);
    },
  };
}

function createElement(tag = "div", id = "") {
  const el = {
    tagName: String(tag).toUpperCase(),
    id,
    _className: "",
    innerHTML: "",
    textContent: "",
    title: "",
    value: "",
    disabled: false,
    checked: false,
    dataset: {},
    style: {},
    children: [],
    get className() {
      return this._className;
    },
    set className(val) {
      this._className = String(val || "");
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
    querySelectorAll() {
      return [];
    },
    addEventListener() {},
  };
  el.classList = createClassList(el);
  return el;
}

function resetDom() {
  domState.elements.clear();
  domState.toasts = [];
  const ids = [
    "toastContainer",
    "dashboardView",
    "modelRunsView",
    "stockDetailView",
    "btnNavDashboard",
    "btnNavModelRuns",
    "detailTickerTitle",
    "detailUniverseBadge",
    "detailSectorBadge",
    "detailCompanyName",
    "btnTimeframe1D",
    "btnTimeframe1H",
    "marketRangeButtonsGroup",
    "detailLatestPrice",
    "detailLatestDate",
    "detailLatestChange",
    "detailSessionInfoPill",
    "stockPredictionsMenu",
    "stockPredCountBadge",
    "marketChartSubtitle",
    "coneChartSubtitle",
    "milestoneEvalTbody",
    "btnRefreshStockCache",
    "btnRefreshDualCache",
  ];
  for (const id of ids) {
    domState.elements.set(id, createElement("div", id));
  }
  domState.elements.get("stockDetailView").classList.add("hidden");
  domState.elements.get("btnTimeframe1D").classList.add("active");
  domState.elements.get("marketRangeButtonsGroup").innerHTML = "INITIAL_1D_BUTTONS";
}

globalThis.document = {
  getElementById(id) {
    return domState.elements.get(id) || null;
  },
  querySelectorAll() {
    return [];
  },
  createElement(tag) {
    return createElement(tag);
  },
};

globalThis.window = {
  StockAppCharts: {
    renderMarketOverlayChart() {},
    renderFocusedConeChart() {},
  },
};

let fetchImpl = async () => ({
  ok: true,
  status: 200,
  async json() {
    return {};
  },
});

globalThis.fetch = (...args) => fetchImpl(...args);

const { AppState } = await import("../static/js/state.js");
const {
  openStockDetail,
  switchStockTimeframe,
  renderStockDetailView,
  selectStockPrediction,
  refreshCurrentStockCache,
} = await import("../static/js/views/stock_detail.js");

function resetAppState() {
  AppState.view = "dashboard";
  AppState.navigationSeq = 0;
  AppState.activeInterval = "1d";
  AppState.chartRange = 180;
  AppState.currentStock = null;
  AppState.selectedPredictionId = null;
  AppState.activeNavigationList = [];
  AppState.activeNavigationIndex = -1;
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function jsonResponse(payload, ok = true, status = 200) {
  const body = ok && payload && typeof payload === "object" && !("ok" in payload)
    ? { ok: true, ...payload }
    : payload;
  return {
    ok,
    status,
    async json() {
      return body;
    },
  };
}

// ---------------------------------------------------------------------------
// M9 + M57: Header price/date/change formatting & stale-state reset
// ---------------------------------------------------------------------------
test("M9: renders (1d) and (1h) bar_change_pct labels accurately", () => {
  resetDom();
  resetAppState();

  // 1d mode
  AppState.activeInterval = "1d";
  AppState.currentStock = {
    ticker: "AAPL",
    interval: "1d",
    latest_bar: { close: 150.25, date: "2026-02-10" },
    day_change_pct: 0.025,
    bar_change_pct: 0.025,
    bars: [{}],
    predictions: [],
  };
  renderStockDetailView();
  const chgEl = domState.elements.get("detailLatestChange");
  assert.equal(domState.elements.get("detailLatestPrice").textContent, "$150.25");
  assert.equal(chgEl.textContent, "+2.50% (1d)");
  assert.equal(chgEl.className, "stock-latest-change text-bull");

  // 1h mode with bar_change_pct
  AppState.activeInterval = "1h";
  AppState.currentStock = {
    ticker: "AAPL",
    interval: "1h",
    latest_bar: { close: 151.0, timestamp: "2026-02-10 15:00" },
    bar_change_pct: -0.0125,
    day_change_pct: 0.03,
    bars: [{}, {}],
    predictions: [],
  };
  renderStockDetailView();
  assert.equal(chgEl.textContent, "-1.25% (1h)");
  assert.equal(chgEl.className, "stock-latest-change text-bear");

  // 1h mode with bar_change_pct: null falls back to true day_change_pct with (1d)
  AppState.currentStock = {
    ticker: "AAPL",
    interval: "1h",
    latest_bar: { close: 151.0, timestamp: "2026-02-10 15:00" },
    bar_change_pct: null,
    day_change_pct: 0.02,
    bars: [{}],
    predictions: [],
  };
  renderStockDetailView();
  assert.equal(chgEl.textContent, "+2.00% (1d)");
  assert.equal(chgEl.className, "stock-latest-change text-bull");
});

test("M57: resets stale price/date/change and className when latest_bar or change is missing", () => {
  resetDom();
  resetAppState();

  // Render Stock A with valid latest_bar
  AppState.currentStock = {
    ticker: "AAPL",
    interval: "1d",
    latest_bar: { close: 150.25, date: "2026-02-10" },
    day_change_pct: 0.025,
    bars: [{}],
    predictions: [],
  };
  renderStockDetailView();
  assert.equal(domState.elements.get("detailLatestPrice").textContent, "$150.25");
  assert.equal(domState.elements.get("detailLatestChange").className, "stock-latest-change text-bull");

  // Switch to Stock B with latest_bar: null
  AppState.currentStock = {
    ticker: "MSFT",
    interval: "1h",
    latest_bar: null,
    day_change_pct: null,
    bar_change_pct: null,
    bars: [],
    predictions: [],
  };
  renderStockDetailView();
  assert.equal(domState.elements.get("detailLatestPrice").textContent, "—");
  assert.equal(domState.elements.get("detailLatestChange").textContent, "—");
  assert.equal(domState.elements.get("detailLatestChange").className, "stock-latest-change");
  assert.ok(domState.elements.get("detailLatestDate").textContent.startsWith("Last bar: —"));
  assert.ok(domState.elements.get("detailLatestDate").textContent.includes("0 bars loaded, 1H"));

  // Valid latest_bar with null change resets text-bull/text-bear
  AppState.currentStock = {
    ticker: "NVDA",
    interval: "1d",
    latest_bar: { close: 99.5, date: "2026-02-10" },
    day_change_pct: -0.01,
    bars: [{}],
    predictions: [],
  };
  renderStockDetailView();
  assert.equal(domState.elements.get("detailLatestChange").className, "stock-latest-change text-bear");

  AppState.currentStock = {
    ticker: "GOOG",
    interval: "1d",
    latest_bar: { close: 42, date: "2026-02-10" },
    day_change_pct: null,
    bar_change_pct: null,
    bars: [{}],
    predictions: [],
  };
  renderStockDetailView();
  assert.equal(domState.elements.get("detailLatestChange").textContent, "—");
  assert.equal(domState.elements.get("detailLatestChange").className, "stock-latest-change");
});

// ---------------------------------------------------------------------------
// M58: Session info pill updates on selectStockPrediction
// ---------------------------------------------------------------------------
test("M58: selectStockPrediction refreshes and hides #detailSessionInfoPill", () => {
  resetDom();
  resetAppState();

  AppState.currentStock = {
    ticker: "AAPL",
    interval: "1d",
    latest_bar: { close: 150, date: "2026-02-10" },
    bars: [{}],
    predictions: [
      {
        id: 1,
        anchor_close: 150,
        anchor_date: "2026-02-10",
        ensemble_agreement: 0.8,
        session_info: { remaining_session_fraction: 0.5, intraday_progress: "Midday" },
      },
      {
        id: 2,
        anchor_close: 151,
        anchor_date: "2026-02-11",
        ensemble_agreement: 0.4,
        session_info: { rem_session_frac: 0.25 },
      },
      {
        id: 3,
        anchor_close: 152,
        anchor_date: "2026-02-12",
      },
    ],
  };
  AppState.selectedPredictionId = 1;
  renderStockDetailView();

  const pill = domState.elements.get("detailSessionInfoPill");
  assert.equal(pill.classList.contains("hidden"), false);
  assert.equal(pill.textContent, "Ensemble Agreement: 80% • Remaining Session: 50% • Session: Midday");

  selectStockPrediction(2);
  assert.equal(pill.classList.contains("hidden"), false);
  assert.equal(pill.textContent, "Ensemble Agreement: 40% • Remaining Session: 25%");

  selectStockPrediction(3);
  assert.equal(pill.classList.contains("hidden"), true);
  assert.equal(pill.textContent, "");

  selectStockPrediction(1);
  assert.equal(pill.classList.contains("hidden"), false);
  assert.equal(pill.textContent, "Ensemble Agreement: 80% • Remaining Session: 50% • Session: Midday");
});

// ---------------------------------------------------------------------------
// M56: Cross-view navigation hijack guard
// ---------------------------------------------------------------------------
test("M56: openStockDetail ignores late resolve/reject after navigationSeq changes", async () => {
  resetDom();
  resetAppState();

  // Case 1: Navigate away before resolve
  const d1 = deferred();
  fetchImpl = () => d1.promise;

  const p1 = openStockDetail("AAPL");
  AppState.view = "model_runs";
  AppState.navigationSeq += 1;
  d1.resolve(jsonResponse({ stock: { ticker: "AAPL", interval: "1d", bars: [], predictions: [] } }));
  const ok1 = await p1;

  assert.equal(ok1, false);
  assert.equal(AppState.view, "model_runs");
  assert.equal(AppState.currentStock, null);
  assert.equal(domState.elements.get("stockDetailView").classList.contains("hidden"), true);

  // Case 2: Navigate away before reject -> no error toast
  const d2 = deferred();
  fetchImpl = () => d2.promise;

  const p2 = openStockDetail("AAPL");
  AppState.view = "dashboard";
  AppState.navigationSeq += 1;
  d2.reject(new Error("network down"));
  const ok2 = await p2;

  assert.equal(ok2, false);
  assert.equal(domState.toasts.length, 0);

  // Case 3: Rapid ticker switch without navigationSeq change -> latest wins
  const dAapl = deferred();
  const dMsft = deferred();
  fetchImpl = (url) => (String(url).includes("AAPL") ? dAapl.promise : dMsft.promise);

  const pAapl = openStockDetail("AAPL");
  const pMsft = openStockDetail("MSFT");
  dMsft.resolve(jsonResponse({ stock: { ticker: "MSFT", interval: "1d", bars: [], predictions: [] } }));
  await pMsft;
  dAapl.resolve(jsonResponse({ stock: { ticker: "AAPL", interval: "1d", bars: [], predictions: [] } }));
  await pAapl;

  assert.equal(AppState.currentStock.ticker, "MSFT");
  assert.equal(AppState.view, "stock");
});

// ---------------------------------------------------------------------------
// M59 + M56: refreshCurrentStockCache optional chaining & navSeq guard
// ---------------------------------------------------------------------------
test("M59: refreshCurrentStockCache handles missing/null/valid result safely", async () => {
  resetDom();
  resetAppState();

  const payloads = [
    { ok: true },
    { ok: true, result: null },
    { ok: true, result: { rows: 252 } },
  ];
  const expectedRows = ["0 rows", "0 rows", "252 rows"];

  for (let i = 0; i < payloads.length; i++) {
    domState.toasts = [];
    AppState.currentStock = { ticker: "AAPL", interval: "1d", bars: [], predictions: [] };
    let stockReloaded = false;
    fetchImpl = async (url) => {
      if (String(url).includes("/api/cache/refresh")) {
        return jsonResponse(payloads[i]);
      }
      stockReloaded = true;
      return jsonResponse({ stock: { ticker: "AAPL", interval: "1d", bars: [], predictions: [] } });
    };

    await refreshCurrentStockCache();
    assert.equal(stockReloaded, true);
    assert.equal(domState.elements.get("btnRefreshStockCache").disabled, false);
    assert.equal(domState.toasts.length, 1);
    assert.equal(domState.toasts[0].isError, false);
    assert.ok(domState.toasts[0].msg.includes(expectedRows[i]));
  }

  // M56 post-action guard: navigating away during refresh skips openStockDetail
  domState.toasts = [];
  AppState.currentStock = { ticker: "AAPL", interval: "1d", bars: [], predictions: [] };
  const dRefresh = deferred();
  let stockReloaded = false;
  fetchImpl = (url) => {
    if (String(url).includes("/api/cache/refresh")) return dRefresh.promise;
    stockReloaded = true;
    return Promise.resolve(jsonResponse({ stock: { ticker: "AAPL", interval: "1d", bars: [], predictions: [] } }));
  };
  const pRef = refreshCurrentStockCache();
  AppState.view = "dashboard";
  AppState.navigationSeq += 1;
  dRefresh.resolve(jsonResponse({ ok: true, result: { rows: 10 } }));
  await pRef;
  assert.equal(stockReloaded, false);
  assert.equal(AppState.view, "dashboard");
});

// ---------------------------------------------------------------------------
// M60: switchStockTimeframe defers state/UI commit until fetch succeeds
// ---------------------------------------------------------------------------
test("M60: failed timeframe switch preserves state & UI, and retry succeeds", async () => {
  resetDom();
  resetAppState();

  AppState.activeInterval = "1d";
  AppState.chartRange = 180;
  AppState.currentStock = { ticker: "AAPL", interval: "1d", bars: [{}], predictions: [] };

  // Failed switch to 1h
  fetchImpl = async () => jsonResponse({ error: "No 1h data" }, false, 500);
  await switchStockTimeframe("1h");

  assert.equal(AppState.activeInterval, "1d");
  assert.equal(AppState.chartRange, 180);
  assert.equal(domState.elements.get("btnTimeframe1D").classList.contains("active"), true);
  assert.equal(domState.elements.get("btnTimeframe1H").classList.contains("active"), false);
  assert.equal(domState.elements.get("marketRangeButtonsGroup").innerHTML, "INITIAL_1D_BUTTONS");

  // Retry succeeds
  fetchImpl = async () =>
    jsonResponse({ stock: { ticker: "AAPL", interval: "1h", bars: [{}], predictions: [] } });
  await switchStockTimeframe("1h");

  assert.equal(AppState.activeInterval, "1h");
  assert.equal(AppState.chartRange, 140);
  assert.equal(domState.elements.get("btnTimeframe1H").classList.contains("active"), true);
  assert.equal(domState.elements.get("btnTimeframe1D").classList.contains("active"), false);
  assert.ok(domState.elements.get("marketRangeButtonsGroup").innerHTML.includes('data-range="140"'));
});

test("M60: out-of-order timeframe switch keeps latest response & handles no-stock state", async () => {
  resetDom();
  resetAppState();

  AppState.activeInterval = "1d";
  AppState.currentStock = { ticker: "AAPL", interval: "1d", bars: [{}], predictions: [] };

  const d1h = deferred();
  const d1d = deferred();
  fetchImpl = (url) => (String(url).includes("interval=1h") ? d1h.promise : d1d.promise);

  const p1h = switchStockTimeframe("1h");
  const p1d = openStockDetail("MSFT", null, "1d");

  d1d.resolve(jsonResponse({ stock: { ticker: "MSFT", interval: "1d", bars: [], predictions: [] } }));
  await p1d;
  d1h.resolve(jsonResponse({ stock: { ticker: "AAPL", interval: "1h", bars: [], predictions: [] } }));
  await p1h;

  assert.equal(AppState.activeInterval, "1d");
  assert.equal(AppState.currentStock.ticker, "MSFT");

  // No stock loaded yet
  AppState.currentStock = null;
  await switchStockTimeframe("1h");
  assert.equal(AppState.activeInterval, "1h");
  assert.equal(AppState.chartRange, 140);
});
