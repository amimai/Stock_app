import test from "node:test";
import assert from "node:assert/strict";

// ---------------------------------------------------------------------------
// Minimal DOM & Fetch mock for dashboard.js (M43, M45, M46, M47)
// ---------------------------------------------------------------------------
function createClassList(el) {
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
      if (force === undefined) {
        if (set.has(c)) set.delete(c);
        else set.add(c);
      } else if (force) {
        set.add(c);
      } else {
        set.delete(c);
      }
      syncTo();
      return set.has(c);
    },
    contains(c) {
      syncFrom();
      return set.has(c);
    },
  };
}

function createElement(tag = "div") {
  const el = {
    tagName: String(tag).toUpperCase(),
    id: "",
    _className: "",
    innerHTML: "",
    textContent: "",
    title: "",
    value: "",
    style: {},
    options: [],
    dataset: {},
    children: [],
    get className() {
      return this._className;
    },
    set className(val) {
      this._className = String(val || "");
    },
    appendChild(child) {
      this.children.push(child);
      return child;
    },
    remove() {},
    querySelectorAll() {
      return [];
    },
  };
  el.classList = createClassList(el);
  return el;
}

const domById = new Map();

function registerEl(id, tag = "div", initialValue = "") {
  const el = createElement(tag);
  el.id = id;
  el.value = initialValue;
  domById.set(id, el);
  return el;
}

function resetDom() {
  domById.clear();
  registerEl("toastContainer");
  registerEl("systemStatusLine");
  registerEl("kpiTrackedStocks");
  registerEl("kpiManualPreds");
  registerEl("kpiTotalPredsSub");
  registerEl("kpiScreenRuns");
  registerEl("kpiScreenHitsSub");
  registerEl("kpiParquetCount");
  registerEl("kpiModelArchSub");
  registerEl("trackedStocksTbody", "tbody");
  registerEl("parquetSearchTbody", "tbody");
  registerEl("screeningHistoryList");
  registerEl("predHistoryTbody", "tbody");
  registerEl("trackedFilterCountBadge");
  registerEl("sortIndicator2d");
  registerEl("thTrackedMetricTitle");
  registerEl("predHistorySourceSelect", "select", "all");
  registerEl("trackedModelFilterSelect", "select", "all");
  registerEl("filterTrackedModel", "select", "all");
  registerEl("filterTrackedTicker", "input", "");
  registerEl("filterTrackedName", "input", "");
  registerEl("filterTrackedSector", "select", "all");
  registerEl("filterTrackedPredsHits", "select", "all");
  registerEl("filterTrackedAnchorDate", "select", "all");
  registerEl("filterTracked2dRange", "select", "all");
  registerEl("filterTracked2dSort", "select", "none");
  registerEl("filterTracked2dMin", "input", "");
  registerEl("filterTracked2dMax", "input", "");
  registerEl("filterTracked2dCustomRow", "div");
  registerEl("trackedFilterSelect", "select", "all");
  registerEl("trackedSearchInput", "input", "");
  registerEl("btnFilterShortlist", "button");
  registerEl("parquetSearchInput", "input", "");
  registerEl("parquetUniverseSelect", "select", "all");
}

globalThis.document = {
  createElement,
  body: createElement("body"),
  getElementById(id) {
    return domById.get(id) || null;
  },
  querySelector() {
    return null;
  },
  querySelectorAll() {
    return [];
  },
  addEventListener() {},
};

globalThis.window = {
  addEventListener() {},
};

function mockJsonResponse(data) {
  const payload = { ok: true, ...data };
  return {
    ok: true,
    status: 200,
    text: async () => JSON.stringify(payload),
    json: async () => payload,
  };
}

// Mock fetch hookable per test
let fetchImpl = async () => mockJsonResponse({});
globalThis.fetch = (url, options) => fetchImpl(url, options);

const { AppState } = await import("../static/js/state.js");
const {
  loadOverview,
  clearTrackedTableFilters,
  renderTrackedStocksTable,
  searchParquetMemory,
  renderScreeningHistory,
} = await import("../static/js/views/dashboard.js");

function makeTrackedStock(ticker, overrides = {}) {
  return {
    ticker,
    name: `${ticker} Corp`,
    sector: "Tech",
    universe: "sp500",
    latest_run_id: "run_default",
    latest_anchor_date: "2025-01-10",
    latest_anchor_close: 100.0,
    manual_count: 1,
    screen_hit_count: 0,
    screen_categories: [],
    latest_summary: {
      cum2d_ret_10: -0.02,
      cum2d_ret_50: 0.02,
      cum2d_ret_90: 0.06,
      ...overrides.latest_summary,
    },
    ...overrides,
  };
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

// ---------------------------------------------------------------------------
// M43: cone_sharpe null quantile guard in dashboard.js
// ---------------------------------------------------------------------------
test("M43: cone_sharpe falls back to 0.04 spread when ret_10/ret_90 are null (no 40x inflation)", () => {
  resetDom();
  AppState.trackedViewMode = "cone_sharpe";
  AppState.activeHorizon = "2d";
  AppState.shortlistFilterActive = false;
  AppState.shortlistTickers = new Set();
  AppState.overview = {
    tracked_stocks: [
      makeTrackedStock("NULLQ", {
        latest_summary: {
          cum2d_ret_10: null,
          cum2d_ret_50: 0.02,
          cum2d_ret_90: null,
        },
      }),
      makeTrackedStock("VALIDQ", {
        latest_summary: {
          cum2d_ret_10: -0.02,
          cum2d_ret_50: 0.02,
          cum2d_ret_90: 0.06,
        },
      }),
      makeTrackedStock("NULL50", {
        latest_summary: {
          cum2d_ret_10: -0.02,
          cum2d_ret_50: null,
          cum2d_ret_90: 0.06,
        },
      }),
    ],
  };

  renderTrackedStocksTable();
  const html = domById.get("trackedStocksTbody").innerHTML;

  // NULLQ: 0.02 / 0.04 = 0.50 (previously 0.02 / 0.001 = 20.00)
  assert.ok(html.includes(">0.50<"), `Expected 0.50 for NULLQ, got: ${html}`);
  assert.ok(!html.includes("20.00"), "Must not inflate cone_sharpe 40x to 20.00");

  // VALIDQ: 0.02 / 0.08 = 0.25
  assert.ok(html.includes(">0.25<"), `Expected 0.25 for VALIDQ, got: ${html}`);

  // NULL50: ret_50 is null -> renders --
  assert.ok(html.includes("--"), "Expected -- for null ret_50");
});

// ---------------------------------------------------------------------------
// M45: clearTrackedTableFilters resets model filter (with reload) & shortlist
// ---------------------------------------------------------------------------
test("M45: clearTrackedTableFilters reloads /api/overview when model filter was active", async () => {
  resetDom();
  AppState.trackedViewMode = "directional";
  AppState.activeHorizon = "2d";
  AppState.shortlistFilterActive = false;
  AppState.shortlistTickers = new Set();
  AppState.overview = {
    tracked_stocks: [makeTrackedStock("ONLY_RUN_ABC", { latest_run_id: "run_abc" })],
  };

  domById.get("trackedModelFilterSelect").value = "run_abc";
  domById.get("filterTrackedModel").value = "run_abc";

  const fetchedUrls = [];
  fetchImpl = async (url) => {
    fetchedUrls.push(url);
    return mockJsonResponse({
      counts: { tracked_stocks: 2 },
      tracked_stocks: [
        makeTrackedStock("AAPL"),
        makeTrackedStock("MSFT"),
      ],
      screening_history: [],
      prediction_history: [],
    });
  };

  await clearTrackedTableFilters();

  assert.equal(domById.get("trackedModelFilterSelect").value, "all");
  assert.equal(domById.get("filterTrackedModel").value, "all");
  assert.equal(fetchedUrls.length, 1);
  assert.equal(fetchedUrls[0], "/api/overview?source=all&model_run=all");
  const tbodyHtml = domById.get("trackedStocksTbody").innerHTML;
  assert.ok(tbodyHtml.includes("AAPL"));
  assert.ok(tbodyHtml.includes("MSFT"));
});

test("M45: clearTrackedTableFilters does not fetch when model filter is already 'all'", () => {
  resetDom();
  AppState.trackedViewMode = "directional";
  AppState.activeHorizon = "2d";
  AppState.shortlistFilterActive = false;
  AppState.shortlistTickers = new Set();
  AppState.overview = {
    tracked_stocks: [makeTrackedStock("AAPL"), makeTrackedStock("NVDA")],
  };

  domById.get("trackedModelFilterSelect").value = "all";
  domById.get("filterTrackedModel").value = "all";
  domById.get("filterTrackedTicker").value = "AAPL";

  let fetchCalls = 0;
  fetchImpl = async () => {
    fetchCalls += 1;
    return { ok: true, json: async () => ({}) };
  };

  clearTrackedTableFilters();

  assert.equal(fetchCalls, 0);
  assert.equal(domById.get("filterTrackedTicker").value, "");
  const tbodyHtml = domById.get("trackedStocksTbody").innerHTML;
  assert.ok(tbodyHtml.includes("AAPL"));
  assert.ok(tbodyHtml.includes("NVDA"));
});

test("M45: clearTrackedTableFilters clears shortlistFilterActive and #btnFilterShortlist active class", () => {
  resetDom();
  AppState.trackedViewMode = "directional";
  AppState.activeHorizon = "2d";
  AppState.shortlistFilterActive = true;
  AppState.shortlistTickers = new Set(["AAPL"]);
  AppState.overview = {
    tracked_stocks: [makeTrackedStock("AAPL"), makeTrackedStock("TSLA")],
  };

  const btnShortlist = domById.get("btnFilterShortlist");
  btnShortlist.classList.add("active");

  clearTrackedTableFilters();

  assert.equal(AppState.shortlistFilterActive, false);
  assert.equal(btnShortlist.classList.contains("active"), false);
  const tbodyHtml = domById.get("trackedStocksTbody").innerHTML;
  assert.ok(tbodyHtml.includes("AAPL"));
  assert.ok(tbodyHtml.includes("TSLA"), "Non-shortlisted stock TSLA should now be rendered");
});

// ---------------------------------------------------------------------------
// M46: loadOverview() and searchParquetMemory() race & abort guards
// ---------------------------------------------------------------------------
test("M46: loadOverview() ignores out-of-order stale response and aborts prior request", async () => {
  resetDom();
  const reqA = deferred();
  const reqB = deferred();
  const signals = [];
  let callIdx = 0;

  fetchImpl = (_url, options) => {
    signals.push(options?.signal);
    return ++callIdx === 1 ? reqA.promise : reqB.promise;
  };

  const pA = loadOverview();
  const pB = loadOverview();

  assert.equal(signals[0]?.aborted, true, "First loadOverview signal should be aborted by second call");
  assert.equal(signals[1]?.aborted, false);

  reqB.resolve(mockJsonResponse({
    counts: { tracked_stocks: 99 },
    tracked_stocks: [makeTrackedStock("FRESH_B")],
    screening_history: [],
    prediction_history: [],
  }));
  await pB;

  // Resolve A afterward (ignoring abort in mock to verify sequence guard)
  reqA.resolve(mockJsonResponse({
    counts: { tracked_stocks: 1 },
    tracked_stocks: [makeTrackedStock("STALE_A")],
    screening_history: [],
    prediction_history: [],
  }));
  await pA;

  assert.equal(AppState.overview.counts.tracked_stocks, 99);
  assert.equal(domById.get("kpiTrackedStocks").textContent, 99);
  assert.ok(domById.get("trackedStocksTbody").innerHTML.includes("FRESH_B"));
  assert.ok(!domById.get("trackedStocksTbody").innerHTML.includes("STALE_A"));
});

test("M46: loadOverview() suppresses stale/abort error toasts but shows toast on latest failure", async () => {
  resetDom();
  const reqA = deferred();
  const reqB = deferred();
  let callIdx = 0;

  fetchImpl = () => (++callIdx === 1 ? reqA.promise : reqB.promise);

  const pA = loadOverview();
  const pB = loadOverview();

  reqB.resolve(mockJsonResponse({
    counts: { tracked_stocks: 5 },
    tracked_stocks: [],
    screening_history: [],
    prediction_history: [],
  }));
  await pB;

  // Reject stale request A with a generic network error
  reqA.reject(new Error("stale network failure"));
  await pA;

  assert.equal(domById.get("toastContainer").children.length, 0, "Stale error must not show a toast");

  // Now fail the latest request
  fetchImpl = async () => {
    throw new Error("latest boom");
  };
  await loadOverview();
  assert.equal(domById.get("toastContainer").children.length, 1, "Latest error must show a toast");
  assert.ok(domById.get("toastContainer").children[0].textContent.includes("latest boom"));
});

test("M46: searchParquetMemory() ignores out-of-order stale response, aborts prior, and suppresses stale errors", async () => {
  resetDom();
  const reqA = deferred();
  const reqB = deferred();
  const signals = [];
  let callIdx = 0;

  fetchImpl = (_url, options) => {
    signals.push(options?.signal);
    return ++callIdx === 1 ? reqA.promise : reqB.promise;
  };

  domById.get("parquetSearchInput").value = "AA";
  const pA = searchParquetMemory();
  domById.get("parquetSearchInput").value = "NVDA";
  const pB = searchParquetMemory();

  assert.equal(signals[0]?.aborted, true, "Prior parquet search signal should be aborted");

  reqB.resolve(mockJsonResponse({
    tickers: [{ ticker: "NVDA", name: "NVIDIA", sector: "Tech", universe: "sp500", total_predictions: 2 }],
  }));
  await pB;

  reqA.resolve(mockJsonResponse({
    tickers: [{ ticker: "AAPL", name: "Apple", sector: "Tech", universe: "sp500", total_predictions: 1 }],
  }));
  await pA;

  assert.equal(AppState.parquetTickers.length, 1);
  assert.equal(AppState.parquetTickers[0].ticker, "NVDA");
  assert.ok(domById.get("parquetSearchTbody").innerHTML.includes("NVDA"));
  assert.ok(!domById.get("parquetSearchTbody").innerHTML.includes("AAPL"));

  // Latest failure shows toast
  fetchImpl = async () => {
    throw new Error("parquet down");
  };
  await searchParquetMemory();
  assert.equal(domById.get("toastContainer").children.length, 1);
  assert.ok(domById.get("toastContainer").children[0].textContent.includes("parquet down"));
});

// ---------------------------------------------------------------------------
// M47: renderScreeningHistory() null/undefined universe safety + H3 XSS escape
// ---------------------------------------------------------------------------
test("M47: renderScreeningHistory() handles null/undefined/empty universe and escapes XSS payloads", () => {
  resetDom();
  AppState.overview = {
    screening_history: [
      { id: 1, universe: null, run_id: "default", top_n: 10, min_price: 5, total_screened: 100, duration_sec: 1.2, created_at: "2025-01-10" },
      { id: 2, universe: undefined, run_id: "default", top_n: 10, min_price: 5, total_screened: 100, duration_sec: 1.2, created_at: "2025-01-10" },
      { id: 3, universe: "", run_id: "default", top_n: 10, min_price: 5, total_screened: 100, duration_sec: 1.2, created_at: "2025-01-10" },
      { id: 4, universe: "sp500", run_id: "default", top_n: 10, min_price: 5, total_screened: 100, duration_sec: 1.2, created_at: "2025-01-10" },
      { id: 5, universe: '<img src=x onerror=1>', run_id: "default", top_n: 10, min_price: 5, total_screened: 100, duration_sec: 1.2, created_at: "2025-01-10" },
    ],
  };

  assert.doesNotThrow(() => renderScreeningHistory());
  const html = domById.get("screeningHistoryList").innerHTML;

  // Null / undefined / empty -> "--"
  const dashMatches = html.match(/<span class="badge badge-universe">--<\/span>/g) || [];
  assert.equal(dashMatches.length, 3, `Expected 3 '--' badges, got: ${html}`);

  // Valid string -> uppercased
  assert.ok(html.includes('<span class="badge badge-universe">SP500</span>'));

  // XSS payload -> escaped & uppercased, no raw <img
  assert.ok(!html.includes("<img"), "Raw <img tag must not appear in rendered HTML");
  assert.ok(html.includes("&lt;IMG SRC=X ONERROR=1&gt;"), `Expected escaped uppercase XSS payload, got: ${html}`);
});
