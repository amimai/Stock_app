import test from "node:test";
import assert from "node:assert/strict";

// ---------------------------------------------------------------------------
// Minimal DOM stub for unified top dashboard filter tests across ALL panels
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

function decodeHtmlEntities(str) {
  return String(str || "")
    .replace(/&gt;/g, ">")
    .replace(/&lt;/g, "<")
    .replace(/&ge;/g, "≥")
    .replace(/&le;/g, "≤")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&amp;/g, "&");
}

function createHTMLOptionsCollection(items = []) {
  // Real browser HTMLOptionsCollection: array-like & iterable, Array.isArray === false
  const col = {
    get length() {
      return items.length;
    },
    item(i) {
      return items[i] ?? null;
    },
    [Symbol.iterator]() {
      return items[Symbol.iterator]();
    },
  };
  for (let i = 0; i < items.length; i++) {
    col[i] = items[i];
  }
  return col;
}

function parseOptionsFromHtml(html) {
  const opts = [];
  const re = /<option\b([^>]*)>([\s\S]*?)<\/option>/gi;
  let m;
  while ((m = re.exec(String(html || ""))) !== null) {
    const attrs = m[1] || "";
    const rawText = m[2] || "";
    const valMatch = attrs.match(/\bvalue\s*=\s*"([^"]*)"/i) || attrs.match(/\bvalue\s*=\s*'([^']*)'/i);
    const textContent = decodeHtmlEntities(rawText.replace(/<[^>]+>/g, "").trim());
    const value = valMatch ? decodeHtmlEntities(valMatch[1]) : textContent;
    const selected = /\bselected\b/i.test(attrs);
    opts.push({ value, textContent, selected });
  }
  return opts;
}

function createElement(id, tag = "div", initialValue = "", initialOptionsHtml = null) {
  const upperTag = String(tag).toUpperCase();
  const el = {
    tagName: upperTag,
    id,
    _className: "",
    _innerHTML: "",
    _value: initialValue,
    _options: createHTMLOptionsCollection([]),
    textContent: "",
    title: "",
    checked: false,
    disabled: false,
    style: {},
    dataset: {},
    children: [],
    get options() {
      return this._options;
    },
    set options(arr) {
      this._options = createHTMLOptionsCollection(Array.from(arr || []));
    },
    get innerHTML() {
      return this._innerHTML;
    },
    set innerHTML(val) {
      this._innerHTML = String(val || "");
      if (this.tagName === "SELECT") {
        const parsed = parseOptionsFromHtml(this._innerHTML);
        this._options = createHTMLOptionsCollection(parsed);
        const selOpt = parsed.find((o) => o.selected);
        if (selOpt) {
          this._value = selOpt.value;
        } else if (parsed.length > 0 && !parsed.some((o) => o.value === this._value)) {
          this._value = parsed[0].value;
        }
      }
    },
    get value() {
      return this._value;
    },
    set value(val) {
      const strVal = val === null || val === undefined ? "" : String(val);
      if (this.tagName === "SELECT" && this._options.length > 0) {
        const exists = Array.from(this._options).some((o) => o.value === strVal);
        // Simulate real browser <select>.value rejection when value is not in options
        this._value = exists ? strVal : "";
      } else {
        this._value = strVal;
      }
    },
    get className() {
      return this._className;
    },
    set className(val) {
      this._className = String(val || "");
    },
    setAttribute() {},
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
  if (initialOptionsHtml !== null) {
    el.innerHTML = initialOptionsHtml;
    if (initialValue !== "") {
      el.value = initialValue;
    }
  }
  return el;
}

const localStorageStore = new Map();
Object.defineProperty(globalThis, "localStorage", {
  configurable: true,
  writable: true,
  value: {
    getItem: (k) => (localStorageStore.has(String(k)) ? localStorageStore.get(String(k)) : null),
    setItem: (k, v) => localStorageStore.set(String(k), String(v)),
    removeItem: (k) => localStorageStore.delete(String(k)),
    clear: () => localStorageStore.clear(),
  },
});

const domById = new Map();
function reg(id, tag = "div", initialValue = "", initialOptionsHtml = null) {
  const el = createElement(id, tag, initialValue, initialOptionsHtml);
  domById.set(id, el);
  return el;
}

function resetDom() {
  domById.clear();
  localStorageStore.clear();
  if (typeof AppState !== "undefined") {
    AppState.dashboardFiltersHydrated = false;
    AppState.pendingSavedFilters = null;
  }
  // Unified top filter panel controls (with browser-like HTMLOptionsCollection on selects)
  reg("dashFilterSearch", "input", "");
  reg("trackedModelFilterSelect", "select", "all", '<option value="all">All Models</option>');
  reg(
    "parquetUniverseSelect",
    "select",
    "all",
    `
      <option value="all">All Universes</option>
      <option value="sp500">S&amp;P 500</option>
      <option value="nasdaq100">NASDAQ 100</option>
      <option value="indexes">Global Indexes</option>
    `
  );
  reg("filterTrackedSector", "select", "all", '<option value="all">All Sectors</option>');
  reg(
    "trackedFilterSelect",
    "select",
    "all",
    `
      <option value="all">All Sources</option>
      <option value="manual">Manual Predictions</option>
      <option value="screen">Screen Hits</option>
      <option value="bullish">Bullish Hits</option>
      <option value="bearish">Bearish Hits</option>
      <option value="volatility">Volatility Plays</option>
      <option value="index">Index Signals</option>
    `
  );
  reg("filterTrackedAnchorDate", "select", "all", '<option value="all">All Dates</option>');
  reg(
    "filterTracked2dRange",
    "select",
    "all",
    `
      <option value="all">All Ranges</option>
      <option value="pos">Positive (&gt; 0%)</option>
      <option value="neg">Negative (&lt; 0%)</option>
      <option value="m0.5_0.0">-0.50% to 0.00%</option>
      <option value="custom">Custom Range...</option>
    `
  );
  reg("filterTracked2dMin", "input", "");
  reg("filterTracked2dMax", "input", "");
  reg("filterTracked2dCustomRow", "div");
  reg(
    "filterTracked2dSort",
    "select",
    "none",
    `
      <option value="none">Sort: Default</option>
      <option value="desc">Sort: High → Low</option>
      <option value="asc">Sort: Low → High</option>
    `
  );
  reg("filterTrackedMinIc", "input", "");
  reg("filterTrackedMinHitRate", "input", "");
  reg("filterTrackedKeepUnrated", "input", "");
  reg("btnFilterShortlist", "button");
  reg("dashActiveFilterCount", "span");
  reg("dashActiveFilterChips", "div");
  reg("dashFilterBody", "div");
  reg("btnToggleDashFilters", "button");
  reg("dashFilterSaveStatus", "span");
  reg("dashFilterPresetSelect", "select", "", '<option value="">Saved Presets...</option>');
  reg("btnDeleteDashPreset", "button");

  // All 5 dashboard panel targets & count badges
  reg("kpiTrackedStocksSub", "div");
  reg("trackedStocksTbody", "tbody");
  reg("trackedFilterCountBadge", "span");
  reg("thTrackedMetricTitle", "span");
  reg("sortIndicator2d", "span");
  reg("parquetSearchTbody", "tbody");
  reg("parquetFilterCountBadge", "span");
  reg("screeningHistoryList", "div");
  reg("screenHistoryCountBadge", "span");
  reg("predHistoryTbody", "tbody");
  reg("predHistoryCountBadge", "span");
  reg("thPredHistoryActiveMed", "th");
  reg("screenRunInspectorPanel", "div");
  reg("screenInspectorTitle", "span");
  reg("screenInspectorMeta", "p");
  reg("screenInspectorTheadRow", "tr");
  reg("screenInspectorTbody", "tbody");
  reg("screenFilterCountBadge", "span");
  reg("toastContainer", "div");
}

globalThis.document = {
  createElement: (tag) => createElement("", tag),
  body: createElement("body", "body"),
  getElementById: (id) => domById.get(id) || null,
  querySelector: () => null,
  querySelectorAll: () => [],
  addEventListener: () => {},
};
globalThis.window = { addEventListener: () => {} };
let fetchImpl = async () => ({
  ok: true,
  status: 200,
  json: async () => ({
    ok: true,
    tickers: [],
    tracked_stocks: [],
    screening_history: [],
    prediction_history: [],
    counts: {},
  }),
});
globalThis.fetch = (url, opts) => fetchImpl(url, opts);

const { AppState } = await import("../static/js/state.js");
const { passesReliabilityFilter } = await import("../static/js/formatters.js");
const {
  applyAllDashboardFilters,
  applySavedDashboardFilterState,
  clearSingleDashboardFilter,
  clearTrackedTableFilters,
  loadOverview,
  searchParquetMemory,
  setTrackedViewMode,
  serializeDashboardFilters,
  saveDashboardFiltersNow,
  schedulePersistDashboardFilters,
  loadSavedDashboardFilters,
  saveDashboardFilterPreset,
  applyDashboardFilterPreset,
  deleteDashboardFilterPreset,
  populateTrackedFilterDropdowns,
  renderDashboardFilterSummary,
  renderDashboardOverview,
  renderTrackedStocksTable,
  renderScreeningHistory,
  renderPredictionHistory,
} = await import("../static/js/views/dashboard.js");
const {
  renderScreenRunInspector,
  submitScreenModal,
} = await import("../static/js/views/screening_inspector.js");

function seedDashboardData() {
  AppState.activeHorizon = "2d";
  AppState.trackedViewMode = "directional";
  AppState.shortlistFilterActive = false;
  AppState.shortlistTickers = new Set(["NVDA"]);
  AppState.activeScreenTab = "bullish";

  AppState.overview = {
    tracked_stocks: [
      {
        ticker: "NVDA",
        name: "NVIDIA Corp",
        sector: "Technology",
        universe: "nasdaq100",
        latest_run_id: "m_v2",
        latest_anchor_date: "2026-12-20",
        latest_anchor_close: 140,
        manual_count: 1,
        screen_hit_count: 1,
        screen_categories: ["bullish"],
        latest_summary: { cum2d_ret_50: 0.032, cum2d_ret_10: 0.01, cum2d_ret_90: 0.06 },
        reliability: { ts_ic_spearman: 0.21, dir_hit_rate: 0.62, accuracy_tier: "strong", horizon: "2d", n_obs: 60 },
      },
      {
        ticker: "XOM",
        name: "Exxon Mobil",
        sector: "Energy",
        universe: "sp500",
        latest_run_id: "m_v1",
        latest_anchor_date: "2026-12-18",
        latest_anchor_close: 110,
        manual_count: 0,
        screen_hit_count: 1,
        screen_categories: ["bearish"],
        latest_summary: { cum2d_ret_50: -0.015, cum2d_ret_10: -0.04, cum2d_ret_90: 0.01 },
        reliability: { ts_ic_spearman: -0.04, dir_hit_rate: 0.44, accuracy_tier: "weak", horizon: "2d", n_obs: 60 },
      },
    ],
    screening_history: [
      {
        id: 10,
        universe: "nasdaq100",
        run_id: "m_v2",
        top_n: 10,
        min_price: 5,
        total_screened: 100,
        duration_sec: 1.5,
        created_at: "2026-12-20T10:00:00Z",
        top_bullish_preview: [{ ticker: "NVDA", cum2d_ret_50: 0.032 }],
        top_bearish_preview: [],
      },
      {
        id: 11,
        universe: "sp500",
        run_id: "m_v1",
        top_n: 10,
        min_price: 5,
        total_screened: 500,
        duration_sec: 3.1,
        created_at: "2026-12-18T10:00:00Z",
        top_bullish_preview: [],
        top_bearish_preview: [{ ticker: "XOM", cum2d_ret_50: -0.015 }],
      },
    ],
    prediction_history: [
      {
        id: 101,
        ticker: "NVDA",
        run_id: "m_v2",
        source: "manual",
        screen_category: null,
        anchor_date: "2026-12-20",
        anchor_close: 140,
        created_at: "2026-12-20T11:00:00Z",
        sector: "Technology",
        universe: "nasdaq100",
        summary: { cum2d_ret_50: 0.032 },
        reliability: { ts_ic_spearman: 0.21, dir_hit_rate: 0.62, accuracy_tier: "strong", horizon: "2d", n_obs: 60 },
      },
      {
        id: 102,
        ticker: "XOM",
        run_id: "m_v1",
        source: "screen",
        screen_category: "bearish",
        anchor_date: "2026-12-18",
        anchor_close: 110,
        created_at: "2026-12-18T11:00:00Z",
        sector: "Energy",
        universe: "sp500",
        summary: { cum2d_ret_50: -0.015 },
        reliability: { ts_ic_spearman: -0.04, dir_hit_rate: 0.44, accuracy_tier: "weak", horizon: "2d", n_obs: 60 },
      },
    ],
  };

  AppState.parquetTickers = [
    {
      ticker: "NVDA",
      name: "NVIDIA Corp",
      sector: "Technology",
      universe: "nasdaq100",
      total_predictions: 1,
      reliability: { ts_ic_spearman: 0.21, dir_hit_rate: 0.62, accuracy_tier: "strong", horizon: "2d", n_obs: 60 },
    },
    {
      ticker: "XOM",
      name: "Exxon Mobil",
      sector: "Energy",
      universe: "sp500",
      total_predictions: 1,
      reliability: { ts_ic_spearman: -0.04, dir_hit_rate: 0.44, accuracy_tier: "weak", horizon: "2d", n_obs: 60 },
    },
  ];

  AppState.activeScreenRun = {
    id: 10,
    universe: "nasdaq100",
    created_at: "2026-12-20T10:00:00Z",
    results: {
      milestones: [1, 2],
      top_bullish: [
        { ticker: "NVDA", name: "NVIDIA Corp", sector: "Technology", universe: "nasdaq100", last_close: 140, day1_ret_50: 0.015, cum2d_ret_50: 0.032 },
        { ticker: "XOM", name: "Exxon Mobil", sector: "Energy", universe: "sp500", last_close: 110, day1_ret_50: -0.005, cum2d_ret_50: -0.015 },
      ],
    },
    ticker_reliability: {
      NVDA: { ts_ic_spearman: 0.21, dir_hit_rate: 0.62, accuracy_tier: "strong", horizon: "2d", n_obs: 60 },
      XOM: { ts_ic_spearman: -0.04, dir_hit_rate: 0.44, accuracy_tier: "weak", horizon: "2d", n_obs: 60 },
    },
  };
}

test("Unified top filters affect ALL 5 dashboard panels simultaneously (Tracked, Parquet, Screen History, Pred History, Screen Inspector)", () => {
  resetDom();
  seedDashboardData();

  // 1. Unified Search filters all 5 panels
  domById.get("dashFilterSearch").value = "NVDA";
  applyAllDashboardFilters();

  assert.match(domById.get("trackedStocksTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("trackedStocksTbody").innerHTML, /XOM/);

  assert.match(domById.get("parquetSearchTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("parquetSearchTbody").innerHTML, /XOM/);

  assert.match(domById.get("screeningHistoryList").innerHTML, /Screen #10/);
  assert.doesNotMatch(domById.get("screeningHistoryList").innerHTML, /Screen #11/);

  assert.match(domById.get("predHistoryTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("predHistoryTbody").innerHTML, /XOM/);

  assert.match(domById.get("screenInspectorTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("screenInspectorTbody").innerHTML, /XOM/);

  assert.equal(domById.get("dashActiveFilterCount").textContent, "1 active");
  assert.match(domById.get("dashActiveFilterChips").innerHTML, /data-filter-key="search"/);
  assert.equal(domById.get("screenHistoryCountBadge").textContent, "1/2");
  assert.equal(domById.get("predHistoryCountBadge").textContent, "1/2");
  assert.equal(domById.get("parquetFilterCountBadge").textContent, "Showing 1 of 2");
  assert.equal(domById.get("screenFilterCountBadge").textContent, "Showing 1 / 2");

  // 2. Clear search chip and apply unified Backtest Reliability filter (Min IC + Min HR %)
  clearSingleDashboardFilter("search");
  assert.equal(domById.get("dashFilterSearch").value, "");

  domById.get("filterTrackedMinIc").value = "0.05";
  domById.get("filterTrackedMinHitRate").value = "55";
  applyAllDashboardFilters();

  assert.match(domById.get("trackedStocksTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("trackedStocksTbody").innerHTML, /XOM/);

  assert.match(domById.get("parquetSearchTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("parquetSearchTbody").innerHTML, /XOM/);

  assert.match(domById.get("predHistoryTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("predHistoryTbody").innerHTML, /XOM/);

  assert.match(domById.get("screenInspectorTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("screenInspectorTbody").innerHTML, /XOM/);

  assert.equal(domById.get("dashActiveFilterCount").textContent, "2 active");

  // 3. Unified Universe + Sector filters
  clearTrackedTableFilters();
  assert.equal(domById.get("dashActiveFilterCount").textContent, "All data");

  populateTrackedFilterDropdowns();
  domById.get("parquetUniverseSelect").value = "sp500";
  domById.get("filterTrackedSector").value = "Energy";
  applyAllDashboardFilters();

  assert.match(domById.get("trackedStocksTbody").innerHTML, /XOM/);
  assert.doesNotMatch(domById.get("trackedStocksTbody").innerHTML, /NVDA/);
  assert.match(domById.get("parquetSearchTbody").innerHTML, /XOM/);
  assert.doesNotMatch(domById.get("parquetSearchTbody").innerHTML, /NVDA/);
  assert.match(domById.get("screeningHistoryList").innerHTML, /Screen #11/);
  assert.doesNotMatch(domById.get("screeningHistoryList").innerHTML, /Screen #10/);
  assert.match(domById.get("predHistoryTbody").innerHTML, /XOM/);
  assert.doesNotMatch(domById.get("predHistoryTbody").innerHTML, /NVDA/);
  assert.match(domById.get("screenInspectorTbody").innerHTML, /XOM/);
  assert.doesNotMatch(domById.get("screenInspectorTbody").innerHTML, /NVDA/);

  // 4. Unified Shortlist filter affects all ticker tables
  clearTrackedTableFilters();
  AppState.shortlistFilterActive = true;
  applyAllDashboardFilters();

  assert.match(domById.get("trackedStocksTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("trackedStocksTbody").innerHTML, /XOM/);
  assert.match(domById.get("parquetSearchTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("parquetSearchTbody").innerHTML, /XOM/);
  assert.match(domById.get("predHistoryTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("predHistoryTbody").innerHTML, /XOM/);
  assert.match(domById.get("screenInspectorTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("screenInspectorTbody").innerHTML, /XOM/);
  assert.match(domById.get("dashActiveFilterChips").innerHTML, /Shortlist Only/);
});

test("Dashboard filter settings save, restore across simulated restart (including mode range & pending sector/date), and support named presets", async () => {
  resetDom();
  seedDashboardData();
  AppState.dashboardFiltersHydrated = false;
  AppState.dashboardFilterPresets = [];
  AppState.activeFilterPresetName = "";
  AppState.pendingSavedFilters = null;

  // Simulated server-side SQLite store
  let serverDoc = {
    active: {},
    activePresetName: "",
    presets: [],
    updated_at: "",
  };

  fetchImpl = async (url, opts = {}) => {
    const method = (opts.method || "GET").toUpperCase();
    if (url === "/api/preferences/dashboard-filters" && method === "GET") {
      return { ok: true, status: 200, json: async () => ({ ok: true, settings: structuredClone(serverDoc) }) };
    }
    if (url === "/api/preferences/dashboard-filters" && method === "POST") {
      const body = JSON.parse(opts.body);
      serverDoc = {
        ...serverDoc,
        active: body.active,
        activePresetName: body.activePresetName || "",
      };
      return { ok: true, status: 200, json: async () => ({ ok: true, settings: structuredClone(serverDoc) }) };
    }
    if (url === "/api/preferences/dashboard-filters/presets" && method === "POST") {
      const body = JSON.parse(opts.body);
      const next = serverDoc.presets.filter((p) => p.name.toLowerCase() !== body.name.toLowerCase());
      next.push({ name: body.name, filters: body.filters, saved_at: "2026-12-26T15:20:00Z" });
      serverDoc = { ...serverDoc, presets: next, active: body.filters, activePresetName: body.name };
      return { ok: true, status: 200, json: async () => ({ ok: true, settings: structuredClone(serverDoc) }) };
    }
    if (url.startsWith("/api/preferences/dashboard-filters/presets/") && method === "DELETE") {
      const name = decodeURIComponent(url.slice("/api/preferences/dashboard-filters/presets/".length));
      serverDoc = {
        ...serverDoc,
        presets: serverDoc.presets.filter((p) => p.name.toLowerCase() !== name.toLowerCase()),
        activePresetName: serverDoc.activePresetName.toLowerCase() === name.toLowerCase() ? "" : serverDoc.activePresetName,
      };
      return { ok: true, status: 200, json: async () => ({ ok: true, settings: structuredClone(serverDoc) }) };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({
        ok: true,
        tickers: AppState.parquetTickers,
        tracked_stocks: AppState.overview.tracked_stocks,
        screening_history: AppState.overview.screening_history,
        prediction_history: AppState.overview.prediction_history,
        counts: {},
      }),
    };
  };

  // Configure non-default filters across every row and save
  populateTrackedFilterDropdowns();
  domById.get("dashFilterSearch").value = "NVDA";
  domById.get("parquetUniverseSelect").value = "nasdaq100";
  domById.get("filterTrackedSector").value = "Technology";
  domById.get("trackedFilterSelect").value = "bullish";
  domById.get("filterTrackedAnchorDate").value = "2026-12-20";
  AppState.activeHorizon = "5d";
  setTrackedViewMode("cone_sharpe", { skipApply: true });
  domById.get("filterTracked2dRange").value = "sharpe_gt_50";
  domById.get("filterTracked2dSort").value = "desc";
  domById.get("filterTrackedMinIc").value = "0.08";
  domById.get("filterTrackedMinHitRate").value = "55";
  domById.get("filterTrackedKeepUnrated").checked = true;
  AppState.shortlistFilterActive = true;

  const snap = serializeDashboardFilters();
  assert.equal(snap.search, "NVDA");
  assert.equal(snap.horizon, "5d");
  assert.equal(snap.mode, "cone_sharpe");
  assert.equal(snap.metricRange, "sharpe_gt_50");
  assert.equal(snap.minIc, "0.08");
  assert.equal(snap.minHitRate, "55");
  assert.equal(snap.keepUnrated, true);
  assert.equal(snap.shortlistOnly, true);

  await saveDashboardFiltersNow({ showFeedback: false });
  assert.equal(domById.get("dashFilterSaveStatus").textContent, "✓ Saved");

  // Save a named preset too
  await saveDashboardFilterPreset("High IC Tech");
  assert.equal(AppState.dashboardFilterPresets.length, 1);
  assert.equal(AppState.activeFilterPresetName, "High IC Tech");
  assert.match(domById.get("dashFilterPresetSelect").innerHTML, /High IC Tech/);

  // Simulate full app restart: wipe DOM & AppState completely
  resetDom();
  AppState.activeHorizon = "2d";
  AppState.trackedViewMode = "directional";
  AppState.shortlistFilterActive = false;
  AppState.dashboardFiltersHydrated = false;
  AppState.dashboardFilterPresets = [];
  AppState.activeFilterPresetName = "";
  AppState.pendingSavedFilters = null;

  await loadSavedDashboardFilters();
  assert.equal(AppState.dashboardFiltersHydrated, true);
  assert.equal(domById.get("dashFilterSearch").value, "NVDA");
  assert.equal(domById.get("parquetUniverseSelect").value, "nasdaq100");
  assert.equal(domById.get("trackedFilterSelect").value, "bullish");
  assert.equal(AppState.activeHorizon, "5d");
  assert.equal(AppState.trackedViewMode, "cone_sharpe");
  assert.equal(domById.get("filterTracked2dRange").value, "sharpe_gt_50");
  assert.equal(domById.get("filterTracked2dSort").value, "desc");
  assert.equal(domById.get("filterTrackedMinIc").value, "0.08");
  assert.equal(domById.get("filterTrackedMinHitRate").value, "55");
  assert.equal(domById.get("filterTrackedKeepUnrated").checked, true);
  assert.equal(AppState.shortlistFilterActive, true);
  assert.equal(AppState.activeFilterPresetName, "High IC Tech");

  // Pending dynamic dropdowns (sector & anchorDate) restore once overview populates options
  assert.equal(AppState.pendingSavedFilters.sector, "Technology");
  assert.equal(AppState.pendingSavedFilters.anchorDate, "2026-12-20");
  populateTrackedFilterDropdowns();
  assert.equal(domById.get("filterTrackedSector").value, "Technology");
  assert.equal(domById.get("filterTrackedAnchorDate").value, "2026-12-20");

  // Clear filters, then re-apply saved preset from dropdown
  clearTrackedTableFilters();
  assert.equal(domById.get("dashFilterSearch").value, "");
  assert.equal(AppState.activeFilterPresetName, "");

  applyDashboardFilterPreset("High IC Tech");
  assert.equal(domById.get("dashFilterSearch").value, "NVDA");
  assert.equal(domById.get("filterTrackedMinIc").value, "0.08");
  assert.equal(AppState.activeFilterPresetName, "High IC Tech");

  // Delete saved preset
  await deleteDashboardFilterPreset("High IC Tech");
  assert.equal(AppState.dashboardFilterPresets.length, 0);
  assert.equal(AppState.activeFilterPresetName, "");
  assert.equal(domById.get("btnDeleteDashPreset").classList.contains("hidden"), true);
});

// ---------------------------------------------------------------------------
// H1: HTMLOptionsCollection (non-Array) chip labels render human-readable text
// ---------------------------------------------------------------------------
test("H1: active filter chips render human-readable labels from real HTMLOptionsCollection (non-Array)", () => {
  resetDom();
  seedDashboardData();

  const rangeEl = domById.get("filterTracked2dRange");
  const srcEl = domById.get("trackedFilterSelect");
  const univEl = domById.get("parquetUniverseSelect");

  // Confirm mock faithfully models HTMLOptionsCollection (Array.isArray === false)
  assert.equal(Array.isArray(rangeEl.options), false);
  assert.equal(Array.isArray(srcEl.options), false);
  assert.equal(Array.isArray(univEl.options), false);

  setTrackedViewMode("cone_sharpe", { skipApply: true });
  assert.equal(Array.isArray(rangeEl.options), false);
  rangeEl.value = "sharpe_gt_50";
  srcEl.value = "bullish";
  univEl.value = "nasdaq100";

  renderDashboardFilterSummary();
  const chipsHtml = domById.get("dashActiveFilterChips").innerHTML;

  assert.match(chipsHtml, /0\.50 \(High Quality Alpha\)/);
  assert.doesNotMatch(chipsHtml, /sharpe_gt_50/);
  assert.match(chipsHtml, /Source: Bullish Hits/);
  assert.match(chipsHtml, /Universe: NASDAQ 100/);
});

// ---------------------------------------------------------------------------
// H2: Parquet-only pending sector hydration refreshes ALL panels & prevents ghost resurrection
// ---------------------------------------------------------------------------
test("H2: searchParquetMemory hydrates Parquet-only pending sector and refreshes all panels, and clears stale ghost filters once settled", async () => {
  resetDom();
  seedDashboardData();
  AppState.dashboardFiltersHydrated = false;
  AppState.pendingSavedFilters = null;

  // Simulate boot restoring a Parquet-only sector ("Utilities") not in tracked_stocks
  fetchImpl = async (url) => {
    if (url === "/api/preferences/dashboard-filters") {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          settings: {
            active: { sector: "Utilities" },
            activePresetName: "",
            presets: [],
          },
        }),
      };
    }
    if (url.startsWith("/api/overview")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          ...AppState.overview,
          counts: {},
        }),
      };
    }
    if (url.startsWith("/api/parquet/search")) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          tickers: [
            {
              ticker: "NEE",
              name: "NextEra Energy",
              sector: "Utilities",
              universe: "sp500",
              total_predictions: 0,
            },
          ],
        }),
      };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  };

  await loadSavedDashboardFilters();
  assert.equal(AppState.pendingSavedFilters?.sector, "Utilities");

  // Overview runs first: tracked_stocks only has Technology & Energy -> sector stays pending
  await loadOverview();
  assert.equal(AppState.pendingSavedFilters?.sector, "Utilities");
  assert.equal(domById.get("filterTrackedSector").value, "all");

  // Parquet search resolves with Utilities -> hydrates dropdown AND refreshes chips & all panels
  await searchParquetMemory();
  assert.equal(domById.get("filterTrackedSector").value, "Utilities");
  assert.equal(AppState.pendingSavedFilters, null);
  assert.match(domById.get("dashActiveFilterChips").innerHTML, /Sector: Utilities/);
  assert.match(domById.get("parquetSearchTbody").innerHTML, /NEE/);
  // Tracked stocks (Tech/Energy) & Pred History & Screen Inspector are all re-filtered to Utilities (0 matches)
  assert.doesNotMatch(domById.get("trackedStocksTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("predHistoryTbody").innerHTML, /NVDA/);
  assert.doesNotMatch(domById.get("screenInspectorTbody").innerHTML, /NVDA/);

  // Now verify NO ghost-filter resurrection for a deleted/non-existent saved sector & modelRun
  resetDom();
  seedDashboardData();
  const seenParquetUrls = [];
  fetchImpl = async (url) => {
    if (url === "/api/preferences/dashboard-filters") {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          settings: {
            active: { sector: "DeletedSector", modelRun: "deleted_model", anchorDate: "1999-01-01" },
            activePresetName: "",
            presets: [],
          },
        }),
      };
    }
    if (url.startsWith("/api/overview")) {
      return { ok: true, status: 200, json: async () => ({ ok: true, ...AppState.overview, counts: {} }) };
    }
    if (url.startsWith("/api/parquet/search")) {
      seenParquetUrls.push(url);
      // DeletedSector returns empty, unfiltered fallback returns NVDA
      const isDeletedSector = url.includes("sector=DeletedSector");
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          tickers: isDeletedSector ? [] : AppState.parquetTickers,
        }),
      };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  };

  await loadSavedDashboardFilters();
  assert.equal(AppState.pendingSavedFilters?.sector, "DeletedSector");
  await loadOverview();
  await searchParquetMemory();

  // After both overview & parquet settle, stale pending filters are cleared permanently
  assert.equal(AppState.pendingSavedFilters, null);
  const snap = serializeDashboardFilters();
  assert.equal(snap.sector, "all");
  assert.equal(snap.modelRun, "all");
  assert.equal(snap.anchorDate, "all");
  // And Parquet memory re-queried without the dead sector so results are visible
  assert.ok(seenParquetUrls.some((u) => !u.includes("sector=DeletedSector")));

  // Also verify clearSingleDashboardFilter immediately deletes pending keys
  AppState.pendingSavedFilters = { sector: "GhostSec", modelRun: "ghost_m", anchorDate: "2020-01-01" };
  clearSingleDashboardFilter("sector");
  assert.equal(AppState.pendingSavedFilters?.sector, undefined);
  clearSingleDashboardFilter("model");
  assert.equal(AppState.pendingSavedFilters?.modelRun, undefined);
  clearSingleDashboardFilter("anchor_date");
  assert.equal(AppState.pendingSavedFilters, null);
});

// ---------------------------------------------------------------------------
// H3: Debounce cancellation, prefsReqSeq out-of-order guard, preset drift clear
// ---------------------------------------------------------------------------
test("H3: debounce timer is cancelled by preset actions, out-of-order prefs responses are ignored, and manual edits clear activeFilterPresetName", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  resetDom();
  seedDashboardData();
  AppState.dashboardFiltersHydrated = true;
  AppState.dashboardFilterPresets = [
    { name: "Alpha", filters: { search: "NVDA", sourceSignal: "bullish" } },
  ];
  AppState.activeFilterPresetName = "Alpha";

  const postCalls = [];
  let resolveSlowSave;
  const slowSavePromise = new Promise((r) => {
    resolveSlowSave = r;
  });
  let parquetFetchResolved;
  let parquetFetchPromise = new Promise((r) => {
    parquetFetchResolved = r;
  });

  fetchImpl = async (url, opts = {}) => {
    const method = (opts.method || "GET").toUpperCase();
    postCalls.push({ url, method, body: opts.body ? JSON.parse(opts.body) : null });
    if (url === "/api/preferences/dashboard-filters" && method === "POST") {
      return slowSavePromise;
    }
    if (url === "/api/preferences/dashboard-filters/presets" && method === "POST") {
      const body = JSON.parse(opts.body);
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          settings: {
            active: body.filters,
            activePresetName: body.name,
            presets: [{ name: body.name, filters: body.filters }],
          },
        }),
      };
    }
    if (url.startsWith("/api/preferences/dashboard-filters/presets/") && method === "DELETE") {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          settings: {
            active: {},
            activePresetName: "",
            presets: [],
          },
        }),
      };
    }
    if (url.startsWith("/api/parquet/search")) {
      parquetFetchResolved();
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, tickers: [] }) };
  };

  // 1. Manual edit clears activeFilterPresetName & updates preset dropdown
  domById.get("dashFilterSearch").value = "XOM";
  applyAllDashboardFilters();
  assert.equal(AppState.activeFilterPresetName, "");
  assert.equal(domById.get("dashFilterPresetSelect").value, "");

  // 2. Schedule debounced auto-save, then immediately save a preset -> debounce MUST be cancelled
  schedulePersistDashboardFilters();
  await saveDashboardFilterPreset("Beta");
  // Advance mocked timer past the 350ms debounce window to confirm the cancelled timer never fires
  t.mock.timers.tick(400);
  const autoSaveCalls = postCalls.filter(
    (c) => c.url === "/api/preferences/dashboard-filters" && c.method === "POST"
  );
  assert.equal(autoSaveCalls.length, 0, "Debounced auto-save must be cancelled by saveDashboardFilterPreset");
  assert.equal(AppState.activeFilterPresetName, "Beta");

  // 3. Out-of-order response guard (prefsReqSeq): slow saveDashboardFiltersNow resolves AFTER deleteDashboardFilterPreset
  const pSlowSave = saveDashboardFiltersNow({ showFeedback: false });
  await deleteDashboardFilterPreset("Beta");
  assert.equal(AppState.activeFilterPresetName, "");
  assert.equal(AppState.dashboardFilterPresets.length, 0);

  // Now resolve the stale slow save with old preset "Beta"
  resolveSlowSave({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      settings: {
        active: {},
        activePresetName: "Beta",
        presets: [{ name: "Beta", filters: {} }],
      },
    }),
  });
  await pSlowSave;

  // Stale response MUST NOT clobber newer deleted state!
  assert.equal(AppState.activeFilterPresetName, "");
  assert.equal(AppState.dashboardFilterPresets.length, 0);

  // 4. Clearing a single chip also clears activeFilterPresetName and settles triggered Parquet search
  AppState.dashboardFiltersHydrated = false;
  AppState.activeFilterPresetName = "Gamma";
  parquetFetchPromise = new Promise((r) => {
    parquetFetchResolved = r;
  });
  clearSingleDashboardFilter("search");
  assert.equal(AppState.activeFilterPresetName, "");
  await parquetFetchPromise;
  await Promise.resolve();
});

// ---------------------------------------------------------------------------
// H6: passesReliabilityFilter float64 boundaries & partial null metrics
// ---------------------------------------------------------------------------
test("H6: passesReliabilityFilter handles 57%/58% float64 boundaries and partial null IC with keepUnrated", () => {
  // Exact IEEE-754 boundary cases where x * 100 rounds down (0.57*100 = 56.99999999999999)
  assert.equal(
    passesReliabilityFilter({ ts_ic_spearman: 0.10, dir_hit_rate: 0.57 }, { minHitRatePct: 57 }),
    true
  );
  assert.equal(
    passesReliabilityFilter({ ts_ic_spearman: 0.10, dir_hit_rate: 0.58 }, { minHitRatePct: 58 }),
    true
  );
  assert.equal(
    passesReliabilityFilter({ ts_ic_spearman: 0.10, dir_hit_rate: 0.5699 }, { minHitRatePct: 57 }),
    false
  );

  // Partial null IC + low hit rate with keepUnrated: true MUST NOT bypass hit rate check
  assert.equal(
    passesReliabilityFilter(
      { ts_ic_spearman: null, dir_hit_rate: 0.10 },
      { minIc: 0.05, minHitRatePct: 55, keepUnrated: true }
    ),
    false
  );
  // Partial null IC + passing hit rate with keepUnrated: true passes
  assert.equal(
    passesReliabilityFilter(
      { ts_ic_spearman: null, dir_hit_rate: 0.60 },
      { minIc: 0.05, minHitRatePct: 55, keepUnrated: true }
    ),
    true
  );
  // Partial null IC + passing hit rate with keepUnrated: false fails
  assert.equal(
    passesReliabilityFilter(
      { ts_ic_spearman: null, dir_hit_rate: 0.60 },
      { minIc: 0.05, minHitRatePct: 55, keepUnrated: false }
    ),
    false
  );
});

// ---------------------------------------------------------------------------
// M4: Invalid option fallback & applyDashboardFilterPreset activeScreenTab sync
// ---------------------------------------------------------------------------
test("M4: applySavedDashboardFilterState validates universe/metricRange options and applyDashboardFilterPreset syncs activeScreenTab", () => {
  resetDom();
  seedDashboardData();

  // Mismatched mode/metricRange ("directional" with "sharpe_gt_50") + unknown universe must fall back to "all" (not "")
  applySavedDashboardFilterState({
    mode: "directional",
    metricRange: "sharpe_gt_50",
    universe: "nonexistent_universe",
    sourceSignal: "invalid_source",
  });
  assert.equal(domById.get("filterTracked2dRange").value, "all");
  assert.equal(domById.get("parquetUniverseSelect").value, "all");
  assert.equal(domById.get("trackedFilterSelect").value, "all");

  // applyDashboardFilterPreset syncs AppState.activeScreenTab when inspector is open
  AppState.dashboardFilterPresets = [
    { name: "BearishOnly", filters: { sourceSignal: "bearish" } },
    { name: "IndexesOnly", filters: { sourceSignal: "index" } },
  ];
  AppState.activeScreenTab = "bullish";
  applyDashboardFilterPreset("BearishOnly");
  assert.equal(AppState.activeScreenTab, "bearish");

  applyDashboardFilterPreset("IndexesOnly");
  assert.equal(AppState.activeScreenTab, "indexes");
});

// ---------------------------------------------------------------------------
// M5: Screen History hides under 'manual', Inspector enforces universe parity,
//     and searchParquetMemory sends sector, shortlist=1, and limit=1500
// ---------------------------------------------------------------------------
test("M5: Screen History hides under 'manual', Inspector enforces universe fallback, and searchParquetMemory passes sector/shortlist/limit", async () => {
  resetDom();
  seedDashboardData();
  populateTrackedFilterDropdowns();

  // 1. Screening History hides all runs when sourceSignal === "manual"
  domById.get("trackedFilterSelect").value = "manual";
  renderScreeningHistory();
  assert.doesNotMatch(domById.get("screeningHistoryList").innerHTML, /Screen #10/);
  assert.doesNotMatch(domById.get("screeningHistoryList").innerHTML, /Screen #11/);
  assert.equal(domById.get("screenHistoryCountBadge").textContent, "0/2");

  // 2. Screening Inspector removes missing-universe bypass (uses row.universe || run.universe || "")
  domById.get("trackedFilterSelect").value = "all";
  AppState.activeScreenTab = "bullish";
  AppState.activeScreenRun = {
    id: 20,
    universe: "sp500",
    created_at: "2026-12-20T10:00:00Z",
    results: {
      milestones: [1, 2],
      top_bullish: [
        // No row.universe and not in tracked_stocks -> inherits run.universe ("sp500")
        { ticker: "NO_UNIV_ROW", name: "No Univ Co", last_close: 50, day1_ret_50: 0.01, cum2d_ret_50: 0.02 },
      ],
    },
    ticker_reliability: {},
  };
  domById.get("parquetUniverseSelect").value = "nasdaq100";
  renderScreenRunInspector();
  assert.doesNotMatch(domById.get("screenInspectorTbody").innerHTML, /NO_UNIV_ROW/);

  domById.get("parquetUniverseSelect").value = "sp500";
  renderScreenRunInspector();
  assert.match(domById.get("screenInspectorTbody").innerHTML, /NO_UNIV_ROW/);

  // Also row with NO row.universe AND NO run.universe must NOT bypass a specific universe filter
  AppState.activeScreenRun.universe = "";
  domById.get("parquetUniverseSelect").value = "sp500";
  renderScreenRunInspector();
  assert.doesNotMatch(domById.get("screenInspectorTbody").innerHTML, /NO_UNIV_ROW/);

  // 3. searchParquetMemory sends sector, shortlist=1, and limit=1500 when reliability filters active
  const fetchedUrls = [];
  fetchImpl = async (url) => {
    fetchedUrls.push(url);
    return { ok: true, status: 200, json: async () => ({ ok: true, tickers: [] }) };
  };

  domById.get("parquetUniverseSelect").value = "all";
  domById.get("filterTrackedSector").value = "Technology";
  AppState.shortlistFilterActive = true;
  domById.get("filterTrackedMinIc").value = "0.05";
  await searchParquetMemory();
  assert.ok(fetchedUrls[0].includes("sector=Technology"), `Expected sector param in ${fetchedUrls[0]}`);
  assert.ok(fetchedUrls[0].includes("shortlist=1"), `Expected shortlist=1 param in ${fetchedUrls[0]}`);
  assert.ok(fetchedUrls[0].includes("limit=1500"), `Expected limit=1500 in ${fetchedUrls[0]}`);

  // Default limit remains 120 when reliability filters are empty
  domById.get("filterTrackedMinIc").value = "";
  domById.get("filterTrackedMinHitRate").value = "";
  AppState.shortlistFilterActive = false;
  domById.get("filterTrackedSector").value = "all";
  await searchParquetMemory();
  assert.ok(fetchedUrls[1].includes("limit=120"), `Expected limit=120 in ${fetchedUrls[1]}`);
  assert.ok(!fetchedUrls[1].includes("shortlist=1"));
  assert.ok(!fetchedUrls[1].includes("sector="));
});

// ---------------------------------------------------------------------------
// M7: Inspector preserves indexes/macro tabs under reliability filters &
//     submitScreenModal rejects out-of-range Hit Rate % instead of clamping
// ---------------------------------------------------------------------------
test("M7: Screening Inspector preserves indexes/macro tabs under reliability filters and submitScreenModal validates Hit Rate 0-100", async () => {
  resetDom();
  seedDashboardData();

  domById.get("filterTrackedMinIc").value = "0.10";
  domById.get("filterTrackedMinHitRate").value = "60";
  domById.get("filterTrackedKeepUnrated").checked = false;

  AppState.activeScreenRun = {
    id: 30,
    universe: "all",
    created_at: "2026-12-20T10:00:00Z",
    results: {
      milestones: [1, 2],
      indexes: [
        { ticker: "^GSPC", name: "S&P 500 Index", last_close: 5900, day1_ret_50: 0.005, cum2d_ret_50: 0.01 },
      ],
      macro_assets: [
        { ticker: "GC=F", name: "Gold Futures", last_close: 2650, day1_ret_50: 0.003, cum2d_ret_50: 0.008 },
      ],
      top_bullish: [
        { ticker: "UNRATED_EQ", name: "Unrated Equity", last_close: 50, day1_ret_50: 0.01, cum2d_ret_50: 0.02 },
      ],
    },
    ticker_reliability: {},
  };

  // Indexes tab is preserved despite unrated reliability + Min IC/HR active
  AppState.activeScreenTab = "indexes";
  renderScreenRunInspector();
  assert.match(domById.get("screenInspectorTbody").innerHTML, /\^GSPC/);

  // Macro tab is preserved despite unrated reliability + Min IC/HR active
  AppState.activeScreenTab = "macro";
  renderScreenRunInspector();
  assert.match(domById.get("screenInspectorTbody").innerHTML, /GC=F/);

  // Equity bullish tab still enforces reliability filter
  AppState.activeScreenTab = "bullish";
  renderScreenRunInspector();
  assert.doesNotMatch(domById.get("screenInspectorTbody").innerHTML, /UNRATED_EQ/);

  // submitScreenModal validation: reject Hit Rate > 100 and < 0 with error toast and NO fetch
  reg("btnSubmitScreenModal", "button");
  reg("screenModal", "div");
  reg("modalScreenUniverse", "select", "sp500", '<option value="sp500">S&P 500</option>');
  reg("modalScreenMinHitRate", "input", "150");
  reg("modalScreenMinIc", "input", "");
  reg("modalScreenKeepUnrated", "input", "");

  let fetchCalls = 0;
  fetchImpl = async () => {
    fetchCalls += 1;
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  };

  await submitScreenModal();
  assert.equal(fetchCalls, 0, "Hit rate 150% must be rejected before API call");
  assert.equal(domById.get("toastContainer").children.length, 1);
  assert.match(domById.get("toastContainer").children[0].textContent, /0 and 100/);

  domById.get("modalScreenMinHitRate").value = "-20";
  await submitScreenModal();
  assert.equal(fetchCalls, 0, "Hit rate -20% must be rejected before API call");
  assert.equal(domById.get("toastContainer").children.length, 2);
});

// ---------------------------------------------------------------------------
// High #1: Loading a preset with unloaded dynamic options resets stale <select> to "all"
// ---------------------------------------------------------------------------
test("High #1: applySavedDashboardFilterState resets stale dynamic selects to 'all' before queueing pending", async () => {
  resetDom();
  seedDashboardData();
  populateTrackedFilterDropdowns();

  // Seed loaded options and actively select them
  const modelSel = domById.get("trackedModelFilterSelect");
  modelSel.innerHTML = '<option value="all">All Models</option><option value="m_v2">Model v2</option>';
  modelSel.value = "m_v2";
  const sectorSel = domById.get("filterTrackedSector");
  sectorSel.value = "Technology";
  const dateSel = domById.get("filterTrackedAnchorDate");
  dateSel.value = "2026-12-20";

  // Apply a preset whose dynamic values are NOT currently in the dropdowns
  applySavedDashboardFilterState({
    modelRun: "m_v99_unloaded",
    sector: "Utilities",
    anchorDate: "2026-11-01",
  });

  // Stale selections MUST be reset to "all" and desired values queued in pendingSavedFilters
  assert.equal(modelSel.value, "all");
  assert.equal(sectorSel.value, "all");
  assert.equal(dateSel.value, "all");
  assert.deepEqual(AppState.pendingSavedFilters, {
    modelRun: "m_v99_unloaded",
    sector: "Utilities",
    anchorDate: "2026-11-01",
  });

  // serializeDashboardFilters should reflect the pending preset values, not the stale ones
  const serialized = serializeDashboardFilters();
  assert.equal(serialized.modelRun, "m_v99_unloaded");
  assert.equal(serialized.sector, "Utilities");
  assert.equal(serialized.anchorDate, "2026-11-01");

  // searchParquetMemory must query the pending sector ("Utilities"), NOT stale "Technology"
  const fetchedUrls = [];
  fetchImpl = async (url) => {
    fetchedUrls.push(url);
    return {
      ok: true,
      status: 200,
      json: async () => ({
        ok: true,
        tickers: [{ ticker: "NEE", name: "NextEra", sector: "Utilities", universe: "sp500", total_predictions: 0 }],
      }),
    };
  };
  await searchParquetMemory();
  assert.ok(fetchedUrls[0].includes("sector=Utilities"), `Expected sector=Utilities in ${fetchedUrls[0]}`);
  assert.equal(sectorSel.value, "Utilities");
});

// ---------------------------------------------------------------------------
// Medium #6: renderDashboardOverview preserves Parquet-only sectors while sector filter is active
// ---------------------------------------------------------------------------
test("Medium #6: renderDashboardOverview preserves Parquet-only sectors when a sector filter is active", () => {
  resetDom();
  seedDashboardData();

  // Initial population includes Parquet-only sector "Utilities"
  AppState.parquetTickers.push({
    ticker: "NEE",
    name: "NextEra Energy",
    sector: "Utilities",
    universe: "sp500",
    total_predictions: 0,
  });
  populateTrackedFilterDropdowns();
  const sectorSel = domById.get("filterTrackedSector");
  assert.ok(Array.from(sectorSel.options).some((o) => o.value === "Utilities"));

  // Simulate user filtering to Technology: Parquet tickers now only contain Technology rows
  sectorSel.value = "Technology";
  AppState.parquetTickers = [
    { ticker: "NVDA", name: "NVIDIA Corp", sector: "Technology", universe: "nasdaq100", total_predictions: 2 },
  ];

  // Re-rendering overview while sector filter is active MUST NOT drop Parquet-only "Utilities"
  renderDashboardOverview();
  const optsWhileFiltered = Array.from(sectorSel.options).map((o) => o.value);
  assert.ok(optsWhileFiltered.includes("Utilities"), "Parquet-only sector must be preserved while sector filter is active");
  assert.equal(sectorSel.value, "Technology");

  // When sector filter is cleared back to "all", obsolete sectors not in overview or parquet are pruned
  sectorSel.value = "all";
  renderDashboardOverview();
  const optsWhenUnfiltered = Array.from(sectorSel.options).map((o) => o.value);
  assert.ok(!optsWhenUnfiltered.includes("Utilities"));
});

// ---------------------------------------------------------------------------
// Low #13: Guarded price formatting renders "--" instead of "$NaN" or "$0.00" for missing/invalid prices
// ---------------------------------------------------------------------------
test("Low #13: dashboard tables render '--' for null/undefined/NaN prices and preserve '$0.00' for explicit 0", () => {
  resetDom();
  seedDashboardData();

  AppState.overview.tracked_stocks = [
    {
      ticker: "NULLPX",
      name: "Null Price Co",
      sector: "Technology",
      universe: "sp500",
      latest_run_id: "m_v2",
      latest_anchor_date: "2026-12-20",
      latest_anchor_close: null,
      manual_count: 1,
      screen_hit_count: 0,
      latest_summary: { cum2d_ret_50: 0.01 },
    },
    {
      ticker: "UNDEFPX",
      name: "Undef Price Co",
      sector: "Technology",
      universe: "sp500",
      latest_run_id: "m_v2",
      latest_anchor_date: "2026-12-20",
      latest_anchor_close: undefined,
      manual_count: 1,
      screen_hit_count: 0,
      latest_summary: { cum2d_ret_50: 0.01 },
    },
  ];
  AppState.overview.screening_history = [
    {
      id: 99,
      universe: "sp500",
      run_id: "m_v2",
      top_n: 10,
      min_price: null,
      total_screened: 50,
      duration_sec: 1.2,
      created_at: "2026-12-20T10:00:00Z",
    },
    {
      id: 100,
      universe: "sp500",
      run_id: "m_v2",
      top_n: 10,
      min_price: 0,
      total_screened: 50,
      duration_sec: 1.2,
      created_at: "2026-12-20T10:00:00Z",
    },
  ];
  AppState.overview.prediction_history = [
    {
      id: 501,
      ticker: "NULLPX",
      run_id: "m_v2",
      source: "manual",
      anchor_date: "2026-12-20",
      anchor_close: undefined,
      created_at: "2026-12-20T10:00:00Z",
      summary: { cum2d_ret_50: 0.01 },
    },
    {
      id: 502,
      ticker: "NANPX",
      run_id: "m_v2",
      source: "manual",
      anchor_date: "2026-12-20",
      anchor_close: "not_a_number",
      created_at: "2026-12-20T10:00:00Z",
      summary: { cum2d_ret_50: 0.01 },
    },
  ];

  renderTrackedStocksTable();
  const trackedHtml = domById.get("trackedStocksTbody").innerHTML;
  assert.doesNotMatch(trackedHtml, /\$NaN|\$0\.00/);
  assert.match(trackedHtml, /<td class="col-nowrap">--<\/td>/);

  renderScreeningHistory();
  const screenHtml = domById.get("screeningHistoryList").innerHTML;
  assert.doesNotMatch(screenHtml, /\$NaN/);
  assert.match(screenHtml, /Min --/);
  assert.match(screenHtml, /Min \$0\.00/);

  renderPredictionHistory();
  const predHtml = domById.get("predHistoryTbody").innerHTML;
  assert.doesNotMatch(predHtml, /\$NaN|\$0\.00/);
  assert.match(predHtml, /<td class="col-nowrap">--<\/td>/);
});
