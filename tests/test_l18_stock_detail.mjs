import test from "node:test";
import assert from "node:assert/strict";

// ---------------------------------------------------------------------------
// Minimal DOM & Fetch stub for testing L18 ($NaN guards & topbar .active)
// ---------------------------------------------------------------------------
const domState = {
  elements: new Map(),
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
    dataset: {},
    style: {},
    get className() {
      return this._className;
    },
    set className(val) {
      this._className = String(val || "");
    },
    appendChild(child) {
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
  ];
  for (const id of ids) {
    domState.elements.set(id, createElement("div", id));
  }
  domState.elements.get("stockDetailView").classList.add("hidden");
  domState.elements.get("btnNavDashboard").classList.add("active");
  domState.elements.get("btnNavModelRuns").classList.add("active");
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
    return { ok: true };
  },
});
globalThis.fetch = (...args) => fetchImpl(...args);

const { AppState } = await import("../static/js/state.js");
const {
  openStockDetail,
  renderStockDetailView,
  renderStockPredictionsSideMenu,
  renderStockChartsAndMilestones,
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

test("L18: guards undefined, null, and non-numeric price/spread values against $NaN", () => {
  resetDom();
  resetAppState();

  AppState.currentStock = {
    ticker: "AAPL",
    interval: "1d",
    latest_bar: { close: "not-a-number", date: "2026-02-10" },
    bars: [{}],
    predictions: [
      {
        id: 101,
        anchor_date: "2026-02-10",
        anchor_close: undefined,
        created_at: "2026-02-10",
        cone: {
          milestones: [
            {
              step: 1,
              target_date: "2026-02-11",
              prices: {
                q50: undefined,
                q25: null,
                q75: "bad",
                q10: NaN,
                q90: Infinity,
                q05: "",
                q95: undefined,
              },
              returns: {
                q50: undefined,
                q25: null,
                q75: "bad",
                q10: NaN,
                q90: undefined,
              },
              spread_50: "bad",
              spread_80: NaN,
              is_realized: true,
              actual_close: undefined,
              actual_return: undefined,
            },
          ],
        },
      },
    ],
  };
  AppState.selectedPredictionId = 101;

  renderStockDetailView();
  renderStockPredictionsSideMenu();
  renderStockChartsAndMilestones();

  const pxText = domState.elements.get("detailLatestPrice").textContent;
  const menuHtml = domState.elements.get("stockPredictionsMenu").innerHTML;
  const mSubText = domState.elements.get("marketChartSubtitle").textContent;
  const cSubText = domState.elements.get("coneChartSubtitle").textContent;
  const tbodyHtml = domState.elements.get("milestoneEvalTbody").innerHTML;

  assert.equal(pxText, "—");
  assert.ok(!menuHtml.includes("NaN"), `menuHtml contained NaN: ${menuHtml}`);
  assert.ok(menuHtml.includes("Anchor Px: --"));
  assert.ok(!mSubText.includes("NaN"), `mSubText contained NaN: ${mSubText}`);
  assert.ok(mSubText.includes("@ --"));
  assert.ok(!cSubText.includes("NaN"), `cSubText contained NaN: ${cSubText}`);
  assert.ok(cSubText.includes("(--)"));
  assert.ok(!tbodyHtml.includes("NaN"), `tbodyHtml contained NaN: ${tbodyHtml}`);
  assert.ok(!tbodyHtml.includes("$0.00"), `tbodyHtml coerced null/empty to $0.00: ${tbodyHtml}`);
  assert.ok(tbodyHtml.includes("Unrealized"));
});

test("L18: renders valid numeric prices and spreads accurately", () => {
  resetDom();
  resetAppState();

  AppState.currentStock = {
    ticker: "MSFT",
    interval: "1d",
    latest_bar: { close: 200.5, date: "2026-02-10" },
    bars: [{}],
    predictions: [
      {
        id: 202,
        anchor_date: "2026-02-10",
        anchor_close: 200.0,
        created_at: "2026-02-10",
        cone: {
          milestones: [
            {
              step: 2,
              target_date: "2026-02-12",
              prices: {
                q50: 205.0,
                q25: 198.0,
                q75: 212.0,
                q10: 190.0,
                q90: 220.0,
                q05: 185.0,
                q95: 225.0,
              },
              returns: {
                q50: 0.025,
                q25: -0.01,
                q75: 0.06,
                q10: -0.05,
                q90: 0.095,
              },
              is_realized: true,
              actual_close: 207.25,
              actual_return: 0.035,
            },
          ],
        },
      },
    ],
  };
  AppState.selectedPredictionId = 202;

  renderStockDetailView();

  assert.equal(domState.elements.get("detailLatestPrice").textContent, "$200.50");
  assert.ok(domState.elements.get("stockPredictionsMenu").innerHTML.includes("Anchor Px: $200.00"));
  assert.ok(domState.elements.get("marketChartSubtitle").textContent.includes("@ $200.00"));
  assert.ok(domState.elements.get("coneChartSubtitle").textContent.includes("($200.00)"));
  const tbodyHtml = domState.elements.get("milestoneEvalTbody").innerHTML;
  assert.ok(tbodyHtml.includes("$205.00"));
  assert.ok(tbodyHtml.includes("$198.00 – $212.00"));
  assert.ok(tbodyHtml.includes("$190.00 – $220.00"));
  assert.ok(tbodyHtml.includes("$185.00 – $225.00"));
  assert.ok(tbodyHtml.includes("<strong>$207.25</strong>"));
  assert.ok(tbodyHtml.includes("% spd"));
});

test("L18: openStockDetail clears topbar nav .active from Dashboard and Model Runs", async () => {
  resetDom();
  resetAppState();

  fetchImpl = async () => ({
    ok: true,
    status: 200,
    async json() {
      return {
        ok: true,
        stock: { ticker: "AAPL", interval: "1d", bars: [], predictions: [] },
      };
    },
  });

  const ok = await openStockDetail("AAPL");
  assert.equal(ok, true);
  assert.equal(domState.elements.get("btnNavDashboard").classList.contains("active"), false);
  assert.equal(domState.elements.get("btnNavModelRuns").classList.contains("active"), false);
});
