import test from "node:test";
import assert from "node:assert/strict";

// Minimal DOM mock for dashboard.js L15 tests
function createClassList(el) {
  const set = new Set();
  return {
    add(...cls) {
      cls.forEach((c) => set.add(c));
      el._className = Array.from(set).join(" ");
    },
    remove(...cls) {
      cls.forEach((c) => set.delete(c));
      el._className = Array.from(set).join(" ");
    },
    toggle(c, force) {
      if (force === undefined) {
        if (set.has(c)) set.delete(c);
        else set.add(c);
      } else if (force) {
        set.add(c);
      } else {
        set.delete(c);
      }
      el._className = Array.from(set).join(" ");
      return set.has(c);
    },
    contains(c) {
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
    placeholder: "",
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
  registerEl("btnModeDirectional", "button");
  registerEl("btnModeVolatility", "button");
  registerEl("btnModeConeSharpe", "button");
  registerEl("btnModeWinProb", "button");
  registerEl("thTrackedMetricTitle");
  registerEl("thTrackedRangeTitle");
  registerEl("trackedStocksTbody", "tbody");
  registerEl("trackedFilterCountBadge");
  registerEl("sortIndicator2d");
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

const { AppState } = await import("../static/js/state.js");
const { setTrackedViewMode, renderTrackedStocksTable } = await import("../static/js/views/dashboard.js");

function makeStock(ticker, ret10, ret50, ret90) {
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
      cum2d_ret_10: ret10,
      cum2d_ret_50: ret50,
      cum2d_ret_90: ret90,
    },
  };
}

test("L15: cone_sharpe mode omits 0.5_1.0 option and ignores 0.5_1.0 range value", () => {
  resetDom();
  AppState.activeHorizon = "2d";
  AppState.shortlistFilterActive = false;
  AppState.shortlistTickers = new Set();
  AppState.overview = {
    tracked_stocks: [
      makeStock("LOW_SHARPE", -0.05, 0.005, 0.05), // sharpe = 0.005/0.10 = 0.05
      makeStock("HIGH_SHARPE", 0.0, 0.03, 0.05),   // sharpe = 0.03/0.05 = 0.60
    ],
  };

  setTrackedViewMode("cone_sharpe");
  const rangeSelect = domById.get("filterTracked2dRange");
  assert.doesNotMatch(rangeSelect.innerHTML, /value="0\.5_1\.0"/);
  assert.match(rangeSelect.innerHTML, /value="sharpe_gt_50"/);
  assert.match(rangeSelect.innerHTML, /value="sharpe_neg"/);
  assert.match(rangeSelect.innerHTML, /value="custom"/);

  // If range2d is somehow set to "0.5_1.0", no bounds are applied (both stocks remain)
  rangeSelect.value = "0.5_1.0";
  renderTrackedStocksTable();
  assert.deepEqual(AppState.activeNavigationList, ["LOW_SHARPE", "HIGH_SHARPE"]);

  // Valid sharpe filter still works
  rangeSelect.value = "sharpe_gt_50";
  renderTrackedStocksTable();
  assert.deepEqual(AppState.activeNavigationList, ["HIGH_SHARPE"]);
});

test("L15: win_prob mode omits 0.5_1.0 option and ignores 0.5_1.0 range value", () => {
  resetDom();
  AppState.activeHorizon = "2d";
  AppState.shortlistFilterActive = false;
  AppState.shortlistTickers = new Set();
  AppState.overview = {
    tracked_stocks: [
      makeStock("BEAR", -0.06, -0.02, 0.01),
      makeStock("BULL", 0.01, 0.03, 0.06),
    ],
  };

  setTrackedViewMode("win_prob");
  const rangeSelect = domById.get("filterTracked2dRange");
  assert.doesNotMatch(rangeSelect.innerHTML, /value="0\.5_1\.0"/);
  assert.match(rangeSelect.innerHTML, /value="prob_gt_70"/);
  assert.match(rangeSelect.innerHTML, /value="prob_50_60"/);
  assert.match(rangeSelect.innerHTML, /value="prob_lt_50"/);
  assert.match(rangeSelect.innerHTML, /value="custom"/);

  // "0.5_1.0" is no longer a handled branch in win_prob
  rangeSelect.value = "0.5_1.0";
  renderTrackedStocksTable();
  assert.deepEqual(AppState.activeNavigationList, ["BEAR", "BULL"]);

  // Valid win_prob filter still works
  rangeSelect.value = "prob_lt_50";
  renderTrackedStocksTable();
  assert.deepEqual(AppState.activeNavigationList, ["BEAR"]);
});

test("L15: directional mode keeps 0.5_1.0 option and filtering intact, and preserves H3 shortlist star single-escape", () => {
  resetDom();
  AppState.activeHorizon = "2d";
  AppState.shortlistFilterActive = false;
  AppState.shortlistTickers = new Set();
  AppState.overview = {
    tracked_stocks: [
      makeStock("IN_RANGE", -0.01, 0.0075, 0.02),  // 0.75% median
      makeStock("OUT_RANGE", -0.01, 0.025, 0.05),  // 2.50% median
      makeStock("BRK&B", -0.01, 0.008, 0.02),      // 0.80% median + HTML char
    ],
  };

  setTrackedViewMode("directional");
  const rangeSelect = domById.get("filterTracked2dRange");
  assert.match(rangeSelect.innerHTML, /value="0\.5_1\.0"/);

  rangeSelect.value = "0.5_1.0";
  renderTrackedStocksTable();
  assert.deepEqual(AppState.activeNavigationList, ["IN_RANGE", "BRK&B"]);

  // Verify H3 single-escape in renderShortlistStar (no &amp;amp;)
  const tbodyHtml = domById.get("trackedStocksTbody").innerHTML;
  assert.match(tbodyHtml, /data-action="toggle-shortlist" data-ticker="BRK&amp;B"/);
  assert.doesNotMatch(tbodyHtml, /&amp;amp;/);
});
