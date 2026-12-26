import test from "node:test";
import assert from "node:assert/strict";

// ---------------------------------------------------------------------------
// Minimal DOM stub for L16 model_runs.js unit tests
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
    checked: false,
    disabled: false,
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
      return child;
    },
    remove() {},
    querySelectorAll() {
      return [];
    },
    querySelector() {
      return null;
    },
    addEventListener() {},
  };
  el.classList = createClassList(el);
  return el;
}

const domById = new Map();
let sliderElements = [];
let leaderboardRows = [];
let metricButtons = [];

function registerEl(id, tag = "div") {
  const el = createElement(tag);
  el.id = id;
  domById.set(id, el);
  return el;
}

globalThis.document = {
  createElement,
  body: createElement("body"),
  getElementById(id) {
    return domById.get(id) || null;
  },
  querySelector(sel) {
    if (String(sel).includes("manual-weight-slider")) {
      throw new Error(`DOMException: unescaped querySelector called with ${sel}`);
    }
    return null;
  },
  querySelectorAll(sel) {
    if (sel === ".manual-weight-slider") return sliderElements;
    if (sel === ".runs-leaderboard-table tbody tr") return leaderboardRows;
    if (sel === "#toggleLeaderboardMetric button") return metricButtons;
    return [];
  },
  addEventListener() {},
};

globalThis.window = {
  devicePixelRatio: 1,
  addEventListener() {},
};

const { AppState } = await import("../static/js/state.js");
const {
  setLeaderboardMetric,
  optimizeAndPreviewEnsemble,
  renderEnsemblePreviewResults,
  retestModels,
  renderModelRunsView,
  inspectModelRun,
  renderRunSubtabs,
} = await import("../static/js/views/model_runs.js");

test.beforeEach(() => {
  domById.clear();
  sliderElements = [];
  leaderboardRows = [];
  metricButtons = [];
  globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ ok: true }) });

  AppState.view = "model_runs";
  AppState.availableModels = [];
  AppState.activeModelRunId = "default";
  AppState.selectedLeaderboardRunId = null;
  AppState.selectedLeaderboardRunIds = new Set();
  AppState.selectedModelDetail = null;
  AppState.activeLeaderboardMetric = "rolling_3m";
  AppState.detailEvalIndex = 0;
  AppState.detailTopK = "top5";
  AppState.detailChartHorizon = null;
});

// ===========================================================================
// L16.1: Avoid redundant detail fetch on leaderboard metric switch
// ===========================================================================
test("L16.1: setLeaderboardMetric skips redundant /api/models/:id fetch and preserves detail state", async () => {
  registerEl("modelRunsLeaderboardTbody", "tbody");
  registerEl("modelRunsLeaderboardTheadRow", "tr");

  const btnRolling = createElement("button");
  btnRolling.dataset = { metric: "rolling_3m" };
  const btnCheckpoint = createElement("button");
  btnCheckpoint.dataset = { metric: "checkpoint" };
  metricButtons = [btnRolling, btnCheckpoint];

  AppState.availableModels = [{ run_id: "run_a" }];
  AppState.activeModelRunId = "run_a";

  let detailFetchCount = 0;
  globalThis.fetch = async (url) => {
    if (url === "/api/models/run_a") {
      detailFetchCount += 1;
      return { ok: true, status: 200, json: async () => ({ ok: true, run_id: "run_a", exists: true, summary: {} }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  };

  await inspectModelRun("run_a", false);
  assert.equal(detailFetchCount, 1);
  assert.equal(AppState.selectedModelDetail?.run_id, "run_a");

  AppState.detailEvalIndex = 1;
  AppState.detailChartHorizon = "5d";

  setLeaderboardMetric("checkpoint");
  setLeaderboardMetric("rolling_3m");

  assert.equal(detailFetchCount, 1, "Metric switch must not re-fetch already-loaded model detail");
  assert.equal(AppState.detailEvalIndex, 1, "detailEvalIndex must be preserved across metric switches");
  assert.equal(AppState.detailChartHorizon, "5d", "detailChartHorizon must be preserved across metric switches");
  assert.equal(btnRolling.classList.contains("active"), true);
  assert.equal(btnCheckpoint.classList.contains("active"), false);
});

test("L16.1: retestModels force-fetches updated model detail even when run_id is already loaded", async () => {
  AppState.availableModels = [{ run_id: "run_a" }];
  AppState.selectedLeaderboardRunId = "run_a";
  AppState.selectedModelDetail = { run_id: "run_a", exists: true, summary: {} };

  let detailFetchCount = 0;
  globalThis.fetch = async (url) => {
    if (url === "/api/models/run_a") {
      detailFetchCount += 1;
      return { ok: true, status: 200, json: async () => ({ ok: true, run_id: "run_a", exists: true, summary: {} }) };
    }
    if (url === "/api/models") {
      return { ok: true, status: 200, json: async () => ({ ok: true, models: [{ run_id: "run_a" }], active_run_id: "run_a" }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, status: "completed", tracked_stocks: [] }) };
  };

  await retestModels(["run_a"]);
  assert.equal(detailFetchCount, 1, "retestModels must force-fetch updated detail for targetInspect");
});

// ===========================================================================
// L16.2: Eliminate unescaped querySelector interpolation in optimizeAndPreviewEnsemble
// ===========================================================================
test("L16.2: optimizeAndPreviewEnsemble in manual mode handles special characters in run_id without querySelector", async () => {
  const trickyA = 'run"a]';
  const trickyB = "run\\b[1]";
  AppState.availableModels = [{ run_id: trickyA }, { run_id: trickyB }];
  AppState.selectedLeaderboardRunIds = new Set([trickyA, trickyB]);

  const optModeEl = registerEl("ensembleOptMode", "select");
  optModeEl.value = "manual";

  const sliderA = createElement("input");
  sliderA.className = "manual-weight-slider";
  sliderA.dataset = { runId: trickyA };
  sliderA.value = "70";

  const sliderB = createElement("input");
  sliderB.className = "manual-weight-slider";
  sliderB.dataset = { runId: trickyB };
  sliderB.value = "30";

  sliderElements = [sliderA, sliderB];

  let sentPayload = null;
  globalThis.fetch = async (url, opts = {}) => {
    if (url === "/api/ensembles/preview") {
      sentPayload = JSON.parse(opts.body);
      return { ok: true, status: 200, json: async () => ({ ok: true, status: "completed", result: {} }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  };

  await optimizeAndPreviewEnsemble();

  assert.ok(sentPayload, "Expected POST /api/ensembles/preview");
  assert.deepEqual(sentPayload.member_run_ids, [trickyA, trickyB]);
  assert.deepEqual(sentPayload.manual_weights, [70, 30]);
});

// ===========================================================================
// L16.3: Exact row-selection matching in inspectModelRun
// ===========================================================================
test("L16.3: inspectModelRun highlights only the exact dataset.runId match, not substring matches", async () => {
  const rowExact = createElement("tr");
  rowExact.dataset = { runId: "v2" };
  rowExact.textContent = "v2";

  const rowSubstring = createElement("tr");
  rowSubstring.dataset = { runId: "v2_m1235" };
  rowSubstring.textContent = "v2_m1235";

  leaderboardRows = [rowExact, rowSubstring];
  AppState.selectedModelDetail = { run_id: "v2" };

  await inspectModelRun("v2", true);

  assert.equal(rowExact.classList.contains("selected-run-row"), true);
  assert.equal(rowSubstring.classList.contains("selected-run-row"), false);
});

// ===========================================================================
// L16.4: Do not mislabel raw excess return as CAPM Alpha
// ===========================================================================
test("L16.4: leaderboard rolling_3m CAPM Alpha cell renders -- when alpha is null even if excess_return is set", () => {
  const tbody = registerEl("modelRunsLeaderboardTbody", "tbody");
  registerEl("modelRunsLeaderboardTheadRow", "tr");

  AppState.activeLeaderboardMetric = "rolling_3m";
  AppState.availableModels = [
    {
      run_id: "run_excess_only",
      rolling_3m_eval: {
        metrics: {
          actual_return: 0.08,
          excess_return: 0.05,
          top_k_excess: 0.05,
          alpha: null,
        },
      },
    },
  ];
  AppState.selectedModelDetail = { run_id: "run_excess_only" };

  renderModelRunsView();

  assert.ok(tbody.innerHTML.includes("+8.00%"), "Portfolio return should still render");
  assert.ok(!tbody.innerHTML.includes("+5.00%"), `CAPM Alpha cell must not fall back to excess_return (+5.00%), got:\n${tbody.innerHTML}`);
  assert.ok(tbody.innerHTML.includes('<span class="text-muted">--</span>'), "CAPM Alpha cell should render -- when alpha is null");
});

test("L16.4: checkpoint mode backtest preview labels excess_return as Excess:, not Alpha:", () => {
  const tbody = registerEl("modelRunsLeaderboardTbody", "tbody");
  registerEl("modelRunsLeaderboardTheadRow", "tr");

  AppState.activeLeaderboardMetric = "checkpoint";
  AppState.availableModels = [
    {
      run_id: "run_ckpt",
      backtest: {
        horizons: {
          "2d": { actual_return: 0.08, excess_return: 0.05 },
        },
      },
    },
  ];
  AppState.selectedModelDetail = { run_id: "run_ckpt" };

  renderModelRunsView();

  assert.ok(tbody.innerHTML.includes("Excess: +5.0%"), `Expected 'Excess: +5.0%', got:\n${tbody.innerHTML}`);
  assert.ok(!tbody.innerHTML.includes("Alpha: +5.0%"), "Must not label excess_return as Alpha:");
});

test("L16.4: renderEnsemblePreviewResults does not fall back to excess_return for CAPM Alpha", () => {
  registerEl("ensembleResultsWrap", "div");
  const tbody = registerEl("ensembleComparisonTbody", "tbody");

  renderEnsemblePreviewResults({
    optimizer_mode: "manual",
    ensemble_metrics: { actual_return: 0.09, top_k_excess: 0.05, excess_return: 0.05, alpha: null },
    equal_metrics: { actual_return: 0.07, top_k_excess: 0.04, excess_return: 0.04, alpha: null },
    oos_metrics: { ic: 0.05, actual_return: 0.06, top_k_excess: 0.03, excess_return: 0.03, alpha: null },
    constituents: [
      { run_id: "m1", weight: 1.0, metrics: { actual_return: 0.08, excess_return_primary: 0.02, alpha: null } },
    ],
  });

  assert.ok(!tbody.innerHTML.includes("+5.0%"), "Ensemble alpha must not fall back to excess");
  assert.ok(!tbody.innerHTML.includes("+4.0%"), "Equal-weight alpha must not fall back to excess");
  assert.ok(!tbody.innerHTML.includes("+3.0%"), "OOS alpha must not fall back to excess");
  assert.ok(!tbody.innerHTML.includes("+2.0%"), "Constituent alpha must not fall back to excess");
});

test("L16.4: buildBacktestSectionHtml does not fall back to excess_return for CAPM Alpha", () => {
  const btSummary = registerEl("runBacktestSummarySection", "div");

  renderRunSubtabs({
    run_id: "run_bt_alpha",
    evaluations_history: [
      {
        id: 1,
        screen_mode: "single",
        metrics: {
          actual_return: 0.08,
          alpha: null,
          horizons: {
            "2d": { actual_return: 0.08, excess_return: 0.05, alpha: null },
          },
        },
      },
    ],
    summary: {
      test_evaluation: {
        per_horizon: {
          "2d": { actual_return: 0.08, backtest_excess_return: 0.05 },
        },
      },
    },
  });

  assert.ok(!btSummary.innerHTML.includes("+5.0%"), `Backtest horizon table CAPM Alpha must not fall back to excess_return (+5.0%), got:\n${btSummary.innerHTML}`);
});
