import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");

// ---------------------------------------------------------------------------
// Minimal DOM & Canvas mock for XSS escaping and zero-double-escaping tests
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

function createCanvas2dContext() {
  return {
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    font: "",
    textAlign: "",
    setTransform() {},
    clearRect() {},
    fillRect() {},
    fillText() {},
    beginPath() {},
    moveTo() {},
    lineTo() {},
    closePath() {},
    stroke() {},
    fill() {},
    arc() {},
    save() {},
    restore() {},
    setLineDash() {},
    measureText(t) {
      return { width: String(t || "").length * 6 };
    },
    createLinearGradient() {
      return { addColorStop() {} };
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
    width: 600,
    height: 360,
    dataset: {},
    style: {},
    options: [],
    parentElement: null,
    _attrs: new Map(),
    _listeners: new Map(),
    children: [],
    get className() {
      return this._className;
    },
    set className(val) {
      this._className = String(val || "");
    },
    setAttribute(k, v) {
      this._attrs.set(k, String(v));
    },
    getAttribute(k) {
      return this._attrs.has(k) ? this._attrs.get(k) : null;
    },
    getBoundingClientRect() {
      return { left: 0, top: 0, width: 640, height: 360 };
    },
    getContext() {
      return createCanvas2dContext();
    },
    appendChild(child) {
      child.parentElement = this;
      this.children.push(child);
      return child;
    },
    remove() {},
    addEventListener(evt, fn) {
      if (!this._listeners.has(evt)) this._listeners.set(evt, []);
      this._listeners.get(evt).push(fn);
    },
    dispatchEvent(evt, payload) {
      for (const fn of this._listeners.get(evt) || []) {
        fn(payload);
      }
    },
    querySelector(sel) {
      if (sel === ".chart-hover-tooltip") {
        return this.children.find((c) => c.className.includes("chart-hover-tooltip")) || null;
      }
      return null;
    },
    querySelectorAll() {
      return [];
    },
    closest() {
      return null;
    },
  };
  el.classList = createClassList(el);
  return el;
}

const domById = new Map();

function registerEl(id, tag = "div") {
  const el = createElement(tag);
  el.id = id;
  domById.set(id, el);
  return el;
}

function registerCanvas(id) {
  const parent = createElement("div");
  const canvas = registerEl(id, "canvas");
  parent.appendChild(canvas);
  return { parent, canvas };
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
  devicePixelRatio: 1,
  addEventListener() {},
};

// Load static/charts.js IIFE so window.StockAppCharts is populated
const chartsSource = fs.readFileSync(path.join(REPO_ROOT, "static/charts.js"), "utf8");
new Function(chartsSource)();

const { AppState } = await import("../static/js/state.js");
const { escapeHtml, renderShortlistStar } = await import("../static/js/formatters.js");
const {
  renderModelRunsView,
  updateEnsembleBuilderUI,
  renderEnsemblePreviewResults,
  renderRunSubtabs,
} = await import("../static/js/views/model_runs.js");
const {
  renderScreenRunInspector,
  renderUniversePresetsAndCheckboxes,
} = await import("../static/js/views/screening_inspector.js");
const { renderTrackedStocksTable } = await import("../static/js/views/dashboard.js");

// ---------------------------------------------------------------------------
// Assertion helpers
// ---------------------------------------------------------------------------
const DOUBLE_ESCAPE_PATTERNS = [
  "&amp;amp;",
  "&amp;lt;",
  "&amp;gt;",
  "&amp;quot;",
  "&amp;#39;",
];

function assertNoDoubleEscaping(html, context) {
  for (const pat of DOUBLE_ESCAPE_PATTERNS) {
    assert.ok(
      !html.includes(pat),
      `${context}: detected double-escaping pattern "${pat}" in:\n${html}`
    );
  }
}

function assertNoRawXss(html, context) {
  const forbidden = [
    "<script",
    "<img ",
    "<img/",
    "<svg",
    "<b&c>",
    '" onclick=',
    '" onmouseover=',
    '" onerror=',
    '" onload=',
  ];
  const lower = html.toLowerCase();
  for (const token of forbidden) {
    assert.ok(
      !lower.includes(token),
      `${context}: detected unescaped XSS token "${token}" in:\n${html}`
    );
  }
}

test.beforeEach(() => {
  domById.clear();
  AppState.availableModels = [];
  AppState.activeModelRunId = "default";
  AppState.selectedLeaderboardRunId = null;
  AppState.selectedLeaderboardRunIds = new Set();
  AppState.activeLeaderboardMetric = "rolling_3m";
  AppState.activeScreenRun = null;
  AppState.activeScreenTab = "bullish";
  AppState.universesCatalog = null;
  AppState.overview = null;
  AppState.shortlist = [];
  AppState.shortlistTickers = new Set();
  AppState.shortlistFilterActive = false;
  AppState.activeHorizon = "2d";
  AppState.trackedViewMode = "directional";
});

// ---------------------------------------------------------------------------
// 1. static/charts.js hover tooltips (equity, market overlay, focused cone)
// ---------------------------------------------------------------------------
test("charts.js equity curve hover tooltip escapes series name, color, and date without double-escaping", () => {
  const { parent, canvas } = registerCanvas("ensembleEquityCanvas");
  const evilName = `AT&T <img src=x onerror=alert(1)> 'Q' "D"`;
  const evilDate = "<img/x&y>"; // <= 10 chars so formatTimelineLabel preserves it

  window.StockAppCharts.renderEquityCurveChart(
    canvas,
    {
      dates: [evilDate, "2025-05-02"],
      portfolio_nav: [1.0, 1.05],
    },
    { primaryLabel: evilName }
  );

  // Inject an adversarial color as well to verify style attribute escaping
  canvas._equityMeta.seriesList[0].color = `red" onmouseover="alert(1)`;

  canvas.dispatchEvent("mousemove", { clientX: canvas._equityMeta.pad.left + 1 });
  const tip = parent.querySelector(".chart-hover-tooltip");
  assert.ok(tip, "Tooltip element should be created");
  assertNoRawXss(tip.innerHTML, "charts.js equity tooltip");
  assertNoDoubleEscaping(tip.innerHTML, "charts.js equity tooltip");
  assert.ok(tip.innerHTML.includes(escapeHtml(evilName)), "Escaped series name should be present");
  assert.ok(tip.innerHTML.includes(escapeHtml(evilDate)), "Escaped date should be present");
});

test("charts.js market overlay & focused cone hover tooltips escape date, step, and unit without double-escaping", () => {
  const { parent: mParent, canvas: mCanvas } = registerCanvas("marketChartCanvas");
  const { parent: cParent, canvas: cCanvas } = registerCanvas("coneChartCanvas");
  const evilUnit = `<svg/onload=alert(1)>&"`;
  const evilKey = `<b&c>"'`;

  const bars = [
    { date: evilKey, open: 100, high: 105, low: 98, close: 102, volume: 1000 },
    { date: "2025-05-02", open: 102, high: 106, low: 101, close: 104, volume: 1200 },
  ];
  const pred = {
    id: 1,
    anchor_date: evilKey,
    anchor_close: 102,
    horizon_unit: evilUnit,
    cone: {
      horizon_unit: evilUnit,
      daily_cone: [
        {
          step: 0,
          date: evilKey,
          is_milestone: false,
          prices: { q10: 102, q25: 102, q50: 102, q75: 102, q90: 102 },
          returns: { q10: 0, q25: 0, q50: 0, q75: 0, q90: 0 },
          actual_close: 102,
        },
        {
          step: `1<img src=x onerror=alert(1)>`,
          date: "2025-05-02",
          is_milestone: true,
          prices: { q10: 99, q25: 101, q50: 104, q75: 106, q90: 109 },
          returns: { q10: -0.03, q25: -0.01, q50: 0.02, q75: 0.04, q90: 0.07 },
          actual_close: 104,
        },
      ],
    },
  };

  window.StockAppCharts.renderMarketOverlayChart(mCanvas, {
    bars,
    activePrediction: pred,
    allPredictions: [pred],
  });
  // Hover slot 1 (second bar with cone step & unit)
  const mMeta = mCanvas._chartMeta;
  mCanvas.dispatchEvent("mousemove", { clientX: mMeta.pad.left + mMeta.plotW * 0.75 });
  const mTip = mParent.querySelector(".chart-hover-tooltip");
  assert.ok(mTip, "Market overlay tooltip should exist");
  assertNoRawXss(mTip.innerHTML, "charts.js market overlay tooltip");
  assertNoDoubleEscaping(mTip.innerHTML, "charts.js market overlay tooltip");
  assert.ok(mTip.innerHTML.includes(escapeHtml(evilUnit)), "Escaped horizon_unit should appear");

  // Also hover slot 0 (evilKey)
  mCanvas.dispatchEvent("mousemove", { clientX: mMeta.pad.left + 2 });
  assertNoRawXss(mTip.innerHTML, "charts.js market overlay tooltip (evilKey)");
  assertNoDoubleEscaping(mTip.innerHTML, "charts.js market overlay tooltip (evilKey)");
  assert.ok(mTip.innerHTML.includes(escapeHtml(evilKey)), "Escaped date key should appear");

  // Focused cone chart hover
  window.StockAppCharts.renderFocusedConeChart(cCanvas, pred, "price");
  const cMeta = cCanvas._coneMeta;
  cCanvas.dispatchEvent("mousemove", { clientX: cMeta.pad.left + 2 });
  const cTip = cParent.querySelector(".chart-hover-tooltip");
  assert.ok(cTip, "Focused cone tooltip should exist");
  assertNoRawXss(cTip.innerHTML, "charts.js focused cone tooltip (slot 0)");
  assertNoDoubleEscaping(cTip.innerHTML, "charts.js focused cone tooltip (slot 0)");
  assert.ok(cTip.innerHTML.includes(escapeHtml(evilKey)), "Escaped cone slot key should appear");

  cCanvas.dispatchEvent("mousemove", { clientX: cMeta.pad.left + cMeta.plotW * 0.75 });
  assertNoRawXss(cTip.innerHTML, "charts.js focused cone tooltip (slot 1)");
  assertNoDoubleEscaping(cTip.innerHTML, "charts.js focused cone tooltip (slot 1)");
  assert.ok(cTip.innerHTML.includes(escapeHtml(evilUnit)), "Escaped cone unit should appear");
});

// ---------------------------------------------------------------------------
// 2. static/js/views/model_runs.js
// ---------------------------------------------------------------------------
test("model_runs.js leaderboard, ensemble builder, preview, and detail subtabs escape XSS with zero double-escaping", () => {
  const tbody = registerEl("modelRunsLeaderboardTbody", "tbody");
  registerEl("modelRunsLeaderboardTheadRow", "tr");
  const pills = registerEl("ensembleMembersPills", "div");
  const slidersWrap = registerEl("ensembleManualSlidersWrap", "div");
  const optMode = registerEl("ensembleOptMode", "select");
  optMode.value = "manual";
  const compWrap = registerEl("ensembleResultsWrap", "div");
  const compTbody = registerEl("ensembleComparisonTbody", "tbody");
  const benchTbody = registerEl("runBenchmarkTbody", "tbody");
  const btSummary = registerEl("runBacktestSummarySection", "div");
  const phCalib = registerEl("runPerHorizonCalibrationWrap", "div");
  const extrapWrap = registerEl("runExtrapolationCardWrap", "div");
  const hpGrid = registerEl("runHyperparamsGrid", "div");

  const evilRunId = `run&id"<img src=x onerror=alert(1)>'`;
  const evilTag = `Tag & <script>alert(1)</script> "Quoted"`;
  const evilRole = `Champ & <svg onload=alert(1)>`;
  const evilBadge = `Badge & "Test" <img/src=x>`;
  const evilRes = `1d" onclick="alert(1)`;
  const evilType = `patchtst&<script>x</script>`;

  const model = {
    run_id: evilRunId,
    run_tag: evilTag,
    champion_role: evilRole,
    badge_label: evilBadge,
    resolution: evilRes,
    model_type: evilType,
    milestones: [1, 2, 5],
    test_score: `0.12<img src=x onerror=1>`,
    test_ic: 0.08,
    rolling_3m_eval: {
      metrics: { ic: 0.09, actual_return: 0.05, alpha: 0.02, sharpe: 1.2, max_drawdown: 0.03 },
    },
  };
  AppState.availableModels = [model];
  AppState.selectedLeaderboardRunId = evilRunId;
  AppState.selectedLeaderboardRunIds = new Set([evilRunId]);

  // Rolling 3M mode
  AppState.activeLeaderboardMetric = "rolling_3m";
  // Prevent inspectModelRun from calling fetch during sync render test
  globalThis.fetch = async () => ({ ok: false, status: 500, json: async () => ({}) });
  renderModelRunsView();
  assertNoRawXss(tbody.innerHTML, "model_runs leaderboard (rolling_3m)");
  assertNoDoubleEscaping(tbody.innerHTML, "model_runs leaderboard (rolling_3m)");
  assert.ok(tbody.innerHTML.includes(escapeHtml(evilRunId)), "Escaped run_id should appear");
  assert.ok(tbody.innerHTML.includes(escapeHtml(evilTag)), "Escaped run_tag should appear");
  assert.ok(tbody.innerHTML.includes(escapeHtml(evilRole)), "Escaped champion_role should appear");

  // Checkpoint static mode
  AppState.activeLeaderboardMetric = "checkpoint";
  renderModelRunsView();
  assertNoRawXss(tbody.innerHTML, "model_runs leaderboard (checkpoint)");
  assertNoDoubleEscaping(tbody.innerHTML, "model_runs leaderboard (checkpoint)");
  assert.ok(tbody.innerHTML.includes(escapeHtml(evilType)), "Escaped model_type should appear");

  // Ensemble builder UI (pills + manual sliders)
  updateEnsembleBuilderUI();
  assertNoRawXss(pills.innerHTML, "model_runs ensemble pills");
  assertNoDoubleEscaping(pills.innerHTML, "model_runs ensemble pills");
  assertNoRawXss(slidersWrap.innerHTML, "model_runs manual sliders");
  assertNoDoubleEscaping(slidersWrap.innerHTML, "model_runs manual sliders");

  // Ensemble preview comparison table
  renderEnsemblePreviewResults({
    optimizer_mode: `ic_calib&<img src=x onerror=1>`,
    member_run_ids: [evilRunId],
    weights: { [evilRunId]: 1.0 },
    ensemble_metrics: { ic: 0.1, actual_return: 0.04, alpha: 0.01, sharpe: 1.1, max_drawdown: 0.02 },
    equal_metrics: { ic: 0.08, actual_return: 0.03, alpha: 0.005, sharpe: 0.9, max_drawdown: 0.03 },
    mode_comparison: {
      single_screen: { label: `Single & <img src=x>`, ranking_mode: `q50" onclick="1`, actual_return: 0.02, alpha: 0.01, sharpe: 0.8, max_drawdown: 0.02 },
      multi_pass: { label: `Multi & <svg onload=1>`, num_passes: 4, cohort_fraction: 0.5, actual_return: 0.04, alpha: 0.02, sharpe: 1.2, max_drawdown: 0.01 },
      delta_sharpe: 0.4,
    },
    constituents: [
      { run_id: evilRunId, resolution: evilRes, weight: 1.0, metrics: { ic: 0.09, actual_return: 0.04 } },
    ],
  });
  assert.ok(!compWrap.classList.contains("hidden"));
  assertNoRawXss(compTbody.innerHTML, "model_runs ensemble comparison table");
  assertNoDoubleEscaping(compTbody.innerHTML, "model_runs ensemble comparison table");

  // Detail subtabs (benchmark, backtest section, per-horizon calib, extrapolation, hyperparams)
  renderRunSubtabs({
    run_id: evilRunId,
    checkpoint_path: `/models/a&b/<img src=x onerror=1>/ckpt.pt`,
    evaluations_history: [
      {
        id: 7,
        screen_mode: "multi_pass",
        num_passes: 3,
        cohort_fraction: 0.5,
        ranking_mode: `cone&<script>alert(1)</script>`,
        window_start: `2025-01-01<img/x>`,
        window_end: `2025-03-01`,
        metrics: { sharpe: 1.25, alpha: 0.03, actual_return: 0.06 },
      },
    ],
    summary: {
      architecture: { model_type: evilType },
      training_hyperparameters: { checkpoint_metric: `ic&<svg onload=1>` },
      test_evaluation: {
        per_horizon: {
          [`1d&<img src=x>`]: {
            mae: 0.01,
            ic: 0.05,
            coverage_50: 0.5,
            width_50: 0.02,
            coverage_80: 0.8,
            width_80: 0.04,
            coverage_90: 0.9,
            width_90: 0.06,
            actual_return: 0.02,
          },
        },
      },
      extrapolation: {
        best_fit_model: `PowerLaw & <img src=x onerror=1>`,
        updated_at_epoch: `20<script>1</script>`,
        target_epoch: `100" onclick="1`,
        projected_target: 0.12345,
        models: {
          [`m1&<svg onload=1>`]: {
            name: `LogFit & <img src=x>`,
            formula: `a + b*log(x) <script>x</script>`,
            r2: 0.98,
            rmse: 0.001,
            pred_50: 0.14,
            pred_target: 0.12,
          },
        },
      },
    },
  });

  for (const [label, el] of [
    ["runBenchmarkTbody", benchTbody],
    ["runBacktestSummarySection", btSummary],
    ["runPerHorizonCalibrationWrap", phCalib],
    ["runExtrapolationCardWrap", extrapWrap],
    ["runHyperparamsGrid", hpGrid],
  ]) {
    assertNoRawXss(el.innerHTML, `model_runs ${label}`);
    assertNoDoubleEscaping(el.innerHTML, `model_runs ${label}`);
  }
});

// ---------------------------------------------------------------------------
// 3. static/js/views/screening_inspector.js
// ---------------------------------------------------------------------------
test("screening_inspector.js escapes ticker, name, horizon_unit, hits, and shortlist star without double-escaping", () => {
  registerEl("screenRunInspectorPanel", "div");
  const thead = registerEl("screenInspectorTheadRow", "tr");
  const tbody = registerEl("screenInspectorTbody", "tbody");
  const univBox = registerEl("modalScreenUniverseCheckboxes", "div");

  const evilTicker = `A&B"'<img src=x onerror=alert(1)>`;
  const evilName = `AT&T <script>alert(1)</script> 'Corp' "Inc"`;
  const evilUnit = `d&<svg onload=alert(1)>`;

  AppState.shortlistTickers = new Set([evilTicker.toUpperCase()]);
  AppState.activeScreenRun = {
    id: 42,
    universe: "sp500",
    horizon_unit: evilUnit,
    num_passes: 4,
    milestones: [1, 2],
    results: {
      milestones: [1, 2],
      horizon_unit: evilUnit,
      num_passes: 4,
      top_bullish: [
        {
          ticker: evilTicker,
          name: evilName,
          last_close: 123.45,
          day1_ret_50: 0.01,
          cum2d_ret_50: 0.025,
          price_10: 118.0,
          price_90: 130.0,
          conviction_score: 80,
          hits: `3<img src=x>`,
          appearances: `4&"5"`,
          win_probability: 0.65,
          cone_sharpe: 0.45,
          term_aligned: "bull_aligned",
        },
      ],
      top_volatility: [
        {
          ticker: evilTicker,
          name: evilName,
          last_close: 123.45,
          volatility_spread: 0.08,
          price_10: 115.0,
          price_50: 123.45,
          price_90: 132.0,
          cum2d_ret_10: -0.04,
          cum2d_ret_50: 0.0,
          cum2d_ret_90: 0.04,
          conviction_score: 70,
        },
      ],
    },
  };

  // Directional (bullish) tab
  AppState.activeScreenTab = "bullish";
  renderScreenRunInspector();
  assertNoRawXss(thead.innerHTML, "screening_inspector bullish thead");
  assertNoDoubleEscaping(thead.innerHTML, "screening_inspector bullish thead");
  assertNoRawXss(tbody.innerHTML, "screening_inspector bullish tbody");
  assertNoDoubleEscaping(tbody.innerHTML, "screening_inspector bullish tbody");
  assert.ok(
    tbody.innerHTML.includes(`data-ticker="${escapeHtml(evilTicker)}"`),
    "Shortlist star and row should have single-escaped data-ticker"
  );
  assert.ok(tbody.innerHTML.includes(escapeHtml(evilName)), "Escaped name should appear");

  // Volatility tab
  AppState.activeScreenTab = "volatility";
  renderScreenRunInspector();
  assertNoRawXss(thead.innerHTML, "screening_inspector volatility thead");
  assertNoDoubleEscaping(thead.innerHTML, "screening_inspector volatility thead");
  assertNoRawXss(tbody.innerHTML, "screening_inspector volatility tbody");
  assertNoDoubleEscaping(tbody.innerHTML, "screening_inspector volatility tbody");
  assert.ok(
    tbody.innerHTML.includes(`data-ticker="${escapeHtml(evilTicker)}"`),
    "Volatility tab shortlist star should have single-escaped data-ticker"
  );

  // Universe checkboxes
  AppState.universesCatalog = {
    universes: [
      { id: `u&"1"<img src=x>`, label: `S&P <script>500</script>`, count: 500 },
    ],
  };
  renderUniversePresetsAndCheckboxes();
  assertNoRawXss(univBox.innerHTML, "screening_inspector universe checkboxes");
  assertNoDoubleEscaping(univBox.innerHTML, "screening_inspector universe checkboxes");
});

// ---------------------------------------------------------------------------
// 4. static/js/views/dashboard.js (including renderShortlistStar)
// ---------------------------------------------------------------------------
test("dashboard.js renderTrackedStocksTable escapes fields and shortlist star with zero double-escaping", () => {
  const tbody = registerEl("trackedStocksTbody", "tbody");
  registerEl("trackedFilterCountBadge", "span");

  const evilTicker = `BRK&B"'<img src=x onerror=alert(1)>`;
  const evilName = `Berkshire & <script>alert(1)</script> 'H' "A"`;
  const evilSector = `Fin & <svg onload=1>`;
  const evilUniverse = `sp&500" onclick="1`;
  const evilRunId = `run&1<img/src=x>`;

  AppState.shortlistTickers = new Set([evilTicker.toUpperCase()]);
  AppState.overview = {
    tracked_stocks: [
      {
        ticker: evilTicker,
        name: evilName,
        sector: evilSector,
        universe: evilUniverse,
        latest_run_id: evilRunId,
        latest_prediction_id: 99,
        latest_anchor_date: "2025-05-15",
        latest_anchor_close: 412.5,
        manual_count: 1,
        screen_hit_count: 2,
        screen_categories: [`custom&<img src=x>`],
        latest_summary: {
          cum2d_ret_10: -0.02,
          cum2d_ret_50: 0.03,
          cum2d_ret_90: 0.08,
          price_2d_10: 404.0,
          price_2d_50: 425.0,
          price_2d_90: 446.0,
        },
      },
    ],
  };

  renderTrackedStocksTable();
  assertNoRawXss(tbody.innerHTML, "dashboard tracked stocks table");
  assertNoDoubleEscaping(tbody.innerHTML, "dashboard tracked stocks table");

  const expectedStar = renderShortlistStar(evilTicker, true);
  assertNoRawXss(expectedStar, "renderShortlistStar");
  assertNoDoubleEscaping(expectedStar, "renderShortlistStar");
  assert.ok(
    tbody.innerHTML.includes(expectedStar),
    "dashboard row should embed single-escaped shortlist star button"
  );
  assert.ok(tbody.innerHTML.includes(escapeHtml(evilName)), "Escaped name should appear");
  assert.ok(tbody.innerHTML.includes(escapeHtml(evilSector)), "Escaped sector should appear");
});
