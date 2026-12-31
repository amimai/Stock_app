import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

// Minimal DOM harness for testing ES module views cleanly in Node
function makeEl(id = "") {
  const classes = new Set();
  const listeners = {};
  const attrs = new Map();
  return {
    id,
    innerHTML: "",
    textContent: "",
    value: "",
    dataset: {},
    style: {},
    classList: {
      add: (...c) => c.forEach((x) => classes.add(x)),
      remove: (...c) => c.forEach((x) => classes.delete(x)),
      toggle: (c, force) => {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c);
          else classes.add(c);
        } else if (force) classes.add(c);
        else classes.delete(c);
      },
      contains: (c) => classes.has(c),
    },
    setAttribute: (k, v) => attrs.set(k, String(v)),
    getAttribute: (k) => (attrs.has(k) ? attrs.get(k) : null),
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener: (ev, fn) => {
      listeners[ev] = fn;
    },
    dispatchEvent: (ev, payload) => {
      if (listeners[ev]) listeners[ev](payload);
    },
  };
}

const domRegistry = new Map();
globalThis.document = {
  getElementById: (id) => domRegistry.get(id) || null,
  querySelectorAll: () => [],
  createElement: () => makeEl(),
};
globalThis.window = { StockAppCharts: {} };

const {
  renderTickerReliabilityBadge,
  renderAccuracyTierBadge,
  RELIABILITY_OVERFIT_CAVEAT,
} = await import("../static/js/formatters.js");
const {
  buildModelTickerDiagnosticsHtml,
  buildModelComparisonHtml,
  renderEnsembleTickerDiagnosticsHtml,
  resetTickerDiagnosticsState,
  getTickerDiagnosticsState,
} = await import("../static/js/views/ticker_diagnostics.js");
const { renderDetailReliabilityBadge } = await import("../static/js/views/stock_detail.js");
const { renderScreenRunInspector } = await import("../static/js/views/screening_inspector.js");
const { AppState } = await import("../static/js/state.js");

test("renderTickerReliabilityBadge renders tier, IC/HR, and explicit overfitting caveat", () => {
  const html = renderTickerReliabilityBadge({
    available: true,
    windows_count: 3,
    latest: {
      horizon: "2d",
      window_start: "2026-09-01",
      window_end: "2026-12-01",
      n_obs: 63,
      n_eff: 31.5,
      ts_ic_spearman: 0.245,
      ic_shrunk: 0.165,
      dir_hit_rate: 0.635,
      balanced_hit_rate: 0.61,
      cov_80: 0.81,
      topk_picks: 4,
      accuracy_tier: "strong",
    },
  });
  assert.match(html, /tier-strong/);
  assert.match(html, /2d IC \+0\.24/);
  assert.match(html, /64% HR/);
  assert.match(html, /overfitting/i);
  assert.match(html, /Persisted Windows: 3/);

  const lowN = renderTickerReliabilityBadge({
    available: true,
    latest: { n_obs: 6, accuracy_tier: "insufficient", horizon: "2d" },
  });
  assert.match(lowN, /Low n \(6\)/);
  assert.match(lowN, /tier-insufficient/);
});

test("renderAccuracyTierBadge maps all four tiers cleanly", () => {
  assert.match(renderAccuracyTierBadge("strong"), /Accurate/);
  assert.match(renderAccuracyTierBadge("weak"), /Inaccurate/);
  assert.match(renderAccuracyTierBadge("neutral"), /Neutral/);
  assert.match(renderAccuracyTierBadge("insufficient"), /Low n/);
});

test("buildModelTickerDiagnosticsHtml renders breadth KPIs, accurate/inaccurate callouts, cohorts, table, and escapes XSS", () => {
  const mockPayload = {
    ok: true,
    available: true,
    run_id: "model_champ",
    evaluation_id: 42,
    window_start: "2026-09-14",
    window_end: "2026-12-10",
    horizon: "2d",
    available_horizons: ["1d", "2d", "5d"],
    min_obs: 15,
    evaluations_history: [
      { id: 42, window_start: "2026-09-14", window_end: "2026-12-10", screen_mode: "single", has_ticker_metrics: true },
      { id: 39, window_start: "2026-08-01", window_end: "2026-10-30", screen_mode: "single", has_ticker_metrics: true },
    ],
    summary: {
      breadth: {
        total_tickers: 2,
        qualified_tickers: 2,
        min_obs: 15,
        strong_count: 1,
        weak_count: 1,
        neutral_count: 0,
        insufficient_count: 0,
        pct_positive_ic: 0.5,
        pct_hit_rate_gt_50: 0.5,
        median_ic: 0.05,
        iqr_ic: 0.2,
        mean_dir_hit_rate: 0.55,
        mean_balanced_hit_rate: 0.54,
        mean_cov_80: 0.79,
        mean_mae: 0.021,
      },
      accurate_callouts: ["Strongest sector: Technology (IC +0.210, HR 62.0%, 1 tickers)"],
      inaccurate_callouts: ["Top-K portfolio drags: BADX (7x)"],
      cohorts: {
        sector: [
          {
            group: "Technology",
            ticker_count: 1,
            qualified_count: 1,
            mean_ic_spearman: 0.21,
            mean_dir_hit_rate: 0.62,
            mean_balanced_hit_rate: 0.60,
            pct_positive_ic: 1.0,
            mean_cov_80: 0.82,
            strong_count: 1,
            weak_count: 0,
            topk_picks: 5,
            topk_pnl_contrib: 0.045,
          },
        ],
        region: [],
        vol_bucket: [],
        universe: [],
      },
      portfolio_drags: [{ ticker: "BADX", topk_picks: 7 }],
      portfolio_winners: [{ ticker: "NVDA", topk_picks: 5 }],
    },
    rows: [
      {
        ticker: "NVDA",
        name: "NVIDIA <script>alert(1)</script>",
        sector: "Technology",
        region: "AMER",
        vol_bucket: "high",
        n_obs: 63,
        n_eff: 31.5,
        ts_ic_spearman: 0.21,
        ic_shrunk: 0.14,
        ic_t_stat: 1.9,
        dir_hit_rate: 0.62,
        balanced_hit_rate: 0.60,
        hit_rate_lift: 0.08,
        sign_bias: 0.02,
        mae: 0.019,
        cov_80: 0.82,
        topk_picks: 5,
        topk_long_picks: 5,
        topk_short_picks: 0,
        topk_win_rate: 0.8,
        topk_pnl_contrib: 0.045,
        accuracy_tier: "strong",
      },
    ],
  };

  const html = buildModelTickerDiagnosticsHtml(mockPayload, [
    { run_id: "model_champ", kind: "single" },
    { run_id: "model_dual", kind: "single" },
  ]);
  assert.match(html, /Where the Model Is Accurate/);
  assert.match(html, /Where the Model Is Inaccurate/);
  assert.match(html, /Overfitting Guardrail/);
  assert.match(html, /tickerAccuracyScatterCanvas/);
  assert.match(html, /Export CSV/);
  assert.match(html, /Model vs\. Model Attribution/);
  assert.match(html, /model_dual/);
  assert.doesNotMatch(html, /<script>alert\(1\)<\/script>/);
  assert.match(html, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);
});

test("buildModelComparisonHtml and renderEnsembleTickerDiagnosticsHtml render attribution summaries", () => {
  const compHtml = buildModelComparisonHtml({
    ok: true,
    comparison: {
      horizon: "2d",
      label_a: "model_A",
      label_b: "model_B",
      min_obs: 15,
      common_qualified_tickers: 120,
      ic_profile_correlation: 0.18,
      mean_ic_a: 0.062,
      mean_ic_b: 0.055,
      a_wins_count: 68,
      b_wins_count: 45,
      ties_count: 7,
      takeaways: ["High ensemble complementarity: per-ticker IC correlation is low (+0.18)."],
      cohorts: {
        sector: [
          { group: "Technology", common_tickers: 30, ic_a: 0.12, ic_b: 0.04, delta_ic: 0.08, a_win_share: 0.7, winner: "A" },
        ],
      },
      model_a_edges: [{ ticker: "NVDA", sector: "Technology", ic_a: 0.30, ic_b: 0.02, delta_ic: 0.28 }],
      model_b_edges: [{ ticker: "XOM", sector: "Energy", ic_a: -0.05, ic_b: 0.22, delta_ic: -0.27 }],
    },
  });
  assert.match(compHtml, /High ensemble complementarity/);
  assert.match(compHtml, /Where model_A Beats model_B/);
  assert.match(compHtml, /NVDA/);
  assert.match(compHtml, /XOM/);

  const ensHtml = renderEnsembleTickerDiagnosticsHtml({
    primary_horizon: "2d",
    ticker_diagnostics_summary: {
      primary_horizon: "2d",
      per_horizon: {
        "2d": {
          breadth: { qualified_tickers: 80, pct_positive_ic: 0.61, mean_dir_hit_rate: 0.56, mean_cov_80: 0.80 },
          accurate_callouts: ["Strongest sector: Tech"],
          inaccurate_callouts: ["Weakest sector: Utilities"],
          portfolio_drags: [{ ticker: "DRAG1", topk_picks: 4 }],
        },
      },
    },
    constituent_attribution: {
      label_a: "m1",
      label_b: "m2",
      ic_profile_correlation: 0.22,
      takeaways: ["m1 leads in Tech; m2 leads in Energy."],
    },
  });
  assert.match(ensHtml, /Ensemble Per-Ticker Accuracy Diagnosis/);
  assert.match(ensHtml, /Constituent Complementarity/);
  assert.match(ensHtml, /DRAG1/);
});

test("Stock Detail reliability badge renders history panel with caveat, and Screening Inspector renders Reliability column", () => {
  const wrap = makeEl("detailReliabilityBadgeWrap");
  const panel = makeEl("detailReliabilityHistoryPanel");
  domRegistry.set("detailReliabilityBadgeWrap", wrap);
  domRegistry.set("detailReliabilityHistoryPanel", panel);

  renderDetailReliabilityBadge({
    available: true,
    windows_count: 2,
    avg_ic_across_history: 0.19,
    avg_hit_rate_across_history: 0.61,
    caveat: RELIABILITY_OVERFIT_CAVEAT,
    latest: {
      horizon: "2d",
      window_start: "2026-09-14",
      window_end: "2026-12-10",
      n_obs: 63,
      ts_ic_spearman: 0.21,
      dir_hit_rate: 0.62,
      balanced_hit_rate: 0.60,
      cov_80: 0.81,
      accuracy_tier: "strong",
    },
    history: [
      {
        window_start: "2026-09-14",
        window_end: "2026-12-10",
        config_id: "champ",
        horizon: "2d",
        n_obs: 63,
        ts_ic_spearman: 0.21,
        dir_hit_rate: 0.62,
        balanced_hit_rate: 0.60,
        cov_80: 0.81,
        accuracy_tier: "strong",
      },
    ],
  });
  assert.match(wrap.innerHTML, /2d IC \+0\.21/);
  assert.match(panel.innerHTML, /Persisted Backtest Reliability History/);
  assert.match(panel.innerHTML, /overfitting/i);

  // Screening inspector Reliability column check
  const scrPanel = makeEl("screenRunInspectorPanel");
  const theadRow = makeEl("screenInspectorTheadRow");
  const tbody = makeEl("screenInspectorTbody");
  domRegistry.set("screenRunInspectorPanel", scrPanel);
  domRegistry.set("screenInspectorTheadRow", theadRow);
  domRegistry.set("screenInspectorTbody", tbody);
  AppState.activeScreenTab = "bullish";
  AppState.activeScreenRun = {
    id: 7,
    universe: "sp500",
    created_at: "2026-12-20T00:00:00Z",
    results: {
      milestones: [1, 2],
      top_bullish: [{ ticker: "NVDA", name: "NVIDIA", last_close: 140.0, day1_ret_50: 0.02, cum2d_ret_50: 0.04 }],
    },
    ticker_reliability: {
      NVDA: {
        horizon: "2d",
        n_obs: 63,
        ts_ic_spearman: 0.22,
        dir_hit_rate: 0.63,
        accuracy_tier: "strong",
        windows_count: 2,
      },
    },
  };
  renderScreenRunInspector();
  assert.match(theadRow.innerHTML, /Reliability/);
  assert.match(tbody.innerHTML, /IC \+0\.22/);
  assert.match(tbody.innerHTML, /tier-strong/);
});

test("C2 & M2: buildModelTickerDiagnosticsHtml populates compare dropdown from AppState.availableModels and handles non-preset min_obs", () => {
  resetTickerDiagnosticsState("model_champ", { force: true });
  assert.equal(getTickerDiagnosticsState().minObs, null, "Initial diagState.minObs must be null");

  AppState.availableModels = [
    { run_id: "model_champ", name: "Champion", kind: "single" },
    { run_id: "model_peer_1", name: "Peer One", kind: "single" },
    { run_id: "ens_alpha", name: "Alpha Ensemble", kind: "ensemble" },
  ];

  // Call with NO explicit modelsList argument (production call path)
  const html = buildModelTickerDiagnosticsHtml({
    ok: true,
    available: true,
    run_id: "model_champ",
    evaluation_id: 10,
    window_start: "2026-10-01",
    window_end: "2026-10-25",
    horizon: "2d",
    available_horizons: ["2d"],
    min_obs: 7, // non-preset adaptive min_obs (<40d window)
    evaluations_history: [
      { id: 10, window_start: "2026-10-01", window_end: "2026-10-25", screen_mode: "single", has_ticker_metrics: true },
    ],
    summary: { breadth: { total_tickers: 1, qualified_tickers: 1, min_obs: 7 }, cohorts: { sector: [] } },
    rows: [],
  });

  // C2: Peer models appear in compare dropdown, self is excluded
  assert.match(html, /value="model_peer_1"/);
  assert.match(html, /value="ens_alpha"/);
  assert.doesNotMatch(html, /<option value="model_champ"/);
  // M2: Non-preset min_obs = 7 is inserted and selected
  assert.match(html, /<option value="7" selected>Min 7 obs<\/option>/);
});

test("H7: empty !res.available keeps eval-select toolbar, resetTickerDiagnosticsState({force:true}) resets & bumps seqs, window_mismatch banner renders", () => {
  // 1. !res.available with evaluations_history keeps eval-select toolbar rendered
  const emptyHtml = buildModelTickerDiagnosticsHtml({
    ok: true,
    available: false,
    run_id: "model_champ",
    evaluation_id: 39,
    message: "No persisted ticker rows for #39.",
    evaluations_history: [
      { id: 42, window_start: "2026-09-14", window_end: "2026-12-10", screen_mode: "single", has_ticker_metrics: true },
      { id: 39, window_start: "2026-08-01", window_end: "2026-10-30", screen_mode: "single", has_ticker_metrics: false },
    ],
  });
  assert.match(emptyHtml, /data-diag-control="eval-select"/);
  assert.match(emptyHtml, /value="42"/);
  assert.match(emptyHtml, /value="39" selected/);

  // 2. resetTickerDiagnosticsState({ force: true }) resets pinned evaluationId & bumps requestSeq/compareSeq
  const st = getTickerDiagnosticsState();
  resetTickerDiagnosticsState("model_A", { force: true });
  st.evaluationId = 99;
  st.minObs = 20;
  st.compareRunB = "model_B";
  st.compareResult = { ok: true };
  const seqBefore = st.requestSeq;
  const cmpSeqBefore = st.compareSeq;

  // Non-forced reset with same runId does NOT wipe state
  resetTickerDiagnosticsState("model_A", { force: false });
  assert.equal(st.evaluationId, 99);
  assert.equal(st.requestSeq, seqBefore);

  // Forced reset with same runId (e.g., after re-test) clears pinned state & bumps both seqs
  resetTickerDiagnosticsState("model_A", { force: true });
  assert.equal(st.evaluationId, null);
  assert.equal(st.minObs, null);
  assert.equal(st.compareRunB, "");
  assert.equal(st.compareResult, null);
  assert.equal(st.requestSeq, seqBefore + 1);
  assert.equal(st.compareSeq, cmpSeqBefore + 1);

  // 3. window_mismatch banner in buildModelComparisonHtml
  const baseComp = {
    ok: true,
    eval_a: { id: 1, window_start: "2026-09-01", window_end: "2026-11-30" },
    eval_b: { id: 2, window_start: "2026-07-01", window_end: "2026-09-30" },
    comparison: {
      horizon: "2d",
      label_a: "model_A",
      label_b: "model_B",
      min_obs: 15,
      common_qualified_tickers: 10,
      ic_profile_correlation: 0.2,
      mean_ic_a: 0.05,
      mean_ic_b: 0.04,
      a_wins_count: 6,
      b_wins_count: 4,
      ties_count: 0,
      takeaways: [],
      cohorts: { sector: [] },
      model_a_edges: [],
      model_b_edges: [],
    },
  };
  const mismatchHtml = buildModelComparisonHtml({ ...baseComp, window_mismatch: true });
  assert.match(mismatchHtml, /Window Mismatch/);
  assert.match(mismatchHtml, /2026-09-01/);
  assert.match(mismatchHtml, /2026-07-01/);
  const matchedHtml = buildModelComparisonHtml({ ...baseComp, window_mismatch: false });
  assert.doesNotMatch(matchedHtml, /Window Mismatch/);
});

test("H8 & M7: StockAppCharts.renderTickerAccuracyScatterChart escapes XSS, uses true nearest-point hit-testing, and hides tooltip on empty state", () => {
  const chartsSource = fs.readFileSync(fileURLToPath(new URL("../static/charts.js", import.meta.url)), "utf8");
  const listeners = new Map();
  let hoverTooltipEl = null;

  const ctx = {
    save() {},
    restore() {},
    setTransform() {},
    clearRect() {},
    beginPath() {},
    closePath() {},
    stroke() {},
    fill() {},
    setLineDash() {},
    translate() {},
    rotate() {},
    measureText: (t) => ({ width: String(t).length * 6 }),
    fillText() {},
    moveTo() {},
    lineTo() {},
    fillRect() {},
    arc() {},
    strokeStyle: "",
    fillStyle: "",
    lineWidth: 1,
    font: "",
    textAlign: "left",
  };

  const canvas = {
    id: "tickerAccuracyScatterCanvas",
    width: 600,
    height: 320,
    style: {},
    parentElement: {
      getBoundingClientRect: () => ({ width: 600, height: 320 }),
    },
    getAttribute: (name) => (name === "height" ? "320" : null),
    getContext: () => ctx,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 320 }),
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(type, ev) {
      for (const fn of listeners.get(type) || []) fn(ev);
    },
  };

  const sandbox = {
    window: { devicePixelRatio: 1, innerWidth: 1024, innerHeight: 768 },
    document: {
      body: {
        appendChild(el) {
          if (el.id === "stockAppChartHoverTooltip") hoverTooltipEl = el;
          return el;
        },
      },
      getElementById(id) {
        if (id === "tickerAccuracyScatterCanvas") return canvas;
        if (id === "stockAppChartHoverTooltip") return hoverTooltipEl;
        return null;
      },
      createElement() {
        return { id: "", style: { cssText: "", display: "none" }, innerHTML: "", offsetWidth: 240, offsetHeight: 100 };
      },
    },
    console,
    Math,
    Number,
    String,
    Array,
    Object,
    Map,
    Set,
    Boolean,
    isFinite,
    isNaN,
    parseInt,
  };
  vm.createContext(sandbox);
  vm.runInContext(chartsSource, sandbox);
  const charts = sandbox.window.StockAppCharts;

  // Point A (small bubble) and Point B (large bubble ~5px away)
  const clicked = [];
  const evilRows = [
    {
      ticker: 'SMALL<img src=x onerror=alert(1)>',
      sector: 'Tech & <svg onload=1>',
      region: 'AMER<script>alert(2)</script>',
      ts_ic_spearman: 0.10,
      ic_shrunk: 0.05,
      dir_hit_rate: 0.55,
      balanced_hit_rate: 0.54,
      cov_80: 0.80,
      n_obs: 10,
      n_eff: null,
      topk_picks: 0,
      topk_pnl_contrib: 0.0,
      accuracy_tier: "neutral",
    },
    {
      ticker: "LARGE_NEIGHBOR",
      sector: "Financials",
      region: "EMEA",
      ts_ic_spearman: 0.108, // slightly offset (~5px away from SMALL)
      ic_shrunk: 0.09,
      dir_hit_rate: 0.55,
      balanced_hit_rate: 0.54,
      cov_80: 0.80,
      n_obs: 63,
      n_eff: 31.5,
      topk_picks: 25, // big bubble radius (pt.r = 11)
      topk_pnl_contrib: 0.02,
      accuracy_tier: "strong",
    },
  ];

  charts.renderTickerAccuracyScatterChart(canvas, evilRows, {
    onTickerClick: (sym) => clicked.push(sym),
  });
  assert.ok(canvas._scatterMeta && canvas._scatterMeta.points.length === 2);
  const ptSmall = canvas._scatterMeta.points[0];
  const ptLarge = canvas._scatterMeta.points[1];
  const distBetween = Math.hypot(ptLarge.px - ptSmall.px, ptLarge.py - ptSmall.py);
  assert.ok(distBetween > 1 && distBetween < 12, `Expected bubbles ~5px apart, got ${distBetween}px`);
  assert.ok(ptLarge.r > ptSmall.r, "Second bubble should be larger");

  // Hovering exact center of SMALL bubble must pick SMALL (not LARGE_NEIGHBOR) and escape XSS
  canvas.dispatchEvent("mousemove", { clientX: ptSmall.px, clientY: ptSmall.py });
  assert.ok(hoverTooltipEl, "Hover tooltip should be created");
  assert.equal(hoverTooltipEl.style.display, "block");
  assert.doesNotMatch(hoverTooltipEl.innerHTML, /<img /i);
  assert.doesNotMatch(hoverTooltipEl.innerHTML, /<svg/i);
  assert.doesNotMatch(hoverTooltipEl.innerHTML, /<script>/i);
  assert.doesNotMatch(hoverTooltipEl.innerHTML, /\(eff null\)/i);
  assert.match(hoverTooltipEl.innerHTML, /SMALL&lt;img/);
  assert.match(hoverTooltipEl.innerHTML, /AMER&lt;script&gt;/);

  // Clicking exact center of SMALL bubble must invoke onTickerClick with SMALL (not stolen by LARGE_NEIGHBOR)
  canvas.dispatchEvent("click", { clientX: ptSmall.px, clientY: ptSmall.py });
  assert.equal(clicked.length, 1);
  assert.equal(clicked[0], evilRows[0].ticker);

  // Empty-state render must clear _scatterMeta and hide tooltip
  canvas.dispatchEvent("mousemove", { clientX: ptSmall.px, clientY: ptSmall.py });
  assert.equal(hoverTooltipEl.style.display, "block");
  charts.renderTickerAccuracyScatterChart(canvas, []);
  assert.equal(canvas._scatterMeta, null);
  assert.equal(hoverTooltipEl.style.display, "none");
});

test("L3: clickable reliability badge renders <button type='button'> with aria-expanded='false' and includes fallback model config_id in tooltip", () => {
  const html = renderTickerReliabilityBadge(
    {
      available: true,
      matched_config_id: "fallback_model_v3",
      requested_config_id: "new_untested_model",
      is_active_model_match: false,
      windows_count: 2,
      latest: {
        config_id: "fallback_model_v3",
        horizon: "2d",
        window_start: "2026-09-01",
        window_end: "2026-12-01",
        n_obs: 63,
        ts_ic_spearman: 0.18,
        dir_hit_rate: 0.59,
        accuracy_tier: "strong",
      },
    },
    { clickable: true }
  );
  assert.match(html, /^<button type="button"/);
  assert.match(html, /aria-expanded="false"/);
  assert.match(html, /fallback_model_v3/);
  assert.match(html, /fallback/i);
});

test("passesReliabilityFilter, Tracked Stocks table filter, and Screening Call Inspector filter work cleanly", async () => {
  const { passesReliabilityFilter } = await import("../static/js/formatters.js");
  const { renderTrackedStocksTable, clearTrackedTableFilters } = await import("../static/js/views/dashboard.js");

  // 1. Unit checks for passesReliabilityFilter
  const strongRel = { ts_ic_spearman: 0.18, dir_hit_rate: 0.60 };
  const weakIcRel = { ts_ic_spearman: -0.05, dir_hit_rate: 0.62 };
  const weakHrRel = { ts_ic_spearman: 0.14, dir_hit_rate: 0.45 };

  assert.equal(passesReliabilityFilter(strongRel, { minIc: 0.05, minHitRatePct: 55 }), true);
  assert.equal(passesReliabilityFilter(weakIcRel, { minIc: 0.05, minHitRatePct: 55 }), false);
  assert.equal(passesReliabilityFilter(weakHrRel, { minIc: 0.05, minHitRatePct: 55 }), false);
  assert.equal(passesReliabilityFilter(null, { minIc: 0.05, keepUnrated: false }), false);
  assert.equal(passesReliabilityFilter(null, { minIc: 0.05, keepUnrated: true }), true);
  assert.equal(passesReliabilityFilter(null, { minIc: null, minHitRatePct: null }), true);

  // 2. Tracked Stocks UI (1. Stocks with Predictions & Screen Hits)
  const trackedTbody = makeEl("trackedStocksTbody");
  const trackedMinIc = makeEl("filterTrackedMinIc");
  const trackedMinHr = makeEl("filterTrackedMinHitRate");
  const trackedKeepUnr = makeEl("filterTrackedKeepUnrated");
  const trackedBadge = makeEl("trackedFilterCountBadge");
  trackedBadge.style = {};
  domRegistry.set("trackedStocksTbody", trackedTbody);
  domRegistry.set("filterTrackedMinIc", trackedMinIc);
  domRegistry.set("filterTrackedMinHitRate", trackedMinHr);
  domRegistry.set("filterTrackedKeepUnrated", trackedKeepUnr);
  domRegistry.set("trackedFilterCountBadge", trackedBadge);

  AppState.overview = {
    tracked_stocks: [
      {
        ticker: "GOOD", name: "Good Co", sector: "Tech", universe: "sp500",
        latest_run_id: "m1", latest_anchor_date: "2026-12-01", latest_anchor_close: 100,
        manual_count: 1, screen_hit_count: 0, latest_summary: { cum2d_ret_50: 0.03 },
        reliability: { ...strongRel, accuracy_tier: "strong", horizon: "2d", n_obs: 60 },
      },
      {
        ticker: "BAD_IC", name: "Bad IC Co", sector: "Tech", universe: "sp500",
        latest_run_id: "m1", latest_anchor_date: "2026-12-01", latest_anchor_close: 50,
        manual_count: 1, screen_hit_count: 0, latest_summary: { cum2d_ret_50: 0.02 },
        reliability: { ...weakIcRel, accuracy_tier: "weak", horizon: "2d", n_obs: 60 },
      },
      {
        ticker: "UNRATED", name: "Unrated Co", sector: "Tech", universe: "sp500",
        latest_run_id: "m1", latest_anchor_date: "2026-12-01", latest_anchor_close: 75,
        manual_count: 1, screen_hit_count: 0, latest_summary: { cum2d_ret_50: 0.01 },
        reliability: null,
      },
    ],
  };

  trackedMinIc.value = "0.05";
  trackedMinHr.value = "55";
  trackedKeepUnr.checked = false;
  renderTrackedStocksTable();
  assert.match(trackedTbody.innerHTML, /GOOD/);
  assert.doesNotMatch(trackedTbody.innerHTML, /BAD_IC/);
  assert.doesNotMatch(trackedTbody.innerHTML, /UNRATED/);
  assert.match(trackedBadge.textContent, /Showing 1 of 3/);

  trackedKeepUnr.checked = true;
  renderTrackedStocksTable();
  assert.match(trackedTbody.innerHTML, /GOOD/);
  assert.match(trackedTbody.innerHTML, /UNRATED/);
  assert.doesNotMatch(trackedTbody.innerHTML, /BAD_IC/);

  clearTrackedTableFilters();
  assert.equal(trackedMinIc.value, "");
  assert.equal(trackedMinHr.value, "");
  assert.equal(trackedKeepUnr.checked, false);
  assert.match(trackedTbody.innerHTML, /BAD_IC/);

  // 3. Screening Call Inspector UI filter via unified top dashboard reliability controls
  const scrPanel = makeEl("screenRunInspectorPanel");
  const theadRow = makeEl("screenInspectorTheadRow");
  const tbody = makeEl("screenInspectorTbody");
  const scrMeta = makeEl("screenInspectorMeta");
  const scrCount = makeEl("screenFilterCountBadge");
  domRegistry.set("screenRunInspectorPanel", scrPanel);
  domRegistry.set("screenInspectorTheadRow", theadRow);
  domRegistry.set("screenInspectorTbody", tbody);
  domRegistry.set("screenInspectorMeta", scrMeta);
  domRegistry.set("screenFilterCountBadge", scrCount);

  AppState.activeScreenTab = "bullish";
  AppState.activeScreenRun = {
    id: 12,
    universe: "sp500",
    created_at: "2026-12-20T00:00:00Z",
    results: {
      milestones: [1, 2],
      reliability_filter: { active: true, min_ticker_ic: 0.0, min_ticker_hit_rate: 0.5, excluded_count: 14 },
      top_bullish: [
        { ticker: "GOOD", name: "Good Co", last_close: 100.0, day1_ret_50: 0.02, cum2d_ret_50: 0.04 },
        { ticker: "BAD_HR", name: "Bad HR Co", last_close: 80.0, day1_ret_50: 0.01, cum2d_ret_50: 0.03 },
        { ticker: "UNR", name: "Unrated Co", last_close: 60.0, day1_ret_50: 0.01, cum2d_ret_50: 0.02 },
      ],
      indexes: [
        { ticker: "^GSPC", name: "S&P 500", last_close: 5900.0, day1_ret_50: 0.005, cum2d_ret_50: 0.01 },
      ],
    },
    ticker_reliability: {
      GOOD: { ...strongRel, accuracy_tier: "strong", horizon: "2d", n_obs: 60 },
      BAD_HR: { ...weakHrRel, accuracy_tier: "neutral", horizon: "2d", n_obs: 60 },
    },
  };

  trackedMinIc.value = "0.05";
  trackedMinHr.value = "55";
  trackedKeepUnr.checked = false;
  renderScreenRunInspector();
  assert.match(tbody.innerHTML, /GOOD/);
  assert.doesNotMatch(tbody.innerHTML, /BAD_HR/);
  assert.doesNotMatch(tbody.innerHTML, /UNR/);
  assert.deepEqual(AppState.activeNavigationList, ["GOOD"]);
  assert.match(scrCount.textContent, /Showing 1 \/ 3/);
  assert.match(scrMeta.textContent, /Pre-filter: IC≥0\.00, HR≥50% \(excluded 14\)/);

  // Unified reliability filter preserves Global Indexes subtab even when Keep Unrated is off
  AppState.activeScreenTab = "indexes";
  renderScreenRunInspector();
  assert.match(tbody.innerHTML, /\^GSPC/);

  // Clear unified reliability controls cleanly
  clearTrackedTableFilters();
  assert.equal(trackedMinIc.value, "");
  assert.equal(trackedMinHr.value, "");
  assert.equal(trackedKeepUnr.checked, false);
});

test("Low #11 & Low #12: Screening Inspector reliability badge uses trim+trackedMeta fallback and empty-state colspan matches header count", () => {
  const scrPanel = makeEl("screenRunInspectorPanel");
  const theadRow = makeEl("screenInspectorTheadRow");
  const tbody = makeEl("screenInspectorTbody");
  domRegistry.set("screenRunInspectorPanel", scrPanel);
  domRegistry.set("screenInspectorTheadRow", theadRow);
  domRegistry.set("screenInspectorTbody", tbody);

  AppState.overview = {
    tracked_stocks: [
      {
        ticker: "META_FB",
        name: "Tracked Fallback Co",
        sector: "Technology",
        universe: "sp500",
        reliability: {
          horizon: "2d",
          n_obs: 60,
          ts_ic_spearman: 0.25,
          dir_hit_rate: 0.64,
          accuracy_tier: "strong",
        },
      },
    ],
  };

  // 1. Low #11: ticker with surrounding whitespace and reliability only in trackedMeta (not run.ticker_reliability)
  AppState.activeScreenRun = {
    id: 40,
    universe: "sp500",
    created_at: "2026-12-20T00:00:00Z",
    results: {
      milestones: [1, 2],
      top_bullish: [
        { ticker: " META_FB ", name: "Tracked Fallback Co", last_close: 100, day1_ret_50: 0.01, cum2d_ret_50: 0.03 },
      ],
      top_volatility: [
        { ticker: " META_FB ", name: "Tracked Fallback Co", last_close: 100, volatility_spread: 0.08, price_10: 95, price_50: 101, price_90: 108 },
      ],
    },
    ticker_reliability: {},
  };

  AppState.activeScreenTab = "bullish";
  renderScreenRunInspector();
  assert.match(tbody.innerHTML, /IC \+0\.25/);
  assert.match(tbody.innerHTML, /tier-strong/);

  AppState.activeScreenTab = "volatility";
  renderScreenRunInspector();
  assert.match(tbody.innerHTML, /IC \+0\.25/);
  assert.match(tbody.innerHTML, /tier-strong/);

  // 2. Low #12: empty-state colspan matches exact <th> count for both single-pass and multi-pass runs
  AppState.activeScreenTab = "bullish";
  AppState.activeScreenRun = {
    id: 41,
    universe: "sp500",
    num_passes: 1,
    created_at: "2026-12-20T00:00:00Z",
    results: { milestones: [1, 2, 5], top_bullish: [] },
    ticker_reliability: {},
  };
  renderScreenRunInspector();
  const singlePassThCount = (theadRow.innerHTML.match(/<th\b/g) || []).length;
  assert.equal(singlePassThCount, 12 + 3);
  assert.match(tbody.innerHTML, new RegExp(`colspan="${singlePassThCount}"`));

  AppState.activeScreenRun.num_passes = 6;
  renderScreenRunInspector();
  const multiPassThCount = (theadRow.innerHTML.match(/<th\b/g) || []).length;
  assert.equal(multiPassThCount, 12 + 3 + 1);
  assert.match(tbody.innerHTML, new RegExp(`colspan="${multiPassThCount}"`));
});

