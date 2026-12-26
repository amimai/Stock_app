import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const chartsSource = fs.readFileSync(
  path.resolve("static/charts.js"),
  "utf8"
);

function createClassList(initial = []) {
  const set = new Set(initial);
  return {
    add: (...cls) => cls.forEach((c) => set.add(c)),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    contains: (c) => set.has(c),
    toArray: () => [...set],
  };
}

function createMockTooltip() {
  return {
    className: "chart-hover-tooltip hidden",
    classList: createClassList(["chart-hover-tooltip", "hidden"]),
    style: { cssText: "" },
    innerHTML: "",
  };
}

function createMockCanvas(id) {
  const calls = [];
  const listeners = new Map();
  let tooltipEl = null;

  const ctx = {
    save() {},
    restore() {},
    setTransform() {},
    clearRect() {},
    beginPath() {
      calls.push({ op: "beginPath" });
    },
    closePath() {},
    stroke() {
      calls.push({ op: "stroke", strokeStyle: this.strokeStyle });
    },
    fill() {},
    setLineDash() {},
    createLinearGradient() {
      return { addColorStop() {} };
    },
    measureText(t) {
      return { width: String(t).length * 6 };
    },
    fillText(text, x, y) {
      calls.push({ op: "fillText", text, x, y });
    },
    moveTo(x, y) {
      calls.push({ op: "moveTo", x, y });
    },
    lineTo(x, y) {
      calls.push({ op: "lineTo", x, y });
    },
    fillRect(x, y, w, h) {
      calls.push({ op: "fillRect", x, y, w, h });
    },
    arc(x, y, r, s, e) {
      calls.push({ op: "arc", x, y, r, s, e });
    },
    strokeStyle: "",
    fillStyle: "",
    lineWidth: 1,
    font: "",
    textAlign: "left",
  };

  const parentElement = {
    getBoundingClientRect() {
      return { width: 800, height: 400 };
    },
    querySelector(sel) {
      if (sel === ".chart-hover-tooltip") return tooltipEl;
      return null;
    },
    appendChild(el) {
      tooltipEl = el;
      return el;
    },
  };

  const canvas = {
    id,
    width: 800,
    height: 400,
    style: {},
    parentElement,
    getAttribute(name) {
      return name === "height" ? "380" : null;
    },
    getContext() {
      return ctx;
    },
    getBoundingClientRect() {
      return { left: 0, top: 0, width: 776, height: 400 };
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(type, ev) {
      for (const fn of listeners.get(type) || []) {
        fn(ev);
      }
    },
    _calls: calls,
    _getTooltip: () => tooltipEl,
  };

  return canvas;
}

function loadChartsHarness(canvasesById = {}) {
  const sandbox = {
    window: { devicePixelRatio: 1 },
    document: {
      getElementById(id) {
        return canvasesById[id] || null;
      },
      createElement() {
        return createMockTooltip();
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
  return sandbox.window.StockAppCharts;
}

function assertNoNaNCanvasCalls(calls) {
  for (const c of calls) {
    if (c.op === "moveTo" || c.op === "lineTo") {
      assert.ok(Number.isFinite(c.x), `Expected finite x in ${c.op}, got ${c.x}`);
      assert.ok(Number.isFinite(c.y), `Expected finite y in ${c.op}, got ${c.y}`);
    } else if (c.op === "fillRect") {
      assert.ok(Number.isFinite(c.x), `Expected finite x in fillRect, got ${c.x}`);
      assert.ok(Number.isFinite(c.y), `Expected finite y in fillRect, got ${c.y}`);
      assert.ok(Number.isFinite(c.w), `Expected finite w in fillRect, got ${c.w}`);
      assert.ok(Number.isFinite(c.h), `Expected finite h in fillRect, got ${c.h}`);
    } else if (c.op === "arc") {
      assert.ok(Number.isFinite(c.x), `Expected finite x in arc, got ${c.x}`);
      assert.ok(Number.isFinite(c.y), `Expected finite y in arc, got ${c.y}`);
      assert.ok(Number.isFinite(c.r), `Expected finite r in arc, got ${c.r}`);
    }
  }
}

describe("M38: Prevent null -> 0 coercion and NaN Canvas path calls", () => {
  it("null in portfolio_nav does not collapse minNav to 0, produce -100% drawdown, or pass NaN", () => {
    const eqCanvas = createMockCanvas("ensembleEquityCanvas");
    const charts = loadChartsHarness({ ensembleEquityCanvas: eqCanvas });

    charts.renderEquityCurveChart(eqCanvas, {
      portfolio_nav: [1.0, null, 1.05],
      dates: ["2025-01-01", "2025-01-02", "2025-01-03"],
    });

    assertNoNaNCanvasCalls(eqCanvas._calls);
    const meta = eqCanvas._equityMeta;
    assert.ok(meta, "Expected _equityMeta to be populated");
    assert.ok(Number.isNaN(meta.seriesList[0].navs[1]), "null NAV should become NaN, not 0");
    assert.ok(Number.isNaN(meta.drawdownPct[1]), "null NAV drawdown should be NaN, not -100%");
    assert.equal(meta.drawdownPct[0], 0);
    assert.equal(meta.drawdownPct[2], 0);

    // Ensure Y-axis labels do not collapse to 0.00 (-100.0%)
    const yLabels = eqCanvas._calls
      .filter((c) => c.op === "fillText" && typeof c.text === "string" && c.text.includes("%)"))
      .map((c) => c.text);
    assert.ok(yLabels.length > 0);
    assert.ok(
      yLabels.every((lbl) => !lbl.startsWith("0.00")),
      `Y-axis collapsed to 0: ${yLabels.join(", ")}`
    );
  });

  it("null in OHLC bars keeps minP near $150 and passes zero NaN in candle and line modes", () => {
    for (const chartMode of ["candle", "line"]) {
      const mCanvas = createMockCanvas("marketChartCanvas");
      const charts = loadChartsHarness({ marketChartCanvas: mCanvas });

      charts.renderMarketOverlayChart(mCanvas, {
        chartMode,
        bars: [
          { date: "2025-01-01", open: 150, high: 155, low: 148, close: 152, volume: 1000 },
          { date: "2025-01-02", open: null, high: null, low: null, close: null, volume: null },
          { date: "2025-01-03", open: 152, high: 156, low: 151, close: 154, volume: 1200 },
        ],
      });

      assertNoNaNCanvasCalls(mCanvas._calls);
      const priceLabels = mCanvas._calls
        .filter((c) => c.op === "fillText" && typeof c.text === "string" && c.text.startsWith("$"))
        .map((c) => Number(c.text.slice(1)));
      assert.ok(priceLabels.length > 0);
      const minLabel = Math.min(...priceLabels);
      assert.ok(
        minLabel > 140,
        `Expected min price label near $150 in ${chartMode} mode, got $${minLabel}`
      );
    }
  });

  it("null high/low in preBars (focused cone) does not produce -100% Y-axis collapse or NaN calls", () => {
    const cCanvas = createMockCanvas("coneChartCanvas");
    const charts = loadChartsHarness({ coneChartCanvas: cCanvas });

    charts.renderFocusedConeChart(
      cCanvas,
      {
        anchor_close: 100,
        horizon_unit: "d",
        context_bars: [
          { rel_step: -2, date: "2025-01-01", close: 99, high: null, low: null },
          { rel_step: -1, date: "2025-01-02", close: 100, high: 101, low: 99 },
        ],
        cone: {
          horizon_unit: "d",
          daily_cone: [
            {
              step: 0,
              date: "2025-01-03",
              prices: { q10: 100, q25: 100, q50: 100, q75: 100, q90: 100 },
              returns: { q10: 0, q25: 0, q50: 0, q75: 0, q90: 0 },
              actual_close: 100,
            },
            {
              step: 1,
              date: "2025-01-04",
              is_milestone: true,
              prices: { q10: 97, q25: 99, q50: 101, q75: 103, q90: 105 },
              returns: { q10: -0.03, q25: -0.01, q50: 0.01, q75: 0.03, q90: 0.05 },
              actual_close: 102,
            },
          ],
        },
      },
      "return"
    );

    assertNoNaNCanvasCalls(cCanvas._calls);
    const pctLabels = cCanvas._calls
      .filter((c) => c.op === "fillText" && typeof c.text === "string" && c.text.endsWith("%"))
      .map((c) => parseFloat(c.text));
    assert.ok(pctLabels.length > 0);
    assert.ok(
      Math.min(...pctLabels) > -20,
      `Expected focused cone Y-axis not to collapse to -100%, got min=${Math.min(...pctLabels)}%`
    );
  });

  it("gap segmentation issues two separate moveTo calls across null gap with zero NaN", () => {
    const eqCanvas = createMockCanvas("ensembleEquityCanvas");
    const charts = loadChartsHarness({ ensembleEquityCanvas: eqCanvas });

    charts.renderEquityCurveChart(
      eqCanvas,
      {
        portfolio_nav: [1.0, 1.02, null, 1.04, 1.06],
        dates: ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05"],
      },
      { showDrawdown: false }
    );

    assertNoNaNCanvasCalls(eqCanvas._calls);

    // Find the primary NAV curve stroke (strokeStyle === "#10b981")
    const calls = eqCanvas._calls;
    const strokeIdx = calls.findIndex((c) => c.op === "stroke" && c.strokeStyle === "#10b981");
    assert.ok(strokeIdx > 0, "Expected primary NAV stroke");
    let beginIdx = strokeIdx;
    while (beginIdx > 0 && calls[beginIdx].op !== "beginPath") beginIdx--;
    const pathOps = calls.slice(beginIdx + 1, strokeIdx);
    const moveTos = pathOps.filter((c) => c.op === "moveTo");
    const lineTos = pathOps.filter((c) => c.op === "lineTo");
    assert.equal(moveTos.length, 2, `Expected 2 moveTo calls across gap, got ${moveTos.length}`);
    assert.equal(lineTos.length, 2, `Expected 2 lineTo calls across gap, got ${lineTos.length}`);
  });
});

describe("M40: Clear stale hover metadata & tooltips on empty-state renders", () => {
  it("market overlay empty-state clears _chartMeta and hides tooltip", () => {
    const mCanvas = createMockCanvas("marketChartCanvas");
    const charts = loadChartsHarness({ marketChartCanvas: mCanvas });

    charts.renderMarketOverlayChart(mCanvas, {
      bars: [{ date: "2025-01-01", open: 100, high: 105, low: 98, close: 103, volume: 500 }],
    });
    assert.ok(mCanvas._chartMeta, "Expected _chartMeta after non-empty render");

    mCanvas.dispatchEvent("mousemove", { clientX: 200 });
    const tip = mCanvas._getTooltip();
    assert.ok(tip, "Expected tooltip to be created on hover");
    assert.equal(tip.classList.contains("hidden"), false, "Tooltip should be visible on hover");

    // Re-render empty
    charts.renderMarketOverlayChart(mCanvas, { bars: [] });
    assert.equal(mCanvas._chartMeta, null, "Expected _chartMeta to be cleared");
    assert.equal(tip.classList.contains("hidden"), true, "Tooltip should be hidden after empty render");

    // Subsequent mousemove keeps tooltip hidden
    mCanvas.dispatchEvent("mousemove", { clientX: 200 });
    assert.equal(tip.classList.contains("hidden"), true, "Tooltip should remain hidden on mousemove");
  });

  it("focused cone empty-state clears _coneMeta and hides tooltip", () => {
    const cCanvas = createMockCanvas("coneChartCanvas");
    const charts = loadChartsHarness({ coneChartCanvas: cCanvas });

    const validPred = {
      anchor_close: 100,
      horizon_unit: "d",
      cone: {
        daily_cone: [
          { step: 0, date: "2025-01-01", prices: { q10: 100, q25: 100, q50: 100, q75: 100, q90: 100 } },
          { step: 1, date: "2025-01-02", prices: { q10: 98, q25: 99, q50: 101, q75: 102, q90: 104 } },
        ],
      },
    };

    charts.renderFocusedConeChart(cCanvas, validPred, "price");
    assert.ok(cCanvas._coneMeta, "Expected _coneMeta after non-empty render");
    cCanvas.dispatchEvent("mousemove", { clientX: 200 });
    const tip = cCanvas._getTooltip();
    assert.equal(tip.classList.contains("hidden"), false);

    // Re-render with null
    charts.renderFocusedConeChart(cCanvas, null, "price");
    assert.equal(cCanvas._coneMeta, null);
    assert.equal(tip.classList.contains("hidden"), true);
    cCanvas.dispatchEvent("mousemove", { clientX: 200 });
    assert.equal(tip.classList.contains("hidden"), true);

    // Re-render valid then empty daily_cone
    charts.renderFocusedConeChart(cCanvas, validPred, "price");
    cCanvas.dispatchEvent("mousemove", { clientX: 200 });
    assert.equal(tip.classList.contains("hidden"), false);

    charts.renderFocusedConeChart(cCanvas, { cone: { daily_cone: [] } }, "price");
    assert.equal(cCanvas._coneMeta, null);
    assert.equal(tip.classList.contains("hidden"), true);
  });

  it("equity curve empty-state clears _equityMeta and hides tooltip on both empty paths", () => {
    const eqCanvas = createMockCanvas("ensembleEquityCanvas");
    const charts = loadChartsHarness({ ensembleEquityCanvas: eqCanvas });

    const validCurves = {
      portfolio_nav: [1.0, 1.02, 1.05],
      dates: ["2025-01-01", "2025-01-02", "2025-01-03"],
    };

    // Path 1: !equityCurves
    charts.renderEquityCurveChart(eqCanvas, validCurves);
    assert.ok(eqCanvas._equityMeta);
    eqCanvas.dispatchEvent("mousemove", { clientX: 200 });
    const tip = eqCanvas._getTooltip();
    assert.equal(tip.classList.contains("hidden"), false);

    charts.renderEquityCurveChart(eqCanvas, null);
    assert.equal(eqCanvas._equityMeta, null);
    assert.equal(tip.classList.contains("hidden"), true);
    eqCanvas.dispatchEvent("mousemove", { clientX: 200 });
    assert.equal(tip.classList.contains("hidden"), true);

    // Path 2: !seriesList.length
    charts.renderEquityCurveChart(eqCanvas, validCurves);
    eqCanvas.dispatchEvent("mousemove", { clientX: 200 });
    assert.equal(tip.classList.contains("hidden"), false);

    charts.renderEquityCurveChart(eqCanvas, {});
    assert.equal(eqCanvas._equityMeta, null);
    assert.equal(tip.classList.contains("hidden"), true);
    eqCanvas.dispatchEvent("mousemove", { clientX: 200 });
    assert.equal(tip.classList.contains("hidden"), true);
  });
});
