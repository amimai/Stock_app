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
  const listeners = new Map();
  let tooltipEl = null;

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
    createLinearGradient() {
      return { addColorStop() {} };
    },
    measureText(t) {
      return { width: String(t).length * 6 };
    },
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

  return {
    id,
    width: 800,
    height: 400,
    style: {},
    parentElement,
    getAttribute(name) {
      return name === "height" ? "340" : null;
    },
    getContext() {
      return ctx;
    },
    getBoundingClientRect() {
      return { left: 0, top: 0, width: 776, height: 340 };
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
    _getTooltip: () => tooltipEl,
  };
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

function clientXForSlot(canvas, slotIdx) {
  const meta = canvas._coneMeta;
  return meta.pad.left + ((slotIdx + 0.5) / meta.totalSlots) * meta.plotW;
}

describe("L12: Focused cone tooltip guards non-finite quantiles", () => {
  it("renders '--' instead of 'NaN%' for missing quantiles in return mode while formatting finite quantiles", () => {
    const cCanvas = createMockCanvas("coneChartCanvas");
    const charts = loadChartsHarness({ coneChartCanvas: cCanvas });

    const pred = {
      anchor_close: 100,
      horizon_unit: "d",
      cone: {
        horizon_unit: "d",
        daily_cone: [
          {
            step: 0,
            date: "2025-01-01",
            prices: { q10: 100, q25: 100, q50: 100, q75: 100, q90: 100 },
            returns: { q10: 0, q25: 0, q50: 0, q75: 0, q90: 0 },
            actual_close: 100,
          },
          {
            step: 1,
            date: "2025-01-02",
            is_milestone: true,
            prices: { q50: 102.5 },
            returns: {
              q10: Math.log(0.99), // -1.00%
              q25: null,
              q50: Math.log(1.025), // +2.50%
              q75: undefined,
              q90: Infinity,
            },
            actual_close: 101,
          },
        ],
      },
    };

    charts.renderFocusedConeChart(cCanvas, pred, "return");
    cCanvas.dispatchEvent("mousemove", { clientX: clientXForSlot(cCanvas, 1) });

    const tip = cCanvas._getTooltip();
    assert.ok(tip, "Expected tooltip element");
    assert.equal(tip.classList.contains("hidden"), false, "Tooltip should be visible");
    assert.doesNotMatch(tip.innerHTML, /NaN/, `Tooltip must not contain NaN: ${tip.innerHTML}`);
    assert.doesNotMatch(tip.innerHTML, /Infinity/, `Tooltip must not contain Infinity: ${tip.innerHTML}`);
    assert.match(tip.innerHTML, /Pred Med \(50%\): \+2\.50%/);
    assert.match(tip.innerHTML, /50% Core: \[--–--\]/);
    assert.match(tip.innerHTML, /80% Band: \[-1\.00%–--\]/);
    assert.match(tip.innerHTML, /Actual: \+1\.00%/);
  });

  it("renders '--' for missing/Infinity quantiles and '$...' for finite quantiles in price mode", () => {
    const cCanvas = createMockCanvas("coneChartCanvas");
    const charts = loadChartsHarness({ coneChartCanvas: cCanvas });

    const pred = {
      anchor_close: 100,
      horizon_unit: "d",
      cone: {
        horizon_unit: "d",
        daily_cone: [
          {
            step: 0,
            date: "2025-01-01",
            prices: { q10: 100, q25: 100, q50: 100, q75: 100, q90: 100 },
            returns: { q10: 0, q25: 0, q50: 0, q75: 0, q90: 0 },
            actual_close: 100,
          },
          {
            step: 1,
            date: "2025-01-02",
            prices: {
              q10: 95.5,
              q25: NaN,
              q50: 123.45,
              q75: Infinity,
              q90: -Infinity,
            },
            returns: {},
            actual_close: 110,
          },
        ],
      },
    };

    charts.renderFocusedConeChart(cCanvas, pred, "price");
    cCanvas.dispatchEvent("mousemove", { clientX: clientXForSlot(cCanvas, 1) });

    const tip = cCanvas._getTooltip();
    assert.ok(tip, "Expected tooltip element");
    assert.equal(tip.classList.contains("hidden"), false);
    assert.doesNotMatch(tip.innerHTML, /NaN/, `Tooltip must not contain NaN: ${tip.innerHTML}`);
    assert.doesNotMatch(tip.innerHTML, /Infinity/, `Tooltip must not contain Infinity: ${tip.innerHTML}`);
    assert.match(tip.innerHTML, /Pred Med \(50%\): \$123\.45/);
    assert.match(tip.innerHTML, /50% Core: \[--–--\]/);
    assert.match(tip.innerHTML, /80% Band: \[\$95\.50–--\]/);
    assert.match(tip.innerHTML, /Actual: \$110\.00/);
  });
});
