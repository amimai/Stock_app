import test from "node:test";
import assert from "node:assert/strict";

// Minimal DOM & global stubs before importing browser ESM modules
function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add: (...cls) => cls.forEach((c) => set.add(c)),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    contains: (c) => set.has(c),
    toggle: (c, force) => {
      if (force === undefined) {
        if (set.has(c)) {
          set.delete(c);
          return false;
        }
        set.add(c);
        return true;
      }
      if (force) set.add(c);
      else set.delete(c);
      return Boolean(force);
    },
  };
}

function makeEl(id, { value = "", checked = false, dataset = {}, classes = [] } = {}) {
  return {
    id,
    value,
    checked,
    dataset: { ...dataset },
    classList: makeClassList(classes),
    className: "",
    style: {},
    innerHTML: "",
    textContent: "",
    disabled: false,
    _children: [],
    appendChild(child) {
      this._children.push(child);
      return child;
    },
    remove() {},
    querySelectorAll(selector) {
      if (selector === ".subtab-btn") {
        return this._children.filter((c) => c.classList.contains("subtab-btn"));
      }
      return [];
    },
    addEventListener() {},
  };
}

let elementsById = new Map();
let checkboxElements = [];

function resetDom() {
  elementsById = new Map();
  checkboxElements = [
    makeEl("cb_sp500", { value: "sp500", checked: true }),
    makeEl("cb_etf_proxies", { value: "etf_proxies", checked: false }),
    makeEl("cb_indexes", { value: "indexes", checked: false }),
  ];

  const panel = makeEl("screenRunInspectorPanel", { classes: ["hidden"] });
  const btnBullish = makeEl("subtabScreenBullish", {
    dataset: { screentab: "bullish" },
    classes: ["subtab-btn", "active"],
  });
  const btnBearish = makeEl("subtabScreenBearish", {
    dataset: { screentab: "bearish" },
    classes: ["subtab-btn"],
  });
  const btnVolatility = makeEl("subtabScreenVolatility", {
    dataset: { screentab: "volatility" },
    classes: ["subtab-btn"],
  });
  const btnIndexes = makeEl("subtabScreenIndexes", {
    dataset: { screentab: "indexes" },
    classes: ["subtab-btn"],
  });
  const btnMacro = makeEl("subtabScreenMacro", {
    dataset: { screentab: "macro" },
    classes: ["subtab-btn", "hidden"],
  });
  panel._children = [btnBullish, btnBearish, btnVolatility, btnIndexes, btnMacro];

  const toastContainer = makeEl("toastContainer");

  const all = [
    panel,
    btnBullish,
    btnBearish,
    btnVolatility,
    btnIndexes,
    btnMacro,
    toastContainer,
    makeEl("screenInspectorTitle"),
    makeEl("screenInspectorMeta"),
    makeEl("screenInspectorTheadRow"),
    makeEl("screenInspectorTbody"),
    makeEl("screeningHistoryList"),
    makeEl("modalScreenUniverse", { value: "all" }),
    makeEl("modalScreenMinPrice", { value: "5.0" }),
    makeEl("modalScreenMinAdv", { value: "5.0" }),
    makeEl("modalScreenMaxSector", { value: "3" }),
    makeEl("modalScreenCohortFraction", { value: "0.50" }),
    makeEl("modalScreenTermAlignment", { checked: true }),
    makeEl("modalScreenSaveAll", { checked: false }),
    makeEl("modalScreenTopN", { value: "10" }),
  ];
  for (const el of all) {
    elementsById.set(el.id, el);
  }
}

resetDom();

globalThis.document = {
  getElementById: (id) => elementsById.get(id) || null,
  createElement: (tag) => makeEl(`created_${tag}`),
  querySelectorAll: (selector) => {
    if (selector === '#modalScreenUniverseCheckboxes input[name="screen_univ"]') {
      return checkboxElements;
    }
    return [];
  },
};

globalThis.window = {
  location: { origin: "http://localhost:8000" },
};

let fetchHandler = async () => ({
  ok: true,
  status: 200,
  json: async () => ({}),
});

globalThis.fetch = (url, opts) => fetchHandler(url, opts);

const { AppState } = await import("../static/js/state.js");
const {
  applyUniversePreset,
  inspectScreeningRun,
  cancelPendingScreenInspection,
  renderScreenRunInspector,
} = await import("../static/js/views/screening_inspector.js");

function resetAppState() {
  AppState.universesCatalog = null;
  AppState.activeScreenRun = null;
  AppState.activeScreenTab = "bullish";
  AppState.activeNavigationList = [];
  AppState.shortlistTickers = new Set();
  AppState.overview = { screening_history: [] };
}

// --- M35 Tests ---

test("M35: applyUniversePreset('etfs_and_indexes') selects etf_proxies and indexes from catalog", () => {
  resetDom();
  resetAppState();
  AppState.universesCatalog = {
    presets: [
      { id: "etfs_and_indexes", universes: ["etf_proxies", "indexes"] },
    ],
  };

  applyUniversePreset("etfs_and_indexes");

  const checked = checkboxElements.filter((cb) => cb.checked).map((cb) => cb.value);
  assert.deepEqual(checked, ["etf_proxies", "indexes"]);
});

test("M35: applyUniversePreset('etfs_and_indexes') fallback selects etf_proxies and indexes when catalog is unloaded", () => {
  resetDom();
  resetAppState();
  AppState.universesCatalog = null;

  applyUniversePreset("etfs_and_indexes");

  const checked = checkboxElements.filter((cb) => cb.checked).map((cb) => cb.value);
  assert.deepEqual(checked, ["etf_proxies", "indexes"]);
});

test("M35: applyUniversePreset('indexes') legacy fallback also selects etf_proxies and indexes", () => {
  resetDom();
  resetAppState();
  AppState.universesCatalog = null;

  applyUniversePreset("indexes");

  const checked = checkboxElements.filter((cb) => cb.checked).map((cb) => cb.value);
  assert.deepEqual(checked, ["etf_proxies", "indexes"]);
});

test("M35: leaving shortlist for etfs_and_indexes resets modalScreenUniverse to 'all'", () => {
  resetDom();
  resetAppState();
  const univSelect = elementsById.get("modalScreenUniverse");
  univSelect.value = "shortlist";

  applyUniversePreset("etfs_and_indexes");

  assert.equal(univSelect.value, "all");
  const checked = checkboxElements.filter((cb) => cb.checked).map((cb) => cb.value);
  assert.deepEqual(checked, ["etf_proxies", "indexes"]);
});

// --- M54 Tests ---

function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test("M54: out-of-order inspectScreeningRun aborts older request and ignores stale response", async () => {
  resetDom();
  resetAppState();

  const d1 = deferred();
  const d2 = deferred();
  const signals = [];

  fetchHandler = (url, opts) => {
    signals.push(opts?.signal);
    if (url.endsWith("/1")) return d1.promise;
    if (url.endsWith("/2")) return d2.promise;
    throw new Error("Unexpected URL " + url);
  };

  const p1 = inspectScreeningRun(1);
  const p2 = inspectScreeningRun(2);

  assert.equal(signals.length, 2);
  assert.equal(signals[0].aborted, true, "First request's AbortSignal should be aborted");
  assert.equal(signals[1].aborted, false, "Second request's AbortSignal should remain active");

  // Resolve run 2 first
  d2.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      screening_run: {
        id: 2,
        universe: "us_core",
        results: { top_bullish: [{ ticker: "MSFT", name: "Microsoft", last_close: 420 }] },
      },
    }),
  });
  await p2;

  assert.equal(AppState.activeScreenRun.id, 2);
  assert.ok(elementsById.get("screenInspectorTbody").innerHTML.includes("MSFT"));

  // Now resolve stale run 1
  d1.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      screening_run: {
        id: 1,
        universe: "all",
        results: { top_bullish: [{ ticker: "STALE", name: "Stale Corp", last_close: 10 }] },
      },
    }),
  });
  await p1;

  assert.equal(AppState.activeScreenRun.id, 2, "Stale run 1 must not overwrite run 2");
  assert.ok(elementsById.get("screenInspectorTbody").innerHTML.includes("MSFT"));
  assert.ok(!elementsById.get("screenInspectorTbody").innerHTML.includes("STALE"));
});

test("M54: superseded request errors (AbortError or generic Error) do not trigger error toast", async () => {
  resetDom();
  resetAppState();

  const d1 = deferred();
  const d2 = deferred();

  fetchHandler = (url) => {
    if (url.endsWith("/1")) return d1.promise;
    if (url.endsWith("/2")) return d2.promise;
    throw new Error("Unexpected URL " + url);
  };

  const p1 = inspectScreeningRun(1);
  const p2 = inspectScreeningRun(2);

  d1.reject(new Error("network failure"));
  await p1;

  const toastContainer = elementsById.get("toastContainer");
  assert.equal(toastContainer._children.length, 0, "Superseded error must not show toast");

  d2.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      screening_run: { id: 2, results: { top_bullish: [] } },
    }),
  });
  await p2;
  assert.equal(AppState.activeScreenRun.id, 2);
});

test("M54: active request error shows error toast", async () => {
  resetDom();
  resetAppState();

  fetchHandler = async () => {
    throw new Error("500");
  };

  await inspectScreeningRun(3);

  const toastContainer = elementsById.get("toastContainer");
  assert.equal(toastContainer._children.length, 1);
  assert.equal(toastContainer._children[0].textContent, "Could not load screening run: 500");
});

test("M54: cancelPendingScreenInspection aborts and prevents in-flight response from applying", async () => {
  resetDom();
  resetAppState();
  AppState.activeScreenRun = { id: 99, results: {} };

  const d4 = deferred();
  let capturedSignal = null;
  fetchHandler = (_url, opts) => {
    capturedSignal = opts?.signal;
    return d4.promise;
  };

  const p4 = inspectScreeningRun(4);
  cancelPendingScreenInspection();

  assert.equal(capturedSignal.aborted, true);

  d4.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      ok: true,
      screening_run: { id: 4, results: { top_bullish: [{ ticker: "LATE", last_close: 50 }] } },
    }),
  });
  await p4;

  assert.equal(AppState.activeScreenRun.id, 99, "Cancelled inspection must not overwrite activeScreenRun");
});

// --- M55 Tests ---

test("M55: falls back from hidden macro tab to bullish when run has no macro assets", () => {
  resetDom();
  resetAppState();

  AppState.activeScreenTab = "macro";
  const macroBtn = elementsById.get("subtabScreenMacro");
  const bullishBtn = elementsById.get("subtabScreenBullish");
  macroBtn.classList.remove("hidden");
  macroBtn.classList.add("active");
  bullishBtn.classList.remove("active");

  AppState.activeScreenRun = {
    id: 10,
    universe: "us_core",
    results: {
      top_bullish: [{ ticker: "AAPL", name: "Apple Inc.", last_close: 210 }],
      macro_assets: [],
    },
  };

  renderScreenRunInspector();

  assert.equal(AppState.activeScreenTab, "bullish");
  assert.equal(macroBtn.classList.contains("hidden"), true);
  assert.equal(macroBtn.classList.contains("active"), false);
  assert.equal(bullishBtn.classList.contains("active"), true);
  assert.ok(elementsById.get("screenInspectorTbody").innerHTML.includes("AAPL"));
  assert.ok(!elementsById.get("screenInspectorTbody").innerHTML.includes("No instruments in this category."));
  assert.deepEqual(AppState.activeNavigationList, ["AAPL"]);
});

test("M55: preserves macro tab when macro_assets are present", () => {
  resetDom();
  resetAppState();

  AppState.activeScreenTab = "macro";
  AppState.activeScreenRun = {
    id: 11,
    universe: "all",
    results: {
      top_bullish: [{ ticker: "AAPL", name: "Apple Inc.", last_close: 210 }],
      macro_assets: [{ ticker: "SPY", name: "SPDR S&P 500", last_close: 550 }],
    },
  };

  renderScreenRunInspector();

  const macroBtn = elementsById.get("subtabScreenMacro");
  const bullishBtn = elementsById.get("subtabScreenBullish");
  assert.equal(AppState.activeScreenTab, "macro");
  assert.equal(macroBtn.classList.contains("hidden"), false);
  assert.equal(macroBtn.classList.contains("active"), true);
  assert.equal(bullishBtn.classList.contains("active"), false);
  assert.ok(elementsById.get("screenInspectorTbody").innerHTML.includes("SPY"));
  assert.deepEqual(AppState.activeNavigationList, ["SPY"]);
});

test("M55: preserves non-macro tabs (e.g. bearish) when run has no macro assets", () => {
  resetDom();
  resetAppState();

  AppState.activeScreenTab = "bearish";
  AppState.activeScreenRun = {
    id: 12,
    universe: "us_core",
    results: {
      top_bearish: [{ ticker: "XYZ", name: "XYZ Corp", last_close: 45 }],
    },
  };

  renderScreenRunInspector();

  const bearishBtn = elementsById.get("subtabScreenBearish");
  const bullishBtn = elementsById.get("subtabScreenBullish");
  assert.equal(AppState.activeScreenTab, "bearish");
  assert.equal(bearishBtn.classList.contains("active"), true);
  assert.equal(bullishBtn.classList.contains("active"), false);
  assert.ok(elementsById.get("screenInspectorTbody").innerHTML.includes("XYZ"));
});
