import test from "node:test";
import assert from "node:assert/strict";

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

function makeEl(id, { dataset = {}, classes = [] } = {}) {
  return {
    id,
    dataset: { ...dataset },
    classList: makeClassList(classes),
    innerHTML: "",
    textContent: "",
    _children: [],
    querySelectorAll(selector) {
      if (selector === ".subtab-btn") {
        return this._children.filter((c) => c.classList.contains("subtab-btn"));
      }
      return [];
    },
  };
}

let elementsById = new Map();

function resetDom() {
  elementsById = new Map();
  const panel = makeEl("screenRunInspectorPanel", { classes: ["hidden"] });
  const btnBullish = makeEl("subtabScreenBullish", {
    dataset: { screentab: "bullish" },
    classes: ["subtab-btn", "active"],
  });
  const btnVolatility = makeEl("subtabScreenVolatility", {
    dataset: { screentab: "volatility" },
    classes: ["subtab-btn"],
  });
  const btnMacro = makeEl("subtabScreenMacro", {
    dataset: { screentab: "macro" },
    classes: ["subtab-btn", "hidden"],
  });
  panel._children = [btnBullish, btnVolatility, btnMacro];

  const all = [
    panel,
    btnBullish,
    btnVolatility,
    btnMacro,
    makeEl("screenInspectorTitle"),
    makeEl("screenInspectorMeta"),
    makeEl("screenInspectorTheadRow"),
    makeEl("screenInspectorTbody"),
  ];
  for (const el of all) {
    elementsById.set(el.id, el);
  }
}

resetDom();

globalThis.document = {
  getElementById: (id) => elementsById.get(id) || null,
  createElement: (tag) => makeEl(`created_${tag}`),
  querySelectorAll: () => [],
};

globalThis.window = {
  location: { origin: "http://localhost:8000" },
};

const { AppState } = await import("../static/js/state.js");
const { renderScreenRunInspector } = await import("../static/js/views/screening_inspector.js");

function resetAppState() {
  AppState.activeScreenRun = null;
  AppState.activeScreenTab = "bullish";
  AppState.activeNavigationList = [];
  AppState.shortlistTickers = new Set();
}

test("L17: reads ranking_mode from run.results.ranking_mode when run.ranking_mode is absent", () => {
  resetDom();
  resetAppState();

  AppState.activeScreenRun = {
    id: 1,
    universe: "sp500",
    created_at: "2026-01-01",
    total_screened: 10,
    total_candidates: 20,
    duration_sec: 1.2,
    results: {
      ranking_mode: "cone_sharpe",
      top_bullish: [],
    },
  };

  renderScreenRunInspector();

  const metaText = elementsById.get("screenInspectorMeta").textContent;
  assert.ok(
    metaText.includes("• Objective: CONE_SHARPE"),
    `Expected objective in meta text, got: ${metaText}`
  );
});

test("L17: prefers top-level run.ranking_mode when present", () => {
  resetDom();
  resetAppState();

  AppState.activeScreenRun = {
    id: 2,
    universe: "us_core",
    created_at: "2026-01-02",
    ranking_mode: "win_prob",
    total_screened: 5,
    total_candidates: 10,
    duration_sec: 0.8,
    results: {
      ranking_mode: "cone_sharpe",
      top_bullish: [],
    },
  };

  renderScreenRunInspector();

  const metaText = elementsById.get("screenInspectorMeta").textContent;
  assert.ok(
    metaText.includes("• Objective: WIN_PROB"),
    `Expected top-level ranking_mode to take precedence, got: ${metaText}`
  );
});

test("L17: omits Objective cleanly when neither run.ranking_mode nor results.ranking_mode is set", () => {
  resetDom();
  resetAppState();

  AppState.activeScreenRun = {
    id: 3,
    universe: "all",
    created_at: "2026-01-03",
    total_screened: 8,
    total_candidates: 12,
    duration_sec: 0.5,
    results: {
      top_bullish: [],
    },
  };

  renderScreenRunInspector();

  const metaText = elementsById.get("screenInspectorMeta").textContent;
  assert.ok(
    !metaText.includes("Objective:"),
    `Expected Objective to be omitted, got: ${metaText}`
  );
});

test("L17: preserves H3 single-escape in renderShortlistStar for bullish and volatility tabs", () => {
  resetDom();
  resetAppState();

  const trickyTicker = 'A&B<"X">';
  AppState.activeScreenRun = {
    id: 4,
    universe: "sp500",
    results: {
      ranking_mode: "cone_sharpe",
      top_bullish: [{ ticker: trickyTicker, name: "Tricky", last_close: 100 }],
      top_volatility: [{ ticker: trickyTicker, name: "Tricky", last_close: 100, volatility_spread: 0.1 }],
    },
  };

  for (const tab of ["bullish", "volatility"]) {
    AppState.activeScreenTab = tab;
    renderScreenRunInspector();
    const html = elementsById.get("screenInspectorTbody").innerHTML;
    assert.ok(
      html.includes('data-ticker="A&amp;B&lt;&quot;X&quot;&gt;"'),
      `Expected single-escaped ticker in ${tab} tab, got: ${html}`
    );
    assert.ok(
      !html.includes("&amp;amp;"),
      `Must not double-escape ticker in ${tab} tab, got: ${html}`
    );
  }
});
