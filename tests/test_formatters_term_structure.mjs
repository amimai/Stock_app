import test from "node:test";
import assert from "node:assert/strict";

// ---------------------------------------------------------------------------
// Minimal DOM stub for testing formatters.js & screening_inspector.js
// ---------------------------------------------------------------------------
function createClassList(el) {
  const set = new Set();
  return {
    add(...cls) {
      cls.forEach((c) => set.add(c));
      el.className = Array.from(set).join(" ");
    },
    remove(...cls) {
      cls.forEach((c) => set.delete(c));
      el.className = Array.from(set).join(" ");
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
      el.className = Array.from(set).join(" ");
      return set.has(c);
    },
    contains(c) {
      return set.has(c);
    },
  };
}

function makeEl(id = "") {
  const el = {
    id,
    className: "",
    innerHTML: "",
    textContent: "",
    value: "",
    checked: false,
    disabled: false,
    dataset: {},
    style: {},
    children: [],
    appendChild(child) {
      this.children.push(child);
      return child;
    },
    remove() {},
    addEventListener() {},
    querySelectorAll() {
      return [];
    },
  };
  el.classList = createClassList(el);
  return el;
}

const elements = new Map();
function resetDom() {
  elements.clear();
  for (const id of [
    "screenRunInspectorPanel",
    "subtabScreenMacro",
    "screenInspectorTitle",
    "screenInspectorMeta",
    "screenInspectorTheadRow",
    "screenInspectorTbody",
    "toastContainer",
    "btnSubmitScreenModal",
    "screenModal",
    "modalScreenUniverse",
    "modalScreenTopN",
    "modalScreenMinPrice",
    "modalScreenMinAdv",
    "modalScreenRankingMode",
    "modalScreenHorizon",
    "modalScreenNumPasses",
    "modalScreenCohortFraction",
    "modalScreenMaxSector",
    "modalScreenTermAlignment",
    "modalScreenSaveAll",
    "modalScreenRefreshData",
    "modalScreenAllowPartialDaily",
    "modalScreenModel",
  ]) {
    elements.set(id, makeEl(id));
  }
}

resetDom();

globalThis.document = {
  createElement: (tag) => makeEl(tag),
  getElementById: (id) => elements.get(id) || null,
  querySelectorAll: () => [],
};

const { fmtTermStructure } = await import("../static/js/formatters.js");
const { AppState } = await import("../static/js/state.js");
const { renderScreenRunInspector, submitScreenModal } = await import(
  "../static/js/views/screening_inspector.js"
);

test.beforeEach(() => {
  resetDom();
  AppState.activeScreenRun = null;
  AppState.activeScreenTab = "bullish";
  AppState.shortlistTickers = new Set();
});

// ---------------------------------------------------------------------------
// H2: fmtTermStructure unit tests
// ---------------------------------------------------------------------------
test("fmtTermStructure handles directional strings, case/whitespace, booleans, and invalid values", () => {
  const bull = fmtTermStructure("bull_aligned");
  assert.ok(bull.includes("badge-bullish"));
  assert.ok(bull.includes("↑ Bull Aligned"));

  const bear = fmtTermStructure("bear_aligned");
  assert.ok(bear.includes("badge-bearish"));
  assert.ok(bear.includes("↓ Bear Aligned"));
  assert.ok(!bear.includes("badge-bullish"));

  const mixed = fmtTermStructure("mixed");
  assert.ok(mixed.includes("badge-muted"));
  assert.ok(mixed.includes("Mixed"));

  // Case and whitespace tolerance
  assert.ok(fmtTermStructure(" BULL_ALIGNED ").includes("↑ Bull Aligned"));
  assert.ok(fmtTermStructure("Bear_Aligned").includes("↓ Bear Aligned"));
  assert.ok(fmtTermStructure("MIXED").includes("Mixed"));

  // Legacy boolean / numeric compatibility
  assert.ok(fmtTermStructure(true).includes("badge-bullish"));
  assert.ok(fmtTermStructure(true).includes("↑ Aligned"));
  assert.ok(fmtTermStructure(1).includes("↑ Aligned"));
  assert.ok(fmtTermStructure(false).includes("badge-muted"));
  assert.ok(fmtTermStructure(false).includes("Mixed"));
  assert.ok(fmtTermStructure(0).includes("Mixed"));

  // Missing / unknown / XSS payloads -> exact muted placeholder
  const fallback = '<span class="text-muted">--</span>';
  for (const bad of [null, undefined, "", NaN, 2, "unknown", "<script>alert(1)</script>"]) {
    assert.equal(fmtTermStructure(bad), fallback);
  }
});

// ---------------------------------------------------------------------------
// H2 + H3: renderScreenRunInspector integration tests
// ---------------------------------------------------------------------------
test("renderScreenRunInspector renders directional term badges and escapes metadata once", () => {
  AppState.activeScreenTab = "bullish";
  AppState.activeScreenRun = {
    id: 42,
    universe: "sp500",
    created_at: "2026-03-01",
    horizon_unit: 'd<img src=x onerror="alert(1)">',
    milestones: [1, 2, 5],
    num_passes: 3,
    results: {
      top_bullish: [
        {
          ticker: "AAPL",
          name: "Apple Inc.",
          last_close: 200,
          term_aligned: "bull_aligned",
          aligned: true,
          hits: "2<b>",
          appearances: "3",
        },
        {
          ticker: "XYZ",
          name: "Bear Corp",
          last_close: 50,
          term_aligned: "bear_aligned",
          aligned: true,
        },
        {
          ticker: "MSFT",
          name: "Microsoft",
          last_close: 400,
          aligned: false,
        },
        {
          ticker: "AT&T",
          name: "AT&T Inc.",
          last_close: 20,
        },
      ],
    },
  };

  renderScreenRunInspector();

  const thead = elements.get("screenInspectorTheadRow").innerHTML;
  const tbody = elements.get("screenInspectorTbody").innerHTML;

  // H3: horizon_unit escaped in theadRow
  assert.ok(!thead.includes("<img"), "raw <img tag must not appear in theadRow");
  assert.ok(thead.includes("&lt;img"), "escaped horizon_unit must appear in theadRow");

  // H3: hits escaped and AT&T not double-escaped in renderShortlistStar
  assert.ok(!tbody.includes("<b>"), "raw <b> in hits must be escaped");
  assert.ok(tbody.includes('data-ticker="AT&amp;T"'), "AT&T should be escaped once");
  assert.ok(!tbody.includes("AT&amp;amp;T"), "AT&T must not be double-escaped");

  // H2: directional term alignment badges
  assert.ok(tbody.includes("↑ Bull Aligned"), "bull_aligned row should render Bull Aligned");
  assert.ok(tbody.includes("↓ Bear Aligned"), "bear_aligned row should render Bear Aligned");
  assert.ok(tbody.includes(">Mixed<"), "aligned: false row should render Mixed");
  assert.ok(tbody.includes('<span class="text-muted">--</span>'), "row without term keys renders --");

  // Volatility tab also escapes horizon_unit and avoids double-escaping ticker
  AppState.activeScreenTab = "volatility";
  AppState.activeScreenRun.results.top_volatility = [
    { ticker: "AT&T", name: "AT&T Inc.", last_close: 20, volatility_spread: 0.05 },
  ];
  renderScreenRunInspector();
  const volThead = elements.get("screenInspectorTheadRow").innerHTML;
  const volTbody = elements.get("screenInspectorTbody").innerHTML;
  assert.ok(!volThead.includes("<img"));
  assert.ok(volThead.includes("&lt;img"));
  assert.ok(volTbody.includes('data-ticker="AT&amp;T"'));
  assert.ok(!volTbody.includes("AT&amp;amp;T"));
});

// ---------------------------------------------------------------------------
// H1: submitScreenModal sends null for "auto" and preserves explicit horizons
// ---------------------------------------------------------------------------
test("submitScreenModal converts 'auto' target_horizon to null and preserves '5d'", async () => {
  const capturedPayloads = [];
  globalThis.fetch = async (url, opts = {}) => {
    if (url === "/api/screen") {
      capturedPayloads.push(JSON.parse(opts.body));
      return {
        ok: true,
        status: 200,
        async json() {
          return { ok: true, screening_run: { id: 1, total_screened: 5, duration_sec: 1 } };
        },
      };
    }
    return {
      ok: true,
      status: 200,
      async json() {
        return { ok: true, status: {}, counts: {}, tracked_stocks: [], shortlist: [] };
      },
    };
  };

  elements.get("modalScreenUniverse").value = "all";
  elements.get("modalScreenHorizon").value = "auto";
  await submitScreenModal();

  elements.get("modalScreenHorizon").value = "5d";
  await submitScreenModal();

  assert.equal(capturedPayloads.length, 2);
  assert.equal(capturedPayloads[0].target_horizon, null);
  assert.equal(capturedPayloads[1].target_horizon, "5d");
});
