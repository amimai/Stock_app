import test from "node:test";
import assert from "node:assert/strict";

// Minimal DOM & window stubs required before importing main.js
function createClassList(initial = []) {
  const set = new Set(initial);
  return {
    add: (...cls) => cls.forEach((c) => set.add(c)),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    toggle: (c, force) => (force === undefined ? (set.has(c) ? set.delete(c) : set.add(c)) : force ? set.add(c) : set.delete(c)),
    contains: (c) => set.has(c),
  };
}

function createElement(id = "") {
  const listeners = new Map();
  return {
    id,
    value: "",
    checked: false,
    textContent: "",
    innerHTML: "",
    style: {},
    dataset: {},
    classList: createClassList(),
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatch(type, event) {
      for (const fn of listeners.get(type) || []) {
        fn(event);
      }
    },
    querySelector: () => null,
    querySelectorAll: () => [],
    closest: () => null,
    focus: () => {},
  };
}

const elements = new Map();
const getEl = (id) => {
  if (!elements.has(id)) elements.set(id, createElement(id));
  return elements.get(id);
};

// Pre-create key elements used by showView & ensemble builder
for (const id of [
  "dashboardView",
  "modelRunsView",
  "stockDetailView",
  "btnNavDashboard",
  "btnNavModelRuns",
  "ensembleMembersPills",
]) {
  getEl(id);
}

const windowListeners = new Map();
globalThis.window = {
  addEventListener(type, fn) {
    if (!windowListeners.has(type)) windowListeners.set(type, []);
    windowListeners.get(type).push(fn);
  },
  StockAppCharts: {},
};

globalThis.document = {
  getElementById: (id) => elements.get(id) || null,
  querySelectorAll: () => [],
  addEventListener: () => {},
  createElement: (tag) => createElement(tag),
  body: { appendChild: () => {} },
};

// Mock fetch so background loadOverview() / loadModels() calls in showView() do not fail
globalThis.fetch = async () => ({
  ok: true,
  status: 200,
  json: async () => ({
    ok: true,
    tracked_stocks: [],
    screening_runs: [],
    predictions: [],
    models: [],
    active_model_run_id: "default",
    shortlist: [],
    universes: [],
    tickers: [],
  }),
});

const { AppState } = await import("../static/js/state.js");
const { showView } = await import("../static/js/main.js");

test("M56: showView increments AppState.navigationSeq on every view transition", () => {
  const startSeq = AppState.navigationSeq;

  showView("model_runs");
  assert.equal(AppState.view, "model_runs");
  assert.equal(AppState.navigationSeq, startSeq + 1);
  assert.equal(getEl("modelRunsView").classList.contains("hidden"), false);
  assert.equal(getEl("dashboardView").classList.contains("hidden"), true);
  assert.equal(getEl("stockDetailView").classList.contains("hidden"), true);
  assert.equal(getEl("btnNavModelRuns").classList.contains("active"), true);
  assert.equal(getEl("btnNavDashboard").classList.contains("active"), false);

  showView("dashboard");
  assert.equal(AppState.view, "dashboard");
  assert.equal(AppState.navigationSeq, startSeq + 2);
  assert.equal(getEl("dashboardView").classList.contains("hidden"), false);
  assert.equal(getEl("modelRunsView").classList.contains("hidden"), true);
  assert.equal(getEl("btnNavDashboard").classList.contains("active"), true);
  assert.equal(getEl("btnNavModelRuns").classList.contains("active"), false);

  showView("stock");
  assert.equal(AppState.view, "stock");
  assert.equal(AppState.navigationSeq, startSeq + 3);
  assert.equal(getEl("stockDetailView").classList.contains("hidden"), false);
  assert.equal(getEl("dashboardView").classList.contains("hidden"), true);
  assert.equal(getEl("modelRunsView").classList.contains("hidden"), true);
});

test("M48: main.js wires #ensembleMembersPills unselect-model click to toggleModelSelection(runId, false)", async () => {
  // Trigger DOMContentLoaded handlers to bind event listeners in main.js
  for (const fn of windowListeners.get("DOMContentLoaded") || []) {
    await fn();
  }

  AppState.selectedLeaderboardRunIds = new Set(["run_alpha", "run_beta"]);
  const pillsEl = getEl("ensembleMembersPills");

  let stopped = false;
  const fakeBtn = { dataset: { runId: "run_alpha" } };
  pillsEl.dispatch("click", {
    target: {
      closest: (sel) => (sel === '[data-action="unselect-model"]' ? fakeBtn : null),
    },
    stopPropagation: () => {
      stopped = true;
    },
  });

  assert.equal(stopped, true);
  assert.equal(AppState.selectedLeaderboardRunIds.has("run_alpha"), false);
  assert.equal(AppState.selectedLeaderboardRunIds.has("run_beta"), true);
});
