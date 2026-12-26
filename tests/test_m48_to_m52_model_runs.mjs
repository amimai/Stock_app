import test from "node:test";
import assert from "node:assert/strict";

// ---------------------------------------------------------------------------
// Minimal DOM stub for model_runs.js unit tests (M48, M49, M50, M52)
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
let checkboxElements = [];

function registerEl(id, tag = "div") {
  const el = createElement(tag);
  el.id = id;
  domById.set(id, el);
  return el;
}

function registerModelCheckbox(runId, checked = false) {
  const cb = createElement("input");
  cb.className = "chk-select-model";
  cb.dataset = { runId };
  cb.checked = checked;
  checkboxElements.push(cb);
  return cb;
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
  querySelectorAll(sel) {
    if (sel === ".chk-select-model") return checkboxElements;
    return [];
  },
  addEventListener() {},
};

globalThis.window = {
  devicePixelRatio: 1,
  addEventListener() {},
};

globalThis.confirm = () => true;

const { AppState } = await import("../static/js/state.js");
const {
  toggleModelSelection,
  selectAllModels,
  deleteEnsemble,
  retestModels,
  renderModelRunsView,
  findBestReturnHorizon,
  renderRunSubtabs,
} = await import("../static/js/views/model_runs.js");

test.beforeEach(() => {
  domById.clear();
  checkboxElements = [];
  globalThis.confirm = () => true;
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
// M48: Ensemble Builder Constituent Removal & Checkbox Sync
// ===========================================================================
test("M48: direct model removal via toggleModelSelection updates Set and checkboxes", () => {
  AppState.availableModels = [{ run_id: "m1" }, { run_id: "m2" }];
  AppState.selectedLeaderboardRunIds = new Set(["m1", "m2"]);
  const cb1 = registerModelCheckbox("m1", true);
  const cb2 = registerModelCheckbox("m2", true);
  const selectAll = registerEl("chkSelectAllModels", "input");
  selectAll.checked = true;

  toggleModelSelection("m1", false);

  assert.deepEqual(Array.from(AppState.selectedLeaderboardRunIds), ["m2"]);
  assert.equal(cb1.checked, false);
  assert.equal(cb2.checked, true);
  assert.equal(selectAll.checked, false);
});

test("M48: removing an expanded ensemble constituent replaces parent ensemble with remaining members", () => {
  AppState.availableModels = [
    { run_id: "ens_1", kind: "ensemble", members: ["m1", "m2", "m3"] },
    { run_id: "m1" },
    { run_id: "m2" },
    { run_id: "m3" },
  ];
  AppState.selectedLeaderboardRunIds = new Set(["ens_1"]);
  const cbEns = registerModelCheckbox("ens_1", true);
  const cb1 = registerModelCheckbox("m1", false);
  const cb2 = registerModelCheckbox("m2", false);
  const cb3 = registerModelCheckbox("m3", false);

  toggleModelSelection("m2", false);

  assert.equal(AppState.selectedLeaderboardRunIds.has("ens_1"), false);
  assert.equal(AppState.selectedLeaderboardRunIds.has("m1"), true);
  assert.equal(AppState.selectedLeaderboardRunIds.has("m2"), false);
  assert.equal(AppState.selectedLeaderboardRunIds.has("m3"), true);
  assert.equal(cbEns.checked, false);
  assert.equal(cb1.checked, true);
  assert.equal(cb2.checked, false);
  assert.equal(cb3.checked, true);
});

test("M48: removing a constituent from a nested ensemble preserves remaining leaf constituents", () => {
  AppState.availableModels = [
    { run_id: "ens_outer", kind: "ensemble", members: ["ens_inner", "m3"] },
    { run_id: "ens_inner", kind: "ensemble", members: ["m1", "m2"] },
    { run_id: "m1" },
    { run_id: "m2" },
    { run_id: "m3" },
  ];
  AppState.selectedLeaderboardRunIds = new Set(["ens_outer"]);

  toggleModelSelection("m1", false);

  assert.deepEqual(Array.from(AppState.selectedLeaderboardRunIds).sort(), ["m2", "m3"]);
});

test("M48: combined direct + ensemble selection removes constituent cleanly", () => {
  AppState.availableModels = [
    { run_id: "ens_1", kind: "ensemble", members: ["m1", "m2"] },
    { run_id: "m1" },
    { run_id: "m2" },
  ];
  AppState.selectedLeaderboardRunIds = new Set(["ens_1", "m1"]);

  toggleModelSelection("m1", false);

  assert.deepEqual(Array.from(AppState.selectedLeaderboardRunIds), ["m2"]);
});

test("M48: selectAllModels syncs #chkSelectAllModels and row checkboxes", () => {
  AppState.availableModels = [{ run_id: "m1" }, { run_id: "m2" }];
  const cb1 = registerModelCheckbox("m1", false);
  const cb2 = registerModelCheckbox("m2", false);
  const selectAll = registerEl("chkSelectAllModels", "input");

  selectAllModels(true);
  assert.equal(selectAll.checked, true);
  assert.equal(cb1.checked, true);
  assert.equal(cb2.checked, true);

  toggleModelSelection("m1", false);
  assert.equal(selectAll.checked, false);
  assert.equal(cb1.checked, false);
  assert.equal(cb2.checked, true);
});

// ===========================================================================
// M49: Deleting Selected Ensemble Clears Stale selectedLeaderboardRunId
// ===========================================================================
test("M49: deleting currently selected ensemble falls back to remaining model and never fetches deleted ensemble", async () => {
  registerEl("modelRunsLeaderboardTbody", "tbody");
  registerEl("modelRunsLeaderboardTheadRow", "tr");

  AppState.availableModels = [
    { run_id: "ens_1", kind: "ensemble" },
    { run_id: "run_a" },
  ];
  AppState.activeModelRunId = "run_a";
  AppState.selectedLeaderboardRunId = "ens_1";
  AppState.selectedLeaderboardRunIds = new Set(["ens_1"]);
  AppState.selectedModelDetail = { run_id: "ens_1" };

  const fetchedUrls = [];
  globalThis.fetch = async (url, opts = {}) => {
    fetchedUrls.push(`${opts.method || "GET"} ${url}`);
    if (url === "/api/ensembles/ens_1" && opts.method === "DELETE") {
      return { ok: true, status: 200, json: async () => ({ ok: true, status: "deleted" }) };
    }
    if (url === "/api/models") {
      return {
        ok: true,
        status: 200,
        json: async () => ({ ok: true, models: [{ run_id: "run_a" }], active_run_id: "run_a" }),
      };
    }
    if (url === "/api/models/run_a") {
      return { ok: true, status: 200, json: async () => ({ ok: true, run_id: "run_a", exists: true, summary: {} }) };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, tracked_stocks: [], screening_runs: [] }) };
  };

  await deleteEnsemble("ens_1");

  assert.equal(AppState.selectedLeaderboardRunId, "run_a");
  assert.equal(AppState.selectedLeaderboardRunIds.has("ens_1"), false);
  assert.ok(fetchedUrls.includes("GET /api/models/run_a"), `Expected /api/models/run_a in ${fetchedUrls}`);
  assert.ok(!fetchedUrls.includes("GET /api/models/ens_1"), `Must not fetch deleted /api/models/ens_1: ${fetchedUrls}`);
});

test("M49: renderModelRunsView falls back to models[0] when both selected and active run_id are stale", () => {
  registerEl("modelRunsLeaderboardTbody", "tbody");
  registerEl("modelRunsLeaderboardTheadRow", "tr");

  AppState.availableModels = [{ run_id: "run_a" }];
  AppState.activeModelRunId = "ens_1";
  AppState.selectedLeaderboardRunId = "ens_1";

  const fetchedUrls = [];
  globalThis.fetch = async (url) => {
    fetchedUrls.push(url);
    return { ok: true, status: 200, json: async () => ({ ok: true, run_id: "run_a", summary: {} }) };
  };

  renderModelRunsView();

  assert.equal(AppState.selectedLeaderboardRunId, "run_a");
  assert.ok(fetchedUrls.includes("/api/models/run_a"));
  assert.ok(!fetchedUrls.includes("/api/models/ens_1"));
});

test("M49: renderModelRunsView clears selection when models list becomes empty", () => {
  registerEl("modelRunsLeaderboardTbody", "tbody");
  registerEl("modelRunsLeaderboardTheadRow", "tr");

  AppState.availableModels = [];
  AppState.selectedLeaderboardRunId = "ens_1";
  AppState.selectedModelDetail = { run_id: "ens_1" };

  let fetchCalled = false;
  globalThis.fetch = async () => {
    fetchCalled = true;
    return { ok: true, status: 200, json: async () => ({}) };
  };

  renderModelRunsView();

  assert.equal(AppState.selectedLeaderboardRunId, null);
  assert.equal(AppState.selectedModelDetail, null);
  assert.equal(fetchCalled, false);
});

test("M49: deleting a non-selected ensemble preserves selectedLeaderboardRunId", async () => {
  registerEl("modelRunsLeaderboardTbody", "tbody");
  registerEl("modelRunsLeaderboardTheadRow", "tr");

  AppState.availableModels = [
    { run_id: "ens_1", kind: "ensemble" },
    { run_id: "run_a" },
  ];
  AppState.activeModelRunId = "run_a";
  AppState.selectedLeaderboardRunId = "run_a";

  globalThis.fetch = async (url, opts = {}) => {
    if (url === "/api/ensembles/ens_1" && opts.method === "DELETE") {
      return { ok: true, status: 200, json: async () => ({ ok: true, status: "deleted" }) };
    }
    if (url === "/api/models") {
      return {
        ok: true,
        status: 200,
        json: async () => ({ ok: true, models: [{ run_id: "run_a" }], active_run_id: "run_a" }),
      };
    }
    return { ok: true, status: 200, json: async () => ({ ok: true, run_id: "run_a", summary: {}, tracked_stocks: [] }) };
  };

  await deleteEnsemble("ens_1");
  assert.equal(AppState.selectedLeaderboardRunId, "run_a");
});

// ===========================================================================
// M50: Guard retestModels([]) Against Triggering /api/backtest/retest-all
// ===========================================================================
test("M50: retestModels([]) and blank-only arrays return early without calling any API", async () => {
  const toastContainer = registerEl("toastContainer", "div");
  const calls = [];
  globalThis.fetch = async (url, opts = {}) => {
    calls.push({ url, opts });
    return { ok: true, status: 200, json: async () => ({ ok: true }) };
  };

  await retestModels([]);
  assert.equal(calls.length, 0);
  assert.equal(toastContainer.children.length, 1);
  assert.match(toastContainer.children[0].textContent, /select at least one model/i);

  toastContainer.children = [];
  await retestModels(["", "   ", null, undefined]);
  assert.equal(calls.length, 0);
  assert.equal(toastContainer.children.length, 1);
  assert.match(toastContainer.children[0].textContent, /select at least one model/i);
});

test("M50: retestModels(['run_a', 'run_b']) POSTs to /api/backtest/run with force_recompute: false", async () => {
  const calls = [];
  globalThis.fetch = async (url, opts = {}) => {
    calls.push({ url, method: opts.method || "GET", body: opts.body ? JSON.parse(opts.body) : null });
    return { ok: true, status: 200, json: async () => ({ ok: true, status: "completed", models: [], tracked_stocks: [] }) };
  };

  await retestModels(["run_a", " run_b "]);

  const runCall = calls.find((c) => c.url === "/api/backtest/run");
  assert.ok(runCall, "Should POST to /api/backtest/run");
  assert.deepEqual(runCall.body.run_ids, ["run_a", "run_b"]);
  assert.equal(runCall.body.force_recompute, false);
  assert.equal(
    calls.some((c) => c.url === "/api/backtest/retest-all"),
    false
  );
});

test("M50: retestModels(null) and retestModels() POST to /api/backtest/retest-all with force_recompute: true", async () => {
  const calls = [];
  globalThis.fetch = async (url, opts = {}) => {
    calls.push({ url, method: opts.method || "GET", body: opts.body ? JSON.parse(opts.body) : null });
    return { ok: true, status: 200, json: async () => ({ ok: true, status: "completed", models: [], tracked_stocks: [] }) };
  };

  await retestModels(null);
  await retestModels();

  const retestAllCalls = calls.filter((c) => c.url === "/api/backtest/retest-all");
  assert.equal(retestAllCalls.length, 2);
  assert.equal(retestAllCalls[0].body.force_recompute, true);
  assert.equal(retestAllCalls[1].body.force_recompute, true);
});

// ===========================================================================
// M52: bestH ("Best Return" badge) aligns with rootCurves.per_horizon[k][topKKey]
// ===========================================================================
test("M52: findBestReturnHorizon handles curve-only returns, tranche toggles, overrides, fallbacks, and negative/empty values", () => {
  // 1. Curve-only returns
  assert.equal(
    findBestReturnHorizon(["1d", "5d"], {
      btHorizons: {},
      perHorizon: {},
      rootCurves: {
        per_horizon: {
          "1d": { top5: { actual_return: 0.02 } },
          "5d": { top5: { actual_return: 0.07 } },
        },
      },
      topKKey: "top5",
    }),
    "5d"
  );

  // 2. Tranche toggle (top5 vs top10)
  const trancheCurves = {
    per_horizon: {
      "1d": { top5: { actual_return: 0.09 }, top10: { actual_return: 0.01 } },
      "2d": { top5: { actual_return: 0.03 }, top10: { actual_return: 0.06 } },
    },
  };
  assert.equal(findBestReturnHorizon(["1d", "2d"], { rootCurves: trancheCurves, topKKey: "top5" }), "1d");
  assert.equal(findBestReturnHorizon(["1d", "2d"], { rootCurves: trancheCurves, topKKey: "top10" }), "2d");

  // 3. Override precedence (rootCurves overrides stale btHorizons)
  assert.equal(
    findBestReturnHorizon(["1d", "2d"], {
      btHorizons: { "1d": { actual_return: 0.2 } },
      rootCurves: {
        per_horizon: {
          "1d": { top5: { actual_return: 0.01 } },
          "2d": { top5: { actual_return: 0.05 } },
        },
      },
      topKKey: "top5",
    }),
    "2d"
  );

  // 4. Fallback when btHorizons[k] lacks actual_return
  assert.equal(
    findBestReturnHorizon(["1d", "2d"], {
      btHorizons: { "1d": { actual_return: 0.03 }, "2d": { active_days: 10 } },
      perHorizon: { "2d": { backtest_actual_return: 0.09 } },
      topKKey: "top5",
    }),
    "2d"
  );

  // 5. Negative returns & empty/null values ("" must not coerce to 0 and beat -0.01)
  assert.equal(
    findBestReturnHorizon(["1d", "2d", "5d", "20d"], {
      btHorizons: {
        "1d": { actual_return: -0.05 },
        "2d": { actual_return: "" },
        "5d": { actual_return: -0.01 },
        "20d": { actual_return: null },
      },
      topKKey: "top5",
    }),
    "5d"
  );
});

test("M52: renderRunSubtabs renders Best Return badge on the horizon winning in rootCurves.per_horizon[k][topKKey]", () => {
  const btSummary = registerEl("runBacktestSummarySection", "div");
  AppState.detailTopK = "top10";

  renderRunSubtabs({
    run_id: "run_m52",
    evaluations_history: [
      {
        id: 1,
        screen_mode: "single",
        metrics: {
          actual_return: 0.05,
          horizons: {
            "1d": { actual_return: 0.25 },
            "2d": { actual_return: 0.01 },
          },
        },
        equity_curves: {
          per_horizon: {
            "1d": { top10: { actual_return: 0.01 } },
            "2d": { top10: { actual_return: 0.08 } },
          },
        },
      },
    ],
    summary: {
      test_evaluation: {
        per_horizon: {
          "1d": { actual_return: 0.01 },
          "2d": { actual_return: 0.02 },
        },
      },
    },
  });

  assert.ok(
    btSummary.innerHTML.includes('<strong>2d Horizon</strong> <span class="badge badge-champion">Best Return</span>'),
    `Expected Best Return badge on 2d Horizon, got:\n${btSummary.innerHTML}`
  );
  assert.ok(
    !btSummary.innerHTML.includes('<strong>1d Horizon</strong> <span class="badge badge-champion">Best Return</span>'),
    "1d Horizon must not have Best Return badge when top10 curve return is lower"
  );
});
