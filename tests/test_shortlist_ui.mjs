import test from "node:test";
import assert from "node:assert/strict";

// ---------------------------------------------------------------------------
// Minimal DOM stub for testing H27 shortlist UI sync & filter re-render
// ---------------------------------------------------------------------------
function createClassList(el) {
  const set = new Set();
  const syncFromClassName = () => {
    set.clear();
    for (const c of String(el._className || "").split(/\s+/)) {
      if (c) set.add(c);
    }
  };
  const syncToClassName = () => {
    el._className = Array.from(set).join(" ");
  };
  return {
    add(...cls) {
      syncFromClassName();
      cls.forEach((c) => set.add(c));
      syncToClassName();
    },
    remove(...cls) {
      syncFromClassName();
      cls.forEach((c) => set.delete(c));
      syncToClassName();
    },
    toggle(c, force) {
      syncFromClassName();
      if (force === undefined) {
        if (set.has(c)) set.delete(c);
        else set.add(c);
      } else if (force) {
        set.add(c);
      } else {
        set.delete(c);
      }
      syncToClassName();
      return set.has(c);
    },
    contains(c) {
      syncFromClassName();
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
    disabled: false,
    dataset: {},
    style: {},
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
    appendChild(child) {
      this.children.push(child);
      if (this.id === "toastContainer") {
        domState.toasts.push({
          msg: child.textContent,
          isError: Boolean(child.style?.borderLeftColor),
        });
      }
      return child;
    },
    remove() {},
    addEventListener(evt, fn) {
      if (!this._listeners.has(evt)) this._listeners.set(evt, []);
      this._listeners.get(evt).push(fn);
    },
    dispatchClick(target) {
      const ev = {
        target,
        stopPropagation() {},
      };
      for (const fn of this._listeners.get("click") || []) {
        fn(ev);
      }
    },
    closest(selector) {
      if (selector === '[data-action="toggle-shortlist"]' && this.dataset.action === "toggle-shortlist") {
        return this;
      }
      return null;
    },
    querySelectorAll() {
      return [];
    },
  };
  el.classList = createClassList(el);
  return el;
}

const domState = {
  byId: new Map(),
  starButtons: [],
  badges: [],
  toasts: [],
  docListeners: new Map(),
  winListeners: new Map(),
  reset() {
    this.byId.clear();
    this.starButtons = [];
    this.badges = [];
    this.toasts = [];

    const toastContainer = createElement("div");
    toastContainer.id = "toastContainer";
    this.byId.set("toastContainer", toastContainer);

    const detailStar = createElement("span");
    detailStar.id = "detailShortlistStar";
    detailStar.textContent = "☆";
    this.byId.set("detailShortlistStar", detailStar);

    const detailBtn = createElement("button");
    detailBtn.id = "btnDetailShortlistToggle";
    this.byId.set("btnDetailShortlistToggle", detailBtn);

    const trackedTbody = createElement("tbody");
    trackedTbody.id = "trackedStocksTbody";
    this.byId.set("trackedStocksTbody", trackedTbody);

    const screenTbody = createElement("tbody");
    screenTbody.id = "screenInspectorTbody";
    this.byId.set("screenInspectorTbody", screenTbody);

    const filterBadge = createElement("span");
    filterBadge.id = "trackedFilterCountBadge";
    this.byId.set("trackedFilterCountBadge", filterBadge);
  },
  addStarButton(ticker, pinned = false) {
    const btn = createElement("button");
    btn.className = pinned ? "btn-shortlist-star is-shortlisted" : "btn-shortlist-star";
    btn.dataset = { action: "toggle-shortlist", ticker };
    btn.textContent = pinned ? "★" : "☆";
    btn.title = pinned ? `Remove ${ticker} from Shortlist` : `Add ${ticker} to Shortlist`;
    btn.setAttribute("aria-pressed", pinned ? "true" : "false");
    btn.setAttribute("aria-label", btn.title);
    this.starButtons.push(btn);
    return btn;
  },
  addBadge() {
    const b = createElement("span");
    b.className = "shortlist-count-badge";
    b.textContent = "0";
    this.badges.push(b);
    return b;
  },
};

domState.reset();

globalThis.document = {
  createElement,
  body: createElement("body"),
  getElementById(id) {
    return domState.byId.get(id) || null;
  },
  querySelector() {
    return null;
  },
  querySelectorAll(sel) {
    if (sel === '[data-action="toggle-shortlist"]') return domState.starButtons;
    if (sel === ".shortlist-count-badge") return domState.badges;
    return [];
  },
  addEventListener(evt, fn) {
    if (!domState.docListeners.has(evt)) domState.docListeners.set(evt, []);
    domState.docListeners.get(evt).push(fn);
  },
};

globalThis.window = {
  addEventListener(evt, fn) {
    if (!domState.winListeners.has(evt)) domState.winListeners.set(evt, []);
    domState.winListeners.get(evt).push(fn);
  },
};

const { AppState, toggleShortlist, syncShortlistButtonStates } = await import(
  "../static/js/state.js"
);
const { renderShortlistStar } = await import("../static/js/formatters.js");
const { renderTrackedStocksTable } = await import("../static/js/views/dashboard.js");
const { toggleCurrentStockShortlist, renderStockDetailView } = await import(
  "../static/js/views/stock_detail.js"
);
// Import main.js to verify real event delegation wiring
await import("../static/js/main.js");

function makeJsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return body;
    },
  };
}

async function flushMicrotasks(n = 10) {
  for (let i = 0; i < n; i++) {
    await Promise.resolve();
  }
}

test.beforeEach(() => {
  domState.reset();
  AppState.shortlist = [];
  AppState.shortlistTickers = new Set();
  AppState.shortlistFilterActive = false;
  AppState.currentStock = null;
  AppState.overview = null;
  AppState.activeNavigationList = [];
  AppState.activeHorizon = "2d";
  AppState.trackedViewMode = "directional";
});

// ---------------------------------------------------------------------------
// 1. Cross-view star sync on add & remove
// ---------------------------------------------------------------------------
test("toggleShortlist syncs matching star buttons across Tracked Stocks, Screen Inspector, and Stock Detail", async () => {
  const trackedNvda = domState.addStarButton("NVDA", false);
  const screenNvda = domState.addStarButton("NVDA", false);
  const trackedAapl = domState.addStarButton("AAPL", false);
  const badge = domState.addBadge();
  AppState.currentStock = { ticker: "NVDA" };

  const requests = [];
  globalThis.fetch = async (url, opts = {}) => {
    requests.push({ url, method: opts.method || "GET" });
    if (opts.method === "POST") {
      return makeJsonResponse({ ok: true, item: { ticker: "NVDA" } }, 200);
    }
    if (opts.method === "DELETE") {
      return makeJsonResponse({ ok: true }, 200);
    }
    throw new Error(`Unexpected ${opts.method} ${url}`);
  };

  // Add NVDA
  const added = await toggleShortlist("NVDA");
  assert.equal(added, true);
  assert.equal(requests[0].method, "POST");
  assert.equal(badge.textContent, 1);

  for (const btn of [trackedNvda, screenNvda]) {
    assert.equal(btn.classList.contains("is-shortlisted"), true);
    assert.equal(btn.textContent, "★");
    assert.equal(btn.title, "Remove NVDA from Shortlist");
    assert.equal(btn.getAttribute("aria-pressed"), "true");
    assert.equal(btn.getAttribute("aria-label"), "Remove NVDA from Shortlist");
    assert.equal(btn.disabled, false);
    assert.equal(btn.getAttribute("aria-busy"), "false");
  }

  const detailStar = domState.byId.get("detailShortlistStar");
  const detailBtn = domState.byId.get("btnDetailShortlistToggle");
  assert.equal(detailStar.textContent, "★");
  assert.equal(detailBtn.classList.contains("is-shortlisted"), true);
  assert.equal(detailBtn.getAttribute("aria-pressed"), "true");
  assert.equal(detailBtn.getAttribute("aria-label"), "Remove NVDA from Shortlist");

  // Unrelated AAPL button untouched
  assert.equal(trackedAapl.classList.contains("is-shortlisted"), false);
  assert.equal(trackedAapl.textContent, "☆");
  assert.equal(trackedAapl.getAttribute("aria-pressed"), "false");

  // Remove NVDA
  const afterRemove = await toggleShortlist("NVDA");
  assert.equal(afterRemove, false);
  assert.equal(requests[1].method, "DELETE");
  assert.equal(requests[1].url, "/api/shortlist/NVDA");
  assert.equal(badge.textContent, 0);

  for (const btn of [trackedNvda, screenNvda]) {
    assert.equal(btn.classList.contains("is-shortlisted"), false);
    assert.equal(btn.textContent, "☆");
    assert.equal(btn.title, "Add NVDA to Shortlist");
    assert.equal(btn.getAttribute("aria-pressed"), "false");
    assert.equal(btn.getAttribute("aria-label"), "Add NVDA to Shortlist");
  }
  assert.equal(detailStar.textContent, "☆");
  assert.equal(detailBtn.classList.contains("is-shortlisted"), false);
  assert.equal(detailBtn.getAttribute("aria-pressed"), "false");
});

// ---------------------------------------------------------------------------
// 2. API failure preserves UI state and clears busy/disabled
// ---------------------------------------------------------------------------
test("API failure preserves shortlist state, shows error toast, and re-enables buttons", async () => {
  const btn = domState.addStarButton("NVDA", false);
  const badge = domState.addBadge();

  globalThis.fetch = async () => makeJsonResponse({ ok: false, error: "DB error" }, 500);

  const res = await toggleShortlist("NVDA");
  assert.equal(res, false);
  assert.equal(AppState.shortlistTickers.has("NVDA"), false);
  assert.equal(btn.classList.contains("is-shortlisted"), false);
  assert.equal(btn.textContent, "☆");
  assert.equal(btn.disabled, false);
  assert.equal(btn.getAttribute("aria-busy"), "false");
  assert.equal(badge.textContent, "0");
  assert.ok(domState.toasts.some((t) => t.isError && t.msg.includes("DB error")));
});

// ---------------------------------------------------------------------------
// 3. Per-ticker in-flight double-click guard
// ---------------------------------------------------------------------------
test("concurrent toggleShortlist calls for the same ticker issue only one request", async () => {
  const btn = domState.addStarButton("NVDA", false);
  let resolveFetch = null;
  let fetchCount = 0;

  globalThis.fetch = () => {
    fetchCount += 1;
    return new Promise((resolve) => {
      resolveFetch = resolve;
    });
  };

  const p1 = toggleShortlist("NVDA");
  const p2 = toggleShortlist("NVDA");

  assert.equal(fetchCount, 1, "second concurrent call must be suppressed");
  assert.equal(btn.disabled, true);
  assert.equal(btn.getAttribute("aria-busy"), "true");

  // Second call returns current state immediately
  assert.equal(await p2, false);

  resolveFetch(makeJsonResponse({ ok: true, item: { ticker: "NVDA" } }, 200));
  assert.equal(await p1, true);
  assert.equal(btn.disabled, false);
  assert.equal(btn.getAttribute("aria-busy"), "false");
  assert.equal(btn.textContent, "★");
});

// ---------------------------------------------------------------------------
// 4. Active Shortlist filter re-renders Tracked Stocks on un-star via main.js
// ---------------------------------------------------------------------------
test("un-starring in Tracked Stocks or Screen Inspector re-renders Tracked Stocks when shortlistFilterActive", async () => {
  // Stub fetch for DOMContentLoaded bootstrap calls + shortlist DELETE
  globalThis.fetch = async (url, opts = {}) => {
    if (url.startsWith("/api/shortlist/") && opts.method === "DELETE") {
      return makeJsonResponse({ ok: true }, 200);
    }
    return makeJsonResponse({ ok: true, models: [], universes: [], tracked_stocks: [], shortlist: [] }, 200);
  };

  // Trigger DOMContentLoaded listeners registered by main.js on fresh tbody elements
  const domReadyListeners = domState.winListeners.get("DOMContentLoaded") || [];
  assert.ok(domReadyListeners.length > 0, "main.js must register a DOMContentLoaded listener");
  for (const fn of domReadyListeners) {
    await fn();
  }
  await flushMicrotasks();

  AppState.shortlistFilterActive = true;
  AppState.shortlistTickers = new Set(["NVDA", "AAPL"]);
  AppState.overview = {
    tracked_stocks: [
      {
        ticker: "NVDA",
        name: "NVIDIA",
        sector: "Tech",
        universe: "nasdaq100",
        latest_anchor_date: "2026-03-01",
        latest_anchor_close: 120,
        latest_summary: { cum2d_ret_50: 0.02 },
      },
      {
        ticker: "AAPL",
        name: "Apple",
        sector: "Tech",
        universe: "nasdaq100",
        latest_anchor_date: "2026-03-01",
        latest_anchor_close: 200,
        latest_summary: { cum2d_ret_50: 0.01 },
      },
    ],
  };

  renderTrackedStocksTable();
  assert.deepEqual(AppState.activeNavigationList, ["NVDA", "AAPL"]);

  // Click NVDA star in Tracked Stocks tbody
  const nvdaBtn = domState.addStarButton("NVDA", true);
  domState.byId.get("trackedStocksTbody").dispatchClick(nvdaBtn);
  await flushMicrotasks();

  assert.equal(AppState.shortlistTickers.has("NVDA"), false);
  assert.deepEqual(AppState.activeNavigationList, ["AAPL"]);
  assert.ok(!domState.byId.get("trackedStocksTbody").innerHTML.includes('data-ticker="NVDA"'));

  // Click AAPL star in Screen Inspector tbody
  const aaplBtn = domState.addStarButton("AAPL", true);
  domState.byId.get("screenInspectorTbody").dispatchClick(aaplBtn);
  await flushMicrotasks();

  assert.equal(AppState.shortlistTickers.has("AAPL"), false);
  assert.deepEqual(AppState.activeNavigationList, []);
  assert.ok(domState.byId.get("trackedStocksTbody").innerHTML.includes("No tracked stocks match"));
});

// ---------------------------------------------------------------------------
// 5. renderShortlistStar markup parity & dashboard.js no-double-escape (C-8)
// ---------------------------------------------------------------------------
test("renderShortlistStar emits aria-pressed/aria-label and dashboard.js avoids double-escaping", () => {
  const pinnedHtml = renderShortlistStar("NVDA", true);
  assert.ok(pinnedHtml.includes("is-shortlisted"));
  assert.ok(pinnedHtml.includes('aria-pressed="true"'));
  assert.ok(pinnedHtml.includes('aria-label="Remove NVDA from Shortlist"'));
  assert.ok(pinnedHtml.includes('title="Remove NVDA from Shortlist"'));
  assert.ok(pinnedHtml.includes(">★</button>"));

  const unpinnedHtml = renderShortlistStar("NVDA", false);
  assert.ok(!unpinnedHtml.includes("is-shortlisted"));
  assert.ok(unpinnedHtml.includes('aria-pressed="false"'));
  assert.ok(unpinnedHtml.includes('aria-label="Add NVDA to Shortlist"'));
  assert.ok(unpinnedHtml.includes('title="Add NVDA to Shortlist"'));
  assert.ok(unpinnedHtml.includes(">☆</button>"));

  // Dashboard Tracked Stocks row does not double-escape AT&T
  AppState.overview = {
    tracked_stocks: [
      {
        ticker: "AT&T",
        name: "AT&T Inc.",
        sector: "Telecom",
        universe: "sp500",
        latest_anchor_date: "2026-03-01",
        latest_anchor_close: 20,
        latest_summary: { cum2d_ret_50: 0.01 },
      },
    ],
  };
  renderTrackedStocksTable();
  const html = domState.byId.get("trackedStocksTbody").innerHTML;
  assert.ok(html.includes('data-ticker="AT&amp;T"'));
  assert.ok(!html.includes("AT&amp;amp;T"));
});

// ---------------------------------------------------------------------------
// 6. Stock Detail toggle & render sync aria attributes cleanly
// ---------------------------------------------------------------------------
test("stock_detail.js syncs detail shortlist button aria attributes without full chart re-render", async () => {
  AppState.currentStock = { ticker: "MSFT", latest_bar: { close: 410 } };
  renderStockDetailView();

  const detailBtn = domState.byId.get("btnDetailShortlistToggle");
  const detailStar = domState.byId.get("detailShortlistStar");
  assert.equal(detailStar.textContent, "☆");
  assert.equal(detailBtn.getAttribute("aria-pressed"), "false");
  assert.equal(detailBtn.getAttribute("aria-label"), "Add MSFT to Shortlist");

  globalThis.fetch = async () => makeJsonResponse({ ok: true, item: { ticker: "MSFT" } }, 200);
  await toggleCurrentStockShortlist();

  assert.equal(detailStar.textContent, "★");
  assert.equal(detailBtn.classList.contains("is-shortlisted"), true);
  assert.equal(detailBtn.getAttribute("aria-pressed"), "true");
  assert.equal(detailBtn.getAttribute("aria-label"), "Remove MSFT from Shortlist");

  // Full syncShortlistButtonStates(null) also works
  AppState.shortlistTickers.delete("MSFT");
  syncShortlistButtonStates();
  assert.equal(detailStar.textContent, "☆");
  assert.equal(detailBtn.getAttribute("aria-pressed"), "false");
});

// ---------------------------------------------------------------------------
// 7. M42: toggleShortlist anchor_price payload normalization (no null -> 0)
// ---------------------------------------------------------------------------
test("M42: toggleShortlist normalizes null/empty/non-finite anchor_price to null and preserves finite numbers", async () => {
  const capturedPayloads = [];
  globalThis.fetch = async (url, opts = {}) => {
    if (opts.method === "POST" && url === "/api/shortlist") {
      const parsed = JSON.parse(opts.body);
      capturedPayloads.push(parsed);
      return makeJsonResponse({ ok: true, item: parsed }, 200);
    }
    throw new Error(`Unexpected ${opts.method} ${url}`);
  };

  await toggleShortlist("NVDA", { anchor_price: null });
  await toggleShortlist("AAPL", { anchor_price: "" });
  await toggleShortlist("META", { anchor_price: "   " });
  await toggleShortlist("AMZN", { anchor_price: "abc" });
  await toggleShortlist("NFLX", { anchor_price: Number.NaN });
  await toggleShortlist("TSLA", { anchor_price: Number.POSITIVE_INFINITY });
  await toggleShortlist("MSFT", { anchor_price: 412.25 });
  await toggleShortlist("ORCL", { anchor_price: "412.25" });
  await toggleShortlist("GOOG");

  assert.deepEqual(
    capturedPayloads.map((p) => [p.ticker, p.anchor_price]),
    [
      ["NVDA", null],
      ["AAPL", null],
      ["META", null],
      ["AMZN", null],
      ["NFLX", null],
      ["TSLA", null],
      ["MSFT", 412.25],
      ["ORCL", 412.25],
      ["GOOG", null],
    ]
  );
});

// ---------------------------------------------------------------------------
// 8. M56: AppState.navigationSeq initializes to 0
// ---------------------------------------------------------------------------
test("M56: AppState.navigationSeq is initialized as a numeric counter", () => {
  assert.equal(AppState.navigationSeq, 0);
});
