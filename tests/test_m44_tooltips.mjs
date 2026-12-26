import test from "node:test";
import assert from "node:assert/strict";

class FakeClassList {
  constructor(initial = []) {
    this._set = new Set(initial);
  }
  add(...names) {
    for (const n of names) this._set.add(n);
  }
  remove(...names) {
    for (const n of names) this._set.delete(n);
  }
  contains(name) {
    return this._set.has(name);
  }
}

class FakeElement {
  constructor(tagName = "div") {
    this.tagName = tagName.toUpperCase();
    this.id = "";
    this.classList = new FakeClassList();
    this.dataset = {};
    this.style = {};
    this.offsetHeight = 200;
    this.children = [];
    this._listeners = new Map();
    this._innerHTML = "";
    this._closeBtn = null;
  }

  set className(val) {
    this.classList = new FakeClassList(String(val).split(/\s+/).filter(Boolean));
  }

  get innerHTML() {
    return this._innerHTML;
  }

  set innerHTML(val) {
    this._innerHTML = String(val);
    this._closeBtn = new FakeElement("button");
    this._closeBtn.className = "tip-close-btn";
  }

  appendChild(child) {
    this.children.push(child);
    return child;
  }

  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }

  dispatch(type, event = {}) {
    const fns = this._listeners.get(type) || [];
    for (const fn of fns) fn(event);
  }

  querySelector(selector) {
    if (selector === ".tip-close-btn") return this._closeBtn;
    return null;
  }

  closest(selector) {
    if (selector === ".info-tip-badge" && this.classList.contains("info-tip-badge")) {
      return this;
    }
    return null;
  }

  contains(target) {
    return target === this || target === this._closeBtn;
  }

  getBoundingClientRect() {
    return { left: 100, top: 100, right: 120, bottom: 120, width: 20, height: 20 };
  }
}

// Install lightweight DOM + timer stubs before importing tooltips.js
const docListeners = new Map();
const winListeners = new Map();
const elementsById = new Map();
const body = new FakeElement("body");

globalThis.document = {
  body: {
    appendChild(el) {
      body.appendChild(el);
      if (el.id) elementsById.set(el.id, el);
      return el;
    },
  },
  getElementById(id) {
    return elementsById.get(id) || null;
  },
  createElement(tag) {
    return new FakeElement(tag);
  },
  addEventListener(type, fn) {
    if (!docListeners.has(type)) docListeners.set(type, []);
    docListeners.get(type).push(fn);
  },
};

globalThis.window = {
  innerWidth: 1280,
  innerHeight: 800,
  addEventListener(type, fn) {
    if (!winListeners.has(type)) winListeners.set(type, []);
    winListeners.get(type).push(fn);
  },
};

let nextTimerId = 1;
const pendingTimers = new Map();
globalThis.setTimeout = (fn, ms) => {
  const id = nextTimerId++;
  pendingTimers.set(id, { fn, ms });
  return id;
};
globalThis.clearTimeout = (id) => {
  pendingTimers.delete(id);
};

function flushTimers() {
  const entries = [...pendingTimers.entries()];
  pendingTimers.clear();
  for (const [, { fn }] of entries) fn();
}

function dispatchDoc(type, target, extra = {}) {
  const event = {
    target,
    stopPropagation() {},
    ...extra,
  };
  for (const fn of docListeners.get(type) || []) fn(event);
}

function dispatchWin(type, event = {}) {
  for (const fn of winListeners.get(type) || []) fn(event);
}

function makeBadge(key) {
  const btn = new FakeElement("button");
  btn.className = "info-tip-badge";
  btn.dataset.tooltipKey = key;
  return btn;
}

const { STRATEGY_TOOLTIPS, initTooltips, hideTooltip } = await import(
  "../static/js/tooltips.js"
);

initTooltips();
const card = document.getElementById("strategyFloatingTooltip");

test("M29: conviction_score formula reflects unified 35/25/20/10/10 weights", () => {
  const formula = STRATEGY_TOOLTIPS.conviction_score.formula;
  assert.ok(formula.includes("35"), "expected 35 weight in formula");
  assert.ok(formula.includes("25"), "expected 25 weight in formula");
  assert.ok(formula.includes("20"), "expected 20 cap in formula");
  assert.ok(formula.includes("100/65"), "expected index/macro rescaling note");
  assert.ok(!formula.includes("0.40"), "stale 0.40 weight must be removed");
});

test("M44: hover -> click promotes to pinned and survives mouseout & mouseleave", () => {
  hideTooltip();
  const badgeA = makeBadge("mode_q50");

  dispatchDoc("mouseover", badgeA);
  assert.equal(card.classList.contains("hidden"), false, "visible on hover");

  dispatchDoc("click", badgeA);
  assert.equal(card.classList.contains("hidden"), false, "stays visible on click after hover");

  dispatchDoc("mouseout", badgeA);
  flushTimers();
  assert.equal(card.classList.contains("hidden"), false, "mouseout does not dismiss pinned tooltip");

  card.dispatch("mouseleave");
  assert.equal(card.classList.contains("hidden"), false, "mouseleave on card does not dismiss pinned tooltip");
});

test("M44: second click on pinned badge toggles tooltip off", () => {
  hideTooltip();
  const badgeA = makeBadge("mode_q50");

  dispatchDoc("mouseover", badgeA);
  dispatchDoc("click", badgeA); // pin
  assert.equal(card.classList.contains("hidden"), false);

  dispatchDoc("click", badgeA); // unpin + hide
  assert.equal(card.classList.contains("hidden"), true);
});

test("M44: direct click without prior hover opens and pins, second click hides", () => {
  hideTooltip();
  const badgeA = makeBadge("conviction_score");

  dispatchDoc("click", badgeA);
  assert.equal(card.classList.contains("hidden"), false);

  dispatchDoc("mouseout", badgeA);
  flushTimers();
  assert.equal(card.classList.contains("hidden"), false);

  dispatchDoc("click", badgeA);
  assert.equal(card.classList.contains("hidden"), true);
});

test("M44: hovering another badge does not clobber pinned badge, clicking switches pin", () => {
  hideTooltip();
  const badgeA = makeBadge("mode_q50");
  const badgeB = makeBadge("mode_cone_sharpe");

  dispatchDoc("click", badgeA);
  assert.ok(card.innerHTML.includes("Directional Median Return"));

  dispatchDoc("mouseover", badgeB);
  assert.ok(
    card.innerHTML.includes("Directional Median Return"),
    "hovering badge B must not replace pinned badge A"
  );

  dispatchDoc("click", badgeB);
  assert.equal(card.classList.contains("hidden"), false);
  assert.ok(
    card.innerHTML.includes("Cone Sharpe Ratio"),
    "clicking badge B must switch and pin to badge B"
  );

  dispatchDoc("mouseout", badgeB);
  flushTimers();
  assert.equal(card.classList.contains("hidden"), false, "badge B remains pinned after mouseout");
});

test("M44: outside click, close button, and Escape clear pin state", () => {
  const badgeA = makeBadge("mode_q50");
  const outside = new FakeElement("div");

  // 1. Outside click
  hideTooltip();
  dispatchDoc("click", badgeA);
  assert.equal(card.classList.contains("hidden"), false);
  dispatchDoc("click", outside);
  assert.equal(card.classList.contains("hidden"), true);

  // Hover + mouseout should now hide normally (pin cleared)
  dispatchDoc("mouseover", badgeA);
  assert.equal(card.classList.contains("hidden"), false);
  dispatchDoc("mouseout", badgeA);
  flushTimers();
  assert.equal(card.classList.contains("hidden"), true);

  // 2. Close button
  dispatchDoc("click", badgeA);
  assert.equal(card.classList.contains("hidden"), false);
  card.querySelector(".tip-close-btn").dispatch("click", { stopPropagation() {} });
  assert.equal(card.classList.contains("hidden"), true);

  // 3. Escape key
  dispatchDoc("click", badgeA);
  assert.equal(card.classList.contains("hidden"), false);
  dispatchWin("keydown", { key: "Escape" });
  assert.equal(card.classList.contains("hidden"), true);

  // Hover + mouseout hides normally after Escape
  dispatchDoc("mouseover", badgeA);
  dispatchDoc("mouseout", badgeA);
  flushTimers();
  assert.equal(card.classList.contains("hidden"), true);
});
