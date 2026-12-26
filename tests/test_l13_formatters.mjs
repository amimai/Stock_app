import test from "node:test";
import assert from "node:assert/strict";

const {
  getHorizonMetrics,
  interpolateWinProbability,
  computeHorizonWinProbPct,
  fmtPct,
  fmtRetBadge,
  fmtSimplePctBadge,
  fmtConeSharpe,
  fmtWinProb,
  fmtConviction,
} = await import("../static/js/formatters.js");

test("L13: getHorizonMetrics / calcPx rejects non-finite or boolean basePx and exp overflow", () => {
  for (const badBase of [Infinity, -Infinity, "Infinity", "", "   ", true, false, NaN, null, undefined]) {
    const res = getHorizonMetrics(
      { latest_anchor_close: badBase, summary: { cum2d_ret_50: 0.05 } },
      "2d"
    );
    assert.equal(res.price_50, null, `expected price_50 null for basePx=${JSON.stringify(badBase)}`);
  }

  // Math.exp overflow guard (100 * Math.exp(1000) === Infinity)
  const overflow = getHorizonMetrics(
    { latest_anchor_close: 100, summary: { cum2d_ret_50: 1000 } },
    "2d"
  );
  assert.equal(overflow.price_50, null);

  // Valid basePx and finite log-return still compute expected price
  const valid = getHorizonMetrics(
    { latest_anchor_close: 100, summary: { cum2d_ret_50: 0.05 } },
    "2d"
  );
  assert.equal(valid.price_50, Math.round(100 * Math.exp(0.05) * 10000) / 10000);
});

test("L13: interpolateWinProbability rejects empty strings, booleans, null, and non-finite inputs", () => {
  for (const bad of ["", "   ", null, undefined, true, false, NaN, Infinity, -Infinity]) {
    assert.equal(
      interpolateWinProbability([0.1, 0.9], [bad, 0.05]),
      null,
      `expected null for retQuantile=${JSON.stringify(bad)}`
    );
    assert.equal(
      interpolateWinProbability([bad, 0.9], [-0.02, 0.05]),
      null,
      `expected null for quantile=${JSON.stringify(bad)}`
    );
  }

  // Valid numeric strings and numbers still interpolate
  const p = interpolateWinProbability([0.1, 0.5, 0.9], [-0.02, 0.0, 0.02]);
  assert.equal(p, 0.5);

  const pStr = interpolateWinProbability(["0.1", "0.5", "0.9"], ["-0.02", "0.0", "0.02"]);
  assert.equal(pStr, 0.5);

  // computeHorizonWinProbPct remains intact
  assert.equal(
    computeHorizonWinProbPct({ ret_10: -0.02, ret_50: 0.0, ret_90: 0.02 }),
    50
  );
});

test("L13: core formatters reject empty strings, booleans, and ±Infinity", () => {
  const muted = '<span class="text-muted">--</span>';
  for (const bad of ["", "   ", Infinity, -Infinity, NaN, null, undefined, true, false]) {
    assert.equal(fmtPct(bad), "--");
    assert.equal(fmtRetBadge(bad), muted);
    assert.equal(fmtSimplePctBadge(bad), muted);
    assert.equal(fmtConeSharpe(bad), muted);
    assert.equal(fmtWinProb(bad), muted);
    assert.equal(fmtConviction(bad), muted);
  }
});
