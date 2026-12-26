import test from "node:test";
import assert from "node:assert/strict";

const {
  BADGE_VARIANT_CLASS_MAP,
  resolveBadgeVariantClass,
  renderModelBadge,
  isFiniteNumeric,
  get2dSpreadPct,
  get2dMedianPct,
  getHorizonMetrics,
  fmtPct,
  fmtRetBadge,
  fmtSimplePctBadge,
  fmtConeSharpe,
  fmtWinProb,
  fmtConviction,
} = await import("../static/js/formatters.js");

// ---------------------------------------------------------------------------
// M19: BADGE_VARIANT_CLASS_MAP, resolveBadgeVariantClass, renderModelBadge
// ---------------------------------------------------------------------------
test("M19: resolveBadgeVariantClass maps all 10 bare tokens to exact .badge-* classes", () => {
  const expected = {
    ensemble: "badge-ensemble",
    champion: "badge-champion",
    dual: "badge-model-dual",
    v3: "badge-model-v3",
    v2: "badge-model-v2",
    m1235: "badge-model-m1235",
    "3head": "badge-model-3head",
    "1head": "badge-model-1head",
    legacy: "badge-model-legacy",
    default: "badge-model-default",
  };

  assert.equal(Object.keys(BADGE_VARIANT_CLASS_MAP).length, 10);
  for (const [token, cls] of Object.entries(expected)) {
    assert.equal(BADGE_VARIANT_CLASS_MAP[token], cls);
    assert.equal(resolveBadgeVariantClass(token), cls);
    assert.equal(resolveBadgeVariantClass(`  ${token.toUpperCase()}  `), cls);
  }
});

test("M19: resolveBadgeVariantClass allows prefixed badge-* classes and rejects unsafe/unknown tokens", () => {
  assert.equal(resolveBadgeVariantClass("badge-champion"), "badge-champion");
  assert.equal(resolveBadgeVariantClass("badge-model-dual"), "badge-model-dual");
  assert.equal(resolveBadgeVariantClass("badge-custom-1"), "badge-custom-1");

  // Unknown, empty, null, or XSS-injected tokens fall back safely
  for (const bad of [
    null,
    undefined,
    "",
    "   ",
    "unknown_token",
    'dual" onclick="alert(1)',
    "badge-foo bar",
    "badge-<script>",
  ]) {
    assert.equal(resolveBadgeVariantClass(bad, false), "badge-model-1head");
    assert.equal(resolveBadgeVariantClass(bad, true), "badge-champion");
  }
});

test("M19 + H3: renderModelBadge emits mapped .badge-* classes and escapes dynamic text", () => {
  const dualHtml = renderModelBadge("run_dual_1", {
    badge_label: "Dual 1D+1H",
    badge_variant: "dual",
  });
  assert.ok(dualHtml.includes('class="badge badge-model-dual"'));
  assert.ok(dualHtml.includes("Dual 1D+1H"));

  const ensHtml = renderModelBadge("ens_1", {
    badge_label: "Top Blend",
    badge_variant: "ensemble",
  });
  assert.ok(ensHtml.includes('class="badge badge-ensemble"'));

  const v3Html = renderModelBadge("run_v3", {
    badge_label: "v3 Model",
    badge_variant: "v3",
  });
  assert.ok(v3Html.includes('class="badge badge-model-v3"'));

  // H3 XSS invariant: unsafe badge_variant rejected, label/runId/champion_role escaped
  const xssHtml = renderModelBadge('run"<img src=x>', {
    badge_label: '<script>alert(1)</script>',
    badge_variant: 'dual" onmouseover="alert(1)',
    champion_role: 'Champ & <b>1</b>',
  });
  assert.ok(xssHtml.includes('class="badge badge-champion"'));
  assert.ok(!xssHtml.includes("<script>"));
  assert.ok(!xssHtml.includes("<img"));
  assert.ok(!xssHtml.includes("onmouseover="));
  assert.ok(xssHtml.includes("&lt;script&gt;alert(1)&lt;/script&gt;"));
  assert.ok(xssHtml.includes("🏆 "));
});

// ---------------------------------------------------------------------------
// M43: isFiniteNumeric & null/empty/non-finite coercion guards
// ---------------------------------------------------------------------------
test("M43: isFiniteNumeric accepts finite numbers and numeric strings, rejects null/empty/bool/non-finite", () => {
  for (const ok of [0, -0, 0.05, -12.34, "0", "0.05", " -3.2 ", 42]) {
    assert.equal(isFiniteNumeric(ok), true, `expected true for ${JSON.stringify(ok)}`);
  }
  for (const bad of [null, undefined, "", "   ", NaN, Infinity, -Infinity, true, false, "abc", {}]) {
    assert.equal(isFiniteNumeric(bad), false, `expected false for ${JSON.stringify(bad)}`);
  }
});

test("M43: get2dSpreadPct returns null for null/empty/non-finite quantiles instead of 0", () => {
  assert.equal(get2dSpreadPct({ latest_summary: { cum2d_ret_10: null, cum2d_ret_90: null } }), null);
  assert.equal(
    get2dSpreadPct({ latest_summary: { volatility_spread_2d: null, cum2d_ret_10: null, cum2d_ret_90: 0.05 } }),
    null
  );
  assert.equal(
    get2dSpreadPct({ latest_summary: { volatility_spread_2d: "", cum2d_ret_10: "", cum2d_ret_90: "" } }),
    null
  );
  assert.equal(
    get2dSpreadPct({ latest_summary: { volatility_spread_2d: Infinity, cum2d_ret_10: -0.02, cum2d_ret_90: 0.06 } }),
    8
  );
  assert.equal(
    get2dSpreadPct({ latest_summary: { cum2d_ret_10: -0.02, cum2d_ret_90: 0.06 } }),
    8
  );
  assert.equal(
    get2dSpreadPct({ latest_summary: { ret_2d_10: -0.01, ret_2d_90: 0.03 } }),
    4
  );
  assert.equal(get2dMedianPct({ latest_summary: { cum2d_ret_50: "" } }), null);
});

test("M43 + H25: getHorizonMetrics returns null spreadPct for null/empty quantiles and preserves fallbacks", () => {
  const flatNull = getHorizonMetrics(
    { latest_summary: { cum2d_ret_10: null, cum2d_ret_50: 0.02, cum2d_ret_90: null } },
    "2d"
  );
  assert.equal(flatNull.spreadPct, null);
  assert.ok(flatNull.medPct > 0);

  const horizonNull = getHorizonMetrics(
    {
      latest_summary: {
        horizons: { "2d": { ret_10: null, ret_50: 0.02, ret_90: null, spread_80: null } },
      },
    },
    "2d"
  );
  assert.equal(horizonNull.spreadPct, null);

  // Empty-string spread_80 falls back to ret_90 - ret_10
  const horizonFallback = getHorizonMetrics(
    {
      latest_summary: {
        horizons: { "2d": { ret_10: -0.02, ret_50: 0.01, ret_90: 0.06, spread_80: "" } },
      },
    },
    "2d"
  );
  assert.equal(horizonFallback.spreadPct, 8);

  // Legacy flat ret_2d_10 / ret_2d_90 fallback
  const flatRet2d = getHorizonMetrics(
    { latest_summary: { ret_2d_10: -0.01, ret_2d_50: 0.0, ret_2d_90: 0.04 } },
    "2d"
  );
  assert.equal(flatRet2d.spreadPct, 5);
  assert.equal(flatRet2d.medPct, 0);
});

test("M43: fmtPct, fmtWinProb, fmtConeSharpe, fmtRetBadge, fmtSimplePctBadge, fmtConviction reject empty/non-finite", () => {
  const muted = '<span class="text-muted">--</span>';
  for (const bad of [null, undefined, "", "   ", NaN, Infinity, -Infinity, false, true]) {
    assert.equal(fmtPct(bad), "--");
    assert.equal(fmtRetBadge(bad), muted);
    assert.equal(fmtSimplePctBadge(bad), muted);
    assert.equal(fmtConeSharpe(bad), muted);
    assert.equal(fmtWinProb(bad), muted);
    assert.equal(fmtConviction(bad), muted);
  }

  // Zero and valid finite values still format properly
  assert.equal(fmtPct(0), "+0.00%");
  assert.ok(fmtConeSharpe(0).includes("0.00"));
  assert.ok(fmtWinProb(0.65).includes("65.0%"));
  assert.ok(fmtConviction(80).includes(">80<"));
});
