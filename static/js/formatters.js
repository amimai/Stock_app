/**
 * Value Formatters, Badges, and Financial Calculations for Stock_app.
 */

import { AppState } from "./state.js";

export function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function formatDate(val) {
  if (!val) return "--";
  const s = String(val).trim();
  if (s.length >= 10 && /^\d{4}-\d{2}-\d{2}/.test(s)) {
    return s.slice(0, 10);
  }
  const d = new Date(val);
  if (!isNaN(d.getTime())) {
    const yyyy = d.getFullYear();
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const dd = String(d.getDate()).padStart(2, "0");
    return `${yyyy}-${mm}-${dd}`;
  }
  return s.slice(0, 10);
}

export function formatTimestamp(val) {
  if (!val) return "--";
  const s = String(val).trim();
  if (s.includes("T") || (s.includes(" ") && s.includes(":"))) {
    const match = s.match(/^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})/);
    if (match) {
      return `${match[1]} ${match[2]}`;
    }
  }
  return formatDate(val);
}

export function isFiniteNumeric(val) {
  if (val === null || val === undefined || typeof val === "boolean") return false;
  if (typeof val === "string" && val.trim() === "") return false;
  return Number.isFinite(Number(val));
}

export function fmtPct(logRet, signed = true) {
  if (!isFiniteNumeric(logRet)) {
    return "--";
  }
  const pct = (Math.exp(Number(logRet)) - 1) * 100;
  const sign = pct >= 0 ? "+" : "";
  return signed ? `${sign}${pct.toFixed(2)}%` : `${pct.toFixed(2)}%`;
}

export function fmtRetBadge(logRet) {
  if (!isFiniteNumeric(logRet)) {
    return '<span class="text-muted">--</span>';
  }
  const pct = (Math.exp(Number(logRet)) - 1) * 100;
  const cls = pct >= 0 ? "text-bull" : "text-bear";
  const sign = pct >= 0 ? "+" : "";
  return `<span class="${cls}">${sign}${pct.toFixed(2)}%</span>`;
}

export function fmtSimplePctBadge(fracVal) {
  if (!isFiniteNumeric(fracVal)) {
    return '<span class="text-muted">--</span>';
  }
  const pct = Number(fracVal) * 100;
  const cls = pct >= 0 ? "text-bull" : "text-bear";
  const sign = pct >= 0 ? "+" : "";
  return `<span class="${cls}">${sign}${pct.toFixed(2)}%</span>`;
}

export function get2dSpreadPct(item) {
  const sum = item?.latest_summary || item?.summary || {};
  let sp = sum.volatility_spread_2d;
  if (!isFiniteNumeric(sp)) {
    const r90 = sum.cum2d_ret_90 ?? sum.ret_2d_90;
    const r10 = sum.cum2d_ret_10 ?? sum.ret_2d_10;
    if (isFiniteNumeric(r90) && isFiniteNumeric(r10)) {
      sp = Number(r90) - Number(r10);
    } else {
      return null;
    }
  }
  return Math.round(Number(sp) * 100 * 10000) / 10000;
}

export function get2dMedianPct(item) {
  const sum = item?.latest_summary || item?.summary || {};
  const logRet = sum.cum2d_ret_50 ?? sum.horizons?.["2d"]?.ret_50;
  if (!isFiniteNumeric(logRet)) {
    return null;
  }
  const pct = (Math.exp(Number(logRet)) - 1) * 100;
  return Math.round(pct * 10000) / 10000;
}

export function getHorizonMetrics(item, horizon = "2d") {
  const sum = item?.latest_summary || item?.summary || item || {};
  const horizons = sum.horizons || {};
  const rawBasePx = item?.latest_anchor_close ?? item?.anchor_close ?? item?.last_close;
  const basePx = isFiniteNumeric(rawBasePx) ? Number(rawBasePx) : 0;

  const calcMedPct = (lr) =>
    isFiniteNumeric(lr)
      ? Math.round((Math.exp(Number(lr)) - 1) * 1000000) / 10000
      : null;

  const calcSpreadPct = (sp, r10, r90) => {
    let val = sp;
    if (!isFiniteNumeric(val) && isFiniteNumeric(r90) && isFiniteNumeric(r10)) {
      val = Number(r90) - Number(r10);
    }
    return isFiniteNumeric(val)
      ? Math.round(Number(val) * 1000000) / 10000
      : null;
  };

  const calcPx = (px, lr) => {
    if (isFiniteNumeric(px) && Number(px) > 0) return Number(px);
    if (isFiniteNumeric(basePx) && basePx > 0 && isFiniteNumeric(lr)) {
      const computed = basePx * Math.exp(Number(lr));
      if (!Number.isFinite(computed)) return null;
      return Math.round(computed * 10000) / 10000;
    }
    return null;
  };

  // 1. Check horizons dict first for ANY horizon (0d, 1d, 2d, 3d, 5d, 20d, 1h, 4h, etc.)
  if (horizons[horizon]) {
    const h = horizons[horizon];
    return {
      ret_05: h.ret_05 ?? null,
      ret_10: h.ret_10,
      ret_25: h.ret_25 ?? null,
      ret_50: h.ret_50,
      ret_75: h.ret_75 ?? null,
      ret_90: h.ret_90,
      ret_95: h.ret_95 ?? null,
      price_10: h.price_10,
      price_50: h.price_50,
      price_90: h.price_90,
      medPct: calcMedPct(h.ret_50),
      spreadPct: calcSpreadPct(h.spread_80, h.ret_10, h.ret_90),
      skew: h.skew ?? null,
    };
  }

  // 2. Clean fallback to legacy flat fields if horizons[horizon] is absent

  if (horizon === "0d") {
    const r50 = sum.day0_ret_50 ?? sum.ret_0d_50 ?? null;
    const r10 = sum.day0_ret_10 ?? sum.ret_0d_10 ?? null;
    const r90 = sum.day0_ret_90 ?? sum.ret_0d_90 ?? null;
    return {
      ret_50: r50,
      ret_10: r10,
      ret_90: r90,
      price_10: calcPx(sum.price_0d_10, r10),
      price_50: calcPx(sum.price_0d_50, r50),
      price_90: calcPx(sum.price_0d_90, r90),
      medPct: calcMedPct(r50),
      spreadPct: calcSpreadPct(sum.volatility_spread_0d ?? sum.spread_0d, r10, r90),
      skew: sum.skew_0d ?? null,
    };
  } else if (horizon === "1d") {
    const r50 = sum.day1_ret_50 ?? sum.ret_1d_50 ?? null;
    const r10 = sum.day1_ret_10 ?? sum.ret_1d_10 ?? null;
    const r90 = sum.day1_ret_90 ?? sum.ret_1d_90 ?? null;
    return {
      ret_50: r50,
      ret_10: r10,
      ret_90: r90,
      price_10: calcPx(sum.price_1d_10, r10),
      price_50: calcPx(sum.day1_price_50 ?? sum.price_1d_50, r50),
      price_90: calcPx(sum.price_1d_90, r90),
      medPct: calcMedPct(r50),
      spreadPct: calcSpreadPct(sum.volatility_spread_1d ?? sum.spread_1d, r10, r90),
      skew: sum.skew_1d ?? null,
    };
  } else if (horizon === "3d") {
    const r50 = sum.cum3d_ret_50 ?? sum.ret_3d_50 ?? null;
    const r10 = sum.cum3d_ret_10 ?? sum.ret_3d_10 ?? null;
    const r90 = sum.cum3d_ret_90 ?? sum.ret_3d_90 ?? null;
    return {
      ret_50: r50,
      ret_10: r10,
      ret_90: r90,
      price_10: calcPx(sum.price_3d_10, r10),
      price_50: calcPx(sum.price_3d_50, r50),
      price_90: calcPx(sum.price_3d_90, r90),
      medPct: calcMedPct(r50),
      spreadPct: calcSpreadPct(sum.volatility_spread_3d ?? sum.spread_3d, r10, r90),
      skew: sum.skew_3d ?? null,
    };
  } else if (horizon === "5d") {
    const r50 = sum.cum5d_ret_50 ?? sum.ret_5d_50 ?? null;
    const r10 = sum.cum5d_ret_10 ?? sum.ret_5d_10 ?? null;
    const r90 = sum.cum5d_ret_90 ?? sum.ret_5d_90 ?? null;
    return {
      ret_50: r50,
      ret_10: r10,
      ret_90: r90,
      price_10: calcPx(sum.price_5d_10, r10),
      price_50: calcPx(sum.price_5d_50, r50),
      price_90: calcPx(sum.price_5d_90, r90),
      medPct: calcMedPct(r50),
      spreadPct: calcSpreadPct(sum.volatility_spread_5d ?? sum.spread_5d, r10, r90),
      skew: sum.skew_5d ?? null,
    };
  } else if (horizon === "20d") {
    const r50 = sum.cum20d_ret_50 ?? sum.ret_20d_50 ?? null;
    const r10 = sum.cum20d_ret_10 ?? sum.ret_20d_10 ?? null;
    const r90 = sum.cum20d_ret_90 ?? sum.ret_20d_90 ?? null;
    return {
      ret_50: r50,
      ret_10: r10,
      ret_90: r90,
      price_10: calcPx(sum.price_20d_10, r10),
      price_50: calcPx(sum.price_20d_50, r50),
      price_90: calcPx(sum.price_20d_90, r90),
      medPct: calcMedPct(r50),
      spreadPct: calcSpreadPct(sum.volatility_spread_20d ?? sum.spread_20d, r10, r90),
      skew: sum.skew_20d ?? null,
    };
  }

  // Default to 2d:
  const r05 = sum.cum2d_ret_05 ?? sum.ret_2d_05 ?? null;
  const r10 = sum.cum2d_ret_10 ?? sum.ret_2d_10 ?? null;
  const r25 = sum.cum2d_ret_25 ?? sum.ret_2d_25 ?? null;
  const r50 = sum.cum2d_ret_50 ?? sum.ret_2d_50 ?? null;
  const r75 = sum.cum2d_ret_75 ?? sum.ret_2d_75 ?? null;
  const r90 = sum.cum2d_ret_90 ?? sum.ret_2d_90 ?? null;
  const r95 = sum.cum2d_ret_95 ?? sum.ret_2d_95 ?? null;
  return {
    ret_05: r05,
    ret_10: r10,
    ret_25: r25,
    ret_50: r50,
    ret_75: r75,
    ret_90: r90,
    ret_95: r95,
    price_10: calcPx(sum.price_2d_10 ?? sum.price_10, r10),
    price_50: calcPx(sum.price_2d_50 ?? sum.price_50, r50),
    price_90: calcPx(sum.price_2d_90 ?? sum.price_90, r90),
    medPct: calcMedPct(r50),
    spreadPct: calcSpreadPct(sum.volatility_spread_2d ?? sum.spread_2d, r10, r90),
    skew: sum.skew_2d ?? null,
  };
}

/**
 * Piecewise-linear CDF estimation of P(Return > 0) in [0.01, 0.99],
 * matching stock_app/optimizer.py::interpolate_win_probability.
 */
export function interpolateWinProbability(quantiles, retQuantiles) {
  if (!Array.isArray(quantiles) || !Array.isArray(retQuantiles)) return null;
  const Q = quantiles.length;
  if (Q < 2 || retQuantiles.length !== Q) return null;

  const pairs = new Array(Q);
  for (let i = 0; i < Q; i++) {
    if (!isFiniteNumeric(quantiles[i]) || !isFiniteNumeric(retQuantiles[i])) return null;
    const q = Number(quantiles[i]);
    const r = Number(retQuantiles[i]);
    pairs[i] = [q, r];
  }

  // Ensure ascending quantile order and non-crossing returns
  pairs.sort((a, b) => a[0] - b[0]);
  const qArr = pairs.map((p) => p[0]);
  const r = pairs.map((p) => p[1]).sort((a, b) => a - b);

  const tol = 1e-12;
  let firstZero = -1;
  let lastZero = -1;
  for (let i = 0; i < Q; i++) {
    if (Math.abs(r[i]) <= tol) {
      if (firstZero === -1) firstZero = i;
      lastZero = i;
    }
  }

  let fZero = 0.5;
  if (firstZero !== -1) {
    fZero = 0.5 * (qArr[firstZero] + qArr[lastZero]);
  } else {
    let countLt = 0;
    for (let i = 0; i < Q; i++) {
      if (r[i] < 0.0) countLt += 1;
    }
    if (countLt === 0) {
      // Left tail: all > 0
      const slope = (qArr[1] - qArr[0]) / Math.max(r[1] - r[0], 1e-6);
      fZero = Math.min(qArr[0], Math.max(0.01, qArr[0] - slope * r[0]));
    } else if (countLt === Q) {
      // Right tail: all < 0
      const slope = (qArr[Q - 1] - qArr[Q - 2]) / Math.max(r[Q - 1] - r[Q - 2], 1e-6);
      fZero = Math.min(0.99, Math.max(qArr[Q - 1], qArr[Q - 1] + slope * (0.0 - r[Q - 1])));
    } else {
      // Interior: r[k] < 0 < r[k+1]
      const k = countLt - 1;
      const rk = r[k];
      const rk1 = r[k + 1];
      const t = Math.min(1.0, Math.max(0.0, (0.0 - rk) / Math.max(rk1 - rk, 1e-12)));
      fZero = qArr[k] + t * (qArr[k + 1] - qArr[k]);
    }
  }

  return Math.min(0.99, Math.max(0.01, 1.0 - fZero));
}

export function computeHorizonWinProbPct(hMetrics) {
  if (!hMetrics || !isFiniteNumeric(hMetrics.ret_50)) {
    return null;
  }
  const candidates = [
    [0.05, hMetrics.ret_05],
    [0.10, hMetrics.ret_10],
    [0.25, hMetrics.ret_25],
    [0.50, hMetrics.ret_50],
    [0.75, hMetrics.ret_75],
    [0.90, hMetrics.ret_90],
    [0.95, hMetrics.ret_95],
  ];
  const qs = [];
  const rets = [];
  for (const [q, v] of candidates) {
    if (isFiniteNumeric(v)) {
      qs.push(q);
      rets.push(Number(v));
    }
  }
  if (qs.length < 2) {
    const r50 = Number(hMetrics.ret_50);
    const p = interpolateWinProbability([0.10, 0.50, 0.90], [r50 - 0.02, r50, r50 + 0.02]);
    return p === null ? null : Math.round(p * 1000) / 10;
  }
  const p = interpolateWinProbability(qs, rets);
  return p === null ? null : Math.round(p * 1000) / 10;
}

export const BADGE_VARIANT_CLASS_MAP = Object.freeze({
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
});

export function resolveBadgeVariantClass(variant, hasChampionRole = false) {
  const raw = typeof variant === "string" ? variant.trim() : "";
  if (raw) {
    const mapped = BADGE_VARIANT_CLASS_MAP[raw.toLowerCase()];
    if (mapped) return mapped;
    if (/^badge-[a-z0-9-]+$/i.test(raw)) return raw;
  }
  return hasChampionRole ? "badge-champion" : "badge-model-1head";
}

export function renderModelBadge(runId, modelObj = null) {
  if (!runId || runId === "default" || runId === "active") {
    return '<span class="badge badge-model-default" title="Root Default Checkpoint (patchtst_best.pt)">Default</span>';
  }
  const safeId = escapeHtml(runId);
  const m = modelObj || (AppState.availableModels || []).find((x) => x.run_id === runId) || null;
  const champRole = m?.champion_role ? ` • ${escapeHtml(m.champion_role)}` : "";

  // 1. Use server-provided badge metadata first
  if (m?.badge_label) {
    const variantCls = resolveBadgeVariantClass(m.badge_variant, Boolean(m.champion_role));
    const roleIcon = m.champion_role ? "🏆 " : "";
    return `<span class="badge ${escapeHtml(variantCls)}" title="Model: ${safeId}${champRole}">${roleIcon}${escapeHtml(m.badge_label)}</span>`;
  }

  // 2. Clean fallbacks for historical unindexed run IDs
  const s = String(runId).toLowerCase();

  // Ensemble badge
  if (m?.kind === "ensemble" || s.startsWith("ens_")) {
    const ensName = m?.name ? escapeHtml(m.name) : safeId;
    return `<span class="badge badge-ensemble" title="Ensemble Blend: ${safeId}">🔀 ${ensName}</span>`;
  }

  // Dual resolution badge
  if (m?.resolution === "dual_1d_1h" || s.includes("dual_1d_1h") || s.includes("dual")) {
    return `<span class="badge badge-model-dual" title="Dual Resolution: ${safeId}">⚡ Dual 1D+1H</span>`;
  }
  if (s.includes("17-03-05_15y_20feat_m1235_ic") || s.includes("21-31-58_15y_20feat_m1235_ic")) {
    return `<span class="badge badge-champion" title="Overall Champion (m1235): ${safeId}${champRole}">🏆 m1235 IC Champion</span>`;
  }
  if (s.includes("13-58-28_15y_20feat_m1235_broad_ic")) {
    return `<span class="badge badge-champion" title="Best 1d / Broad K=256 (m1235): ${safeId}${champRole}">★ m1235 Broad K256</span>`;
  }
  if (s.includes("02-07-55_15y_20feat_m1235_deep_ic")) {
    return `<span class="badge badge-champion" title="Best 5d / Deep 8L (m1235): ${safeId}${champRole}">★ m1235 Deep 8L</span>`;
  }
  if (s.includes("16-50-28_15y_20feat_m1235_extended_ic")) {
    return `<span class="badge badge-model-m1235" title="Extended 2L Heads (m1235): ${safeId}${champRole}">m1235 Ext 2L-Head</span>`;
  }
  if (s.includes("19-13-29_15y_20feat_headsync_ic_60ep")) {
    return `<span class="badge badge-champion" title="Best 20d Horizon (m12520): ${safeId}${champRole}">★ m12520 60ep</span>`;
  }
  if (s.includes("v2_deep_broad_ic")) {
    return `<span class="badge badge-model-v2" title="v2 Multi-Scale Skip-Gate 6L (m1235): ${safeId}">v2 Deep Broad 6L</span>`;
  }
  if (s.includes("m1235")) {
    if (s.includes("deep")) {
      return `<span class="badge badge-model-m1235" title="Model Run: ${safeId}">m1235 Deep 8L</span>`;
    }
    if (s.includes("broad")) {
      return `<span class="badge badge-model-m1235" title="Model Run: ${safeId}">m1235 Broad 4L</span>`;
    }
    if (s.includes("extended")) {
      return `<span class="badge badge-model-m1235" title="Model Run: ${safeId}">m1235 Ext 2L</span>`;
    }
    const epMatch = s.match(/_e(\d+)$/);
    const epTag = epMatch ? ` e${epMatch[1]}` : "";
    return `<span class="badge badge-model-m1235" title="Model Run: ${safeId}">m1235 4L${epTag}</span>`;
  }
  if (s.includes("headsync")) {
    const epMatch = s.match(/_(\d+ep|\d+)$/);
    const epTag = epMatch ? ` ${epMatch[1]}` : "";
    return `<span class="badge badge-model-3head" title="Model Run: ${safeId}">20f HeadSync${epTag}</span>`;
  }
  if (s.includes("3head")) {
    return `<span class="badge badge-model-3head" title="Model Run: ${safeId}">3-Head 4L</span>`;
  }
  if (s.includes("1head")) {
    if (s.includes("8l")) {
      return `<span class="badge badge-model-legacy" title="Model Run: ${safeId}">1-Head 8L</span>`;
    }
    return `<span class="badge badge-model-1head" title="Model Run: ${safeId}">1-Head 4L</span>`;
  }
  if (s.includes("8l")) {
    return `<span class="badge badge-model-legacy" title="Model Run: ${safeId}">8L Enc</span>`;
  }
  const shortId = runId.length > 22 ? runId.slice(0, 10) + "…" + runId.slice(-8) : runId;
  return `<span class="badge badge-model-1head" title="Model Run: ${safeId}">${escapeHtml(shortId)}</span>`;
}

export function renderCategoryBadges(source, screenCat) {
  const html = [];
  if (source === "manual") {
    html.push('<span class="badge badge-manual">Manual Prediction</span>');
  } else {
    const cats = (screenCat || "screen").split(",");
    cats.forEach((c) => {
      const clean = c.trim().toLowerCase();
      if (clean === "bullish") html.push('<span class="badge badge-bullish">Bullish Hit</span>');
      else if (clean === "bearish") html.push('<span class="badge badge-bearish">Bearish Hit</span>');
      else if (clean === "volatility") html.push('<span class="badge badge-volatility">Volatility Play</span>');
      else if (clean === "index") html.push('<span class="badge badge-index">Index</span>');
      else html.push(`<span class="badge badge-universe">${escapeHtml(clean)}</span>`);
    });
  }
  return html.join(" ");
}

export function renderShortlistStar(ticker, isPinned, extraClass = "") {
  const safeTicker = escapeHtml(ticker);
  const activeCls = isPinned ? "is-shortlisted" : "";
  const icon = isPinned ? "★" : "☆";
  const title = isPinned ? `Remove ${safeTicker} from Shortlist` : `Add ${safeTicker} to Shortlist`;
  const pressed = isPinned ? "true" : "false";
  return `<button type="button" class="btn-shortlist-star ${activeCls} ${extraClass}" data-action="toggle-shortlist" data-ticker="${safeTicker}" title="${title}" aria-label="${title}" aria-pressed="${pressed}">${icon}</button>`;
}

export function fmtConeSharpe(sharpe) {
  if (!isFiniteNumeric(sharpe)) {
    return '<span class="text-muted">--</span>';
  }
  const val = Number(sharpe);
  const cls = val >= 0.35 ? "text-bull font-bold" : val >= 0 ? "text-main" : "text-bear";
  return `<span class="${cls} font-mono">${val.toFixed(2)}</span>`;
}

export function fmtWinProb(prob) {
  if (!isFiniteNumeric(prob)) {
    return '<span class="text-muted">--</span>';
  }
  const pct = Number(prob) <= 1.0 ? Number(prob) * 100 : Number(prob);
  const cls = pct >= 60 ? "text-bull font-bold" : pct >= 50 ? "text-main" : "text-bear";
  return `<span class="${cls} font-mono">${pct.toFixed(1)}%</span>`;
}

export function fmtConviction(score) {
  if (!isFiniteNumeric(score)) {
    return '<span class="text-muted">--</span>';
  }
  const val = Math.round(Number(score));
  const cls = val >= 75 ? "badge-conviction-high" : val >= 55 ? "badge-conviction-mid" : "badge-conviction-low";
  return `<span class="badge ${cls} font-mono">${val}</span>`;
}

export function fmtTermStructure(termAligned) {
  if (typeof termAligned === "string") {
    const val = termAligned.trim().toLowerCase();
    if (val === "bull_aligned") {
      return '<span class="badge badge-bullish" title="Bullish term alignment (monotonically increasing positive returns across horizons)">↑ Bull Aligned</span>';
    }
    if (val === "bear_aligned") {
      return '<span class="badge badge-bearish" title="Bearish term alignment (monotonically decreasing negative returns across horizons)">↓ Bear Aligned</span>';
    }
    if (val === "mixed") {
      return '<span class="badge badge-muted" title="Mixed term structure">Mixed</span>';
    }
    return '<span class="text-muted">--</span>';
  }
  if (termAligned === true || termAligned === 1) {
    return '<span class="badge badge-bullish" title="Term alignment (monotonic sign across horizons)">↑ Aligned</span>';
  }
  if (termAligned === false || termAligned === 0) {
    return '<span class="badge badge-muted" title="Mixed term structure">Mixed</span>';
  }
  return '<span class="text-muted">--</span>';
}

export const RELIABILITY_OVERFIT_CAVEAT =
  "Historical 63-day sample — treat as diagnostic context, not a hard exclusion rule, to avoid overfitting.";

export function renderAccuracyTierBadge(tier) {
  const t = String(tier || "neutral").toLowerCase();
  const label =
    t === "strong"
      ? "Accurate"
      : t === "weak"
      ? "Inaccurate"
      : t === "insufficient"
      ? "Low n"
      : "Neutral";
  const cls =
    t === "strong"
      ? "tier-strong"
      : t === "weak"
      ? "tier-weak"
      : t === "insufficient"
      ? "tier-insufficient"
      : "tier-neutral";
  return `<span class="tier-badge ${cls}">${label}</span>`;
}

export function renderTickerReliabilityBadge(rel, { clickable = false, compact = false } = {}) {
  if (!rel || (rel.available === false && !rel.latest)) {
    return '<span class="text-muted" title="No persisted rolling backtest history for this ticker yet.">--</span>';
  }
  const rec = rel.latest || rel;
  const tier = String(rec.accuracy_tier || "neutral").toLowerCase();
  const tierCls =
    tier === "strong"
      ? "tier-strong"
      : tier === "weak"
      ? "tier-weak"
      : tier === "insufficient"
      ? "tier-insufficient"
      : "tier-neutral";

  const ic = isFiniteNumeric(rec.ts_ic_spearman) ? Number(rec.ts_ic_spearman) : null;
  const icShrunk = isFiniteNumeric(rec.ic_shrunk) ? Number(rec.ic_shrunk) : null;
  const hr = isFiniteNumeric(rec.dir_hit_rate) ? Number(rec.dir_hit_rate) : null;
  const bhr = isFiniteNumeric(rec.balanced_hit_rate) ? Number(rec.balanced_hit_rate) : null;
  const cov = isFiniteNumeric(rec.cov_80) ? Number(rec.cov_80) : null;
  const nObs = Number(rec.n_obs || 0);
  const wins = Number(rel.windows_count ?? rec.windows_count ?? 1);
  const hLabel = rec.horizon || "2d";

  let text = "";
  if (tier === "insufficient") {
    text = `Low n (${nObs})`;
  } else {
    const icStr = ic !== null ? `${ic >= 0 ? "+" : ""}${ic.toFixed(2)}` : "--";
    const hrStr = hr !== null ? `${(hr * 100).toFixed(0)}%` : "--";
    text = compact ? `IC ${icStr} · ${hrStr}` : `${hLabel} IC ${icStr} · ${hrStr} HR`;
  }

  const modelId = rec.config_id || rel.matched_config_id || rel.config_id || "";
  const isFallbackModel = rel.is_active_model_match === false || rec.is_active_model_match === false;
  const modelLine = modelId
    ? `Model: ${modelId}${isFallbackModel ? " (fallback — no persisted eval for active model)" : ""}`
    : isFallbackModel
    ? "Model: fallback evaluated model (active model has no persisted eval)"
    : null;

  const tipParts = [
    `Historical Backtest Reliability (${hLabel}, ${rec.window_start || "?"} to ${rec.window_end || "?"})`,
    ...(modelLine ? [modelLine] : []),
    `Obs: ${nObs}${isFiniteNumeric(rec.n_eff) ? ` (eff ${Number(rec.n_eff).toFixed(1)})` : ""} • Persisted Windows: ${wins}`,
    `Spearman IC: ${ic !== null ? (ic >= 0 ? "+" : "") + ic.toFixed(3) : "--"}${icShrunk !== null ? ` (Shrunk: ${icShrunk >= 0 ? "+" : ""}${icShrunk.toFixed(3)})` : ""}`,
    `Dir Hit Rate: ${hr !== null ? (hr * 100).toFixed(1) + "%" : "--"}${bhr !== null ? ` • Balanced HR: ${(bhr * 100).toFixed(1)}%` : ""}`,
    `80% Cone Cov: ${cov !== null ? (cov * 100).toFixed(1) + "%" : "--"} • Top-K Picks: ${Number(rec.topk_picks || 0)}`,
    `⚠ ${RELIABILITY_OVERFIT_CAVEAT}`,
  ];
  const safeTip = escapeHtml(tipParts.join("\n"));
  if (clickable) {
    return `<button type="button" class="reliability-badge ${tierCls} reliability-badge-btn" data-action="toggle-reliability-history" aria-expanded="false" title="${safeTip}">${escapeHtml(text)}</button>`;
  }
  return `<span class="reliability-badge ${tierCls}" title="${safeTip}">${escapeHtml(text)}</span>`;
}

/**
 * Evaluates whether a stock's persisted reliability stats pass optional Min IC and/or
 * Min Directional Hit Rate (%) filters.
 */
export function passesReliabilityFilter(rel, { minIc = null, minHitRatePct = null, keepUnrated = false } = {}) {
  const hasIc = isFiniteNumeric(minIc);
  const hasHr = isFiniteNumeric(minHitRatePct);
  if (!hasIc && !hasHr) return true;

  const rec = rel && (rel.latest || (rel.available !== false ? rel : null));
  if (!rec) return Boolean(keepUnrated);

  if (hasIc) {
    if (!isFiniteNumeric(rec.ts_ic_spearman)) {
      if (!keepUnrated) return false;
    } else if (Number(rec.ts_ic_spearman) + 1e-12 < Number(minIc)) {
      return false;
    }
  }
  if (hasHr) {
    if (!isFiniteNumeric(rec.dir_hit_rate)) {
      if (!keepUnrated) return false;
    } else if (Number(rec.dir_hit_rate) + 1e-9 < Number(minHitRatePct) / 100) {
      return false;
    }
  }
  return true;
}


