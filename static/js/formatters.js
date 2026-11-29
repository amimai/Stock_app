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

export function fmtPct(logRet, signed = true) {
  if (logRet === null || logRet === undefined || isNaN(logRet)) {
    return "--";
  }
  const pct = (Math.exp(Number(logRet)) - 1) * 100;
  const sign = pct >= 0 ? "+" : "";
  return signed ? `${sign}${pct.toFixed(2)}%` : `${pct.toFixed(2)}%`;
}

export function fmtRetBadge(logRet) {
  if (logRet === null || logRet === undefined || isNaN(logRet)) {
    return '<span class="text-muted">--</span>';
  }
  const pct = (Math.exp(Number(logRet)) - 1) * 100;
  const cls = pct >= 0 ? "text-bull" : "text-bear";
  const sign = pct >= 0 ? "+" : "";
  return `<span class="${cls}">${sign}${pct.toFixed(2)}%</span>`;
}

export function fmtSimplePctBadge(fracVal) {
  if (fracVal === null || fracVal === undefined || isNaN(fracVal)) {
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
  if (sp === null || sp === undefined || isNaN(sp)) {
    if (sum.cum2d_ret_90 !== undefined && sum.cum2d_ret_10 !== undefined) {
      sp = Number(sum.cum2d_ret_90) - Number(sum.cum2d_ret_10);
    } else {
      return null;
    }
  }
  return Math.round(Number(sp) * 100 * 10000) / 10000;
}

export function get2dMedianPct(item) {
  const sum = item?.latest_summary || item?.summary || {};
  const logRet = sum.cum2d_ret_50 ?? sum.horizons?.["2d"]?.ret_50;
  if (logRet === null || logRet === undefined || isNaN(logRet)) {
    return null;
  }
  const pct = (Math.exp(Number(logRet)) - 1) * 100;
  return Math.round(pct * 10000) / 10000;
}

export function getHorizonMetrics(item, horizon = "2d") {
  const sum = item?.latest_summary || item?.summary || item || {};
  const horizons = sum.horizons || {};
  const basePx = Number(item?.latest_anchor_close ?? item?.anchor_close ?? item?.last_close ?? 0);

  // 1. Check horizons dict first for ANY horizon (0d, 1d, 2d, 3d, 5d, 20d, 1h, 4h, etc.)
  if (horizons[horizon]) {
    const h = horizons[horizon];
    const logRet = h.ret_50;
    const medPct = logRet !== null && logRet !== undefined && !isNaN(logRet)
      ? Math.round((Math.exp(Number(logRet)) - 1) * 1000000) / 10000
      : null;
    const sp = h.spread_80 ?? (h.ret_90 !== undefined && h.ret_10 !== undefined ? Number(h.ret_90) - Number(h.ret_10) : null);
    const spreadPct = sp !== null && sp !== undefined && !isNaN(sp)
      ? Math.round(Number(sp) * 1000000) / 10000
      : null;
    return {
      ret_50: h.ret_50,
      ret_10: h.ret_10,
      ret_90: h.ret_90,
      price_10: h.price_10,
      price_50: h.price_50,
      price_90: h.price_90,
      medPct,
      spreadPct,
      skew: h.skew ?? null,
    };
  }

  // 2. Clean fallback to legacy flat fields if horizons[horizon] is absent
  const calcMedPct = (lr) =>
    lr !== null && lr !== undefined && !isNaN(lr)
      ? Math.round((Math.exp(Number(lr)) - 1) * 1000000) / 10000
      : null;

  const calcSpreadPct = (sp, r10, r90) => {
    let val = sp;
    if ((val === null || val === undefined || isNaN(val)) && r90 !== null && r90 !== undefined && r10 !== null && r10 !== undefined) {
      val = Number(r90) - Number(r10);
    }
    return val !== null && val !== undefined && !isNaN(val)
      ? Math.round(Number(val) * 1000000) / 10000
      : null;
  };

  const calcPx = (px, lr) => {
    if (px !== null && px !== undefined && !isNaN(px) && Number(px) > 0) return Number(px);
    if (basePx > 0 && lr !== null && lr !== undefined && !isNaN(lr)) {
      return Math.round(basePx * Math.exp(Number(lr)) * 10000) / 10000;
    }
    return null;
  };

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
  const r50 = sum.cum2d_ret_50 ?? sum.ret_2d_50 ?? null;
  const r10 = sum.cum2d_ret_10 ?? sum.ret_2d_10 ?? null;
  const r90 = sum.cum2d_ret_90 ?? sum.ret_2d_90 ?? null;
  return {
    ret_50: r50,
    ret_10: r10,
    ret_90: r90,
    price_10: calcPx(sum.price_2d_10 ?? sum.price_10, r10),
    price_50: calcPx(sum.price_2d_50 ?? sum.price_50, r50),
    price_90: calcPx(sum.price_2d_90 ?? sum.price_90, r90),
    medPct: calcMedPct(r50),
    spreadPct: get2dSpreadPct(item),
    skew: sum.skew_2d ?? null,
  };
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
    const variant = m.badge_variant || (m.champion_role ? "badge-champion" : "badge-model-1head");
    const roleIcon = m.champion_role ? "🏆 " : "";
    return `<span class="badge ${escapeHtml(variant)}" title="Model: ${safeId}${champRole}">${roleIcon}${escapeHtml(m.badge_label)}</span>`;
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
  return `<button type="button" class="btn-shortlist-star ${activeCls} ${extraClass}" data-action="toggle-shortlist" data-ticker="${safeTicker}" title="${title}">${icon}</button>`;
}

export function fmtConeSharpe(sharpe) {
  if (sharpe === null || sharpe === undefined || isNaN(sharpe)) {
    return '<span class="text-muted">--</span>';
  }
  const val = Number(sharpe);
  const cls = val >= 0.35 ? "text-bull font-bold" : val >= 0 ? "text-main" : "text-bear";
  return `<span class="${cls} font-mono">${val.toFixed(2)}</span>`;
}

export function fmtWinProb(prob) {
  if (prob === null || prob === undefined || isNaN(prob)) {
    return '<span class="text-muted">--</span>';
  }
  const pct = Number(prob) <= 1.0 ? Number(prob) * 100 : Number(prob);
  const cls = pct >= 60 ? "text-bull font-bold" : pct >= 50 ? "text-main" : "text-bear";
  return `<span class="${cls} font-mono">${pct.toFixed(1)}%</span>`;
}

export function fmtConviction(score) {
  if (score === null || score === undefined || isNaN(score)) {
    return '<span class="text-muted">--</span>';
  }
  const val = Math.round(Number(score));
  const cls = val >= 75 ? "badge-conviction-high" : val >= 55 ? "badge-conviction-mid" : "badge-conviction-low";
  return `<span class="badge ${cls} font-mono">${val}</span>`;
}

export function fmtTermStructure(isAligned) {
  if (isAligned === true || isAligned === 1) {
    return '<span class="badge badge-bullish" title="Term alignment (monotonic sign across horizons 1d through 5d)">↑ Aligned</span>';
  } else if (isAligned === false || isAligned === 0) {
    return '<span class="badge badge-muted" title="Mixed term structure">Mixed</span>';
  }
  return '<span class="text-muted">--</span>';
}
