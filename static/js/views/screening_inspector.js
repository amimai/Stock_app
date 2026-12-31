/**
 * Screening Inspector View: Active Screen Inspector Panel with dynamic milestone columns,
 * Subtabs (Bullish, Bearish, Volatility, Indexes, Macro), Multi-Pass Consensus Metrics,
 * and Screener Modal Submission with Multi-Universe Presets & Async Job Polling.
 */

import { AppState, apiFetch, showToast, isShortlisted } from "../state.js";
import {
  escapeHtml,
  formatDate,
  isFiniteNumeric,
  fmtPct,
  fmtRetBadge,
  renderShortlistStar,
  fmtConeSharpe,
  fmtWinProb,
  fmtConviction,
  fmtTermStructure,
  renderTickerReliabilityBadge,
  passesReliabilityFilter,
  RELIABILITY_OVERFIT_CAVEAT,
} from "../formatters.js";
import {
  loadOverview,
  renderScreeningHistory,
  getDashboardFilters,
  computeItemMetricVal,
  matchesUniverseFilter,
  getTrackedMetadataMap,
} from "./dashboard.js";
import { openStockDetail } from "./stock_detail.js";
import { runTrackedJob } from "../jobs_poller.js";
import { STRATEGY_TOOLTIPS } from "../tooltips.js";

export async function loadUniversesCatalog() {
  try {
    const data = await apiFetch("/api/universes");
    AppState.universesCatalog = data;
    renderUniversePresetsAndCheckboxes();
  } catch (err) {
    console.warn("Could not load /api/universes catalog:", err);
  }
}

function bindScreenPresetControls() {
  document.querySelectorAll("#modalScreenPresetPills .preset-pill").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("#modalScreenPresetPills .preset-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      applyUniversePreset(btn.dataset.preset);
    };
  });

  const univSelect = document.getElementById("modalScreenUniverse");
  if (univSelect && !univSelect.dataset.shortlistBound) {
    univSelect.dataset.shortlistBound = "1";
    univSelect.addEventListener("change", () => {
      if (univSelect.value === "shortlist") {
        document.querySelectorAll("#modalScreenPresetPills .preset-pill").forEach((b) => {
          b.classList.toggle("active", b.dataset.preset === "shortlist");
        });
        applyUniversePreset("shortlist");
      } else {
        document.getElementById("btnPresetShortlist")?.classList.remove("active");
      }
    });
  }
}

export function renderUniversePresetsAndCheckboxes() {
  bindScreenPresetControls();
  const cat = AppState.universesCatalog;
  const container = document.getElementById("modalScreenUniverseCheckboxes");
  if (!cat || !container) return;

  const universes = cat.universes || [];
  if (!universes.length) return;

  const isShortlistActive = document.getElementById("modalScreenUniverse")?.value === "shortlist";
  container.innerHTML = universes
    .map((u) => {
      const uId = typeof u === "string" ? u : u.id || u.name;
      const uLabel = typeof u === "string" ? u.toUpperCase() : u.label || u.name || u.id;
      const countStr = u.count ? ` (${u.count})` : "";
      return `
        <label class="universe-chk-label">
          <input type="checkbox" name="screen_univ" value="${escapeHtml(uId)}" ${isShortlistActive ? "" : "checked"} />
          ${escapeHtml(uLabel)}${escapeHtml(countStr)}
        </label>
      `;
    })
    .join("");

  container.querySelectorAll('input[name="screen_univ"]').forEach((cb) => {
    cb.addEventListener("change", () => {
      if (cb.checked) {
        const univSelect = document.getElementById("modalScreenUniverse");
        if (univSelect && univSelect.value === "shortlist") {
          univSelect.value = "all";
        }
        document.getElementById("btnPresetShortlist")?.classList.remove("active");
      }
    });
  });
}

export function applyUniversePreset(presetKey) {
  const checkboxes = document.querySelectorAll('#modalScreenUniverseCheckboxes input[name="screen_univ"]');
  const univSelect = document.getElementById("modalScreenUniverse");
  const wasShortlist = univSelect?.value === "shortlist";

  if (presetKey === "shortlist") {
    checkboxes.forEach((cb) => {
      cb.checked = false;
    });
    if (univSelect) univSelect.value = "shortlist";

    const shortlistSize = AppState.shortlistTickers?.size || 0;
    const minPriceEl = document.getElementById("modalScreenMinPrice");
    const minAdvEl = document.getElementById("modalScreenMinAdv");
    const maxSecEl = document.getElementById("modalScreenMaxSector");
    const cohortEl = document.getElementById("modalScreenCohortFraction");
    const termEl = document.getElementById("modalScreenTermAlignment");
    const saveAllEl = document.getElementById("modalScreenSaveAll");
    const topNEl = document.getElementById("modalScreenTopN");

    if (minPriceEl) minPriceEl.value = "0";
    if (minAdvEl) minAdvEl.value = "0";
    if (maxSecEl) maxSecEl.value = "0";
    if (cohortEl) cohortEl.value = "1.0";
    if (termEl) termEl.checked = false;
    if (saveAllEl) saveAllEl.checked = true;
    if (topNEl && shortlistSize > 0) {
      topNEl.value = String(Math.max(10, Math.min(50, shortlistSize)));
    }
    return;
  }

  if (wasShortlist) {
    if (univSelect) univSelect.value = "all";
    const minPriceEl = document.getElementById("modalScreenMinPrice");
    const minAdvEl = document.getElementById("modalScreenMinAdv");
    const maxSecEl = document.getElementById("modalScreenMaxSector");
    const cohortEl = document.getElementById("modalScreenCohortFraction");
    const termEl = document.getElementById("modalScreenTermAlignment");
    const saveAllEl = document.getElementById("modalScreenSaveAll");
    if (minPriceEl && minPriceEl.value === "0") minPriceEl.value = "5.0";
    if (minAdvEl && minAdvEl.value === "0") minAdvEl.value = "5.0";
    if (maxSecEl && maxSecEl.value === "0") maxSecEl.value = "3";
    if (cohortEl && cohortEl.value === "1.0") cohortEl.value = "0.50";
    if (termEl) termEl.checked = true;
    if (saveAllEl) saveAllEl.checked = false;
  }

  const cat = AppState.universesCatalog;
  const presets = Array.isArray(cat?.presets) ? cat.presets : [];
  const foundPreset = presets.find((p) => p.id === presetKey);

  let targetUniverses = [];
  if (foundPreset && Array.isArray(foundPreset.universes)) {
    targetUniverses = foundPreset.universes;
  } else if (presetKey === "all") {
    checkboxes.forEach((cb) => (cb.checked = true));
    return;
  } else if (presetKey === "us_core") {
    targetUniverses = ["sp500", "nasdaq100"];
  } else if (presetKey === "us_broad") {
    targetUniverses = ["sp500", "nasdaq100", "russell2000"];
  } else if (presetKey === "europe") {
    targetUniverses = ["ftse100", "dax40", "cac40", "stoxx50"];
  } else if (presetKey === "asia") {
    targetUniverses = ["nikkei225", "kospi200", "hsi"];
  } else if (presetKey === "etfs_and_indexes" || presetKey === "indexes") {
    targetUniverses = ["etf_proxies", "indexes"];
  }

  checkboxes.forEach((cb) => {
    cb.checked = targetUniverses.some((u) => cb.value.toLowerCase().includes(u.toLowerCase()));
  });
}

export function openScreenModalForShortlist() {
  const count = AppState.shortlistTickers?.size || 0;
  if (count === 0) {
    showToast("Your Shortlist is empty — star (★) stocks first to screen your shortlist.", true);
    return;
  }
  bindScreenPresetControls();
  document.querySelectorAll("#modalScreenPresetPills .preset-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.preset === "shortlist");
  });
  applyUniversePreset("shortlist");
  document.getElementById("screenModal")?.classList.remove("hidden");
}

export function updateRankingPreviewBox() {
  const previewBox = document.getElementById("modalScreenRankingPreview");
  const modeSelect = document.getElementById("modalScreenRankingMode");
  if (!previewBox || !modeSelect) return;

  const mode = modeSelect.value || "cone_sharpe";
  const tipKey = `mode_${mode}`;
  const tip = STRATEGY_TOOLTIPS[tipKey] || STRATEGY_TOOLTIPS.mode_cone_sharpe;

  previewBox.innerHTML = `
    <div style="font-weight: 700; color: #38bdf8; margin-bottom: 2px;">
      Objective: ${escapeHtml(tip.title)}
    </div>
    <div style="font-family: monospace; color: #a5f3fc; font-size: 11px; margin-bottom: 4px;">
      ${escapeHtml(tip.formula || "")}
    </div>
    <div style="color: #cbd5e1; font-size: 11.5px;">
      ${Array.isArray(tip.strategy) ? escapeHtml(tip.strategy[0]) : escapeHtml(tip.strategy || "")}
    </div>
  `;
}

let _inspectRequestSeq = 0;
let _inspectAbortController = null;

export function cancelPendingScreenInspection() {
  _inspectRequestSeq += 1;
  if (_inspectAbortController) {
    _inspectAbortController.abort();
    _inspectAbortController = null;
  }
}

export async function inspectScreeningRun(runId) {
  const reqSeq = ++_inspectRequestSeq;
  if (_inspectAbortController) {
    _inspectAbortController.abort();
  }
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  _inspectAbortController = controller;

  try {
    const fetchOpts = controller ? { signal: controller.signal } : {};
    const data = await apiFetch(`/api/screen/${encodeURIComponent(runId)}`, fetchOpts);
    if (reqSeq !== _inspectRequestSeq) return;
    AppState.activeScreenRun = data.screening_run;
    renderScreeningHistory();
    renderScreenRunInspector();
  } catch (err) {
    if (reqSeq !== _inspectRequestSeq || err?.name === "AbortError") return;
    showToast("Could not load screening run: " + err.message, true);
  } finally {
    if (_inspectAbortController === controller) {
      _inspectAbortController = null;
    }
  }
}

export function renderScreenRunInspector() {
  const panel = document.getElementById("screenRunInspectorPanel");
  const run = AppState.activeScreenRun;
  if (!panel || !run) {
    panel?.classList.add("hidden");
    return;
  }
  panel.classList.remove("hidden");
  const res = run.results || {};
  let tab = AppState.activeScreenTab || "bullish";

  // Check if macro assets present to toggle the Macro subtab
  const macroSubtab = document.getElementById("subtabScreenMacro");
  const hasMacro = Boolean(
    (Array.isArray(res.macro_assets) && res.macro_assets.length) ||
    (Array.isArray(res.macro) && res.macro.length)
  );
  if (macroSubtab) {
    macroSubtab.classList.toggle("hidden", !hasMacro);
  }
  if (!hasMacro && tab === "macro") {
    tab = "bullish";
    AppState.activeScreenTab = "bullish";
  }
  panel.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.screentab === tab);
  });

  const rawRows =
    tab === "bullish"
      ? res.top_bullish || []
      : tab === "bearish"
      ? res.top_bearish || []
      : tab === "volatility"
      ? res.top_volatility || []
      : tab === "macro"
      ? res.macro_assets || res.macro || []
      : res.indexes || [];

  const relMap = run.ticker_reliability || {};
  const trackedMeta = getTrackedMetadataMap();
  const f = getDashboardFilters();
  const getRowReliability = (row) => {
    const sym = String(row?.ticker || "").trim().toUpperCase();
    return relMap[sym] ?? trackedMeta.get(sym)?.reliability ?? null;
  };

  // Unified reliability filter from top dashboard bar (with legacy fallback for isolated unit tests)
  const rawLegacyMinIc = document.getElementById("filterScreenMinIc")?.value?.trim() ?? "";
  const rawLegacyMinHr = document.getElementById("filterScreenMinHitRate")?.value?.trim() ?? "";
  const screenMinIc =
    f.minIc !== null
      ? f.minIc
      : rawLegacyMinIc !== "" && Number.isFinite(Number(rawLegacyMinIc))
      ? Number(rawLegacyMinIc)
      : null;
  const screenMinHrPct =
    f.minHitRatePct !== null
      ? f.minHitRatePct
      : rawLegacyMinHr !== "" && Number.isFinite(Number(rawLegacyMinHr))
      ? Number(rawLegacyMinHr)
      : null;
  const screenKeepUnrated =
    f.keepUnrated || Boolean(document.getElementById("filterScreenKeepUnrated")?.checked);

  const rows = rawRows.filter((r) => {
    const sym = String(r?.ticker || "").trim().toUpperCase();
    const meta = trackedMeta.get(sym);
    const sector = r.sector || meta?.sector || "";
    const universe = r.universe || meta?.universe || "";
    const rel = getRowReliability(r);

    if (f.shortlistOnly && !isShortlisted(r.ticker)) return false;

    if (f.searchUpper) {
      const match =
        sym.includes(f.searchUpper) ||
        String(r.name || meta?.name || "").toUpperCase().includes(f.searchUpper) ||
        sector.toUpperCase().includes(f.searchUpper) ||
        universe.toUpperCase().includes(f.searchUpper);
      if (!match) return false;
    }

    if (f.sector !== "all" && sector !== f.sector) return false;

    const effectiveUniverse = universe || run.universe || "";
    if (f.universeLower !== "all" && !matchesUniverseFilter(effectiveUniverse, f.universeLower)) {
      return false;
    }

    if (f.minBound !== null || f.maxBound !== null) {
      const val = computeItemMetricVal({ latest_summary: r }, f.horizon, f.mode);
      if (val === null) return false;
      if (f.minBound !== null && val < f.minBound) return false;
      if (f.maxBound !== null && val > f.maxBound) return false;
    }

    const isContextOnlyRow =
      tab === "indexes" ||
      tab === "macro" ||
      Boolean(r.is_context_only) ||
      sym.startsWith("^") ||
      sym.endsWith("=X") ||
      sym.endsWith("=F");

    if (
      !isContextOnlyRow &&
      !passesReliabilityFilter(rel, {
        minIc: screenMinIc,
        minHitRatePct: screenMinHrPct,
        keepUnrated: screenKeepUnrated,
      })
    ) {
      return false;
    }

    return true;
  });

  if (f.metricSort === "desc" || f.metricSort === "asc") {
    rows.sort((a, b) => {
      const vA = computeItemMetricVal({ latest_summary: a }, f.horizon, f.mode);
      const vB = computeItemMetricVal({ latest_summary: b }, f.horizon, f.mode);
      if (vA === null && vB === null) return 0;
      if (vA === null) return 1;
      if (vB === null) return -1;
      return f.metricSort === "desc" ? vB - vA : vA - vB;
    });
  }

  const screenCountEl = document.getElementById("screenFilterCountBadge");
  if (screenCountEl) {
    if (rows.length < rawRows.length) {
      screenCountEl.textContent = `Showing ${rows.length} / ${rawRows.length}`;
      screenCountEl.className = "badge badge-manual tracked-count-badge";
    } else {
      screenCountEl.textContent = `${rawRows.length} instruments`;
      screenCountEl.className = "badge badge-universe tracked-count-badge";
    }
  }

  // Synchronize rapid navigation list for [ and ] stepping
  AppState.activeNavigationList = rows.map((r) => r.ticker).filter(Boolean);
  AppState.activeNavigationContext = "screen";

  // Dynamic milestone discovery
  const milestones =
    Array.isArray(res.milestones) && res.milestones.length
      ? res.milestones.map(Number)
      : Array.isArray(run.milestones) && run.milestones.length
      ? run.milestones.map(Number)
      : rawRows[0]?.ret_3d_50 !== undefined || rawRows[0]?.cum3d_ret_50 !== undefined
      ? [1, 2, 3, 5]
      : [1, 2, 5, 20];
  const unit = run.horizon_unit || res.horizon_unit || "d";
  const safeUnit = escapeHtml(unit);

  const numPasses = Number(run.num_passes || res.num_passes || 1);
  const isMultiPass = numPasses > 1;

  const titleEl = document.getElementById("screenInspectorTitle");
  if (titleEl) {
    const multiPassBadge = isMultiPass ? ` [${numPasses}-Pass Consensus]` : "";
    titleEl.textContent = `Screening Call #${run.id} — Universe: ${(run.universe || "all").toUpperCase()}${multiPassBadge}`;
  }

  const metaEl = document.getElementById("screenInspectorMeta");
  if (metaEl) {
    const rankingMode = run.ranking_mode || res.ranking_mode;
    const objectiveStr = rankingMode ? ` • Objective: ${String(rankingMode).toUpperCase()}` : "";
    const rf = res.reliability_filter;
    let relFilterStr = "";
    if (rf && rf.active) {
      const fParts = [];
      if (rf.min_ticker_ic !== null && rf.min_ticker_ic !== undefined) {
        fParts.push(`IC≥${Number(rf.min_ticker_ic).toFixed(2)}`);
      }
      if (rf.min_ticker_hit_rate !== null && rf.min_ticker_hit_rate !== undefined) {
        fParts.push(`HR≥${(Number(rf.min_ticker_hit_rate) * 100).toFixed(0)}%`);
      }
      if (fParts.length) {
        relFilterStr = ` • Pre-filter: ${fParts.join(", ")} (excluded ${rf.excluded_count || 0})`;
      }
    }
    metaEl.textContent = `Executed ${formatDate(run.created_at)} • Milestones: ${milestones.join(", ")}${unit}${objectiveStr}${relFilterStr} • Screened ${run.total_screened || 0}/${run.total_candidates || 0} instruments in ${run.duration_sec || 0}s`;
  }

  const theadRow = document.getElementById("screenInspectorTheadRow");
  const tbody = document.getElementById("screenInspectorTbody");
  const relThTitle = escapeHtml(`Historical rolling backtest reliability for this ticker. ${RELIABILITY_OVERFIT_CAVEAT}`);

  if (tab === "volatility") {
    if (theadRow) {
      const spreadStep = milestones.length > 1 ? milestones[1] : (milestones[0] || 2);
      theadRow.innerHTML = `
        <th style="width: 28px;">Pin</th>
        <th>Ticker</th>
        <th>Name</th>
        <th>Last Px</th>
        <th>${escapeHtml(spreadStep)}${safeUnit} Spread</th>
        <th>Downside (10%)</th>
        <th>Median (50%)</th>
        <th>Upside (90%)</th>
        <th>Conviction</th>
        <th title="${relThTitle}">Reliability</th>
        <th>Action</th>
      `;
    }
    if (!rows.length) {
      const resetHtml = rawRows.length
        ? ` <button type="button" class="btn btn-xs btn-secondary" style="margin-left:8px;" data-action="reset-filters">Reset Filters</button>`
        : "";
      tbody.innerHTML = `<tr><td colspan="11" style="text-align:center;padding:14px;" class="text-muted">No instruments in this category.${resetHtml}</td></tr>`;
      return;
    }
    tbody.innerHTML = rows
      .map((r) => {
        const spreadVal =
          r.volatility_spread !== undefined && r.volatility_spread !== null
            ? (Number(r.volatility_spread) * 100).toFixed(2)
            : "--";
        const p10Str = isFiniteNumeric(r.price_10)
          ? `$${Number(r.price_10).toFixed(2)} (${fmtRetBadge(r.cum2d_ret_10 ?? r.ret_10)})`
          : "--";
        const p50Str = isFiniteNumeric(r.price_50)
          ? `$${Number(r.price_50).toFixed(2)} (${fmtRetBadge(r.cum2d_ret_50 ?? r.ret_50)})`
          : "--";
        const p90Str = isFiniteNumeric(r.price_90)
          ? `$${Number(r.price_90).toFixed(2)} (${fmtRetBadge(r.cum2d_ret_90 ?? r.ret_90)})`
          : "--";
        const safeTicker = escapeHtml(r.ticker);
        const safeName = escapeHtml(r.name || r.ticker || "--");
        const isPinned = isShortlisted(r.ticker);

        return `
        <tr class="clickable-row" data-action="open-stock" data-ticker="${safeTicker}">
          <td class="col-nowrap" style="text-align:center;">${renderShortlistStar(r.ticker, isPinned)}</td>
          <td class="col-nowrap"><strong>${safeTicker}</strong></td>
          <td class="col-truncate" title="${safeName}">${safeName}</td>
          <td class="col-nowrap">$${Number(r.last_close || 0).toFixed(2)}</td>
          <td class="col-nowrap"><span class="badge badge-volatility font-mono">${spreadVal}% spread</span></td>
          <td class="col-nowrap font-mono">${p10Str}</td>
          <td class="col-nowrap font-mono">${p50Str}</td>
          <td class="col-nowrap font-mono">${p90Str}</td>
          <td class="col-nowrap">${fmtConviction(r.conviction_score)}</td>
          <td class="col-nowrap">${renderTickerReliabilityBadge(getRowReliability(r), { compact: true })}</td>
          <td class="col-nowrap">
            <div class="row-actions">
              <button class="btn btn-xs active" data-action="open-stock" data-ticker="${safeTicker}">View Cone</button>
            </div>
          </td>
        </tr>`;
      })
      .join("");
  } else {
    // Dynamic Milestone + Multi-Pass Consensus Columns
    if (theadRow) {
      const milestoneColsHtml = milestones
        .map((m) => `<th>${m === 0 ? "T+0 (Close)" : `${escapeHtml(m)}${safeUnit} (50%)`}</th>`)
        .join("");

      theadRow.innerHTML = `
        <th style="width: 28px;">Pin</th>
        <th>Ticker</th>
        <th>Name</th>
        <th>Last Px</th>
        ${milestoneColsHtml}
        <th>Conviction</th>
        ${isMultiPass ? `<th>Hit Rate</th>` : ""}
        <th>Win Prob</th>
        <th>Cone Sharpe</th>
        <th>Term</th>
        <th>Sector Alpha</th>
        <th>80% Range</th>
        <th title="${relThTitle}">Reliability</th>
        <th>Action</th>
      `;
    }

    if (!rows.length) {
      const totalColSpan = 12 + milestones.length + (isMultiPass ? 1 : 0);
      const resetHtml = rawRows.length
        ? ` <button type="button" class="btn btn-xs btn-secondary" style="margin-left:8px;" data-action="reset-filters">Reset Filters</button>`
        : "";
      tbody.innerHTML = `<tr><td colspan="${totalColSpan}" style="text-align:center;padding:14px;" class="text-muted">No instruments in this category.${resetHtml}</td></tr>`;
      return;
    }

    tbody.innerHTML = rows
      .map((r) => {
        const safeTicker = escapeHtml(r.ticker);
        const safeName = escapeHtml(r.name || r.ticker || "--");
        const isPinned = isShortlisted(r.ticker);

        const getMilestoneRet = (m) => {
          const hKey = `${m}${unit}`;
          if (r.horizons && r.horizons[hKey] && r.horizons[hKey].ret_50 !== undefined) {
            return r.horizons[hKey].ret_50;
          }
          if (m === 0) return r.horizons?.["0d"]?.ret_50 ?? r.ret_0d_50 ?? r.day0_ret_50 ?? 0.0;
          if (m === 1) return r.day1_ret_50 ?? r.ret_1d_50 ?? r.ret_1h_50;
          if (m === 2) return r.cum2d_ret_50 ?? r.ret_2d_50 ?? r.ret_2h_50;
          if (m === 3) return r.cum3d_ret_50 ?? r.ret_3d_50 ?? r.ret_3h_50;
          if (m === 5) return r.cum5d_ret_50 ?? r.ret_5d_50 ?? r.ret_5h_50;
          if (m === 20) return r.cum20d_ret_50 ?? r.ret_20d_50;
          return (
            r[`cum${m}d_ret_50`] ??
            r[`ret_${m}d_50`] ??
            r[`ret_${m}${unit}_50`] ??
            r[`day${m}_ret_50`] ??
            null
          );
        };

        const milestoneCellsHtml = milestones
          .map((m) => `<td class="col-nowrap">${fmtRetBadge(getMilestoneRet(m))}</td>`)
          .join("");

        const p10Str = isFiniteNumeric(r.price_10) ? `$${Number(r.price_10).toFixed(2)}` : "--";
        const p90Str = isFiniteNumeric(r.price_90) ? `$${Number(r.price_90).toFixed(2)}` : "--";

        // Multi-pass hit rate
        const hitRateStr =
          r.hit_rate !== undefined && r.hit_rate !== null
            ? `${Math.round(Number(r.hit_rate) * 100)}%`
            : r.hits !== undefined && r.hits !== null && Number(r.appearances) > 0
            ? `${escapeHtml(r.hits)}/${escapeHtml(r.appearances)}`
            : "--";

        // Sector Alpha badge
        const sectorAlpha = r.sector_alpha ?? r.sector_relative_return ?? null;
        const sectorAlphaHtml =
          sectorAlpha !== null && sectorAlpha !== undefined
            ? fmtRetBadge(sectorAlpha)
            : '<span class="text-muted">--</span>';

        return `
        <tr class="clickable-row" data-action="open-stock" data-ticker="${safeTicker}">
          <td class="col-nowrap" style="text-align:center;">${renderShortlistStar(r.ticker, isPinned)}</td>
          <td class="col-nowrap"><strong>${safeTicker}</strong></td>
          <td class="col-truncate" title="${safeName}">${safeName}</td>
          <td class="col-nowrap">$${Number(r.last_close || 0).toFixed(2)}</td>
          ${milestoneCellsHtml}
          <td class="col-nowrap">${fmtConviction(r.conviction_score ?? r.composite_score)}</td>
          ${isMultiPass ? `<td class="col-nowrap font-mono">${hitRateStr}</td>` : ""}
          <td class="col-nowrap">${fmtWinProb(r.win_probability ?? r.win_prob)}</td>
          <td class="col-nowrap">${fmtConeSharpe(r.cone_sharpe ?? r.sharpe_cone)}</td>
          <td class="col-nowrap">${fmtTermStructure(r.term_aligned ?? r.is_term_aligned ?? r.aligned)}</td>
          <td class="col-nowrap">${sectorAlphaHtml}</td>
          <td class="text-muted col-nowrap range-span font-mono">${p10Str}–${p90Str}</td>
          <td class="col-nowrap">${renderTickerReliabilityBadge(getRowReliability(r), { compact: true })}</td>
          <td class="col-nowrap">
            <div class="row-actions">
              <button class="btn btn-xs active" data-action="open-stock" data-ticker="${safeTicker}">View Cone</button>
            </div>
          </td>
        </tr>`;
      })
      .join("");
  }
}

export async function submitScreenModal() {
  const btn = document.getElementById("btnSubmitScreenModal");

  // Read selected universes from checkboxes if any, else fall back to dropdown
  const checkedUnivs = Array.from(
    document.querySelectorAll('#modalScreenUniverseCheckboxes input[name="screen_univ"]:checked')
  ).map((cb) => cb.value);
  const dropdownUniv = document.getElementById("modalScreenUniverse")?.value || "all";
  const universes = checkedUnivs.length ? checkedUnivs : [dropdownUniv];

  if (
    universes.length === 1 &&
    String(universes[0]).toLowerCase() === "shortlist" &&
    (AppState.shortlistTickers?.size || 0) === 0
  ) {
    showToast("Your Shortlist is empty — star (★) stocks first to screen your shortlist.", true);
    return;
  }

  const topN = Number(document.getElementById("modalScreenTopN")?.value?.trim() || "10");
  if (!Number.isInteger(topN) || topN < 1 || topN > 500) {
    showToast("Top N must be a whole number between 1 and 500.", true);
    return;
  }
  const minPrice = Number(document.getElementById("modalScreenMinPrice")?.value?.trim() || "5.0");
  if (!Number.isFinite(minPrice) || minPrice < 0) {
    showToast("Minimum Stock Price must be a non-negative number.", true);
    return;
  }
  const minAdv = Number(document.getElementById("modalScreenMinAdv")?.value?.trim() || "5.0");
  if (!Number.isFinite(minAdv) || minAdv < 0) {
    showToast("Min 20d ADV ($M USD) must be a non-negative number.", true);
    return;
  }
  const rankingMode = document.getElementById("modalScreenRankingMode")?.value || "cone_sharpe";
  const rawTargetHorizon = document.getElementById("modalScreenHorizon")?.value || "auto";
  const targetHorizon = rawTargetHorizon === "auto" ? null : rawTargetHorizon;
  const numPasses = Number(document.getElementById("modalScreenNumPasses")?.value?.trim() || "6");
  if (!Number.isInteger(numPasses) || numPasses < 1 || numPasses > 100) {
    showToast("Num Passes must be a whole number between 1 and 100.", true);
    return;
  }
  const cohortFraction = Number(document.getElementById("modalScreenCohortFraction")?.value?.trim() || "0.50");
  if (!Number.isFinite(cohortFraction) || cohortFraction <= 0 || cohortFraction > 1) {
    showToast("Cohort Fraction must be between 0 and 1.", true);
    return;
  }
  const maxPerSector = Number(document.getElementById("modalScreenMaxSector")?.value?.trim() || "3");
  if (!Number.isInteger(maxPerSector) || maxPerSector < 0 || maxPerSector > 100) {
    showToast("Max Stocks Per Sector must be a whole number (0 for unlimited).", true);
    return;
  }
  const termAlignment = Boolean(document.getElementById("modalScreenTermAlignment")?.checked);
  const saveAll = Boolean(document.getElementById("modalScreenSaveAll")?.checked);
  const refreshData = Boolean(document.getElementById("modalScreenRefreshData")?.checked);
  const allowPartialDaily = Boolean(document.getElementById("modalScreenAllowPartialDaily")?.checked);
  const modelRun = document.getElementById("modalScreenModel")?.value || null;

  const rawMinIc = document.getElementById("modalScreenMinIc")?.value?.trim();
  if (rawMinIc !== "" && rawMinIc !== undefined && !Number.isFinite(Number(rawMinIc))) {
    showToast("Min Backtest IC must be between -1.0 and 1.0.", true);
    return;
  }
  const minTickerIc =
    rawMinIc !== "" && rawMinIc !== undefined ? Number(rawMinIc) : null;

  const rawMinHr = document.getElementById("modalScreenMinHitRate")?.value?.trim();
  let minTickerHitRate = null;
  if (rawMinHr !== "" && rawMinHr !== undefined) {
    const parsedHr = Number(rawMinHr);
    if (!Number.isFinite(parsedHr) || parsedHr < 0 || parsedHr > 100) {
      showToast("Min Directional Hit Rate (%) must be between 0 and 100.", true);
      return;
    }
    minTickerHitRate = parsedHr / 100.0;
  }
  const keepUnratedReliability = Boolean(document.getElementById("modalScreenKeepUnrated")?.checked);

  if (minTickerIc !== null && (minTickerIc < -1 || minTickerIc > 1)) {
    showToast("Min Backtest IC must be between -1.0 and 1.0.", true);
    return;
  }

  btn.disabled = true;
  btn.textContent = "Screening Universe...";
  document.getElementById("screenModal")?.classList.add("hidden");

  try {
    const payload = {
      universes,
      universe: universes[0] || dropdownUniv,
      top_n: topN,
      min_price: minPrice,
      min_adv_usd: Number.isFinite(minAdv) ? Math.max(0, minAdv * 1_000_000) : 0,
      ranking_mode: rankingMode,
      target_horizon: targetHorizon,
      num_passes: numPasses,
      cohort_fraction: cohortFraction,
      max_per_sector: maxPerSector,
      require_term_alignment: termAlignment,
      save_all_screened: saveAll,
      refresh_data: refreshData,
      allow_partial_daily: allowPartialDaily,
      min_ticker_ic: minTickerIc,
      min_ticker_hit_rate: minTickerHitRate,
      keep_unrated_reliability: keepUnratedReliability,
      model_run: modelRun,
      async_job: true,
    };

    const startPromise = apiFetch("/api/screen", {
      method: "POST",
      body: JSON.stringify(payload),
    });

    const res = await runTrackedJob(startPromise, { suppressErrorToast: true });
    const runData = res?.screening_run || res;
    if (runData && runData.id) {
      cancelPendingScreenInspection();
      AppState.activeScreenRun = runData;
      showToast(
        `Screening Call #${runData.id} completed (${runData.total_screened || 0} instruments in ${runData.duration_sec || 0}s)`
      );
      await loadOverview();
      renderScreenRunInspector();
    }
  } catch (err) {
    if (err?.code !== "JOB_SUPERSEDED" && err?.code !== "JOB_CANCELLED") {
      showToast("Screening error: " + err.message, true);
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Screening Call";
  }
}
