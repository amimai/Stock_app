/**
 * Main Dashboard View: Unified Top Filter Panel, KPI Summary, Tracked Stocks Table,
 * Parquet Memory Explorer, Screening Call History, and Specific Prediction Call History.
 */

import { AppState, apiFetch, showToast, isShortlisted, toggleShortlist, updateShortlistBadges, syncShortlistButtonStates } from "../state.js";
import {
  escapeHtml,
  formatDate,
  isFiniteNumeric,
  fmtPct,
  fmtRetBadge,
  get2dMedianPct,
  getHorizonMetrics,
  computeHorizonWinProbPct,
  renderModelBadge,
  renderCategoryBadges,
  renderShortlistStar,
  fmtConeSharpe,
  fmtWinProb,
  renderTickerReliabilityBadge,
  passesReliabilityFilter,
} from "../formatters.js";
import { openStockDetail, quickRunPrediction } from "./stock_detail.js";
import { inspectScreeningRun, renderScreenRunInspector, cancelPendingScreenInspection } from "./screening_inspector.js";

let overviewReqId = 0;
let overviewAbortController = null;
let parquetSearchReqId = 0;
let parquetSearchAbortController = null;
let filterPersistTimer = null;
let filterSaveStatusTimer = null;
let prefsReqSeq = 0;
let pendingOverviewSettled = false;
let pendingParquetSettled = false;

export function clearPendingSavedFilter(key = null) {
  if (!AppState.pendingSavedFilters) return;
  if (!key) {
    AppState.pendingSavedFilters = null;
    return;
  }
  delete AppState.pendingSavedFilters[key];
  if (Object.keys(AppState.pendingSavedFilters).length === 0) {
    AppState.pendingSavedFilters = null;
  }
}

function fmtUsdPrice(val) {
  return isFiniteNumeric(val) ? `$${Number(val).toFixed(2)}` : "--";
}

function setValidatedSelectValue(el, desiredVal, fallbackVal = "all") {
  if (!el) return fallbackVal;
  const target = desiredVal || fallbackVal;
  if (el.options && el.options.length > 0) {
    const exists = Array.from(el.options).some((o) => o.value === target);
    el.value = exists ? target : fallbackVal;
  } else {
    el.value = target;
  }
  return el.value;
}

const LOCAL_STORAGE_FILTERS_KEY = "stock_app_dashboard_filters_v1";

function readLocalCachedFilters() {
  try {
    if (typeof localStorage === "undefined") return null;
    const raw = localStorage.getItem(LOCAL_STORAGE_FILTERS_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch (_) {
    return null;
  }
}

function writeLocalCachedFilters(settingsDoc) {
  try {
    if (typeof localStorage === "undefined") return;
    localStorage.setItem(LOCAL_STORAGE_FILTERS_KEY, JSON.stringify(settingsDoc));
  } catch (_) {}
}

function showFilterSaveStatus(text = "✓ Saved", durationMs = 2400) {
  const el = document.getElementById("dashFilterSaveStatus");
  if (!el) return;
  el.textContent = text;
  el.classList.remove("hidden");
  clearTimeout(filterSaveStatusTimer);
  if (durationMs > 0) {
    filterSaveStatusTimer = setTimeout(() => {
      el.classList.add("hidden");
    }, durationMs);
  }
}

export function serializeDashboardFilters() {
  const f = getDashboardFilters();
  const bodyEl = document.getElementById("dashFilterBody");
  const collapsed = Boolean(bodyEl && bodyEl.classList.contains("hidden"));
  const pending = AppState.pendingSavedFilters || {};
  return {
    search: f.search,
    modelRun: f.modelRun !== "all" ? f.modelRun : pending.modelRun || "all",
    universe: f.universe || "all",
    sector: f.sector !== "all" ? f.sector : pending.sector || "all",
    sourceSignal: f.sourceSignal || "all",
    anchorDate: f.anchorDate !== "all" ? f.anchorDate : pending.anchorDate || "all",
    horizon: f.horizon || "2d",
    mode: f.mode || "directional",
    metricRange: f.metricRange || "all",
    metricMin: f.metricMinRaw || "",
    metricMax: f.metricMaxRaw || "",
    metricSort: f.metricSort || "none",
    minIc: document.getElementById("filterTrackedMinIc")?.value?.trim() ?? "",
    minHitRate: document.getElementById("filterTrackedMinHitRate")?.value?.trim() ?? "",
    keepUnrated: f.keepUnrated,
    shortlistOnly: f.shortlistOnly,
    collapsed,
  };
}

export function renderDashboardPresetDropdown() {
  const sel = document.getElementById("dashFilterPresetSelect");
  const delBtn = document.getElementById("btnDeleteDashPreset");
  const presets = Array.isArray(AppState.dashboardFilterPresets)
    ? AppState.dashboardFilterPresets
    : [];
  const activeName = AppState.activeFilterPresetName || "";

  if (sel) {
    let html = '<option value="">Saved Presets...</option>';
    presets.forEach((p) => {
      const safeName = escapeHtml(p.name);
      const selectedAttr =
        activeName && p.name.toLowerCase() === activeName.toLowerCase() ? " selected" : "";
      html += `<option value="${safeName}"${selectedAttr}>${safeName}</option>`;
    });
    sel.innerHTML = html;
    if (activeName && presets.some((p) => p.name.toLowerCase() === activeName.toLowerCase())) {
      const matched = presets.find((p) => p.name.toLowerCase() === activeName.toLowerCase());
      sel.value = matched ? matched.name : "";
    } else {
      sel.value = "";
    }
  }
  if (delBtn) {
    delBtn.classList.toggle("hidden", !activeName);
  }
}

export function applySavedDashboardFilterState(rawState, { presetName = null } = {}) {
  if (!rawState || typeof rawState !== "object") return;
  const st = rawState;

  // 1. Horizon & Analysis Mode first (mode rebuilds metric range options!)
  const horizon = st.horizon || "2d";
  AppState.activeHorizon = horizon;
  document.querySelectorAll("#trackedHorizonToggle button").forEach((b) => {
    b.classList.toggle("active", b.dataset.horizon === horizon);
  });

  const mode = st.mode || "directional";
  setTrackedViewMode(mode, { skipApply: true });

  // 2. Static inputs & dropdowns
  const searchEl = document.getElementById("dashFilterSearch");
  if (searchEl) searchEl.value = st.search || "";

  const univEl = document.getElementById("parquetUniverseSelect");
  setValidatedSelectValue(univEl, st.universe, "all");

  const srcEl = document.getElementById("trackedFilterSelect");
  setValidatedSelectValue(srcEl, st.sourceSignal, "all");

  const rangeEl = document.getElementById("filterTracked2dRange");
  const minEl = document.getElementById("filterTracked2dMin");
  const maxEl = document.getElementById("filterTracked2dMax");
  const customRow = document.getElementById("filterTracked2dCustomRow");
  const appliedRange = setValidatedSelectValue(rangeEl, st.metricRange, "all");
  if (minEl) minEl.value = st.metricMin ?? "";
  if (maxEl) maxEl.value = st.metricMax ?? "";
  if (customRow) {
    customRow.style.display = appliedRange === "custom" ? "flex" : "none";
  }

  const sortEl = document.getElementById("filterTracked2dSort");
  setValidatedSelectValue(sortEl, st.metricSort, "none");

  const minIcEl = document.getElementById("filterTrackedMinIc");
  const minHrEl = document.getElementById("filterTrackedMinHitRate");
  const keepUnrEl = document.getElementById("filterTrackedKeepUnrated");
  if (minIcEl) minIcEl.value = st.minIc ?? "";
  if (minHrEl) minHrEl.value = st.minHitRate ?? "";
  if (keepUnrEl) keepUnrEl.checked = Boolean(st.keepUnrated);

  AppState.shortlistFilterActive = Boolean(st.shortlistOnly);
  document.getElementById("btnFilterShortlist")?.classList.toggle("active", AppState.shortlistFilterActive);

  // Collapse state
  const bodyEl = document.getElementById("dashFilterBody");
  const toggleBtn = document.getElementById("btnToggleDashFilters");
  if (bodyEl) {
    const isCollapsed = Boolean(st.collapsed);
    bodyEl.classList.toggle("hidden", isCollapsed);
    if (toggleBtn) {
      toggleBtn.setAttribute?.("aria-expanded", isCollapsed ? "false" : "true");
      toggleBtn.textContent = isCollapsed ? "▸ Show" : "▾ Hide";
    }
  }

  // 3. Dynamic dropdowns (modelRun, sector, anchorDate) — apply if present or queue pending
  const pending = {};
  const applyDynamicSelect = (elId, key, val) => {
    const desired = val || "all";
    const el = document.getElementById(elId);
    if (!el || desired === "all") {
      if (el) el.value = "all";
      return;
    }
    const hasOpt = Array.from(el.options || []).some((o) => o.value === desired);
    if (hasOpt) {
      el.value = desired;
    } else {
      el.value = "all";
      pending[key] = desired;
    }
  };
  applyDynamicSelect("trackedModelFilterSelect", "modelRun", st.modelRun);
  applyDynamicSelect("filterTrackedSector", "sector", st.sector);
  applyDynamicSelect("filterTrackedAnchorDate", "anchorDate", st.anchorDate);
  AppState.pendingSavedFilters = Object.keys(pending).length ? pending : null;
  pendingOverviewSettled = false;
  pendingParquetSettled = false;

  if (presetName !== null) {
    AppState.activeFilterPresetName = presetName || "";
    renderDashboardPresetDropdown();
  }
  renderDashboardFilterSummary();
}

export async function saveDashboardFiltersNow({ showFeedback = true } = {}) {
  clearTimeout(filterPersistTimer);
  filterPersistTimer = null;
  const seq = ++prefsReqSeq;
  const active = serializeDashboardFilters();
  const activePresetName = AppState.activeFilterPresetName || "";
  writeLocalCachedFilters({
    active,
    activePresetName,
    presets: AppState.dashboardFilterPresets || [],
  });
  try {
    const res = await apiFetch("/api/preferences/dashboard-filters", {
      method: "POST",
      body: JSON.stringify({ active, activePresetName }),
    });
    if (seq !== prefsReqSeq) return null;
    if (res?.settings) {
      AppState.dashboardFilterPresets = res.settings.presets || AppState.dashboardFilterPresets;
      AppState.activeFilterPresetName = res.settings.activePresetName || "";
      writeLocalCachedFilters(res.settings);
      renderDashboardPresetDropdown();
    }
    showFilterSaveStatus("✓ Saved");
    if (showFeedback) {
      showToast("Dashboard filter settings saved — retained across restarts");
    }
    return res?.settings || null;
  } catch (err) {
    if (seq !== prefsReqSeq) return null;
    if (showFeedback) {
      showToast("Failed to save filter settings: " + err.message, true);
    }
    return null;
  }
}

export function schedulePersistDashboardFilters() {
  if (!AppState.dashboardFiltersHydrated) return;
  const active = serializeDashboardFilters();
  writeLocalCachedFilters({
    active,
    activePresetName: AppState.activeFilterPresetName || "",
    presets: AppState.dashboardFilterPresets || [],
  });
  clearTimeout(filterPersistTimer);
  filterPersistTimer = setTimeout(() => {
    saveDashboardFiltersNow({ showFeedback: false });
  }, 350);
}

export async function loadSavedDashboardFilters() {
  const seq = ++prefsReqSeq;
  let settings = null;
  try {
    const res = await apiFetch("/api/preferences/dashboard-filters");
    if (seq !== prefsReqSeq) return null;
    if (res?.settings && typeof res.settings === "object") {
      settings = res.settings;
      writeLocalCachedFilters(settings);
    }
  } catch (_) {
    if (seq !== prefsReqSeq) return null;
    settings = readLocalCachedFilters();
  }

  if (settings) {
    AppState.dashboardFilterPresets = Array.isArray(settings.presets) ? settings.presets : [];
    AppState.activeFilterPresetName = settings.activePresetName || "";
    if (settings.active && typeof settings.active === "object") {
      applySavedDashboardFilterState(settings.active, {
        presetName: AppState.activeFilterPresetName,
      });
    }
    renderDashboardPresetDropdown();
  }

  AppState.dashboardFiltersHydrated = true;
  return settings;
}

export async function saveDashboardFilterPreset(name) {
  clearTimeout(filterPersistTimer);
  filterPersistTimer = null;
  const cleanName = String(name || "").trim();
  if (!cleanName) {
    showToast("Please enter a name for the filter preset.", true);
    return null;
  }
  const seq = ++prefsReqSeq;
  const filters = serializeDashboardFilters();
  try {
    const res = await apiFetch("/api/preferences/dashboard-filters/presets", {
      method: "POST",
      body: JSON.stringify({ name: cleanName, filters }),
    });
    if (seq !== prefsReqSeq) return null;
    if (res?.settings) {
      AppState.dashboardFilterPresets = res.settings.presets || [];
      AppState.activeFilterPresetName = res.settings.activePresetName || cleanName;
      writeLocalCachedFilters(res.settings);
      renderDashboardPresetDropdown();
    }
    showFilterSaveStatus(`✓ Saved "${cleanName}"`);
    showToast(`Saved filter preset "${cleanName}"`);
    return res?.settings || null;
  } catch (err) {
    if (seq !== prefsReqSeq) return null;
    showToast("Could not save filter preset: " + err.message, true);
    return null;
  }
}

export function applyDashboardFilterPreset(name) {
  clearTimeout(filterPersistTimer);
  filterPersistTimer = null;
  const cleanName = String(name || "").trim();
  if (!cleanName) {
    AppState.activeFilterPresetName = "";
    renderDashboardPresetDropdown();
    schedulePersistDashboardFilters();
    return;
  }
  const presets = AppState.dashboardFilterPresets || [];
  const found = presets.find((p) => p.name.toLowerCase() === cleanName.toLowerCase());
  if (!found) return;

  const prevModel = document.getElementById("trackedModelFilterSelect")?.value || "all";
  const prevSource = getOverviewSourceQueryParam();
  const prevUniverse = document.getElementById("parquetUniverseSelect")?.value || "all";
  const prevSearch = (document.getElementById("dashFilterSearch")?.value || "").trim();
  const prevSector = document.getElementById("filterTrackedSector")?.value || "all";
  const prevShortlist = Boolean(AppState.shortlistFilterActive);
  const prevMinIc = document.getElementById("filterTrackedMinIc")?.value?.trim() || "";
  const prevMinHr = document.getElementById("filterTrackedMinHitRate")?.value?.trim() || "";

  applySavedDashboardFilterState(found.filters, { presetName: found.name });

  const nextModel = document.getElementById("trackedModelFilterSelect")?.value || "all";
  const nextSource = getOverviewSourceQueryParam();
  const nextSourceSignal = document.getElementById("trackedFilterSelect")?.value || "all";
  const nextUniverse = document.getElementById("parquetUniverseSelect")?.value || "all";
  const nextSearch = (document.getElementById("dashFilterSearch")?.value || "").trim();
  const nextSector = document.getElementById("filterTrackedSector")?.value || "all";
  const nextShortlist = Boolean(AppState.shortlistFilterActive);
  const nextMinIc = document.getElementById("filterTrackedMinIc")?.value?.trim() || "";
  const nextMinHr = document.getElementById("filterTrackedMinHitRate")?.value?.trim() || "";

  if (AppState.activeScreenRun) {
    if (["bullish", "bearish", "volatility"].includes(nextSourceSignal)) {
      AppState.activeScreenTab = nextSourceSignal;
    } else if (nextSourceSignal === "index") {
      AppState.activeScreenTab = "indexes";
    }
  }

  const nextPendingSector = AppState.pendingSavedFilters?.sector || null;
  const nextPendingModel = AppState.pendingSavedFilters?.modelRun || null;

  const reloadOverview =
    prevModel !== nextModel || prevSource !== nextSource || Boolean(nextPendingModel);
  const reloadParquet =
    prevUniverse !== nextUniverse ||
    prevSearch !== nextSearch ||
    prevModel !== nextModel ||
    prevSector !== nextSector ||
    Boolean(nextPendingSector) ||
    prevShortlist !== nextShortlist ||
    prevMinIc !== nextMinIc ||
    prevMinHr !== nextMinHr;

  if (!reloadOverview && AppState.overview) {
    pendingOverviewSettled = true;
  }
  if (!reloadParquet) {
    pendingParquetSettled = true;
  }
  if (pendingOverviewSettled && pendingParquetSettled) {
    AppState.pendingSavedFilters = null;
  }

  applyAllDashboardFilters({
    reloadOverview,
    reloadParquet,
    skipPersist: true,
    preservePreset: true,
  });
  saveDashboardFiltersNow({ showFeedback: false });
}

export async function deleteDashboardFilterPreset(name) {
  clearTimeout(filterPersistTimer);
  filterPersistTimer = null;
  const cleanName = String(name || AppState.activeFilterPresetName || "").trim();
  if (!cleanName) return null;
  const seq = ++prefsReqSeq;
  try {
    const res = await apiFetch(
      `/api/preferences/dashboard-filters/presets/${encodeURIComponent(cleanName)}`,
      { method: "DELETE" }
    );
    if (seq !== prefsReqSeq) return null;
    if (res?.settings) {
      AppState.dashboardFilterPresets = res.settings.presets || [];
      AppState.activeFilterPresetName = res.settings.activePresetName || "";
      writeLocalCachedFilters(res.settings);
      renderDashboardPresetDropdown();
    }
    showToast(`Deleted filter preset "${cleanName}"`);
    return res?.settings || null;
  } catch (err) {
    if (seq !== prefsReqSeq) return null;
    showToast("Could not delete filter preset: " + err.message, true);
    return null;
  }
}

// ---------------------------------------------------------------------------
// Unified Dashboard Filter State & Shared Helpers
// ---------------------------------------------------------------------------

export function resolveMetricBounds(mode, rangeVal, minInputVal = "", maxInputVal = "") {
  let minBound = null;
  let maxBound = null;

  const parseCustom = () => {
    if (minInputVal !== "" && minInputVal !== undefined && !isNaN(Number(minInputVal))) {
      minBound = Number(minInputVal);
    }
    if (maxInputVal !== "" && maxInputVal !== undefined && !isNaN(Number(maxInputVal))) {
      maxBound = Number(maxInputVal);
    }
  };

  if (mode === "volatility") {
    if (rangeVal === "vol_gt_6") minBound = 6.0;
    else if (rangeVal === "vol_3_6") {
      minBound = 3.0;
      maxBound = 6.0;
    } else if (rangeVal === "vol_lt_3") maxBound = 3.0;
    else if (rangeVal === "vol_gt_8") minBound = 8.0;
    else if (rangeVal === "vol_4_8") {
      minBound = 4.0;
      maxBound = 8.0;
    } else if (rangeVal === "custom") parseCustom();
  } else if (mode === "cone_sharpe") {
    if (rangeVal === "sharpe_gt_50") minBound = 0.50;
    else if (rangeVal === "sharpe_gt_35") minBound = 0.35;
    else if (rangeVal === "sharpe_0_35") {
      minBound = 0.00;
      maxBound = 0.35;
    } else if (rangeVal === "sharpe_neg") maxBound = 0.00;
    else if (rangeVal === "custom") parseCustom();
  } else if (mode === "win_prob") {
    if (rangeVal === "prob_gt_70") minBound = 70.0;
    else if (rangeVal === "prob_gt_60") minBound = 60.0;
    else if (rangeVal === "prob_50_60") {
      minBound = 50.0;
      maxBound = 60.0;
    } else if (rangeVal === "prob_lt_50") maxBound = 50.0;
    else if (rangeVal === "custom") parseCustom();
  } else {
    if (rangeVal === "0.5_1.0") {
      minBound = 0.50;
      maxBound = 1.00;
    } else if (rangeVal === "pos") minBound = 0.00;
    else if (rangeVal === "neg") maxBound = 0.00;
    else if (rangeVal === "gt_2") minBound = 2.00;
    else if (rangeVal === "1.0_2.0") {
      minBound = 1.00;
      maxBound = 2.00;
    } else if (rangeVal === "0.0_0.5") {
      minBound = 0.00;
      maxBound = 0.50;
    } else if (rangeVal === "m0.5_0.0") {
      minBound = -0.50;
      maxBound = 0.00;
    } else if (rangeVal === "m1.0_m0.5") {
      minBound = -1.00;
      maxBound = -0.50;
    } else if (rangeVal === "lt_m1") maxBound = -1.00;
    else if (rangeVal === "custom") parseCustom();
  }

  return { minBound, maxBound };
}

export function computeItemMetricVal(item, horizon = "2d", mode = "directional") {
  if (!item) return null;
  const hMetrics = getHorizonMetrics(item, horizon);
  if (mode === "volatility") {
    return hMetrics.spreadPct;
  } else if (mode === "cone_sharpe") {
    if (!isFiniteNumeric(hMetrics.ret_50)) return null;
    const sp =
      isFiniteNumeric(hMetrics.ret_90) && isFiniteNumeric(hMetrics.ret_10)
        ? Math.max(0.001, Number(hMetrics.ret_90) - Number(hMetrics.ret_10))
        : 0.04;
    return Math.round((Number(hMetrics.ret_50) / sp) * 100) / 100;
  } else if (mode === "win_prob") {
    return computeHorizonWinProbPct(hMetrics);
  }
  return hMetrics.medPct;
}

export function matchesUniverseFilter(rawUniverse, selectedUniverseLower) {
  if (!selectedUniverseLower || selectedUniverseLower === "all") return true;
  if (!rawUniverse) return false;
  const tokens = String(rawUniverse)
    .toLowerCase()
    .split(/[,;\s/|]+/)
    .map((t) => t.trim())
    .filter(Boolean);
  if (!tokens.length) return false;
  if (selectedUniverseLower === "indexes") {
    return tokens.some((t) => t === "indexes" || t === "index" || t.includes("index"));
  }
  return tokens.includes(selectedUniverseLower);
}

export function getTrackedMetadataMap() {
  const map = new Map();
  const tracked = AppState.overview?.tracked_stocks || [];
  for (const s of tracked) {
    const sym = String(s?.ticker || "").trim().toUpperCase();
    if (sym) map.set(sym, s);
  }
  return map;
}

export function getDashboardFilters() {
  const unifiedSearchEl = document.getElementById("dashFilterSearch");
  const legacyTopSearchEl = document.getElementById("trackedSearchInput");
  const search = String(unifiedSearchEl?.value ?? legacyTopSearchEl?.value ?? "").trim();

  // Legacy per-column search/model/preds elements retained for backward-compatible unit tests
  const legacyTickerQ = String(document.getElementById("filterTrackedTicker")?.value || "").trim().toUpperCase();
  const legacyNameQ = String(document.getElementById("filterTrackedName")?.value || "").trim().toUpperCase();
  const legacyPredsFilter = document.getElementById("filterTrackedPredsHits")?.value || "all";

  const trackedModelVal = document.getElementById("trackedModelFilterSelect")?.value || "all";
  const legacyModelVal = document.getElementById("filterTrackedModel")?.value || "all";
  const legacyPredModelVal = document.getElementById("predHistoryModelSelect")?.value || "all";
  const modelRun =
    trackedModelVal !== "all"
      ? trackedModelVal
      : legacyModelVal !== "all"
      ? legacyModelVal
      : legacyPredModelVal;

  const universe = String(document.getElementById("parquetUniverseSelect")?.value || "all").trim();
  const sector = document.getElementById("filterTrackedSector")?.value || "all";
  const sourceSignal = document.getElementById("trackedFilterSelect")?.value || "all";
  const anchorDate = document.getElementById("filterTrackedAnchorDate")?.value || "all";

  const horizon = AppState.activeHorizon || "2d";
  const mode = AppState.trackedViewMode || "directional";
  const metricRange = document.getElementById("filterTracked2dRange")?.value || "all";
  const metricMinRaw = document.getElementById("filterTracked2dMin")?.value?.trim() ?? "";
  const metricMaxRaw = document.getElementById("filterTracked2dMax")?.value?.trim() ?? "";
  const metricSort = document.getElementById("filterTracked2dSort")?.value || "none";

  const rawMinIc = document.getElementById("filterTrackedMinIc")?.value?.trim() ?? "";
  const rawMinHr = document.getElementById("filterTrackedMinHitRate")?.value?.trim() ?? "";
  const minIc = rawMinIc !== "" && Number.isFinite(Number(rawMinIc)) ? Number(rawMinIc) : null;
  const minHitRatePct = rawMinHr !== "" && Number.isFinite(Number(rawMinHr)) ? Number(rawMinHr) : null;
  const keepUnrated = Boolean(document.getElementById("filterTrackedKeepUnrated")?.checked);

  const shortlistOnly = Boolean(AppState.shortlistFilterActive);
  const { minBound, maxBound } = resolveMetricBounds(mode, metricRange, metricMinRaw, metricMaxRaw);

  return {
    search,
    searchUpper: search.toUpperCase(),
    legacyTickerQ,
    legacyNameQ,
    legacyPredsFilter,
    modelRun,
    universe,
    universeLower: universe.toLowerCase(),
    sector,
    sourceSignal,
    anchorDate,
    horizon,
    mode,
    metricRange,
    metricMinRaw,
    metricMaxRaw,
    minBound,
    maxBound,
    metricSort,
    minIc,
    minHitRatePct,
    keepUnrated,
    shortlistOnly,
  };
}

function getOverviewSourceQueryParam() {
  const legacySourceEl = document.getElementById("predHistorySourceSelect");
  if (legacySourceEl) {
    return legacySourceEl.value || "all";
  }
  const sourceSignal = document.getElementById("trackedFilterSelect")?.value || "all";
  if (sourceSignal === "manual") return "manual";
  if (["screen", "bullish", "bearish", "volatility", "index"].includes(sourceSignal)) {
    return "screen";
  }
  return "all";
}

function getSelectOptionLabel(el, fallback) {
  if (!el || !el.options) return fallback;
  const found = Array.from(el.options).find((o) => o.value === el.value);
  return found?.textContent || fallback;
}

export function renderDashboardFilterSummary() {
  const f = getDashboardFilters();
  const chips = [];

  if (f.search) {
    chips.push({ key: "search", label: `Search: "${f.search}"` });
  }
  if (f.modelRun !== "all") {
    const label = getSelectOptionLabel(document.getElementById("trackedModelFilterSelect"), f.modelRun);
    chips.push({ key: "model", label: `Model: ${label}` });
  }
  if (f.universeLower !== "all") {
    const label = getSelectOptionLabel(document.getElementById("parquetUniverseSelect"), f.universe.toUpperCase());
    chips.push({ key: "universe", label: `Universe: ${label}` });
  }
  if (f.sector !== "all") {
    chips.push({ key: "sector", label: `Sector: ${f.sector}` });
  }
  if (f.sourceSignal !== "all") {
    const label = getSelectOptionLabel(document.getElementById("trackedFilterSelect"), f.sourceSignal);
    chips.push({ key: "source", label: `Source: ${label}` });
  }
  if (f.anchorDate !== "all") {
    chips.push({ key: "anchor_date", label: `Date: ${f.anchorDate}` });
  }
  if (f.shortlistOnly) {
    chips.push({ key: "shortlist", label: "★ Shortlist Only" });
  }
  if (f.metricRange !== "all") {
    const rangeLabel =
      f.metricRange === "custom"
        ? `Custom (${f.metricMinRaw || "−∞"} to ${f.metricMaxRaw || "+∞"})`
        : getSelectOptionLabel(document.getElementById("filterTracked2dRange"), f.metricRange);
    chips.push({ key: "metric_range", label: `${f.horizon} Metric: ${rangeLabel}` });
  }
  if (f.metricSort !== "none") {
    chips.push({ key: "metric_sort", label: `Sort: ${f.metricSort === "desc" ? "High → Low" : "Low → High"}` });
  }
  if (f.minIc !== null) {
    chips.push({ key: "min_ic", label: `Min IC ≥ ${f.minIc.toFixed(2)}` });
  }
  if (f.minHitRatePct !== null) {
    chips.push({ key: "min_hr", label: `Min HR ≥ ${f.minHitRatePct}%` });
  }
  if (f.keepUnrated && (f.minIc !== null || f.minHitRatePct !== null)) {
    chips.push({ key: "keep_unrated", label: "+ Keep unrated" });
  }

  const countBadge = document.getElementById("dashActiveFilterCount");
  if (countBadge) {
    if (chips.length > 0) {
      countBadge.textContent = `${chips.length} active`;
      countBadge.className = "badge badge-manual";
    } else {
      countBadge.textContent = "All data";
      countBadge.className = "badge badge-universe";
    }
  }

  const chipsEl = document.getElementById("dashActiveFilterChips");
  if (chipsEl) {
    if (!chips.length) {
      chipsEl.innerHTML = "";
      chipsEl.classList.add("hidden");
    } else {
      chipsEl.classList.remove("hidden");
      chipsEl.innerHTML = chips
        .map(
          (c) => `
          <button type="button" class="dash-filter-chip" data-action="clear-filter-chip" data-filter-key="${escapeHtml(c.key)}" title="Click to clear ${escapeHtml(c.label)}">
            <span>${escapeHtml(c.label)}</span>
            <span class="dash-filter-chip-x" aria-hidden="true">&times;</span>
          </button>`
        )
        .join("");
    }
  }
}

export function clearSingleDashboardFilter(filterKey) {
  let reloadOverview = false;
  let reloadParquet = false;

  switch (filterKey) {
    case "search": {
      const s = document.getElementById("dashFilterSearch");
      const legacyS = document.getElementById("trackedSearchInput");
      const pqS = document.getElementById("parquetSearchInput");
      if (s) s.value = "";
      if (legacyS) legacyS.value = "";
      if (pqS) pqS.value = "";
      reloadParquet = true;
      break;
    }
    case "model": {
      const tm = document.getElementById("trackedModelFilterSelect");
      const fm = document.getElementById("filterTrackedModel");
      const pm = document.getElementById("predHistoryModelSelect");
      if (tm) tm.value = "all";
      if (fm) fm.value = "all";
      if (pm) pm.value = "all";
      clearPendingSavedFilter("modelRun");
      reloadOverview = true;
      reloadParquet = true;
      break;
    }
    case "universe": {
      const u = document.getElementById("parquetUniverseSelect");
      if (u) u.value = "all";
      reloadParquet = true;
      break;
    }
    case "sector": {
      const sec = document.getElementById("filterTrackedSector");
      if (sec) sec.value = "all";
      clearPendingSavedFilter("sector");
      reloadParquet = true;
      break;
    }
    case "source": {
      const sf = document.getElementById("trackedFilterSelect");
      const pf = document.getElementById("filterTrackedPredsHits");
      const phs = document.getElementById("predHistorySourceSelect");
      if (sf) sf.value = "all";
      if (pf) pf.value = "all";
      if (phs) phs.value = "all";
      reloadOverview = true;
      break;
    }
    case "anchor_date": {
      const a = document.getElementById("filterTrackedAnchorDate");
      if (a) a.value = "all";
      clearPendingSavedFilter("anchorDate");
      break;
    }
    case "shortlist": {
      AppState.shortlistFilterActive = false;
      document.getElementById("btnFilterShortlist")?.classList.remove("active");
      reloadParquet = true;
      break;
    }
    case "metric_range": {
      const r = document.getElementById("filterTracked2dRange");
      const minEl = document.getElementById("filterTracked2dMin");
      const maxEl = document.getElementById("filterTracked2dMax");
      const customRow = document.getElementById("filterTracked2dCustomRow");
      if (r) r.value = "all";
      if (minEl) minEl.value = "";
      if (maxEl) maxEl.value = "";
      if (customRow) customRow.style.display = "none";
      break;
    }
    case "metric_sort": {
      const s = document.getElementById("filterTracked2dSort");
      if (s) s.value = "none";
      break;
    }
    case "min_ic": {
      const el = document.getElementById("filterTrackedMinIc");
      if (el) el.value = "";
      reloadParquet = true;
      break;
    }
    case "min_hr": {
      const el = document.getElementById("filterTrackedMinHitRate");
      if (el) el.value = "";
      reloadParquet = true;
      break;
    }
    case "keep_unrated": {
      const el = document.getElementById("filterTrackedKeepUnrated");
      if (el) el.checked = false;
      break;
    }
    default:
      break;
  }

  return applyAllDashboardFilters({ reloadOverview, reloadParquet });
}

export function applyAllDashboardFilters({
  reloadOverview = false,
  reloadParquet = false,
  skipPersist = false,
  preservePreset = false,
} = {}) {
  if (!preservePreset && AppState.activeFilterPresetName) {
    AppState.activeFilterPresetName = "";
    renderDashboardPresetDropdown();
  }
  renderDashboardFilterSummary();
  if (!skipPersist) {
    schedulePersistDashboardFilters();
  }
  if (reloadOverview) {
    const p = loadOverview();
    if (reloadParquet) searchParquetMemory();
    return p;
  }
  renderTrackedStocksTable();
  renderParquetTable();
  renderScreeningHistory();
  renderPredictionHistory();
  if (AppState.activeScreenRun) {
    renderScreenRunInspector();
  }
  if (reloadParquet) {
    return searchParquetMemory();
  }
}

// ---------------------------------------------------------------------------
// Overview Loading & Rendering
// ---------------------------------------------------------------------------

export async function loadOverview() {
  const reqId = ++overviewReqId;
  if (overviewAbortController) {
    overviewAbortController.abort();
  }
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  overviewAbortController = controller;

  try {
    const sourceFilter = getOverviewSourceQueryParam();
    const modelFilter = document.getElementById("trackedModelFilterSelect")?.value || "all";
    const data = await apiFetch(
      `/api/overview?source=${encodeURIComponent(sourceFilter)}&model_run=${encodeURIComponent(modelFilter)}`,
      controller ? { signal: controller.signal } : {}
    );
    if (reqId !== overviewReqId) return;
    AppState.overview = data;

    // Sync shortlist from overview or fallback
    if (Array.isArray(data.shortlist)) {
      AppState.shortlist = data.shortlist;
      AppState.shortlistTickers = new Set(data.shortlist.map((x) => (x.ticker || "").toUpperCase()));
    }
    updateShortlistBadges();
    syncShortlistButtonStates();

    // Sync active jobs if present
    if (Array.isArray(data.active_jobs)) {
      AppState.activeJobs = data.active_jobs;
    }

    renderDashboardOverview();
    pendingOverviewSettled = true;
    clearPendingSavedFilter("anchorDate");
    if (pendingOverviewSettled && pendingParquetSettled) {
      AppState.pendingSavedFilters = null;
    }
  } catch (err) {
    if (err?.name === "AbortError" || reqId !== overviewReqId) return;
    showToast("Failed loading overview: " + err.message, true);
  } finally {
    if (overviewAbortController === controller) {
      overviewAbortController = null;
    }
  }
}

export function renderDashboardOverview() {
  const ov = AppState.overview;
  if (!ov) return;

  const st = ov.status || {};
  const counts = ov.counts || st.db_counts || {};
  const mod = st.model || {};

  const statusEl = document.getElementById("systemStatusLine");
  if (statusEl) {
    statusEl.textContent =
      `ML_stock Connected • ${st.parquet_ticker_count || 0} Parquet Tickers • Model: ${(mod.model_type || "patchtst").toUpperCase()} (${(mod.device || "cpu").toUpperCase()})`;
  }

  const kpiTracked = document.getElementById("kpiTrackedStocks");
  if (kpiTracked) kpiTracked.textContent = counts.tracked_stocks ?? 0;

  const kpiManual = document.getElementById("kpiManualPreds");
  if (kpiManual) kpiManual.textContent = counts.manual_predictions ?? 0;

  const kpiTotalSub = document.getElementById("kpiTotalPredsSub");
  if (kpiTotalSub) kpiTotalSub.textContent = `${counts.total_predictions ?? 0} total stored cones (manual + screen)`;

  const kpiScreen = document.getElementById("kpiScreenRuns");
  if (kpiScreen) kpiScreen.textContent = counts.screening_runs ?? 0;

  const kpiScreenHits = document.getElementById("kpiScreenHitsSub");
  if (kpiScreenHits) kpiScreenHits.textContent = `${counts.screen_hit_predictions ?? 0} stored screen hit predictions`;

  const kpiParquet = document.getElementById("kpiParquetCount");
  if (kpiParquet) kpiParquet.textContent = st.parquet_ticker_count ?? 0;

  const kpiArchSub = document.getElementById("kpiModelArchSub");
  if (kpiArchSub) {
    kpiArchSub.textContent = mod.milestones
      ? `Milestones: ${mod.milestones.join(", ")}d | ${mod.quantiles?.length || 7} Quantiles`
      : "PatchTST Checkpoint Ready";
  }

  const activeSector = document.getElementById("filterTrackedSector")?.value || "all";
  const preserveExistingSectors =
    activeSector !== "all" || Boolean(AppState.pendingSavedFilters?.sector);
  populateTrackedFilterDropdowns({ preserveExistingSectors });
  renderDashboardFilterSummary();
  renderTrackedStocksTable();
  renderParquetTable();
  renderScreeningHistory();
  renderPredictionHistory();
  if (AppState.activeScreenRun) {
    renderScreenRunInspector();
  }
}

export function populateTrackedFilterDropdowns({ preserveExistingSectors = false } = {}) {
  const stocks = AppState.overview?.tracked_stocks || [];
  const parquetRows = AppState.parquetTickers || [];
  const preds = AppState.overview?.prediction_history || [];
  const screens = AppState.overview?.screening_history || [];
  let hydratedAny = false;

  // Sector dropdown (union of tracked stocks + loaded parquet tickers)
  const sectorSelect = document.getElementById("filterTrackedSector");
  if (sectorSelect) {
    const currentVal = sectorSelect.value || "all";
    const sectorSet = new Set();
    if (preserveExistingSectors && sectorSelect.options) {
      Array.from(sectorSelect.options).forEach((o) => {
        if (o?.value && o.value !== "all") sectorSet.add(o.value);
      });
    }
    stocks.forEach((item) => {
      if (item.sector) sectorSet.add(item.sector);
    });
    parquetRows.forEach((item) => {
      if (item.sector) sectorSet.add(item.sector);
    });

    const sortedSectors = Array.from(sectorSet).sort();
    let optsHtml = '<option value="all">All Sectors</option>';
    sortedSectors.forEach((sec) => {
      optsHtml += `<option value="${escapeHtml(sec)}">${escapeHtml(sec)}</option>`;
    });

    sectorSelect.innerHTML = optsHtml;
    const pendingSector = AppState.pendingSavedFilters?.sector;
    if (
      pendingSector &&
      (sortedSectors.includes(pendingSector) ||
        Array.from(sectorSelect.options || []).some((o) => o.value === pendingSector))
    ) {
      sectorSelect.value = pendingSector;
      clearPendingSavedFilter("sector");
      hydratedAny = true;
    } else if (Array.from(sectorSelect.options || []).some((o) => o.value === currentVal)) {
      sectorSelect.value = currentVal;
    } else {
      sectorSelect.value = "all";
    }
  }

  // Legacy Predictions / Hits dropdown (only populated if present in DOM)
  const predsSelect = document.getElementById("filterTrackedPredsHits");
  if (predsSelect) {
    const currentVal = predsSelect.value || "all";
    let hasManual = false;
    let hasScreen = false;
    const catSet = new Set();

    stocks.forEach((item) => {
      if (item.manual_count > 0) hasManual = true;
      if (item.screen_hit_count > 0) hasScreen = true;
      (item.screen_categories || []).forEach((cat) => {
        cat.split(",").forEach((c) => {
          const cl = c.trim().toLowerCase();
          if (cl) catSet.add(cl);
        });
      });
    });

    let optsHtml = '<option value="all">All Values</option>';
    if (hasManual) optsHtml += '<option value="manual">Manual Preds</option>';
    if (hasScreen) optsHtml += '<option value="screen">Screen Hits</option>';
    Array.from(catSet)
      .sort()
      .forEach((cat) => {
        const label = cat.charAt(0).toUpperCase() + cat.slice(1);
        optsHtml += `<option value="cat:${escapeHtml(cat)}">${escapeHtml(label)} Hits</option>`;
      });

    predsSelect.innerHTML = optsHtml;
    if (Array.from(predsSelect.options).some((o) => o.value === currentVal)) {
      predsSelect.value = currentVal;
    } else {
      predsSelect.value = "all";
    }
  }

  // Latest Anchor Date dropdown (union of tracked stocks, prediction history, screening history)
  const anchorSelect = document.getElementById("filterTrackedAnchorDate");
  if (anchorSelect) {
    const currentVal = anchorSelect.value || "all";
    const dateSet = new Set();
    stocks.forEach((item) => {
      if (item.latest_anchor_date) dateSet.add(formatDate(item.latest_anchor_date));
    });
    preds.forEach((p) => {
      if (p.anchor_date) dateSet.add(formatDate(p.anchor_date));
    });
    screens.forEach((r) => {
      if (r.created_at) dateSet.add(formatDate(r.created_at));
    });

    const sortedDates = Array.from(dateSet)
      .filter((d) => d && d !== "--")
      .sort()
      .reverse();
    let optsHtml = '<option value="all">All Dates</option>';
    sortedDates.forEach((d) => {
      optsHtml += `<option value="${escapeHtml(d)}">${escapeHtml(d)}</option>`;
    });

    anchorSelect.innerHTML = optsHtml;
    const pendingDate = AppState.pendingSavedFilters?.anchorDate;
    if (
      pendingDate &&
      (sortedDates.includes(pendingDate) ||
        Array.from(anchorSelect.options || []).some((o) => o.value === pendingDate))
    ) {
      anchorSelect.value = pendingDate;
      clearPendingSavedFilter("anchorDate");
      hydratedAny = true;
    } else if (Array.from(anchorSelect.options || []).some((o) => o.value === currentVal)) {
      anchorSelect.value = currentVal;
    } else {
      anchorSelect.value = "all";
    }
  }

  return hydratedAny;
}

export function populateModelFilterDropdowns() {
  const models = AppState.availableModels || [];
  const trackedSel = document.getElementById("trackedModelFilterSelect");
  const filterModelSel = document.getElementById("filterTrackedModel");
  const predModelSel = document.getElementById("predHistoryModelSelect");

  let opts = '<option value="all">All Models</option>';
  models.forEach((m) => {
    const roleTag = m.champion_role ? ` ★ ${m.champion_role}` : "";
    opts += `<option value="${escapeHtml(m.run_id)}">${escapeHtml(m.badge_label || m.run_id)} (${escapeHtml(m.run_tag || m.run_id)})${escapeHtml(roleTag)}</option>`;
  });

  const pendingModel = AppState.pendingSavedFilters?.modelRun;
  if (trackedSel) {
    const cur = trackedSel.value || "all";
    trackedSel.innerHTML = opts;
    if (
      pendingModel &&
      (models.some((m) => m.run_id === pendingModel) ||
        Array.from(trackedSel.options || []).some((o) => o.value === pendingModel))
    ) {
      trackedSel.value = pendingModel;
      clearPendingSavedFilter("modelRun");
    } else if (Array.from(trackedSel.options || []).some((o) => o.value === cur)) {
      trackedSel.value = cur;
    }
  }
  if (filterModelSel) {
    const cur = filterModelSel.value || "all";
    filterModelSel.innerHTML = opts;
    if (Array.from(filterModelSel.options).some((o) => o.value === cur)) filterModelSel.value = cur;
  }
  if (predModelSel) {
    const cur = predModelSel.value || "all";
    predModelSel.innerHTML = opts;
    if (Array.from(predModelSel.options).some((o) => o.value === cur)) predModelSel.value = cur;
  }
}

export function setTrackedHorizon(horizon) {
  AppState.activeHorizon = horizon || "2d";
  document.querySelectorAll("#trackedHorizonToggle button").forEach((b) => {
    b.classList.toggle("active", b.dataset.horizon === AppState.activeHorizon);
  });
  const thMetric = document.getElementById("thTrackedMetricTitle");
  if (thMetric) {
    thMetric.textContent =
      AppState.trackedViewMode === "volatility"
        ? `${AppState.activeHorizon} Volatility Spread`
        : AppState.trackedViewMode === "cone_sharpe"
        ? `${AppState.activeHorizon} Cone Sharpe`
        : AppState.trackedViewMode === "win_prob"
        ? `${AppState.activeHorizon} Win Prob P(r>0)`
        : `${AppState.activeHorizon} Median (50%)`;
  }
  applyAllDashboardFilters();
}

export function setTrackedViewMode(mode, { skipApply = false } = {}) {
  AppState.trackedViewMode = mode;
  const btnDir = document.getElementById("btnModeDirectional");
  const btnVol = document.getElementById("btnModeVolatility");
  const btnSharpe = document.getElementById("btnModeConeSharpe");
  const btnWin = document.getElementById("btnModeWinProb");
  const thMetric = document.getElementById("thTrackedMetricTitle");
  const thRange = document.getElementById("thTrackedRangeTitle");
  const colFilterSelect = document.getElementById("filterTracked2dRange");
  const sortSelect = document.getElementById("filterTracked2dSort");
  const minInput = document.getElementById("filterTracked2dMin");
  const maxInput = document.getElementById("filterTracked2dMax");
  const customRow = document.getElementById("filterTracked2dCustomRow");
  const curHorizon = AppState.activeHorizon || "2d";

  btnDir?.classList.toggle("active", mode === "directional");
  btnVol?.classList.toggle("active", mode === "volatility");
  btnSharpe?.classList.toggle("active", mode === "cone_sharpe");
  btnWin?.classList.toggle("active", mode === "win_prob");

  if (mode === "volatility") {
    if (thMetric) thMetric.textContent = `${curHorizon} Volatility Spread`;
    if (thRange) thRange.innerHTML = "Directional &amp; Combined % Band";

    if (colFilterSelect) {
      colFilterSelect.title = `Filter by ${curHorizon} volatility spread %`;
      colFilterSelect.innerHTML = `
        <option value="all">All Spreads</option>
        <option value="vol_gt_6">&gt; 6.0% (High Vol)</option>
        <option value="vol_3_6">3.0% to 6.0% (Mid Vol)</option>
        <option value="vol_lt_3">&lt; 3.0% (Low Vol / Pin)</option>
        <option value="vol_gt_8">&gt; 8.0% (Extreme Move)</option>
        <option value="vol_4_8">4.0% to 8.0%</option>
        <option value="custom">Custom Spread...</option>
      `;
    }
    if (sortSelect) {
      sortSelect.title = `Sort by ${curHorizon} volatility spread`;
      const cur = sortSelect.value;
      sortSelect.innerHTML = `
        <option value="none">Sort: Default</option>
        <option value="desc">Sort: Widest Spread (High → Low)</option>
        <option value="asc">Sort: Narrowest Spread (Low → High)</option>
      `;
      sortSelect.value = cur;
    }
    if (minInput) minInput.placeholder = "Min Spread %";
    if (maxInput) maxInput.placeholder = "Max Spread %";
  } else if (mode === "cone_sharpe") {
    if (thMetric) thMetric.textContent = `${curHorizon} Cone Sharpe`;
    if (thRange) thRange.textContent = "Expected Ret & Spread";

    if (colFilterSelect) {
      colFilterSelect.title = `Filter by ${curHorizon} Cone Sharpe ratio`;
      colFilterSelect.innerHTML = `
        <option value="all">All Sharpe Tiers</option>
        <option value="sharpe_gt_50">&gt; 0.50 (High Quality Alpha)</option>
        <option value="sharpe_gt_35">&gt; 0.35 (Strong Conviction)</option>
        <option value="sharpe_0_35">0.00 to 0.35 (Modest)</option>
        <option value="sharpe_neg">&lt; 0.00 (Negative Drift)</option>
        <option value="custom">Custom Sharpe...</option>
      `;
    }
    if (sortSelect) {
      sortSelect.title = `Sort by ${curHorizon} Cone Sharpe`;
      const cur = sortSelect.value;
      sortSelect.innerHTML = `
        <option value="none">Sort: Default</option>
        <option value="desc">Sort: Highest Sharpe (High → Low)</option>
        <option value="asc">Sort: Lowest Sharpe (Low → High)</option>
      `;
      sortSelect.value = cur;
    }
    if (minInput) minInput.placeholder = "Min Sharpe";
    if (maxInput) maxInput.placeholder = "Max Sharpe";
  } else if (mode === "win_prob") {
    if (thMetric) thMetric.textContent = `${curHorizon} Win Prob P(r>0)`;
    if (thRange) thRange.textContent = "80% Range & Px Target";

    if (colFilterSelect) {
      colFilterSelect.title = `Filter by ${curHorizon} Win Probability %`;
      colFilterSelect.innerHTML = `
        <option value="all">All Probabilities</option>
        <option value="prob_gt_70">&ge; 70% (Very High Hit Rate)</option>
        <option value="prob_gt_60">&ge; 60% (Favorable Alpha)</option>
        <option value="prob_50_60">50% to 60% (Slight Edge)</option>
        <option value="prob_lt_50">&lt; 50% (Bearish Tilt)</option>
        <option value="custom">Custom Prob...</option>
      `;
    }
    if (sortSelect) {
      sortSelect.title = `Sort by ${curHorizon} Win Probability`;
      const cur = sortSelect.value;
      sortSelect.innerHTML = `
        <option value="none">Sort: Default</option>
        <option value="desc">Sort: Highest Prob (High → Low)</option>
        <option value="asc">Sort: Lowest Prob (Low → High)</option>
      `;
      sortSelect.value = cur;
    }
    if (minInput) minInput.placeholder = "Min Prob %";
    if (maxInput) maxInput.placeholder = "Max Prob %";
  } else {
    if (thMetric) thMetric.textContent = `${curHorizon} Median (50%)`;
    if (thRange) thRange.textContent = "80% Range [10%–90%]";

    if (colFilterSelect) {
      colFilterSelect.title = `Filter by ${curHorizon} return range`;
      colFilterSelect.innerHTML = `
        <option value="all">All Ranges</option>
        <option value="0.5_1.0">0.50% to 1.00%</option>
        <option value="pos">Positive (&gt; 0%)</option>
        <option value="neg">Negative (&lt; 0%)</option>
        <option value="gt_2">&gt; +2.00%</option>
        <option value="1.0_2.0">+1.00% to +2.00%</option>
        <option value="0.0_0.5">0.00% to +0.50%</option>
        <option value="m0.5_0.0">-0.50% to 0.00%</option>
        <option value="m1.0_m0.5">-1.00% to -0.50%</option>
        <option value="lt_m1">&lt; -1.00%</option>
        <option value="custom">Custom Range...</option>
      `;
    }
    if (sortSelect) {
      sortSelect.title = `Sort by ${curHorizon} Median return`;
      const cur = sortSelect.value;
      sortSelect.innerHTML = `
        <option value="none">Sort: Default</option>
        <option value="desc">Sort: High → Low (Desc)</option>
        <option value="asc">Sort: Low → High (Asc)</option>
      `;
      sortSelect.value = cur;
    }
    if (minInput) minInput.placeholder = "Min %";
    if (maxInput) maxInput.placeholder = "Max %";
  }

  if (colFilterSelect) colFilterSelect.value = "all";
  if (minInput) minInput.value = "";
  if (maxInput) maxInput.value = "";
  if (customRow) customRow.style.display = "none";

  if (!skipApply) {
    applyAllDashboardFilters();
  }
}

export function toggleSort2d() {
  const sortSelect = document.getElementById("filterTracked2dSort");
  const cur = sortSelect?.value || "none";
  let next = "desc";
  if (cur === "desc") next = "asc";
  else if (cur === "asc") next = "none";
  else next = "desc";

  if (sortSelect) sortSelect.value = next;
  applyAllDashboardFilters();
}

export function clearTrackedTableFilters() {
  const dashS = document.getElementById("dashFilterSearch");
  const t = document.getElementById("filterTrackedTicker");
  const n = document.getElementById("filterTrackedName");
  const sec = document.getElementById("filterTrackedSector");
  const m = document.getElementById("filterTrackedModel");
  const tm = document.getElementById("trackedModelFilterSelect");
  const pm = document.getElementById("predHistoryModelSelect");
  const phs = document.getElementById("predHistorySourceSelect");
  const u = document.getElementById("parquetUniverseSelect");
  const pqS = document.getElementById("parquetSearchInput");
  const p = document.getElementById("filterTrackedPredsHits");
  const a = document.getElementById("filterTrackedAnchorDate");
  const r = document.getElementById("filterTracked2dRange");
  const s = document.getElementById("filterTracked2dSort");
  const minEl = document.getElementById("filterTracked2dMin");
  const maxEl = document.getElementById("filterTracked2dMax");
  const customRow = document.getElementById("filterTracked2dCustomRow");
  const topF = document.getElementById("trackedFilterSelect");
  const topS = document.getElementById("trackedSearchInput");
  const minIcEl = document.getElementById("filterTrackedMinIc");
  const minHrEl = document.getElementById("filterTrackedMinHitRate");
  const keepUnrEl = document.getElementById("filterTrackedKeepUnrated");
  const scrIcEl = document.getElementById("filterScreenMinIc");
  const scrHrEl = document.getElementById("filterScreenMinHitRate");
  const scrUnrEl = document.getElementById("filterScreenKeepUnrated");

  const prevModel = tm?.value || m?.value || "all";
  const prevSource = getOverviewSourceQueryParam();
  const prevUniverse = u?.value || "all";
  const prevSearch = (dashS?.value ?? pqS?.value ?? "").trim();
  const prevSector = sec?.value || "all";
  const prevShortlist = Boolean(AppState.shortlistFilterActive);
  const prevMinIc = minIcEl?.value?.trim() || "";
  const prevMinHr = minHrEl?.value?.trim() || "";

  const needsOverviewReload = prevModel !== "all" || prevSource !== "all";
  const hasLoadedParquet = parquetSearchReqId > 0 || (AppState.parquetTickers?.length || 0) > 0;
  const needsParquetReload = Boolean(
    prevUniverse !== "all" ||
      prevSearch !== "" ||
      (hasLoadedParquet &&
        (prevModel !== "all" ||
          prevSector !== "all" ||
          prevShortlist ||
          prevMinIc !== "" ||
          prevMinHr !== ""))
  );

  if (dashS) dashS.value = "";
  if (t) t.value = "";
  if (n) n.value = "";
  if (sec) sec.value = "all";
  if (m) m.value = "all";
  if (tm) tm.value = "all";
  if (pm) pm.value = "all";
  if (phs) phs.value = "all";
  if (u) u.value = "all";
  if (pqS) pqS.value = "";
  if (p) p.value = "all";
  if (a) a.value = "all";
  if (r) r.value = "all";
  if (s) s.value = "none";
  if (minEl) minEl.value = "";
  if (maxEl) maxEl.value = "";
  if (customRow) customRow.style.display = "none";
  if (topF) topF.value = "all";
  if (topS) topS.value = "";
  if (minIcEl) minIcEl.value = "";
  if (minHrEl) minHrEl.value = "";
  if (keepUnrEl) keepUnrEl.checked = false;
  if (scrIcEl) scrIcEl.value = "";
  if (scrHrEl) scrHrEl.value = "";
  if (scrUnrEl) scrUnrEl.checked = false;

  AppState.shortlistFilterActive = false;
  AppState.activeFilterPresetName = "";
  AppState.pendingSavedFilters = null;
  document.getElementById("btnFilterShortlist")?.classList.remove("active");
  renderDashboardPresetDropdown();

  return applyAllDashboardFilters({
    reloadOverview: needsOverviewReload,
    reloadParquet: needsParquetReload,
  });
}

// ---------------------------------------------------------------------------
// Panel 1: Tracked Stocks Table
// ---------------------------------------------------------------------------

export function renderTrackedStocksTable() {
  const tbody = document.getElementById("trackedStocksTbody");
  if (!tbody || !AppState.overview) return;

  const allStocks = AppState.overview.tracked_stocks || [];
  const f = getDashboardFilters();
  const { mode, horizon: curHorizon, minBound, maxBound } = f;

  const thMetric = document.getElementById("thTrackedMetricTitle");
  if (thMetric) {
    thMetric.textContent =
      mode === "volatility"
        ? `${curHorizon} Volatility Spread`
        : mode === "cone_sharpe"
        ? `${curHorizon} Cone Sharpe`
        : mode === "win_prob"
        ? `${curHorizon} Win Prob P(r>0)`
        : `${curHorizon} Median (50%)`;
  }

  const list = allStocks.filter((item) => {
    // Shortlist filter
    if (f.shortlistOnly && !isShortlisted(item.ticker)) {
      return false;
    }

    // Model filter
    if (f.modelRun !== "all") {
      const rId = item.latest_run_id || "default";
      if (rId !== f.modelRun) return false;
    }

    // Universe filter
    if (!matchesUniverseFilter(item.universe, f.universeLower)) {
      return false;
    }

    // Unified search filter
    if (f.searchUpper) {
      const match =
        (item.ticker || "").toUpperCase().includes(f.searchUpper) ||
        (item.name || "").toUpperCase().includes(f.searchUpper) ||
        (item.sector || "").toUpperCase().includes(f.searchUpper) ||
        (item.universe || "").toUpperCase().includes(f.searchUpper);
      if (!match) return false;
    }

    // Legacy separate ticker/name search inputs (test compatibility)
    if (f.legacyTickerQ) {
      const match =
        (item.ticker || "").toUpperCase().includes(f.legacyTickerQ) ||
        (item.universe || "").toUpperCase().includes(f.legacyTickerQ);
      if (!match) return false;
    }
    if (f.legacyNameQ) {
      if (!(item.name || "").toUpperCase().includes(f.legacyNameQ)) return false;
    }

    // Sector filter
    if (f.sector !== "all") {
      if (item.sector !== f.sector) return false;
    }

    // Legacy Predictions / Hits dropdown
    if (f.legacyPredsFilter !== "all") {
      if (f.legacyPredsFilter === "manual" && item.manual_count <= 0) return false;
      if (f.legacyPredsFilter === "screen" && item.screen_hit_count <= 0) return false;
      if (f.legacyPredsFilter.startsWith("cat:")) {
        const catKey = f.legacyPredsFilter.slice(4).toLowerCase();
        const hasCat = (item.screen_categories || []).some((c) => c.toLowerCase().includes(catKey));
        if (!hasCat) return false;
      }
    }

    // Unified Source & Signal filter
    if (f.sourceSignal !== "all") {
      if (f.sourceSignal === "manual" && item.manual_count <= 0) return false;
      if (f.sourceSignal === "screen" && item.screen_hit_count <= 0) return false;
      if (
        ["bullish", "bearish", "volatility", "index"].includes(f.sourceSignal) &&
        !(item.screen_categories || []).some((c) => c.toLowerCase().includes(f.sourceSignal))
      ) {
        return false;
      }
    }

    // Anchor date filter
    if (f.anchorDate !== "all") {
      if (formatDate(item.latest_anchor_date) !== f.anchorDate) return false;
    }

    // Metric Range filter for currently selected horizon & mode
    if (minBound !== null || maxBound !== null) {
      const val = computeItemMetricVal(item, curHorizon, mode);
      if (val === null) return false;
      if (minBound !== null && val < minBound) return false;
      if (maxBound !== null && val > maxBound) return false;
    }

    // Backtest Reliability (Min IC / Min Directional Hit Rate %) filter
    if (
      !passesReliabilityFilter(item.reliability, {
        minIc: f.minIc,
        minHitRatePct: f.minHitRatePct,
        keepUnrated: f.keepUnrated,
      })
    ) {
      return false;
    }

    return true;
  });

  // Sort by Metric
  if (f.metricSort === "desc" || f.metricSort === "asc") {
    list.sort((a, b) => {
      const vA = computeItemMetricVal(a, curHorizon, mode);
      const vB = computeItemMetricVal(b, curHorizon, mode);
      if (vA === null && vB === null) return 0;
      if (vA === null) return 1;
      if (vB === null) return -1;
      return f.metricSort === "desc" ? vB - vA : vA - vB;
    });
  }

  // Update sort indicator icon in header
  const sortIcon = document.getElementById("sortIndicator2d");
  if (sortIcon) {
    if (f.metricSort === "desc") {
      sortIcon.textContent = "▼";
      sortIcon.title = `Sorted: Highest ${curHorizon} First`;
    } else if (f.metricSort === "asc") {
      sortIcon.textContent = "▲";
      sortIcon.title = `Sorted: Lowest ${curHorizon} First`;
    } else {
      sortIcon.textContent = "⇅";
      sortIcon.title = "Click to toggle sort";
    }
  }

  // Update filter count badge & KPI subtitle
  const badgeEl = document.getElementById("trackedFilterCountBadge");
  if (badgeEl) {
    badgeEl.style.display = "inline-block";
    if (list.length < allStocks.length) {
      badgeEl.textContent = `Showing ${list.length} of ${allStocks.length}`;
      badgeEl.className = "badge badge-manual tracked-count-badge";
    } else {
      badgeEl.textContent = `${allStocks.length} tracked`;
      badgeEl.className = "badge badge-universe tracked-count-badge";
    }
  }
  const kpiTrackedSub = document.getElementById("kpiTrackedStocksSub");
  if (kpiTrackedSub) {
    kpiTrackedSub.textContent =
      list.length < allStocks.length
        ? `Showing ${list.length} of ${allStocks.length} matching filters`
        : "Active in Stock_app DB";
  }

  // Synchronize rapid navigation list
  AppState.activeNavigationList = list.map((x) => x.ticker);
  AppState.activeNavigationContext = f.shortlistOnly ? "shortlist" : "tracked";

  if (!list.length) {
    tbody.innerHTML = `
      <tr>
        <td colspan="11" style="text-align:center; padding: 24px;" class="text-muted">
          No tracked stocks match the current filters.
          <button type="button" class="btn btn-xs btn-secondary" style="margin-left:8px;" data-action="reset-filters">Reset Filters</button>
        </td>
      </tr>`;
    return;
  }

  tbody.innerHTML = list
    .map((item) => {
      const hMetrics = getHorizonMetrics(item, curHorizon);
      const p10 = hMetrics.price_10 ? `$${Number(hMetrics.price_10).toFixed(2)}` : "--";
      const p90 = hMetrics.price_90 ? `$${Number(hMetrics.price_90).toFixed(2)}` : "--";
      const badges = [];
      if (item.manual_count > 0) {
        badges.push(`<span class="badge badge-manual">${item.manual_count} Manual</span>`);
      }
      if (item.screen_hit_count > 0) {
        badges.push(`<span class="badge badge-universe">${item.screen_hit_count} Screen Hits</span>`);
      }
      (item.screen_categories || []).forEach((cat) => {
        cat.split(",").forEach((c) => {
          const cl = c.trim();
          if (cl && !badges.some((b) => b.toLowerCase().includes(cl.toLowerCase()))) {
            badges.push(renderCategoryBadges("screen", cl));
          }
        });
      });

      const safeTicker = escapeHtml(item.ticker);
      const safeName = escapeHtml(item.name || "--");
      const safeSector = escapeHtml(item.sector || "--");
      const safeUniverse = escapeHtml(item.universe || "");
      const predId = item.latest_prediction_id ? Number(item.latest_prediction_id) : "";
      const isPinned = isShortlisted(item.ticker);

      let metricCell = "";
      let rangeCell = "";

      if (mode === "volatility") {
        const spreadVal = hMetrics.spreadPct;
        const spreadStr = spreadVal !== null ? `${spreadVal.toFixed(2)}% spread` : "--";
        const halfMoveStr = spreadVal !== null ? `±${(spreadVal / 2).toFixed(2)}%` : "";
        const r10 = fmtPct(hMetrics.ret_10);
        const r90 = fmtPct(hMetrics.ret_90);

        metricCell = `
          <div class="vol-metric-cell">
            <span class="badge badge-volatility font-mono">${spreadStr}</span>
            ${halfMoveStr ? `<span class="text-muted range-span-sm font-mono" title="Implied ± Expected Move">${halfMoveStr}</span>` : ""}
          </div>`;

        rangeCell = `
          <div class="vol-band-cell">
            <div class="vol-band-ret font-mono">
              <span class="ret-down" title="Downside 10% Bound">${r10}</span>
              <span class="text-muted" style="font-weight:400;margin:0 2px;">to</span>
              <span class="ret-up" title="Upside 90% Bound">${r90}</span>
            </div>
            <div class="range-span-sm font-mono text-muted">${p10} – ${p90}</div>
          </div>`;
      } else if (mode === "cone_sharpe") {
        const val = computeItemMetricVal(item, curHorizon, mode);
        metricCell = `<div class="col-nowrap">${fmtConeSharpe(val)} <span class="text-muted" style="font-size:11px;">Sharpe</span></div>`;
        rangeCell = `<span class="text-muted range-span font-mono">${fmtPct(hMetrics.ret_50)} • ${p10}–${p90}</span>`;
      } else if (mode === "win_prob") {
        const val = computeItemMetricVal(item, curHorizon, mode);
        metricCell = `<div class="col-nowrap">${fmtWinProb(val)}</div>`;
        rangeCell = `<span class="text-muted range-span font-mono">${fmtRetBadge(hMetrics.ret_50)} (${p10}–${p90})</span>`;
      } else {
        const skewStr = hMetrics.skew
          ? `<span class="skew-indicator" title="Upside/Downside Skew Ratio">${Number(hMetrics.skew).toFixed(2)}x</span>`
          : "";
        metricCell = `<div class="col-nowrap">${fmtRetBadge(hMetrics.ret_50)}${skewStr}</div>`;
        rangeCell = `<span class="text-muted range-span font-mono">${p10} – ${p90}</span>`;
      }

      return `
        <tr class="clickable-row" data-action="open-stock" data-ticker="${safeTicker}" data-pred-id="${predId}">
          <td>
            <div class="ticker-cell" style="display:flex; align-items:center; gap:6px;">
              ${renderShortlistStar(item.ticker, isPinned)}
              <span class="ticker-symbol"><strong>${safeTicker}</strong></span>
              <span class="badge badge-universe ticker-sub-badge">${safeUniverse}</span>
            </div>
          </td>
          <td class="col-truncate" title="${safeName}">${safeName}</td>
          <td class="col-truncate" title="${safeSector}"><span class="badge badge-sector">${safeSector}</span></td>
          <td class="col-nowrap">${renderModelBadge(item.latest_run_id)}</td>
          <td>${badges.join(" ")}</td>
          <td class="col-nowrap">${formatDate(item.latest_anchor_date)}</td>
          <td class="col-nowrap">${fmtUsdPrice(item.latest_anchor_close)}</td>
          <td class="col-nowrap">${metricCell}</td>
          <td class="col-nowrap">${rangeCell}</td>
          <td class="col-nowrap">${renderTickerReliabilityBadge(item.reliability, { compact: true })}</td>
          <td>
            <div class="action-cell">
              <button class="btn btn-xs active" data-action="open-stock" data-ticker="${safeTicker}" data-pred-id="${predId}">Chart &amp; Cones</button>
              <button class="btn btn-xs" data-action="quick-predict" data-ticker="${safeTicker}">Predict</button>
            </div>
          </td>
        </tr>`;
    })
    .join("");
}

// ---------------------------------------------------------------------------
// Panel 2: ML_stock Parquet Memory Explorer
// ---------------------------------------------------------------------------

export async function searchParquetMemory() {
  const reqId = ++parquetSearchReqId;
  if (parquetSearchAbortController) {
    parquetSearchAbortController.abort();
  }
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  parquetSearchAbortController = controller;

  const f = getDashboardFilters();
  const q =
    document.getElementById("dashFilterSearch")?.value ??
    document.getElementById("parquetSearchInput")?.value ??
    "";
  const universe = document.getElementById("parquetUniverseSelect")?.value || "all";
  const modelRun = document.getElementById("trackedModelFilterSelect")?.value || "all";
  const pendingSectorBefore =
    f.sector === "all" && AppState.pendingSavedFilters?.sector
      ? AppState.pendingSavedFilters.sector
      : null;
  const effectiveSector = f.sector !== "all" ? f.sector : pendingSectorBefore || "all";
  const hasReliabilityFilter = f.minIc !== null || f.minHitRatePct !== null;
  const limit = hasReliabilityFilter ? 1500 : 120;

  const modelParam = modelRun && modelRun !== "all" ? `&model_run=${encodeURIComponent(modelRun)}` : "";
  const sectorParam =
    effectiveSector && effectiveSector !== "all"
      ? `&sector=${encodeURIComponent(effectiveSector)}`
      : "";
  const shortlistParam = f.shortlistOnly ? "&shortlist=1" : "";

  try {
    const data = await apiFetch(
      `/api/parquet/search?q=${encodeURIComponent(q)}&universe=${encodeURIComponent(universe)}&limit=${limit}${modelParam}${sectorParam}${shortlistParam}`,
      controller ? { signal: controller.signal } : {}
    );
    if (reqId !== parquetSearchReqId) return;
    AppState.parquetTickers = data.tickers || [];
    const hydrated = populateTrackedFilterDropdowns({
      preserveExistingSectors: effectiveSector !== "all",
    });
    pendingParquetSettled = true;
    if (pendingOverviewSettled && pendingParquetSettled) {
      AppState.pendingSavedFilters = null;
    } else if (pendingSectorBefore && !hydrated) {
      clearPendingSavedFilter("sector");
    }

    if (hydrated) {
      renderDashboardFilterSummary();
      renderTrackedStocksTable();
      renderParquetTable();
      renderScreeningHistory();
      renderPredictionHistory();
      if (AppState.activeScreenRun) {
        renderScreenRunInspector();
      }
    } else if (pendingSectorBefore && AppState.parquetTickers.length === 0) {
      // Saved sector no longer exists in Parquet; re-query unfiltered Parquet memory once
      return searchParquetMemory();
    } else {
      renderParquetTable();
    }
  } catch (err) {
    if (err?.name === "AbortError" || reqId !== parquetSearchReqId) return;
    showToast("Parquet search error: " + err.message, true);
  } finally {
    if (parquetSearchAbortController === controller) {
      parquetSearchAbortController = null;
    }
  }
}

export function renderParquetTable() {
  const tbody = document.getElementById("parquetSearchTbody");
  if (!tbody) return;
  const allRows = AppState.parquetTickers || [];
  const f = getDashboardFilters();
  const trackedMeta = getTrackedMetadataMap();

  const rows = allRows.filter((r) => {
    const sym = String(r?.ticker || "").trim().toUpperCase();
    const rel = r.reliability ?? trackedMeta.get(sym)?.reliability ?? null;

    if (f.shortlistOnly && !isShortlisted(r.ticker)) return false;
    if (!matchesUniverseFilter(r.universe, f.universeLower)) return false;
    if (f.sector !== "all" && r.sector !== f.sector) return false;
    if (f.searchUpper) {
      const match =
        (r.ticker || "").toUpperCase().includes(f.searchUpper) ||
        (r.name || "").toUpperCase().includes(f.searchUpper) ||
        (r.sector || "").toUpperCase().includes(f.searchUpper) ||
        (r.universe || "").toUpperCase().includes(f.searchUpper);
      if (!match) return false;
    }
    if (
      !passesReliabilityFilter(rel, {
        minIc: f.minIc,
        minHitRatePct: f.minHitRatePct,
        keepUnrated: f.keepUnrated,
      })
    ) {
      return false;
    }
    return true;
  });

  const badgeEl = document.getElementById("parquetFilterCountBadge");
  if (badgeEl) {
    badgeEl.style.display = "inline-block";
    if (rows.length < allRows.length) {
      badgeEl.textContent = `Showing ${rows.length} of ${allRows.length}`;
      badgeEl.className = "badge badge-manual tracked-count-badge";
    } else {
      badgeEl.textContent = `${allRows.length} loaded`;
      badgeEl.className = "badge badge-universe tracked-count-badge";
    }
  }

  if (!rows.length) {
    const resetHtml = allRows.length
      ? `<button type="button" class="btn btn-xs btn-secondary" style="margin-left:8px;" data-action="reset-filters">Reset Filters</button>`
      : "";
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;padding:18px;" class="text-muted">No matching tickers found in Parquet memory.${resetHtml}</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map((r) => {
      const sym = String(r?.ticker || "").trim().toUpperCase();
      const rel = r.reliability ?? trackedMeta.get(sym)?.reliability ?? null;
      const safeTicker = escapeHtml(r.ticker);
      const safeName = escapeHtml(r.name || "--");
      const safeSector = escapeHtml(r.sector || "--");
      const safeUniverse = escapeHtml(r.universe || "--");
      return `
      <tr class="clickable-row" data-action="open-stock" data-ticker="${safeTicker}">
        <td class="col-nowrap"><strong>${safeTicker}</strong></td>
        <td class="col-truncate" title="${safeName}">${safeName}</td>
        <td class="col-truncate"><span class="badge badge-sector">${safeSector}</span></td>
        <td class="col-nowrap"><span class="badge badge-universe">${safeUniverse}</span></td>
        <td class="col-nowrap">
          ${
            r.total_predictions > 0
              ? `<span class="badge badge-manual">${Number(r.total_predictions)} stored</span>`
              : `<span class="text-muted">None yet</span>`
          }
        </td>
        <td class="col-nowrap">${renderTickerReliabilityBadge(rel, { compact: true })}</td>
        <td class="col-nowrap">
          <div class="row-actions">
            <button class="btn btn-xs active" data-action="open-stock" data-ticker="${safeTicker}">View Chart</button>
            <button class="btn btn-xs" data-action="quick-predict" data-ticker="${safeTicker}">Run Prediction</button>
          </div>
        </td>
      </tr>`;
    })
    .join("");
}

// ---------------------------------------------------------------------------
// Right Panel Tab 1: Screening Call History
// ---------------------------------------------------------------------------

export function renderScreeningHistory() {
  const container = document.getElementById("screeningHistoryList");
  if (!container || !AppState.overview) return;
  const allRuns = AppState.overview.screening_history || [];
  const f = getDashboardFilters();

  const runs = allRuns.filter((run) => {
    if (f.sourceSignal === "manual") return false;
    if (f.modelRun !== "all" && (run.run_id || "default") !== f.modelRun) return false;
    if (f.universeLower !== "all" && !matchesUniverseFilter(run.universe, f.universeLower)) {
      return false;
    }
    if (f.anchorDate !== "all" && formatDate(run.created_at) !== f.anchorDate) {
      return false;
    }
    if (f.searchUpper) {
      const bullTickers = (run.top_bullish_preview || []).map((x) => String(x?.ticker || "").toUpperCase());
      const bearTickers = (run.top_bearish_preview || []).map((x) => String(x?.ticker || "").toUpperCase());
      const volTickers = (run.top_volatility_preview || []).map((x) => String(x?.ticker || "").toUpperCase());
      const match =
        String(run.universe || "").toUpperCase().includes(f.searchUpper) ||
        String(run.run_id || "").toUpperCase().includes(f.searchUpper) ||
        `#${run.id}`.includes(f.searchUpper) ||
        bullTickers.some((t) => t.includes(f.searchUpper)) ||
        bearTickers.some((t) => t.includes(f.searchUpper)) ||
        volTickers.some((t) => t.includes(f.searchUpper));
      if (!match) return false;
    }
    return true;
  });

  const countBadge = document.getElementById("screenHistoryCountBadge");
  if (countBadge) {
    countBadge.textContent = runs.length < allRuns.length ? `${runs.length}/${allRuns.length}` : `${allRuns.length}`;
    countBadge.classList.toggle("is-filtered", runs.length < allRuns.length);
  }

  if (!allRuns.length) {
    container.innerHTML = `<div class="text-muted" style="padding:18px;text-align:center;">No screening calls recorded yet. Click <strong>+ New Screen</strong> to run a universe screen.</div>`;
    return;
  }

  if (!runs.length) {
    container.innerHTML = `
      <div class="text-muted" style="padding:18px;text-align:center;">
        No screening calls match the current dashboard filters.
        <button type="button" class="btn btn-xs btn-secondary" style="margin-left:8px;" data-action="reset-filters">Reset Filters</button>
      </div>`;
    return;
  }

  container.innerHTML = runs
    .map((run) => {
      const bullPrev = (run.top_bullish_preview || [])
        .map((x) => `${escapeHtml(x.ticker)} (${fmtRetBadge(x.cum2d_ret_50)})`)
        .join(", ");
      const bearPrev = (run.top_bearish_preview || [])
        .map((x) => `${escapeHtml(x.ticker)} (${fmtRetBadge(x.cum2d_ret_50)})`)
        .join(", ");
      const isAct = AppState.activeScreenRun && AppState.activeScreenRun.id === run.id;
      const safeUniverse = escapeHtml(String(run.universe || "--").toUpperCase());
      return `
        <div class="screen-history-card ${isAct ? "active" : ""}" data-action="inspect-screen" data-screen-id="${run.id}">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
            <div>
              <strong>Screen #${run.id}</strong>
              <span class="badge badge-universe">${safeUniverse}</span>
              ${renderModelBadge(run.run_id)}
              <span class="text-muted" style="font-size:11.5px;">Top ${run.top_n} • Min ${fmtUsdPrice(run.min_price)} • ${run.total_screened} screened (${run.duration_sec}s)</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <span class="text-muted" style="font-size:11px;">${formatDate(run.created_at)}</span>
              <button class="btn-delete-card" data-action="delete-screen" data-screen-id="${run.id}" title="Delete screening run #${run.id}">&times;</button>
            </div>
          </div>
          <div style="font-size:11.5px; margin-top:4px;">
            <span class="text-bull">Bullish:</span> ${bullPrev || "--"} &nbsp;|&nbsp;
            <span class="text-bear">Bearish:</span> ${bearPrev || "--"}
          </div>
        </div>`;
    })
    .join("");
}

// ---------------------------------------------------------------------------
// Right Panel Tab 2: Specific Prediction Call History
// ---------------------------------------------------------------------------

export function renderPredictionHistory() {
  const tbody = document.getElementById("predHistoryTbody");
  if (!tbody || !AppState.overview) return;
  const preds = AppState.overview.prediction_history || [];
  const f = getDashboardFilters();
  const trackedMeta = getTrackedMetadataMap();
  const { horizon: curHorizon, mode, minBound, maxBound } = f;

  const thActiveMed = document.getElementById("thPredHistoryActiveMed");
  if (thActiveMed) {
    thActiveMed.textContent = `${curHorizon} Med`;
  }

  const filtered = preds.filter((p) => {
    const sym = String(p?.ticker || "").trim().toUpperCase();
    const meta = trackedMeta.get(sym);
    const sector = p.sector || meta?.sector || "";
    const universe = p.universe || meta?.universe || "";
    const name = p.name || meta?.name || "";
    const rel = p.reliability ?? meta?.reliability ?? null;

    if (f.shortlistOnly && !isShortlisted(p.ticker)) return false;
    if (f.modelRun !== "all" && (p.run_id || "default") !== f.modelRun) return false;
    if (f.universeLower !== "all" && !matchesUniverseFilter(universe, f.universeLower)) return false;
    if (f.sector !== "all" && sector !== f.sector) return false;
    if (f.anchorDate !== "all" && formatDate(p.anchor_date) !== f.anchorDate) return false;

    if (f.sourceSignal !== "all") {
      if (f.sourceSignal === "manual" && p.source !== "manual") return false;
      if (f.sourceSignal === "screen" && p.source !== "screen") return false;
      if (["bullish", "bearish", "volatility", "index"].includes(f.sourceSignal)) {
        const cat = String(p.screen_category || "").toLowerCase();
        if (p.source !== "screen" || !cat.includes(f.sourceSignal)) return false;
      }
    }

    if (f.searchUpper) {
      const match =
        sym.includes(f.searchUpper) ||
        name.toUpperCase().includes(f.searchUpper) ||
        sector.toUpperCase().includes(f.searchUpper) ||
        universe.toUpperCase().includes(f.searchUpper) ||
        String(p.run_id || "").toUpperCase().includes(f.searchUpper) ||
        String(p.screen_category || "").toUpperCase().includes(f.searchUpper);
      if (!match) return false;
    }

    if (minBound !== null || maxBound !== null) {
      const val = computeItemMetricVal({ latest_summary: p.summary || {} }, curHorizon, mode);
      if (val === null) return false;
      if (minBound !== null && val < minBound) return false;
      if (maxBound !== null && val > maxBound) return false;
    }

    if (
      !passesReliabilityFilter(rel, {
        minIc: f.minIc,
        minHitRatePct: f.minHitRatePct,
        keepUnrated: f.keepUnrated,
      })
    ) {
      return false;
    }

    return true;
  });

  if (f.metricSort === "desc" || f.metricSort === "asc") {
    filtered.sort((a, b) => {
      const vA = computeItemMetricVal({ latest_summary: a.summary || {} }, curHorizon, mode);
      const vB = computeItemMetricVal({ latest_summary: b.summary || {} }, curHorizon, mode);
      if (vA === null && vB === null) return 0;
      if (vA === null) return 1;
      if (vB === null) return -1;
      return f.metricSort === "desc" ? vB - vA : vA - vB;
    });
  }

  const countBadge = document.getElementById("predHistoryCountBadge");
  if (countBadge) {
    countBadge.textContent = filtered.length < preds.length ? `${filtered.length}/${preds.length}` : `${preds.length}`;
    countBadge.classList.toggle("is-filtered", filtered.length < preds.length);
  }

  if (!filtered.length) {
    const resetHtml = preds.length
      ? `<button type="button" class="btn btn-xs btn-secondary" style="margin-left:8px;" data-action="reset-filters">Reset Filters</button>`
      : "";
    tbody.innerHTML = `<tr><td colspan="10" style="text-align:center;padding:18px;" class="text-muted">No predictions match current filters.${resetHtml}</td></tr>`;
    return;
  }

  tbody.innerHTML = filtered
    .map((p) => {
      const sum = p.summary || {};
      const h = sum.horizons || {};
      const sym = String(p?.ticker || "").trim().toUpperCase();
      const rel = p.reliability ?? trackedMeta.get(sym)?.reliability ?? null;
      const safeTicker = escapeHtml(p.ticker);
      const predId = Number(p.id);
      const activeH = getHorizonMetrics({ latest_summary: sum }, curHorizon);
      const rActive = activeH.ret_50;
      const r3d = sum.cum3d_ret_50 ?? h["3d"]?.ret_50;
      const r5d = sum.cum5d_ret_50 ?? h["5d"]?.ret_50;
      const r20d = sum.cum20d_ret_50 ?? h["20d"]?.ret_50;

      let longCellHtml = '<span class="text-muted">--</span>';
      if (r20d !== null && r20d !== undefined && !isNaN(r20d)) {
        longCellHtml = `${fmtRetBadge(r20d)} <span class="text-muted" style="font-size:10px;">(20d)</span>`;
      } else if (r5d !== null && r5d !== undefined && !isNaN(r5d)) {
        const tip3d = r3d !== null && r3d !== undefined && !isNaN(r3d) ? `3d Med: ${fmtPct(r3d)} | ` : "";
        longCellHtml = `<span title="${tip3d}5d Med: ${fmtPct(r5d)}">${fmtRetBadge(r5d)} <span class="text-muted" style="font-size:10px;">(5d)</span></span>`;
      } else if (r3d !== null && r3d !== undefined && !isNaN(r3d)) {
        longCellHtml = `${fmtRetBadge(r3d)} <span class="text-muted" style="font-size:10px;">(3d)</span>`;
      }

      return `
        <tr class="clickable-row" data-action="open-stock" data-ticker="${safeTicker}" data-pred-id="${predId}">
          <td class="text-muted col-nowrap">${formatDate(p.created_at)}</td>
          <td class="col-nowrap"><strong>${safeTicker}</strong></td>
          <td class="col-nowrap">${renderModelBadge(p.run_id)}</td>
          <td>${renderCategoryBadges(p.source, p.screen_category)}</td>
          <td class="col-nowrap">${formatDate(p.anchor_date)}</td>
          <td class="col-nowrap">${fmtUsdPrice(p.anchor_close)}</td>
          <td class="col-nowrap">${fmtRetBadge(rActive)}</td>
          <td class="col-nowrap">${longCellHtml}</td>
          <td class="col-nowrap">${renderTickerReliabilityBadge(rel, { compact: true })}</td>
          <td class="col-nowrap">
            <div class="row-actions">
              <button class="btn btn-xs active" data-action="open-stock" data-ticker="${safeTicker}" data-pred-id="${predId}">Overlay</button>
              <button class="btn btn-xs btn-delete-item" data-action="delete-pred" data-pred-id="${predId}" title="Delete prediction #${predId}">&times;</button>
            </div>
          </td>
        </tr>`;
    })
    .join("");
}

export async function deleteScreeningRun(runId) {
  if (!runId) return;
  if (!confirm(`Delete screening run #${runId}?`)) return;
  try {
    cancelPendingScreenInspection();
    await apiFetch(`/api/screen/${runId}`, { method: "DELETE" });
    showToast(`Deleted screening run #${runId}`);
    if (AppState.activeScreenRun && AppState.activeScreenRun.id === Number(runId)) {
      AppState.activeScreenRun = null;
      document.getElementById("screenRunInspectorPanel")?.classList.add("hidden");
    }
    await loadOverview();
  } catch (err) {
    showToast(`Failed to delete screening run #${runId}: ` + err.message, true);
  }
}

export async function deletePredictionRecord(predId) {
  if (!predId) return;
  if (!confirm(`Delete prediction #${predId}?`)) return;
  try {
    await apiFetch(`/api/prediction/${predId}`, { method: "DELETE" });
    showToast(`Deleted prediction #${predId}`);
    await loadOverview();
    if (AppState.view === "stock" && AppState.currentStock) {
      await openStockDetail(AppState.currentStock.ticker);
    }
  } catch (err) {
    showToast(`Failed to delete prediction #${predId}: ` + err.message, true);
  }
}
