/**
 * Main Dashboard View: KPI Summary, Tracked Stocks Table, Parquet Memory Explorer,
 * Screening Call History, and Specific Prediction Call History.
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
import { inspectScreeningRun } from "./screening_inspector.js";

let overviewReqId = 0;
let overviewAbortController = null;
let parquetSearchReqId = 0;
let parquetSearchAbortController = null;

export async function loadOverview() {
  const reqId = ++overviewReqId;
  if (overviewAbortController) {
    overviewAbortController.abort();
  }
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  overviewAbortController = controller;

  try {
    const sourceFilter = document.getElementById("predHistorySourceSelect")?.value || "all";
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

  populateTrackedFilterDropdowns();
  renderTrackedStocksTable();
  renderScreeningHistory();
  renderPredictionHistory();
}

export function populateTrackedFilterDropdowns() {
  const stocks = AppState.overview?.tracked_stocks || [];

  // Sector dropdown
  const sectorSelect = document.getElementById("filterTrackedSector");
  if (sectorSelect) {
    const currentVal = sectorSelect.value || "all";
    const sectorSet = new Set();
    stocks.forEach((item) => {
      if (item.sector) {
        sectorSet.add(item.sector);
      }
    });

    const sortedSectors = Array.from(sectorSet).sort();
    let optsHtml = '<option value="all">All Sectors</option>';
    sortedSectors.forEach((sec) => {
      optsHtml += `<option value="${escapeHtml(sec)}">${escapeHtml(sec)}</option>`;
    });

    sectorSelect.innerHTML = optsHtml;
    if (Array.from(sectorSelect.options).some((o) => o.value === currentVal)) {
      sectorSelect.value = currentVal;
    } else {
      sectorSelect.value = "all";
    }
  }

  // Predictions / Hits dropdown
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
    if (hasManual) {
      optsHtml += '<option value="manual">Manual Preds</option>';
    }
    if (hasScreen) {
      optsHtml += '<option value="screen">Screen Hits</option>';
    }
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

  // Latest Anchor Date dropdown
  const anchorSelect = document.getElementById("filterTrackedAnchorDate");
  if (anchorSelect) {
    const currentVal = anchorSelect.value || "all";
    const dateSet = new Set();
    stocks.forEach((item) => {
      if (item.latest_anchor_date) {
        dateSet.add(formatDate(item.latest_anchor_date));
      }
    });

    const sortedDates = Array.from(dateSet).sort().reverse();
    let optsHtml = '<option value="all">All Dates</option>';
    sortedDates.forEach((d) => {
      optsHtml += `<option value="${escapeHtml(d)}">${escapeHtml(d)}</option>`;
    });

    anchorSelect.innerHTML = optsHtml;
    if (Array.from(anchorSelect.options).some((o) => o.value === currentVal)) {
      anchorSelect.value = currentVal;
    } else {
      anchorSelect.value = "all";
    }
  }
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

  if (trackedSel) {
    const cur = trackedSel.value || "all";
    trackedSel.innerHTML = opts;
    if (Array.from(trackedSel.options).some((o) => o.value === cur)) trackedSel.value = cur;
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
    thMetric.textContent = AppState.trackedViewMode === "volatility"
      ? `${AppState.activeHorizon} Volatility Spread`
      : `${AppState.activeHorizon} Median (50%)`;
  }
  renderTrackedStocksTable();
}

export function setTrackedViewMode(mode) {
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

  renderTrackedStocksTable();
}

export function toggleSort2d() {
  const sortSelect = document.getElementById("filterTracked2dSort");
  const cur = sortSelect?.value || "none";
  let next = "desc";
  if (cur === "desc") next = "asc";
  else if (cur === "asc") next = "none";
  else next = "desc";

  if (sortSelect) sortSelect.value = next;
  renderTrackedStocksTable();
}

export function clearTrackedTableFilters() {
  const t = document.getElementById("filterTrackedTicker");
  const n = document.getElementById("filterTrackedName");
  const sec = document.getElementById("filterTrackedSector");
  const m = document.getElementById("filterTrackedModel");
  const tm = document.getElementById("trackedModelFilterSelect");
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

  const prevModel = tm?.value || m?.value || "all";
  const needsOverviewReload = prevModel !== "all";

  if (t) t.value = "";
  if (n) n.value = "";
  if (sec) sec.value = "all";
  if (m) m.value = "all";
  if (tm) tm.value = "all";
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

  AppState.shortlistFilterActive = false;
  document.getElementById("btnFilterShortlist")?.classList.remove("active");

  if (needsOverviewReload) {
    return loadOverview();
  }
  renderTrackedStocksTable();
}

export function renderTrackedStocksTable() {
  const tbody = document.getElementById("trackedStocksTbody");
  if (!tbody || !AppState.overview) return;

  const allStocks = AppState.overview.tracked_stocks || [];
  const mode = AppState.trackedViewMode || "directional";
  const isVolMode = mode === "volatility";
  const curHorizon = AppState.activeHorizon || "2d";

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

  // Column filter inputs
  const tickerQ = (document.getElementById("filterTrackedTicker")?.value || "").trim().toUpperCase();
  const nameQ = (document.getElementById("filterTrackedName")?.value || "").trim().toUpperCase();
  const sectorFilter = document.getElementById("filterTrackedSector")?.value || "all";
  const modelFilter = document.getElementById("filterTrackedModel")?.value || document.getElementById("trackedModelFilterSelect")?.value || "all";
  const predsFilter = document.getElementById("filterTrackedPredsHits")?.value || "all";
  const anchorFilter = document.getElementById("filterTrackedAnchorDate")?.value || "all";

  // Range & Custom inputs
  const range2d = document.getElementById("filterTracked2dRange")?.value || "all";
  const minInputVal = document.getElementById("filterTracked2dMin")?.value?.trim();
  const maxInputVal = document.getElementById("filterTracked2dMax")?.value?.trim();

  let minBound = null;
  let maxBound = null;

  if (mode === "volatility") {
    if (range2d === "vol_gt_6") {
      minBound = 6.0;
    } else if (range2d === "vol_3_6") {
      minBound = 3.0;
      maxBound = 6.0;
    } else if (range2d === "vol_lt_3") {
      maxBound = 3.0;
    } else if (range2d === "vol_gt_8") {
      minBound = 8.0;
    } else if (range2d === "vol_4_8") {
      minBound = 4.0;
      maxBound = 8.0;
    } else if (range2d === "custom") {
      if (minInputVal !== "" && minInputVal !== undefined && !isNaN(Number(minInputVal))) {
        minBound = Number(minInputVal);
      }
      if (maxInputVal !== "" && maxInputVal !== undefined && !isNaN(Number(maxInputVal))) {
        maxBound = Number(maxInputVal);
      }
    }
  } else if (mode === "cone_sharpe") {
    if (range2d === "sharpe_gt_50") {
      minBound = 0.50;
    } else if (range2d === "sharpe_gt_35") {
      minBound = 0.35;
    } else if (range2d === "sharpe_0_35") {
      minBound = 0.00;
      maxBound = 0.35;
    } else if (range2d === "sharpe_neg") {
      maxBound = 0.00;
    } else if (range2d === "custom") {
      if (minInputVal !== "" && minInputVal !== undefined && !isNaN(Number(minInputVal))) {
        minBound = Number(minInputVal);
      }
      if (maxInputVal !== "" && maxInputVal !== undefined && !isNaN(Number(maxInputVal))) {
        maxBound = Number(maxInputVal);
      }
    }
  } else if (mode === "win_prob") {
    if (range2d === "prob_gt_70") {
      minBound = 70.0;
    } else if (range2d === "prob_gt_60") {
      minBound = 60.0;
    } else if (range2d === "prob_50_60") {
      minBound = 50.0;
      maxBound = 60.0;
    } else if (range2d === "prob_lt_50") {
      maxBound = 50.0;
    } else if (range2d === "custom") {
      if (minInputVal !== "" && minInputVal !== undefined && !isNaN(Number(minInputVal))) {
        minBound = Number(minInputVal);
      }
      if (maxInputVal !== "" && maxInputVal !== undefined && !isNaN(Number(maxInputVal))) {
        maxBound = Number(maxInputVal);
      }
    }
  } else {
    if (range2d === "0.5_1.0") {
      minBound = 0.50;
      maxBound = 1.00;
    } else if (range2d === "pos") {
      minBound = 0.00;
    } else if (range2d === "neg") {
      maxBound = 0.00;
    } else if (range2d === "gt_2") {
      minBound = 2.00;
    } else if (range2d === "1.0_2.0") {
      minBound = 1.00;
      maxBound = 2.00;
    } else if (range2d === "0.0_0.5") {
      minBound = 0.00;
      maxBound = 0.50;
    } else if (range2d === "m0.5_0.0") {
      minBound = -0.50;
      maxBound = 0.00;
    } else if (range2d === "m1.0_m0.5") {
      minBound = -1.00;
      maxBound = -0.50;
    } else if (range2d === "lt_m1") {
      maxBound = -1.00;
    } else if (range2d === "custom") {
      if (minInputVal !== "" && minInputVal !== undefined && !isNaN(Number(minInputVal))) {
        minBound = Number(minInputVal);
      }
      if (maxInputVal !== "" && maxInputVal !== undefined && !isNaN(Number(maxInputVal))) {
        maxBound = Number(maxInputVal);
      }
    }
  }

  // Top header filter controls (legacy / complementary)
  const topFilterCat = document.getElementById("trackedFilterSelect")?.value || "all";
  const topSearchQ = (document.getElementById("trackedSearchInput")?.value || "").trim().toUpperCase();

  // Backtest reliability (IC / Directional Hit Rate) filters
  const rawTrackedMinIc = document.getElementById("filterTrackedMinIc")?.value?.trim();
  const rawTrackedMinHr = document.getElementById("filterTrackedMinHitRate")?.value?.trim();
  const trackedMinIc = rawTrackedMinIc !== "" && rawTrackedMinIc !== undefined ? Number(rawTrackedMinIc) : null;
  const trackedMinHrPct = rawTrackedMinHr !== "" && rawTrackedMinHr !== undefined ? Number(rawTrackedMinHr) : null;
  const trackedKeepUnrated = Boolean(document.getElementById("filterTrackedKeepUnrated")?.checked);

  function getItemMetricVal(item, horizon) {
    const hMetrics = getHorizonMetrics(item, horizon);
    if (mode === "volatility") {
      return hMetrics.spreadPct;
    } else if (mode === "cone_sharpe") {
      if (!isFiniteNumeric(hMetrics.ret_50)) return null;
      const sp = (isFiniteNumeric(hMetrics.ret_90) && isFiniteNumeric(hMetrics.ret_10))
        ? Math.max(0.001, Number(hMetrics.ret_90) - Number(hMetrics.ret_10))
        : 0.04;
      return Math.round((Number(hMetrics.ret_50) / sp) * 100) / 100;
    } else if (mode === "win_prob") {
      return computeHorizonWinProbPct(hMetrics);
    } else {
      return hMetrics.medPct;
    }
  }

  const list = allStocks.filter((item) => {
    // Shortlist filter
    if (AppState.shortlistFilterActive && !isShortlisted(item.ticker)) {
      return false;
    }

    // Model filter
    if (modelFilter !== "all") {
      const rId = item.latest_run_id || "default";
      if (rId !== modelFilter) return false;
    }

    // 1. Ticker column search box
    if (tickerQ) {
      const match =
        (item.ticker || "").toUpperCase().includes(tickerQ) ||
        (item.universe || "").toUpperCase().includes(tickerQ);
      if (!match) return false;
    }

    // 2. Name column search box
    if (nameQ) {
      const match = (item.name || "").toUpperCase().includes(nameQ);
      if (!match) return false;
    }

    // 3. Sector column dropdown
    if (sectorFilter !== "all") {
      if (item.sector !== sectorFilter) return false;
    }

    // 4. Predictions / Hits column dropdown
    if (predsFilter !== "all") {
      if (predsFilter === "manual" && item.manual_count <= 0) return false;
      if (predsFilter === "screen" && item.screen_hit_count <= 0) return false;
      if (predsFilter.startsWith("cat:")) {
        const catKey = predsFilter.slice(4).toLowerCase();
        const hasCat = (item.screen_categories || []).some((c) =>
          c.toLowerCase().includes(catKey)
        );
        if (!hasCat) return false;
      }
    }

    // Top filter category
    if (topFilterCat !== "all") {
      if (topFilterCat === "manual" && item.manual_count <= 0) return false;
      if (topFilterCat === "screen" && item.screen_hit_count <= 0) return false;
      if (
        ["bullish", "bearish", "volatility", "index"].includes(topFilterCat) &&
        !(item.screen_categories || []).some((c) => c.toLowerCase().includes(topFilterCat))
      ) {
        return false;
      }
    }

    // 5. Latest Anchor date dropdown
    if (anchorFilter !== "all") {
      if (formatDate(item.latest_anchor_date) !== anchorFilter) return false;
    }

    // Top search input
    if (topSearchQ) {
      const match =
        (item.ticker || "").toUpperCase().includes(topSearchQ) ||
        (item.name || "").toUpperCase().includes(topSearchQ) ||
        (item.sector || "").toUpperCase().includes(topSearchQ);
      if (!match) return false;
    }

    // 6. Metric Range filter for currently selected horizon
    if (minBound !== null || maxBound !== null) {
      const val = getItemMetricVal(item, curHorizon);
      if (val === null) return false;
      if (minBound !== null && val < minBound) return false;
      if (maxBound !== null && val > maxBound) return false;
    }

    // 7. Backtest Reliability (Min IC / Min Directional Hit Rate %) filter
    if (
      !passesReliabilityFilter(item.reliability, {
        minIc: trackedMinIc,
        minHitRatePct: trackedMinHrPct,
        keepUnrated: trackedKeepUnrated,
      })
    ) {
      return false;
    }

    return true;
  });

  // Sort by Metric
  const sort2d = document.getElementById("filterTracked2dSort")?.value || "none";
  if (sort2d === "desc" || sort2d === "asc") {
    list.sort((a, b) => {
      const vA = getItemMetricVal(a, curHorizon);
      const vB = getItemMetricVal(b, curHorizon);
      if (vA === null && vB === null) return 0;
      if (vA === null) return 1;
      if (vB === null) return -1;
      return sort2d === "desc" ? vB - vA : vA - vB;
    });
  }

  // Update sort indicator icon in header
  const sortIcon = document.getElementById("sortIndicator2d");
  if (sortIcon) {
    if (sort2d === "desc") {
      sortIcon.textContent = "▼";
      sortIcon.title = `Sorted: Highest ${curHorizon} First`;
    } else if (sort2d === "asc") {
      sortIcon.textContent = "▲";
      sortIcon.title = `Sorted: Lowest ${curHorizon} First`;
    } else {
      sortIcon.textContent = "⇅";
      sortIcon.title = "Click to toggle sort";
    }
  }

  // Update filter count badge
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

  // Synchronize rapid navigation list
  AppState.activeNavigationList = list.map((x) => x.ticker);
  AppState.activeNavigationContext = AppState.shortlistFilterActive ? "shortlist" : "tracked";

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
        const val = getItemMetricVal(item, curHorizon);
        metricCell = `<div class="col-nowrap">${fmtConeSharpe(val)} <span class="text-muted" style="font-size:11px;">Sharpe</span></div>`;
        rangeCell = `<span class="text-muted range-span font-mono">${fmtPct(hMetrics.ret_50)} • ${p10}–${p90}</span>`;
      } else if (mode === "win_prob") {
        const val = getItemMetricVal(item, curHorizon);
        metricCell = `<div class="col-nowrap">${fmtWinProb(val)}</div>`;
        rangeCell = `<span class="text-muted range-span font-mono">${fmtRetBadge(hMetrics.ret_50)} (${p10}–${p90})</span>`;
      } else {
        const skewStr = hMetrics.skew ? `<span class="skew-indicator" title="Upside/Downside Skew Ratio">${Number(hMetrics.skew).toFixed(2)}x</span>` : "";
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
          <td class="col-nowrap">$${Number(item.latest_anchor_close).toFixed(2)}</td>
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

export async function searchParquetMemory() {
  const reqId = ++parquetSearchReqId;
  if (parquetSearchAbortController) {
    parquetSearchAbortController.abort();
  }
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  parquetSearchAbortController = controller;

  const q = document.getElementById("parquetSearchInput")?.value || "";
  const universe = document.getElementById("parquetUniverseSelect")?.value || "all";
  try {
    const data = await apiFetch(
      `/api/parquet/search?q=${encodeURIComponent(q)}&universe=${encodeURIComponent(universe)}&limit=120`,
      controller ? { signal: controller.signal } : {}
    );
    if (reqId !== parquetSearchReqId) return;
    AppState.parquetTickers = data.tickers || [];
    renderParquetTable();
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
  const rows = AppState.parquetTickers || [];
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;padding:18px;" class="text-muted">No matching tickers found in Parquet memory.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map((r) => {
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

export function renderScreeningHistory() {
  const container = document.getElementById("screeningHistoryList");
  if (!container || !AppState.overview) return;
  const runs = AppState.overview.screening_history || [];
  if (!runs.length) {
    container.innerHTML = `<div class="text-muted" style="padding:18px;text-align:center;">No screening calls recorded yet. Click <strong>+ New Screen</strong> to run a universe screen.</div>`;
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
              <span class="text-muted" style="font-size:11.5px;">Top ${run.top_n} • Min $${Number(run.min_price).toFixed(2)} • ${run.total_screened} screened (${run.duration_sec}s)</span>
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

export function renderPredictionHistory() {
  const tbody = document.getElementById("predHistoryTbody");
  if (!tbody || !AppState.overview) return;
  const preds = AppState.overview.prediction_history || [];
  const modelFilter = document.getElementById("predHistoryModelSelect")?.value || "all";

  const filtered = preds.filter((p) => {
    if (modelFilter !== "all" && (p.run_id || "default") !== modelFilter) return false;
    return true;
  });

  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align:center;padding:18px;" class="text-muted">No predictions match current filters.</td></tr>`;
    return;
  }

  tbody.innerHTML = filtered
    .map((p) => {
      const sum = p.summary || {};
      const h = sum.horizons || {};
      const safeTicker = escapeHtml(p.ticker);
      const predId = Number(p.id);
      const r2d = sum.cum2d_ret_50 ?? h["2d"]?.ret_50;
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
          <td class="col-nowrap">$${Number(p.anchor_close).toFixed(2)}</td>
          <td class="col-nowrap">${fmtRetBadge(r2d)}</td>
          <td class="col-nowrap">${longCellHtml}</td>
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
