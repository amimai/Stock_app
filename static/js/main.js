/**
 * Main Frontend Application Entrypoint for Stock_app.
 * Native ES Module with Clean Event Delegation and Zero Bundler Dependencies.
 */

import { AppState, apiFetch, showToast, toggleShortlist, updateShortlistBadges } from "./state.js";
import {
  escapeHtml,
  formatDate,
  formatTimestamp,
  fmtPct,
  fmtRetBadge,
  fmtSimplePctBadge,
  get2dMedianPct,
  get2dSpreadPct,
  getHorizonMetrics,
  renderModelBadge,
  renderCategoryBadges,
  renderShortlistStar,
  fmtConeSharpe,
  fmtWinProb,
  fmtConviction,
  fmtTermStructure,
} from "./formatters.js";
import {
  loadOverview,
  renderDashboardOverview,
  populateTrackedFilterDropdowns,
  populateModelFilterDropdowns,
  setTrackedHorizon,
  setTrackedViewMode,
  toggleSort2d,
  clearTrackedTableFilters,
  clearSingleDashboardFilter,
  clearPendingSavedFilter,
  applyAllDashboardFilters,
  loadSavedDashboardFilters,
  saveDashboardFiltersNow,
  schedulePersistDashboardFilters,
  saveDashboardFilterPreset,
  applyDashboardFilterPreset,
  deleteDashboardFilterPreset,
  renderTrackedStocksTable,
  searchParquetMemory,
  renderParquetTable,
  renderScreeningHistory,
  renderPredictionHistory,
  deleteScreeningRun,
  deletePredictionRecord,
} from "./views/dashboard.js";
import {
  inspectScreeningRun,
  renderScreenRunInspector,
  submitScreenModal,
  loadUniversesCatalog,
  updateRankingPreviewBox,
  openScreenModalForShortlist,
} from "./views/screening_inspector.js";
import {
  openStockDetail,
  getSelectedPrediction,
  renderStockDetailView,
  renderStockPredictionsSideMenu,
  selectStockPrediction,
  renderStockChartsAndMilestones,
  quickRunPrediction,
  runDetailStockPrediction,
  refreshCurrentStockCache,
  refreshDualStockCache,
  switchStockTimeframe,
  stepStock,
  toggleCurrentStockShortlist,
  submitPredictModal,
} from "./views/stock_detail.js";
import {
  loadModels,
  selectActiveModel,
  renderModelRunsView,
  inspectModelRun,
  renderRunSubtabs,
  inferModelMilestones,
  toggleModelSelection,
  selectAllModels,
  setLeaderboardMetric,
  openEnsembleBuilder,
  closeEnsembleBuilder,
  updateEnsembleBuilderUI,
  optimizeAndPreviewEnsemble,
  saveEnsembleToCatalog,
  deleteEnsemble,
  retestModels,
  renderDetailEquityCanvases,
  handleModelDetailAction,
} from "./views/model_runs.js";
import {
  loadAndRenderModelTickerDiagnostics,
  renderTickerDiagnosticsScatter,
  handleTickerDiagnosticsEvent,
} from "./views/ticker_diagnostics.js";
import { initTooltips, hideTooltip } from "./tooltips.js";
import { runTrackedJob } from "./jobs_poller.js";

export function setupDateInputWrappers() {
  document.querySelectorAll(".date-input-wrap").forEach((wrap) => {
    if (wrap.dataset?.dateWrapBound === "1") return;
    const textInput = wrap.querySelector(".date-picker-text");
    const nativeInput = wrap.querySelector(".date-picker-native-overlay");
    const btn = wrap.querySelector(".btn-calendar-trigger");
    if (!textInput) return;
    if (wrap.dataset) wrap.dataset.dateWrapBound = "1";

    if (nativeInput) {
      // Sync from native picker to text input
      const syncFromNative = () => {
        if (nativeInput.value) {
          textInput.value = nativeInput.value;
          textInput.dispatchEvent(new Event("input", { bubbles: true }));
          textInput.dispatchEvent(new Event("change", { bubbles: true }));
        }
      };
      nativeInput.addEventListener("change", syncFromNative);
      nativeInput.addEventListener("input", syncFromNative);

      // Sync from text input to native picker
      textInput.addEventListener("input", () => {
        let v = textInput.value.trim();
        // Auto-convert slashes YYYY/MM/DD -> YYYY-MM-DD
        if (/^\d{4}\/\d{2}\/\d{2}$/.test(v)) {
          v = v.replace(/\//g, "-");
          textInput.value = v;
        }
        // Auto-convert 8 digits YYYYMMDD -> YYYY-MM-DD
        else if (/^\d{8}$/.test(v)) {
          v = `${v.slice(0, 4)}-${v.slice(4, 6)}-${v.slice(6, 8)}`;
          textInput.value = v;
        }

        if (/^\d{4}-\d{2}-\d{2}$/.test(v)) {
          nativeInput.value = v;
        } else if (!v) {
          nativeInput.value = "";
        }
      });

      // Trigger button fallback
      if (btn) {
        btn.addEventListener("click", () => {
          if (typeof nativeInput.showPicker === "function") {
            try {
              nativeInput.showPicker();
            } catch (_) {
              nativeInput.focus();
            }
          } else {
            nativeInput.focus();
          }
        });
      }
    }
  });
}

export function showView(viewName) {
  AppState.view = viewName;
  AppState.navigationSeq += 1;
  hideTooltip();
  window.StockAppCharts?.hideChartHoverTooltip?.();
  const dashView = document.getElementById("dashboardView");
  const runsView = document.getElementById("modelRunsView");
  const stockView = document.getElementById("stockDetailView");
  const btnDash = document.getElementById("btnNavDashboard");
  const btnRuns = document.getElementById("btnNavModelRuns");

  dashView?.classList.add("hidden");
  runsView?.classList.add("hidden");
  stockView?.classList.add("hidden");
  btnDash?.classList.remove("active");
  btnRuns?.classList.remove("active");

  if (viewName === "dashboard") {
    dashView?.classList.remove("hidden");
    btnDash?.classList.add("active");
    loadOverview();
  } else if (viewName === "model_runs") {
    runsView?.classList.remove("hidden");
    btnRuns?.classList.add("active");
    renderModelRunsView();
    if (AppState.selectedModelDetail) {
      renderDetailEquityCanvases();
    }
    const tickerPane = document.getElementById("subtabTickerAccuracy");
    if (tickerPane && !tickerPane.classList.contains("hidden")) {
      renderTickerDiagnosticsScatter();
    }
  } else if (viewName === "stock") {
    stockView?.classList.remove("hidden");
    renderStockChartsAndMilestones();
  }
}

// Attach key methods to window for backward compatibility, console debugging, and test validation
window.AppState = AppState;
window.setupDateInputWrappers = setupDateInputWrappers;
window.get2dMedianPct = get2dMedianPct;
window.populateTrackedFilterDropdowns = populateTrackedFilterDropdowns;
window.toggleSort2d = toggleSort2d;
window.clearTrackedTableFilters = clearTrackedTableFilters;
window.openStockDetail = openStockDetail;
window.quickRunPrediction = quickRunPrediction;
window.selectStockPrediction = selectStockPrediction;
window.inspectScreeningRun = inspectScreeningRun;
window.inspectModelRun = inspectModelRun;
window.selectActiveModel = selectActiveModel;
window.deleteScreeningRun = deleteScreeningRun;
window.deletePredictionRecord = deletePredictionRecord;
window.showView = showView;
window.loadOverview = loadOverview;
window.loadModels = loadModels;
window.toggleShortlist = toggleShortlist;
window.stepStock = stepStock;
window.openEnsembleBuilder = openEnsembleBuilder;
window.retestModels = retestModels;
window.initTooltips = initTooltips;
window.runTrackedJob = runTrackedJob;
window.openScreenModalForShortlist = openScreenModalForShortlist;

window.addEventListener("DOMContentLoaded", async () => {
  initTooltips();
  setupDateInputWrappers();

  // Navigation & View switching
  document.getElementById("navHomeBtn")?.addEventListener("click", () => showView("dashboard"));
  document.getElementById("btnNavDashboard")?.addEventListener("click", () => showView("dashboard"));
  document.getElementById("btnNavModelRuns")?.addEventListener("click", () => showView("model_runs"));
  document.getElementById("btnBackToDashboard")?.addEventListener("click", () => showView("dashboard"));

  // Topbar model selector
  document.getElementById("globalModelSelect")?.addEventListener("change", (e) => {
    selectActiveModel(e.target.value);
  });

  // Model Runs Explorer Header Controls
  document.getElementById("btnRefreshModelsList")?.addEventListener("click", loadModels);
  document.getElementById("btnActivateSelectedModel")?.addEventListener("click", () => {
    const promote = Boolean(document.getElementById("chkPromoteToRoot")?.checked);
    selectActiveModel(AppState.selectedLeaderboardRunId, promote);
  });

  // Leaderboard Metric Switcher (Rolling 3M Backtest vs Checkpoint Static Test Split)
  document.querySelectorAll("#toggleLeaderboardMetric button").forEach((btn) => {
    btn.addEventListener("click", () => {
      setLeaderboardMetric(btn.dataset.metric);
    });
  });

  // Re-Test 3M Buttons & Ensemble Builder Open/Close
  document.getElementById("btnRetestAllModels")?.addEventListener("click", () => {
    retestModels(null);
  });
  document.getElementById("btnRetestSelectedModels")?.addEventListener("click", () => {
    const ids = Array.from(AppState.selectedLeaderboardRunIds);
    if (!ids.length && AppState.selectedLeaderboardRunId) {
      retestModels([AppState.selectedLeaderboardRunId]);
      return;
    }
    retestModels(ids);
  });
  document.getElementById("btnBacktestSelectedSingle")?.addEventListener("click", () => {
    if (AppState.selectedLeaderboardRunId) {
      retestModels([AppState.selectedLeaderboardRunId]);
    }
  });
  document.getElementById("btScreenModeSelect")?.addEventListener("change", (e) => {
    // Auto-switch cohort default nicely when user toggles multi-pass vs single
    const cohortSel = document.getElementById("btCohortSelect");
    if (!cohortSel) return;
    if (String(e.target.value).startsWith("multi_pass:")) {
      if (cohortSel.value === "sample:1.0") cohortSel.value = "sample:0.5";
      else if (cohortSel.value === "full:1.0") cohortSel.value = "full:0.5";
    } else if (e.target.value === "single:1") {
      if (cohortSel.value === "sample:0.5") cohortSel.value = "sample:1.0";
      else if (cohortSel.value === "full:0.5") cohortSel.value = "full:1.0";
    }
  });
  const syncBookSummary = (changedId = null) => {
    const longSel = document.getElementById("btLongCountSelect");
    const shortSel = document.getElementById("btShortCountSelect");
    const pill = document.getElementById("btBookSummaryPill");
    if (!longSel || !shortSel) return;
    let lk = parseInt(longSel.value || "5", 10) || 0;
    let sk = parseInt(shortSel.value || "0", 10) || 0;
    if (lk === 0 && sk === 0) {
      if (changedId === "btLongCountSelect") {
        shortSel.value = "5";
        sk = 5;
      } else {
        longSel.value = "5";
        lk = 5;
      }
    }
    if (pill) {
      if (sk === 0) {
        pill.textContent = `Book: Long Only (${lk}L / 0S)`;
        pill.className = "badge badge-universe font-mono";
      } else if (lk === 0) {
        pill.textContent = `Book: Short Only (0L / ${sk}S)`;
        pill.className = "badge-book-short font-mono";
      } else {
        const lw = Math.round((lk / (lk + sk)) * 100);
        const sw = 100 - lw;
        pill.textContent = `Book: L/S ${lk}L/${sk}S (${lw}%L / ${sw}%S)`;
        pill.className = "badge-book-ls font-mono";
      }
    }
  };
  document.getElementById("btLongCountSelect")?.addEventListener("change", () => syncBookSummary("btLongCountSelect"));
  document.getElementById("btShortCountSelect")?.addEventListener("change", () => syncBookSummary("btShortCountSelect"));
  syncBookSummary();
  document.getElementById("btnOpenEnsembleBuilder")?.addEventListener("click", () => {
    openEnsembleBuilder();
  });
  document.getElementById("btnCloseEnsembleBuilder")?.addEventListener("click", () => {
    closeEnsembleBuilder();
  });

  // Ensemble Builder Actions
  document.getElementById("ensembleOptMode")?.addEventListener("change", () => {
    updateEnsembleBuilderUI();
  });
  document.getElementById("btnPreviewEnsemble")?.addEventListener("click", () => {
    optimizeAndPreviewEnsemble();
  });
  document.getElementById("btnSaveEnsemble")?.addEventListener("click", () => {
    saveEnsembleToCatalog();
  });
  document.getElementById("ensembleMembersPills")?.addEventListener("click", (e) => {
    const unpickBtn = e.target.closest('[data-action="unselect-model"]');
    if (unpickBtn) {
      e.stopPropagation();
      const runId = unpickBtn.dataset.runId;
      if (runId) toggleModelSelection(runId, false);
    }
  });

  // Model detail subtabs & interactive performance graph controls
  window.__stockAppOpenStockDetail = openStockDetail;
  document.querySelectorAll("#modelDetailPanel .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      window.StockAppCharts?.hideChartHoverTooltip?.();
      document.querySelectorAll("#modelDetailPanel .tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll("#modelDetailPanel .tab-pane").forEach((p) => p.classList.add("hidden"));
      btn.classList.add("active");
      const targetId = btn.dataset.modeltab;
      if (targetId) {
        document.getElementById(targetId)?.classList.remove("hidden");
        renderDetailEquityCanvases();
        if (targetId === "subtabTickerAccuracy" && AppState.selectedModelDetail?.run_id) {
          loadAndRenderModelTickerDiagnostics(AppState.selectedModelDetail.run_id);
        }
      }
    });
  });
  const modelDetailPanel = document.getElementById("modelDetailPanel");
  modelDetailPanel?.addEventListener("click", (e) => {
    const stockRow = e.target.closest('#runTickerAccuracyPane [data-action="open-stock"]');
    if (stockRow && stockRow.dataset.ticker) {
      openStockDetail(stockRow.dataset.ticker);
      return;
    }
    handleTickerDiagnosticsEvent(e);
    handleModelDetailAction(e);
  });
  modelDetailPanel?.addEventListener("change", (e) => {
    handleTickerDiagnosticsEvent(e);
    handleModelDetailAction(e);
  });
  modelDetailPanel?.addEventListener("input", (e) => {
    handleTickerDiagnosticsEvent(e);
  });

  // ==================== UNIFIED TOP DASHBOARD FILTER PANEL ====================

  // Collapse / expand unified filter panel body (persists collapsed state)
  document.getElementById("btnToggleDashFilters")?.addEventListener("click", (e) => {
    const body = document.getElementById("dashFilterBody");
    if (!body) return;
    const willHide = !body.classList.contains("hidden");
    body.classList.toggle("hidden", willHide);
    e.currentTarget.setAttribute("aria-expanded", willHide ? "false" : "true");
    e.currentTarget.textContent = willHide ? "▸ Show" : "▾ Hide";
    schedulePersistDashboardFilters();
  });

  // Save current filter settings immediately (retained across app restarts)
  document.getElementById("btnSaveDashFilters")?.addEventListener("click", () => {
    saveDashboardFiltersNow({ showFeedback: true });
  });

  // Named Filter Presets bar & selector
  const presetBar = document.getElementById("dashPresetSaveBar");
  const presetNameInput = document.getElementById("dashPresetNameInput");
  document.getElementById("btnOpenPresetSaveBar")?.addEventListener("click", () => {
    if (!presetBar) return;
    presetBar.classList.toggle("hidden");
    if (!presetBar.classList.contains("hidden") && presetNameInput) {
      presetNameInput.value = AppState.activeFilterPresetName || "";
      presetNameInput.focus();
    }
  });
  document.getElementById("btnCancelSavePreset")?.addEventListener("click", () => {
    presetBar?.classList.add("hidden");
  });
  const confirmSavePreset = async () => {
    const name = presetNameInput?.value?.trim() || "";
    const saved = await saveDashboardFilterPreset(name);
    if (saved) {
      presetBar?.classList.add("hidden");
      if (presetNameInput) presetNameInput.value = "";
    }
  };
  document.getElementById("btnConfirmSavePreset")?.addEventListener("click", confirmSavePreset);
  presetNameInput?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      confirmSavePreset();
    } else if (e.key === "Escape") {
      presetBar?.classList.add("hidden");
    }
  });
  document.getElementById("dashFilterPresetSelect")?.addEventListener("change", (e) => {
    applyDashboardFilterPreset(e.target.value);
  });
  document.getElementById("btnDeleteDashPreset")?.addEventListener("click", () => {
    const selName = document.getElementById("dashFilterPresetSelect")?.value || AppState.activeFilterPresetName;
    if (selName) deleteDashboardFilterPreset(selName);
  });

  // Active filter chips removal
  document.getElementById("dashActiveFilterChips")?.addEventListener("click", (e) => {
    const chip = e.target.closest('[data-action="clear-filter-chip"]');
    if (chip && chip.dataset.filterKey) {
      clearSingleDashboardFilter(chip.dataset.filterKey);
    }
  });

  // Unified Search (instant client-side across all panels + debounced Parquet server query)
  let dashSearchParquetTimer = null;
  document.getElementById("dashFilterSearch")?.addEventListener("input", () => {
    applyAllDashboardFilters();
    clearTimeout(dashSearchParquetTimer);
    dashSearchParquetTimer = setTimeout(() => {
      searchParquetMemory();
    }, 220);
  });
  document.getElementById("dashFilterSearch")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      clearTimeout(dashSearchParquetTimer);
      searchParquetMemory();
    }
  });

  // Horizon Switcher Pills (0d, 1d, 2d, 3d, 5d, 20d)
  document.querySelectorAll("#trackedHorizonToggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      setTrackedHorizon(btn.dataset.horizon);
    });
  });

  // Analysis Mode Toggles (Directional, Cone Sharpe, Win Prob, Volatility)
  document.getElementById("btnModeDirectional")?.addEventListener("click", () => setTrackedViewMode("directional"));
  document.getElementById("btnModeConeSharpe")?.addEventListener("click", () => setTrackedViewMode("cone_sharpe"));
  document.getElementById("btnModeWinProb")?.addEventListener("click", () => setTrackedViewMode("win_prob"));
  document.getElementById("btnModeVolatility")?.addEventListener("click", () => setTrackedViewMode("volatility"));

  // Shortlist Filter Pill Toggle (affects all ticker tables + reloads Parquet search)
  document.getElementById("btnFilterShortlist")?.addEventListener("click", () => {
    AppState.shortlistFilterActive = !AppState.shortlistFilterActive;
    document.getElementById("btnFilterShortlist")?.classList.toggle("active", AppState.shortlistFilterActive);
    applyAllDashboardFilters({ reloadParquet: true });
  });

  // Unified Model Run filter (reloads overview + parquet reliability)
  document.getElementById("trackedModelFilterSelect")?.addEventListener("change", () => {
    clearPendingSavedFilter("modelRun");
    applyAllDashboardFilters({ reloadOverview: true, reloadParquet: true });
  });

  // Unified Universe filter (filters all panels + reloads Parquet search)
  document.getElementById("parquetUniverseSelect")?.addEventListener("change", () => {
    applyAllDashboardFilters({ reloadParquet: true });
  });

  // Unified Sector & Anchor Date filters
  document.getElementById("filterTrackedSector")?.addEventListener("change", () => {
    clearPendingSavedFilter("sector");
    applyAllDashboardFilters({ reloadParquet: true });
  });
  document.getElementById("filterTrackedAnchorDate")?.addEventListener("change", () => {
    clearPendingSavedFilter("anchorDate");
    applyAllDashboardFilters();
  });

  // Unified Source & Signal filter (reloads overview for manual/screen + syncs active screen tab if inspector open)
  document.getElementById("trackedFilterSelect")?.addEventListener("change", (e) => {
    const val = e.target.value;
    if (AppState.activeScreenRun && ["bullish", "bearish", "volatility"].includes(val)) {
      AppState.activeScreenTab = val;
    } else if (AppState.activeScreenRun && val === "index") {
      AppState.activeScreenTab = "indexes";
    }
    applyAllDashboardFilters({ reloadOverview: true });
  });

  // Unified Backtest Reliability (Min IC / Min Directional Hit Rate % / Keep unrated)
  let dashRelParquetTimer = null;
  const scheduleRelParquetSearch = () => {
    clearTimeout(dashRelParquetTimer);
    dashRelParquetTimer = setTimeout(() => {
      searchParquetMemory();
    }, 250);
  };
  document.getElementById("filterTrackedMinIc")?.addEventListener("input", () => {
    applyAllDashboardFilters();
    scheduleRelParquetSearch();
  });
  document.getElementById("filterTrackedMinHitRate")?.addEventListener("input", () => {
    applyAllDashboardFilters();
    scheduleRelParquetSearch();
  });
  document.getElementById("filterTrackedKeepUnrated")?.addEventListener("change", () => applyAllDashboardFilters());

  // Unified Metric Range & Sort controls
  document.getElementById("filterTracked2dRange")?.addEventListener("change", (e) => {
    const customRow = document.getElementById("filterTracked2dCustomRow");
    if (e.target.value === "custom") {
      if (customRow) customRow.style.display = "flex";
      document.getElementById("filterTracked2dMin")?.focus();
    } else {
      if (customRow) customRow.style.display = "none";
    }
    applyAllDashboardFilters();
  });

  document.getElementById("filterTracked2dMin")?.addEventListener("input", () => {
    const rangeSelect = document.getElementById("filterTracked2dRange");
    if (rangeSelect && rangeSelect.value !== "custom") {
      rangeSelect.value = "custom";
      const customRow = document.getElementById("filterTracked2dCustomRow");
      if (customRow) customRow.style.display = "flex";
    }
    applyAllDashboardFilters();
  });

  document.getElementById("filterTracked2dMax")?.addEventListener("input", () => {
    const rangeSelect = document.getElementById("filterTracked2dRange");
    if (rangeSelect && rangeSelect.value !== "custom") {
      rangeSelect.value = "custom";
      const customRow = document.getElementById("filterTracked2dCustomRow");
      if (customRow) customRow.style.display = "flex";
    }
    applyAllDashboardFilters();
  });

  document.getElementById("filterTracked2dSort")?.addEventListener("change", () => applyAllDashboardFilters());
  document.getElementById("thTracked2dMedian")?.addEventListener("click", toggleSort2d);
  document.getElementById("btnClearTrackedFilters")?.addEventListener("click", clearTrackedTableFilters);

  // Parquet manual refresh button
  document.getElementById("btnParquetSearch")?.addEventListener("click", searchParquetMemory);

  // Global search bar dropdown
  const globalInput = document.getElementById("globalSearchInput");
  const globalDrop = document.getElementById("globalSearchDropdown");
  let searchTimer = null;
  let globalSearchRequestSeq = 0;
  globalInput?.addEventListener("input", () => {
    clearTimeout(searchTimer);
    const q = globalInput.value.trim();
    if (!q) {
      globalDrop?.classList.add("hidden");
      return;
    }
    searchTimer = setTimeout(async () => {
      const seq = ++globalSearchRequestSeq;
      try {
        const res = await apiFetch(`/api/parquet/search?q=${encodeURIComponent(q)}&limit=12`);
        if (seq !== globalSearchRequestSeq || !globalDrop) return;
        const items = res.tickers || [];
        if (!items.length) {
          globalDrop.innerHTML = `<div class="search-item text-muted">No cached Parquet match for "${escapeHtml(q)}" — click "+ Run Stock Prediction" to fetch &amp; predict.</div>`;
        } else {
          globalDrop.innerHTML = items
            .map((it) => {
              const safeTicker = escapeHtml(it.ticker);
              const safeName = escapeHtml(it.name || "");
              const safeUniverse = escapeHtml(it.universe || "");
              return `
              <div class="search-item" data-action="open-stock" data-ticker="${safeTicker}">
                <div><strong>${safeTicker}</strong> — ${safeName} <span class="badge badge-universe">${safeUniverse}</span></div>
                <div>${it.total_predictions > 0 ? `<span class="badge badge-manual">${Number(it.total_predictions)} preds</span>` : '<span class="text-muted">View Chart</span>'}</div>
              </div>`;
            })
            .join("");
        }
        globalDrop.classList.remove("hidden");
      } catch (err) {
        console.debug("Global parquet search failed:", err);
      }
    }, 180);
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".topbar-search")) {
      globalDrop?.classList.add("hidden");
    }
  });

  // History Tabs in right panel
  document.querySelectorAll(".panel-header .tabs-bar .tab-btn").forEach((btn) => {
    if (btn.dataset.tab) {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".panel-header .tabs-bar .tab-btn").forEach((b) => {
          if (b.dataset.tab) b.classList.remove("active");
        });
        document.querySelectorAll(".tab-pane").forEach((p) => {
          if (p.id === "tabScreeningHistory" || p.id === "tabPredictionHistory") {
            p.classList.add("hidden");
          }
        });
        btn.classList.add("active");
        document.getElementById(btn.dataset.tab)?.classList.remove("hidden");
      });
    }
  });

  // Screen Run Inspector Subtabs
  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".subtab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      AppState.activeScreenTab = btn.dataset.screentab;
      renderScreenRunInspector();
    });
  });
  document.getElementById("btnCloseScreenInspector")?.addEventListener("click", () => {
    AppState.activeScreenRun = null;
    renderScreenRunInspector();
    renderScreeningHistory();
  });

  // Screening Modal Controls
  document.getElementById("modalScreenRankingMode")?.addEventListener("change", () => {
    updateRankingPreviewBox();
  });

  // Stock Detail Controls
  document.getElementById("btnRunStockPredictNow")?.addEventListener("click", runDetailStockPrediction);
  document.getElementById("btnRefreshStockCache")?.addEventListener("click", refreshCurrentStockCache);
  document.getElementById("btnRefreshDualCache")?.addEventListener("click", refreshDualStockCache);

  // Stock Detail Shortlist & Stepper
  document.getElementById("btnDetailShortlistToggle")?.addEventListener("click", toggleCurrentStockShortlist);
  document.getElementById("btnDetailPrevStock")?.addEventListener("click", () => stepStock(-1));
  document.getElementById("btnDetailNextStock")?.addEventListener("click", () => stepStock(1));

  // Timeframe switchers (1D vs 1H)
  document.getElementById("btnTimeframe1D")?.addEventListener("click", () => switchStockTimeframe("1d"));
  document.getElementById("btnTimeframe1H")?.addEventListener("click", () => switchStockTimeframe("1h"));

  // Keyboard rapid-review stepper ([ and ] keys) & Escape-to-close modals
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      const sModal = document.getElementById("screenModal");
      const pModal = document.getElementById("predictModal");
      if (sModal && !sModal.classList.contains("hidden")) {
        sModal.classList.add("hidden");
        return;
      }
      if (pModal && !pModal.classList.contains("hidden")) {
        pModal.classList.add("hidden");
        return;
      }
    }
    if (AppState.view !== "stock") return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const sModalEl = document.getElementById("screenModal");
    const pModalEl = document.getElementById("predictModal");
    const sModalOpen = Boolean(sModalEl && !sModalEl.classList.contains("hidden"));
    const pModalOpen = Boolean(pModalEl && !pModalEl.classList.contains("hidden"));
    if (sModalOpen || pModalOpen) return;
    const tag = e.target?.tagName?.toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.target?.isContentEditable) return;
    if (e.key === "[") {
      e.preventDefault();
      stepStock(-1);
    } else if (e.key === "]") {
      e.preventDefault();
      stepStock(1);
    }
  });

  document.querySelectorAll("[data-range]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-range]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      AppState.chartRange = parseInt(btn.dataset.range, 10);
      renderStockChartsAndMilestones();
    });
  });

  document.getElementById("btnChartModeCandle")?.addEventListener("click", (e) => {
    AppState.chartMode = "candle";
    e.target.classList.add("active");
    document.getElementById("btnChartModeLine")?.classList.remove("active");
    renderStockChartsAndMilestones();
  });

  document.getElementById("btnChartModeLine")?.addEventListener("click", (e) => {
    AppState.chartMode = "line";
    e.target.classList.add("active");
    document.getElementById("btnChartModeCandle")?.classList.remove("active");
    renderStockChartsAndMilestones();
  });

  document.getElementById("chkShowAllCones")?.addEventListener("change", (e) => {
    AppState.showAllCones = Boolean(e.target.checked);
    renderStockChartsAndMilestones();
  });

  document.getElementById("btnConeUnitPrice")?.addEventListener("click", (e) => {
    AppState.coneUnitMode = "price";
    e.target.classList.add("active");
    document.getElementById("btnConeUnitReturn")?.classList.remove("active");
    renderStockChartsAndMilestones();
  });

  document.getElementById("btnConeUnitReturn")?.addEventListener("click", (e) => {
    AppState.coneUnitMode = "return";
    e.target.classList.add("active");
    document.getElementById("btnConeUnitPrice")?.classList.remove("active");
    renderStockChartsAndMilestones();
  });

  // Modals
  const screenModal = document.getElementById("screenModal");
  document.getElementById("btnOpenScreenModal")?.addEventListener("click", () => screenModal?.classList.remove("hidden"));
  document.getElementById("btnQuickRunScreen")?.addEventListener("click", () => screenModal?.classList.remove("hidden"));
  document.getElementById("btnQuickScreenShortlist")?.addEventListener("click", openScreenModalForShortlist);
  document.getElementById("btnScreenShortlistPanel")?.addEventListener("click", openScreenModalForShortlist);
  document.getElementById("btnCloseScreenModal")?.addEventListener("click", () => screenModal?.classList.add("hidden"));
  document.getElementById("btnCancelScreenModal")?.addEventListener("click", () => screenModal?.classList.add("hidden"));
  document.getElementById("btnSubmitScreenModal")?.addEventListener("click", submitScreenModal);

  const predictModal = document.getElementById("predictModal");
  document.getElementById("btnOpenPredictModal")?.addEventListener("click", () => {
    if (AppState.view === "stock" && AppState.currentStock) {
      const tickerInput = document.getElementById("modalPredictTicker");
      if (tickerInput) tickerInput.value = AppState.currentStock.ticker;
    }
    predictModal?.classList.remove("hidden");
  });
  document.getElementById("btnClosePredictModal")?.addEventListener("click", () => predictModal?.classList.add("hidden"));
  document.getElementById("btnCancelPredictModal")?.addEventListener("click", () => predictModal?.classList.add("hidden"));
  document.getElementById("btnSubmitPredictModal")?.addEventListener("click", submitPredictModal);

  let resizeRedrawTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeRedrawTimer);
    resizeRedrawTimer = setTimeout(() => {
      if (AppState.view === "stock") {
        renderStockChartsAndMilestones();
      } else if (AppState.view === "model_runs") {
        renderDetailEquityCanvases();
        const tickerPane = document.getElementById("subtabTickerAccuracy");
        if (tickerPane && !tickerPane.classList.contains("hidden")) {
          renderTickerDiagnosticsScatter();
        }
        if (AppState.ensemblePreviewResult && !document.getElementById("ensembleResultsWrap")?.classList.contains("hidden")) {
          const ensCanvas = document.getElementById("ensembleEquityCanvas");
          if (ensCanvas && window.StockAppCharts?.renderEquityCurveChart) {
            window.StockAppCharts.renderEquityCurveChart(
              ensCanvas,
              AppState.ensemblePreviewResult.equity_curves || AppState.ensemblePreviewResult
            );
          }
        }
      }
    }, 120);
  });

  // ==================== EVENT DELEGATION ====================

  async function handleShortlistToggle(ticker) {
    if (!ticker) return;
    await toggleShortlist(ticker);
    if (AppState.shortlistFilterActive) {
      applyAllDashboardFilters({ reloadParquet: true, preservePreset: true });
    }
  }

  // Tracked Stocks Table Delegation
  document.getElementById("trackedStocksTbody")?.addEventListener("click", (e) => {
    const starBtn = e.target.closest('[data-action="toggle-shortlist"]');
    if (starBtn) {
      e.stopPropagation();
      const ticker = starBtn.dataset.ticker;
      if (ticker) handleShortlistToggle(ticker);
      return;
    }
    const resetBtn = e.target.closest('[data-action="reset-filters"]');
    if (resetBtn) {
      clearTrackedTableFilters();
      return;
    }
    const quickBtn = e.target.closest('[data-action="quick-predict"]');
    if (quickBtn) {
      e.stopPropagation();
      const ticker = quickBtn.dataset.ticker;
      if (ticker) quickRunPrediction(ticker);
      return;
    }
    const openBtnOrRow = e.target.closest('[data-action="open-stock"]');
    if (openBtnOrRow) {
      const ticker = openBtnOrRow.dataset.ticker;
      const predId = openBtnOrRow.dataset.predId ? Number(openBtnOrRow.dataset.predId) : null;
      if (ticker) openStockDetail(ticker, predId);
    }
  });

  // Parquet Explorer Delegation
  document.getElementById("parquetSearchTbody")?.addEventListener("click", (e) => {
    const resetBtn = e.target.closest('[data-action="reset-filters"]');
    if (resetBtn) {
      clearTrackedTableFilters();
      return;
    }
    const quickBtn = e.target.closest('[data-action="quick-predict"]');
    if (quickBtn) {
      e.stopPropagation();
      const ticker = quickBtn.dataset.ticker;
      if (ticker) quickRunPrediction(ticker);
      return;
    }
    const openBtnOrRow = e.target.closest('[data-action="open-stock"]');
    if (openBtnOrRow) {
      const ticker = openBtnOrRow.dataset.ticker;
      if (ticker) openStockDetail(ticker);
    }
  });

  // Screening History List Delegation
  document.getElementById("screeningHistoryList")?.addEventListener("click", (e) => {
    const resetBtn = e.target.closest('[data-action="reset-filters"]');
    if (resetBtn) {
      clearTrackedTableFilters();
      return;
    }
    const delBtn = e.target.closest('[data-action="delete-screen"]');
    if (delBtn) {
      e.stopPropagation();
      const screenId = delBtn.dataset.screenId;
      if (screenId) deleteScreeningRun(screenId);
      return;
    }
    const card = e.target.closest('[data-action="inspect-screen"]');
    if (card) {
      const screenId = card.dataset.screenId;
      if (screenId) inspectScreeningRun(screenId);
    }
  });

  // Specific Prediction History Table Delegation
  document.getElementById("predHistoryTbody")?.addEventListener("click", (e) => {
    const resetBtn = e.target.closest('[data-action="reset-filters"]');
    if (resetBtn) {
      clearTrackedTableFilters();
      return;
    }
    const delBtn = e.target.closest('[data-action="delete-pred"]');
    if (delBtn) {
      e.stopPropagation();
      const predId = delBtn.dataset.predId;
      if (predId) deletePredictionRecord(predId);
      return;
    }
    const row = e.target.closest('[data-action="open-stock"]');
    if (row) {
      const ticker = row.dataset.ticker;
      const predId = row.dataset.predId ? Number(row.dataset.predId) : null;
      if (ticker) openStockDetail(ticker, predId);
    }
  });

  // Screen Run Inspector Tbody Delegation
  document.getElementById("screenInspectorTbody")?.addEventListener("click", (e) => {
    const resetBtn = e.target.closest('[data-action="reset-filters"]');
    if (resetBtn) {
      clearTrackedTableFilters();
      return;
    }
    const starBtn = e.target.closest('[data-action="toggle-shortlist"]');
    if (starBtn) {
      e.stopPropagation();
      const ticker = starBtn.dataset.ticker;
      if (ticker) handleShortlistToggle(ticker);
      return;
    }
    const row = e.target.closest('[data-action="open-stock"]');
    if (row) {
      const ticker = row.dataset.ticker;
      if (ticker) openStockDetail(ticker);
    }
  });

  // Stock Predictions Sidemenu Delegation
  document.getElementById("stockPredictionsMenu")?.addEventListener("click", (e) => {
    const delBtn = e.target.closest('[data-action="delete-pred"]');
    if (delBtn) {
      e.stopPropagation();
      const predId = delBtn.dataset.predId;
      if (predId) deletePredictionRecord(predId);
      return;
    }
    const item = e.target.closest('[data-action="select-pred"]');
    if (item) {
      const predId = item.dataset.predId;
      if (predId) selectStockPrediction(predId);
    }
  });

  // Global Search Dropdown Delegation
  document.getElementById("globalSearchDropdown")?.addEventListener("click", (e) => {
    const item = e.target.closest('[data-action="open-stock"]');
    if (item) {
      const ticker = item.dataset.ticker;
      document.getElementById("globalSearchDropdown")?.classList.add("hidden");
      if (ticker) openStockDetail(ticker);
    }
  });

  // Model Runs Leaderboard Delegation
  document.getElementById("modelRunsLeaderboardTbody")?.addEventListener("click", (e) => {
    // Model selection checkbox
    const chk = e.target.closest(".chk-select-model");
    if (chk) {
      e.stopPropagation();
      const runId = chk.dataset.runId;
      if (runId) toggleModelSelection(runId, chk.checked);
      return;
    }
    // Delete ensemble action button
    const delEnsBtn = e.target.closest('[data-action="delete-ensemble"]');
    if (delEnsBtn) {
      e.stopPropagation();
      const configId = delEnsBtn.dataset.configId;
      if (configId) deleteEnsemble(configId);
      return;
    }
    // Quick single-model backtest action button
    const btBtn = e.target.closest('[data-action="backtest-single-model"]');
    if (btBtn) {
      e.stopPropagation();
      const runId = btBtn.dataset.runId;
      if (runId) retestModels([runId]);
      return;
    }
    // Activate model action button
    const actBtn = e.target.closest('[data-action="activate-model"]');
    if (actBtn) {
      e.stopPropagation();
      const runId = actBtn.dataset.runId;
      if (runId) selectActiveModel(runId);
      return;
    }
    // Inspect model row
    const row = e.target.closest('[data-action="inspect-model"]');
    if (row) {
      const runId = row.dataset.runId;
      if (runId) inspectModelRun(runId);
    }
  });

  // Hydrate initial backend state after all UI listeners are already active
  await loadModels();
  await loadSavedDashboardFilters();
  await loadOverview();
  loadUniversesCatalog();
  updateRankingPreviewBox();
  searchParquetMemory();
});
