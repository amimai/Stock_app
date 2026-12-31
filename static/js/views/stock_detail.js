/**
 * Stock Detail View: Realized Price Trajectories, Milestones Evaluation,
 * Predictions Sidemenu, and Prediction Run / Cache Actions.
 */

import { AppState, apiFetch, showToast, isShortlisted, toggleShortlist, syncShortlistButtonStates } from "../state.js";
import {
  escapeHtml,
  formatDate,
  formatTimestamp,
  fmtPct,
  fmtRetBadge,
  isFiniteNumeric,
  renderModelBadge,
  renderCategoryBadges,
  renderShortlistStar,
  renderTickerReliabilityBadge,
  renderAccuracyTierBadge,
  RELIABILITY_OVERFIT_CAVEAT,
} from "../formatters.js";
import { loadOverview } from "./dashboard.js";

let stockDetailRequestSeq = 0;

function fmtUsd(val, fallback = "--") {
  return isFiniteNumeric(val) ? `$${Number(val).toFixed(2)}` : fallback;
}

function syncTimeframeControls(interval, { resetRange = false } = {}) {
  document.getElementById("btnTimeframe1D")?.classList.toggle("active", interval === "1d");
  document.getElementById("btnTimeframe1H")?.classList.toggle("active", interval === "1h");

  const rangeGroup = document.getElementById("marketRangeButtonsGroup");
  if (!rangeGroup || !resetRange) return;

  if (interval === "1h") {
    rangeGroup.innerHTML = `
      <button class="btn btn-xs" data-range="35">5D</button>
      <button class="btn btn-xs active" data-range="140">1M</button>
      <button class="btn btn-xs" data-range="420">3M</button>
    `;
    AppState.chartRange = 140;
  } else {
    rangeGroup.innerHTML = `
      <button class="btn btn-xs" data-range="90">3M</button>
      <button class="btn btn-xs active" data-range="180">6M</button>
      <button class="btn btn-xs" data-range="320">1Y+</button>
    `;
    AppState.chartRange = 180;
  }

  rangeGroup.querySelectorAll("[data-range]").forEach((btn) => {
    btn.onclick = () => {
      rangeGroup.querySelectorAll("[data-range]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      AppState.chartRange = parseInt(btn.dataset.range, 10);
      renderStockChartsAndMilestones();
    };
  });
}

export async function openStockDetail(ticker, preferredPredId = null, interval = null) {
  if (!ticker) return false;
  const sym = ticker.trim().toUpperCase();
  const seq = ++stockDetailRequestSeq;
  AppState.navigationSeq += 1;
  const navSeq = AppState.navigationSeq;
  const targetInterval = interval || AppState.activeInterval || "1d";
  const barsToFetch = targetInterval === "1h" ? 420 : 360;

  try {
    const data = await apiFetch(`/api/stock/${encodeURIComponent(sym)}?bars=${barsToFetch}&interval=${encodeURIComponent(targetInterval)}&auto_fetch=1`);
    if (seq !== stockDetailRequestSeq || navSeq !== AppState.navigationSeq) return false;
    const prevInterval = AppState.activeInterval;
    const committedInterval = data.stock?.interval || targetInterval;
    AppState.activeInterval = committedInterval;
    AppState.currentStock = data.stock;
    AppState.view = "stock";
    if (committedInterval !== prevInterval) {
      syncTimeframeControls(committedInterval, { resetRange: true });
    }

    // Synchronize navigation index if list is available
    if (Array.isArray(AppState.activeNavigationList) && AppState.activeNavigationList.length) {
      const idx = AppState.activeNavigationList.indexOf(sym);
      if (idx !== -1) {
        AppState.activeNavigationIndex = idx;
      }
    }

    const preds = AppState.currentStock.predictions || [];
    if (preferredPredId && preds.some((p) => p.id === Number(preferredPredId))) {
      AppState.selectedPredictionId = Number(preferredPredId);
    } else if (preds.length > 0) {
      AppState.selectedPredictionId = preds[0].id;
    } else {
      AppState.selectedPredictionId = null;
    }

    document.getElementById("dashboardView")?.classList.add("hidden");
    document.getElementById("modelRunsView")?.classList.add("hidden");
    document.getElementById("stockDetailView")?.classList.remove("hidden");
    document.getElementById("btnNavDashboard")?.classList.remove("active");
    document.getElementById("btnNavModelRuns")?.classList.remove("active");
    renderStockDetailView();
    return true;
  } catch (err) {
    if (seq !== stockDetailRequestSeq || navSeq !== AppState.navigationSeq) return false;
    showToast(`Failed loading stock ${sym}: ` + err.message, true);
    return false;
  }
}

export function stepStock(direction) {
  const list = AppState.activeNavigationList || [];
  if (!list.length) {
    showToast("No active stock navigation list available");
    return;
  }
  let curIdx = AppState.activeNavigationIndex;
  if (curIdx < 0) {
    const curTicker = AppState.currentStock?.ticker;
    curIdx = curTicker ? list.indexOf(curTicker) : 0;
  }
  let nextIdx = (curIdx + direction + list.length) % list.length;
  AppState.activeNavigationIndex = nextIdx;
  const nextTicker = list[nextIdx];
  if (nextTicker) {
    openStockDetail(nextTicker);
  }
}

export async function toggleCurrentStockShortlist() {
  const st = AppState.currentStock;
  if (!st) return;
  const lastClose = st.latest_bar?.close ?? st.last_close ?? null;
  await toggleShortlist(st.ticker, {
    anchor_price: lastClose,
    source_config_id: AppState.activeModelRunId,
  });
}

export async function switchStockTimeframe(interval) {
  if (interval === AppState.activeInterval && AppState.currentStock) return;
  if (AppState.currentStock?.ticker) {
    await openStockDetail(AppState.currentStock.ticker, AppState.selectedPredictionId, interval);
    return;
  }
  AppState.activeInterval = interval;
  syncTimeframeControls(interval, { resetRange: true });
}

export async function refreshDualStockCache() {
  const st = AppState.currentStock;
  if (!st) return;
  const navSeq = AppState.navigationSeq;
  const btn = document.getElementById("btnRefreshDualCache");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Updating 1d + 1h...";
  }
  try {
    const res = await apiFetch("/api/cache/refresh", {
      method: "POST",
      body: JSON.stringify({ tickers: [st.ticker], interval: "both", force_refresh: true }),
    });
    showToast(`Updated 1d & 1h cache for ${st.ticker} (${res?.result?.rows ?? "ok"})`);
    if (navSeq === AppState.navigationSeq) {
      await openStockDetail(st.ticker, AppState.selectedPredictionId);
    }
  } catch (err) {
    showToast(`Dual cache refresh failed: ${err.message}`, true);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Update 1d + 1h Cache";
    }
  }
}

export function getSelectedPrediction() {
  const st = AppState.currentStock;
  if (!st || !st.predictions) return null;
  return st.predictions.find((p) => p.id === AppState.selectedPredictionId) || null;
}

export function renderDetailSessionInfoPill() {
  const sessPill = document.getElementById("detailSessionInfoPill");
  if (!sessPill) return;

  const st = AppState.currentStock;
  const activePred = getSelectedPrediction() || (st?.predictions && st.predictions[0]) || null;
  const sess = activePred?.session_info || activePred?.summary?.session_info || activePred?.cone?.session_info || {};
  const ensAgr =
    activePred?.ensemble_agreement ??
    activePred?.ensemble_sign_agreement ??
    activePred?.summary?.ensemble_sign_agreement ??
    activePred?.cone?.ensemble_sign_agreement ??
    activePred?.ensemble_info?.agreement;
  const remFracVal = sess.remaining_session_fraction ?? sess.rem_session_frac;
  const sessRem =
    remFracVal !== undefined && remFracVal !== null
      ? `${Math.round(Number(remFracVal) * 100)}%`
      : null;

  const parts = [];
  if (ensAgr !== undefined && ensAgr !== null) {
    parts.push(`Ensemble Agreement: ${Math.round(Number(ensAgr) * 100)}%`);
  }
  if (sessRem) {
    parts.push(`Remaining Session: ${sessRem}`);
  }
  if (sess.intraday_progress) {
    parts.push(`Session: ${sess.intraday_progress}`);
  }

  if (parts.length) {
    sessPill.textContent = parts.join(" • ");
    sessPill.classList.remove("hidden");
  } else {
    sessPill.textContent = "";
    sessPill.classList.add("hidden");
  }
}

export function renderStockDetailView() {
  const st = AppState.currentStock;
  if (!st) return;

  const tickerEl = document.getElementById("detailTickerTitle");
  if (tickerEl) tickerEl.textContent = st.ticker;

  const universeEl = document.getElementById("detailUniverseBadge");
  if (universeEl) universeEl.textContent = st.universe || "custom";

  const sectorEl = document.getElementById("detailSectorBadge");
  if (sectorEl) sectorEl.textContent = st.sector || "Equities";

  const companyEl = document.getElementById("detailCompanyName");
  if (companyEl) companyEl.textContent = st.name || st.ticker;

  renderDetailReliabilityBadge(st.reliability);

  // Update shortlist toggle button state
  syncShortlistButtonStates(st.ticker);

  // Update active timeframe buttons
  document.getElementById("btnTimeframe1D")?.classList.toggle("active", AppState.activeInterval === "1d");
  document.getElementById("btnTimeframe1H")?.classList.toggle("active", AppState.activeInterval === "1h");

  const pxEl = document.getElementById("detailLatestPrice");
  const dateEl = document.getElementById("detailLatestDate");
  const chgEl = document.getElementById("detailLatestChange");
  const interval = st.interval || AppState.activeInterval || "1d";
  const intervalLabel = interval.toUpperCase();

  if (st.latest_bar) {
    if (pxEl) {
      pxEl.textContent = fmtUsd(st.latest_bar.close, "—");
    }

    if (dateEl) {
      const barTimeStr = formatTimestamp(st.latest_bar.timestamp || st.latest_bar.date);
      dateEl.textContent = `Last bar: ${barTimeStr} (${(st.bars || []).length} bars loaded, ${intervalLabel})`;
    }

    if (chgEl) {
      const hasBarChange = st.bar_change_pct !== null && st.bar_change_pct !== undefined;
      const hasDayChange = st.day_change_pct !== null && st.day_change_pct !== undefined;
      const changeVal = interval === "1d"
        ? (hasDayChange ? st.day_change_pct : (hasBarChange ? st.bar_change_pct : null))
        : (hasBarChange ? st.bar_change_pct : (hasDayChange ? st.day_change_pct : null));
      const changeLabel = (interval !== "1d" && hasBarChange) ? interval : "1d";
      if (changeVal !== null && changeVal !== undefined) {
        const pct = changeVal * 100;
        chgEl.className = "stock-latest-change " + (pct >= 0 ? "text-bull" : "text-bear");
        chgEl.textContent = (pct >= 0 ? "+" : "") + pct.toFixed(2) + `% (${changeLabel})`;
      } else {
        chgEl.className = "stock-latest-change";
        chgEl.textContent = "—";
      }
    }
  } else {
    if (pxEl) pxEl.textContent = "—";
    if (dateEl) dateEl.textContent = `Last bar: — (${(st.bars || []).length} bars loaded, ${intervalLabel})`;
    if (chgEl) {
      chgEl.className = "stock-latest-change";
      chgEl.textContent = "—";
    }
  }

  // Update session info pill
  renderDetailSessionInfoPill();

  renderStockPredictionsSideMenu();
  renderStockChartsAndMilestones();
}

export function renderDetailReliabilityBadge(rel) {
  const wrap = document.getElementById("detailReliabilityBadgeWrap");
  const histPanel = document.getElementById("detailReliabilityHistoryPanel");
  if (!wrap) return;

  if (!rel || !rel.available || !rel.latest) {
    wrap.innerHTML = "";
    if (histPanel) {
      histPanel.innerHTML = "";
      histPanel.classList.add("hidden");
    }
    return;
  }

  wrap.innerHTML = renderTickerReliabilityBadge(rel, { clickable: true });
  if (histPanel) {
    histPanel.classList.add("hidden");
    const hist = Array.isArray(rel.history) ? rel.history : [];
    const avgIc = isFiniteNumeric(rel.avg_ic_across_history)
      ? `${Number(rel.avg_ic_across_history) >= 0 ? "+" : ""}${Number(rel.avg_ic_across_history).toFixed(3)}`
      : "--";
    const avgHr = isFiniteNumeric(rel.avg_hit_rate_across_history)
      ? `${(Number(rel.avg_hit_rate_across_history) * 100).toFixed(1)}%`
      : "--";
    const rowsHtml = hist
      .slice(0, 10)
      .map((h) => {
        const icS = isFiniteNumeric(h.ts_ic_spearman)
          ? `${Number(h.ts_ic_spearman) >= 0 ? "+" : ""}${Number(h.ts_ic_spearman).toFixed(3)}`
          : "--";
        const hrS = isFiniteNumeric(h.dir_hit_rate) ? `${(Number(h.dir_hit_rate) * 100).toFixed(1)}%` : "--";
        const bhrS = isFiniteNumeric(h.balanced_hit_rate) ? `${(Number(h.balanced_hit_rate) * 100).toFixed(1)}%` : "--";
        const covS = isFiniteNumeric(h.cov_80) ? `${(Number(h.cov_80) * 100).toFixed(0)}%` : "--";
        return `
          <tr>
            <td class="col-nowrap font-mono">${escapeHtml(h.window_start || "")}→${escapeHtml(h.window_end || "")}</td>
            <td class="col-nowrap" style="max-width:130px;overflow:hidden;text-overflow:ellipsis;" title="${escapeHtml(h.config_id || "")}">${escapeHtml(h.config_id || "")}</td>
            <td class="col-nowrap font-mono">${escapeHtml(h.horizon || "")}</td>
            <td class="col-nowrap font-mono">${h.n_obs ?? 0}</td>
            <td class="col-nowrap font-mono">${icS}</td>
            <td class="col-nowrap font-mono">${hrS} (${bhrS})</td>
            <td class="col-nowrap font-mono">${covS}</td>
            <td class="col-nowrap">${renderAccuracyTierBadge(h.accuracy_tier)}</td>
          </tr>
        `;
      })
      .join("");

    histPanel.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
        <strong>Persisted Backtest Reliability History (${rel.windows_count || 1} window${(rel.windows_count || 1) === 1 ? "" : "s"} • Avg IC ${avgIc} • Avg HR ${avgHr})</strong>
        <button type="button" class="btn btn-xs btn-secondary" data-action="close-reliability-history">Close</button>
      </div>
      <div class="diag-caveat-bar" style="margin-bottom:8px;">⚠ ${escapeHtml(rel.caveat || RELIABILITY_OVERFIT_CAVEAT)}</div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr><th>Window</th><th>Model</th><th>Hor</th><th>Obs</th><th>Spearman IC</th><th>Dir HR (Bal)</th><th>80% Cov</th><th>Tier</th></tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;
  }

  const toggleBtn = wrap.querySelector('[data-action="toggle-reliability-history"]');
  if (histPanel) {
    histPanel.querySelector('[data-action="close-reliability-history"]')?.addEventListener("click", () => {
      histPanel.classList.add("hidden");
      toggleBtn?.setAttribute?.("aria-expanded", "false");
    });
  }

  toggleBtn?.addEventListener("click", () => {
    if (!histPanel) return;
    histPanel.classList.toggle("hidden");
    const isExpanded = !histPanel.classList.contains("hidden");
    toggleBtn.setAttribute?.("aria-expanded", isExpanded ? "true" : "false");
  });
}

export function renderStockPredictionsSideMenu() {
  const st = AppState.currentStock;
  const menu = document.getElementById("stockPredictionsMenu");
  const badge = document.getElementById("stockPredCountBadge");
  if (!st || !menu) return;

  const preds = st.predictions || [];
  if (badge) badge.textContent = preds.length;

  if (!preds.length) {
    menu.innerHTML = `
      <div class="text-muted" style="padding:18px;text-align:center;">
        No stored predictions for <strong>${escapeHtml(st.ticker)}</strong> yet.<br/><br/>
        Click <strong>Run Prediction</strong> in the top bar (or pick a historical Point-in-Time Date) to generate and store a probability cone!
      </div>`;
    return;
  }

  menu.innerHTML = preds
    .map((p) => {
      const isSelected = p.id === AppState.selectedPredictionId;
      const sum = p.summary || {};
      const h = sum.horizons || {};
      const real = p.realized || {};
      const unit = p.horizon_unit || p.cone?.horizon_unit || "d";
      const unitLabel = unit === "h" ? "h" : "d";
      const elapsedStr =
        real.elapsed_trading_days > 0
          ? `${real.elapsed_trading_days}${unitLabel} elapsed (${fmtRetBadge(real.latest_return_since_anchor)} actual)`
          : `Live / Latest Bar (0${unitLabel} elapsed)`;

      const r1d = sum.day1_ret_50 ?? h["1d"]?.ret_50 ?? h["1h"]?.ret_50;
      const r2d = sum.cum2d_ret_50 ?? h["2d"]?.ret_50 ?? h["2h"]?.ret_50;
      const r3d = sum.cum3d_ret_50 ?? h["3d"]?.ret_50 ?? h["3h"]?.ret_50;
      const r5d = sum.cum5d_ret_50 ?? h["5d"]?.ret_50 ?? h["5h"]?.ret_50;
      const r20d = sum.cum20d_ret_50 ?? h["20d"]?.ret_50;
      const has3d = r3d !== null && r3d !== undefined && !isNaN(r3d);
      const has20d = r20d !== null && r20d !== undefined && !isNaN(r20d);

      let horizonGridHtml = "";
      if (has3d && !has20d) {
        horizonGridHtml = `
          <div>1${unitLabel} Med: ${fmtRetBadge(r1d)}</div>
          <div>2${unitLabel} Med: ${fmtRetBadge(r2d)}</div>
          <div>3${unitLabel} Med: ${fmtRetBadge(r3d)}</div>
          <div>5${unitLabel} Med: ${fmtRetBadge(r5d)}</div>
        `;
      } else if (has20d) {
        horizonGridHtml = `
          <div>2${unitLabel} Med: ${fmtRetBadge(r2d)}</div>
          <div>20${unitLabel} Med: ${fmtRetBadge(r20d)}</div>
          ${r5d !== null && r5d !== undefined ? `<div>1${unitLabel} Med: ${fmtRetBadge(r1d)}</div><div>5${unitLabel} Med: ${fmtRetBadge(r5d)}</div>` : ""}
        `;
      } else {
        horizonGridHtml = `
          <div>2${unitLabel} Med: ${fmtRetBadge(r2d)}</div>
          <div>5${unitLabel} Med: ${fmtRetBadge(r5d)}</div>
        `;
      }

      const anchorDisp = formatTimestamp(p.anchor_timestamp || p.anchor_date);

      return `
        <div class="pred-menu-item ${isSelected ? "active" : ""}" data-action="select-pred" data-pred-id="${p.id}">
          <div class="pred-item-top">
            <span class="pred-item-anchor">Anchor: ${anchorDisp}</span>
            <div style="display:flex;align-items:center;gap:4px;">
              ${renderModelBadge(p.run_id)}
              ${renderCategoryBadges(p.source, p.screen_category)}
              <button class="btn-delete-card" data-action="delete-pred" data-pred-id="${p.id}" title="Delete prediction #${p.id}">&times;</button>
            </div>
          </div>
          <div class="text-muted" style="font-size:11px;">
            Run #${p.id} • ${formatDate(p.created_at)} • Anchor Px: ${fmtUsd(p.anchor_close)}
          </div>
          <div class="pred-item-metrics">
            ${horizonGridHtml}
            <div style="grid-column: span 2; color: #94a3b8; margin-top: 2px;">
              Realized: ${elapsedStr}
            </div>
          </div>
        </div>`;
    })
    .join("");
}

export function selectStockPrediction(predId) {
  AppState.selectedPredictionId = Number(predId);
  renderDetailSessionInfoPill();
  renderStockPredictionsSideMenu();
  renderStockChartsAndMilestones();
}

export function renderStockChartsAndMilestones() {
  const st = AppState.currentStock;
  if (!st) return;
  const activePred = getSelectedPrediction();

  const mCanvas = document.getElementById("marketChartCanvas");
  if (window.StockAppCharts && mCanvas) {
    window.StockAppCharts.renderMarketOverlayChart(mCanvas, {
      bars: st.bars || [],
      interval: AppState.activeInterval || st.interval || "1d",
      rangeLimit: AppState.chartRange,
      chartMode: AppState.chartMode,
      activePrediction: activePred,
      allPredictions: st.predictions || [],
      showAllCones: AppState.showAllCones,
    });
  }

  const cCanvas = document.getElementById("coneChartCanvas");
  if (window.StockAppCharts && cCanvas) {
    window.StockAppCharts.renderFocusedConeChart(cCanvas, activePred, AppState.coneUnitMode);
  }

  // Update subtitles & milestone comparison table
  const mSub = document.getElementById("marketChartSubtitle");
  const cSub = document.getElementById("coneChartSubtitle");
  const tbody = document.getElementById("milestoneEvalTbody");
  if (!tbody) return;

  if (!activePred) {
    if (mSub) mSub.textContent = "Showing historical market chart. Run or select a prediction to overlay probability bands.";
    if (cSub) cSub.textContent = "No prediction selected.";
    tbody.innerHTML = `<tr><td colspan="9" style="text-align:center;padding:16px;" class="text-muted">Run or select a prediction to inspect milestone quantile bands and realized accuracy.</td></tr>`;
    return;
  }

  const anchorStr = formatTimestamp(activePred.anchor_timestamp || activePred.anchor_date);
  const unit = activePred.horizon_unit || activePred.cone?.horizon_unit || "d";

  if (mSub) {
    mSub.textContent = `Overlaying Prediction #${activePred.id} (Anchor Date: ${anchorStr} @ ${fmtUsd(activePred.anchor_close)}) onto ${st.ticker} market price chart.`;
  }
  if (cSub) {
    const elapsed = activePred.realized?.elapsed_trading_days || 0;
    const unitText = unit === "h" ? "trading hours" : "trading days";
    cSub.textContent = `Point-in-Time Probability Cone made on ${anchorStr} (${fmtUsd(activePred.anchor_close)}) vs. actual ${st.ticker} price performance (${elapsed} ${unitText} elapsed).`;
  }

  const milestones = (activePred.cone && activePred.cone.milestones) || [];
  tbody.innerHTML = milestones
    .map((m) => {
      const p = m.prices || {};
      const r = m.returns || {};
      let statusBadge = '<span class="badge badge-universe">Pending Future Horizon</span>';
      if (m.is_realized) {
        const b80 = m.in_80_band
          ? '<span class="badge badge-bullish">In 80% Band</span>'
          : '<span class="badge badge-bearish">Outside 80%</span>';
        const b50 = m.in_50_band ? '<span class="badge badge-manual">In 50% Core</span>' : "";
        const dir = m.direction_correct
          ? '<span class="badge badge-bullish">Dir ✓</span>'
          : '<span class="badge badge-volatility">Dir ✗</span>';
        statusBadge = `${b80} ${b50} ${dir}`;
      }

      // Step label with dynamic unit awareness
      const step = m.step ?? m.horizon_days;
      let stepLabel = "";
      if (step === 0) {
        stepLabel = "T+0 Close";
      } else if (unit === "h") {
        stepLabel = `Hour +${step}`;
      } else {
        stepLabel = `Day +${step}`;
      }

      // 50% Core [25%-75%]
      const c25Price = fmtUsd(p.q25);
      const c75Price = fmtUsd(p.q75);
      const c25Ret = fmtPct(r.q25);
      const c75Ret = fmtPct(r.q75);
      const coreSpread = (isFiniteNumeric(r.q25) && isFiniteNumeric(r.q75))
        ? (Math.exp(Number(r.q75)) - Math.exp(Number(r.q25))) * 100
        : (isFiniteNumeric(m.spread_50) ? Number(m.spread_50) * 100 : null);
      const coreSpreadStr = coreSpread !== null ? `${coreSpread.toFixed(2)}% spd` : "";

      // 80% Std [10%-90%]
      const s10Price = fmtUsd(p.q10);
      const s90Price = fmtUsd(p.q90);
      const s10Ret = fmtPct(r.q10);
      const s90Ret = fmtPct(r.q90);
      const stdSpread = (isFiniteNumeric(r.q10) && isFiniteNumeric(r.q90))
        ? (Math.exp(Number(r.q90)) - Math.exp(Number(r.q10))) * 100
        : (isFiniteNumeric(m.spread_80) ? Number(m.spread_80) * 100 : null);
      const stdSpreadStr = stdSpread !== null ? `${stdSpread.toFixed(2)}% spd` : "";

      // 90% Tail [5%-95%]
      const t05Price = fmtUsd(p.q05);
      const t95Price = fmtUsd(p.q95);
      const t05Ret = fmtPct(r.q05);
      const t95Ret = fmtPct(r.q95);

      const targetDisp = formatTimestamp(m.target_timestamp || m.target_date);

      return `
        <tr>
          <td class="col-nowrap"><strong>${stepLabel}</strong></td>
          <td class="col-nowrap">${targetDisp}</td>
          <td class="col-nowrap">${fmtUsd(p.q50)} (${fmtRetBadge(r.q50)})</td>
          <td class="col-nowrap milestone-band-cell">
            <div class="band-px font-mono"><strong>${c25Price} – ${c75Price}</strong></div>
            <div class="band-sub">
              <span class="sub-range font-mono">(${c25Ret} to ${c75Ret})</span>
              ${coreSpreadStr ? `<span class="badge badge-sub-spread font-mono">${coreSpreadStr}</span>` : ""}
            </div>
          </td>
          <td class="col-nowrap milestone-band-cell">
            <div class="band-px font-mono">${s10Price} – ${s90Price}</div>
            <div class="band-sub">
              <span class="sub-range font-mono">(${s10Ret} to ${s90Ret})</span>
              ${stdSpreadStr ? `<span class="badge badge-sub-std font-mono">${stdSpreadStr}</span>` : ""}
            </div>
          </td>
          <td class="col-nowrap milestone-band-cell">
            <div class="band-px font-mono text-muted">${t05Price} – ${t95Price}</div>
            <div class="band-sub">
              <span class="sub-range font-mono" style="opacity:0.85;">(${t05Ret} to ${t95Ret})</span>
            </div>
          </td>
          <td class="col-nowrap">${m.is_realized && isFiniteNumeric(m.actual_close) ? `<strong>${fmtUsd(m.actual_close)}</strong>` : '<span class="text-muted">Unrealized</span>'}</td>
          <td class="col-nowrap">${m.is_realized ? fmtRetBadge(m.actual_return) : '<span class="text-muted">--</span>'}</td>
          <td class="col-nowrap">${statusBadge}</td>
        </tr>`;
    })
    .join("");
}

export async function quickRunPrediction(ticker) {
  if (!ticker) return;
  const navSeq = AppState.navigationSeq;
  showToast(`Running PatchTST prediction for ${ticker}...`);
  try {
    const res = await apiFetch("/api/predict", {
      method: "POST",
      body: JSON.stringify({ ticker, num_samples: 1, interval: AppState.activeInterval || "1d" }),
    });
    showToast(`Saved prediction #${res.prediction.id} for ${ticker}`);
    await loadOverview();
    if (navSeq === AppState.navigationSeq) {
      await openStockDetail(ticker, res.prediction.id);
    }
  } catch (err) {
    showToast(`Prediction failed for ${ticker}: ` + err.message, true);
  }
}

export async function runDetailStockPrediction() {
  const st = AppState.currentStock;
  if (!st) return;
  const navSeq = AppState.navigationSeq;
  const btn = document.getElementById("btnRunStockPredictNow");
  const rawDate = document.getElementById("detailAsOfDate")?.value?.trim() || "";
  let asOfDate = null;
  if (rawDate) {
    if (!/^\d{4}-\d{2}-\d{2}/.test(rawDate)) {
      showToast("Point-in-Time Date must be in YYYY-MM-DD format (e.g. 2026-02-11)", true);
      return;
    }
    asOfDate = rawDate;
  }
  const rawSamples = document.getElementById("detailNumSamples")?.value?.trim() || "1";
  const numSamples = Number(rawSamples);
  if (!Number.isInteger(numSamples) || numSamples < 1 || numSamples > 100) {
    showToast("Num Samples must be a whole number between 1 and 100.", true);
    return;
  }
  const mcDropout = Boolean(document.getElementById("detailMcDropout")?.checked);
  const modelRun = document.getElementById("detailModelSelect")?.value || null;

  if (btn) {
    btn.disabled = true;
    btn.textContent = "Predicting...";
  }
  try {
    const res = await apiFetch("/api/predict", {
      method: "POST",
      body: JSON.stringify({
        ticker: st.ticker,
        as_of_date: asOfDate,
        num_samples: numSamples,
        mc_dropout: mcDropout,
        market_resampling: true,
        model_run: modelRun,
        interval: AppState.activeInterval || "1d",
      }),
    });
    showToast(
      `Prediction #${res.prediction.id} stored for ${st.ticker} (Anchor: ${formatTimestamp(res.prediction.anchor_timestamp || res.prediction.anchor_date)})`
    );
    await loadOverview();
    if (navSeq === AppState.navigationSeq) {
      await openStockDetail(st.ticker, res.prediction.id);
    }
  } catch (err) {
    showToast("Prediction error: " + err.message, true);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Run Prediction";
    }
  }
}

export async function refreshCurrentStockCache() {
  const st = AppState.currentStock;
  if (!st) return;
  const navSeq = AppState.navigationSeq;
  const btn = document.getElementById("btnRefreshStockCache");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Updating via data_loader.py...";
  }
  try {
    const res = await apiFetch("/api/cache/refresh", {
      method: "POST",
      body: JSON.stringify({ tickers: [st.ticker], force_refresh: false, interval: AppState.activeInterval || "1d" }),
    });
    const rows = res?.result?.rows ?? 0;
    showToast(`Updated Parquet cache for ${st.ticker} (${rows} rows)`);
    if (navSeq === AppState.navigationSeq) {
      await openStockDetail(st.ticker, AppState.selectedPredictionId);
    }
  } catch (err) {
    showToast("Cache refresh failed: " + err.message, true);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Update Cache (data_loader.py)";
    }
  }
}

export async function submitPredictModal() {
  const navSeq = AppState.navigationSeq;
  const btn = document.getElementById("btnSubmitPredictModal");
  const ticker = document.getElementById("modalPredictTicker").value.trim().toUpperCase();
  const rawDate = document.getElementById("modalPredictAsOfDate")?.value?.trim() || "";
  let asOfDate = null;
  if (rawDate) {
    if (!/^\d{4}-\d{2}-\d{2}/.test(rawDate)) {
      showToast("Point-in-Time Date must be in YYYY-MM-DD format (e.g. 2026-02-11)", true);
      return;
    }
    asOfDate = rawDate;
  }
  const rawSamples = document.getElementById("modalPredictSamples")?.value?.trim() || "1";
  const numSamples = Number(rawSamples);
  if (!Number.isInteger(numSamples) || numSamples < 1 || numSamples > 100) {
    showToast("Num Samples must be a whole number between 1 and 100.", true);
    return;
  }
  const mcDropout = Boolean(document.getElementById("modalPredictMcDropout").checked);
  const refreshData = Boolean(document.getElementById("modalPredictRefreshData").checked);
  const modelRun = document.getElementById("modalPredictModel")?.value || null;

  if (!ticker) {
    showToast("Please enter a ticker symbol.", true);
    return;
  }

  if (btn) {
    btn.disabled = true;
    btn.textContent = "Running Prediction...";
  }
  try {
    const res = await apiFetch("/api/predict", {
      method: "POST",
      body: JSON.stringify({
        ticker,
        as_of_date: asOfDate,
        num_samples: numSamples,
        mc_dropout: mcDropout,
        refresh_data: refreshData,
        model_run: modelRun,
        interval: AppState.activeInterval || "1d",
      }),
    });
    document.getElementById("predictModal")?.classList.add("hidden");
    showToast(`Stored prediction #${res.prediction.id} for ${ticker}`);
    await loadOverview();
    if (navSeq === AppState.navigationSeq) {
      await openStockDetail(ticker, res.prediction.id);
    }
  } catch (err) {
    showToast("Prediction error: " + err.message, true);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Run & Store Prediction";
    }
  }
}
