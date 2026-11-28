/**
 * Stock Detail View: Realized Price Trajectories, Milestones Evaluation,
 * Predictions Sidemenu, and Prediction Run / Cache Actions.
 */

import { AppState, apiFetch, showToast } from "../state.js";
import {
  escapeHtml,
  formatDate,
  formatTimestamp,
  fmtPct,
  fmtRetBadge,
  renderModelBadge,
  renderCategoryBadges,
} from "../formatters.js";
import { loadOverview } from "./dashboard.js";

let stockDetailRequestSeq = 0;

export async function openStockDetail(ticker, preferredPredId = null) {
  if (!ticker) return;
  const sym = ticker.trim().toUpperCase();
  const seq = ++stockDetailRequestSeq;
  try {
    const data = await apiFetch(`/api/stock/${encodeURIComponent(sym)}?bars=360&auto_fetch=1`);
    if (seq !== stockDetailRequestSeq) return;
    AppState.currentStock = data.stock;
    AppState.view = "stock";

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
    renderStockDetailView();
  } catch (err) {
    if (seq !== stockDetailRequestSeq) return;
    showToast(`Failed loading stock ${sym}: ` + err.message, true);
  }
}

export function getSelectedPrediction() {
  const st = AppState.currentStock;
  if (!st || !st.predictions) return null;
  return st.predictions.find((p) => p.id === AppState.selectedPredictionId) || null;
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

  if (st.latest_bar) {
    const pxEl = document.getElementById("detailLatestPrice");
    if (pxEl) pxEl.textContent = "$" + Number(st.latest_bar.close).toFixed(2);

    const dateEl = document.getElementById("detailLatestDate");
    if (dateEl) {
      const barTimeStr = formatTimestamp(st.latest_bar.timestamp || st.latest_bar.date);
      dateEl.textContent = `Last bar: ${barTimeStr} (${(st.bars || []).length} bars loaded)`;
    }

    const chgEl = document.getElementById("detailLatestChange");
    if (chgEl) {
      if (st.day_change_pct !== null && st.day_change_pct !== undefined) {
        const pct = st.day_change_pct * 100;
        chgEl.className = "stock-latest-change " + (pct >= 0 ? "text-bull" : "text-bear");
        chgEl.textContent = (pct >= 0 ? "+" : "") + pct.toFixed(2) + "% (1d)";
      } else {
        chgEl.textContent = "";
      }
    }
  }

  renderStockPredictionsSideMenu();
  renderStockChartsAndMilestones();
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
            Run #${p.id} • ${formatDate(p.created_at)} • Anchor Px: $${Number(p.anchor_close).toFixed(2)}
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
    mSub.textContent = `Overlaying Prediction #${activePred.id} (Anchor Date: ${anchorStr} @ $${Number(activePred.anchor_close).toFixed(2)}) onto ${st.ticker} market price chart.`;
  }
  if (cSub) {
    const elapsed = activePred.realized?.elapsed_trading_days || 0;
    const unitText = unit === "h" ? "trading hours" : "trading days";
    cSub.textContent = `Point-in-Time Probability Cone made on ${anchorStr} ($${Number(activePred.anchor_close).toFixed(2)}) vs. actual ${st.ticker} price performance (${elapsed} ${unitText} elapsed).`;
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
      const c25Price = p.q25 !== undefined ? `$${Number(p.q25).toFixed(2)}` : "--";
      const c75Price = p.q75 !== undefined ? `$${Number(p.q75).toFixed(2)}` : "--";
      const c25Ret = fmtPct(r.q25);
      const c75Ret = fmtPct(r.q75);
      const coreSpread = (r.q25 !== undefined && r.q75 !== undefined)
        ? (Math.exp(Number(r.q75)) - Math.exp(Number(r.q25))) * 100
        : (m.spread_50 ? Number(m.spread_50) * 100 : null);
      const coreSpreadStr = coreSpread !== null ? `${coreSpread.toFixed(2)}% spd` : "";

      // 80% Std [10%-90%]
      const s10Price = p.q10 !== undefined ? `$${Number(p.q10).toFixed(2)}` : "--";
      const s90Price = p.q90 !== undefined ? `$${Number(p.q90).toFixed(2)}` : "--";
      const s10Ret = fmtPct(r.q10);
      const s90Ret = fmtPct(r.q90);
      const stdSpread = (r.q10 !== undefined && r.q90 !== undefined)
        ? (Math.exp(Number(r.q90)) - Math.exp(Number(r.q10))) * 100
        : (m.spread_80 ? Number(m.spread_80) * 100 : null);
      const stdSpreadStr = stdSpread !== null ? `${stdSpread.toFixed(2)}% spd` : "";

      // 90% Tail [5%-95%]
      const t05Price = p.q05 !== undefined ? `$${Number(p.q05).toFixed(2)}` : "--";
      const t95Price = p.q95 !== undefined ? `$${Number(p.q95).toFixed(2)}` : "--";
      const t05Ret = fmtPct(r.q05);
      const t95Ret = fmtPct(r.q95);

      const targetDisp = formatTimestamp(m.target_timestamp || m.target_date);

      return `
        <tr>
          <td class="col-nowrap"><strong>${stepLabel}</strong></td>
          <td class="col-nowrap">${targetDisp}</td>
          <td class="col-nowrap">$${Number(p.q50).toFixed(2)} (${fmtRetBadge(r.q50)})</td>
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
          <td class="col-nowrap">${m.is_realized && m.actual_close !== null ? `<strong>$${Number(m.actual_close).toFixed(2)}</strong>` : '<span class="text-muted">Unrealized</span>'}</td>
          <td class="col-nowrap">${m.is_realized ? fmtRetBadge(m.actual_return) : '<span class="text-muted">--</span>'}</td>
          <td class="col-nowrap">${statusBadge}</td>
        </tr>`;
    })
    .join("");
}

export async function quickRunPrediction(ticker) {
  if (!ticker) return;
  showToast(`Running PatchTST prediction for ${ticker}...`);
  try {
    const res = await apiFetch("/api/predict", {
      method: "POST",
      body: JSON.stringify({ ticker, num_samples: 1, interval: AppState.activeInterval || "1d" }),
    });
    showToast(`Saved prediction #${res.prediction.id} for ${ticker}`);
    await loadOverview();
    await openStockDetail(ticker, res.prediction.id);
  } catch (err) {
    showToast(`Prediction failed for ${ticker}: ` + err.message, true);
  }
}

export async function runDetailStockPrediction() {
  const st = AppState.currentStock;
  if (!st) return;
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
  const numSamples = parseInt(document.getElementById("detailNumSamples")?.value || "1", 10);
  const mcDropout = Boolean(document.getElementById("detailMcDropout")?.checked);
  const modelRun = document.getElementById("detailModelSelect")?.value || null;

  btn.disabled = true;
  btn.textContent = "Predicting...";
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
    await openStockDetail(st.ticker, res.prediction.id);
  } catch (err) {
    showToast("Prediction error: " + err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Prediction";
  }
}

export async function refreshCurrentStockCache() {
  const st = AppState.currentStock;
  if (!st) return;
  const btn = document.getElementById("btnRefreshStockCache");
  btn.disabled = true;
  btn.textContent = "Updating via data_loader.py...";
  try {
    const res = await apiFetch("/api/cache/refresh", {
      method: "POST",
      body: JSON.stringify({ tickers: [st.ticker], force_refresh: false, interval: AppState.activeInterval || "1d" }),
    });
    showToast(`Updated Parquet cache for ${st.ticker} (${res.result.rows || 0} rows)`);
    await openStockDetail(st.ticker, AppState.selectedPredictionId);
  } catch (err) {
    showToast("Cache refresh failed: " + err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Update Cache (data_loader.py)";
  }
}

export async function submitPredictModal() {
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
  const numSamples = parseInt(document.getElementById("modalPredictSamples").value || "1", 10);
  const mcDropout = Boolean(document.getElementById("modalPredictMcDropout").checked);
  const refreshData = Boolean(document.getElementById("modalPredictRefreshData").checked);
  const modelRun = document.getElementById("modalPredictModel")?.value || null;

  if (!ticker) {
    showToast("Please enter a ticker symbol.", true);
    return;
  }

  btn.disabled = true;
  btn.textContent = "Running Prediction...";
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
    document.getElementById("predictModal").classList.add("hidden");
    showToast(`Stored prediction #${res.prediction.id} for ${ticker}`);
    await loadOverview();
    await openStockDetail(ticker, res.prediction.id);
  } catch (err) {
    showToast("Prediction error: " + err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run & Store Prediction";
  }
}
