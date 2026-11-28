/**
 * Model Runs & Benchmark Explorer View: Leaderboard, Multi-Horizon Benchmark Tests,
 * Top-K Backtest Simulations, Calibration Tiers, and History Extrapolations.
 */

import { AppState, apiFetch, showToast } from "../state.js";
import { escapeHtml, fmtSimplePctBadge, renderModelBadge } from "../formatters.js";
import { loadOverview, populateModelFilterDropdowns } from "./dashboard.js";

export async function loadModels() {
  try {
    const res = await apiFetch("/api/models");
    AppState.availableModels = res.models || [];
    AppState.activeModelRunId = res.active_run_id || "default";

    const fmtModelOptionLabel = (m) => {
      const actMark = m.run_id === AppState.activeModelRunId ? " (Active)" : "";
      const rolePrefix = m.champion_role ? `★ ${m.champion_role} — ` : "";
      const msStr = Array.isArray(m.milestones) && m.milestones.length ? ` [${m.milestones.join(",")}d]` : "";
      const icStr =
        m.test_ic !== null && m.test_ic !== undefined && Number(m.test_ic) !== 0
          ? ` [IC: ${Number(m.test_ic) >= 0 ? "+" : ""}${Number(m.test_ic).toFixed(3)}]`
          : m.test_score
          ? ` [Score: ${m.test_score}]`
          : "";
      return `${rolePrefix}${m.badge_label || m.run_id}: ${m.run_tag || m.run_id}${msStr}${icStr}${actMark}`;
    };

    // Populate #globalModelSelect
    const globalSel = document.getElementById("globalModelSelect");
    if (globalSel) {
      globalSel.innerHTML = AppState.availableModels
        .map(
          (m) =>
            `<option value="${escapeHtml(m.run_id)}" ${m.run_id === AppState.activeModelRunId ? "selected" : ""}>${escapeHtml(fmtModelOptionLabel(m))}</option>`
        )
        .join("");
    }

    // Populate modal & detail dropdowns
    const screenSel = document.getElementById("modalScreenModel");
    const predSel = document.getElementById("modalPredictModel");
    const detailSel = document.getElementById("detailModelSelect");

    const modalOpts = AppState.availableModels
      .map(
        (m) =>
          `<option value="${escapeHtml(m.run_id)}" ${m.run_id === AppState.activeModelRunId ? "selected" : ""}>${escapeHtml(fmtModelOptionLabel(m))}</option>`
      )
      .join("");

    if (screenSel) screenSel.innerHTML = modalOpts;
    if (predSel) predSel.innerHTML = modalOpts;
    if (detailSel) detailSel.innerHTML = modalOpts;

    // Populate table filter selects
    populateModelFilterDropdowns();

    if (AppState.view === "model_runs") {
      renderModelRunsView();
    }
  } catch (err) {
    console.error("Failed loading models:", err);
  }
}

export async function selectActiveModel(runId, promoteToRoot = false) {
  if (!runId) return;
  try {
    showToast(`Switching active model to ${runId}...`);
    const res = await apiFetch("/api/models/select", {
      method: "POST",
      body: JSON.stringify({ run_id: runId, promote_to_root: Boolean(promoteToRoot) }),
    });
    AppState.activeModelRunId = res.active_run_id;
    showToast(`Active model updated: ${res.active_run_id}${res.promoted_to_root ? " (Promoted to root)" : ""}`);
    await loadModels();
    await loadOverview();
    if (AppState.view === "model_runs") {
      renderModelRunsView();
    }
  } catch (err) {
    showToast(`Model selection failed: ${err.message}`, true);
  }
}

function getModelBacktestPreviewHtml(m) {
  const bt = m?.backtest || m?.test_evaluation?.backtest || null;
  const btHorizons = bt?.horizons || m?.per_horizon || {};
  const h1 = btHorizons["1d"] || btHorizons["1h"];
  const h2 = btHorizons["2d"] || btHorizons["2h"];
  const h5 = btHorizons["5d"] || btHorizons["5h"];
  const getAct = (h) => h?.actual_return ?? h?.backtest_actual_return ?? null;
  const getExc = (h) => h?.excess_return ?? h?.backtest_excess_return ?? null;

  const act1 = getAct(h1);
  const act2 = getAct(h2);
  const act5 = getAct(h5);

  if (act1 === null && act2 === null && act5 === null) {
    return '<span class="text-muted">--</span>';
  }

  const parts = [];
  if (act1 !== null && act1 !== undefined) {
    parts.push(`1d: ${fmtSimplePctBadge(act1)}`);
  }
  if (act2 !== null && act2 !== undefined) {
    parts.push(`2d: ${fmtSimplePctBadge(act2)}`);
  } else if (act5 !== null && act5 !== undefined) {
    parts.push(`5d: ${fmtSimplePctBadge(act5)}`);
  }
  const exc2 = getExc(h2) ?? getExc(h1);
  const excSub =
    exc2 !== null && exc2 !== undefined
      ? `<div class="text-muted" style="font-size:10.5px;">Alpha: ${(Number(exc2) >= 0 ? "+" : "") + (Number(exc2) * 100).toFixed(1)}%</div>`
      : "";
  return `<div class="col-nowrap">${parts.join(" • ")}${excSub}</div>`;
}

export function inferModelMilestones(m, sum = null) {
  if (Array.isArray(m?.milestones) && m.milestones.length) return m.milestones;
  const arch = sum?.architecture || {};
  const hp = sum?.training_hyperparameters || {};
  if (Array.isArray(arch.milestones) && arch.milestones.length) return arch.milestones;
  if (Array.isArray(hp.milestones) && hp.milestones.length) return hp.milestones;
  const ph = sum?.test_evaluation?.per_horizon || m?.per_horizon || {};
  const phKeys = Object.keys(ph);
  if (phKeys.includes("3d")) return [1, 2, 3, 5];
  if (phKeys.includes("20d")) return [1, 2, 5, 20];
  const rid = String(m?.run_id || sum?.run_id || "").toLowerCase();
  if (rid.includes("m1235")) return [1, 2, 3, 5];
  return [1, 2, 5, 20];
}

export function renderModelRunsView() {
  const tbody = document.getElementById("modelRunsLeaderboardTbody");
  if (!tbody) return;
  const models = AppState.availableModels || [];
  if (!models.length) {
    tbody.innerHTML =
      '<tr><td colspan="15" style="text-align:center;padding:24px;" class="text-muted">No model runs found in ML_stock/checkpoints.</td></tr>';
    return;
  }

  // Find lowest test_score (> 0) and highest test_ic (> 0)
  let bestScore = Infinity;
  let bestIc = -Infinity;
  models.forEach((m) => {
    if (
      m.test_score !== null &&
      m.test_score !== undefined &&
      !isNaN(m.test_score) &&
      Number(m.test_score) > 0.0 &&
      Number(m.test_score) < bestScore
    ) {
      bestScore = Number(m.test_score);
    }
    if (
      m.test_ic !== null &&
      m.test_ic !== undefined &&
      !isNaN(m.test_ic) &&
      Number(m.test_ic) > 0.0 &&
      Number(m.test_ic) > bestIc
    ) {
      bestIc = Number(m.test_ic);
    }
  });

  if (!AppState.selectedLeaderboardRunId) {
    AppState.selectedLeaderboardRunId = AppState.activeModelRunId || models[0].run_id;
  }

  tbody.innerHTML = models
    .map((m) => {
      const isSelected = m.run_id === AppState.selectedLeaderboardRunId;
      const isActive = m.run_id === AppState.activeModelRunId;
      const isBestScore =
        m.test_score !== null &&
        m.test_score !== undefined &&
        !isNaN(m.test_score) &&
        Number(m.test_score) > 0.0 &&
        Number(m.test_score) <= bestScore;
      const isBestIc =
        m.test_ic !== null &&
        m.test_ic !== undefined &&
        !isNaN(m.test_ic) &&
        Number(m.test_ic) > 0.0 &&
        Number(m.test_ic) >= bestIc - 1e-5;

      const safeRunId = escapeHtml(m.run_id);
      const safeTag = escapeHtml(m.run_tag || m.run_id);
      const safeModelType = escapeHtml(m.model_type || "market_query");
      const featCount =
        m.num_features ||
        (safeRunId.includes("20feat") || safeRunId.includes("m1235")
          ? 20
          : safeRunId.includes("12-32-43") || safeRunId.includes("16-27-52")
          ? 10
          : 16);
      const ctxSize = m.market_context_size
        ? ` • K=${m.market_context_size}`
        : safeRunId.includes("broad")
        ? " • K=256"
        : "";

      const runStatus = String(m.status || "completed").toLowerCase();
      const subStatusHtml =
        runStatus === "running"
          ? '<span class="status-pill-running">⟳ Running</span>'
          : runStatus === "interrupted"
          ? '<span class="status-pill-interrupted">⏸ Partial</span>'
          : '<span class="status-pill-completed">✓ Ready</span>';

      const statusHtml = isActive
        ? `<div style="display:flex;flex-direction:column;gap:2px;"><span class="active-run-indicator">● Active</span>${subStatusHtml}</div>`
        : subStatusHtml;

      const sLayers = Number(m.short_layers || 1);
      const lLayers = Number(m.long_layers || 1);
      const vLayers = Number(m.vol_layers || 1);
      const is1Head = m.run_id.includes("1head") || (m.run_tag || "").includes("1head");
      const headsBadge = is1Head
        ? '<span class="badge badge-model-1head">1-Head</span>'
        : `<span class="badge badge-model-3head">3-Head (${sLayers}-${lLayers}-${vLayers})</span>`;

      const msList = inferModelMilestones(m);
      const msStr = msList.join(",") + "d";
      const msBadge = msList.includes(3)
        ? `<span class="badge badge-model-m1235 font-mono" title="Short-term 1, 2, 3, 5-day milestones">${msStr}</span>`
        : `<span class="badge badge-universe font-mono" title="Milestones: ${msStr}">${msStr}</span>`;

      const champPill = m.champion_role
        ? `<span class="badge badge-champion" title="Designated Best Checkpoint">${escapeHtml(m.champion_role)}</span>`
        : "";

      const layersStr = `${m.num_layers || 4}L enc / ${m.market_layers || 4}L mkt`;
      const bestEpStr = m.best_epoch ? `Ep ${m.best_epoch}${m.epochs_ran ? `/${m.epochs_ran}` : ""}` : "--";
      const scoreVal = m.test_score ?? m.val_score;
      const isValFallback =
        (m.test_score === null || m.test_score === undefined) && m.val_score !== null && m.val_score !== undefined;
      const scoreStr =
        scoreVal !== null && scoreVal !== undefined
          ? isBestScore && !isValFallback
            ? `<span class="metric-pill-best">${scoreVal} ★</span>`
            : `<span class="metric-pill-val">${scoreVal}${isValFallback ? ' <span class="text-muted" style="font-size:10px;">(val)</span>' : ""}</span>`
          : "--";
      const maeStr =
        m.test_mae !== null && m.test_mae !== undefined ? `${(Number(m.test_mae) * 100).toFixed(2)}%` : "--";
      const hitVal = m.test_dir_acc ?? m.val_dir_acc;
      const hitStr = hitVal !== null && hitVal !== undefined ? `${(Number(hitVal) * 100).toFixed(1)}%` : "--";
      const icVal = m.test_ic ?? m.val_ic;
      const icStr =
        icVal !== null && icVal !== undefined && Number(icVal) !== 0
          ? isBestIc && m.test_ic !== null && m.test_ic !== undefined
            ? `<span class="metric-pill-best">${Number(icVal) >= 0 ? "+" : ""}${Number(icVal).toFixed(3)} ★</span>`
            : `${Number(icVal) >= 0 ? "+" : ""}${Number(icVal).toFixed(3)}`
          : "--";
      const covStr =
        m.test_cov80 !== null && m.test_cov80 !== undefined && Number(m.test_cov80) > 0
          ? `${(Number(m.test_cov80) * 100).toFixed(1)}%`
          : "--";
      const calibMaeStr =
        m.test_calib_mae !== null && m.test_calib_mae !== undefined && Number(m.test_calib_mae) > 0
          ? `${(Number(m.test_calib_mae) * 100).toFixed(2)}%`
          : "--";
      const durStr =
        m.duration_sec !== null && m.duration_sec !== undefined && Number(m.duration_sec) > 0
          ? `${(Number(m.duration_sec) / 3600).toFixed(1)}h`
          : "--";
      const btPreviewHtml = getModelBacktestPreviewHtml(m);

      return `
        <tr class="${isSelected ? "selected-run-row" : ""}" data-action="inspect-model" data-run-id="${safeRunId}">
          <td class="col-nowrap">${statusHtml}</td>
          <td class="col-nowrap">
            <strong>${safeTag}</strong>
            <div style="margin-top:2px;display:flex;gap:4px;flex-wrap:wrap;">
              ${renderModelBadge(m.run_id, m)}
              ${champPill}
            </div>
          </td>
          <td class="col-nowrap font-mono text-muted" style="font-size:11.5px;">${safeModelType} • ${featCount}f${ctxSize}</td>
          <td class="col-nowrap font-mono" style="font-size:12px;">${layersStr}</td>
          <td class="col-nowrap">${msBadge} ${headsBadge}</td>
          <td class="col-nowrap font-mono">${bestEpStr}</td>
          <td class="col-nowrap font-mono">${scoreStr}</td>
          <td class="col-nowrap font-mono">${maeStr}</td>
          <td class="col-nowrap font-mono">${hitStr}</td>
          <td class="col-nowrap font-mono">${icStr}</td>
          <td class="col-nowrap font-mono">${covStr}</td>
          <td class="col-nowrap font-mono">${calibMaeStr}</td>
          <td class="col-nowrap font-mono">${btPreviewHtml}</td>
          <td class="col-nowrap font-mono text-muted" style="font-size:11.5px;">${durStr}</td>
          <td class="col-nowrap">
            <button class="btn btn-xs ${isActive ? "btn-secondary" : "btn-primary"}" data-action="activate-model" data-run-id="${safeRunId}">
              ${isActive ? "Active" : "Activate"}
            </button>
          </td>
        </tr>`;
    })
    .join("");

  if (AppState.selectedLeaderboardRunId) {
    inspectModelRun(AppState.selectedLeaderboardRunId, false);
  }
}

let inspectModelRequestSeq = 0;

export async function inspectModelRun(runId, reRenderTable = true) {
  if (!runId) return;
  const seq = ++inspectModelRequestSeq;
  AppState.selectedLeaderboardRunId = runId;

  if (reRenderTable) {
    const rows = document.querySelectorAll(".runs-leaderboard-table tbody tr");
    rows.forEach((r) => {
      r.classList.toggle("selected-run-row", r.dataset.runId === runId || r.textContent.includes(runId));
    });
  }

  // Update activation bar
  const activeBarId = document.getElementById("activeBarRunId");
  const activeBarBadge = document.getElementById("activeBarBadge");
  const activeBarPath = document.getElementById("activeBarPath");
  const modelObj = (AppState.availableModels || []).find((x) => x.run_id === runId) || null;
  if (activeBarId) activeBarId.textContent = runId;
  if (activeBarBadge) {
    const champHtml = modelObj?.champion_role
      ? ` <span class="badge badge-champion">${escapeHtml(modelObj.champion_role)}</span>`
      : "";
    activeBarBadge.innerHTML = renderModelBadge(runId, modelObj) + champHtml;
  }

  try {
    const data = await apiFetch(`/api/models/${encodeURIComponent(runId)}`);
    if (seq !== inspectModelRequestSeq) return;
    AppState.selectedModelDetail = data;

    if (activeBarPath) activeBarPath.textContent = data.checkpoint_path || "";
    const headerTag = document.getElementById("modelInspectionHeaderTag");
    if (headerTag) {
      const msList = inferModelMilestones(modelObj, data.summary);
      headerTag.textContent = `Inspecting: ${runId} • Milestones: ${msList.join(", ")}d • Checkpoint: ${data.exists ? "Available" : "Missing"}`;
    }

    renderRunSubtabs(data);
  } catch (err) {
    if (seq !== inspectModelRequestSeq) return;
    console.error("Failed fetching model detail for", runId, err);
  }
}

function parseHorizonStep(hKey) {
  const num = parseInt(hKey, 10);
  return isNaN(num) ? 999 : num;
}

function buildBacktestSectionHtml(data, sum, metrics) {
  const bt = metrics.backtest || sum.backtest || data.backtest || null;
  const perHorizon = metrics.per_horizon || sum.per_horizon || {};
  const btHorizons = bt?.horizons || {};
  const hp = sum.training_hyperparameters || {};
  const npzMeta = data.test_predictions_summary || sum.test_predictions_summary || null;

  // Discover per-horizon keys dynamically from Object.keys(perHorizon) + Object.keys(btHorizons)
  const allHKeys = new Set([...Object.keys(btHorizons), ...Object.keys(perHorizon)]);
  const activeHKeys = Array.from(allHKeys)
    .filter(
      (k) => btHorizons[k] !== undefined || (perHorizon[k] && perHorizon[k].backtest_actual_return !== undefined)
    )
    .sort((a, b) => parseHorizonStep(a) - parseHorizonStep(b));

  if (!activeHKeys.length && !npzMeta) {
    return `<div class="text-muted" style="padding:12px 0;">No out-of-sample Top-K portfolio backtest recorded for this checkpoint.</div>`;
  }

  const topK = bt?.top_k ?? 5;
  const testStart = hp.test_start || "2026-07-01";
  const testEnd = hp.test_end || "2026-10-02";

  // Find best actual return horizon for KPI highlight
  let bestH = null;
  let bestAct = -Infinity;
  activeHKeys.forEach((k) => {
    const hData = btHorizons[k] || perHorizon[k] || {};
    const act = hData.actual_return ?? hData.backtest_actual_return;
    if (act !== null && act !== undefined && Number(act) > bestAct) {
      bestAct = Number(act);
      bestH = k;
    }
  });

  const h1Data = btHorizons["1d"] || btHorizons["1h"] || perHorizon["1d"] || perHorizon["1h"] || {};
  const h2Data = btHorizons["2d"] || btHorizons["2h"] || perHorizon["2d"] || perHorizon["2h"] || {};
  const totDays = h1Data.total_days ?? h1Data.backtest_total_days ?? h2Data.total_days ?? h2Data.backtest_total_days ?? 63;

  const npzCardHtml = npzMeta
    ? `<div class="backtest-kpi-card">
         <div class="bk-label">Test Predictions Archive (.npz)</div>
         <div class="bk-val font-mono">${Number(npzMeta.num_samples || npzMeta.preds_shape?.[0] || 8064).toLocaleString()} samples</div>
         <div class="bk-sub font-mono">Shape: ${JSON.stringify(npzMeta.preds_shape || [8064, 4, 7])} • Milestones: ${(npzMeta.milestones || []).join(",")}d</div>
       </div>`
    : `<div class="backtest-kpi-card">
         <div class="bk-label">Test Evaluation Window</div>
         <div class="bk-val font-mono">${escapeHtml(testStart)} → ${escapeHtml(testEnd)}</div>
         <div class="bk-sub">${totDays} Out-of-Sample Trading Days</div>
       </div>`;

  const kpiStripHtml = `
    <div class="backtest-kpi-grid">
      <div class="backtest-kpi-card">
        <div class="bk-label">Portfolio Strategy</div>
        <div class="bk-val">Top-${topK} Long-Only Positive</div>
        <div class="bk-sub">Staggered 1/M Daily Tranche • Compounded</div>
      </div>
      <div class="backtest-kpi-card">
        <div class="bk-label">1-Day Tranche Return (100%/d)</div>
        <div class="bk-val font-mono">${fmtSimplePctBadge(h1Data.actual_return ?? h1Data.backtest_actual_return)}</div>
        <div class="bk-sub font-mono">Alpha: ${fmtSimplePctBadge(h1Data.excess_return ?? h1Data.backtest_excess_return)} • Win: ${h1Data.win_rate !== undefined || h1Data.backtest_win_rate !== undefined ? ((Number(h1Data.win_rate ?? h1Data.backtest_win_rate) * 100).toFixed(1) + "%") : "--"}</div>
      </div>
      <div class="backtest-kpi-card">
        <div class="bk-label">2-Day Tranche Return (50%/d)</div>
        <div class="bk-val font-mono">${fmtSimplePctBadge(h2Data.actual_return ?? h2Data.backtest_actual_return)}</div>
        <div class="bk-sub font-mono">Alpha: ${fmtSimplePctBadge(h2Data.excess_return ?? h2Data.backtest_excess_return)} • Win: ${h2Data.win_rate !== undefined || h2Data.backtest_win_rate !== undefined ? ((Number(h2Data.win_rate ?? h2Data.backtest_win_rate) * 100).toFixed(1) + "%") : "--"}</div>
      </div>
      ${npzCardHtml}
    </div>
  `;

  const rowsHtml = activeHKeys
    .map((hKey) => {
      const b = btHorizons[hKey] || {};
      const p = perHorizon[hKey] || {};
      const mDays = parseHorizonStep(hKey) || 1;
      const alloc = b.daily_allocation_fraction ?? 1.0 / mDays;
      const actDays = b.active_days ?? p.backtest_active_days ?? "--";
      const totalDays = b.total_days ?? p.backtest_total_days ?? "--";
      const predRet = b.predicted_return ?? p.backtest_pred_return;
      const actRet = b.actual_return ?? p.backtest_actual_return;
      const benchRet = b.benchmark_return ?? p.backtest_bench_return;
      const excRet = b.excess_return ?? p.backtest_excess_return;
      const winRate = b.win_rate ?? p.backtest_win_rate;
      const meanPredTrade = b.mean_predicted_trade_return;
      const meanActTrade = b.mean_actual_trade_return;
      const isBestRow = hKey === bestH;

      return `
        <tr class="${isBestRow ? "selected-run-row" : ""}">
          <td class="col-nowrap"><strong>${escapeHtml(hKey)} Horizon</strong> ${isBestRow ? '<span class="badge badge-champion">Best Return</span>' : ""}</td>
          <td class="col-nowrap font-mono">${(Number(alloc) * 100).toFixed(1)}% (1/${mDays})</td>
          <td class="col-nowrap font-mono">${actDays} / ${totalDays}d</td>
          <td class="col-nowrap font-mono">${fmtSimplePctBadge(predRet)}</td>
          <td class="col-nowrap font-mono"><strong>${fmtSimplePctBadge(actRet)}</strong></td>
          <td class="col-nowrap font-mono">${fmtSimplePctBadge(benchRet)}</td>
          <td class="col-nowrap font-mono"><strong>${fmtSimplePctBadge(excRet)}</strong></td>
          <td class="col-nowrap font-mono">${winRate !== null && winRate !== undefined ? (Number(winRate) * 100).toFixed(1) + "%" : "--"}</td>
          <td class="col-nowrap font-mono text-muted">${meanPredTrade !== undefined && meanPredTrade !== null ? fmtSimplePctBadge(meanPredTrade) : "--"} / ${meanActTrade !== undefined && meanActTrade !== null ? fmtSimplePctBadge(meanActTrade) : "--"}</td>
        </tr>
      `;
    })
    .join("");

  return `
    <div>
      <h3 class="sub-heading">📈 Staggered-Tranche Top-${topK} Positive Backtest (Compounded 1/M Daily Allocation)</h3>
      ${kpiStripHtml}
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Milestone Horizon</th>
              <th>Daily Tranche Alloc</th>
              <th>Active / Total Days</th>
              <th>Compounded Pred Return</th>
              <th>Compounded Actual Return</th>
              <th>Benchmark Return</th>
              <th>Net Excess Return (Alpha)</th>
              <th>Daily Tranche Win Rate</th>
              <th>Mean Trade (Pred / Actual)</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    </div>
  `;
}

export function renderRunSubtabs(data) {
  const sum = data.summary || {};
  const metrics = sum.test_evaluation || sum.test_metrics || {};
  const perHorizon = metrics.per_horizon || sum.per_horizon || {};
  const btHorizons = (metrics.backtest || sum.backtest || {}).horizons || {};

  // 1. Per-Horizon Test Benchmark + Backtest Columns
  const bTbody = document.getElementById("runBenchmarkTbody");
  if (bTbody) {
    // Dynamically discover all horizon keys from perHorizon, btHorizons, and metrics
    const allHKeys = new Set([...Object.keys(perHorizon), ...Object.keys(btHorizons)]);
    Object.keys(metrics).forEach((k) => {
      const match = k.match(/^(?:test_)?(\d+[dh])_mae$/);
      if (match) allHKeys.add(match[1]);
    });

    const presentHorizons = Array.from(allHKeys).sort((a, b) => parseHorizonStep(a) - parseHorizonStep(b));
    const horizons = [...presentHorizons, "Aggregate"];
    const rows = [];

    horizons.forEach((hKey, idx) => {
      const prefix = hKey === "Aggregate" ? "test" : `test_${hKey}`;
      const isAgg = hKey === "Aggregate";
      const hObj = isAgg ? {} : perHorizon[hKey] || {};
      const btObj = isAgg ? {} : btHorizons[hKey] || {};
      const hNum = idx + 1;

      const mae = isAgg
        ? metrics.test_mae ?? metrics.mae_median ?? metrics.mae
        : hObj.mae ?? metrics[`${prefix}_mae`] ?? metrics[`${hKey}_mae`] ?? metrics[`mae_h${hNum}`];
      const rmse = isAgg
        ? metrics.test_rmse ?? metrics.rmse
        : hObj.rmse ?? metrics[`${prefix}_rmse`] ?? metrics[`${hKey}_rmse`] ?? metrics[`rmse_h${hNum}`];
      const pinball = isAgg
        ? metrics.test_pinball ?? metrics.pinball_loss ?? metrics.test_loss ?? metrics.combined_score
        : hObj.pinball ?? metrics[`${prefix}_pinball`] ?? metrics[`${hKey}_pinball`] ?? metrics[`pinball_h${hNum}`];
      const dirAcc = isAgg
        ? metrics.test_dir_acc ?? metrics.directional_accuracy ?? metrics.dir_acc
        : hObj.dir_acc ?? metrics[`${prefix}_dir_acc`] ?? metrics[`${hKey}_dir_acc`] ?? metrics[`dir_acc_h${hNum}`];
      const ic = isAgg
        ? metrics.test_ic ?? metrics.ic_median ?? metrics.ic
        : hObj.ic ?? metrics[`${prefix}_ic`] ?? metrics[`${hKey}_ic`] ?? metrics[`ic_h${hNum}`];
      const cov80 = isAgg
        ? metrics.test_cov80 ?? metrics.coverage_80pct_band ?? metrics.cov80
        : hObj.coverage_80 ?? metrics[`${prefix}_cov80`] ?? metrics[`${hKey}_cov80`] ?? metrics[`coverage_h${hNum}`];
      const width80 = isAgg
        ? metrics.test_width80 ?? metrics.mean_interval_width ?? metrics.mean_interval_width_80pct ?? metrics.width80
        : hObj.width_80 ?? metrics[`${prefix}_width80`] ?? metrics[`${hKey}_width80`] ?? metrics[`width_h${hNum}`];

      const btActual = isAgg
        ? null
        : btObj.actual_return ?? hObj.backtest_actual_return ?? metrics[`backtest_actual_return_h${hNum}`];
      const btExcess = isAgg
        ? null
        : btObj.excess_return ?? hObj.backtest_excess_return ?? metrics[`backtest_excess_return_h${hNum}`];
      const btWin = isAgg
        ? null
        : btObj.win_rate ?? hObj.backtest_win_rate ?? metrics[`backtest_win_rate_h${hNum}`];

      if (
        mae !== undefined ||
        dirAcc !== undefined ||
        ic !== undefined ||
        cov80 !== undefined ||
        pinball !== undefined
      ) {
        rows.push(`
          <tr class="${isAgg ? "selected-run-row" : ""}">
            <td class="col-nowrap"><strong>${isAgg ? "Aggregate (Overall)" : escapeHtml(hKey)}</strong></td>
            <td class="col-nowrap font-mono">${mae !== undefined && mae !== null ? (Number(mae) * 100).toFixed(2) + "%" : "--"}</td>
            <td class="col-nowrap font-mono">${rmse !== undefined && rmse !== null ? (Number(rmse) * 100).toFixed(2) + "%" : "--"}</td>
            <td class="col-nowrap font-mono">${pinball !== undefined && pinball !== null ? Number(pinball).toFixed(5) : "--"}</td>
            <td class="col-nowrap font-mono">${dirAcc !== undefined && dirAcc !== null ? (Number(dirAcc) * 100).toFixed(1) + "%" : "--"}</td>
            <td class="col-nowrap font-mono"><strong>${ic !== undefined && ic !== null ? (Number(ic) >= 0 ? "+" : "") + Number(ic).toFixed(3) : "--"}</strong></td>
            <td class="col-nowrap font-mono">${cov80 !== undefined && cov80 !== null ? (Number(cov80) * 100).toFixed(1) + "%" : "--"}</td>
            <td class="col-nowrap font-mono">${width80 !== undefined && width80 !== null ? (Number(width80) * 100).toFixed(2) + "%" : "--"}</td>
            <td class="col-nowrap font-mono">${btActual !== null && btActual !== undefined ? fmtSimplePctBadge(btActual) : '<span class="text-muted">--</span>'}</td>
            <td class="col-nowrap font-mono">${btExcess !== null && btExcess !== undefined ? fmtSimplePctBadge(btExcess) : '<span class="text-muted">--</span>'}</td>
            <td class="col-nowrap font-mono">${btWin !== null && btWin !== undefined ? (Number(btWin) * 100).toFixed(1) + "%" : '<span class="text-muted">--</span>'}</td>
          </tr>
        `);
      }
    });

    if (rows.length) {
      bTbody.innerHTML = rows.join("");
    } else {
      bTbody.innerHTML =
        '<tr><td colspan="11" style="text-align:center;padding:16px;" class="text-muted">No test benchmark metrics found in this model checkpoint.</td></tr>';
    }
  }

  // Render Backtest & Out-of-Sample Simulation in both Subtab 1 summary section and Subtab 2 full pane
  const btHtml = buildBacktestSectionHtml(data, sum, metrics);
  const btSummarySection = document.getElementById("runBacktestSummarySection");
  if (btSummarySection) btSummarySection.innerHTML = btHtml;
  const btFullPane = document.getElementById("runBacktestFullPane");
  if (btFullPane) btFullPane.innerHTML = btHtml;

  // 3. Probability Cone Calibration (Aggregate + Per-Horizon)
  const calibStrip = document.getElementById("runCalibrationSummaryStrip");
  if (calibStrip) {
    const calibMae = metrics.calibration_mae ?? metrics.test_calib_mae;
    const coneInv = metrics.cone_inversion_rate ?? 0.0;
    const slack = sum.training_hyperparameters?.cone_slack ?? 0.08;
    if (calibMae !== undefined && calibMae !== null) {
      calibStrip.innerHTML = `
        <div class="backtest-kpi-grid">
          <div class="backtest-kpi-card">
            <div class="bk-label">Mean Calibration MAE</div>
            <div class="bk-val font-mono text-bull">${(Number(calibMae) * 100).toFixed(2)}%</div>
            <div class="bk-sub">Across 50%, 80%, and 90% confidence bands</div>
          </div>
          <div class="backtest-kpi-card">
            <div class="bk-label">Cone Quantile Inversion Rate</div>
            <div class="bk-val font-mono text-bull">${(Number(coneInv) * 100).toFixed(2)}%</div>
            <div class="bk-sub">Non-crossing monotonic head guarantee (Slack @ ${(Number(slack) * 100).toFixed(0)}%)</div>
          </div>
        </div>
      `;
    } else {
      calibStrip.innerHTML = "";
    }
  }

  const cTbody = document.getElementById("runCalibrationTbody");
  if (cTbody) {
    const tiers = [
      {
        name: "50% Core Band [25%–75%]",
        target: 0.50,
        covKeys: ["coverage_50pct_band", "test_cov50", "cov50"],
        widthKeys: ["mean_interval_width_50pct", "test_width50", "width50"],
      },
      {
        name: "80% Standard Band [10%–90%]",
        target: 0.80,
        covKeys: ["coverage_80pct_band", "test_cov80", "cov80"],
        widthKeys: ["mean_interval_width", "mean_interval_width_80pct", "test_width80", "width80"],
      },
      {
        name: "90% Tail Band [5%–95%]",
        target: 0.90,
        covKeys: ["coverage_90pct_band", "test_cov90", "cov90"],
        widthKeys: ["mean_interval_width_90pct", "test_width90", "width90"],
      },
    ];
    let hasCalib = false;
    const cRows = tiers.map((t) => {
      let realized;
      for (const k of t.covKeys) {
        if (metrics[k] !== undefined && metrics[k] !== null) {
          realized = metrics[k];
          break;
        }
      }
      let width;
      for (const k of t.widthKeys) {
        if (metrics[k] !== undefined && metrics[k] !== null) {
          width = metrics[k];
          break;
        }
      }
      if (realized !== undefined && realized !== null) {
        hasCalib = true;
        const gap = Number(realized) - t.target;
        const gapSign = gap >= 0 ? "+" : "";
        const gapCls = Math.abs(gap) <= 0.04 ? "text-bull" : "text-vol";
        return `
          <tr>
            <td class="col-nowrap"><strong>${t.name}</strong></td>
            <td class="col-nowrap font-mono">${(t.target * 100).toFixed(0)}%</td>
            <td class="col-nowrap font-mono"><strong>${(Number(realized) * 100).toFixed(1)}%</strong></td>
            <td class="col-nowrap font-mono ${gapCls}">${gapSign}${(gap * 100).toFixed(2)}%</td>
            <td class="col-nowrap font-mono">${width !== undefined && width !== null ? (Number(width) * 100).toFixed(2) + "%" : "--"}</td>
            <td class="col-nowrap"><span class="badge ${Math.abs(gap) <= 0.04 ? "badge-bullish" : "badge-volatility"}">${Math.abs(gap) <= 0.04 ? "Calibrated ✓" : "Slight Bias"}</span></td>
          </tr>
        `;
      }
      return "";
    });

    if (hasCalib) {
      cTbody.innerHTML = cRows.join("");
    } else {
      cTbody.innerHTML =
        '<tr><td colspan="6" style="text-align:center;padding:16px;" class="text-muted">No calibration tiers recorded for this run.</td></tr>';
    }
  }

  // Per-Horizon Calibration Table
  const phCalibWrap = document.getElementById("runPerHorizonCalibrationWrap");
  if (phCalibWrap) {
    const phKeys = Object.keys(perHorizon).sort((a, b) => parseHorizonStep(a) - parseHorizonStep(b));
    if (phKeys.length) {
      const phRows = phKeys
        .map((k) => {
          const h = perHorizon[k] || {};
          const fmtCW = (c, w) =>
            c !== null && c !== undefined && w !== null && w !== undefined
              ? `<strong>${(Number(c) * 100).toFixed(1)}%</strong> cov / ${(Number(w) * 100).toFixed(2)}% width`
              : "--";
          return `
            <tr>
              <td class="col-nowrap"><strong>${escapeHtml(k)} Horizon</strong></td>
              <td class="col-nowrap font-mono">${fmtCW(h.coverage_50, h.width_50)}</td>
              <td class="col-nowrap font-mono">${fmtCW(h.coverage_80, h.width_80)}</td>
              <td class="col-nowrap font-mono">${fmtCW(h.coverage_90, h.width_90)}</td>
            </tr>
          `;
        })
        .join("");
      phCalibWrap.innerHTML = `
        <h3 class="sub-heading">Per-Horizon 7-Quantile Confidence Band Coverage &amp; Width</h3>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Milestone Horizon</th>
                <th>50% Core [25%–75%] (Cov / Width)</th>
                <th>80% Standard [10%–90%] (Cov / Width)</th>
                <th>90% Tail [5%–95%] (Cov / Width)</th>
              </tr>
            </thead>
            <tbody>${phRows}</tbody>
          </table>
        </div>
      `;
    } else {
      phCalibWrap.innerHTML = "";
    }
  }

  // 4. Epoch Training History & Learning Curve Extrapolation
  const extrapWrap = document.getElementById("runExtrapolationCardWrap");
  if (extrapWrap) {
    const extrap = data.extrapolation || sum.extrapolation || null;
    if (extrap) {
      const bestModelName = extrap.best_fit_model || extrap.best_model_name || "--";
      const obsEp = extrap.updated_at_epoch ?? extrap.observed_epochs ?? extrap.fit_end_epoch ?? "--";
      const targetEp = extrap.target_epoch ?? 100;
      const projTarget = extrap.projected_target ?? extrap.projected_target_value;
      const projRange = extrap.projected_range || extrap.projected_target_range || [];
      const rangeStr =
        projRange.length === 2
          ? `[${Number(projRange[0]).toFixed(5)} – ${Number(projRange[1]).toFixed(5)}]`
          : "";

      let modelsTableHtml = "";
      if (extrap.models && typeof extrap.models === "object") {
        const mRows = Object.entries(extrap.models)
          .map(([mKey, mVal]) => {
            const label = mVal.name || mKey;
            return `
              <tr>
                <td class="col-nowrap"><strong>${escapeHtml(label)}</strong></td>
                <td class="col-nowrap font-mono text-muted">${escapeHtml(mVal.formula || "--")}</td>
                <td class="col-nowrap font-mono">${mVal.r2 !== undefined ? Number(mVal.r2).toFixed(4) : "--"}</td>
                <td class="col-nowrap font-mono">${mVal.rmse !== undefined ? Number(mVal.rmse).toFixed(6) : "--"}</td>
                <td class="col-nowrap font-mono">${mVal.pred_50 !== undefined ? Number(mVal.pred_50).toFixed(5) : "--"}</td>
                <td class="col-nowrap font-mono"><strong>${mVal.pred_target !== undefined ? Number(mVal.pred_target).toFixed(5) : "--"}</strong></td>
              </tr>
            `;
          })
          .join("");
        modelsTableHtml = `
          <div class="table-wrap" style="margin-top: 8px;">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Scaling Law Model</th>
                  <th>Fitted Asymptotic Formula</th>
                  <th>R² Fit</th>
                  <th>RMSE</th>
                  <th>Proj @ Ep 50</th>
                  <th>Proj @ Ep ${targetEp}</th>
                </tr>
              </thead>
              <tbody>${mRows}</tbody>
            </table>
          </div>
        `;
      }

      extrapWrap.innerHTML = `
        <div class="extrapolation-card">
          <div class="extrapolation-header">
            <div>
              <strong>📐 Post-Warmup Learning-Curve Extrapolation</strong>
              <span class="badge badge-model-v2" style="margin-left:6px;">${escapeHtml(bestModelName)}</span>
            </div>
            <div class="font-mono" style="font-size:12px;">
              Observed: <strong>Epoch ${obsEp}</strong> &rarr; Projected Epoch ${targetEp} Score:
              <span class="metric-pill-best">${projTarget !== undefined && projTarget !== null ? Number(projTarget).toFixed(5) : "--"}</span>
              <span class="text-muted">${rangeStr}</span>
            </div>
          </div>
          ${modelsTableHtml}
        </div>
      `;
    } else {
      extrapWrap.innerHTML = "";
    }
  }

  const hTbody = document.getElementById("runHistoryTbody");
  if (hTbody) {
    const hist = data.history_rows || [];
    if (!hist.length) {
      hTbody.innerHTML =
        '<tr><td colspan="10" style="text-align:center;padding:16px;" class="text-muted">No history.csv available for this run.</td></tr>';
    } else {
      const bestEp = Number(sum.best_validation?.best_epoch ?? sum.best_epoch ?? 0);
      hTbody.innerHTML = hist
        .map((r) => {
          const ep = Number(r.epoch || 0);
          const isBestFlag = String(r.is_best || "").toLowerCase() === "true" || r.is_best === "1";
          const isBest = (bestEp > 0 && ep === bestEp) || (bestEp === 0 && isBestFlag);
          const valScore = r.combined_score ?? r.val_score;
          const valPinball = r.pinball_loss;
          const valDirAcc = r.directional_accuracy ?? r.val_dir_acc;
          const valIc = r.ic_median ?? r.val_ic;
          const cov80 = r.coverage_80pct ?? r.coverage_80pct_band;

          return `
            <tr class="${isBest ? "selected-run-row" : ""}">
              <td class="col-nowrap font-mono"><strong>${isBest || isBestFlag ? '<span class="epoch-best-star" title="Checkpoint Saved">★</span>' : ""}Epoch ${ep}</strong></td>
              <td class="col-nowrap font-mono">${r.train_loss ? Number(r.train_loss).toFixed(5) : "--"}</td>
              <td class="col-nowrap font-mono">${r.val_loss ? Number(r.val_loss).toFixed(5) : "--"}</td>
              <td class="col-nowrap font-mono"><strong>${valScore !== undefined && valScore !== "" ? Number(valScore).toFixed(5) : "--"}</strong></td>
              <td class="col-nowrap font-mono">${valPinball !== undefined && valPinball !== "" ? Number(valPinball).toFixed(5) : "--"}</td>
              <td class="col-nowrap font-mono">${valDirAcc !== undefined && valDirAcc !== "" ? (Number(valDirAcc) * 100).toFixed(1) + "%" : "--"}</td>
              <td class="col-nowrap font-mono">${valIc !== undefined && valIc !== "" ? (Number(valIc) >= 0 ? "+" : "") + Number(valIc).toFixed(4) : "--"}</td>
              <td class="col-nowrap font-mono">${cov80 !== undefined && cov80 !== "" ? (Number(cov80) * 100).toFixed(1) + "%" : "--"}</td>
              <td class="col-nowrap font-mono text-muted">${r.lr ? Number(r.lr).toExponential(2) : "--"}</td>
              <td class="col-nowrap font-mono text-muted">${r.duration_sec ? Number(r.duration_sec).toFixed(1) + "s" : "--"}</td>
            </tr>
          `;
        })
        .join("");
    }
  }

  // 5. Architecture & Hyperparameters
  const hpGrid = document.getElementById("runHyperparamsGrid");
  if (hpGrid) {
    const arch = sum.architecture || {};
    const hp = sum.training_hyperparameters || {};
    const modelObj = (AppState.availableModels || []).find((x) => x.run_id === data.run_id) || null;
    const seqLen = arch.seq_len ?? hp.seq_len ?? 60;
    const rawMilestones = inferModelMilestones(modelObj, sum);
    const milestonesStr = Array.isArray(rawMilestones) ? rawMilestones.join(", ") : String(rawMilestones);
    const numFeatures =
      arch.num_features ??
      hp.num_features ??
      modelObj?.num_features ??
      (String(data.run_id || "").includes("20feat") || String(data.run_id || "").includes("m1235") ? 20 : 16);
    const patchLen = arch.patch_len ?? hp.patch_len ?? 8;
    const stride = arch.stride ?? hp.stride ?? 4;
    const dModel = arch.d_model ?? hp.d_model ?? 64;
    const numLayers = arch.num_layers ?? hp.num_layers ?? 4;
    const nhead = arch.nhead ?? arch.n_heads ?? hp.nhead ?? hp.n_heads ?? 4;
    const marketLayers = arch.market_layers ?? hp.market_layers ?? 4;
    const marketContext =
      arch.market_context_size ??
      hp.market_context_size ??
      modelObj?.market_context_size ??
      (String(data.run_id || "").includes("broad") ? 256 : 128);
    const modelType = arch.model_type || hp.model_type || "market_query";
    const sL = arch.short_anchor_layers ?? hp.short_anchor_layers ?? 1;
    const lL = arch.long_anchor_layers ?? hp.long_anchor_layers ?? 1;
    const vL = arch.vol_width_layers ?? hp.vol_width_layers ?? 1;
    const sDrop = arch.short_anchor_dropout ?? hp.short_anchor_dropout;
    const lDrop = arch.long_anchor_dropout ?? hp.long_anchor_dropout;
    const headDesc = `3-Head (${sL}-${lL}-${vL})${sDrop !== undefined && sDrop !== null ? ` • Drop: ${sDrop}/${lDrop}` : ""}`;
    const ckptMetric = hp.checkpoint_metric || arch.checkpoint_metric || "combined_ic";
    const weightDecay = hp.weight_decay ?? 0.001;
    const lr = hp.lr ?? 0.001;

    const items = [
      { label: "Model Architecture", val: modelType },
      { label: "Forecast Milestones", val: `${milestonesStr} days` },
      {
        label: "Input Feature Channels",
        val: `${numFeatures} features (${numFeatures === 20 ? "16 Isolated + 4 Cross-Sectional" : "Isolated"})`,
      },
      { label: "Encoder Layers (Target)", val: `${numLayers} layers (d_model=${dModel}, nhead=${nhead})` },
      { label: "Market Layers (Context)", val: `${marketLayers} layers (Context K=${marketContext})` },
      { label: "Decoupled 3-Head Config", val: headDesc },
      {
        label: "Multi-Scale & Channel Attn",
        val: `Multi-Scale: ${arch.multi_scale !== false ? "Fine (4/2) + Coarse (16/8)" : `Single (${patchLen}/${stride})`} • ChanAttn: ${arch.channel_attention !== false ? "On" : "Off"}`,
      },
      { label: "Sequence Lookback Length", val: `${seqLen} trading days` },
      { label: "Checkpoint Selection Metric", val: ckptMetric },
      {
        label: "Loss Multi-Term Weights",
        val: `Dir=${hp.direction_weight ?? 0.25}, IC=${hp.weight_ic ?? 0.03}, Cone=${hp.weight_cone ?? 0.10} (Slack=${hp.cone_slack ?? 0.08})`,
      },
      {
        label: "Optimizer & LR Schedule",
        val: `AdamW (lr=${lr}, wd=${weightDecay}, long_scale=${hp.long_anchor_lr_scale ?? 0.7})`,
      },
      {
        label: "EMA & Out-of-Sample Split",
        val: `EMA=${hp.use_ema !== false ? hp.ema_decay ?? 0.995 : "Off"} • Test: ${hp.test_start || "2026-07-01"} → ${hp.test_end || "2026-10-02"}`,
      },
      {
        label: "Hardware & Peak VRAM",
        val: `${sum.device_name || "GPU"}${sum.peak_vram_mb ? ` (${Number(sum.peak_vram_mb).toFixed(0)} MB)` : ""}`,
      },
      { label: "Checkpoint Location", val: data.checkpoint_path || "--" },
    ];
    hpGrid.innerHTML = items
      .map(
        (it) => `
        <div class="model-meta-item">
          <div class="meta-label">${escapeHtml(it.label)}</div>
          <div class="meta-val font-mono">${escapeHtml(String(it.val))}</div>
        </div>
      `
      )
      .join("");
  }

  // 6. Terminal Report
  const rPre = document.getElementById("runReportPre");
  if (rPre) {
    rPre.textContent = data.report_txt || "No report.txt found for this run.";
  }
}
