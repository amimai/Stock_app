/**
 * Model Runs & Benchmark Explorer View: Leaderboard, Multi-Horizon Benchmark Tests,
 * Top-K Backtest Simulations, Calibration Tiers, and History Extrapolations.
 */

import { AppState, apiFetch, showToast } from "../state.js";
import { escapeHtml, fmtSimplePctBadge, renderModelBadge, fmtRetBadge } from "../formatters.js";
import { loadOverview, populateModelFilterDropdowns } from "./dashboard.js";
import { runTrackedJob } from "../jobs_poller.js";
import {
  loadAndRenderModelTickerDiagnostics,
  renderEnsembleTickerDiagnosticsHtml,
  resetTickerDiagnosticsState,
} from "./ticker_diagnostics.js";

export function getBacktestSettingsPayload(overrideFullUniverse = null) {
  const modeRaw = document.getElementById("btScreenModeSelect")?.value || "single:1";
  const [screenModePart, passesPart] = modeRaw.split(":");
  const screen_mode = screenModePart === "multi_pass" ? "multi_pass" : "single";
  const num_passes = Math.max(1, parseInt(passesPart || "1", 10) || 1);

  const cohortRaw = document.getElementById("btCohortSelect")?.value || "sample:1.0";
  const [poolPart, cfPart] = cohortRaw.split(":");
  const full_universe = overrideFullUniverse !== null ? Boolean(overrideFullUniverse) : poolPart === "full";
  const cohort_fraction = Math.max(0.1, Math.min(1.0, parseFloat(cfPart || "1.0") || 1.0));

  const ranking_mode = document.getElementById("btRankingModeSelect")?.value || "q50";
  const rfPctRaw = parseFloat(document.getElementById("btRiskFreeRateInput")?.value ?? "4.0");
  const risk_free_rate = Number.isFinite(rfPctRaw) ? Math.max(0, Math.min(25, rfPctRaw)) / 100.0 : 0.04;
  const compare_single_vs_multipass = Boolean(document.getElementById("btCompareModesCheck")?.checked);

  let long_k = parseInt(document.getElementById("btLongCountSelect")?.value ?? "5", 10);
  let short_k = parseInt(document.getElementById("btShortCountSelect")?.value ?? "0", 10);
  if (!Number.isFinite(long_k) || long_k < 0) long_k = 5;
  if (!Number.isFinite(short_k) || short_k < 0) short_k = 0;
  if (long_k === 0 && short_k === 0) long_k = 5;

  const borrowPctRaw = parseFloat(document.getElementById("btShortBorrowInput")?.value ?? "0.5");
  const short_borrow_rate = Number.isFinite(borrowPctRaw) ? Math.max(0, Math.min(50, borrowPctRaw)) / 100.0 : 0.005;
  const compare_long_short = Boolean(document.getElementById("btCompareLongShortCheck")?.checked);

  return {
    trading_days: 63,
    queries_per_date: 256,
    full_universe,
    top_k: long_k > 0 ? long_k : short_k,
    screen_mode,
    num_passes,
    cohort_fraction,
    ranking_mode,
    risk_free_rate,
    compare_single_vs_multipass,
    long_k,
    short_k,
    short_borrow_rate,
    compare_long_short,
  };
}

function fmtCapmAlphaCell(alphaPeriod, alphaAnn = null) {
  if (alphaPeriod === null || alphaPeriod === undefined || !Number.isFinite(Number(alphaPeriod))) {
    return '<span class="text-muted">--</span>';
  }
  const badge = fmtSimplePctBadge(alphaPeriod);
  if (alphaAnn === null || alphaAnn === undefined || !Number.isFinite(Number(alphaAnn))) {
    return badge;
  }
  const annPct = Number(alphaAnn) * 100;
  const sign = annPct >= 0 ? "+" : "";
  return `<div>${badge}<div class="alpha-ann-sub font-mono">Ann: ${sign}${annPct.toFixed(1)}%/yr</div></div>`;
}

function formatTestModeBadge(evalObj) {
  if (!evalObj) {
    return '<span class="text-muted" style="font-size:10.5px;">Untested</span>';
  }
  const src = evalObj.eval_source || evalObj.metrics?.eval_source || "";
  const mode = evalObj.screen_mode || evalObj.metrics?.screen_mode || "single";
  const passes = Number(evalObj.num_passes ?? evalObj.metrics?.num_passes ?? 1);
  if (src === "checkpoint_npz" || mode === "npz_test_split") {
    return '<span class="badge-testmode-npz" title="Zero-GPU curve &amp; CAPM metrics synthesized from checkpoint test_predictions.npz">.npz Split</span>';
  }
  const lk = Number(evalObj.long_k ?? evalObj.metrics?.long_k ?? 5);
  const sk = Number(evalObj.short_k ?? evalObj.metrics?.short_k ?? 0);
  const bookHtml =
    sk > 0
      ? lk > 0
        ? ` <span class="badge-book-ls" title="Long/Short Book (${lk} Longs / ${sk} Shorts)">${lk}L/${sk}S</span>`
        : ` <span class="badge-book-short" title="Short-Only Book (0 Longs / ${sk} Shorts)">0L/${sk}S</span>`
      : lk === 10
      ? ` <span class="badge-testmode-npz" title="Top-10 Long Only">10L</span>`
      : "";
  if (mode === "multi_pass" || passes > 1) {
    return `<span class="badge-testmode-multi" title="Multi-Pass Randomized Sub-Cohort Consensus (${passes} passes)">${passes}x Multi-Pass</span>${bookHtml}`;
  }
  return `<span class="badge-testmode-single" title="Single-Screen (1-Pass) Rolling Backtest">1-Pass</span>${bookHtml}`;
}

let loadModelsRequestSeq = 0;

export async function loadModels() {
  const seq = ++loadModelsRequestSeq;
  try {
    const res = await apiFetch("/api/models");
    if (seq !== loadModelsRequestSeq) return;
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
      ? `<div class="text-muted" style="font-size:10.5px;">Excess: ${(Number(exc2) >= 0 ? "+" : "") + (Number(exc2) * 100).toFixed(1)}%</div>`
      : "";
  return `<div class="col-nowrap">${parts.join(" • ")}${excSub}</div>`;
}

export function inferModelMilestones(m, sum = null) {
  const sanitize = (arr) =>
    Array.isArray(arr)
      ? arr
          .filter((v) => v !== null && v !== undefined && typeof v !== "boolean" && String(v).trim() !== "")
          .map(Number)
          .filter((n) => Number.isFinite(n))
      : [];
  const mMs = sanitize(m?.milestones);
  if (mMs.length) return mMs;
  const arch = sum?.architecture || {};
  const hp = sum?.training_hyperparameters || {};
  const archMs = sanitize(arch.milestones);
  if (archMs.length) return archMs;
  const hpMs = sanitize(hp.milestones);
  if (hpMs.length) return hpMs;
  const ph = sum?.test_evaluation?.per_horizon || m?.per_horizon || {};
  const phKeys = Object.keys(ph);
  if (phKeys.includes("3d")) return [1, 2, 3, 5];
  if (phKeys.includes("20d")) return [1, 2, 5, 20];
  const rid = String(m?.run_id || sum?.run_id || "").toLowerCase();
  if (rid.includes("m1235")) return [1, 2, 3, 5];
  return [1, 2, 5, 20];
}

function syncLeaderboardSelectionCheckboxes() {
  document.querySelectorAll(".chk-select-model").forEach((cb) => {
    cb.checked = AppState.selectedLeaderboardRunIds.has(cb.dataset.runId);
  });
  const selectAllCb = document.getElementById("chkSelectAllModels");
  if (selectAllCb) {
    const models = AppState.availableModels || [];
    const selectedCount = models.filter((m) => AppState.selectedLeaderboardRunIds.has(m.run_id)).length;
    selectAllCb.checked = models.length > 0 && selectedCount === models.length;
    selectAllCb.indeterminate = selectedCount > 0 && selectedCount < models.length;
  }
}

export function toggleModelSelection(runId, isChecked) {
  if (isChecked) {
    AppState.selectedLeaderboardRunIds.add(runId);
  } else {
    AppState.selectedLeaderboardRunIds.delete(runId);
    for (const selId of Array.from(AppState.selectedLeaderboardRunIds)) {
      const constituents = expandConstituentCheckpointIds([selId]);
      if (constituents.includes(runId)) {
        AppState.selectedLeaderboardRunIds.delete(selId);
        for (const cid of constituents) {
          if (cid !== runId) {
            AppState.selectedLeaderboardRunIds.add(cid);
          }
        }
      }
    }
  }
  syncLeaderboardSelectionCheckboxes();
  updateEnsembleBuilderUI();
}

export function selectAllModels(isChecked) {
  const models = AppState.availableModels || [];
  if (isChecked) {
    models.forEach((m) => AppState.selectedLeaderboardRunIds.add(m.run_id));
  } else {
    AppState.selectedLeaderboardRunIds.clear();
  }
  syncLeaderboardSelectionCheckboxes();
  updateEnsembleBuilderUI();
}

export function setLeaderboardMetric(metric) {
  AppState.activeLeaderboardMetric = metric;
  document.querySelectorAll("#toggleLeaderboardMetric button").forEach((b) => {
    b.classList.toggle("active", b.dataset.metric === metric);
  });
  renderModelRunsView();
}

export function openEnsembleBuilder() {
  const panel = document.getElementById("ensembleBuilderPanel");
  if (panel) {
    panel.classList.remove("hidden");
    updateEnsembleBuilderUI();
  }
}

export function closeEnsembleBuilder() {
  const panel = document.getElementById("ensembleBuilderPanel");
  panel?.classList.add("hidden");
}

function expandConstituentCheckpointIds(rawIds) {
  const models = AppState.availableModels || [];
  const byId = new Map(models.map((m) => [m.run_id, m]));
  const expanded = [];
  const visit = (rid, seen) => {
    if (!rid || seen.has(rid)) return;
    const m = byId.get(rid);
    if (m && (m.kind === "ensemble" || m.model_type === "ensemble") && Array.isArray(m.members) && m.members.length) {
      const nextSeen = new Set(seen);
      nextSeen.add(rid);
      m.members.forEach((mem) => {
        const subId = typeof mem === "string" ? mem : mem?.run_id;
        if (subId) visit(subId, nextSeen);
      });
    } else if (!expanded.includes(rid)) {
      expanded.push(rid);
    }
  };
  rawIds.forEach((rid) => visit(rid, new Set()));
  return expanded;
}

export function updateEnsembleBuilderUI() {
  const rawSelectedIds = Array.from(AppState.selectedLeaderboardRunIds);
  const selectedIds = expandConstituentCheckpointIds(rawSelectedIds);
  const countEl = document.getElementById("ensembleMembersCount");
  if (countEl) countEl.textContent = `${selectedIds.length} model${selectedIds.length === 1 ? "" : "s"} selected`;

  const pillsContainer = document.getElementById("ensembleMembersPills");
  if (pillsContainer) {
    if (!selectedIds.length) {
      pillsContainer.innerHTML = '<span class="text-muted" style="font-size:12px;">No checkpoints selected. Check 2 or more models in the leaderboard above.</span>';
    } else {
      pillsContainer.innerHTML = selectedIds
        .map((rid) => {
          const m = (AppState.availableModels || []).find((x) => x.run_id === rid);
          return `<span class="badge badge-universe">${renderModelBadge(rid, m)} <button type="button" class="btn-delete-card" data-action="unselect-model" data-run-id="${escapeHtml(rid)}" style="padding:0 3px;">&times;</button></span>`;
        })
        .join("");
    }
  }

  // Check compatibility notices
  const noticeBox = document.getElementById("ensembleCompatibilityNotice");
  if (noticeBox) {
    const selectedModels = selectedIds.map((rid) => (AppState.availableModels || []).find((x) => x.run_id === rid)).filter(Boolean);
    const notices = [];
    const has1h = selectedModels.some((m) => m.resolution === "1h" || m.resolution === "dual_1d_1h" || (m.run_id || "").includes("1h") || (m.run_id || "").includes("dual"));
    const has1d = selectedModels.some((m) => m.resolution === "1d" || (!m.resolution && !(m.run_id || "").includes("1h")));
    if (has1h && has1d) {
      notices.push("⚡ <strong>Mixed-Resolution Blend (1D + 1H):</strong> Live hourly model anchored at live price will be blended with daily model realigned by prior close ratio.");
    }
    const hasM1235 = selectedModels.some((m) => (m.milestones && m.milestones.includes(3)) || (m.run_id || "").includes("m1235"));
    const hasM12520 = selectedModels.some((m) => (m.milestones && m.milestones.includes(20)) || (m.run_id || "").includes("m12520") || (m.run_id || "").includes("headsync"));
    if (hasM1235 && hasM12520) {
      notices.push("🔀 <strong>Superset Horizon Blending ([1,2,3,5] + [1,2,5,20]):</strong> Tail milestones (20d) anchor forward return increments onto shared intermediate milestones to guarantee non-crossing cones.");
    }
    if (notices.length) {
      noticeBox.innerHTML = notices.join("<br/>");
      noticeBox.classList.remove("hidden");
    } else {
      noticeBox.classList.add("hidden");
    }
  }

  // Update manual sliders if manual mode
  const mode = document.getElementById("ensembleOptMode")?.value || "composite_ic_calib";
  const slidersWrap = document.getElementById("ensembleManualSlidersWrap");
  if (slidersWrap) {
    if (mode === "manual" && selectedIds.length > 0) {
      slidersWrap.classList.remove("hidden");
      const defaultWeight = Math.round(100 / selectedIds.length);
      slidersWrap.innerHTML = `
        <div style="font-size:12px; font-weight:700; margin-bottom: 6px; color:#94a3b8;">Manual Member Allocations (Normalized to 100%):</div>
        <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px;">
          ${selectedIds
            .map(
              (rid) => `
            <div style="background: rgba(255,255,255,0.03); padding: 8px 12px; border-radius: 6px; border: 1px solid var(--border);">
              <div style="display:flex; justify-content:space-between; margin-bottom:4px; font-size:11px;">
                <span>${escapeHtml(rid.slice(0, 18))}</span>
                <span id="sliderVal_${escapeHtml(rid)}" class="font-mono text-accent">${defaultWeight}%</span>
              </div>
              <input type="range" class="manual-weight-slider full-width" data-run-id="${escapeHtml(rid)}" min="0" max="100" value="${defaultWeight}" />
            </div>
          `
            )
            .join("")}
        </div>
      `;
      slidersWrap.querySelectorAll(".manual-weight-slider").forEach((slider) => {
        slider.oninput = (e) => {
          const valEl = document.getElementById(`sliderVal_${e.target.dataset.runId}`);
          if (valEl) valEl.textContent = `${e.target.value}%`;
        };
      });
    } else {
      slidersWrap.classList.add("hidden");
    }
  }
}

export async function optimizeAndPreviewEnsemble() {
  const selectedIds = expandConstituentCheckpointIds(Array.from(AppState.selectedLeaderboardRunIds));
  if (selectedIds.length < 2) {
    showToast("Please select at least 2 member models to optimize an ensemble blend.", true);
    return;
  }
  const optMode = document.getElementById("ensembleOptMode")?.value || "composite_ic_calib";
  const fullUniverse = Boolean(document.getElementById("ensembleFullUniverse")?.checked);
  const btn = document.getElementById("btnPreviewEnsemble");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Optimizing Blend (63d)...";
  }

  let manualWeights = null;
  if (optMode === "manual") {
    const sliderByRunId = new Map();
    document.querySelectorAll(".manual-weight-slider").forEach((el) => {
      if (el.dataset?.runId !== undefined) {
        sliderByRunId.set(el.dataset.runId, el);
      }
    });
    manualWeights = selectedIds.map((rid) => {
      const slider = sliderByRunId.get(rid);
      return slider ? Number(slider.value) : 1.0;
    });
  }

  try {
    const btCfg = getBacktestSettingsPayload(fullUniverse);
    const payload = {
      member_run_ids: selectedIds,
      optimizer_mode: optMode,
      manual_weights: manualWeights,
      ...btCfg,
      full_universe: fullUniverse,
      async_job: true,
    };

    const startPromise = apiFetch("/api/ensembles/preview", {
      method: "POST",
      body: JSON.stringify(payload),
    });

    const res = await runTrackedJob(startPromise, { suppressErrorToast: true });
    const result = res?.result || res;
    if (result && (result.equity_curves || result.ensemble_metrics || result.weights)) {
      AppState.ensemblePreviewResult = result;
      renderEnsemblePreviewResults(result);
    }
  } catch (err) {
    if (err?.code !== "JOB_SUPERSEDED" && err?.code !== "JOB_CANCELLED") {
      showToast("Ensemble optimization failed: " + err.message, true);
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "⚡ Optimize & Backtest on Last 3 Months (63d)";
    }
  }
}

export function renderEnsemblePreviewResults(res) {
  const resultsWrap = document.getElementById("ensembleResultsWrap");
  if (!resultsWrap || !res) return;
  resultsWrap.classList.remove("hidden");

  const tbody = document.getElementById("ensembleComparisonTbody");
  if (!tbody) return;

  const ensMetrics = res.ensemble_metrics || res.ensemble_metrics_top5 || res.metrics || {};
  const eqMetrics = res.equal_metrics || res.equal_metrics_top5 || {};
  const oosMetrics = res.oos_metrics || {};
  const constituents = res.constituents || [];
  const weightsMap = res.weights_map || (!Array.isArray(res.weights) && typeof res.weights === "object" ? res.weights : null) || {};
  if (Array.isArray(res.weights) && Array.isArray(res.member_run_ids)) {
    res.member_run_ids.forEach((rid, idx) => {
      if (res.weights[idx] !== undefined) weightsMap[rid] = res.weights[idx];
    });
  }

  const weightsSummaryStr = Object.keys(weightsMap).length
    ? Object.entries(weightsMap)
        .map(([k, v]) => `${k.slice(0, 12)}: ${(Number(v) * 100).toFixed(0)}%`)
        .join(", ")
    : "--";

  const rows = [
    {
      name: "⚡ Auto-Optimized Blend",
      mode: res.optimizer_mode || "composite_ic_calib",
      ic: ensMetrics.ic ?? ensMetrics.ic_median,
      ret: ensMetrics.top_k_return ?? ensMetrics.actual_return,
      alpha: ensMetrics.alpha ?? null,
      alphaAnn: ensMetrics.alpha_annualized,
      beta: ensMetrics.beta,
      sharpe: ensMetrics.sharpe,
      mdd: ensMetrics.max_drawdown,
      weights: weightsSummaryStr,
      isPrimary: true,
    },
    {
      name: "Equal-Weight Benchmark (1/N)",
      mode: "equal",
      ic: eqMetrics.ic ?? eqMetrics.ic_median,
      ret: eqMetrics.top_k_return ?? eqMetrics.actual_return,
      alpha: eqMetrics.alpha ?? null,
      alphaAnn: eqMetrics.alpha_annualized,
      beta: eqMetrics.beta,
      sharpe: eqMetrics.sharpe,
      mdd: eqMetrics.max_drawdown,
      weights: "Equal (1 / N)",
      isPrimary: false,
    },
  ];

  if (res.mode_comparison && res.mode_comparison.single_screen && res.mode_comparison.multi_pass) {
    const ss = res.mode_comparison.single_screen;
    const mp = res.mode_comparison.multi_pass;
    rows.push(
      {
        name: `↳ ${ss.label || "Single Screen (1-Pass)"}`,
        mode: `1-pass (${ss.ranking_mode || "q50"})`,
        ic: null,
        ret: ss.actual_return,
        alpha: ss.alpha,
        alphaAnn: ss.alpha_annualized,
        beta: ss.beta,
        sharpe: ss.sharpe,
        mdd: ss.max_drawdown,
        weights: "1-Pass Overlay",
        isPrimary: false,
      },
      {
        name: `↳ ${mp.label || "Multi-Pass Consensus"}`,
        mode: `${mp.num_passes || 6}x pass (${Math.round((mp.cohort_fraction || 0.5) * 100)}%)`,
        ic: null,
        ret: mp.actual_return,
        alpha: mp.alpha,
        alphaAnn: mp.alpha_annualized,
        beta: mp.beta,
        sharpe: mp.sharpe,
        mdd: mp.max_drawdown,
        weights: `ΔSharpe: ${res.mode_comparison.delta_sharpe >= 0 ? "+" : ""}${Number(res.mode_comparison.delta_sharpe || 0).toFixed(2)}`,
        isPrimary: false,
      }
    );
  }

  const oosIc = oosMetrics.ic ?? oosMetrics.ic_median;
  if (oosMetrics && oosIc !== undefined) {
    rows.push({
      name: "Purged OOS Walk-Forward",
      mode: "oos_walk_forward",
      ic: oosIc,
      ret: oosMetrics.top_k_return ?? oosMetrics.actual_return,
      alpha: oosMetrics.alpha ?? null,
      alphaAnn: oosMetrics.alpha_annualized,
      beta: oosMetrics.beta,
      sharpe: oosMetrics.sharpe,
      mdd: oosMetrics.max_drawdown,
      weights: "Purged Rolling",
      isPrimary: false,
    });
  }

  // Add individual constituents (supports both array of dicts and object map)
  const constEntries = Array.isArray(constituents)
    ? constituents.map((c) => [c.run_id || "member", c])
    : Object.entries(constituents);
  for (const [cId, cData] of constEntries) {
    const cMet = cData.metrics || cData;
    const cWeight = cData.weight ?? weightsMap[cId];
    rows.push({
      name: `Constituent: ${cId}`,
      mode: cData.resolution || "single",
      ic: cMet.ic ?? cMet.ic_median ?? cMet.ic_common_horizons,
      ret: cMet.top_k_return ?? cMet.actual_return,
      alpha: cMet.alpha ?? null,
      alphaAnn: cMet.alpha_annualized,
      beta: cMet.beta,
      sharpe: cMet.sharpe ?? cMet.sharpe_primary,
      mdd: cMet.max_drawdown,
      weights: cWeight !== undefined ? `${(Number(cWeight) * 100).toFixed(1)}%` : "--",
      isPrimary: false,
    });
  }

  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr class="${r.isPrimary ? "selected-run-row" : ""}">
        <td class="col-nowrap"><strong>${escapeHtml(r.name)}</strong></td>
        <td class="col-nowrap font-mono text-muted" style="font-size:11px;">${escapeHtml(r.mode)}</td>
        <td class="col-nowrap font-mono">${r.ic !== undefined && r.ic !== null ? `${Number(r.ic) >= 0 ? "+" : ""}${Number(r.ic).toFixed(3)}` : "--"}</td>
        <td class="col-nowrap font-mono">${fmtSimplePctBadge(r.ret)}</td>
        <td class="col-nowrap font-mono">${fmtCapmAlphaCell(r.alpha, r.alphaAnn)}</td>
        <td class="col-nowrap font-mono">${r.beta !== undefined && r.beta !== null ? Number(r.beta).toFixed(2) : "--"}</td>
        <td class="col-nowrap font-mono">${r.sharpe !== undefined && r.sharpe !== null ? Number(r.sharpe).toFixed(2) : "--"}</td>
        <td class="col-nowrap font-mono text-bear">${r.mdd !== undefined && r.mdd !== null ? `${(-Math.abs(Number(r.mdd)) * 100).toFixed(1)}%` : "--"}</td>
        <td class="col-nowrap font-mono text-muted" style="font-size:11px;">${escapeHtml(r.weights)}</td>
      </tr>
    `
    )
    .join("");

  // Render equity curves
  const canvas = document.getElementById("ensembleEquityCanvas");
  if (canvas && window.StockAppCharts?.renderEquityCurveChart) {
    window.StockAppCharts.renderEquityCurveChart(canvas, res.equity_curves || res);
  }

  // Render Ensemble Ticker Accuracy & Constituent Sector Attribution summary
  const tdWrap = document.getElementById("ensembleTickerDiagnosticsWrap");
  if (tdWrap) {
    tdWrap.innerHTML = renderEnsembleTickerDiagnosticsHtml(res);
  }
}

let isSavingEnsemble = false;

export async function saveEnsembleToCatalog() {
  if (isSavingEnsemble) return;
  if (!AppState.ensemblePreviewResult) {
    showToast("Please optimize and preview the ensemble blend first.", true);
    return;
  }
  const res = AppState.ensemblePreviewResult;
  const nameInput = document.getElementById("ensembleNameInput");
  const notesInput = document.getElementById("ensembleNotesInput");
  const setActiveCheck = document.getElementById("ensembleSetActiveCheck");
  const saveBtn = document.getElementById("btnSaveEnsemble");

  const name = nameInput?.value?.trim() || `Ensemble (${(res.member_run_ids || []).length} members)`;
  const notes = notesInput?.value?.trim() || "";
  const activate = Boolean(setActiveCheck?.checked);

  isSavingEnsemble = true;
  if (saveBtn) saveBtn.disabled = true;
  try {
    const payload = {
      name,
      member_run_ids: res.member_run_ids || Array.from(AppState.selectedLeaderboardRunIds),
      weights: res.weights || {},
      optimizer_mode: res.optimizer_mode || "composite_ic_calib",
      notes,
      evaluation_result: res,
      activate,
    };
    await apiFetch("/api/ensembles", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    showToast(`✓ Saved ensemble "${name}" to catalog!`);
    await loadModels();
    await loadOverview();
    closeEnsembleBuilder();
  } catch (err) {
    showToast(`Failed saving ensemble: ${err.message}`, true);
  } finally {
    isSavingEnsemble = false;
    if (saveBtn) saveBtn.disabled = false;
  }
}

export async function deleteEnsemble(configId) {
  if (!configId) return;
  if (!confirm(`Are you sure you want to delete ensemble "${configId}"?`)) return;
  try {
    await apiFetch(`/api/ensembles/${encodeURIComponent(configId)}`, { method: "DELETE" });
    if (AppState.selectedLeaderboardRunId === configId) {
      AppState.selectedLeaderboardRunId = null;
      AppState.selectedModelDetail = null;
    }
    if (AppState.selectedLeaderboardRunIds?.has(configId)) {
      AppState.selectedLeaderboardRunIds.delete(configId);
      syncLeaderboardSelectionCheckboxes();
      updateEnsembleBuilderUI();
    }
    showToast(`Deleted ensemble ${configId}`);
    await loadModels();
    await loadOverview();
  } catch (err) {
    showToast(`Failed deleting ensemble: ${err.message}`, true);
  }
}

let isRetestingModels = false;

export async function retestModels(runIds = null) {
  if (isRetestingModels) return;
  let validRunIds = null;
  if (Array.isArray(runIds)) {
    validRunIds = runIds
      .map((id) => (typeof id === "string" ? id.trim() : String(id ?? "").trim()))
      .filter(Boolean);
    if (!validRunIds.length) {
      showToast("Please select at least one model to re-test.", true);
      return;
    }
  }

  const retestBtns = [
    document.getElementById("btnRetestAllModels"),
    document.getElementById("btnRetestSelectedModels"),
    document.getElementById("btnBacktestSelectedSingle"),
  ].filter(Boolean);

  isRetestingModels = true;
  retestBtns.forEach((b) => { b.disabled = true; });
  try {
    const btCfg = getBacktestSettingsPayload();
    const modeDesc = btCfg.screen_mode === "multi_pass" ? `${btCfg.num_passes}x multi-pass` : "1-pass";
    let startPromise;
    if (validRunIds !== null) {
      showToast(`Running 3M backtest (${modeDesc}) for ${validRunIds.length} model(s)...`);
      startPromise = apiFetch("/api/backtest/run", {
        method: "POST",
        body: JSON.stringify({
          run_ids: validRunIds,
          ...btCfg,
          force_recompute: false,
          async_job: true,
        }),
      });
    } else {
      showToast(`Running 3M re-test (${modeDesc}) for all saved models & ensembles...`);
      startPromise = apiFetch("/api/backtest/retest-all", {
        method: "POST",
        body: JSON.stringify({
          ...btCfg,
          force_recompute: true,
          async_job: true,
        }),
      });
    }

    await runTrackedJob(startPromise, { suppressErrorToast: true });
    showToast("✓ Backtest complete! Stored performance graph & CAPM metrics updated.");
    const targetInspect = validRunIds && validRunIds.length === 1 ? validRunIds[0] : AppState.selectedLeaderboardRunId;
    await loadModels();
    await loadOverview();
    if (targetInspect) {
      await inspectModelRun(targetInspect, true, true);
    }
  } catch (err) {
    if (err?.code !== "JOB_SUPERSEDED" && err?.code !== "JOB_CANCELLED") {
      showToast(`Backtest failed: ${err.message}`, true);
    }
  } finally {
    isRetestingModels = false;
    retestBtns.forEach((b) => { b.disabled = false; });
  }
}

export function renderModelRunsView() {
  const tbody = document.getElementById("modelRunsLeaderboardTbody");
  if (!tbody) return;
  const models = AppState.availableModels || [];
  const isRolling3m = AppState.activeLeaderboardMetric !== "checkpoint";

  // Update table thead
  const theadRow = document.getElementById("modelRunsLeaderboardTheadRow");
  if (theadRow) {
    if (isRolling3m) {
      theadRow.innerHTML = `
        <th style="width: 32px;"><input type="checkbox" id="chkSelectAllModels" title="Select / Deselect All for Ensemble" /></th>
        <th>Status</th>
        <th>Run ID / Tag</th>
        <th>Kind &amp; Test Mode</th>
        <th>Milestones</th>
        <th>3M IC</th>
        <th>Top-5 Return</th>
        <th>CAPM Alpha (α) <button type="button" class="info-tip-badge" data-tooltip-key="capm_alpha" title="CAPM Alpha Guide">ⓘ</button></th>
        <th>Beta (β) <button type="button" class="info-tip-badge" data-tooltip-key="market_beta" title="Market Beta Guide">ⓘ</button></th>
        <th>Sharpe <button type="button" class="info-tip-badge" data-tooltip-key="sharpe_tbill" title="T-Bill Sharpe Guide">ⓘ</button></th>
        <th>Max DD</th>
        <th>Validation</th>
        <th>ΔIC Lift</th>
        <th>Action</th>
      `;
    } else {
      theadRow.innerHTML = `
        <th style="width: 32px;"><input type="checkbox" id="chkSelectAllModels" title="Select / Deselect All for Ensemble" /></th>
        <th>Status</th>
        <th>Run ID / Tag</th>
        <th>Architecture</th>
        <th>Layers (Enc / Mkt)</th>
        <th>Milestones &amp; Heads</th>
        <th>Best Epoch</th>
        <th>Test Score</th>
        <th>Test MAE</th>
        <th>Directional Hit Rate</th>
        <th>Test IC</th>
        <th>80% Coverage</th>
        <th>Calib MAE</th>
        <th>Top-5 Backtest (Act / Excess)</th>
        <th>Duration</th>
        <th>Action</th>
      `;
    }

    const selectAllCb = document.getElementById("chkSelectAllModels");
    if (selectAllCb) {
      const selectedCount = models.filter((m) => AppState.selectedLeaderboardRunIds.has(m.run_id)).length;
      selectAllCb.checked = models.length > 0 && selectedCount === models.length;
      selectAllCb.indeterminate = selectedCount > 0 && selectedCount < models.length;
      selectAllCb.onclick = (e) => selectAllModels(e.target.checked);
    }
  }

  if (!models.length) {
    AppState.selectedLeaderboardRunId = null;
    AppState.selectedModelDetail = null;
    tbody.innerHTML =
      '<tr><td colspan="16" style="text-align:center;padding:24px;" class="text-muted">No model runs found in ML_stock/checkpoints.</td></tr>';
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

  const hasSelected = models.some((m) => m.run_id === AppState.selectedLeaderboardRunId);
  if (!hasSelected) {
    const hasActive = models.some((m) => m.run_id === AppState.activeModelRunId);
    AppState.selectedLeaderboardRunId = hasActive ? AppState.activeModelRunId : models[0].run_id;
  }

  tbody.innerHTML = models
    .map((m) => {
      const isSelected = m.run_id === AppState.selectedLeaderboardRunId;
      const isActive = m.run_id === AppState.activeModelRunId;
      const isChecked = AppState.selectedLeaderboardRunIds.has(m.run_id);
      const safeRunId = escapeHtml(m.run_id);
      const safeTag = escapeHtml(m.run_tag || m.run_id);
      const isEnsemble = m.kind === "ensemble" || safeRunId.startsWith("ens_");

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

      const msList = inferModelMilestones(m);
      const safeMsStr = escapeHtml(msList.join(",") + "d");
      const msBadge = msList.includes(3)
        ? `<span class="badge badge-model-m1235 font-mono" title="Short-term 1, 2, 3, 5-day milestones">${safeMsStr}</span>`
        : `<span class="badge badge-universe font-mono" title="Milestones: ${safeMsStr}">${safeMsStr}</span>`;

      const champPill = m.champion_role
        ? `<span class="badge badge-champion" title="Designated Best Checkpoint">${escapeHtml(m.champion_role)}</span>`
        : "";

      const checkCell = `
        <td class="col-nowrap" style="text-align:center;">
          <input type="checkbox" class="chk-select-model" data-run-id="${safeRunId}" ${isChecked ? "checked" : ""} />
        </td>
      `;

      const deleteBtnHtml = isEnsemble
        ? `<button type="button" class="btn-delete-card" data-action="delete-ensemble" data-config-id="${safeRunId}" title="Delete Saved Ensemble">✕</button>`
        : "";

      const actionCell = `
        <td class="col-nowrap">
          <div style="display:flex; align-items:center; gap:4px;">
            <button class="btn btn-xs btn-secondary" data-action="backtest-single-model" data-run-id="${safeRunId}" title="Run 63d Backtest &amp; Store Performance Graph">▶</button>
            <button class="btn btn-xs ${isActive ? "btn-secondary" : "btn-primary"}" data-action="activate-model" data-run-id="${safeRunId}">
              ${isActive ? "Active" : "Activate"}
            </button>
            ${deleteBtnHtml}
          </div>
        </td>
      `;

      if (isRolling3m) {
        const hasSqlEval = Boolean(m.rolling_3m_eval || m.rolling_eval || m.backtest_3m);
        const r3m = m.rolling_3m_eval || m.rolling_eval || m.backtest_3m || m.checkpoint_npz_metrics || {};
        const met = r3m.metrics || r3m;
        const ic3m = met.ic ?? met.test_ic ?? m.test_ic;
        const ret3m = met.top_k_return ?? met.actual_return ?? met.portfolio_return;
        const alphaPeriod = met.alpha ?? null;
        const alphaAnn = met.alpha_annualized ?? null;
        const beta3m = met.beta ?? null;
        const sharpe3m = met.sharpe ?? met.annualized_sharpe;
        const maxDd3m = met.max_drawdown ?? met.mdd;
        const isOos = r3m.is_strictly_oos !== false && met.is_strictly_oos !== false;
        const deltaIc = m.delta_ic ?? r3m.delta_ic ?? met.delta_ic ?? met.ic_lift_vs_best_single;

        const deltaIcHtml = deltaIc !== undefined && deltaIc !== null
          ? `<span class="badge ${Number(deltaIc) >= 0 ? "badge-bullish" : "badge-bearish"} font-mono">${Number(deltaIc) >= 0 ? "+" : ""}${Number(deltaIc).toFixed(3)}</span>`
          : '<span class="text-muted">--</span>';

        const valBadge = !hasSqlEval && m.checkpoint_npz_metrics
          ? '<span class="badge badge-universe" title="Synthesized from checkpoint test_predictions.npz split">Test Split (.npz)</span>'
          : isOos
          ? '<span class="badge badge-bullish" title="Purged 63-day out-of-sample window">✓ Strictly OOS</span>'
          : '<span class="badge badge-universe">In-Sample</span>';

        const resLabel = m.resolution === "dual_1d_1h" ? "Dual 1D+1H" : String(m.resolution || "1d").toUpperCase();
        const kindLabel = isEnsemble ? `Ensemble [${resLabel}]` : `Single [${resLabel}]`;
        const modeBadgeHtml = formatTestModeBadge(hasSqlEval ? r3m : m.checkpoint_npz_metrics);

        return `
          <tr class="${isSelected ? "selected-run-row" : ""}" data-action="inspect-model" data-run-id="${safeRunId}">
            ${checkCell}
            <td class="col-nowrap">${statusHtml}</td>
            <td class="col-nowrap">
              <strong>${safeTag}</strong>
              <div style="margin-top:2px;display:flex;gap:4px;flex-wrap:wrap;">
                ${renderModelBadge(m.run_id, m)}
                ${champPill}
              </div>
            </td>
            <td class="col-nowrap font-mono text-muted" style="font-size:12px;">
              <div>${escapeHtml(kindLabel)}</div>
              <div style="margin-top:2px;">${modeBadgeHtml}</div>
            </td>
            <td class="col-nowrap">${msBadge}</td>
            <td class="col-nowrap font-mono">${ic3m !== undefined && ic3m !== null ? `${Number(ic3m) >= 0 ? "+" : ""}${Number(ic3m).toFixed(3)}` : "--"}</td>
            <td class="col-nowrap font-mono">${fmtSimplePctBadge(ret3m)}</td>
            <td class="col-nowrap font-mono">${fmtCapmAlphaCell(alphaPeriod, alphaAnn)}</td>
            <td class="col-nowrap font-mono">${beta3m !== null && beta3m !== undefined ? Number(beta3m).toFixed(2) : "--"}</td>
            <td class="col-nowrap font-mono">${sharpe3m !== undefined && sharpe3m !== null ? Number(sharpe3m).toFixed(2) : "--"}</td>
            <td class="col-nowrap font-mono text-bear">${maxDd3m !== undefined && maxDd3m !== null ? `${(-Math.abs(Number(maxDd3m)) * 100).toFixed(1)}%` : "--"}</td>
            <td class="col-nowrap">${valBadge}</td>
            <td class="col-nowrap">${deltaIcHtml}</td>
            ${actionCell}
          </tr>
        `;
      }

      // Checkpoint static test split mode:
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

      const sLayers = Number(m.short_layers || 1);
      const lLayers = Number(m.long_layers || 1);
      const vLayers = Number(m.vol_layers || 1);
      const is1Head = m.run_id.includes("1head") || (m.run_tag || "").includes("1head");
      const headsBadge = is1Head
        ? '<span class="badge badge-model-1head">1-Head</span>'
        : `<span class="badge badge-model-3head">3-Head (${sLayers}-${lLayers}-${vLayers})</span>`;

      const layersStr = `${m.num_layers || 4}L enc / ${m.market_layers || 4}L mkt`;
      const bestEpStr = m.best_epoch ? `Ep ${m.best_epoch}${m.epochs_ran ? `/${m.epochs_ran}` : ""}` : "--";
      const scoreVal = m.test_score ?? m.val_score;
      const isValFallback =
        (m.test_score === null || m.test_score === undefined) && m.val_score !== null && m.val_score !== undefined;
      const scoreStr =
        scoreVal !== null && scoreVal !== undefined
          ? isBestScore && !isValFallback
            ? `<span class="metric-pill-best">${escapeHtml(scoreVal)} ★</span>`
            : `<span class="metric-pill-val">${escapeHtml(scoreVal)}${isValFallback ? ' <span class="text-muted" style="font-size:10px;">(val)</span>' : ""}</span>`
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
          ${checkCell}
          <td class="col-nowrap">${statusHtml}</td>
          <td class="col-nowrap">
            <strong>${safeTag}</strong>
            <div style="margin-top:2px;display:flex;gap:4px;flex-wrap:wrap;">
              ${renderModelBadge(m.run_id, m)}
              ${champPill}
            </div>
          </td>
          <td class="col-nowrap font-mono text-muted" style="font-size:11.5px;">${safeModelType} • ${escapeHtml(featCount)}f${escapeHtml(ctxSize)}</td>
          <td class="col-nowrap font-mono" style="font-size:12px;">${escapeHtml(layersStr)}</td>
          <td class="col-nowrap">${msBadge} ${headsBadge}</td>
          <td class="col-nowrap font-mono">${escapeHtml(bestEpStr)}</td>
          <td class="col-nowrap font-mono">${scoreStr}</td>
          <td class="col-nowrap font-mono">${maeStr}</td>
          <td class="col-nowrap font-mono">${hitStr}</td>
          <td class="col-nowrap font-mono">${icStr}</td>
          <td class="col-nowrap font-mono">${covStr}</td>
          <td class="col-nowrap font-mono">${calibMaeStr}</td>
          <td class="col-nowrap font-mono">${btPreviewHtml}</td>
          <td class="col-nowrap font-mono text-muted" style="font-size:11.5px;">${durStr}</td>
          ${actionCell}
        </tr>`;
    })
    .join("");

  if (AppState.selectedLeaderboardRunId) {
    inspectModelRun(AppState.selectedLeaderboardRunId, false);
  }
}

let inspectModelRequestSeq = 0;

export async function inspectModelRun(runId, reRenderTable = true, forceFetch = false) {
  if (!runId) return;
  const seq = ++inspectModelRequestSeq;
  AppState.selectedLeaderboardRunId = runId;

  if (reRenderTable) {
    const rows = document.querySelectorAll(".runs-leaderboard-table tbody tr");
    rows.forEach((r) => {
      r.classList.toggle("selected-run-row", r.dataset.runId === runId);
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

  if (!forceFetch && AppState.selectedModelDetail?.run_id === runId) {
    return;
  }

  try {
    const data = await apiFetch(`/api/models/${encodeURIComponent(runId)}`);
    if (seq !== inspectModelRequestSeq) return;
    AppState.selectedModelDetail = data;
    AppState.detailEvalIndex = 0;
    AppState.detailChartHorizon = null;

    if (activeBarPath) activeBarPath.textContent = data.checkpoint_path || "";
    const headerTag = document.getElementById("modelInspectionHeaderTag");
    if (headerTag) {
      const msList = inferModelMilestones(modelObj, data.summary);
      headerTag.textContent = `Inspecting: ${runId} • Milestones: ${msList.join(", ")}d • Checkpoint: ${data.exists ? "Available" : "Missing"}`;
    }

    renderRunSubtabs(data);
    resetTickerDiagnosticsState(runId, { force: forceFetch });
    const tickerTabPane = document.getElementById("subtabTickerAccuracy");
    if (tickerTabPane && !tickerTabPane.classList.contains("hidden")) {
      loadAndRenderModelTickerDiagnostics(runId);
    }
  } catch (err) {
    if (seq !== inspectModelRequestSeq) return;
    console.error("Failed fetching model detail for", runId, err);
    showToast(`Failed loading model details for ${runId}: ${err.message}`, true);
    const prevRunId = AppState.selectedModelDetail?.run_id || null;
    AppState.selectedLeaderboardRunId = prevRunId;
    if (prevRunId) {
      const prevModelObj = (AppState.availableModels || []).find((x) => x.run_id === prevRunId) || null;
      if (activeBarId) activeBarId.textContent = prevRunId;
      if (activeBarBadge) {
        const prevChampHtml = prevModelObj?.champion_role
          ? ` <span class="badge badge-champion">${escapeHtml(prevModelObj.champion_role)}</span>`
          : "";
        activeBarBadge.innerHTML = renderModelBadge(prevRunId, prevModelObj) + prevChampHtml;
      }
      document.querySelectorAll(".runs-leaderboard-table tbody tr").forEach((r) => {
        r.classList.toggle("selected-run-row", r.dataset.runId === prevRunId);
      });
    } else {
      if (activeBarId) activeBarId.textContent = "--";
      if (activeBarBadge) activeBarBadge.innerHTML = "";
      document.querySelectorAll(".runs-leaderboard-table tbody tr").forEach((r) => {
        r.classList.remove("selected-run-row");
      });
    }
  }
}

export function findBestReturnHorizon(
  activeHKeys,
  { btHorizons = {}, perHorizon = {}, rootCurves = null, topKKey = "top5" } = {}
) {
  let bestH = null;
  let bestAct = -Infinity;
  for (const hKey of activeHKeys || []) {
    const cTr = rootCurves?.per_horizon?.[hKey]?.[topKKey] || {};
    const b = { ...(btHorizons?.[hKey] || {}), ...cTr };
    const p = perHorizon?.[hKey] || {};
    const actRet = b.actual_return ?? p.actual_return ?? p.backtest_actual_return;
    if (actRet !== null && actRet !== undefined && actRet !== "") {
      const numAct = Number(actRet);
      if (Number.isFinite(numAct) && numAct > bestAct) {
        bestAct = numAct;
        bestH = hKey;
      }
    }
  }
  return bestH;
}

function parseHorizonStep(hKey) {
  const m = String(hKey || "").trim().toLowerCase().match(/^(\d+(?:\.\d+)?)\s*([hdw])?$/);
  if (!m) {
    const num = parseInt(hKey, 10);
    return isNaN(num) ? 999999 : num * 24;
  }
  const val = parseFloat(m[1]);
  const unit = m[2] || "d";
  if (unit === "h") return val;
  if (unit === "w") return val * 24 * 7;
  return val * 24;
}

function getDetailEvaluationsList(data) {
  if (!data) return [];
  if (Array.isArray(data.evaluations_history) && data.evaluations_history.length) {
    return data.evaluations_history;
  }
  if (data.active_evaluation) return [data.active_evaluation];
  if (data.rolling_3m_eval) return [data.rolling_3m_eval];
  if (data.checkpoint_npz_eval) return [data.checkpoint_npz_eval];
  return [];
}

function resolveActiveEvaluationState(data) {
  const evalList = getDetailEvaluationsList(data);
  const idx = Math.max(0, Math.min(AppState.detailEvalIndex || 0, Math.max(0, evalList.length - 1)));
  const activeEval = evalList[idx] || null;
  const rawCurves = activeEval?.equity_curves || data?.equity_curves || null;
  const rootCurves =
    rawCurves && rawCurves.primary && !rawCurves.portfolio_nav && !rawCurves.ensemble_nav
      ? { ...rawCurves.primary, per_horizon: rawCurves.per_horizon }
      : rawCurves;
  const perHCurves = rootCurves?.per_horizon || rawCurves?.per_horizon || null;
  const curveHorizons = perHCurves ? Object.keys(perHCurves).sort((a, b) => parseHorizonStep(a) - parseHorizonStep(b)) : [];
  const defaultH =
    activeEval?.metrics?.primary_horizon ||
    rootCurves?.horizon ||
    (curveHorizons.includes("2d") ? "2d" : curveHorizons[0]) ||
    "2d";
  const selectedH =
    AppState.detailChartHorizon && (!curveHorizons.length || curveHorizons.includes(AppState.detailChartHorizon))
      ? AppState.detailChartHorizon
      : defaultH;
  const topKKey = AppState.detailChartTopK === "top10" ? "top10" : "top5";
  const trancheStats =
    (perHCurves && perHCurves[selectedH] && perHCurves[selectedH][topKKey]) ||
    (activeEval?.metrics?.backtest?.[topKKey]?.[selectedH]) ||
    (activeEval?.metrics?.per_horizon?.[selectedH]) ||
    activeEval?.metrics ||
    {};

  return {
    evalList,
    evalIndex: idx,
    activeEval,
    rawCurves,
    rootCurves,
    curveHorizons,
    selectedH,
    topKKey,
    trancheStats,
  };
}

export function renderDetailEquityCanvases(data = AppState.selectedModelDetail) {
  if (!data || !window.StockAppCharts?.renderEquityCurveChart) return;
  const { activeEval, rawCurves, selectedH, topKKey } = resolveActiveEvaluationState(data);
  const canvases = document.querySelectorAll("#modelDetailPanel .model-detail-equity-canvas");
  canvases.forEach((canvas) => {
    const pane = canvas.closest(".tab-pane");
    if (pane && pane.classList.contains("hidden")) return;
    const isEns = data.kind === "ensemble" || String(data.run_id || "").startsWith("ens_");
    const srcTag = activeEval?.eval_source === "checkpoint_npz" ? "Test Split .npz" : `${data.run_id}`;
    window.StockAppCharts.renderEquityCurveChart(canvas, rawCurves, {
      horizon: selectedH,
      topK: topKKey,
      showDrawdown: AppState.detailChartShowDrawdown !== false,
      primaryLabel: isEns ? undefined : `${srcTag} (${selectedH} ${topKKey === "top10" ? "Top-10" : "Top-5"})`,
      ensembleLabel: isEns ? `${data.run_tag || data.run_id}` : undefined,
      emptyMessage: "No stored performance curve for this model yet. Click '▶ Test This Model' above to generate & save.",
    });
  });
}

export function refreshDetailBacktestPanes() {
  const data = AppState.selectedModelDetail;
  if (!data) return;
  const sum = data.summary || {};
  const metrics = sum.test_evaluation || sum.test_metrics || data.metrics || {};
  const btSummarySection = document.getElementById("runBacktestSummarySection");
  if (btSummarySection) btSummarySection.innerHTML = buildBacktestSectionHtml(data, sum, metrics, "summary");
  const btFullPane = document.getElementById("runBacktestFullPane");
  if (btFullPane) btFullPane.innerHTML = buildBacktestSectionHtml(data, sum, metrics, "full");
  renderDetailEquityCanvases(data);
}

export function handleModelDetailAction(e) {
  const sel = e.target.closest('[data-action="select-detail-eval"]');
  if (sel && e.type === "change") {
    AppState.detailEvalIndex = parseInt(sel.value, 10) || 0;
    refreshDetailBacktestPanes();
    return;
  }
  if (e.type !== "click") return;

  const hBtn = e.target.closest('[data-action="set-detail-horizon"]');
  if (hBtn) {
    AppState.detailChartHorizon = hBtn.dataset.horizon;
    refreshDetailBacktestPanes();
    return;
  }
  const kBtn = e.target.closest('[data-action="set-detail-topk"]');
  if (kBtn) {
    AppState.detailChartTopK = kBtn.dataset.topk === "top10" ? "top10" : "top5";
    refreshDetailBacktestPanes();
    return;
  }
  const ddBtn = e.target.closest('[data-action="toggle-detail-drawdown"]');
  if (ddBtn) {
    AppState.detailChartShowDrawdown = !AppState.detailChartShowDrawdown;
    refreshDetailBacktestPanes();
    return;
  }
  const runBtBtn = e.target.closest('[data-action="run-detail-backtest"]');
  if (runBtBtn) {
    const rid = runBtBtn.dataset.runId || AppState.selectedLeaderboardRunId;
    if (rid) retestModels([rid]);
  }
}

function buildBacktestSectionHtml(data, sum, metrics, paneId = "summary") {
  const {
    evalList,
    evalIndex,
    activeEval,
    rawCurves,
    rootCurves,
    curveHorizons,
    selectedH,
    topKKey,
    trancheStats,
  } = resolveActiveEvaluationState(data);

  const evalMet = activeEval?.metrics || {};
  const bt =
    evalMet.backtest ||
    metrics.backtest ||
    sum.backtest ||
    data.backtest ||
    null;
  const perHorizon = {
    ...(sum.per_horizon || {}),
    ...(metrics.per_horizon || {}),
    ...(evalMet.per_horizon || {}),
  };
  const btHorizons = bt?.[topKKey] || bt?.horizons || {};
  const hp = sum.training_hyperparameters || {};
  const npzMeta = data.test_predictions_summary || sum.test_predictions_summary || null;

  const allHKeys = new Set([...Object.keys(btHorizons), ...Object.keys(perHorizon), ...curveHorizons]);
  const activeHKeys = Array.from(allHKeys)
    .filter(
      (k) =>
        btHorizons[k] !== undefined ||
        (perHorizon[k] && (perHorizon[k].actual_return !== undefined || perHorizon[k].backtest_actual_return !== undefined)) ||
        curveHorizons.includes(k)
    )
    .sort((a, b) => parseHorizonStep(a) - parseHorizonStep(b));

  const safeRunId = escapeHtml(data.run_id || AppState.selectedLeaderboardRunId || "default");

  // Format stored evaluation history options
  const evalSelectorHtml = evalList.length
    ? `<select class="input-select input-sm font-mono" data-action="select-detail-eval" title="Switch between stored backtest runs &amp; .npz test split">
        ${evalList
          .map((ev, i) => {
            const isNpz = ev.eval_source === "checkpoint_npz" || ev.screen_mode === "npz_test_split";
            const modeTag = isNpz
              ? "Checkpoint .npz Split"
              : (ev.screen_mode === "multi_pass" || Number(ev.num_passes) > 1)
              ? `${ev.num_passes}x Multi-Pass (${Math.round(Number(ev.cohort_fraction ?? 1) * 100)}%, ${ev.ranking_mode || "q50"})`
              : `1-Pass (${Math.round(Number(ev.cohort_fraction ?? 1) * 100)}%, ${ev.ranking_mode || "q50"})`;
            const winStr = ev.window_start && ev.window_end ? `${ev.window_start}→${ev.window_end}` : "63d";
            const shVal = ev.metrics?.sharpe;
            const shStr = shVal !== undefined && shVal !== null ? ` • Sharpe ${Number(shVal).toFixed(2)}` : "";
            const cmpTag = ev.metrics?.mode_comparison || ev.equity_curves?.single_screen_blend ? " [1P vs MP]" : "";
            const evLk = Number(ev.long_k ?? ev.metrics?.long_k ?? 5);
            const evSk = Number(ev.short_k ?? ev.metrics?.short_k ?? 0);
            const bookTag = evSk > 0 ? ` [${evLk}L/${evSk}S]` : evLk === 10 ? " [10L]" : "";
            const idPrefix = ev.id ? `#${ev.id} ` : "";
            return `<option value="${i}" ${i === evalIndex ? "selected" : ""}>${escapeHtml(`${idPrefix}${modeTag}${bookTag}${cmpTag} • ${winStr}${shStr}`)}</option>`;
          })
          .join("")}
      </select>`
    : '<span class="text-muted" style="font-size:11.5px;">No stored backtest runs yet</span>';

  const pillHorizons = curveHorizons.length ? curveHorizons : (activeHKeys.length ? activeHKeys : ["1d", "2d", "5d"]);
  const horizonPillsHtml = pillHorizons
    .map(
      (hk) =>
        `<button type="button" class="btn btn-xs ${hk === selectedH ? "active" : ""}" data-action="set-detail-horizon" data-horizon="${escapeHtml(hk)}">${escapeHtml(hk)}</button>`
    )
    .join("");

  // Mode comparison banner if Compare 1-Pass vs Multi-Pass was run
  const modeCmp = evalMet.mode_comparison || (rootCurves?.single_screen_blend && rootCurves?.multi_pass_blend
    ? {
        single_screen: rootCurves.single_screen_blend,
        multi_pass: rootCurves.multi_pass_blend,
        delta_alpha: Number(rootCurves.multi_pass_blend.alpha || 0) - Number(rootCurves.single_screen_blend.alpha || 0),
        delta_sharpe: Number(rootCurves.multi_pass_blend.sharpe || 0) - Number(rootCurves.single_screen_blend.sharpe || 0),
      }
    : null);
  const comparisonBannerHtml = modeCmp
    ? `<div class="mode-comparison-banner font-mono">
        <div>
          <strong style="color:#38bdf8;">1-Pass:</strong> Ret ${fmtSimplePctBadge(modeCmp.single_screen?.actual_return)} • α ${fmtSimplePctBadge(modeCmp.single_screen?.alpha)} • Sharpe ${Number(modeCmp.single_screen?.sharpe ?? 0).toFixed(2)}
          &nbsp;&rarr;&nbsp;
          <strong style="color:#10b981;">${escapeHtml(modeCmp.multi_pass?.label || "Multi-Pass")}:</strong> Ret ${fmtSimplePctBadge(modeCmp.multi_pass?.actual_return)} • α ${fmtSimplePctBadge(modeCmp.multi_pass?.alpha)} • Sharpe ${Number(modeCmp.multi_pass?.sharpe ?? 0).toFixed(2)}
        </div>
        <div>
          <span class="badge ${Number(modeCmp.delta_alpha || 0) >= 0 ? "badge-bullish" : "badge-bearish"}">
            Δα: ${Number(modeCmp.delta_alpha || 0) >= 0 ? "+" : ""}${(Number(modeCmp.delta_alpha || 0) * 100).toFixed(2)}%
          </span>
          <span class="badge ${Number(modeCmp.delta_sharpe || 0) >= 0 ? "badge-bullish" : "badge-bearish"}" style="margin-left:4px;">
            ΔSharpe: ${Number(modeCmp.delta_sharpe || 0) >= 0 ? "+" : ""}${Number(modeCmp.delta_sharpe || 0).toFixed(2)}
          </span>
        </div>
      </div>`
    : "";

  // Extract CAPM KPIs for currently selected horizon & Top-K tranche
  const ts = trancheStats || {};
  const capmAlpha = ts.alpha ?? evalMet.alpha ?? null;
  const capmAlphaAnn = ts.alpha_annualized ?? evalMet.alpha_annualized ?? null;
  const alphaTStat = ts.alpha_t_stat ?? evalMet.alpha_t_stat ?? null;
  const betaVal = ts.beta ?? evalMet.beta ?? null;
  const betaActive = ts.beta_active ?? evalMet.beta_active ?? null;
  const rSq = ts.r_squared ?? evalMet.r_squared ?? null;
  const sharpeVal = ts.sharpe ?? evalMet.sharpe ?? null;
  const spySharpe = ts.benchmark_sharpe ?? evalMet.benchmark_sharpe ?? null;
  const rfRate = ts.risk_free_rate ?? activeEval?.risk_free_rate ?? evalMet.risk_free_rate ?? 0.04;
  const infoRatio = ts.information_ratio ?? evalMet.information_ratio ?? null;
  const sortinoVal = ts.sortino ?? evalMet.sortino ?? null;
  const calmarVal = ts.calmar ?? evalMet.calmar ?? null;
  const maxDdVal = ts.max_drawdown ?? evalMet.max_drawdown ?? null;
  const upCap = ts.up_capture ?? evalMet.up_capture ?? null;
  const downCap = ts.down_capture ?? evalMet.down_capture ?? null;
  const actRetVal = ts.actual_return ?? evalMet.actual_return ?? null;
  const spyRetVal = ts.benchmark_return ?? evalMet.benchmark_return ?? null;
  const winRateVal = ts.win_rate ?? evalMet.win_rate ?? null;
  const actDaysVal = ts.active_days ?? "--";
  const totDaysVal = ts.total_days ?? activeEval?.trading_days ?? 63;

  const evLongK = Number(ts.long_k ?? activeEval?.long_k ?? evalMet.long_k ?? 5);
  const evShortK = Number(ts.short_k ?? activeEval?.short_k ?? evalMet.short_k ?? 0);
  const evBorrowPct = Number(ts.short_borrow_rate ?? activeEval?.short_borrow_rate ?? evalMet.short_borrow_rate ?? 0.005) * 100;
  const longLegRet = ts.long_leg_return ?? evalMet.long_leg_return ?? null;
  const shortLegRet = ts.short_leg_return ?? evalMet.short_leg_return ?? null;
  const longWinVal = ts.long_win_rate ?? evalMet.long_win_rate ?? null;
  const shortWinVal = ts.short_win_rate ?? evalMet.short_win_rate ?? null;
  const lsAttributionHtml =
    evShortK > 0
      ? `<div class="ls-attribution-banner font-mono">
          <div>
            <strong>${evLongK > 0 ? `Long/Short Book (${evLongK}L / ${evShortK}S)` : `Short-Only Book (0L / ${evShortK}S)`}</strong>
            <span class="text-muted" style="margin-left:6px;">Borrow: ${evBorrowPct.toFixed(1)}%/yr</span>
          </div>
          <div style="display:flex;gap:12px;flex-wrap:wrap;">
            ${evLongK > 0 ? `<span>Long Leg: ${fmtSimplePctBadge(longLegRet)} (Win ${longWinVal !== null ? (Number(longWinVal) * 100).toFixed(0) + "%" : "--"})</span>` : ""}
            <span>Short Leg (Net): ${fmtSimplePctBadge(shortLegRet)} (Win ${shortWinVal !== null ? (Number(shortWinVal) * 100).toFixed(0) + "%" : "--"})</span>
          </div>
        </div>`
      : "";

  const annAlphaStr =
    capmAlphaAnn !== null && capmAlphaAnn !== undefined
      ? `Ann: ${Number(capmAlphaAnn) >= 0 ? "+" : ""}${(Number(capmAlphaAnn) * 100).toFixed(1)}%/yr`
      : "Ann: --";
  const tStatStr = alphaTStat !== null && alphaTStat !== undefined ? `t = ${Number(alphaTStat).toFixed(2)}` : "";

  const capmKpiHtml = `
    ${lsAttributionHtml}
    <div class="capm-kpi-grid" style="margin-top: 12px;">
      <div class="backtest-kpi-card">
        <div class="bk-label">CAPM Alpha (α vs SPY) <button type="button" class="info-tip-badge" data-tooltip-key="capm_alpha">ⓘ</button></div>
        <div class="bk-val font-mono">${capmAlpha !== null && capmAlpha !== undefined ? fmtSimplePctBadge(capmAlpha) : "--"}</div>
        <div class="bk-sub font-mono">${annAlphaStr}${tStatStr ? ` • ${tStatStr}` : ""}</div>
      </div>
      <div class="backtest-kpi-card">
        <div class="bk-label">Market Beta (β vs SPY) <button type="button" class="info-tip-badge" data-tooltip-key="market_beta">ⓘ</button></div>
        <div class="bk-val font-mono">${betaVal !== null && betaVal !== undefined ? Number(betaVal).toFixed(2) : "--"}</div>
        <div class="bk-sub font-mono">Active β: ${betaActive !== null && betaActive !== undefined ? Number(betaActive).toFixed(2) : "--"} • R²: ${rSq !== null && rSq !== undefined ? (Number(rSq) * 100).toFixed(0) + "%" : "--"}</div>
      </div>
      <div class="backtest-kpi-card">
        <div class="bk-label">Sharpe Ratio (T-Bill) <button type="button" class="info-tip-badge" data-tooltip-key="sharpe_tbill">ⓘ</button></div>
        <div class="bk-val font-mono ${Number(sharpeVal) >= 1.0 ? "text-bull" : ""}">${sharpeVal !== null && sharpeVal !== undefined ? Number(sharpeVal).toFixed(2) : "--"}</div>
        <div class="bk-sub font-mono">SPY Sharpe: ${spySharpe !== null && spySharpe !== undefined ? Number(spySharpe).toFixed(2) : "--"} • r<sub>f</sub>: ${(Number(rfRate) * 100).toFixed(1)}%</div>
      </div>
      <div class="backtest-kpi-card">
        <div class="bk-label">Information Ratio &amp; Return</div>
        <div class="bk-val font-mono">${infoRatio !== null && infoRatio !== undefined ? Number(infoRatio).toFixed(2) : "--"} <span style="font-size:12px;font-weight:400;">IR</span></div>
        <div class="bk-sub font-mono">Port: ${fmtSimplePctBadge(actRetVal)} vs SPY: ${fmtSimplePctBadge(spyRetVal)}</div>
      </div>
      <div class="backtest-kpi-card">
        <div class="bk-label">Sortino &amp; Calmar</div>
        <div class="bk-val font-mono">${sortinoVal !== null && sortinoVal !== undefined ? Number(sortinoVal).toFixed(2) : "--"} <span class="text-muted" style="font-size:12px;">/</span> ${calmarVal !== null && calmarVal !== undefined ? Number(calmarVal).toFixed(2) : "--"}</div>
        <div class="bk-sub font-mono">Win: ${winRateVal !== null && winRateVal !== undefined ? (Number(winRateVal) * 100).toFixed(1) + "%" : "--"} (${escapeHtml(actDaysVal)}/${escapeHtml(totDaysVal)}d)</div>
      </div>
      <div class="backtest-kpi-card">
        <div class="bk-label">Max Drawdown &amp; Capture</div>
        <div class="bk-val font-mono text-bear">${maxDdVal !== null && maxDdVal !== undefined ? (-Math.abs(Number(maxDdVal)) * 100).toFixed(2) + "%" : "--"}</div>
        <div class="bk-sub font-mono">Up/Down Cap: ${upCap !== null && upCap !== undefined ? (Number(upCap) * 100).toFixed(0) + "%" : "--"} / ${downCap !== null && downCap !== undefined ? (Number(downCap) * 100).toFixed(0) + "%" : "--"}</div>
      </div>
    </div>
  `;

  const winLabel = activeEval?.window_start && activeEval?.window_end
    ? `${activeEval.window_start} → ${activeEval.window_end} (${activeEval.trading_days || totDaysVal}d)`
    : `${hp.test_start || "2026-07-01"} → ${hp.test_end || "2026-10-02"}`;

  const perfCardHtml = `
    <div class="model-perf-card">
      <div class="model-perf-toolbar">
        <div class="model-perf-toolbar-left">
          <strong style="font-size:13.5px;">📊 Stored Performance &amp; Drawdown Graph</strong>
          ${formatTestModeBadge(activeEval)}
          <span class="text-muted font-mono" style="font-size:11px;">${escapeHtml(winLabel)}</span>
          ${evalSelectorHtml}
        </div>
        <div class="model-perf-toolbar-right">
          <div class="btn-group toggle-group" role="group" aria-label="Chart Horizon">${horizonPillsHtml}</div>
          <div class="btn-group toggle-group" role="group" aria-label="Portfolio Tranche Size">
            <button type="button" class="btn btn-xs ${topKKey === "top5" ? "active" : ""}" data-action="set-detail-topk" data-topk="top5">Top-5</button>
            <button type="button" class="btn btn-xs ${topKKey === "top10" ? "active" : ""}" data-action="set-detail-topk" data-topk="top10">Top-10</button>
          </div>
          <button type="button" class="btn btn-xs ${AppState.detailChartShowDrawdown !== false ? "active" : ""}" data-action="toggle-detail-drawdown" title="Toggle Underwater Drawdown Sub-Pane">Drawdown</button>
          <button type="button" class="btn btn-xs btn-primary" data-action="run-detail-backtest" data-run-id="${safeRunId}" title="Run 63d backtest with current Test Mode settings and store graph">▶ Test This Model</button>
        </div>
      </div>
      ${comparisonBannerHtml}
      <div class="canvas-container" style="position:relative;">
        <canvas class="model-detail-equity-canvas" data-pane="${escapeHtml(paneId)}" height="345"></canvas>
      </div>
      ${capmKpiHtml}
    </div>
  `;

  if (!activeHKeys.length && !npzMeta && !rawCurves) {
    return `${perfCardHtml}<div class="text-muted" style="padding:8px 0;">No per-horizon out-of-sample backtest table recorded yet for this checkpoint.</div>`;
  }

  const topKLabel = topKKey === "top10" ? 10 : (bt?.top_k ?? 5);

  const horizonRows = activeHKeys.map((hKey) => {
    const cTr = rootCurves?.per_horizon?.[hKey]?.[topKKey] || {};
    const b = { ...(btHorizons[hKey] || {}), ...cTr };
    const p = perHorizon[hKey] || {};
    const actRet = b.actual_return ?? p.actual_return ?? p.backtest_actual_return;
    return { hKey, b, p, actRet };
  });

  const bestH = findBestReturnHorizon(activeHKeys, { btHorizons, perHorizon, rootCurves, topKKey });

  const rowsHtml = horizonRows
    .map(({ hKey, b, p, actRet }) => {
      const mDays = parseHorizonStep(hKey) || 1;
      const alloc = b.daily_allocation_fraction ?? 1.0 / mDays;
      const actDays = b.active_days ?? p.active_days ?? p.backtest_active_days ?? "--";
      const totalDays = b.total_days ?? p.total_days ?? p.backtest_total_days ?? "--";
      const benchRet = b.benchmark_return ?? p.benchmark_return ?? p.backtest_bench_return;
      const alphaP = b.alpha ?? p.alpha ?? null;
      const alphaA = b.alpha_annualized ?? p.alpha_annualized ?? null;
      const betaH = b.beta ?? p.beta ?? null;
      const sharpeH = b.sharpe ?? p.sharpe ?? null;
      const mddH = b.max_drawdown ?? p.max_drawdown ?? null;
      const winRate = b.win_rate ?? p.win_rate ?? p.backtest_win_rate;
      const isBestRow = hKey === bestH;

      return `
        <tr class="${isBestRow ? "selected-run-row" : ""}">
          <td class="col-nowrap"><strong>${escapeHtml(hKey)} Horizon</strong> ${isBestRow ? '<span class="badge badge-champion">Best Return</span>' : ""}</td>
          <td class="col-nowrap font-mono">${(Number(alloc) * 100).toFixed(1)}% (1/${mDays})</td>
          <td class="col-nowrap font-mono">${escapeHtml(actDays)} / ${escapeHtml(totalDays)}d</td>
          <td class="col-nowrap font-mono"><strong>${fmtSimplePctBadge(actRet)}</strong></td>
          <td class="col-nowrap font-mono">${fmtSimplePctBadge(benchRet)}</td>
          <td class="col-nowrap font-mono">${fmtCapmAlphaCell(alphaP, alphaA)}</td>
          <td class="col-nowrap font-mono">${betaH !== null && betaH !== undefined ? Number(betaH).toFixed(2) : "--"}</td>
          <td class="col-nowrap font-mono">${sharpeH !== null && sharpeH !== undefined ? Number(sharpeH).toFixed(2) : "--"}</td>
          <td class="col-nowrap font-mono text-bear">${mddH !== null && mddH !== undefined ? (-Math.abs(Number(mddH)) * 100).toFixed(1) + "%" : "--"}</td>
          <td class="col-nowrap font-mono">${winRate !== null && winRate !== undefined ? (Number(winRate) * 100).toFixed(1) + "%" : "--"}</td>
        </tr>
      `;
    })
    .join("");

  return `
    <div>
      ${perfCardHtml}
      <h3 class="sub-heading">📈 Multi-Horizon Staggered-Tranche Top-${escapeHtml(topKLabel)} Factor Attribution (Compounded 1/M Allocation)</h3>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Milestone Horizon</th>
              <th>Daily Tranche Alloc</th>
              <th>Active / Total Days</th>
              <th>Portfolio Return</th>
              <th>SPY Benchmark</th>
              <th>CAPM Alpha (Period / Ann.)</th>
              <th>Beta (β)</th>
              <th>Sharpe</th>
              <th>Max Drawdown</th>
              <th>Daily Win Rate</th>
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
  const btSummarySection = document.getElementById("runBacktestSummarySection");
  if (btSummarySection) btSummarySection.innerHTML = buildBacktestSectionHtml(data, sum, metrics, "summary");
  const btFullPane = document.getElementById("runBacktestFullPane");
  if (btFullPane) btFullPane.innerHTML = buildBacktestSectionHtml(data, sum, metrics, "full");
  renderDetailEquityCanvases(data);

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
                  <th>Proj @ Ep ${escapeHtml(targetEp)}</th>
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
              Observed: <strong>Epoch ${escapeHtml(obsEp)}</strong> &rarr; Projected Epoch ${escapeHtml(targetEp)} Score:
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
