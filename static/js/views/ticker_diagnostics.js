/**
 * Model Runs Subtab 7: Per-Ticker Accuracy Diagnostics, Cohort Breakdowns,
 * Interactive IC vs. Hit Rate Scatter Plot, Ensemble Attribution & Model-vs-Model Comparison.
 */

import { AppState, apiFetch, showToast } from "../state.js";
import {
  escapeHtml,
  isFiniteNumeric,
  fmtSimplePctBadge,
  renderAccuracyTierBadge,
  RELIABILITY_OVERFIT_CAVEAT,
} from "../formatters.js";

const diagState = {
  runId: null,
  evaluationId: null,
  horizon: null,
  minObs: null,
  cohortGroup: "sector",
  preset: "most_accurate",
  search: "",
  sectorFilter: "all",
  regionFilter: "all",
  volFilter: "all",
  universeFilter: "all",
  tierFilter: "all",
  payload: null,
  compareRunB: "",
  compareResult: null,
  requestSeq: 0,
  compareSeq: 0,
};

function fmtSigned(val, digits = 3, fallback = "--") {
  if (!isFiniteNumeric(val)) return fallback;
  const n = Number(val);
  return `${n >= 0 ? "+" : ""}${n.toFixed(digits)}`;
}

function fmtPctPlain(val, digits = 1, signed = false, fallback = "--") {
  if (!isFiniteNumeric(val)) return fallback;
  const n = Number(val) * 100;
  const sign = signed && n >= 0 ? "+" : "";
  return `${sign}${n.toFixed(digits)}%`;
}

function fmtIcCell(val, digits = 3) {
  if (!isFiniteNumeric(val)) return '<span class="text-muted">--</span>';
  const n = Number(val);
  const cls = n >= 0.04 ? "text-bull" : n <= -0.04 ? "text-bear" : "";
  return `<span class="font-mono ${cls}">${n >= 0 ? "+" : ""}${n.toFixed(digits)}</span>`;
}

function buildCohortIcBar(icVal) {
  if (!isFiniteNumeric(icVal)) return '<span class="text-muted">--</span>';
  const n = Number(icVal);
  const clamped = Math.max(-0.35, Math.min(0.35, n));
  const halfPct = (Math.abs(clamped) / 0.35) * 50;
  const leftPct = clamped >= 0 ? 50 : 50 - halfPct;
  const color = clamped >= 0 ? "#10b981" : "#f43f5e";
  const cls = n >= 0.02 ? "text-bull" : n <= -0.02 ? "text-bear" : "";
  return `
    <div class="cohort-ic-bar-wrap">
      <div class="cohort-ic-bar-track">
        <div class="cohort-ic-bar-fill" style="left:${leftPct.toFixed(1)}%;width:${Math.max(2, halfPct).toFixed(1)}%;background:${color};"></div>
      </div>
      <span class="font-mono ${cls}">${n >= 0 ? "+" : ""}${n.toFixed(3)}</span>
    </div>
  `;
}

export function resetTickerDiagnosticsState(runId = null, { force = false } = {}) {
  if (force || runId !== diagState.runId) {
    diagState.runId = runId;
    diagState.evaluationId = null;
    diagState.horizon = null;
    diagState.minObs = null;
    diagState.sectorFilter = "all";
    diagState.regionFilter = "all";
    diagState.volFilter = "all";
    diagState.universeFilter = "all";
    diagState.tierFilter = "all";
    diagState.search = "";
    diagState.payload = null;
    diagState.compareRunB = "";
    diagState.compareResult = null;
    diagState.requestSeq += 1;
    diagState.compareSeq += 1;
  }
}

export function getTickerDiagnosticsState() {
  return diagState;
}

export async function loadAndRenderModelTickerDiagnostics(runId, opts = {}) {
  const pane = document.getElementById("runTickerAccuracyPane");
  if (!pane || !runId) return null;

  if (runId !== diagState.runId) {
    resetTickerDiagnosticsState(runId);
  }
  if (opts.evaluationId !== undefined) {
    if (opts.evaluationId !== diagState.evaluationId) {
      diagState.compareResult = null;
      diagState.compareSeq += 1;
    }
    diagState.evaluationId = opts.evaluationId;
  }
  if (opts.horizon !== undefined) {
    if (opts.horizon !== diagState.horizon) {
      diagState.compareResult = null;
      diagState.compareSeq += 1;
    }
    diagState.horizon = opts.horizon;
  }
  if (opts.minObs !== undefined) {
    const nextMinObs =
      opts.minObs === null || opts.minObs === "" ? null : Number(opts.minObs) || null;
    if (nextMinObs !== diagState.minObs) {
      diagState.compareResult = null;
      diagState.compareSeq += 1;
    }
    diagState.minObs = nextMinObs;
  }

  const seq = ++diagState.requestSeq;
  window.StockAppCharts?.hideChartHoverTooltip?.();
  pane.innerHTML = `<div class="text-muted" style="padding:20px;text-align:center;">Loading per-ticker accuracy diagnostics for <strong>${escapeHtml(runId)}</strong>...</div>`;

  const params = new URLSearchParams();
  if (diagState.evaluationId) params.set("evaluation_id", String(diagState.evaluationId));
  if (diagState.horizon) params.set("horizon", String(diagState.horizon));
  if (diagState.minObs !== null && diagState.minObs !== undefined) {
    params.set("min_obs", String(diagState.minObs));
  }

  try {
    const qs = params.toString();
    const res = await apiFetch(
      `/api/models/${encodeURIComponent(runId)}/ticker-diagnostics${qs ? `?${qs}` : ""}`
    );
    if (seq !== diagState.requestSeq) return null;
    diagState.payload = res;
    if (res.evaluation_id) diagState.evaluationId = res.evaluation_id;
    if (res.horizon) diagState.horizon = res.horizon;
    if (diagState.minObs !== null && res.min_obs) {
      diagState.minObs = Number(res.min_obs);
    }
    renderModelTickerDiagnosticsPane(pane, res);
    return res;
  } catch (err) {
    if (seq !== diagState.requestSeq) return null;
    pane.innerHTML = `<div class="text-bear" style="padding:16px;">Failed loading ticker diagnostics: ${escapeHtml(err.message)}</div>`;
    return null;
  }
}

function getFilteredPresetRows(allRows, minObs) {
  let rows = Array.isArray(allRows) ? [...allRows] : [];

  if (diagState.sectorFilter && diagState.sectorFilter !== "all") {
    const sLow = diagState.sectorFilter.toLowerCase();
    rows = rows.filter((r) => String(r.sector || "Unknown").toLowerCase() === sLow);
  }
  if (diagState.regionFilter && diagState.regionFilter !== "all") {
    const rUp = diagState.regionFilter.toUpperCase();
    rows = rows.filter((r) => String(r.region || "AMER").toUpperCase() === rUp);
  }
  if (diagState.volFilter && diagState.volFilter !== "all") {
    const vLow = diagState.volFilter.toLowerCase();
    rows = rows.filter((r) => String(r.vol_bucket || "mid").toLowerCase() === vLow);
  }
  if (diagState.universeFilter && diagState.universeFilter !== "all") {
    const uLow = diagState.universeFilter.toLowerCase();
    rows = rows.filter((r) => String(r.universe || "custom").toLowerCase() === uLow);
  }
  if (diagState.tierFilter && diagState.tierFilter !== "all") {
    const tLow = diagState.tierFilter.toLowerCase();
    rows = rows.filter((r) => String(r.accuracy_tier || "neutral").toLowerCase() === tLow);
  }
  if (diagState.search && diagState.search.trim()) {
    const q = diagState.search.trim().toUpperCase();
    rows = rows.filter(
      (r) =>
        String(r.ticker || "").toUpperCase().includes(q) ||
        String(r.name || "").toUpperCase().includes(q) ||
        String(r.sector || "").toUpperCase().includes(q)
    );
  }

  const effMin = Math.max(1, Number(minObs || 15));
  if (diagState.preset === "most_accurate") {
    rows = rows
      .filter((r) => Number(r.n_obs || 0) >= effMin && isFiniteNumeric(r.ic_shrunk))
      .sort((a, b) => Number(b.ic_shrunk) - Number(a.ic_shrunk));
  } else if (diagState.preset === "least_accurate") {
    rows = rows
      .filter((r) => Number(r.n_obs || 0) >= effMin && isFiniteNumeric(r.ic_shrunk))
      .sort((a, b) => Number(a.ic_shrunk) - Number(b.ic_shrunk));
  } else if (diagState.preset === "topk_drags") {
    rows = rows
      .filter(
        (r) =>
          Number(r.topk_picks || 0) >= 1 &&
          (Number(r.topk_pnl_contrib || 0) < 0 ||
            (isFiniteNumeric(r.topk_win_rate) && Number(r.topk_win_rate) < 0.45))
      )
      .sort((a, b) => Number(a.topk_pnl_contrib || 0) - Number(b.topk_pnl_contrib || 0));
  } else if (diagState.preset === "topk_winners") {
    rows = rows
      .filter((r) => Number(r.topk_picks || 0) >= 1 && Number(r.topk_pnl_contrib || 0) > 0)
      .sort((a, b) => Number(b.topk_pnl_contrib || 0) - Number(a.topk_pnl_contrib || 0));
  } else if (diagState.preset === "miscalibrated") {
    rows = rows
      .filter(
        (r) =>
          Number(r.n_obs || 0) >= effMin &&
          ((isFiniteNumeric(r.cov_80) && Number(r.cov_80) < 0.65) ||
            (isFiniteNumeric(r.sign_bias) && Math.abs(Number(r.sign_bias)) > 0.30))
      )
      .sort((a, b) => Number(a.cov_80 ?? 1) - Number(b.cov_80 ?? 1));
  } else {
    rows.sort((a, b) => Number(b.ic_shrunk ?? -999) - Number(a.ic_shrunk ?? -999));
  }
  return rows;
}

export function buildModelTickerDiagnosticsHtml(res, modelsList = null) {
  const evalHist = Array.isArray(res?.evaluations_history) ? res.evaluations_history : [];
  const evalOptionsHtml = evalHist
    .map((ev) => {
      const sel = Number(ev.id) === Number(res?.evaluation_id) ? "selected" : "";
      const label = `#${ev.id} • ${ev.window_start || "?"} → ${ev.window_end || "?"} (${ev.screen_mode || "single"}${ev.has_ticker_metrics ? "" : " • no rows"})`;
      return `<option value="${escapeHtml(ev.id)}" ${sel}>${escapeHtml(label)}</option>`;
    })
    .join("");

  if (!res || !res.available) {
    const emptyToolbarHtml = evalHist.length
      ? `
      <div class="ticker-diag-toolbar">
        <div class="ticker-diag-toolbar-group">
          <span style="font-weight:700;font-size:12.5px;">Window:</span>
          <select class="input-select input-sm" data-diag-control="eval-select" title="Inspect persisted historical evaluation windows">
            ${evalOptionsHtml}
          </select>
        </div>
      </div>
      `
      : "";
    return `
      ${emptyToolbarHtml}
      <div class="ticker-diag-section" style="text-align:center;padding:24px;">
        <div style="font-size:14px;font-weight:700;margin-bottom:6px;">No Per-Ticker Backtest Diagnostics Yet</div>
        <div class="text-muted" style="max-width:540px;margin:0 auto 12px;">
          ${escapeHtml(res?.message || "Run a rolling backtest for this model to compute and persist per-ticker IC, hit rates, cohort breakdowns, and Top-K attribution.")}
        </div>
      </div>
    `;
  }

  const summary = res.summary || {};
  const breadth = summary.breadth || {};
  const cohorts = summary.cohorts || {};
  const activeCohortList = cohorts[diagState.cohortGroup] || cohorts.sector || [];
  const allRows = Array.isArray(res.rows) ? res.rows : [];
  const filteredRows = getFilteredPresetRows(allRows, res.min_obs);
  const visibleRows = filteredRows.slice(0, 120);

  const availHorizons = Array.isArray(res.available_horizons) ? res.available_horizons : [];

  // Build CSV export URL (preserving active filters)
  const csvUrl = buildTickerDiagCsvUrl(res);

  const horizonPillsHtml = availHorizons
    .map(
      (h) =>
        `<button type="button" class="btn btn-xs ${h === res.horizon ? "active" : ""}" data-diag-action="set-horizon" data-horizon="${escapeHtml(h)}">${escapeHtml(h)}</button>`
    )
    .join("");

  const baseMinObs = [5, 10, 15, 20, 30];
  const activeMinObs = isFiniteNumeric(res.min_obs) ? Math.max(1, Math.round(Number(res.min_obs))) : null;
  const minObsValues =
    activeMinObs && !baseMinObs.includes(activeMinObs)
      ? [...baseMinObs, activeMinObs].sort((a, b) => a - b)
      : baseMinObs;
  const minObsOpts = minObsValues
    .map(
      (v) =>
        `<option value="${v}" ${activeMinObs === v ? "selected" : ""}>Min ${v} obs</option>`
    )
    .join("");

  const accCallouts = Array.isArray(summary.accurate_callouts) ? summary.accurate_callouts : [];
  const inaccCallouts = Array.isArray(summary.inaccurate_callouts) ? summary.inaccurate_callouts : [];

  const cohortTabsHtml = [
    ["sector", "Sector"],
    ["region", "Region"],
    ["vol_bucket", "Volatility"],
    ["universe", "Universe"],
  ]
    .map(
      ([k, lbl]) =>
        `<button type="button" class="btn btn-xs ${diagState.cohortGroup === k ? "active" : ""}" data-diag-action="set-cohort-group" data-group="${k}">${lbl}</button>`
    )
    .join("");

  const cohortRowsHtml = activeCohortList
    .map((c) => {
      const grpSafe = escapeHtml(c.group);
      const isActiveFilter =
        (diagState.cohortGroup === "sector" && diagState.sectorFilter === c.group) ||
        (diagState.cohortGroup === "region" && diagState.regionFilter === c.group) ||
        (diagState.cohortGroup === "vol_bucket" && diagState.volFilter === c.group) ||
        (diagState.cohortGroup === "universe" && diagState.universeFilter === c.group);
      return `
        <tr class="clickable-row ${isActiveFilter ? "selected-run-row" : ""}" data-diag-action="filter-cohort" data-group-key="${escapeHtml(diagState.cohortGroup)}" data-group-val="${grpSafe}">
          <td class="col-nowrap"><strong>${grpSafe}</strong></td>
          <td class="col-nowrap font-mono">${c.qualified_count}/${c.ticker_count}</td>
          <td class="col-nowrap">${buildCohortIcBar(c.mean_ic_spearman)}</td>
          <td class="col-nowrap font-mono">${fmtPctPlain(c.mean_dir_hit_rate)}</td>
          <td class="col-nowrap font-mono">${fmtPctPlain(c.mean_balanced_hit_rate)}</td>
          <td class="col-nowrap font-mono">${fmtPctPlain(c.pct_positive_ic, 0)}</td>
          <td class="col-nowrap font-mono">${fmtPctPlain(c.mean_cov_80)}</td>
          <td class="col-nowrap font-mono"><span class="text-bull">${c.strong_count}</span> / <span class="text-bear">${c.weak_count}</span></td>
          <td class="col-nowrap font-mono">${c.topk_picks || 0}</td>
          <td class="col-nowrap font-mono">${fmtSimplePctBadge(c.topk_pnl_contrib)}</td>
        </tr>
      `;
    })
    .join("");

  const presetButtonsHtml = [
    ["most_accurate", "Most Accurate"],
    ["least_accurate", "Least Accurate"],
    ["topk_drags", `Top-K Drags (${(summary.portfolio_drags || []).length})`],
    ["topk_winners", `Top-K Winners (${(summary.portfolio_winners || []).length})`],
    ["miscalibrated", "Miscalibrated"],
    ["all", `All (${allRows.length})`],
  ]
    .map(
      ([k, lbl]) =>
        `<button type="button" class="btn btn-xs ${diagState.preset === k ? "active" : ""}" data-diag-action="set-preset" data-preset="${k}">${escapeHtml(lbl)}</button>`
    )
    .join("");

  // Unique sectors & regions for dropdown filters
  const uniqueSectors = Array.from(new Set(allRows.map((r) => r.sector || "Unknown"))).sort();
  const uniqueRegions = Array.from(new Set(allRows.map((r) => r.region || "AMER"))).sort();

  const sectorFilterOpts =
    `<option value="all">All Sectors</option>` +
    uniqueSectors
      .map(
        (s) =>
          `<option value="${escapeHtml(s)}" ${diagState.sectorFilter === s ? "selected" : ""}>${escapeHtml(s)}</option>`
      )
      .join("");
  const regionFilterOpts =
    `<option value="all">All Regions</option>` +
    uniqueRegions
      .map(
        (r) =>
          `<option value="${escapeHtml(r)}" ${diagState.regionFilter === r ? "selected" : ""}>${escapeHtml(r)}</option>`
      )
      .join("");

  const tableRowsHtml = buildTickerDiagRowsHtml(visibleRows);

  // Model-vs-Model comparison options
  const allModels = Array.isArray(modelsList) ? modelsList : AppState.availableModels || [];
  const otherModels = allModels.filter((m) => m && m.run_id && m.run_id !== res.run_id);
  const compareOptsHtml =
    `<option value="">Select model or ensemble to compare...</option>` +
    otherModels
      .map(
        (m) =>
          `<option value="${escapeHtml(m.run_id)}" ${diagState.compareRunB === m.run_id ? "selected" : ""}>${escapeHtml(m.name || m.run_id)} (${escapeHtml(m.kind || "single")})</option>`
      )
      .join("");

  const compareHtml = diagState.compareResult
    ? buildModelComparisonHtml(diagState.compareResult)
    : `<div class="text-muted" style="font-size:12px;padding:8px 0;">Pick a second evaluated model or ensemble above to compare sector/region IC profiles, ensemble complementarity, and per-ticker edges side-by-side.</div>`;

  return `
    <!-- Toolbar -->
    <div class="ticker-diag-toolbar">
      <div class="ticker-diag-toolbar-group">
        <span style="font-weight:700;font-size:12.5px;">Window:</span>
        <select class="input-select input-sm" data-diag-control="eval-select" title="Inspect persisted historical evaluation windows">
          ${evalOptionsHtml || `<option value="${escapeHtml(res.evaluation_id || "")}">${escapeHtml(res.window_start || "")} → ${escapeHtml(res.window_end || "")}</option>`}
        </select>
        <div class="btn-group">${horizonPillsHtml}</div>
        <select class="input-select input-sm" data-diag-control="min-obs-select" title="Minimum observations required to qualify a ticker">${minObsOpts}</select>
      </div>
      <div class="ticker-diag-toolbar-group">
        <a class="btn btn-xs btn-secondary" data-diag-el="csv-link" href="${escapeHtml(csvUrl)}" download>⬇ Export CSV</a>
      </div>
    </div>

    <!-- Breadth KPI Strip -->
    <div class="ticker-diag-kpi-strip">
      <div class="ticker-diag-kpi-card">
        <div class="ticker-diag-kpi-label">Qualified Tickers</div>
        <div class="ticker-diag-kpi-val">${breadth.qualified_tickers ?? 0} <span class="text-muted" style="font-size:12px;">/ ${breadth.total_tickers ?? 0}</span></div>
        <div class="ticker-diag-kpi-sub">Min ${escapeHtml(breadth.min_obs ?? res.min_obs)} obs (${escapeHtml(res.horizon)})</div>
      </div>
      <div class="ticker-diag-kpi-card">
        <div class="ticker-diag-kpi-label">Positive IC Breadth</div>
        <div class="ticker-diag-kpi-val ${(breadth.pct_positive_ic || 0) >= 0.52 ? "text-bull" : "text-bear"}">${fmtPctPlain(breadth.pct_positive_ic)}</div>
        <div class="ticker-diag-kpi-sub">Median IC ${fmtSigned(breadth.median_ic, 3)} (IQR ${isFiniteNumeric(breadth.iqr_ic) ? Number(breadth.iqr_ic).toFixed(3) : "--"})</div>
      </div>
      <div class="ticker-diag-kpi-card">
        <div class="ticker-diag-kpi-label">Hit Rate &gt; 50%</div>
        <div class="ticker-diag-kpi-val ${(breadth.pct_hit_rate_gt_50 || 0) >= 0.52 ? "text-bull" : ""}">${fmtPctPlain(breadth.pct_hit_rate_gt_50)}</div>
        <div class="ticker-diag-kpi-sub">Mean Dir ${fmtPctPlain(breadth.mean_dir_hit_rate)} · Bal ${fmtPctPlain(breadth.mean_balanced_hit_rate)}</div>
      </div>
      <div class="ticker-diag-kpi-card">
        <div class="ticker-diag-kpi-label">80% Cone Coverage</div>
        <div class="ticker-diag-kpi-val">${fmtPctPlain(breadth.mean_cov_80)}</div>
        <div class="ticker-diag-kpi-sub">Mean MAE ${fmtPctPlain(breadth.mean_mae, 2)}</div>
      </div>
      <div class="ticker-diag-kpi-card">
        <div class="ticker-diag-kpi-label">Accurate vs Inaccurate</div>
        <div class="ticker-diag-kpi-val"><span class="text-bull">${breadth.strong_count ?? 0}</span> <span class="text-muted">/</span> <span class="text-bear">${breadth.weak_count ?? 0}</span></div>
        <div class="ticker-diag-kpi-sub">${breadth.neutral_count ?? 0} neutral · ${breadth.insufficient_count ?? 0} low-n</div>
      </div>
    </div>

    <!-- Layer A: Executive Diagnosis Callouts -->
    <div class="diag-callouts-grid">
      <div class="diag-callout-box diag-callout-accurate">
        <div class="diag-callout-title text-bull">✓ Where the Model Is Accurate</div>
        ${
          accCallouts.length
            ? `<ul class="diag-callout-list">${accCallouts.map((c) => `<li>${escapeHtml(c)}</li>`).join("")}</ul>`
            : `<div class="text-muted" style="font-size:12px;">No standout high-accuracy pockets above threshold in this window.</div>`
        }
      </div>
      <div class="diag-callout-box diag-callout-inaccurate">
        <div class="diag-callout-title text-bear">✕ Where the Model Is Inaccurate &amp; Blind Spots</div>
        ${
          inaccCallouts.length
            ? `<ul class="diag-callout-list">${inaccCallouts.map((c) => `<li>${escapeHtml(c)}</li>`).join("")}</ul>`
            : `<div class="text-muted" style="font-size:12px;">No major structural blind spots flagged in this window.</div>`
        }
      </div>
    </div>

    <div class="diag-caveat-bar">
      ⚠ <strong>Overfitting Guardrail:</strong> ${escapeHtml(RELIABILITY_OVERFIT_CAVEAT)}
    </div>

    <!-- Layer B: Structural Cohort Breakdown -->
    <div class="ticker-diag-section">
      <div class="ticker-diag-section-hdr">
        <h4 class="ticker-diag-section-title">Cohort Breakdown (Click a row to filter tickers)</h4>
        <div class="btn-group">${cohortTabsHtml}</div>
      </div>
      <div class="table-wrap table-scroll-md">
        <table class="data-table">
          <thead>
            <tr>
              <th>Cohort</th>
              <th>Qual / Total</th>
              <th>Mean Spearman IC</th>
              <th>Dir Hit Rate</th>
              <th>Balanced HR</th>
              <th>% IC &gt; 0</th>
              <th>80% Cov</th>
              <th>Acc / Inacc</th>
              <th>Top-K Picks</th>
              <th>Top-K PnL</th>
            </tr>
          </thead>
          <tbody>${cohortRowsHtml || `<tr><td colspan="10" class="text-muted" style="text-align:center;padding:12px;">No cohort data.</td></tr>`}</tbody>
        </table>
      </div>
    </div>

    <!-- Interactive Scatter Plot -->
    <div class="ticker-diag-section">
      <div class="ticker-diag-section-hdr">
        <h4 class="ticker-diag-section-title">Per-Ticker Accuracy Map (Spearman IC vs. Directional Hit Rate)</h4>
        <span class="text-muted" style="font-size:11.5px;">Bubble size = Top-K picks / sample size • Click any ticker bubble to open Stock Detail</span>
      </div>
      <canvas id="tickerAccuracyScatterCanvas" height="320" style="width:100%;display:block;"></canvas>
    </div>

    <!-- Layer C: Filterable & Searchable Ticker Table -->
    <div class="ticker-diag-section">
      <div class="ticker-diag-section-hdr">
        <h4 class="ticker-diag-section-title" data-diag-el="table-title">Individual Ticker Diagnostics (${filteredRows.length} matching${filteredRows.length > visibleRows.length ? `, showing top ${visibleRows.length}` : ""})</h4>
        <div class="btn-group" style="flex-wrap:wrap;">${presetButtonsHtml}</div>
      </div>
      <div class="ticker-diag-toolbar-group" style="margin-bottom:10px;">
        <input type="text" class="input-sm" data-diag-control="search-input" value="${escapeHtml(diagState.search)}" placeholder="Search ticker, name, or sector..." style="min-width:210px;" />
        <select class="input-select input-sm" data-diag-control="sector-filter">${sectorFilterOpts}</select>
        <select class="input-select input-sm" data-diag-control="region-filter">${regionFilterOpts}</select>
        <select class="input-select input-sm" data-diag-control="tier-filter">
          <option value="all" ${diagState.tierFilter === "all" ? "selected" : ""}>All Tiers</option>
          <option value="strong" ${diagState.tierFilter === "strong" ? "selected" : ""}>Accurate Only</option>
          <option value="neutral" ${diagState.tierFilter === "neutral" ? "selected" : ""}>Neutral</option>
          <option value="weak" ${diagState.tierFilter === "weak" ? "selected" : ""}>Inaccurate Only</option>
          <option value="insufficient" ${diagState.tierFilter === "insufficient" ? "selected" : ""}>Low n</option>
        </select>
        ${
          diagState.volFilter !== "all"
            ? `<span class="badge badge-universe">Vol: ${escapeHtml(diagState.volFilter)}</span>`
            : ""
        }
        ${
          diagState.universeFilter !== "all"
            ? `<span class="badge badge-universe">Universe: ${escapeHtml(diagState.universeFilter)}</span>`
            : ""
        }
        <button type="button" class="btn btn-xs btn-secondary${
          diagState.sectorFilter !== "all" ||
          diagState.regionFilter !== "all" ||
          diagState.volFilter !== "all" ||
          diagState.universeFilter !== "all" ||
          diagState.tierFilter !== "all" ||
          diagState.search
            ? ""
            : " hidden"
        }" data-diag-action="clear-filters">Reset Filters</button>
      </div>
      <div class="table-wrap table-scroll-md">
        <table class="data-table">
          <thead>
            <tr>
              <th>Ticker</th>
              <th>Sector / Region</th>
              <th>Obs (Eff)</th>
              <th>Spearman IC</th>
              <th>Shrunk IC (t)</th>
              <th>Dir HR / Bal HR</th>
              <th>Sign Bias</th>
              <th>MAE</th>
              <th>80% Cov</th>
              <th>Top-K Picks / PnL</th>
              <th>Tier</th>
            </tr>
          </thead>
          <tbody data-diag-el="table-tbody">${tableRowsHtml}</tbody>
        </table>
      </div>
    </div>

    <!-- Model vs. Model / Ensemble Attribution Comparator -->
    <div class="ticker-diag-section">
      <div class="ticker-diag-section-hdr">
        <h4 class="ticker-diag-section-title">Model vs. Model Attribution &amp; Ensemble Complementarity</h4>
        <div class="ticker-diag-toolbar-group">
          <select class="input-select input-sm" data-diag-control="compare-model-select" style="max-width:320px;">
            ${compareOptsHtml}
          </select>
          <button type="button" class="btn btn-xs active" data-diag-action="run-compare">Compare Side-by-Side</button>
        </div>
      </div>
      <div id="tickerDiagCompareBody">${compareHtml}</div>
    </div>
  `;
}

export function buildModelComparisonHtml(compPayload) {
  if (!compPayload || !compPayload.ok || !compPayload.comparison) {
    return `<div class="text-bear" style="font-size:12px;">${escapeHtml(compPayload?.error || "Comparison unavailable.")}</div>`;
  }
  const c = compPayload.comparison;
  const corr = c.ic_profile_correlation;
  const corrCls = isFiniteNumeric(corr) && Number(corr) < 0.4 ? "text-bull" : "";
  const sectorRows = (c.cohorts?.sector || [])
    .map((s) => {
      const winLbl = s.winner === "A" ? escapeHtml(c.label_a) : s.winner === "B" ? escapeHtml(c.label_b) : "Tie";
      const winCls = s.winner === "A" ? "text-bull" : s.winner === "B" ? "text-info" : "text-muted";
      return `
        <tr>
          <td class="col-nowrap"><strong>${escapeHtml(s.group)}</strong></td>
          <td class="col-nowrap font-mono">${s.common_tickers}</td>
          <td class="col-nowrap">${fmtIcCell(s.ic_a)}</td>
          <td class="col-nowrap">${fmtIcCell(s.ic_b)}</td>
          <td class="col-nowrap font-mono ${s.delta_ic > 0 ? "text-bull" : s.delta_ic < 0 ? "text-bear" : ""}">${fmtSigned(s.delta_ic, 3)}</td>
          <td class="col-nowrap font-mono">${fmtPctPlain(s.a_win_share, 0)}</td>
          <td class="col-nowrap ${winCls}" style="font-size:11.5px;max-width:180px;overflow:hidden;text-overflow:ellipsis;" title="${winLbl}"><strong>${winLbl}</strong></td>
        </tr>
      `;
    })
    .join("");

  const renderEdgeList = (title, items, side) => `
    <div class="diag-callout-box">
      <div class="diag-callout-title">${escapeHtml(title)}</div>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Ticker</th><th>Sector</th><th>IC A</th><th>IC B</th><th>ΔIC</th></tr></thead>
          <tbody>
            ${
              items.length
                ? items
                    .slice(0, 8)
                    .map(
                      (x) => `
                <tr class="clickable-row" data-action="open-stock" data-ticker="${escapeHtml(x.ticker)}">
                  <td class="col-nowrap"><strong>${escapeHtml(x.ticker)}</strong></td>
                  <td class="col-nowrap" style="font-size:11px;">${escapeHtml(x.sector)}</td>
                  <td class="col-nowrap">${fmtIcCell(x.ic_a)}</td>
                  <td class="col-nowrap">${fmtIcCell(x.ic_b)}</td>
                  <td class="col-nowrap font-mono ${side === "A" ? "text-bull" : "text-info"}">${fmtSigned(side === "A" ? x.delta_ic : -x.delta_ic, 3)}</td>
                </tr>`
                    )
                    .join("")
                : `<tr><td colspan="5" class="text-muted" style="text-align:center;">None</td></tr>`
            }
          </tbody>
        </table>
      </div>
    </div>
  `;

  const winA = compPayload.eval_a
    ? `${compPayload.eval_a.window_start || "?"} → ${compPayload.eval_a.window_end || "?"}`
    : "";
  const winB = compPayload.eval_b
    ? `${compPayload.eval_b.window_start || "?"} → ${compPayload.eval_b.window_end || "?"}`
    : "";
  const windowMismatchHtml = compPayload.window_mismatch
    ? `<div class="diag-caveat-bar" style="margin-top:8px;margin-bottom:8px;">⚠ <strong>Window Mismatch:</strong> Comparing different evaluation windows — <strong>${escapeHtml(c.label_a)}</strong> (${escapeHtml(winA || "unknown")}) vs. <strong>${escapeHtml(c.label_b)}</strong> (${escapeHtml(winB || "unknown")}). Metrics may not be strictly apples-to-apples.</div>`
    : "";

  return `
    ${windowMismatchHtml}
    <div class="ticker-diag-kpi-strip" style="margin-top:8px;">
      <div class="ticker-diag-kpi-card">
        <div class="ticker-diag-kpi-label">Common Qualified Tickers</div>
        <div class="ticker-diag-kpi-val">${c.common_qualified_tickers}</div>
        <div class="ticker-diag-kpi-sub">Horizon ${escapeHtml(c.horizon)} • Min ${c.min_obs} obs</div>
      </div>
      <div class="ticker-diag-kpi-card">
        <div class="ticker-diag-kpi-label">IC Profile Correlation</div>
        <div class="ticker-diag-kpi-val ${corrCls}">${fmtSigned(corr, 2)}</div>
        <div class="ticker-diag-kpi-sub">Lower = stronger ensemble diversity</div>
      </div>
      <div class="ticker-diag-kpi-card">
        <div class="ticker-diag-kpi-label">Model A Mean IC</div>
        <div class="ticker-diag-kpi-val">${fmtSigned(c.mean_ic_a, 3)}</div>
        <div class="ticker-diag-kpi-sub">Wins ${c.a_wins_count} tickers</div>
      </div>
      <div class="ticker-diag-kpi-card">
        <div class="ticker-diag-kpi-label">Model B Mean IC</div>
        <div class="ticker-diag-kpi-val">${fmtSigned(c.mean_ic_b, 3)}</div>
        <div class="ticker-diag-kpi-sub">Wins ${c.b_wins_count} tickers (${c.ties_count} ties)</div>
      </div>
    </div>
    ${
      Array.isArray(c.takeaways) && c.takeaways.length
        ? `<div class="diag-callout-box" style="margin-bottom:10px;"><ul class="diag-callout-list">${c.takeaways.map((t) => `<li>${escapeHtml(t)}</li>`).join("")}</ul></div>`
        : ""
    }
    <div class="table-wrap table-scroll-md">
      <table class="data-table">
        <thead>
          <tr>
            <th>Sector</th>
            <th>Common</th>
            <th>Model A IC</th>
            <th>Model B IC</th>
            <th>ΔIC (A − B)</th>
            <th>A Win Share</th>
            <th>Leader</th>
          </tr>
        </thead>
        <tbody>${sectorRows || `<tr><td colspan="7" class="text-muted" style="text-align:center;">No overlapping sectors.</td></tr>`}</tbody>
      </table>
    </div>
    <div class="compare-edges-grid">
      ${renderEdgeList(`Where ${c.label_a} Beats ${c.label_b}`, c.model_a_edges || [], "A")}
      ${renderEdgeList(`Where ${c.label_b} Beats ${c.label_a}`, c.model_b_edges || [], "B")}
    </div>
  `;
}

export function renderTickerDiagnosticsScatter(rows = null) {
  const canvas = document.getElementById("tickerAccuracyScatterCanvas");
  if (!canvas || !window.StockAppCharts?.renderTickerAccuracyScatterChart) return;
  const effMinObs = diagState.minObs ?? diagState.payload?.min_obs ?? 15;
  const targetRows = rows || getFilteredPresetRows(diagState.payload?.rows || [], effMinObs);
  window.StockAppCharts.renderTickerAccuracyScatterChart(canvas, targetRows, {
    onTickerClick: (ticker) => {
      if (typeof window.__stockAppOpenStockDetail === "function") {
        window.__stockAppOpenStockDetail(ticker);
      }
    },
  });
}

export function renderModelTickerDiagnosticsPane(pane, res) {
  if (!pane) return;
  window.StockAppCharts?.hideChartHoverTooltip?.();
  pane.innerHTML = buildModelTickerDiagnosticsHtml(res);
  if (res && res.available) {
    renderTickerDiagnosticsScatter();
  }
}

export async function handleTickerDiagnosticsEvent(e) {
  const pane = document.getElementById("runTickerAccuracyPane");
  if (!pane || !pane.contains(e.target)) return false;

  const actionEl = e.target.closest("[data-diag-action]");
  const ctrlEl = e.target.closest("[data-diag-control]");
  const targetRunId = diagState.runId || diagState.payload?.run_id || null;

  if (e.type === "click" && actionEl) {
    const act = actionEl.dataset.diagAction;
    if (act === "set-horizon") {
      const h = actionEl.dataset.horizon;
      if (h && targetRunId) {
        diagState.compareResult = null;
        diagState.compareSeq += 1;
        await loadAndRenderModelTickerDiagnostics(targetRunId, { horizon: h });
      }
      return true;
    }
    if (act === "set-cohort-group") {
      diagState.cohortGroup = actionEl.dataset.group || "sector";
      if (diagState.payload) renderModelTickerDiagnosticsPane(pane, diagState.payload);
      return true;
    }
    if (act === "filter-cohort") {
      const gk = actionEl.dataset.groupKey;
      const gv = actionEl.dataset.groupVal;
      if (gk === "sector") {
        diagState.sectorFilter = diagState.sectorFilter === gv ? "all" : gv;
      } else if (gk === "region") {
        diagState.regionFilter = diagState.regionFilter === gv ? "all" : gv;
      } else if (gk === "vol_bucket") {
        diagState.volFilter = diagState.volFilter === gv ? "all" : gv;
      } else if (gk === "universe") {
        diagState.universeFilter = diagState.universeFilter === gv ? "all" : gv;
      }
      if (diagState.payload) renderModelTickerDiagnosticsPane(pane, diagState.payload);
      return true;
    }
    if (act === "set-preset") {
      diagState.preset = actionEl.dataset.preset || "most_accurate";
      if (diagState.payload) renderModelTickerDiagnosticsPane(pane, diagState.payload);
      return true;
    }
    if (act === "clear-filters") {
      diagState.sectorFilter = "all";
      diagState.regionFilter = "all";
      diagState.volFilter = "all";
      diagState.universeFilter = "all";
      diagState.tierFilter = "all";
      diagState.search = "";
      if (diagState.payload) renderModelTickerDiagnosticsPane(pane, diagState.payload);
      return true;
    }
    if (act === "run-compare") {
      const sel = pane.querySelector('[data-diag-control="compare-model-select"]');
      const runB = sel ? sel.value : diagState.compareRunB;
      if (!runB) {
        showToast("Please select a second model or ensemble to compare.", true);
        return true;
      }
      diagState.compareRunB = runB;
      const initialBodyEl = document.getElementById("tickerDiagCompareBody");
      if (initialBodyEl) {
        initialBodyEl.innerHTML = `<div class="text-muted" style="padding:10px;">Comparing ${escapeHtml(targetRunId || "")} vs ${escapeHtml(runB)}...</div>`;
      }
      const seq = ++diagState.compareSeq;
      try {
        const effMinObs = diagState.minObs ?? diagState.payload?.min_obs ?? 15;
        const qs = new URLSearchParams({
          run_a: targetRunId || "",
          run_b: runB,
          horizon: diagState.horizon || "",
          min_obs: String(effMinObs),
        });
        if (diagState.evaluationId) {
          qs.set("eval_id_a", String(diagState.evaluationId));
        }
        const compRes = await apiFetch(`/api/models/compare-tickers?${qs.toString()}`);
        if (seq !== diagState.compareSeq) return true;
        diagState.compareResult = compRes;
        const currentBodyEl = document.getElementById("tickerDiagCompareBody");
        if (currentBodyEl) currentBodyEl.innerHTML = buildModelComparisonHtml(compRes);
      } catch (err) {
        if (seq !== diagState.compareSeq) return true;
        const currentBodyEl = document.getElementById("tickerDiagCompareBody");
        if (currentBodyEl) {
          currentBodyEl.innerHTML = `<div class="text-bear" style="padding:8px;">Comparison failed: ${escapeHtml(err.message)}</div>`;
        }
      }
      return true;
    }
  }

  if (e.type === "change" && ctrlEl) {
    const ctrl = ctrlEl.dataset.diagControl;
    if (ctrl === "eval-select" && targetRunId) {
      diagState.compareResult = null;
      diagState.compareSeq += 1;
      await loadAndRenderModelTickerDiagnostics(targetRunId, {
        evaluationId: Number(ctrlEl.value) || null,
      });
      return true;
    }
    if (ctrl === "min-obs-select" && targetRunId) {
      diagState.compareResult = null;
      diagState.compareSeq += 1;
      await loadAndRenderModelTickerDiagnostics(targetRunId, {
        minObs: Number(ctrlEl.value) || null,
      });
      return true;
    }
    if (ctrl === "sector-filter") {
      diagState.sectorFilter = ctrlEl.value || "all";
      if (diagState.payload) renderModelTickerDiagnosticsPane(pane, diagState.payload);
      return true;
    }
    if (ctrl === "region-filter") {
      diagState.regionFilter = ctrlEl.value || "all";
      if (diagState.payload) renderModelTickerDiagnosticsPane(pane, diagState.payload);
      return true;
    }
    if (ctrl === "tier-filter") {
      diagState.tierFilter = ctrlEl.value || "all";
      if (diagState.payload) renderModelTickerDiagnosticsPane(pane, diagState.payload);
      return true;
    }
    if (ctrl === "compare-model-select") {
      diagState.compareRunB = ctrlEl.value || "";
      return true;
    }
  }

  if (e.type === "input" && ctrlEl && ctrlEl.dataset.diagControl === "search-input") {
    diagState.search = ctrlEl.value || "";
    if (diagState.payload) {
      updateTickerDiagnosticsTableOnly(pane, diagState.payload);
    }
    return true;
  }

  return false;
}

function buildTickerDiagCsvUrl(res) {
  const csvParams = new URLSearchParams();
  if (res.evaluation_id) csvParams.set("evaluation_id", String(res.evaluation_id));
  if (res.horizon) csvParams.set("horizon", String(res.horizon));
  if (res.min_obs) csvParams.set("min_obs", String(res.min_obs));
  if (diagState.sectorFilter && diagState.sectorFilter !== "all") csvParams.set("sector", String(diagState.sectorFilter));
  if (diagState.regionFilter && diagState.regionFilter !== "all") csvParams.set("region", String(diagState.regionFilter));
  if (diagState.tierFilter && diagState.tierFilter !== "all") csvParams.set("tier", String(diagState.tierFilter));
  const q = String(diagState.search || "").trim();
  if (q) csvParams.set("search", q);
  csvParams.set("format", "csv");
  return `/api/models/${encodeURIComponent(res.run_id)}/ticker-diagnostics?${csvParams.toString()}`;
}

function buildTickerDiagRowsHtml(visibleRows) {
  return visibleRows.length
    ? visibleRows
        .map((r) => {
          const safeTicker = escapeHtml(r.ticker);
          const safeName = escapeHtml(r.name || r.ticker);
          const picksStr =
            Number(r.topk_picks || 0) > 0
              ? `${r.topk_picks} (${r.topk_long_picks || 0}L/${r.topk_short_picks || 0}S)`
              : `<span class="text-muted">0</span>`;
          const pickWrStr =
            Number(r.topk_picks || 0) > 0 && isFiniteNumeric(r.topk_win_rate)
              ? `${(Number(r.topk_win_rate) * 100).toFixed(0)}%`
              : "--";
          return `
            <tr class="clickable-row" data-action="open-stock" data-ticker="${safeTicker}">
              <td class="col-nowrap">
                <strong>${safeTicker}</strong>
                <div class="text-muted" style="font-size:10.5px;max-width:140px;overflow:hidden;text-overflow:ellipsis;" title="${safeName}">${safeName}</div>
              </td>
              <td class="col-nowrap" style="font-size:11.5px;">
                ${escapeHtml(r.sector || "Unknown")}
                <div class="text-muted" style="font-size:10.5px;">${escapeHtml(r.region || "AMER")} · ${escapeHtml(String(r.vol_bucket || "mid").toUpperCase())} vol</div>
              </td>
              <td class="col-nowrap font-mono">${r.n_obs} <span class="text-muted" style="font-size:10.5px;">(${isFiniteNumeric(r.n_eff) ? Number(r.n_eff).toFixed(1) : "--"})</span></td>
              <td class="col-nowrap">${fmtIcCell(r.ts_ic_spearman)}</td>
              <td class="col-nowrap">
                ${fmtIcCell(r.ic_shrunk)}
                <div class="text-muted font-mono" style="font-size:10px;">t=${fmtSigned(r.ic_t_stat, 2)}</div>
              </td>
              <td class="col-nowrap font-mono">
                ${fmtPctPlain(r.dir_hit_rate)}
                <div class="text-muted" style="font-size:10px;">Bal ${fmtPctPlain(r.balanced_hit_rate)} · Lift ${fmtPctPlain(r.hit_rate_lift, 1, true)}</div>
              </td>
              <td class="col-nowrap font-mono">${fmtPctPlain(r.sign_bias, 1, true)}</td>
              <td class="col-nowrap font-mono">${fmtPctPlain(r.mae, 2)}</td>
              <td class="col-nowrap font-mono">${fmtPctPlain(r.cov_80)}</td>
              <td class="col-nowrap font-mono">
                ${picksStr}
                <div class="text-muted" style="font-size:10px;">WR ${pickWrStr} · ${fmtSimplePctBadge(r.topk_pnl_contrib)}</div>
              </td>
              <td class="col-nowrap">${renderAccuracyTierBadge(r.accuracy_tier)}</td>
            </tr>
          `;
        })
        .join("")
    : `<tr><td colspan="11" style="text-align:center;padding:16px;" class="text-muted">No tickers match the current filter criteria.</td></tr>`;
}

function updateTickerDiagnosticsTableOnly(pane, res) {
  if (!pane || !res) return;
  const tbody = pane.querySelector?.('[data-diag-el="table-tbody"]');
  if (!tbody) {
    renderModelTickerDiagnosticsPane(pane, res);
    return;
  }
  const allRows = Array.isArray(res.rows) ? res.rows : [];
  const filteredRows = getFilteredPresetRows(allRows, res.min_obs);
  const visibleRows = filteredRows.slice(0, 120);
  tbody.innerHTML = buildTickerDiagRowsHtml(visibleRows);
  const titleEl = pane.querySelector?.('[data-diag-el="table-title"]');
  if (titleEl) {
    titleEl.textContent = `Individual Ticker Diagnostics (${filteredRows.length} matching${filteredRows.length > visibleRows.length ? `, showing top ${visibleRows.length}` : ""})`;
  }
  const csvLink = pane.querySelector?.('[data-diag-el="csv-link"]');
  if (csvLink) {
    csvLink.href = buildTickerDiagCsvUrl(res);
  }
  const resetBtn = pane.querySelector?.('[data-diag-action="clear-filters"]');
  if (resetBtn) {
    const hasActiveFilters = Boolean(
      diagState.sectorFilter !== "all" ||
      diagState.regionFilter !== "all" ||
      diagState.volFilter !== "all" ||
      diagState.universeFilter !== "all" ||
      diagState.tierFilter !== "all" ||
      diagState.search
    );
    resetBtn.classList.toggle("hidden", !hasActiveFilters);
  }
  renderTickerDiagnosticsScatter(filteredRows);
}

export function renderEnsembleTickerDiagnosticsHtml(res) {
  const td = res?.ticker_diagnostics_summary;
  const perH = td?.per_horizon || {};
  const primH = td?.primary_horizon || res?.primary_horizon || Object.keys(perH)[0];
  const hSum = primH ? perH[primH] : null;
  if (!hSum) return "";

  const b = hSum.breadth || {};
  const acc = Array.isArray(hSum.accurate_callouts) ? hSum.accurate_callouts : [];
  const inacc = Array.isArray(hSum.inaccurate_callouts) ? hSum.inaccurate_callouts : [];
  const drags = Array.isArray(hSum.portfolio_drags) ? hSum.portfolio_drags : [];
  const attr = res?.constituent_attribution;

  const attrHtml =
    attr && Array.isArray(attr.takeaways) && attr.takeaways.length
      ? `
        <div class="ticker-diag-section" style="margin-top:10px;margin-bottom:0;">
          <div class="ticker-diag-section-hdr">
            <h4 class="ticker-diag-section-title">Constituent Complementarity (${escapeHtml(attr.label_a)} vs ${escapeHtml(attr.label_b)})</h4>
            <span class="font-mono text-muted" style="font-size:11.5px;">Per-Ticker IC Corr: ${fmtSigned(attr.ic_profile_correlation, 2)}</span>
          </div>
          <ul class="diag-callout-list">${attr.takeaways.map((t) => `<li>${escapeHtml(t)}</li>`).join("")}</ul>
        </div>
      `
      : "";

  return `
    <div class="ticker-diag-section">
      <div class="ticker-diag-section-hdr">
        <h4 class="ticker-diag-section-title">Ensemble Per-Ticker Accuracy Diagnosis (${escapeHtml(primH)})</h4>
        <span class="text-muted font-mono" style="font-size:11.5px;">
          ${b.qualified_tickers ?? 0} qualified • ${fmtPctPlain(b.pct_positive_ic)} IC&gt;0 • ${fmtPctPlain(b.mean_dir_hit_rate)} Dir HR • ${fmtPctPlain(b.mean_cov_80)} 80% Cov
        </span>
      </div>
      <div class="diag-callouts-grid" style="margin-bottom:8px;">
        <div class="diag-callout-box diag-callout-accurate">
          <div class="diag-callout-title text-bull">✓ Accurate Pockets</div>
          ${acc.length ? `<ul class="diag-callout-list">${acc.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>` : `<div class="text-muted" style="font-size:12px;">Balanced across cohorts.</div>`}
        </div>
        <div class="diag-callout-box diag-callout-inaccurate">
          <div class="diag-callout-title text-bear">✕ Inaccurate Pockets &amp; Drags</div>
          ${
            inacc.length
              ? `<ul class="diag-callout-list">${inacc.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>`
              : `<div class="text-muted" style="font-size:12px;">No major blind spots flagged.</div>`
          }
          ${
            drags.length
              ? `<div class="text-muted" style="font-size:11px;margin-top:6px;">Top-K Drags: ${drags.slice(0, 5).map((d) => `<strong>${escapeHtml(d.ticker)}</strong> (${d.topk_picks}x)`).join(", ")}</div>`
              : ""
          }
        </div>
      </div>
      ${attrHtml}
    </div>
  `;
}
