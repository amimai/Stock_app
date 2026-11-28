/**
 * Screening Inspector View: Active Screen Inspector Panel with dynamic milestone columns,
 * Subtabs (Bullish, Bearish, Volatility, Indexes), and Screener Modal Submission.
 */

import { AppState, apiFetch, showToast } from "../state.js";
import { escapeHtml, formatDate, fmtRetBadge } from "../formatters.js";
import { loadOverview, renderScreeningHistory } from "./dashboard.js";
import { openStockDetail } from "./stock_detail.js";

export async function inspectScreeningRun(runId) {
  try {
    const data = await apiFetch(`/api/screen/${runId}`);
    AppState.activeScreenRun = data.screening_run;
    renderScreeningHistory();
    renderScreenRunInspector();
  } catch (err) {
    showToast("Could not load screening run: " + err.message, true);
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
  const tab = AppState.activeScreenTab || "bullish";
  const rows =
    tab === "bullish"
      ? res.top_bullish || []
      : tab === "bearish"
      ? res.top_bearish || []
      : tab === "volatility"
      ? res.top_volatility || []
      : res.indexes || [];

  // Dynamic milestone discovery
  const milestones =
    Array.isArray(res.milestones) && res.milestones.length
      ? res.milestones.map(Number)
      : Array.isArray(run.milestones) && run.milestones.length
      ? run.milestones.map(Number)
      : rows[0]?.ret_3d_50 !== undefined || rows[0]?.cum3d_ret_50 !== undefined
      ? [1, 2, 3, 5]
      : [1, 2, 5, 20];
  const unit = run.horizon_unit || res.horizon_unit || "d";

  const titleEl = document.getElementById("screenInspectorTitle");
  if (titleEl) {
    titleEl.textContent = `Screening Call #${run.id} — Universe: ${(run.universe || "all").toUpperCase()}`;
  }

  const metaEl = document.getElementById("screenInspectorMeta");
  if (metaEl) {
    metaEl.textContent = `Executed ${formatDate(run.created_at)} • Milestones: ${milestones.join(", ")}${unit} • Screened ${run.total_screened || 0}/${run.total_candidates || 0} instruments in ${run.duration_sec || 0}s`;
  }

  const theadRow = document.getElementById("screenInspectorTheadRow");
  const tbody = document.getElementById("screenInspectorTbody");

  if (tab === "volatility") {
    if (theadRow) {
      const spreadStep = milestones.length > 1 ? milestones[1] : (milestones[0] || 2);
      theadRow.innerHTML = `
        <th>Ticker</th>
        <th>Name</th>
        <th>Last Px</th>
        <th>${spreadStep}${unit} Spread</th>
        <th>Downside (10%)</th>
        <th>Median (50%)</th>
        <th>Upside (90%)</th>
        <th>Action</th>
      `;
    }
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;padding:14px;" class="text-muted">No instruments in this category.</td></tr>`;
      return;
    }
    tbody.innerHTML = rows
      .map((r) => {
        const spreadVal =
          r.volatility_spread !== undefined && r.volatility_spread !== null
            ? (Number(r.volatility_spread) * 100).toFixed(2)
            : "--";
        const p10Str = r.price_10
          ? `$${Number(r.price_10).toFixed(2)} (${fmtRetBadge(r.cum2d_ret_10 ?? r.ret_10)})`
          : "--";
        const p50Str = r.price_50
          ? `$${Number(r.price_50).toFixed(2)} (${fmtRetBadge(r.cum2d_ret_50 ?? r.ret_50)})`
          : "--";
        const p90Str = r.price_90
          ? `$${Number(r.price_90).toFixed(2)} (${fmtRetBadge(r.cum2d_ret_90 ?? r.ret_90)})`
          : "--";
        const safeTicker = escapeHtml(r.ticker);
        const safeName = escapeHtml(r.name || r.ticker || "--");
        return `
        <tr class="clickable-row" data-action="open-stock" data-ticker="${safeTicker}">
          <td class="col-nowrap"><strong>${safeTicker}</strong></td>
          <td class="col-truncate" title="${safeName}">${safeName}</td>
          <td class="col-nowrap">$${Number(r.last_close || 0).toFixed(2)}</td>
          <td class="col-nowrap"><span class="badge badge-volatility font-mono">${spreadVal}% spread</span></td>
          <td class="col-nowrap font-mono">${p10Str}</td>
          <td class="col-nowrap font-mono">${p50Str}</td>
          <td class="col-nowrap font-mono">${p90Str}</td>
          <td class="col-nowrap">
            <div class="row-actions">
              <button class="btn btn-xs active" data-action="open-stock" data-ticker="${safeTicker}">View Cone</button>
            </div>
          </td>
        </tr>`;
      })
      .join("");
  } else {
    // Dynamic Milestone Columns
    if (theadRow) {
      const milestoneColsHtml = milestones
        .map((m) => `<th>${m === 0 ? "T+0 (Close)" : `${m}${unit} (50%)`}</th>`)
        .join("");
      theadRow.innerHTML = `
        <th>Ticker</th>
        <th>Name</th>
        <th>Last Px</th>
        ${milestoneColsHtml}
        <th>80% Range [10%–90%]</th>
        <th>Action</th>
      `;
    }
    if (!rows.length) {
      const totalColSpan = 5 + milestones.length;
      tbody.innerHTML = `<tr><td colspan="${totalColSpan}" style="text-align:center;padding:14px;" class="text-muted">No instruments in this category.</td></tr>`;
      return;
    }

    tbody.innerHTML = rows
      .map((r) => {
        const safeTicker = escapeHtml(r.ticker);
        const safeName = escapeHtml(r.name || r.ticker || "--");

        // Helper to extract predicted return for milestone m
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

        const p10Str = r.price_10 ? `$${Number(r.price_10).toFixed(2)}` : "--";
        const p90Str = r.price_90 ? `$${Number(r.price_90).toFixed(2)}` : "--";

        return `
        <tr class="clickable-row" data-action="open-stock" data-ticker="${safeTicker}">
          <td class="col-nowrap"><strong>${safeTicker}</strong></td>
          <td class="col-truncate" title="${safeName}">${safeName}</td>
          <td class="col-nowrap">$${Number(r.last_close || 0).toFixed(2)}</td>
          ${milestoneCellsHtml}
          <td class="text-muted col-nowrap range-span">${p10Str} – ${p90Str}</td>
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
  const universe = document.getElementById("modalScreenUniverse").value;
  const topN = parseInt(document.getElementById("modalScreenTopN").value || "10", 10);
  const minPrice = parseFloat(document.getElementById("modalScreenMinPrice").value || "5.0");
  const saveAll = Boolean(document.getElementById("modalScreenSaveAll").checked);
  const refreshData = Boolean(document.getElementById("modalScreenRefreshData").checked);
  const modelRun = document.getElementById("modalScreenModel")?.value || null;

  btn.disabled = true;
  btn.textContent = "Screening Universe...";
  try {
    const res = await apiFetch("/api/screen", {
      method: "POST",
      body: JSON.stringify({
        universe,
        top_n: topN,
        min_price: minPrice,
        save_all_screened: saveAll,
        refresh_data: refreshData,
        model_run: modelRun,
      }),
    });
    document.getElementById("screenModal").classList.add("hidden");
    showToast(
      `Screening Call #${res.screening_run.id} completed (${res.screening_run.total_screened} instruments in ${res.screening_run.duration_sec}s)`
    );
    AppState.activeScreenRun = res.screening_run;
    await loadOverview();
    renderScreenRunInspector();
  } catch (err) {
    showToast("Screening error: " + err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Screening Call";
  }
}
