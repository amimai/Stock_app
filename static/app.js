/**
 * Main Frontend Application Controller for Stock_app.
 */

const AppState = {
  view: "dashboard", // 'dashboard' | 'stock' | 'model_runs'
  overview: null,
  parquetTickers: [],
  activeScreenRun: null,
  activeScreenTab: "bullish",
  trackedViewMode: "directional", // 'directional' | 'volatility'
  activeHorizon: "2d", // '1d' | '2d' | '5d' | '20d'

  // Model switching & lineage tracking state
  availableModels: [],
  activeModelRunId: "default",
  selectedLeaderboardRunId: null,
  selectedModelDetail: null,
  activeModelSubTab: "subtabBenchmark",

  // Selected stock view state
  currentStock: null,
  selectedPredictionId: null,
  chartRange: 180,
  chartMode: "candle",
  showAllCones: false,
  coneUnitMode: "price", // 'price' | 'return'
};

function showToast(msg, isError = false) {
  const container = document.getElementById("toastContainer");
  if (!container) return;
  const el = document.createElement("div");
  el.className = "toast";
  if (isError) el.style.borderLeftColor = "#f43f5e";
  el.textContent = msg;
  container.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

async function apiFetch(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await resp.json();
  if (!resp.ok || !data.ok) {
    throw new Error(data.error || `Request failed (${resp.status})`);
  }
  return data;
}

function escapeHtml(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderModelBadge(runId, modelObj = null) {
  if (!runId || runId === "default" || runId === "active") {
    return '<span class="badge badge-model-default" title="Root Default Checkpoint (patchtst_best.pt)">Default</span>';
  }
  const s = String(runId).toLowerCase();
  const safeId = escapeHtml(runId);
  const m = modelObj || (AppState.availableModels || []).find((x) => x.run_id === runId) || null;
  const champRole = m?.champion_role ? ` • ${escapeHtml(m.champion_role)}` : "";

  if (s.includes("17-03-05_15y_20feat_m1235_ic") || s.includes("21-31-58_15y_20feat_m1235_ic")) {
    return `<span class="badge badge-champion" title="Overall Champion (m1235): ${safeId}${champRole}">🏆 m1235 IC Champion</span>`;
  }
  if (s.includes("13-58-28_15y_20feat_m1235_broad_ic")) {
    return `<span class="badge badge-champion" title="Best 1d / Broad K=256 (m1235): ${safeId}${champRole}">★ m1235 Broad K256</span>`;
  }
  if (s.includes("02-07-55_15y_20feat_m1235_deep_ic")) {
    return `<span class="badge badge-champion" title="Best 5d / Deep 8L (m1235): ${safeId}${champRole}">★ m1235 Deep 8L</span>`;
  }
  if (s.includes("16-50-28_15y_20feat_m1235_extended_ic")) {
    return `<span class="badge badge-model-m1235" title="Extended 2L Heads (m1235): ${safeId}${champRole}">m1235 Ext 2L-Head</span>`;
  }
  if (s.includes("19-13-29_15y_20feat_headsync_ic_60ep")) {
    return `<span class="badge badge-champion" title="Best 20d Horizon (m12520): ${safeId}${champRole}">★ m12520 60ep</span>`;
  }
  if (s.includes("v2_deep_broad_ic")) {
    return `<span class="badge badge-model-v2" title="v2 Multi-Scale Skip-Gate 6L (m1235): ${safeId}">v2 Deep Broad 6L</span>`;
  }
  if (s.includes("m1235")) {
    if (s.includes("deep")) {
      return `<span class="badge badge-model-m1235" title="Model Run: ${safeId}">m1235 Deep 8L</span>`;
    }
    if (s.includes("broad")) {
      return `<span class="badge badge-model-m1235" title="Model Run: ${safeId}">m1235 Broad 4L</span>`;
    }
    if (s.includes("extended")) {
      return `<span class="badge badge-model-m1235" title="Model Run: ${safeId}">m1235 Ext 2L</span>`;
    }
    const epMatch = s.match(/_e(\d+)$/);
    const epTag = epMatch ? ` e${epMatch[1]}` : "";
    return `<span class="badge badge-model-m1235" title="Model Run: ${safeId}">m1235 4L${epTag}</span>`;
  }
  if (s.includes("headsync")) {
    const epMatch = s.match(/_(\d+ep|\d+)$/);
    const epTag = epMatch ? ` ${epMatch[1]}` : "";
    return `<span class="badge badge-model-3head" title="Model Run: ${safeId}">20f HeadSync${epTag}</span>`;
  }
  if (s.includes("3head")) {
    return `<span class="badge badge-model-3head" title="Model Run: ${safeId}">3-Head 4L</span>`;
  }
  if (s.includes("1head")) {
    if (s.includes("8l")) {
      return `<span class="badge badge-model-legacy" title="Model Run: ${safeId}">1-Head 8L</span>`;
    }
    return `<span class="badge badge-model-1head" title="Model Run: ${safeId}">1-Head 4L</span>`;
  }
  if (s.includes("8l")) {
    return `<span class="badge badge-model-legacy" title="Model Run: ${safeId}">8L Enc</span>`;
  }
  if (m?.badge_label && m.badge_label !== "Archived") {
    return `<span class="badge badge-model-1head" title="Model Run: ${safeId}">${escapeHtml(m.badge_label)}</span>`;
  }
  const shortId = runId.length > 22 ? runId.slice(0, 10) + "…" + runId.slice(-8) : runId;
  return `<span class="badge badge-model-1head" title="Model Run: ${safeId}">${escapeHtml(shortId)}</span>`;
}

function getHorizonMetrics(item, horizon = "2d") {
  const sum = item?.latest_summary || item?.summary || item || {};
  const horizons = sum.horizons || {};
  const basePx = Number(item?.latest_anchor_close ?? item?.anchor_close ?? item?.last_close ?? 0);

  if (horizons[horizon]) {
    const h = horizons[horizon];
    const logRet = h.ret_50;
    const medPct = logRet !== null && logRet !== undefined && !isNaN(logRet)
      ? Math.round((Math.exp(Number(logRet)) - 1) * 1000000) / 10000
      : null;
    const sp = h.spread_80 ?? (h.ret_90 !== undefined && h.ret_10 !== undefined ? Number(h.ret_90) - Number(h.ret_10) : null);
    const spreadPct = sp !== null && sp !== undefined && !isNaN(sp)
      ? Math.round(Number(sp) * 1000000) / 10000
      : null;
    return {
      ret_50: h.ret_50,
      ret_10: h.ret_10,
      ret_90: h.ret_90,
      price_10: h.price_10,
      price_50: h.price_50,
      price_90: h.price_90,
      medPct,
      spreadPct,
      skew: h.skew,
    };
  }

  const calcMedPct = (lr) =>
    lr !== null && lr !== undefined && !isNaN(lr)
      ? Math.round((Math.exp(Number(lr)) - 1) * 1000000) / 10000
      : null;

  const calcSpreadPct = (sp, r10, r90) => {
    let val = sp;
    if ((val === null || val === undefined || isNaN(val)) && r90 !== null && r90 !== undefined && r10 !== null && r10 !== undefined) {
      val = Number(r90) - Number(r10);
    }
    return val !== null && val !== undefined && !isNaN(val)
      ? Math.round(Number(val) * 1000000) / 10000
      : null;
  };

  const calcPx = (px, lr) => {
    if (px !== null && px !== undefined && !isNaN(px) && Number(px) > 0) return Number(px);
    if (basePx > 0 && lr !== null && lr !== undefined && !isNaN(lr)) {
      return Math.round(basePx * Math.exp(Number(lr)) * 10000) / 10000;
    }
    return null;
  };

  if (horizon === "1d") {
    const r50 = sum.day1_ret_50 ?? sum.ret_1d_50 ?? null;
    const r10 = sum.day1_ret_10 ?? sum.ret_1d_10 ?? null;
    const r90 = sum.day1_ret_90 ?? sum.ret_1d_90 ?? null;
    return {
      ret_50: r50,
      ret_10: r10,
      ret_90: r90,
      price_10: calcPx(sum.price_1d_10, r10),
      price_50: calcPx(sum.day1_price_50 ?? sum.price_1d_50, r50),
      price_90: calcPx(sum.price_1d_90, r90),
      medPct: calcMedPct(r50),
      spreadPct: calcSpreadPct(sum.volatility_spread_1d ?? sum.spread_1d, r10, r90),
      skew: sum.skew_1d ?? null,
    };
  } else if (horizon === "3d") {
    const r50 = sum.cum3d_ret_50 ?? sum.ret_3d_50 ?? null;
    const r10 = sum.cum3d_ret_10 ?? sum.ret_3d_10 ?? null;
    const r90 = sum.cum3d_ret_90 ?? sum.ret_3d_90 ?? null;
    return {
      ret_50: r50,
      ret_10: r10,
      ret_90: r90,
      price_10: calcPx(sum.price_3d_10, r10),
      price_50: calcPx(sum.price_3d_50, r50),
      price_90: calcPx(sum.price_3d_90, r90),
      medPct: calcMedPct(r50),
      spreadPct: calcSpreadPct(sum.volatility_spread_3d ?? sum.spread_3d, r10, r90),
      skew: sum.skew_3d ?? null,
    };
  } else if (horizon === "5d") {
    const r50 = sum.cum5d_ret_50 ?? sum.ret_5d_50 ?? null;
    const r10 = sum.cum5d_ret_10 ?? sum.ret_5d_10 ?? null;
    const r90 = sum.cum5d_ret_90 ?? sum.ret_5d_90 ?? null;
    return {
      ret_50: r50,
      ret_10: r10,
      ret_90: r90,
      price_10: calcPx(sum.price_5d_10, r10),
      price_50: calcPx(sum.price_5d_50, r50),
      price_90: calcPx(sum.price_5d_90, r90),
      medPct: calcMedPct(r50),
      spreadPct: calcSpreadPct(sum.volatility_spread_5d ?? sum.spread_5d, r10, r90),
      skew: sum.skew_5d ?? null,
    };
  } else if (horizon === "20d") {
    const r50 = sum.cum20d_ret_50 ?? sum.ret_20d_50 ?? null;
    const r10 = sum.cum20d_ret_10 ?? sum.ret_20d_10 ?? null;
    const r90 = sum.cum20d_ret_90 ?? sum.ret_20d_90 ?? null;
    return {
      ret_50: r50,
      ret_10: r10,
      ret_90: r90,
      price_10: calcPx(sum.price_20d_10, r10),
      price_50: calcPx(sum.price_20d_50, r50),
      price_90: calcPx(sum.price_20d_90, r90),
      medPct: calcMedPct(r50),
      spreadPct: calcSpreadPct(sum.volatility_spread_20d ?? sum.spread_20d, r10, r90),
      skew: sum.skew_20d ?? null,
    };
  }

  // Default to 2d:
  const r50 = sum.cum2d_ret_50 ?? sum.ret_2d_50 ?? null;
  const r10 = sum.cum2d_ret_10 ?? sum.ret_2d_10 ?? null;
  const r90 = sum.cum2d_ret_90 ?? sum.ret_2d_90 ?? null;
  return {
    ret_50: r50,
    ret_10: r10,
    ret_90: r90,
    price_10: calcPx(sum.price_2d_10 ?? sum.price_10, r10),
    price_50: calcPx(sum.price_2d_50 ?? sum.price_50, r50),
    price_90: calcPx(sum.price_2d_90 ?? sum.price_90, r90),
    medPct: calcMedPct(r50),
    spreadPct: get2dSpreadPct(item),
    skew: sum.skew_2d ?? null,
  };
}

function fmtSimplePctBadge(fracVal) {
  if (fracVal === null || fracVal === undefined || isNaN(fracVal)) {
    return '<span class="text-muted">--</span>';
  }
  const pct = Number(fracVal) * 100;
  const cls = pct >= 0 ? "text-bull" : "text-bear";
  const sign = pct >= 0 ? "+" : "";
  return `<span class="${cls}">${sign}${pct.toFixed(2)}%</span>`;
}

function fmtRetBadge(logRet) {
  if (logRet === null || logRet === undefined || isNaN(logRet)) {
    return '<span class="text-muted">--</span>';
  }
  const pct = (Math.exp(Number(logRet)) - 1) * 100;
  const cls = pct >= 0 ? "text-bull" : "text-bear";
  const sign = pct >= 0 ? "+" : "";
  return `<span class="${cls}">${sign}${pct.toFixed(2)}%</span>`;
}

function fmtPct(logRet, signed = true) {
  if (logRet === null || logRet === undefined || isNaN(logRet)) {
    return "--";
  }
  const pct = (Math.exp(Number(logRet)) - 1) * 100;
  const sign = pct >= 0 ? "+" : "";
  return signed ? `${sign}${pct.toFixed(2)}%` : `${pct.toFixed(2)}%`;
}

function get2dSpreadPct(item) {
  const sum = item?.latest_summary || {};
  let sp = sum.volatility_spread_2d;
  if (sp === null || sp === undefined || isNaN(sp)) {
    if (sum.cum2d_ret_90 !== undefined && sum.cum2d_ret_10 !== undefined) {
      sp = Number(sum.cum2d_ret_90) - Number(sum.cum2d_ret_10);
    } else {
      return null;
    }
  }
  return Math.round(Number(sp) * 100 * 10000) / 10000;
}

function formatDate(val) {
  if (!val) return "--";
  const s = String(val).trim();
  if (s.length >= 10 && /^\d{4}-\d{2}-\d{2}/.test(s)) {
    return s.slice(0, 10);
  }
  const d = new Date(val);
  if (!isNaN(d.getTime())) {
    const yyyy = d.getFullYear();
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const dd = String(d.getDate()).padStart(2, "0");
    return `${yyyy}-${mm}-${dd}`;
  }
  return s.slice(0, 10);
}

function renderCategoryBadges(source, screenCat) {
  const html = [];
  if (source === "manual") {
    html.push('<span class="badge badge-manual">Manual Prediction</span>');
  } else {
    const cats = (screenCat || "screen").split(",");
    cats.forEach((c) => {
      const clean = c.trim().toLowerCase();
      if (clean === "bullish") html.push('<span class="badge badge-bullish">Bullish Hit</span>');
      else if (clean === "bearish") html.push('<span class="badge badge-bearish">Bearish Hit</span>');
      else if (clean === "volatility") html.push('<span class="badge badge-volatility">Volatility Play</span>');
      else if (clean === "index") html.push('<span class="badge badge-index">Index</span>');
      else html.push(`<span class="badge badge-universe">${escapeHtml(clean)}</span>`);
    });
  }
  return html.join(" ");
}

/* ==================== DASHBOARD LOADING & RENDERING ==================== */

async function loadOverview() {
  try {
    const sourceFilter = document.getElementById("predHistorySourceSelect")?.value || "all";
    const modelFilter = document.getElementById("trackedModelFilterSelect")?.value || "all";
    const data = await apiFetch(`/api/overview?source=${encodeURIComponent(sourceFilter)}&model_run=${encodeURIComponent(modelFilter)}`);
    AppState.overview = data;
    renderDashboardOverview();
  } catch (err) {
    showToast("Failed loading overview: " + err.message, true);
  }
}

function renderDashboardOverview() {
  const ov = AppState.overview;
  if (!ov) return;

  const st = ov.status || {};
  const counts = ov.counts || st.db_counts || {};
  const mod = st.model || {};

  document.getElementById("systemStatusLine").textContent =
    `ML_stock Connected • ${st.parquet_ticker_count || 0} Parquet Tickers • Model: ${(mod.model_type || "patchtst").toUpperCase()} (${(mod.device || "cpu").toUpperCase()})`;

  document.getElementById("kpiTrackedStocks").textContent = counts.tracked_stocks ?? 0;
  document.getElementById("kpiManualPreds").textContent = counts.manual_predictions ?? 0;
  document.getElementById("kpiTotalPredsSub").textContent =
    `${counts.total_predictions ?? 0} total stored cones (manual + screen)`;
  document.getElementById("kpiScreenRuns").textContent = counts.screening_runs ?? 0;
  document.getElementById("kpiScreenHitsSub").textContent =
    `${counts.screen_hit_predictions ?? 0} stored screen hit predictions`;
  document.getElementById("kpiParquetCount").textContent = st.parquet_ticker_count ?? 0;
  document.getElementById("kpiModelArchSub").textContent = mod.milestones
    ? `Milestones: ${mod.milestones.join(", ")}d | ${mod.quantiles?.length || 7} Quantiles`
    : "PatchTST Checkpoint Ready";

  populateTrackedFilterDropdowns();
  renderTrackedStocksTable();
  renderScreeningHistory();
  renderPredictionHistory();
}

function get2dMedianPct(item) {
  const sum = item?.latest_summary || {};
  const logRet = sum.cum2d_ret_50;
  if (logRet === null || logRet === undefined || isNaN(logRet)) {
    return null;
  }
  const pct = (Math.exp(Number(logRet)) - 1) * 100;
  return Math.round(pct * 10000) / 10000;
}

function populateTrackedFilterDropdowns() {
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
      optsHtml += `<option value="${sec}">${sec}</option>`;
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
        optsHtml += `<option value="cat:${cat}">${label} Hits</option>`;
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
      optsHtml += `<option value="${d}">${d}</option>`;
    });

    anchorSelect.innerHTML = optsHtml;
    if (Array.from(anchorSelect.options).some((o) => o.value === currentVal)) {
      anchorSelect.value = currentVal;
    } else {
      anchorSelect.value = "all";
    }
  }
}

function setTrackedHorizon(horizon) {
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

function setTrackedViewMode(mode) {
  AppState.trackedViewMode = mode;
  const btnDir = document.getElementById("btnModeDirectional");
  const btnVol = document.getElementById("btnModeVolatility");
  const thMetric = document.getElementById("thTrackedMetricTitle");
  const thRange = document.getElementById("thTrackedRangeTitle");
  const colFilterSelect = document.getElementById("filterTracked2dRange");
  const sortSelect = document.getElementById("filterTracked2dSort");
  const minInput = document.getElementById("filterTracked2dMin");
  const maxInput = document.getElementById("filterTracked2dMax");
  const customRow = document.getElementById("filterTracked2dCustomRow");
  const curHorizon = AppState.activeHorizon || "2d";

  if (mode === "volatility") {
    btnDir?.classList.remove("active");
    btnVol?.classList.add("active");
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
  } else {
    btnDir?.classList.add("active");
    btnVol?.classList.remove("active");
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

function toggleSort2d() {
  const sortSelect = document.getElementById("filterTracked2dSort");
  const cur = sortSelect?.value || "none";
  let next = "desc";
  if (cur === "desc") next = "asc";
  else if (cur === "asc") next = "none";
  else next = "desc";

  if (sortSelect) sortSelect.value = next;
  renderTrackedStocksTable();
}

function clearTrackedTableFilters() {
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

  renderTrackedStocksTable();
}

function renderTrackedStocksTable() {
  const tbody = document.getElementById("trackedStocksTbody");
  if (!tbody || !AppState.overview) return;

  const allStocks = AppState.overview.tracked_stocks || [];
  const isVolMode = AppState.trackedViewMode === "volatility";
  const curHorizon = AppState.activeHorizon || "2d";

  const thMetric = document.getElementById("thTrackedMetricTitle");
  if (thMetric) {
    thMetric.textContent = isVolMode ? `${curHorizon} Volatility Spread` : `${curHorizon} Median (50%)`;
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

  if (isVolMode) {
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

  const list = allStocks.filter((item) => {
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
      const hMetrics = getHorizonMetrics(item, curHorizon);
      const val = isVolMode ? hMetrics.spreadPct : hMetrics.medPct;
      if (val === null) return false;
      if (minBound !== null && val < minBound) return false;
      if (maxBound !== null && val > maxBound) return false;
    }

    return true;
  });

  // Sort by Metric (Median in directional mode, Spread in volatility mode)
  const sort2d = document.getElementById("filterTracked2dSort")?.value || "none";
  if (sort2d === "desc") {
    list.sort((a, b) => {
      const hA = getHorizonMetrics(a, curHorizon);
      const hB = getHorizonMetrics(b, curHorizon);
      const vA = isVolMode ? hA.spreadPct : hA.medPct;
      const vB = isVolMode ? hB.spreadPct : hB.medPct;
      if (vA === null && vB === null) return 0;
      if (vA === null) return 1;
      if (vB === null) return -1;
      return vB - vA;
    });
  } else if (sort2d === "asc") {
    list.sort((a, b) => {
      const hA = getHorizonMetrics(a, curHorizon);
      const hB = getHorizonMetrics(b, curHorizon);
      const vA = isVolMode ? hA.spreadPct : hA.medPct;
      const vB = isVolMode ? hB.spreadPct : hB.medPct;
      if (vA === null && vB === null) return 0;
      if (vA === null) return 1;
      if (vB === null) return -1;
      return vA - vB;
    });
  }

  // Update sort indicator icon in header
  const sortIcon = document.getElementById("sortIndicator2d");
  if (sortIcon) {
    if (sort2d === "desc") {
      sortIcon.textContent = "▼";
      sortIcon.title = isVolMode ? `Sorted: Widest ${curHorizon} Spread First` : `Sorted: Highest ${curHorizon} Return First`;
    } else if (sort2d === "asc") {
      sortIcon.textContent = "▲";
      sortIcon.title = isVolMode ? `Sorted: Narrowest ${curHorizon} Spread First` : `Sorted: Lowest ${curHorizon} Return First`;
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

  if (!list.length) {
    tbody.innerHTML = `
      <tr>
        <td colspan="10" style="text-align:center; padding: 24px;" class="text-muted">
          No tracked stocks match the current filters.
          <button type="button" class="btn btn-xs btn-secondary" style="margin-left:8px;" onclick="clearTrackedTableFilters()">Reset Filters</button>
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
      const predId = item.latest_prediction_id ? Number(item.latest_prediction_id) : "null";

      let metricCell = "";
      let rangeCell = "";

      if (isVolMode) {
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
      } else {
        const skewStr = hMetrics.skew ? `<span class="skew-indicator" title="Upside/Downside Skew Ratio">${Number(hMetrics.skew).toFixed(2)}x</span>` : "";
        metricCell = `<div class="col-nowrap">${fmtRetBadge(hMetrics.ret_50)}${skewStr}</div>`;
        rangeCell = `<span class="text-muted range-span font-mono">${p10} – ${p90}</span>`;
      }

      return `
        <tr class="clickable-row" onclick="openStockDetail('${safeTicker}', ${predId})">
          <td>
            <div class="ticker-cell">
              <span class="ticker-symbol">${safeTicker}</span>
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
          <td onclick="event.stopPropagation()">
            <div class="action-cell">
              <button class="btn btn-xs active" onclick="openStockDetail('${safeTicker}', ${predId})">Chart &amp; Cones</button>
              <button class="btn btn-xs" onclick="quickRunPrediction('${safeTicker}')">Predict</button>
            </div>
          </td>
        </tr>`;
    })
    .join("");
}

async function searchParquetMemory() {
  const q = document.getElementById("parquetSearchInput")?.value || "";
  const universe = document.getElementById("parquetUniverseSelect")?.value || "all";
  try {
    const data = await apiFetch(
      `/api/parquet/search?q=${encodeURIComponent(q)}&universe=${encodeURIComponent(universe)}&limit=120`
    );
    AppState.parquetTickers = data.tickers || [];
    renderParquetTable();
  } catch (err) {
    showToast("Parquet search error: " + err.message, true);
  }
}

function renderParquetTable() {
  const tbody = document.getElementById("parquetSearchTbody");
  if (!tbody) return;
  const rows = AppState.parquetTickers || [];
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;padding:18px;" class="text-muted">No matching tickers found in Parquet memory.</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map(
      (r) => {
        const safeTicker = escapeHtml(r.ticker);
        const safeName = escapeHtml(r.name || "--");
        const safeSector = escapeHtml(r.sector || "--");
        const safeUniverse = escapeHtml(r.universe || "--");
        return `
      <tr class="clickable-row" onclick="openStockDetail('${safeTicker}')">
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
        <td class="col-nowrap" onclick="event.stopPropagation()">
          <div class="row-actions">
            <button class="btn btn-xs active" onclick="openStockDetail('${safeTicker}')">View Chart</button>
            <button class="btn btn-xs" onclick="quickRunPrediction('${safeTicker}')">Run Prediction</button>
          </div>
        </td>
      </tr>`;
      }
    )
    .join("");
}

/* ==================== CALL HISTORIES (SCREENING & PREDICTIONS) ==================== */

function renderScreeningHistory() {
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
        .map((x) => `${x.ticker} (${fmtRetBadge(x.cum2d_ret_50)})`)
        .join(", ");
      const bearPrev = (run.top_bearish_preview || [])
        .map((x) => `${x.ticker} (${fmtRetBadge(x.cum2d_ret_50)})`)
        .join(", ");
      const isAct = AppState.activeScreenRun && AppState.activeScreenRun.id === run.id;
      return `
        <div class="screen-history-card ${isAct ? "active" : ""}" onclick="inspectScreeningRun(${run.id})">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
            <div>
              <strong>Screen #${run.id}</strong>
              <span class="badge badge-universe">${run.universe.toUpperCase()}</span>
              ${renderModelBadge(run.run_id)}
              <span class="text-muted" style="font-size:11.5px;">Top ${run.top_n} • Min $${Number(run.min_price).toFixed(2)} • ${run.total_screened} screened (${run.duration_sec}s)</span>
            </div>
            <span class="text-muted" style="font-size:11px;">${formatDate(run.created_at)}</span>
          </div>
          <div style="font-size:11.5px; margin-top:4px;">
            <span class="text-bull">Bullish:</span> ${bullPrev || "--"} &nbsp;|&nbsp;
            <span class="text-bear">Bearish:</span> ${bearPrev || "--"}
          </div>
        </div>`;
    })
    .join("");
}

async function inspectScreeningRun(runId) {
  try {
    const data = await apiFetch(`/api/screen/${runId}`);
    AppState.activeScreenRun = data.screening_run;
    renderScreeningHistory();
    renderScreenRunInspector();
  } catch (err) {
    showToast("Could not load screening run: " + err.message, true);
  }
}

function renderScreenRunInspector() {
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

  const milestones =
    Array.isArray(res.milestones) && res.milestones.length
      ? res.milestones.map(Number)
      : rows[0]?.ret_3d_50 !== undefined || rows[0]?.cum3d_ret_50 !== undefined
      ? [1, 2, 3, 5]
      : [1, 2, 5, 20];
  const isM1235 = milestones.includes(3) && !milestones.includes(20);

  document.getElementById("screenInspectorTitle").textContent =
    `Screening Call #${run.id} — Universe: ${run.universe.toUpperCase()}`;
  document.getElementById("screenInspectorMeta").textContent =
    `Executed ${formatDate(run.created_at)} • Milestones: ${milestones.join(", ")}d • Screened ${run.total_screened}/${run.total_candidates} instruments in ${run.duration_sec}s`;

  const theadRow = document.getElementById("screenInspectorTheadRow");
  const tbody = document.getElementById("screenInspectorTbody");

  if (tab === "volatility") {
    if (theadRow) {
      theadRow.innerHTML = `
        <th>Ticker</th>
        <th>Name</th>
        <th>Last Px</th>
        <th>2-Day Spread</th>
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
          ? `$${Number(r.price_10).toFixed(2)} (${fmtRetBadge(r.cum2d_ret_10)})`
          : "--";
        const p50Str = r.price_50
          ? `$${Number(r.price_50).toFixed(2)} (${fmtRetBadge(r.cum2d_ret_50)})`
          : "--";
        const p90Str = r.price_90
          ? `$${Number(r.price_90).toFixed(2)} (${fmtRetBadge(r.cum2d_ret_90)})`
          : "--";
        const safeTicker = escapeHtml(r.ticker);
        const safeName = escapeHtml(r.name || r.ticker || "--");
        return `
        <tr class="clickable-row" onclick="openStockDetail('${safeTicker}')">
          <td class="col-nowrap"><strong>${safeTicker}</strong></td>
          <td class="col-truncate" title="${safeName}">${safeName}</td>
          <td class="col-nowrap">$${Number(r.last_close || 0).toFixed(2)}</td>
          <td class="col-nowrap"><span class="badge badge-volatility font-mono">${spreadVal}% spread</span></td>
          <td class="col-nowrap font-mono">${p10Str}</td>
          <td class="col-nowrap font-mono">${p50Str}</td>
          <td class="col-nowrap font-mono">${p90Str}</td>
          <td class="col-nowrap" onclick="event.stopPropagation()">
            <div class="row-actions">
              <button class="btn btn-xs active" onclick="openStockDetail('${safeTicker}')">View Cone</button>
            </div>
          </td>
        </tr>`;
      })
      .join("");
  } else {
    if (theadRow) {
      theadRow.innerHTML = isM1235
        ? `
        <th>Ticker</th>
        <th>Name</th>
        <th>Last Px</th>
        <th>1d (50%)</th>
        <th>2d (50%)</th>
        <th>3d (50%)</th>
        <th>5d (50%)</th>
        <th>80% Range [10%–90%]</th>
        <th>Action</th>
      `
        : `
        <th>Ticker</th>
        <th>Name</th>
        <th>Last Px</th>
        <th>1d (50%)</th>
        <th>2d (50%)</th>
        <th>5d (50%)</th>
        <th>80% Range [10%–90%]</th>
        <th>20d (50%)</th>
        <th>Action</th>
      `;
    }
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="9" style="text-align:center;padding:14px;" class="text-muted">No instruments in this category.</td></tr>`;
      return;
    }
    tbody.innerHTML = rows
      .map((r) => {
        const safeTicker = escapeHtml(r.ticker);
        const safeName = escapeHtml(r.name || r.ticker || "--");
        const r1d = r.day1_ret_50 ?? r.ret_1d_50;
        const r2d = r.cum2d_ret_50 ?? r.ret_2d_50;
        const r3d = r.cum3d_ret_50 ?? r.ret_3d_50;
        const r5d = r.cum5d_ret_50 ?? r.ret_5d_50;
        const r20d = milestones.includes(20) ? (r.ret_20d_50 ?? r.cum20d_ret_50) : null;
        return `
        <tr class="clickable-row" onclick="openStockDetail('${safeTicker}')">
          <td class="col-nowrap"><strong>${safeTicker}</strong></td>
          <td class="col-truncate" title="${safeName}">${safeName}</td>
          <td class="col-nowrap">$${Number(r.last_close || 0).toFixed(2)}</td>
          <td class="col-nowrap">${fmtRetBadge(r1d)}</td>
          <td class="col-nowrap">${fmtRetBadge(r2d)}</td>
          ${
            isM1235
              ? `<td class="col-nowrap">${fmtRetBadge(r3d)}</td>
                 <td class="col-nowrap">${fmtRetBadge(r5d)}</td>
                 <td class="text-muted col-nowrap range-span">$${Number(r.price_10 || 0).toFixed(2)} – $${Number(r.price_90 || 0).toFixed(2)}</td>`
              : `<td class="col-nowrap">${fmtRetBadge(r5d)}</td>
                 <td class="text-muted col-nowrap range-span">$${Number(r.price_10 || 0).toFixed(2)} – $${Number(r.price_90 || 0).toFixed(2)}</td>
                 <td class="col-nowrap">${fmtRetBadge(r20d)}</td>`
          }
          <td class="col-nowrap" onclick="event.stopPropagation()">
            <div class="row-actions">
              <button class="btn btn-xs active" onclick="openStockDetail('${safeTicker}')">View Cone</button>
            </div>
          </td>
        </tr>`;
      })
      .join("");
  }
}

function renderPredictionHistory() {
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
        <tr class="clickable-row" onclick="openStockDetail('${safeTicker}', ${predId})">
          <td class="text-muted col-nowrap">${formatDate(p.created_at)}</td>
          <td class="col-nowrap"><strong>${safeTicker}</strong></td>
          <td class="col-nowrap">${renderModelBadge(p.run_id)}</td>
          <td>${renderCategoryBadges(p.source, p.screen_category)}</td>
          <td class="col-nowrap">${formatDate(p.anchor_date)}</td>
          <td class="col-nowrap">$${Number(p.anchor_close).toFixed(2)}</td>
          <td class="col-nowrap">${fmtRetBadge(r2d)}</td>
          <td class="col-nowrap">${longCellHtml}</td>
          <td class="col-nowrap" onclick="event.stopPropagation()">
            <div class="row-actions">
              <button class="btn btn-xs active" onclick="openStockDetail('${safeTicker}', ${predId})">Overlay</button>
            </div>
          </td>
        </tr>`;
    })
    .join("");
}

/* ==================== STOCK DETAIL VIEW & PREDICTION SIDE MENU ==================== */

let stockDetailRequestSeq = 0;

async function openStockDetail(ticker, preferredPredId = null) {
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

    document.getElementById("dashboardView").classList.add("hidden");
    document.getElementById("stockDetailView").classList.remove("hidden");
    renderStockDetailView();
  } catch (err) {
    if (seq !== stockDetailRequestSeq) return;
    showToast(`Failed loading stock ${sym}: ` + err.message, true);
  }
}

function getSelectedPrediction() {
  const st = AppState.currentStock;
  if (!st || !st.predictions) return null;
  return st.predictions.find((p) => p.id === AppState.selectedPredictionId) || null;
}

function renderStockDetailView() {
  const st = AppState.currentStock;
  if (!st) return;

  document.getElementById("detailTickerTitle").textContent = st.ticker;
  document.getElementById("detailUniverseBadge").textContent = st.universe || "custom";
  document.getElementById("detailSectorBadge").textContent = st.sector || "Equities";
  document.getElementById("detailCompanyName").textContent = st.name || st.ticker;

  if (st.latest_bar) {
    document.getElementById("detailLatestPrice").textContent =
      "$" + Number(st.latest_bar.close).toFixed(2);
    document.getElementById("detailLatestDate").textContent =
      `Last bar: ${formatDate(st.latest_bar?.date)} (${st.bars.length} bars loaded)`;
    const chgEl = document.getElementById("detailLatestChange");
    if (st.day_change_pct !== null && st.day_change_pct !== undefined) {
      const pct = st.day_change_pct * 100;
      chgEl.className = "stock-latest-change " + (pct >= 0 ? "text-bull" : "text-bear");
      chgEl.textContent = (pct >= 0 ? "+" : "") + pct.toFixed(2) + "% (1d)";
    } else {
      chgEl.textContent = "";
    }
  }

  renderStockPredictionsSideMenu();
  renderStockChartsAndMilestones();
}

function renderStockPredictionsSideMenu() {
  const st = AppState.currentStock;
  const menu = document.getElementById("stockPredictionsMenu");
  const badge = document.getElementById("stockPredCountBadge");
  if (!st || !menu) return;

  const preds = st.predictions || [];
  badge.textContent = preds.length;

  if (!preds.length) {
    menu.innerHTML = `
      <div class="text-muted" style="padding:18px;text-align:center;">
        No stored predictions for <strong>${st.ticker}</strong> yet.<br/><br/>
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
      const elapsedStr =
        real.elapsed_trading_days > 0
          ? `${real.elapsed_trading_days}d elapsed (${fmtRetBadge(real.latest_return_since_anchor)} actual)`
          : "Live / Latest Bar (0d elapsed)";

      const r1d = sum.day1_ret_50 ?? h["1d"]?.ret_50;
      const r2d = sum.cum2d_ret_50 ?? h["2d"]?.ret_50;
      const r3d = sum.cum3d_ret_50 ?? h["3d"]?.ret_50;
      const r5d = sum.cum5d_ret_50 ?? h["5d"]?.ret_50;
      const r20d = sum.cum20d_ret_50 ?? h["20d"]?.ret_50;
      const has3d = r3d !== null && r3d !== undefined && !isNaN(r3d);
      const has20d = r20d !== null && r20d !== undefined && !isNaN(r20d);

      let horizonGridHtml = "";
      if (has3d && !has20d) {
        horizonGridHtml = `
          <div>1d Med: ${fmtRetBadge(r1d)}</div>
          <div>2d Med: ${fmtRetBadge(r2d)}</div>
          <div>3d Med: ${fmtRetBadge(r3d)}</div>
          <div>5d Med: ${fmtRetBadge(r5d)}</div>
        `;
      } else if (has20d) {
        horizonGridHtml = `
          <div>2d Med: ${fmtRetBadge(r2d)}</div>
          <div>20d Med: ${fmtRetBadge(r20d)}</div>
          ${r5d !== null && r5d !== undefined ? `<div>1d Med: ${fmtRetBadge(r1d)}</div><div>5d Med: ${fmtRetBadge(r5d)}</div>` : ""}
        `;
      } else {
        horizonGridHtml = `
          <div>2d Med: ${fmtRetBadge(r2d)}</div>
          <div>5d Med: ${fmtRetBadge(r5d)}</div>
        `;
      }

      return `
        <div class="pred-menu-item ${isSelected ? "active" : ""}" onclick="selectStockPrediction(${p.id})">
          <div class="pred-item-top">
            <span class="pred-item-anchor">Anchor: ${formatDate(p.anchor_date)}</span>
            <div style="display:flex;align-items:center;gap:4px;">
              ${renderModelBadge(p.run_id)}
              ${renderCategoryBadges(p.source, p.screen_category)}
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

function selectStockPrediction(predId) {
  AppState.selectedPredictionId = Number(predId);
  renderStockPredictionsSideMenu();
  renderStockChartsAndMilestones();
}

function renderStockChartsAndMilestones() {
  const st = AppState.currentStock;
  if (!st) return;
  const activePred = getSelectedPrediction();

  const mCanvas = document.getElementById("marketChartCanvas");
  window.StockAppCharts.renderMarketOverlayChart(mCanvas, {
    bars: st.bars || [],
    rangeLimit: AppState.chartRange,
    chartMode: AppState.chartMode,
    activePrediction: activePred,
    allPredictions: st.predictions || [],
    showAllCones: AppState.showAllCones,
  });

  const cCanvas = document.getElementById("coneChartCanvas");
  window.StockAppCharts.renderFocusedConeChart(cCanvas, activePred, AppState.coneUnitMode);

  // Update subtitles & milestone comparison table
  const mSub = document.getElementById("marketChartSubtitle");
  const cSub = document.getElementById("coneChartSubtitle");
  const tbody = document.getElementById("milestoneEvalTbody");

  if (!activePred) {
    mSub.textContent = "Showing historical market chart. Run or select a prediction to overlay probability bands.";
    cSub.textContent = "No prediction selected.";
    tbody.innerHTML = `<tr><td colspan="9" style="text-align:center;padding:16px;" class="text-muted">Run or select a prediction to inspect milestone quantile bands and realized accuracy.</td></tr>`;
    return;
  }

  mSub.textContent = `Overlaying Prediction #${activePred.id} (Anchor Date: ${formatDate(activePred.anchor_date)} @ $${Number(activePred.anchor_close).toFixed(2)}) onto ${st.ticker} market price chart.`;
  cSub.textContent = `Point-in-Time Probability Cone made on ${formatDate(activePred.anchor_date)} ($${Number(activePred.anchor_close).toFixed(2)}) vs. actual ${st.ticker} price performance (${activePred.realized?.elapsed_trading_days || 0} trading days elapsed).`;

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

      return `
        <tr>
          <td class="col-nowrap"><strong>Day +${m.horizon_days}</strong></td>
          <td class="col-nowrap">${formatDate(m.target_date)}</td>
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

/* ==================== PREDICTION, SCREENING & CACHE ACTIONS ==================== */

async function quickRunPrediction(ticker) {
  if (!ticker) return;
  showToast(`Running PatchTST prediction for ${ticker}...`);
  try {
    const res = await apiFetch("/api/predict", {
      method: "POST",
      body: JSON.stringify({ ticker, num_samples: 1 }),
    });
    showToast(`Saved prediction #${res.prediction.id} for ${ticker}`);
    await loadOverview();
    await openStockDetail(ticker, res.prediction.id);
  } catch (err) {
    showToast(`Prediction failed for ${ticker}: ` + err.message, true);
  }
}

async function runDetailStockPrediction() {
  const st = AppState.currentStock;
  if (!st) return;
  const btn = document.getElementById("btnRunStockPredictNow");
  const rawDate = document.getElementById("detailAsOfDate")?.value?.trim() || "";
  let asOfDate = null;
  if (rawDate) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(rawDate)) {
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
      }),
    });
    showToast(
      `Prediction #${res.prediction.id} stored for ${st.ticker} (Anchor: ${formatDate(res.prediction.anchor_date)})`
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

async function refreshCurrentStockCache() {
  const st = AppState.currentStock;
  if (!st) return;
  const btn = document.getElementById("btnRefreshStockCache");
  btn.disabled = true;
  btn.textContent = "Updating via data_loader.py...";
  try {
    const res = await apiFetch("/api/cache/refresh", {
      method: "POST",
      body: JSON.stringify({ tickers: [st.ticker], force_refresh: false }),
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

async function submitScreenModal() {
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

async function submitPredictModal() {
  const btn = document.getElementById("btnSubmitPredictModal");
  const ticker = document.getElementById("modalPredictTicker").value.trim().toUpperCase();
  const rawDate = document.getElementById("modalPredictAsOfDate")?.value?.trim() || "";
  let asOfDate = null;
  if (rawDate) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(rawDate)) {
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

/* ==================== INITIALIZATION & EVENT LISTENERS ==================== */

function setupDateInputWrappers() {
  document.querySelectorAll(".date-input-wrap").forEach((wrap) => {
    const textInput = wrap.querySelector(".date-picker-text");
    const nativeInput = wrap.querySelector(".date-picker-native-overlay");
    const btn = wrap.querySelector(".btn-calendar-trigger");
    if (!textInput) return;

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

/* ==================== VIEW SWITCHING & MODEL RUNS EXPLORER ==================== */

function showView(viewName) {
  AppState.view = viewName;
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
  } else if (viewName === "stock") {
    stockView?.classList.remove("hidden");
  }
}

async function loadModels() {
  try {
    const res = await apiFetch("/api/models");
    AppState.availableModels = res.models || [];
    AppState.activeModelRunId = res.active_run_id || "default";

    const fmtModelOptionLabel = (m) => {
      const actMark = m.run_id === AppState.activeModelRunId ? " (Active)" : "";
      const rolePrefix = m.champion_role ? `★ ${m.champion_role} — ` : "";
      const msStr = Array.isArray(m.milestones) && m.milestones.length ? ` [${m.milestones.join(",")}d]` : "";
      const icStr = m.test_ic !== null && m.test_ic !== undefined && Number(m.test_ic) !== 0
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
        .map((m) => `<option value="${escapeHtml(m.run_id)}" ${m.run_id === AppState.activeModelRunId ? "selected" : ""}>${escapeHtml(fmtModelOptionLabel(m))}</option>`)
        .join("");
    }

    // Populate modal & detail dropdowns
    const screenSel = document.getElementById("modalScreenModel");
    const predSel = document.getElementById("modalPredictModel");
    const detailSel = document.getElementById("detailModelSelect");

    const modalOpts = AppState.availableModels
      .map((m) => `<option value="${escapeHtml(m.run_id)}" ${m.run_id === AppState.activeModelRunId ? "selected" : ""}>${escapeHtml(fmtModelOptionLabel(m))}</option>`)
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

function populateModelFilterDropdowns() {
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

async function selectActiveModel(runId, promoteToRoot = false) {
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
  const h1 = btHorizons["1d"];
  const h2 = btHorizons["2d"];
  const h5 = btHorizons["5d"];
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
  const excSub = exc2 !== null && exc2 !== undefined
    ? `<div class="text-muted" style="font-size:10.5px;">Alpha: ${(Number(exc2) >= 0 ? "+" : "") + (Number(exc2) * 100).toFixed(1)}%</div>`
    : "";
  return `<div class="col-nowrap">${parts.join(" • ")}${excSub}</div>`;
}

function inferModelMilestones(m, sum = null) {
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

function renderModelRunsView() {
  const tbody = document.getElementById("modelRunsLeaderboardTbody");
  if (!tbody) return;
  const models = AppState.availableModels || [];
  if (!models.length) {
    tbody.innerHTML = '<tr><td colspan="15" style="text-align:center;padding:24px;" class="text-muted">No model runs found in ML_stock/checkpoints.</td></tr>';
    return;
  }

  // Find lowest test_score (> 0) and highest test_ic (> 0)
  let bestScore = Infinity;
  let bestIc = -Infinity;
  models.forEach((m) => {
    if (m.test_score !== null && m.test_score !== undefined && !isNaN(m.test_score) && Number(m.test_score) > 0.0 && Number(m.test_score) < bestScore) {
      bestScore = Number(m.test_score);
    }
    if (m.test_ic !== null && m.test_ic !== undefined && !isNaN(m.test_ic) && Number(m.test_ic) > 0.0 && Number(m.test_ic) > bestIc) {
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
      const isBestScore = m.test_score !== null && m.test_score !== undefined && !isNaN(m.test_score) && Number(m.test_score) > 0.0 && Number(m.test_score) <= bestScore;
      const isBestIc = m.test_ic !== null && m.test_ic !== undefined && !isNaN(m.test_ic) && Number(m.test_ic) > 0.0 && Number(m.test_ic) >= bestIc - 1e-5;

      const safeRunId = escapeHtml(m.run_id);
      const safeTag = escapeHtml(m.run_tag || m.run_id);
      const safeModelType = escapeHtml(m.model_type || "market_query");
      const featCount = m.num_features || (safeRunId.includes("20feat") || safeRunId.includes("m1235") ? 20 : safeRunId.includes("12-32-43") || safeRunId.includes("16-27-52") ? 10 : 16);
      const ctxSize = m.market_context_size ? ` • K=${m.market_context_size}` : (safeRunId.includes("broad") ? " • K=256" : "");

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
      const isValFallback = (m.test_score === null || m.test_score === undefined) && m.val_score !== null && m.val_score !== undefined;
      const scoreStr = scoreVal !== null && scoreVal !== undefined
        ? (isBestScore && !isValFallback
            ? `<span class="metric-pill-best">${scoreVal} ★</span>`
            : `<span class="metric-pill-val">${scoreVal}${isValFallback ? ' <span class="text-muted" style="font-size:10px;">(val)</span>' : ""}</span>`)
        : "--";
      const maeStr = m.test_mae !== null && m.test_mae !== undefined ? `${(Number(m.test_mae) * 100).toFixed(2)}%` : "--";
      const hitVal = m.test_dir_acc ?? m.val_dir_acc;
      const hitStr = hitVal !== null && hitVal !== undefined ? `${(Number(hitVal) * 100).toFixed(1)}%` : "--";
      const icVal = m.test_ic ?? m.val_ic;
      const icStr = icVal !== null && icVal !== undefined && Number(icVal) !== 0
        ? (isBestIc && m.test_ic !== null && m.test_ic !== undefined
            ? `<span class="metric-pill-best">${Number(icVal) >= 0 ? "+" : ""}${Number(icVal).toFixed(3)} ★</span>`
            : `${Number(icVal) >= 0 ? "+" : ""}${Number(icVal).toFixed(3)}`)
        : "--";
      const covStr = m.test_cov80 !== null && m.test_cov80 !== undefined && Number(m.test_cov80) > 0 ? `${(Number(m.test_cov80) * 100).toFixed(1)}%` : "--";
      const calibMaeStr = m.test_calib_mae !== null && m.test_calib_mae !== undefined && Number(m.test_calib_mae) > 0 ? `${(Number(m.test_calib_mae) * 100).toFixed(2)}%` : "--";
      const durStr = m.duration_sec !== null && m.duration_sec !== undefined && Number(m.duration_sec) > 0 ? `${(Number(m.duration_sec) / 3600).toFixed(1)}h` : "--";
      const btPreviewHtml = getModelBacktestPreviewHtml(m);

      return `
        <tr class="${isSelected ? "selected-run-row" : ""}" onclick="inspectModelRun('${safeRunId}')">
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
          <td class="col-nowrap" onclick="event.stopPropagation()">
            <button class="btn btn-xs ${isActive ? "btn-secondary" : "btn-primary"}" onclick="selectActiveModel('${safeRunId}')">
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

async function inspectModelRun(runId, reRenderTable = true) {
  if (!runId) return;
  const seq = ++inspectModelRequestSeq;
  AppState.selectedLeaderboardRunId = runId;

  if (reRenderTable) {
    const rows = document.querySelectorAll(".runs-leaderboard-table tbody tr");
    rows.forEach((r) => {
      r.classList.toggle("selected-run-row", r.textContent.includes(runId));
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

function buildBacktestSectionHtml(data, sum, metrics) {
  const bt = metrics.backtest || sum.backtest || data.backtest || null;
  const perHorizon = metrics.per_horizon || sum.per_horizon || {};
  const btHorizons = bt?.horizons || {};
  const hp = sum.training_hyperparameters || {};
  const npzMeta = data.test_predictions_summary || sum.test_predictions_summary || null;

  const horizonOrder = ["1d", "2d", "3d", "5d", "10d", "20d"];
  const activeHKeys = horizonOrder.filter(
    (k) => btHorizons[k] !== undefined || (perHorizon[k] && perHorizon[k].backtest_actual_return !== undefined)
  );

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

  const h1Data = btHorizons["1d"] || perHorizon["1d"] || {};
  const h2Data = btHorizons["2d"] || perHorizon["2d"] || {};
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
      const mDays = parseInt(hKey, 10) || 1;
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
          <td class="col-nowrap"><strong>${hKey} Horizon</strong> ${isBestRow ? '<span class="badge badge-champion">Best Return</span>' : ""}</td>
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

function renderRunSubtabs(data) {
  const sum = data.summary || {};
  const metrics = sum.test_evaluation || sum.test_metrics || {};
  const perHorizon = metrics.per_horizon || sum.per_horizon || {};
  const btHorizons = (metrics.backtest || sum.backtest || {}).horizons || {};

  // 1. Per-Horizon Test Benchmark + Backtest Columns
  const bTbody = document.getElementById("runBenchmarkTbody");
  if (bTbody) {
    const candidateHorizons = ["1d", "2d", "3d", "5d", "10d", "20d"];
    const presentHorizons = candidateHorizons.filter(
      (hKey) =>
        perHorizon[hKey] !== undefined ||
        metrics[`test_${hKey}_mae`] !== undefined ||
        metrics[`${hKey}_mae`] !== undefined
    );
    const horizons = [...presentHorizons, "Aggregate"];
    const rows = [];

    horizons.forEach((hKey, idx) => {
      const prefix = hKey === "Aggregate" ? "test" : `test_${hKey}`;
      const isAgg = hKey === "Aggregate";
      const hObj = isAgg ? {} : (perHorizon[hKey] || {});
      const btObj = isAgg ? {} : (btHorizons[hKey] || {});
      const hNum = idx + 1;

      const mae = isAgg
        ? (metrics.test_mae ?? metrics.mae_median ?? metrics.mae)
        : (hObj.mae ?? metrics[`${prefix}_mae`] ?? metrics[`${hKey}_mae`] ?? metrics[`mae_h${hNum}`]);
      const rmse = isAgg
        ? (metrics.test_rmse ?? metrics.rmse)
        : (hObj.rmse ?? metrics[`${prefix}_rmse`] ?? metrics[`${hKey}_rmse`] ?? metrics[`rmse_h${hNum}`]);
      const pinball = isAgg
        ? (metrics.test_pinball ?? metrics.pinball_loss ?? metrics.test_loss ?? metrics.combined_score)
        : (hObj.pinball ?? metrics[`${prefix}_pinball`] ?? metrics[`${hKey}_pinball`] ?? metrics[`pinball_h${hNum}`]);
      const dirAcc = isAgg
        ? (metrics.test_dir_acc ?? metrics.directional_accuracy ?? metrics.dir_acc)
        : (hObj.dir_acc ?? metrics[`${prefix}_dir_acc`] ?? metrics[`${hKey}_dir_acc`] ?? metrics[`dir_acc_h${hNum}`]);
      const ic = isAgg
        ? (metrics.test_ic ?? metrics.ic_median ?? metrics.ic)
        : (hObj.ic ?? metrics[`${prefix}_ic`] ?? metrics[`${hKey}_ic`] ?? metrics[`ic_h${hNum}`]);
      const cov80 = isAgg
        ? (metrics.test_cov80 ?? metrics.coverage_80pct_band ?? metrics.cov80)
        : (hObj.coverage_80 ?? metrics[`${prefix}_cov80`] ?? metrics[`${hKey}_cov80`] ?? metrics[`coverage_h${hNum}`]);
      const width80 = isAgg
        ? (metrics.test_width80 ?? metrics.mean_interval_width ?? metrics.mean_interval_width_80pct ?? metrics.width80)
        : (hObj.width_80 ?? metrics[`${prefix}_width80`] ?? metrics[`${hKey}_width80`] ?? metrics[`width_h${hNum}`]);

      const btActual = isAgg
        ? null
        : (btObj.actual_return ?? hObj.backtest_actual_return ?? metrics[`backtest_actual_return_h${hNum}`]);
      const btExcess = isAgg
        ? null
        : (btObj.excess_return ?? hObj.backtest_excess_return ?? metrics[`backtest_excess_return_h${hNum}`]);
      const btWin = isAgg
        ? null
        : (btObj.win_rate ?? hObj.backtest_win_rate ?? metrics[`backtest_win_rate_h${hNum}`]);

      if (mae !== undefined || dirAcc !== undefined || ic !== undefined || cov80 !== undefined || pinball !== undefined) {
        rows.push(`
          <tr class="${isAgg ? "selected-run-row" : ""}">
            <td class="col-nowrap"><strong>${isAgg ? "Aggregate (Overall)" : hKey}</strong></td>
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
      bTbody.innerHTML = '<tr><td colspan="11" style="text-align:center;padding:16px;" class="text-muted">No test benchmark metrics found in this model checkpoint.</td></tr>';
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
      cTbody.innerHTML = '<tr><td colspan="6" style="text-align:center;padding:16px;" class="text-muted">No calibration tiers recorded for this run.</td></tr>';
    }
  }

  // Per-Horizon Calibration Table
  const phCalibWrap = document.getElementById("runPerHorizonCalibrationWrap");
  if (phCalibWrap) {
    const phKeys = ["1d", "2d", "3d", "5d", "10d", "20d"].filter((k) => perHorizon[k] !== undefined);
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
              <td class="col-nowrap"><strong>${k} Horizon</strong></td>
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
      const rangeStr = projRange.length === 2 ? `[${Number(projRange[0]).toFixed(5)} – ${Number(projRange[1]).toFixed(5)}]` : "";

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
      hTbody.innerHTML = '<tr><td colspan="10" style="text-align:center;padding:16px;" class="text-muted">No history.csv available for this run.</td></tr>';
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
    const numFeatures = arch.num_features ?? hp.num_features ?? modelObj?.num_features ?? (String(data.run_id || "").includes("20feat") || String(data.run_id || "").includes("m1235") ? 20 : 16);
    const patchLen = arch.patch_len ?? hp.patch_len ?? 8;
    const stride = arch.stride ?? hp.stride ?? 4;
    const dModel = arch.d_model ?? hp.d_model ?? 64;
    const numLayers = arch.num_layers ?? hp.num_layers ?? 4;
    const nhead = arch.nhead ?? arch.n_heads ?? hp.nhead ?? hp.n_heads ?? 4;
    const marketLayers = arch.market_layers ?? hp.market_layers ?? 4;
    const marketContext = arch.market_context_size ?? hp.market_context_size ?? modelObj?.market_context_size ?? (String(data.run_id || "").includes("broad") ? 256 : 128);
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
      { label: "Input Feature Channels", val: `${numFeatures} features (${numFeatures === 20 ? "16 Isolated + 4 Cross-Sectional" : "Isolated"})` },
      { label: "Encoder Layers (Target)", val: `${numLayers} layers (d_model=${dModel}, nhead=${nhead})` },
      { label: "Market Layers (Context)", val: `${marketLayers} layers (Context K=${marketContext})` },
      { label: "Decoupled 3-Head Config", val: headDesc },
      { label: "Multi-Scale & Channel Attn", val: `Multi-Scale: ${arch.multi_scale !== false ? "Fine (4/2) + Coarse (16/8)" : `Single (${patchLen}/${stride})`} • ChanAttn: ${arch.channel_attention !== false ? "On" : "Off"}` },
      { label: "Sequence Lookback Length", val: `${seqLen} trading days` },
      { label: "Checkpoint Selection Metric", val: ckptMetric },
      { label: "Loss Multi-Term Weights", val: `Dir=${hp.direction_weight ?? 0.25}, IC=${hp.weight_ic ?? 0.03}, Cone=${hp.weight_cone ?? 0.10} (Slack=${hp.cone_slack ?? 0.08})` },
      { label: "Optimizer & LR Schedule", val: `AdamW (lr=${lr}, wd=${weightDecay}, long_scale=${hp.long_anchor_lr_scale ?? 0.7})` },
      { label: "EMA & Out-of-Sample Split", val: `EMA=${hp.use_ema !== false ? (hp.ema_decay ?? 0.995) : "Off"} • Test: ${hp.test_start || "2026-07-01"} → ${hp.test_end || "2026-10-02"}` },
      { label: "Hardware & Peak VRAM", val: `${sum.device_name || "GPU"}${sum.peak_vram_mb ? ` (${Number(sum.peak_vram_mb).toFixed(0)} MB)` : ""}` },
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

window.addEventListener("DOMContentLoaded", async () => {
  setupDateInputWrappers();
  await loadModels();
  await loadOverview();
  searchParquetMemory();

  // Navigation & View switching
  document.getElementById("navHomeBtn")?.addEventListener("click", () => showView("dashboard"));
  document.getElementById("btnNavDashboard")?.addEventListener("click", () => showView("dashboard"));
  document.getElementById("btnNavModelRuns")?.addEventListener("click", () => showView("model_runs"));
  document.getElementById("btnBackToDashboard")?.addEventListener("click", () => showView("dashboard"));

  // Topbar model selector
  document.getElementById("globalModelSelect")?.addEventListener("change", (e) => {
    selectActiveModel(e.target.value);
  });

  // Model Runs Explorer Controls
  document.getElementById("btnRefreshModelsList")?.addEventListener("click", loadModels);
  document.getElementById("btnActivateSelectedModel")?.addEventListener("click", () => {
    const promote = Boolean(document.getElementById("chkPromoteToRoot")?.checked);
    selectActiveModel(AppState.selectedLeaderboardRunId, promote);
  });

  // Model detail subtabs
  document.querySelectorAll("#modelDetailPanel .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#modelDetailPanel .tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll("#modelDetailPanel .tab-pane").forEach((p) => p.classList.add("hidden"));
      btn.classList.add("active");
      const targetId = btn.dataset.modeltab;
      if (targetId) {
        document.getElementById(targetId)?.classList.remove("hidden");
      }
    });
  });

  // Horizon Switcher Pills on Tracked Stocks Table
  document.querySelectorAll("#trackedHorizonToggle button").forEach((btn) => {
    btn.addEventListener("click", () => {
      setTrackedHorizon(btn.dataset.horizon);
    });
  });

  // Analysis Mode Toggles (Directional vs Volatility)
  document.getElementById("btnModeDirectional")?.addEventListener("click", () => setTrackedViewMode("directional"));
  document.getElementById("btnModeVolatility")?.addEventListener("click", () => setTrackedViewMode("volatility"));

  // Tracked stocks column filtering
  document.getElementById("filterTrackedTicker")?.addEventListener("input", renderTrackedStocksTable);
  document.getElementById("filterTrackedName")?.addEventListener("input", renderTrackedStocksTable);
  document.getElementById("filterTrackedSector")?.addEventListener("change", renderTrackedStocksTable);
  document.getElementById("filterTrackedPredsHits")?.addEventListener("change", renderTrackedStocksTable);
  document.getElementById("filterTrackedAnchorDate")?.addEventListener("change", renderTrackedStocksTable);

  // Model filter sync
  const trackedModelSel = document.getElementById("trackedModelFilterSelect");
  const filterModelSel = document.getElementById("filterTrackedModel");

  trackedModelSel?.addEventListener("change", (e) => {
    if (filterModelSel) filterModelSel.value = e.target.value;
    loadOverview();
  });
  filterModelSel?.addEventListener("change", (e) => {
    if (trackedModelSel) trackedModelSel.value = e.target.value;
    loadOverview();
  });

  document.getElementById("filterTracked2dRange")?.addEventListener("change", (e) => {
    const customRow = document.getElementById("filterTracked2dCustomRow");
    if (e.target.value === "custom") {
      if (customRow) customRow.style.display = "flex";
      document.getElementById("filterTracked2dMin")?.focus();
    } else {
      if (customRow) customRow.style.display = "none";
    }
    renderTrackedStocksTable();
  });

  document.getElementById("filterTracked2dMin")?.addEventListener("input", () => {
    const rangeSelect = document.getElementById("filterTracked2dRange");
    if (rangeSelect && rangeSelect.value !== "custom") {
      rangeSelect.value = "custom";
      const customRow = document.getElementById("filterTracked2dCustomRow");
      if (customRow) customRow.style.display = "flex";
    }
    renderTrackedStocksTable();
  });

  document.getElementById("filterTracked2dMax")?.addEventListener("input", () => {
    const rangeSelect = document.getElementById("filterTracked2dRange");
    if (rangeSelect && rangeSelect.value !== "custom") {
      rangeSelect.value = "custom";
      const customRow = document.getElementById("filterTracked2dCustomRow");
      if (customRow) customRow.style.display = "flex";
    }
    renderTrackedStocksTable();
  });

  document.getElementById("filterTracked2dSort")?.addEventListener("change", renderTrackedStocksTable);
  document.getElementById("thTracked2dMedian")?.addEventListener("click", toggleSort2d);
  document.getElementById("btnClearTrackedFilters")?.addEventListener("click", clearTrackedTableFilters);

  // Tracked stocks legacy/topbar controls
  document.getElementById("trackedFilterSelect")?.addEventListener("change", renderTrackedStocksTable);
  document.getElementById("trackedSearchInput")?.addEventListener("input", renderTrackedStocksTable);

  // Parquet explorer filtering
  document.getElementById("btnParquetSearch")?.addEventListener("click", searchParquetMemory);
  document.getElementById("parquetUniverseSelect")?.addEventListener("change", searchParquetMemory);
  document.getElementById("parquetSearchInput")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") searchParquetMemory();
  });

  // Global search bar dropdown
  const globalInput = document.getElementById("globalSearchInput");
  const globalDrop = document.getElementById("globalSearchDropdown");
  let searchTimer = null;
  let globalSearchRequestSeq = 0;
  globalInput?.addEventListener("input", () => {
    clearTimeout(searchTimer);
    const q = globalInput.value.trim();
    if (!q) {
      globalDrop.classList.add("hidden");
      return;
    }
    searchTimer = setTimeout(async () => {
      const seq = ++globalSearchRequestSeq;
      try {
        const res = await apiFetch(`/api/parquet/search?q=${encodeURIComponent(q)}&limit=12`);
        if (seq !== globalSearchRequestSeq) return;
        const items = res.tickers || [];
        if (!items.length) {
          globalDrop.innerHTML = `<div class="search-item text-muted">No cached Parquet match for "${escapeHtml(q)}" — click "+ Run Stock Prediction" to fetch &amp; predict.</div>`;
        } else {
          globalDrop.innerHTML = items
            .map(
              (it) => {
                const safeTicker = escapeHtml(it.ticker);
                const safeName = escapeHtml(it.name || "");
                const safeUniverse = escapeHtml(it.universe || "");
                return `
              <div class="search-item" onclick="document.getElementById('globalSearchDropdown').classList.add('hidden'); openStockDetail('${safeTicker}')">
                <div><strong>${safeTicker}</strong> — ${safeName} <span class="badge badge-universe">${safeUniverse}</span></div>
                <div>${it.total_predictions > 0 ? `<span class="badge badge-manual">${Number(it.total_predictions)} preds</span>` : '<span class="text-muted">View Chart</span>'}</div>
              </div>`;
              }
            )
            .join("");
        }
        globalDrop.classList.remove("hidden");
      } catch (_) {}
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

  document.getElementById("predHistorySourceSelect")?.addEventListener("change", loadOverview);
  document.getElementById("predHistoryModelSelect")?.addEventListener("change", renderPredictionHistory);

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

  // Stock Detail Controls
  document.getElementById("btnRunStockPredictNow")?.addEventListener("click", runDetailStockPrediction);
  document.getElementById("btnRefreshStockCache")?.addEventListener("click", refreshCurrentStockCache);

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
  document.getElementById("btnOpenScreenModal")?.addEventListener("click", () => screenModal.classList.remove("hidden"));
  document.getElementById("btnQuickRunScreen")?.addEventListener("click", () => screenModal.classList.remove("hidden"));
  document.getElementById("btnCloseScreenModal")?.addEventListener("click", () => screenModal.classList.add("hidden"));
  document.getElementById("btnCancelScreenModal")?.addEventListener("click", () => screenModal.classList.add("hidden"));
  document.getElementById("btnSubmitScreenModal")?.addEventListener("click", submitScreenModal);

  const predictModal = document.getElementById("predictModal");
  document.getElementById("btnOpenPredictModal")?.addEventListener("click", () => {
    if (AppState.view === "stock" && AppState.currentStock) {
      document.getElementById("modalPredictTicker").value = AppState.currentStock.ticker;
    }
    predictModal.classList.remove("hidden");
  });
  document.getElementById("btnClosePredictModal")?.addEventListener("click", () => predictModal.classList.add("hidden"));
  document.getElementById("btnCancelPredictModal")?.addEventListener("click", () => predictModal.classList.add("hidden"));
  document.getElementById("btnSubmitPredictModal")?.addEventListener("click", submitPredictModal);

  window.addEventListener("resize", () => {
    if (AppState.view === "stock") {
      renderStockChartsAndMilestones();
    }
  });
});

