/**
 * Global Application State & Network Client for Stock_app.
 */

export const AppState = {
  view: "dashboard", // 'dashboard' | 'stock' | 'model_runs'
  navigationSeq: 0,
  overview: null,
  parquetTickers: [],
  activeScreenRun: null,
  activeScreenTab: "bullish",
  trackedViewMode: "directional", // 'directional' | 'volatility' | 'cone_sharpe' | 'win_prob'
  activeHorizon: "2d", // '0d' | '1d' | '2d' | '3d' | '5d' | '20d'
  activeInterval: "1d", // '1d' | '1h'

  // Shortlist queue state
  shortlist: [],
  shortlistTickers: new Set(),
  shortlistFilterActive: false,

  // Persistent dashboard filter settings & named presets
  dashboardFiltersHydrated: false,
  dashboardFilterPresets: [],
  activeFilterPresetName: "",
  pendingSavedFilters: null,

  // Background active jobs
  activeJobs: [],

  // Model switching & leaderboard state
  availableModels: [],
  activeModelRunId: "default",
  selectedLeaderboardRunId: null,
  selectedLeaderboardRunIds: new Set(), // Set of run IDs selected for ensemble or re-test
  activeLeaderboardMetric: "rolling_3m", // 'rolling_3m' | 'checkpoint'
  selectedModelDetail: null,

  // Ensemble preview & builder state
  ensemblePreviewResult: null,

  // Model backtest settings & interactive detail graph state
  detailEvalIndex: 0,
  detailChartHorizon: null,
  detailChartTopK: "top5",
  detailChartShowDrawdown: true,

  // Global universe catalog cache
  universesCatalog: null,

  // Selected stock view & rapid review navigation list
  currentStock: null,
  selectedPredictionId: null,
  chartRange: 180,
  chartMode: "candle",
  showAllCones: false,
  coneUnitMode: "price", // 'price' | 'return'
  activeNavigationList: [], // List of tickers for [ and ] stepper
  activeNavigationIndex: -1,
  activeNavigationContext: "tracked", // 'tracked' | 'screen' | 'shortlist'
};

const inFlightShortlistTickers = new Set();

export function isShortlisted(ticker) {
  if (!ticker) return false;
  return AppState.shortlistTickers.has(String(ticker).trim().toUpperCase());
}

export function syncShortlistButtonStates(ticker = null) {
  if (typeof document === "undefined") return;
  const targetSym = ticker ? String(ticker).trim().toUpperCase() : null;

  document.querySelectorAll('[data-action="toggle-shortlist"]').forEach((btn) => {
    const btnSym = String(btn.dataset?.ticker || "").trim().toUpperCase();
    if (!btnSym || (targetSym && btnSym !== targetSym)) return;
    const pinned = isShortlisted(btnSym);
    const label = pinned ? `Remove ${btnSym} from Shortlist` : `Add ${btnSym} to Shortlist`;
    btn.classList.toggle("is-shortlisted", pinned);
    btn.textContent = pinned ? "★" : "☆";
    btn.title = label;
    btn.setAttribute("aria-pressed", pinned ? "true" : "false");
    btn.setAttribute("aria-label", label);
  });

  const curSym = String(AppState.currentStock?.ticker || "").trim().toUpperCase();
  if (curSym && (!targetSym || curSym === targetSym)) {
    const pinned = isShortlisted(curSym);
    const label = pinned ? `Remove ${curSym} from Shortlist` : `Add ${curSym} to Shortlist`;
    const starEl = document.getElementById("detailShortlistStar");
    const toggleBtn = document.getElementById("btnDetailShortlistToggle");
    if (starEl) starEl.textContent = pinned ? "★" : "☆";
    if (toggleBtn) {
      toggleBtn.classList.toggle("is-shortlisted", pinned);
      toggleBtn.title = label;
      toggleBtn.setAttribute("aria-pressed", pinned ? "true" : "false");
      toggleBtn.setAttribute("aria-label", label);
    }
  }
}

function setShortlistButtonsBusy(sym, busy) {
  if (typeof document === "undefined") return;
  document.querySelectorAll('[data-action="toggle-shortlist"]').forEach((btn) => {
    if (String(btn.dataset?.ticker || "").trim().toUpperCase() === sym) {
      btn.disabled = busy;
      btn.setAttribute("aria-busy", busy ? "true" : "false");
    }
  });
  const curSym = String(AppState.currentStock?.ticker || "").trim().toUpperCase();
  if (curSym === sym) {
    const toggleBtn = document.getElementById("btnDetailShortlistToggle");
    if (toggleBtn) {
      toggleBtn.disabled = busy;
      toggleBtn.setAttribute("aria-busy", busy ? "true" : "false");
    }
  }
}

export async function toggleShortlist(ticker, extra = {}) {
  if (!ticker) return false;
  const sym = String(ticker).trim().toUpperCase();
  const currentlyShortlisted = isShortlisted(sym);
  if (inFlightShortlistTickers.has(sym)) return currentlyShortlisted;

  inFlightShortlistTickers.add(sym);
  setShortlistButtonsBusy(sym, true);
  try {
    if (currentlyShortlisted) {
      await apiFetch(`/api/shortlist/${encodeURIComponent(sym)}`, { method: "DELETE" });
      AppState.shortlistTickers.delete(sym);
      AppState.shortlist = AppState.shortlist.filter((x) => (x.ticker || "").toUpperCase() !== sym);
      showToast(`Removed ${sym} from Shortlist`);
    } else {
      const rawAnchor = extra?.anchor_price;
      const parsedAnchor =
        rawAnchor !== null && rawAnchor !== undefined && String(rawAnchor).trim() !== ""
          ? Number(rawAnchor)
          : null;
      const payload = {
        ticker: sym,
        anchor_price: parsedAnchor !== null && Number.isFinite(parsedAnchor) ? parsedAnchor : null,
        source_config_id: extra?.source_config_id || AppState.activeModelRunId || "default",
        note: extra?.note || "",
        tags: Array.isArray(extra?.tags) ? extra.tags : [],
      };
      const res = await apiFetch("/api/shortlist", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      AppState.shortlistTickers.add(sym);
      const item = res.item || { ticker: sym, ...payload, added_at: new Date().toISOString() };
      AppState.shortlist.unshift(item);
      showToast(`★ Added ${sym} to Shortlist`);
    }

    // Update shortlist counter badges and sync all star buttons across views
    updateShortlistBadges();
    syncShortlistButtonStates(sym);
    return !currentlyShortlisted;
  } catch (err) {
    showToast(`Failed to update shortlist for ${sym}: ${err.message}`, true);
    return currentlyShortlisted;
  } finally {
    inFlightShortlistTickers.delete(sym);
    setShortlistButtonsBusy(sym, false);
  }
}

export function updateShortlistBadges() {
  if (typeof document === "undefined") return;
  const count = AppState.shortlistTickers.size;
  document.querySelectorAll(".shortlist-count-badge").forEach((el) => {
    el.textContent = count;
  });
}

export function showToast(msg, isError = false) {
  const container = document.getElementById("toastContainer");
  if (!container) return;
  const el = document.createElement("div");
  el.className = "toast";
  if (isError) el.style.borderLeftColor = "#f43f5e";
  el.textContent = msg;
  container.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

export async function apiFetch(url, options = {}) {
  const customHeaders = options.headers || {};
  const hasContentType = Object.keys(customHeaders).some((k) => k.toLowerCase() === "content-type");
  const headers = {
    ...(options.body !== undefined && !hasContentType ? { "Content-Type": "application/json" } : {}),
    ...customHeaders,
  };
  const resp = await fetch(url, {
    ...options,
    headers,
  });
  if (resp.status === 204) {
    return { ok: true };
  }
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data.ok) {
    const err = new Error(data.error || `Request failed (${resp.status})`);
    err.status = resp.status;
    err.data = data;
    throw err;
  }
  return data;
}
