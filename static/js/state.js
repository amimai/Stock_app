/**
 * Global Application State & Network Client for Stock_app.
 */

export const AppState = {
  view: "dashboard", // 'dashboard' | 'stock' | 'model_runs'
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

  // Background active jobs
  activeJobs: [],

  // Model switching & leaderboard state
  availableModels: [],
  activeModelRunId: "default",
  selectedLeaderboardRunId: null,
  selectedLeaderboardRunIds: new Set(), // Set of run IDs selected for ensemble or re-test
  activeLeaderboardMetric: "rolling_3m", // 'rolling_3m' | 'checkpoint'
  selectedModelDetail: null,
  activeModelSubTab: "subtabBenchmark",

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

export function isShortlisted(ticker) {
  if (!ticker) return false;
  return AppState.shortlistTickers.has(String(ticker).toUpperCase());
}

export async function toggleShortlist(ticker, extra = {}) {
  if (!ticker) return false;
  const sym = String(ticker).toUpperCase();
  const currentlyShortlisted = isShortlisted(sym);

  try {
    if (currentlyShortlisted) {
      await apiFetch(`/api/shortlist/${encodeURIComponent(sym)}`, { method: "DELETE" });
      AppState.shortlistTickers.delete(sym);
      AppState.shortlist = AppState.shortlist.filter((x) => (x.ticker || "").toUpperCase() !== sym);
      showToast(`Removed ${sym} from Shortlist`);
    } else {
      const payload = {
        ticker: sym,
        anchor_price: extra.anchor_price !== undefined ? Number(extra.anchor_price) : null,
        source_config_id: extra.source_config_id || AppState.activeModelRunId || "default",
        note: extra.note || "",
        tags: Array.isArray(extra.tags) ? extra.tags : [],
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

    // Update shortlist counter badges
    updateShortlistBadges();
    return !currentlyShortlisted;
  } catch (err) {
    showToast(`Failed to update shortlist for ${sym}: ${err.message}`, true);
    return currentlyShortlisted;
  }
}

export function updateShortlistBadges() {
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
  const headers = {
    "Content-Type": "application/json",
    ...(options.headers || {}),
  };
  const resp = await fetch(url, {
    ...options,
    headers,
  });
  const data = await resp.json();
  if (!resp.ok || !data.ok) {
    throw new Error(data.error || `Request failed (${resp.status})`);
  }
  return data;
}
