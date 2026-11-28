/**
 * Global Application State & Network Client for Stock_app.
 */

export const AppState = {
  view: "dashboard", // 'dashboard' | 'stock' | 'model_runs'
  overview: null,
  parquetTickers: [],
  activeScreenRun: null,
  activeScreenTab: "bullish",
  trackedViewMode: "directional", // 'directional' | 'volatility'
  activeHorizon: "2d", // '1d' | '2d' | '3d' | '5d' | '20d'
  activeInterval: "1d", // '1d' | '1h'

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
