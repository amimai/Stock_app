import { escapeHtml } from "./formatters.js";

/**
 * Interactive Strategy & Mode Tooltips for Stock_app.
 * Renders floating, viewport-clamped strategy guidance cards (position: fixed, z-index: 2000).
 */

export const STRATEGY_TOOLTIPS = {
  // ==================== RANKING MODES ====================
  mode_q50: {
    title: "Directional Median Return (q50)",
    formula: "Score = r_50 = Quantile(0.50)",
    strategy: [
      "Entry: Enter long when r_50 > +0.50% (or short if r_50 < -0.50%).",
      "Horizon / Holding: Hold for specified milestone (e.g. 1d–5d) in staggered 1/m tranches.",
      "Stop-Loss: Set dynamic cone stop at q10 price floor (or q25 for tighter risk).",
      "Target: Scale out 50% at q75 price, remainder trailing to q90 upper cone."
    ],
    caveat: "Prefers raw expected magnitude. May select wide-variance names; best combined with liquidity filters."
  },
  mode_cone_sharpe: {
    title: "Cone Sharpe Ratio (Expected Return / Cone Width)",
    formula: "Cone Sharpe = r_50 / (r_90 - r_10 + ε)",
    strategy: [
      "Entry: Top decile Cone Sharpe (> 0.35) gives high return per unit of forecast dispersion.",
      "Horizon / Holding: Target 2d to 5d holding period with systematic tranche rebalancing.",
      "Stop-Loss: Place protective stop just beneath q25 core band.",
      "Target: Exit on reaching q75 median upper quartile or time horizon expiration."
    ],
    caveat: "Strongest all-weather metric. Filters out noisy binary events and wide uncertainty tails."
  },
  mode_win_prob: {
    title: "Piecewise-Linear Win Probability P(Return > 0)",
    formula: "P(r > 0) via CDF interpolation across [q05 .. q95]",
    strategy: [
      "Entry: Require P(r > 0) ≥ 65% for directional swing entries.",
      "Horizon / Holding: 1d to 3d swing trades; ideal for high-hit-rate systematic alpha strategies.",
      "Stop-Loss: Exit if live price breaks below q10 or if subsequent pass drops P(r > 0) < 50%.",
      "Target: First target at q50; runner up to q90."
    ],
    caveat: "Focuses on sign accuracy rather than tail magnitude. Avoids large drawdown risk."
  },
  mode_convexity: {
    title: "Convexity / Asymmetric Upside Ratio",
    formula: "Convexity = (r_90 - r_50) / (r_50 - r_10 + ε)",
    strategy: [
      "Entry: Screen for Convexity > 1.40 where upside tail heavily exceeds downside risk.",
      "Horizon / Holding: Hold 3d to 5d to allow right-tail breakout momentum to materialize.",
      "Stop-Loss: Tight stop at q25; downside is statistically constrained.",
      "Target: Full target at q90 tail expansion."
    ],
    caveat: "Ideal for catalyst drift and options long straddles/calls. May have lower raw hit rate but high payoff ratio."
  },
  mode_volatility: {
    title: "Volatility Expansion Spread (q90 - q10)",
    formula: "Spread = r_90 - r_10 (80% Forecast Dispersion)",
    strategy: [
      "Entry: High spread (> 6%) indicates imminent regime shift or explosive breakout.",
      "Horizon / Holding: 1d to 2d holding window or straddle/strangle option pricing.",
      "Stop-Loss: Use trailing volatility ATR stop outside the 90% band.",
      "Target: Target band extremes (q10 or q90) on sudden gap fills."
    ],
    caveat: "Non-directional. Highlights stocks pricing substantial uncertainty or impending news."
  },
  mode_intraday_0d: {
    title: "0d Intraday Session Close (T+0)",
    formula: "r_0d = Predicted return from live anchor bar to regular session close (16:00 ET)",
    strategy: [
      "Entry: Execute within first 2 hours of trading when 0d predicted drift exceeds intraday spread.",
      "Horizon / Holding: Same-day exit strictly before 15:55 ET; zero overnight gap risk.",
      "Stop-Loss: Fixed 0.75x ATR stop or breach of 0d q10 price floor.",
      "Target: Profit-take at 0d q75 or VWAP benchmark."
    ],
    caveat: "Requires live hourly/dual model or realigned daily anchor. Sensitive to intraday order flow."
  },

  // ==================== SCREENING FILTERS & SIGNALS ====================
  multipass_consensus: {
    title: "Multi-Pass Sub-Cohort Screening Consensus",
    formula: "Consensus across K stochastic passes with randomized stock cohorts",
    strategy: [
      "Filter: Select names appearing in ≥ 60% of randomized sub-cohort passes.",
      "Horizon: Valid across all prediction horizons.",
      "Risk Management: Eliminates universe-ordering artifacts and fragile borderline candidates.",
      "Confidence: High hit-rate stocks exhibit persistent cross-sectional dominance."
    ],
    caveat: "Increases compute time linearly with pass count; 4–8 passes recommended for fast scans."
  },
  cohort_fraction: {
    title: "Randomized Sub-Cohort Fraction (Sampling Density)",
    formula: "Fraction of universe sampled per pass (e.g. 50% or 100%)",
    strategy: [
      "Use 50% subsampling across 6–12 passes to simulate out-of-sample cross-validation.",
      "Only stocks robust to varying peer competitor sets survive consensus threshold."
    ],
    caveat: "Lower fractions (< 35%) require higher pass counts to guarantee adequate coverage."
  },
  allow_partial_daily: {
    title: "Allow Partial Daily Bar (--allow-partial-daily)",
    formula: "1D-only models: include today's in-progress daily bar as today's close",
    strategy: [
      "Keep OFF (default) before market open so incomplete intraday daily bars are excluded.",
      "Turn ON only if you intentionally want a near-close screen on a 1D-only model to treat today's almost-complete bar as today's close."
    ],
    caveat: "Do not enable mid-session unless you want partial-day volume/range treated as a full completed daily bar."
  },
  term_alignment: {
    title: "Multi-Horizon Term Structure Alignment (1d → 5d)",
    formula: "Sign(r_1d) == Sign(r_2d) == Sign(r_3d) == Sign(r_5d)",
    strategy: [
      "Entry: Only trade tickers where short and medium horizons agree monotonically.",
      "Horizon / Holding: Allows compounding winners across the full 5-day cycle.",
      "Stop-Loss: Exit if 1d forecast flips sign ahead of multi-day horizon."
    ],
    caveat: "Strict filter; reduces candidate count by 50–70% but filters out conflicting mean-reverting chop."
  },
  sector_cap_alpha: {
    title: "Maximum Stocks Per Sector (Concentration Cap)",
    formula: "Max N candidates per GICS / benchmark sector",
    strategy: [
      "Cap at 2 or 3 per sector to prevent industry over-concentration (e.g. semiconductor crowding).",
      "Ensures market-neutral diversification across defensive, cyclical, and tech sectors."
    ],
    caveat: "May exclude high-alpha peers in strong single-sector thematic rallies."
  },
  fx_liquidity_floor: {
    title: "FX-Adjusted 20-Day Average Daily Volume (ADV USD)",
    formula: "ADV_USD = (20d Volume * Close) * FX_Rate_to_USD",
    strategy: [
      "Apply $5M–$10M USD minimum to guarantee slippage < 5 bps on institutional orders.",
      "Automatically normalizes London (GBp pence), Tokyo (JPY), Seoul (KRW), and Frankfurt (EUR)."
    ],
    caveat: "Overly restrictive thresholds (> $50M) will exclude promising small/mid-cap foreign alpha."
  },
  sigma_move: {
    title: "Standardized Sigma Expected Move",
    formula: "Sigma = r_50 / (σ_sample + ε)",
    strategy: [
      "Identify outlier statistical opportunities where forecast is > 2.0 standard deviations.",
      "Size positions inversely proportional to forecast standard deviation."
    ],
    caveat: "Verify news context to confirm move is not driven by imminent unmodeled corporate action."
  },
  conviction_score: {
    title: "Composite Conviction Score (0–100)",
    formula: "Conviction = 35·HitRate + 25·(2·|P(r>0) - 0.5|) + min(20, 10·|ConeSharpe|) + 10·PassSignConsist + 10·EnsAgree (indexes/macros rescaled ×100/65)",
    strategy: [
      "Filter for Conviction ≥ 75 for primary trade book; 60–74 for secondary watchlist.",
      "Provides unified rank combining stability, win probability, and reward-to-risk."
    ],
    caveat: "Combines multiple independent signals; score may be tempered if one dimension is weak."
  },

  // ==================== ENSEMBLE & BACKTEST MODES ====================
  opt_composite_ic_calib: {
    title: "Composite IC & Calibration Weight Optimizer",
    formula: "Objective = max [ IC_3M - λ_pinball * PinballLoss - λ_var * ||w - w_eq||² ]",
    strategy: [
      "Optimal balance between rank correlation (IC) and probability cone calibration.",
      "Prevents overfitting via Ridge-regularized deviation from equal weighting.",
      "Best general-purpose mode for multi-model blends."
    ],
    caveat: "Requires minimum 2 distinct model architectures or milestone configurations."
  },
  opt_top_k_sharpe: {
    title: "Top-K Portfolio Sharpe Ratio Optimizer",
    formula: "Objective = max [ Annualized Sharpe of Top-5 Staggered Tranche Portfolio ]",
    strategy: [
      "Directly maximizes real portfolio return and drawdown efficiency.",
      "Prioritizes models whose top picks generate consistent positive alpha."
    ],
    caveat: "Can allocate aggressive weights to volatile models; inspect max drawdown in backtest."
  },
  opt_min_pinball: {
    title: "Minimum Multi-Quantile Pinball Loss",
    formula: "Objective = min ∑_q L_q(y, ŷ) across all milestones",
    strategy: [
      "Optimizes for mathematical precision and quantile monotonicity.",
      "Produces the most reliable confidence cone widths and tail risk bounds."
    ],
    caveat: "Focuses on cone fit across the entire universe rather than exclusively top alpha picks."
  },
  opt_equal: {
    title: "Equal Weight Benchmark Blend (1 / N)",
    formula: "w_i = 1 / N for all active member models",
    strategy: [
      "Robust heuristic with zero parameter estimation risk.",
      "Provides the baseline against which optimized blends are measured."
    ],
    caveat: "Does not exploit individual model strengths across specific horizons."
  },
  opt_manual: {
    title: "Manual Custom Allocation",
    formula: "User-specified normalized weights ∑ w_i = 1.0",
    strategy: [
      "Enables trader-guided allocation based on macro conviction or regime preference.",
      "Test custom blends interactively before saving to the model catalog."
    ],
    caveat: "Ensure weights reflect rigorous testing; check 3M rolling backtest curves."
  },
  oos_walk_forward: {
    title: "Purged Out-of-Sample Walk-Forward Validation",
    formula: "Rolling 63 trading days (3 months) strictly beyond training splits",
    strategy: [
      "Employs 5-day embargo purging to eliminate forward-looking leakages.",
      "If strictly OOS badge is active, weights and metrics reflect realistic unseen performance."
    ],
    caveat: "Recent market regimes (e.g. sharp rotations) will be immediately apparent in equity curves."
  },
  mixed_resolution_blend: {
    title: "Mixed-Resolution / Superset Horizon Blend",
    formula: "Ensemble blending 1d daily + 1h hourly or m1235 + m12520 models",
    strategy: [
      "Bridges short-term intraday momentum (0d, 1d) with structural multi-week trend (5d, 20d).",
      "Tail milestones anchor forward return increments onto shared intermediate milestones."
    ],
    caveat: "Mid-session re-basing accounts for log(P_live / C_prior) to prevent baseline jumps."
  },
  retest_3m_window: {
    title: "Standardized Rolling 3-Month Backtest (63 Trading Days)",
    formula: "Fixed 63-day window across standardized test universe",
    strategy: [
      "Enables apples-to-apples comparison between single checkpoints and saved ensembles.",
      "Tracks cumulative portfolio NAV, excess alpha vs SPY, and maximum drawdown."
    ],
    caveat: "Cached on disk; click ⟳ Re-Test to invalidate and force full cross-sectional recomputation."
  },
  timeframe_1d_1h: {
    title: "Timeframe Toggle: Daily (1D) vs Hourly (1H)",
    formula: "1D (End-of-Day bars) vs 1H (Regular session hourly bars)",
    strategy: [
      "1D: Swing and position horizons (3M, 6M, 1Y+ lookback, 1d–20d forecast).",
      "1H: Tactical intraday timing, catalyst reactions (5D, 1M, 3M lookback, 0d–5d forecast).",
      "Use 'Update 1d + 1h Cache' to maintain dual synchronization in Parquet storage."
    ],
    caveat: "Hourly bars require regular trading hours coverage; crypto or off-hours indices may vary."
  },
  capm_alpha: {
    title: "CAPM Jensen's Alpha (α) vs SPY & T-Bill Rate",
    formula: "(r_p,t - r_f,d) = α_d + β · (r_SPY,t - r_f,d) + ε_t  |  Period α = (1 + α_d)^T - 1",
    strategy: [
      "Measures pure stock-selection skill after stripping out both risk-free T-bill yield (r_f) and market directional exposure (β · SPY).",
      "Primary value shows Period CAPM α (matching the 63-day backtest window); sub-label displays Annualized α (252 trading days/yr).",
      "Prefer models with Period α > +2.5% and t-stat (t_α) ≥ 2.0 for statistically significant idiosyncratic alpha."
    ],
    caveat: "High raw return with α ≤ 0 indicates gains came purely from high-beta market exposure rather than predictive edge."
  },
  market_beta: {
    title: "Market Beta (β vs SPY) & Factor R²",
    formula: "β = Cov(r_p - r_f, r_SPY - r_f) / Var(r_SPY - r_f)",
    strategy: [
      "β < 0.80: Defensive / low-correlation selection suitable for unhedged long-only deployment.",
      "β ≈ 1.00: Market-tracking systematic exposure; pair with SPY hedge sized at β × Notional for market-neutral book.",
      "β > 1.25: High-octane momentum regime tilt; reduce gross leverage or hedge β during macro drawdowns."
    ],
    caveat: "Active Beta (β_active) measures sensitivity strictly on days when capital is deployed (excluding cash days)."
  },
  sharpe_tbill: {
    title: "T-Bill Adjusted Annualized Sharpe & Information Ratio",
    formula: "Sharpe = [ Mean(r_p - r_f,d) / Std(r_p - r_f,d) ] × √252  |  IR = [ Mean(r_p - r_SPY) / TrackingError ] × √252",
    strategy: [
      "Sharpe > 1.50 and Information Ratio (IR) > 1.00 indicate institutional-grade risk-adjusted consistency.",
      "Sortino isolates downside volatility below T-bill hurdle; Calmar scales annualized return against worst peak-to-trough drawdown."
    ],
    caveat: "Higher T-bill rates raise the hurdle for cash-heavy models that stay uninvested on low-conviction days."
  },
  backtest_screen_mode: {
    title: "Single-Screen (1-Pass) vs. Multi-Pass Cohort Consensus Backtest",
    formula: "1-Pass: Single deterministic cross-section  |  Multi-Pass: R randomized sub-cohorts aggregated by consensus",
    strategy: [
      "Single Screen (1-Pass): Fast baseline backtest ideal for batch re-testing all checkpoints.",
      "Multi-Pass Consensus (3x–12x): Simulates randomized peer cohorts & market context sets on every historical day, eliminating context-sampling noise.",
      "Pair Multi-Pass with 'Multi-Pass Conviction' ranking to test the exact live consensus screening workflow."
    ],
    caveat: "Multi-Pass runtime scales linearly with pass count R; results are cached to disk by (passes, cohort %) for instant reloads."
  },
  compare_single_vs_multipass: {
    title: "Compare Single-Screen vs. Multi-Pass on Same Graph",
    formula: "Overlays 1-Pass NAV (Cyan) and Multi-Pass Consensus NAV (Emerald) vs SPY (Dashed)",
    strategy: [
      "Directly quantifies ΔAlpha, ΔSharpe, and Drawdown reduction gained from multi-pass cohort consensus over a single screen pass.",
      "Use before deploying live multi-pass screens to verify whether 6x/12x passes materially improve Sharpe on your active model."
    ],
    caveat: "Executes both modes over the identical 63-day window on first run (subsequent views load instantaneously from cache)."
  }
};

/**
 * Returns HTML string for an interactive ⓘ tooltip button.
 */
export function infoBadgeHtml(key, extraClass = "") {
  if (!STRATEGY_TOOLTIPS[key]) return "";
  return `<button type="button" class="info-tip-badge ${extraClass}" data-tooltip-key="${key}" title="Strategy & Formula Guide">ⓘ</button>`;
}

let tooltipContainer = null;
let activeTargetBtn = null;
let hideTimer = null;
let isPinned = false;

function ensureTooltipElement() {
  if (tooltipContainer) return tooltipContainer;
  tooltipContainer = document.getElementById("strategyFloatingTooltip");
  if (!tooltipContainer) {
    tooltipContainer = document.createElement("div");
    tooltipContainer.id = "strategyFloatingTooltip";
    tooltipContainer.className = "strategy-tooltip-card hidden";
    document.body.appendChild(tooltipContainer);

    // Keep open while hovering the tooltip card itself
    tooltipContainer.addEventListener("mouseenter", () => {
      clearTimeout(hideTimer);
    });
    tooltipContainer.addEventListener("mouseleave", () => {
      if (!isPinned) hideTooltip();
    });
  }
  return tooltipContainer;
}

export function showTooltipForButton(btn, { pinned = false } = {}) {
  clearTimeout(hideTimer);
  const key = btn?.dataset?.tooltipKey;
  const tip = STRATEGY_TOOLTIPS[key];
  if (!tip) return;

  const card = ensureTooltipElement();
  if (activeTargetBtn === btn && !card.classList.contains("hidden")) {
    if (pinned) isPinned = true;
    return;
  }
  activeTargetBtn = btn;
  isPinned = Boolean(pinned);

  const stratListHtml = Array.isArray(tip.strategy)
    ? tip.strategy.map((s) => `<li>${escapeHtml(s)}</li>`).join("")
    : `<li>${escapeHtml(tip.strategy || "")}</li>`;

  card.innerHTML = `
    <div class="tip-card-header">
      <div class="tip-card-title">${escapeHtml(tip.title)}</div>
      <button type="button" class="tip-close-btn" aria-label="Close tooltip">&times;</button>
    </div>
    ${tip.formula ? `<div class="tip-formula-box"><code>${escapeHtml(tip.formula)}</code></div>` : ""}
    <div class="tip-section-label">Proposed Trading Strategy:</div>
    <ul class="tip-strategy-list">${stratListHtml}</ul>
    ${tip.caveat ? `
      <div class="tip-caveat-box">
        <strong>When to Prefer / Key Caveat:</strong> ${escapeHtml(tip.caveat)}
      </div>
    ` : ""}
  `;

  card.querySelector(".tip-close-btn")?.addEventListener("click", (e) => {
    e.stopPropagation();
    hideTooltip();
  });

  card.classList.remove("hidden");

  // Position and clamp viewport coordinates
  positionTooltip(btn, card);
}

function positionTooltip(btn, card) {
  if (!btn || btn.isConnected === false) {
    hideTooltip();
    return;
  }
  const rect = btn.getBoundingClientRect();
  const cardWidth = Math.min(380, window.innerWidth - 24);
  card.style.width = cardWidth + "px";

  // Force layout to read height
  const cardHeight = card.offsetHeight || 260;
  const margin = 10;

  // Horizontal position: center on button if possible, clamp inside screen
  let left = rect.left + rect.width / 2 - cardWidth / 2;
  if (left < margin) left = margin;
  if (left + cardWidth > window.innerWidth - margin) {
    left = window.innerWidth - margin - cardWidth;
  }

  // Vertical position: prefer below button, flip above if not enough space
  let top = rect.bottom + 8;
  if (top + cardHeight > window.innerHeight - margin) {
    // Try above
    const aboveTop = rect.top - cardHeight - 8;
    if (aboveTop >= margin) {
      top = aboveTop;
    } else {
      // Clamp inside viewport
      top = Math.max(margin, window.innerHeight - margin - cardHeight);
    }
  }

  card.style.left = `${Math.round(left)}px`;
  card.style.top = `${Math.round(top)}px`;
}

export function hideTooltip() {
  clearTimeout(hideTimer);
  if (tooltipContainer) {
    tooltipContainer.classList.add("hidden");
  }
  activeTargetBtn = null;
  isPinned = false;
}

const initializedTooltipDocs = new WeakSet();

export function initTooltips() {
  if (typeof document !== "undefined") {
    if (initializedTooltipDocs.has(document)) return;
    initializedTooltipDocs.add(document);
  }
  ensureTooltipElement();

  document.addEventListener("mouseover", (e) => {
    const btn = e.target?.closest?.(".info-tip-badge");
    if (!btn) return;
    if (isPinned && activeTargetBtn && activeTargetBtn !== btn) return;
    showTooltipForButton(btn, { pinned: false });
  });

  document.addEventListener("mouseout", (e) => {
    const btn = e.target?.closest?.(".info-tip-badge");
    if (btn && !isPinned) {
      clearTimeout(hideTimer);
      hideTimer = setTimeout(() => {
        if (!isPinned) hideTooltip();
      }, 250);
    }
  });

  document.addEventListener("click", (e) => {
    const btn = e.target?.closest?.(".info-tip-badge");
    if (btn) {
      e.stopPropagation();
      const isVisible = tooltipContainer && !tooltipContainer.classList.contains("hidden");
      if (activeTargetBtn === btn && isVisible) {
        if (isPinned) {
          hideTooltip();
        } else {
          clearTimeout(hideTimer);
          isPinned = true;
        }
      } else {
        showTooltipForButton(btn, { pinned: true });
      }
      return;
    }

    if (tooltipContainer && !tooltipContainer.contains(e.target)) {
      hideTooltip();
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      hideTooltip();
    }
  });

  const repositionOrHide = () => {
    if (activeTargetBtn && tooltipContainer && !tooltipContainer.classList.contains("hidden")) {
      if (activeTargetBtn.isConnected === false) {
        hideTooltip();
        return;
      }
      positionTooltip(activeTargetBtn, tooltipContainer);
    }
  };

  window.addEventListener("scroll", repositionOrHide, { capture: true, passive: true });
  window.addEventListener("resize", repositionOrHide, { passive: true });
}
