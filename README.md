# Stock_app — ML_stock Web Visualization, Ensemble Optimizer & Multi-Pass Screening Terminal

`Stock_app` is a zero-extra-dependency, modular web application for running and inspecting `ML_stock` PatchTST / Market-Query / Dual-Resolution (`1d` + `1h`) quantile forecasts, automated walk-forward ensemble optimization, standardized 63-day rolling portfolio backtests, and multi-pass randomized global stock screens.

## Architecture & Modular Design

`Stock_app` separates persistence, ML inference, portfolio optimization, background job orchestration, HTTP transport, and native ES-module visualization into focused modules.

```
Stock_app/
├── app.py                          # Minimal CLI entrypoint
├── stock_app/                      # Core Python application package
│   ├── __init__.py                 # Lightweight package root
│   ├── __main__.py                 # CLI launcher (python -m stock_app)
│   ├── config.py                   # Paths, constants, and designated checkpoints
│   ├── serialization.py            # RFC-compliant JSON serialization & NaN sanitization
│   ├── cones.py                    # Probability cone math, T+0 milestones & hourly support
│   ├── db.py                       # SQLite persistence (v4: model_configs, model_evaluations, shortlist)
│   ├── jobs.py                     # Thread-pool JobManager with live progress & cancellation
│   ├── optimizer.py                # Purged walk-forward simplex optimizer, CDF win-prob & 1d->1h rebasing
│   ├── backtester.py               # Standardized 63-day rolling backtester with disk eval_cache
│   ├── inference.py                # Single, 1h/dual_1d_1h, and mixed-resolution ensemble inference
│   ├── model_registry.py           # Checkpoint + saved ensemble catalog & lineage reconciliation
│   ├── market_data.py              # Parquet loader, 14-universe catalog, FX normalizer & ADV/vol stats
│   ├── multi_pass_screener.py      # Balanced multi-pass cohort consensus screener & discovery metrics
│   ├── screening.py                # Legacy & multi-pass screening service wrapper
│   ├── bridge.py                   # MLStockBridge coordinating all backend services
│   └── server.py                   # Multithreaded HTTP/JSON server with DI & CSRF protection
├── static/                         # Native ES-module Web Frontend (zero npm/bundler dependencies)
│   ├── index.html                  # Single-page application shell
│   ├── styles.css                  # Responsive dark-theme styles, strategy tooltips & job banner
│   ├── charts.js                   # 1D/1H OHLCV overlay, focused cone & 3M equity curve Canvas engine
│   └── js/
│       ├── main.js                 # App initialization, keyboard shortcuts ([ / ]) & event routing
│       ├── state.js                # Reactive state store & persistent shortlist sync
│       ├── formatters.js           # Return, Cone Sharpe, Win Prob, Conviction & Term badges
│       ├── tooltips.js             # Rich interactive ⓘ strategy & trading math tooltips
│       ├── jobs_poller.js          # Non-blocking async job poller (750ms) & Cancel banner
│       └── views/
│           ├── dashboard.js            # Tracked stocks, ranking modes, Shortlist filter & Parquet explorer
│           ├── screening_inspector.js  # Multi-universe presets, multi-pass consensus & Macro subtab
│           ├── stock_detail.js         # 1D|1H chart toggle, [Prev/Next] stepper & point-in-time cones
│           └── model_runs.js           # Rolling 3M leaderboard, Ensemble Builder & 1-click Re-Test All
├── data/                           # Local SQLite database (stock_app.db) & disk eval_cache/
└── tests/                          # 113-test automated suite with isolated temporary SQLite DBs
```

### Key Capabilities

1. **Ensemble Builder, Purged Walk-Forward Optimizer & Rolling 63-Day Backtester**:
   - Select 2+ checkpoints across `10f`, `16f`, `20f`, `30f v3`, `m1235`, `m12520`, and `dual_1d_1h` architectures.
   - Optimize weights via Purged 3-Fold Walk-Forward simplex optimization (`composite_ic_calib` default with $\lambda=0.15$ shrinkage, `top_k_sharpe`, `min_pinball`, `ic_weighted`, `equal`, or `manual` sliders).
   - Compare **Auto-Optimized Blend vs. Equal-Weight vs. Purged OOS Walk-Forward vs. Constituents** with staggered-tranche `Top-5` / `Top-10` portfolio equity curves (`#ensembleEquityCanvas`), save ensembles to SQLite, and run **1-Click Re-Test All Saved Configs** as market history advances.
2. **Global Multi-Universe & Multi-Pass Consensus Screening**:
   - Screen across all 14 universes and 6 regional presets (`global_all`, `us_core`, `us_broad`, `europe`, `asia`, `etfs_and_indexes`) with automatic FX-to-USD normalization (`USD`, `GBp`, `JPY`, `KRW`, `HKD`, `EUR`, `CHF`) and 20d USD ADV liquidity filtering.
   - Run `R` balanced randomized stock-cohort passes (`1, 6, 12, 20`) to surface high-conviction picks (`conviction_score`, `hit_rate`, `win_prob`, `cone_sharpe`, `term_aligned`, `sector_alpha`) with `max_per_sector` diversification caps and strict separation of macro context instruments (`EURUSD=X`, `GC=F`, `TLT`, `^VIX`, etc.).
3. **1H / Dual-Resolution & Mixed-Ensemble Support + Shortlist Rapid Review**:
   - Zero-lookahead prior-close re-basing ($\hat{r}^{\text{daily}\to\tau}_{m,q} = \hat{r}^{\text{daily}}_{m+1,q} - \ln(P_\tau / C_{t-1})$) when blending `1d` checkpoints with live `1h`/`dual_1d_1h` models mid-session, plus superset milestone blending (`[0, 1, 2, 3, 5, 20]`).
   - Persistent `★ Shortlist` ("Stocks to Peruse"), `1D` | `1H` chart timeframe toggle, `[` / `]` rapid-review stepper in Stock Detail View, and interactive `ⓘ` tooltips explaining every ranking mode, filter, and trading strategy.

## Running the Application

Activate the Python environment containing `ML_stock` dependencies:
```bash
source /home/amilap2/code/ML_stock/.venv/bin/activate
```

Launch the server using either the top-level launcher:
```bash
python app.py --host 127.0.0.1 --port 8050
```

Or via module execution:
```bash
python -m stock_app --host 127.0.0.1 --port 8050
```

Then navigate to **http://127.0.0.1:8050** in your web browser.

## Running Tests

All automated tests use isolated temporary databases (`tempfile.TemporaryDirectory`) spun up via `create_server("127.0.0.1", 0, db=StockAppDatabase(temp_db_path))`. Tests never mutate or pollute production `data/stock_app.db`.

To run the complete test suite:
```bash
pytest tests/
```

Or using standard unittest:
```bash
python -m unittest discover tests
```
