# Stock_app — ML_stock Web Visualization & Prediction Terminal

`Stock_app` is a modular web application for viewing and running `ML_stock` PatchTST quantile forecasts, market screening calls, probability cones, and realized price trajectories across multiple timeframes.

## Architecture & Modular Design

`Stock_app` is structured into clean, decoupled layers separating persistence, machine learning inference, HTTP transport, and interactive visualization.

```
Stock_app/
├── app.py                      # Minimal 12-line CLI entrypoint
├── stock_app/                  # Core Python application package
│   ├── __init__.py             # Lightweight package root
│   ├── __main__.py             # CLI launcher (python -m stock_app)
│   ├── config.py               # Paths, constants, and designated checkpoints
│   ├── serialization.py        # RFC-compliant JSON serialization & NaN sanitization
│   ├── cones.py                # Probability cone math, T+0 milestones & hourly support
│   ├── db.py                   # SQLite persistence with v3 multi-timeframe schema
│   ├── inference.py            # Device selection, embedding guards & model inference
│   ├── model_registry.py       # Model discovery, lineage tracking & checkpoint lookup
│   ├── market_data.py          # Parquet data integration & 20-feature market pool caching
│   ├── screening.py            # Market screening runner & quantile translation
│   ├── bridge.py               # MLStockBridge orchestrating ML operations
│   └── server.py               # Multithreaded HTTP server with dependency injection
├── static/                     # Web frontend
│   ├── index.html              # Single-page application shell
│   ├── styles.css              # Custom responsive styles & dark theme
│   ├── charts.js               # Multi-timeframe Canvas chart renderer
│   └── js/                     # Modular ES frontend architecture
│       ├── main.js             # Application initialization & DOM event routing
│       ├── state.js            # Centralized reactive state store
│       ├── formatters.js       # Formatting utilities for returns, dates & badges
│       └── views/
│           ├── dashboard.js            # Main dashboard, tracked stocks & Parquet memory
│           ├── screening_inspector.js  # Dynamic milestone screening run inspection
│           ├── stock_detail.js         # Single-stock detail & point-in-time runner
│           └── model_runs.js           # Model catalog, backtests & model switching
├── data/                       # Local SQLite database (stock_app.db)
└── tests/                      # Automated test suite with ephemeral test DB isolation
```

### 1. Modular Backend (`stock_app/`)

- **`stock_app.config`**:
  Central configuration exporting workspace paths (`APP_DIR`, `STATIC_DIR`, `DATA_DIR`, `DB_PATH`), server defaults (`HOST`, `PORT`), compute settings (`STOCK_APP_DEVICE`, `STOCK_APP_MAX_GPU_MODELS`), and designated benchmark checkpoints (`CHAMPION_RUN_ID`, `DESIGNATED_BEST_CHECKPOINTS`).
- **`stock_app.serialization`**:
  Safe JSON serialization routines (`sanitize_for_json`, `safe_json_dumps`, `safe_json_bytes`) that recursively clean non-finite floating-point values (`NaN`, `inf`, `-inf`) and ensure strict RFC compliance.
- **`stock_app.cones`**:
  Probability cone generation (`build_cone_and_summary`) and realized price trajectory enrichment (`enrich_prediction_with_realized`). Features quantile inversion correction, milestone indexing safety, T+0 intraday milestones (`[0, 1, 2, 3, 5]`), and hourly resolution support (`horizon_unit="h"`).
- **`stock_app.db`**:
  SQLite persistence layer (`StockAppDatabase`) supporting v3 multi-timeframe forecasts (`resolution`, `horizon_unit`, `anchor_timestamp`, `ensemble_json`), single-query window-function retrieval for tracked stocks, and automatic database migrations.
- **`stock_app.inference`**:
  Compute device selection (`select_compute_device`), safe embedding index clamping (`install_safe_meta_embedder_guard`), CUDA OOM error detection (`is_cuda_oom`), and deep learning forecast execution.
- **`stock_app.model_registry`**:
  Model discovery, metadata normalization, leaderboard ranking, and runs index reconciliation across active and archived checkpoints.
- **`stock_app.market_data`**:
  Seamless integration with `ML_stock`'s `YahooParquetDataLoader`, feature extraction (including 20-feature cross-sectional rank and excess returns), and market pool caching.
- **`stock_app.screening`**:
  High-throughput market screening across stock universes (`sp500`, `nasdaq100`, `etfs`, `indexes`), sorting candidates into bullish, bearish, and volatility opportunities.
- **`stock_app.bridge`**:
  Cohesive interface (`MLStockBridge`) encapsulating the database, model registry, market data loader, inference engine, and market screener.
- **`stock_app.server`**:
  Zero-dependency `StockAppHTTPServer` extending `ThreadingHTTPServer` with dependency injection for `db` and `bridge`, CSRF header verification, and REST API routing.

### 2. Modular Frontend (`static/js/`)

- **ES Modules**:
  Frontend logic is divided into specialized modules loaded natively via `<script type="module" src="/static/js/main.js"></script>`.
- **Dynamic Milestones & Timeframes**:
  Screening tables and probability cones dynamically adapt to the model's predicted milestones (`[1, 2, 3, 5]`, `[1, 2, 5, 20]`, or `[0, 1, 2, 3, 5]`) and timeframes (`1d` daily or `1h` hourly).
- **Timeframe-Aware Canvas Charts (`static/charts.js`)**:
  Candlestick overlays and probability cones support timestamp-level slotting for hourly data, dynamic date formatting, and clear milestone labeling (`T=0`, `T+0 (Close)`, `T+N`).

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
