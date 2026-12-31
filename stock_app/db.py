"""Internal SQLite database layer for Stock_app.

Stores all specific stock predictions, market screening calls, and screen hits
separately from the ML_stock repository.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple

from stock_app.config import DB_PATH
from stock_app.cones import to_yyyy_mm_dd
from stock_app.serialization import safe_json_dumps, sanitize_for_json


def _finite_float_or_none(val: Any) -> Optional[float]:
    """Converts numeric/numpy scalars to native Python float or None if NaN/Inf/invalid."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_int(val: Any, default: int = 0) -> int:
    """Converts numeric/numpy scalars to native Python int safely."""
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return int(f) if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _pick_preferred_horizon(horizons: List[str]) -> Optional[str]:
    """Deterministically chooses a default horizon: 2d -> 1d -> 5d -> lowest numeric."""
    cleaned = [str(h).strip() for h in horizons if str(h or "").strip()]
    if not cleaned:
        return None
    for pref in ("2d", "1d", "5d"):
        if pref in cleaned:
            return pref
    cleaned.sort(
        key=lambda h: (int(h[:-1]) if len(h) >= 2 and h[:-1].isdigit() else 999999, h)
    )
    return cleaned[0]


class StockAppDatabase:
    """Thread-safe SQLite storage for predictions and screening runs."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 30000;")
            conn.execute("PRAGMA journal_mode = WAL;")
        except BaseException:
            conn.close()
            raise
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Context manager that commits/rolls back and always closes the SQLite connection."""
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @contextmanager
    def _immediate_transaction(self) -> Iterator[sqlite3.Connection]:
        """Context manager that acquires a SQLite BEGIN IMMEDIATE write lock up front."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 30000;")
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS screening_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    universe TEXT NOT NULL,
                    top_n INTEGER NOT NULL,
                    min_price REAL NOT NULL,
                    interval TEXT NOT NULL DEFAULT '1d',
                    total_candidates INTEGER NOT NULL DEFAULT 0,
                    total_screened INTEGER NOT NULL DEFAULT 0,
                    checkpoint_path TEXT,
                    duration_sec REAL DEFAULT 0.0,
                    results_json TEXT NOT NULL,
                    run_id TEXT DEFAULT 'default',
                    resolution TEXT NOT NULL DEFAULT '1d',
                    horizon_unit TEXT NOT NULL DEFAULT 'd',
                    anchor_timestamp TEXT,
                    ensemble_json TEXT
                );

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    name TEXT,
                    sector TEXT,
                    universe TEXT,
                    is_index INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    anchor_date TEXT NOT NULL,
                    anchor_close REAL NOT NULL,
                    source TEXT NOT NULL DEFAULT 'manual',
                    screen_run_id INTEGER,
                    screen_category TEXT,
                    model_type TEXT,
                    checkpoint_path TEXT,
                    run_id TEXT DEFAULT 'default',
                    lookback INTEGER NOT NULL DEFAULT 60,
                    num_samples INTEGER NOT NULL DEFAULT 1,
                    mc_dropout INTEGER NOT NULL DEFAULT 0,
                    market_resampling INTEGER NOT NULL DEFAULT 1,
                    milestones_json TEXT NOT NULL,
                    quantiles_json TEXT NOT NULL,
                    cone_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    resolution TEXT NOT NULL DEFAULT '1d',
                    horizon_unit TEXT NOT NULL DEFAULT 'd',
                    anchor_timestamp TEXT,
                    ensemble_json TEXT,
                    FOREIGN KEY (screen_run_id) REFERENCES screening_runs(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_predictions_ticker
                    ON predictions(ticker, anchor_date DESC, created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_predictions_created_at
                    ON predictions(created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_predictions_source
                    ON predictions(source, created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_predictions_screen_run
                    ON predictions(screen_run_id);

                CREATE INDEX IF NOT EXISTS idx_screening_runs_created_at
                    ON screening_runs(created_at DESC);

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_configs (
                    config_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'ensemble',
                    resolution TEXT NOT NULL DEFAULT '1d',
                    horizon_unit TEXT NOT NULL DEFAULT 'd',
                    milestones_json TEXT NOT NULL,
                    quantiles_json TEXT NOT NULL,
                    members_json TEXT NOT NULL,
                    optimizer_mode TEXT NOT NULL DEFAULT 'composite_ic_calib',
                    notes TEXT DEFAULT '',
                    is_pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    config_id TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'single',
                    created_at TEXT NOT NULL,
                    window_start TEXT NOT NULL,
                    window_end TEXT NOT NULL,
                    trading_days INTEGER NOT NULL DEFAULT 63,
                    queries_per_date INTEGER NOT NULL DEFAULT 256,
                    top_k INTEGER NOT NULL DEFAULT 5,
                    is_strictly_oos INTEGER NOT NULL DEFAULT 1,
                    metrics_json TEXT NOT NULL,
                    equity_curves_json TEXT NOT NULL,
                    members_snapshot_json TEXT,
                    screen_mode TEXT NOT NULL DEFAULT 'single',
                    num_passes INTEGER NOT NULL DEFAULT 1,
                    cohort_fraction REAL NOT NULL DEFAULT 1.0,
                    ranking_mode TEXT NOT NULL DEFAULT 'q50',
                    risk_free_rate REAL NOT NULL DEFAULT 0.04,
                    eval_source TEXT NOT NULL DEFAULT 'rolling_backtest',
                    position_mode TEXT NOT NULL DEFAULT 'long_only',
                    long_k INTEGER NOT NULL DEFAULT 5,
                    short_k INTEGER NOT NULL DEFAULT 0,
                    short_borrow_rate REAL NOT NULL DEFAULT 0.005
                );

                CREATE TABLE IF NOT EXISTS model_evaluation_ticker_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    evaluation_id INTEGER NOT NULL,
                    config_id TEXT NOT NULL,
                    window_start TEXT NOT NULL,
                    window_end TEXT NOT NULL,
                    horizon TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    name TEXT,
                    sector TEXT,
                    universe TEXT,
                    region TEXT,
                    vol_bucket TEXT,
                    n_obs INTEGER NOT NULL DEFAULT 0,
                    n_eff REAL,
                    ts_ic_spearman REAL,
                    ts_ic_pearson REAL,
                    ic_shrunk REAL,
                    ic_t_stat REAL,
                    dir_hit_rate REAL,
                    balanced_hit_rate REAL,
                    hit_rate_lift REAL,
                    pred_pos_rate REAL,
                    actual_pos_rate REAL,
                    sign_bias REAL,
                    mae REAL,
                    mean_bias REAL,
                    cov_80 REAL,
                    mean_width_80 REAL,
                    realized_vol REAL,
                    topk_long_picks INTEGER NOT NULL DEFAULT 0,
                    topk_short_picks INTEGER NOT NULL DEFAULT 0,
                    topk_picks INTEGER NOT NULL DEFAULT 0,
                    topk_win_rate REAL,
                    topk_avg_ret REAL,
                    topk_pnl_contrib REAL,
                    accuracy_tier TEXT NOT NULL DEFAULT 'neutral',
                    UNIQUE(evaluation_id, horizon, ticker),
                    FOREIGN KEY (evaluation_id) REFERENCES model_evaluations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS shortlist (
                    ticker TEXT PRIMARY KEY,
                    name TEXT,
                    sector TEXT,
                    universe TEXT,
                    added_at TEXT NOT NULL,
                    anchor_price REAL,
                    source_config_id TEXT,
                    note TEXT DEFAULT '',
                    tags_json TEXT NOT NULL DEFAULT '[]'
                );

                CREATE INDEX IF NOT EXISTS idx_model_configs_pinned
                    ON model_configs(is_pinned DESC, updated_at DESC);

                CREATE INDEX IF NOT EXISTS idx_shortlist_added_at
                    ON shortlist(added_at DESC, ticker ASC);
                """
            )

            # Idempotent schema migrations for predictions
            pred_cols = [c[1] for c in conn.execute("PRAGMA table_info(predictions)").fetchall()]
            if "run_id" not in pred_cols:
                conn.execute("ALTER TABLE predictions ADD COLUMN run_id TEXT DEFAULT 'default';")
            if "resolution" not in pred_cols:
                conn.execute("ALTER TABLE predictions ADD COLUMN resolution TEXT NOT NULL DEFAULT '1d';")
            if "horizon_unit" not in pred_cols:
                conn.execute("ALTER TABLE predictions ADD COLUMN horizon_unit TEXT NOT NULL DEFAULT 'd';")
            if "anchor_timestamp" not in pred_cols:
                conn.execute("ALTER TABLE predictions ADD COLUMN anchor_timestamp TEXT;")
            if "ensemble_json" not in pred_cols:
                conn.execute("ALTER TABLE predictions ADD COLUMN ensemble_json TEXT;")

            # Idempotent schema migrations for screening_runs
            screen_cols = [c[1] for c in conn.execute("PRAGMA table_info(screening_runs)").fetchall()]
            if "run_id" not in screen_cols:
                conn.execute("ALTER TABLE screening_runs ADD COLUMN run_id TEXT DEFAULT 'default';")
            if "resolution" not in screen_cols:
                conn.execute("ALTER TABLE screening_runs ADD COLUMN resolution TEXT NOT NULL DEFAULT '1d';")
            if "horizon_unit" not in screen_cols:
                conn.execute("ALTER TABLE screening_runs ADD COLUMN horizon_unit TEXT NOT NULL DEFAULT 'd';")
            if "anchor_timestamp" not in screen_cols:
                conn.execute("ALTER TABLE screening_runs ADD COLUMN anchor_timestamp TEXT;")
            if "ensemble_json" not in screen_cols:
                conn.execute("ALTER TABLE screening_runs ADD COLUMN ensemble_json TEXT;")

            # Idempotent v5 schema migrations for model_evaluations
            eval_cols = [c[1] for c in conn.execute("PRAGMA table_info(model_evaluations)").fetchall()]
            if "created_at" not in eval_cols:
                conn.execute("ALTER TABLE model_evaluations ADD COLUMN created_at TEXT NOT NULL DEFAULT '';")
                if "evaluated_at" in eval_cols:
                    conn.execute("UPDATE model_evaluations SET created_at = evaluated_at WHERE created_at = '';")
            if "screen_mode" not in eval_cols:
                conn.execute("ALTER TABLE model_evaluations ADD COLUMN screen_mode TEXT NOT NULL DEFAULT 'single';")
            if "num_passes" not in eval_cols:
                conn.execute("ALTER TABLE model_evaluations ADD COLUMN num_passes INTEGER NOT NULL DEFAULT 1;")
            if "cohort_fraction" not in eval_cols:
                conn.execute("ALTER TABLE model_evaluations ADD COLUMN cohort_fraction REAL NOT NULL DEFAULT 1.0;")
            if "ranking_mode" not in eval_cols:
                conn.execute("ALTER TABLE model_evaluations ADD COLUMN ranking_mode TEXT NOT NULL DEFAULT 'q50';")
            if "risk_free_rate" not in eval_cols:
                conn.execute("ALTER TABLE model_evaluations ADD COLUMN risk_free_rate REAL NOT NULL DEFAULT 0.04;")
            if "eval_source" not in eval_cols:
                conn.execute("ALTER TABLE model_evaluations ADD COLUMN eval_source TEXT NOT NULL DEFAULT 'rolling_backtest';")
            if "position_mode" not in eval_cols:
                conn.execute("ALTER TABLE model_evaluations ADD COLUMN position_mode TEXT NOT NULL DEFAULT 'long_only';")
            if "long_k" not in eval_cols:
                conn.execute("ALTER TABLE model_evaluations ADD COLUMN long_k INTEGER NOT NULL DEFAULT 5;")
            if "short_k" not in eval_cols:
                conn.execute("ALTER TABLE model_evaluations ADD COLUMN short_k INTEGER NOT NULL DEFAULT 0;")
            if "short_borrow_rate" not in eval_cols:
                conn.execute("ALTER TABLE model_evaluations ADD COLUMN short_borrow_rate REAL NOT NULL DEFAULT 0.005;")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_model_evals_config ON model_evaluations(config_id, created_at DESC, id DESC);"
            )

            # Unconditionally backfill any NULL columns to defaults
            conn.execute("UPDATE predictions SET run_id = 'default' WHERE run_id IS NULL;")
            conn.execute("UPDATE screening_runs SET run_id = 'default' WHERE run_id IS NULL;")
            conn.execute("UPDATE predictions SET resolution = '1d' WHERE resolution IS NULL;")
            conn.execute("UPDATE screening_runs SET resolution = '1d' WHERE resolution IS NULL;")
            conn.execute("UPDATE predictions SET horizon_unit = 'd' WHERE horizon_unit IS NULL;")
            conn.execute("UPDATE screening_runs SET horizon_unit = 'd' WHERE horizon_unit IS NULL;")

            # Additional indexes
            conn.execute("CREATE INDEX IF NOT EXISTS idx_predictions_run_id ON predictions(run_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_screening_runs_run_id ON screening_runs(run_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_predictions_resolution ON predictions(resolution, ticker);")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_eval_ticker_eval_h "
                "ON model_evaluation_ticker_metrics(evaluation_id, horizon);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_eval_ticker_sym "
                "ON model_evaluation_ticker_metrics(ticker, config_id, horizon, evaluation_id DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_eval_ticker_cfg_h "
                "ON model_evaluation_ticker_metrics(config_id, horizon, evaluation_id DESC);"
            )
            conn.commit()

    def get_setting(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Retrieves a persistent setting value from the app_settings table."""
        with self._lock, self._connection() as conn:
            row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        """Stores or updates a persistent setting in the app_settings table."""
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, str(value)),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Persistent Dashboard Filter Settings & Named Presets
    # ------------------------------------------------------------------

    DASHBOARD_FILTERS_SETTING_KEY = "dashboard_filters_v1"
    MAX_DASHBOARD_FILTER_PRESETS = 30
    ALLOWED_DASHBOARD_SOURCES = frozenset(
        {"all", "manual", "screen", "bullish", "bearish", "volatility", "index"}
    )
    ALLOWED_DASHBOARD_HORIZONS = frozenset({"0d", "1d", "2d", "3d", "5d", "20d"})
    ALLOWED_DASHBOARD_MODES = frozenset(
        {"directional", "cone_sharpe", "win_prob", "volatility"}
    )
    ALLOWED_DASHBOARD_SORTS = frozenset({"none", "desc", "asc"})
    ALLOWED_METRIC_RANGES: Dict[str, frozenset[str]] = {
        "directional": frozenset(
            {
                "all",
                "0.5_1.0",
                "pos",
                "neg",
                "gt_2",
                "1.0_2.0",
                "0.0_0.5",
                "m0.5_0.0",
                "m1.0_m0.5",
                "lt_m1",
                "custom",
            }
        ),
        "volatility": frozenset(
            {
                "all",
                "vol_gt_6",
                "vol_3_6",
                "vol_lt_3",
                "vol_gt_8",
                "vol_4_8",
                "custom",
            }
        ),
        "cone_sharpe": frozenset(
            {
                "all",
                "sharpe_gt_50",
                "sharpe_gt_35",
                "sharpe_0_35",
                "sharpe_neg",
                "custom",
            }
        ),
        "win_prob": frozenset(
            {
                "all",
                "prob_gt_70",
                "prob_gt_60",
                "prob_50_60",
                "prob_lt_50",
                "custom",
            }
        ),
    }

    @classmethod
    def default_dashboard_filters(cls) -> Dict[str, Any]:
        return {
            "search": "",
            "modelRun": "all",
            "universe": "all",
            "sector": "all",
            "sourceSignal": "all",
            "anchorDate": "all",
            "horizon": "2d",
            "mode": "directional",
            "metricRange": "all",
            "metricMin": "",
            "metricMax": "",
            "metricSort": "none",
            "minIc": "",
            "minHitRate": "",
            "keepUnrated": False,
            "shortlistOnly": False,
            "collapsed": False,
        }

    @classmethod
    def sanitize_dashboard_filter_state(cls, raw: Any) -> Dict[str, Any]:
        """Normalizes and validates a dashboard filter state payload."""
        out = cls.default_dashboard_filters()
        if not isinstance(raw, dict):
            return out

        def _clean_str(val: Any, default: str, max_len: int) -> str:
            if val is None or isinstance(val, (dict, list, bool)):
                return default
            s = str(val).strip()
            return s[:max_len] if s else default

        def _clean_num_str(
            val: Any, lo: Optional[float] = None, hi: Optional[float] = None
        ) -> str:
            if val is None or isinstance(val, bool):
                return ""
            s = str(val).strip()
            if not s or "_" in s:
                return ""
            try:
                f = float(s)
            except (TypeError, ValueError):
                return ""
            if not math.isfinite(f):
                return ""
            clamped = False
            if lo is not None and f < lo:
                f = lo
                clamped = True
            if hi is not None and f > hi:
                f = hi
                clamped = True
            return str(f) if (clamped or len(s) > 20) else s

        def _clean_bool(val: Any, default: bool = False) -> bool:
            if isinstance(val, bool):
                return val
            if isinstance(val, int):
                if val in (0, 1):
                    return bool(val)
                return default
            if isinstance(val, str):
                lower = val.strip().lower()
                if lower in ("true", "1", "yes", "on"):
                    return True
                if lower in ("false", "0", "no", "off", ""):
                    return False
                return default
            return default

        out["search"] = _clean_str(raw.get("search"), "", 120)
        out["modelRun"] = _clean_str(raw.get("modelRun"), "all", 120)
        out["universe"] = _clean_str(raw.get("universe"), "all", 64)
        out["sector"] = _clean_str(raw.get("sector"), "all", 80)

        src = _clean_str(raw.get("sourceSignal"), "all", 24).lower()
        out["sourceSignal"] = src if src in cls.ALLOWED_DASHBOARD_SOURCES else "all"

        out["anchorDate"] = _clean_str(raw.get("anchorDate"), "all", 32)

        hz = _clean_str(raw.get("horizon"), "2d", 8).lower()
        out["horizon"] = hz if hz in cls.ALLOWED_DASHBOARD_HORIZONS else "2d"

        mode = _clean_str(raw.get("mode"), "directional", 24).lower()
        out["mode"] = mode if mode in cls.ALLOWED_DASHBOARD_MODES else "directional"

        metric_range = _clean_str(raw.get("metricRange"), "all", 32)
        allowed_ranges = cls.ALLOWED_METRIC_RANGES.get(out["mode"], frozenset({"all"}))
        out["metricRange"] = metric_range if metric_range in allowed_ranges else "all"
        out["metricMin"] = _clean_num_str(raw.get("metricMin"))
        out["metricMax"] = _clean_num_str(raw.get("metricMax"))

        sort = _clean_str(raw.get("metricSort"), "none", 16).lower()
        out["metricSort"] = sort if sort in cls.ALLOWED_DASHBOARD_SORTS else "none"

        out["minIc"] = _clean_num_str(raw.get("minIc"), lo=-1.0, hi=1.0)
        out["minHitRate"] = _clean_num_str(raw.get("minHitRate"), lo=0.0, hi=100.0)
        out["keepUnrated"] = _clean_bool(raw.get("keepUnrated"), default=False)
        out["shortlistOnly"] = _clean_bool(raw.get("shortlistOnly"), default=False)
        out["collapsed"] = _clean_bool(raw.get("collapsed"), default=False)
        return out

    def _load_dashboard_filters_doc_unlocked(self, conn: sqlite3.Connection) -> Dict[str, Any]:
        row = conn.execute(
            "SELECT value FROM app_settings WHERE key = ?",
            (self.DASHBOARD_FILTERS_SETTING_KEY,),
        ).fetchone()
        raw_doc: Dict[str, Any] = {}
        if row and row["value"]:
            try:
                parsed = json.loads(row["value"])
                if isinstance(parsed, dict):
                    raw_doc = parsed
            except (TypeError, ValueError):
                raw_doc = {}

        active = self.sanitize_dashboard_filter_state(raw_doc.get("active"))
        presets_out: List[Dict[str, Any]] = []
        raw_presets = raw_doc.get("presets")
        if isinstance(raw_presets, list):
            seen_names = set()
            for item in raw_presets[: self.MAX_DASHBOARD_FILTER_PRESETS]:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()[:60]
                if not name or name.lower() in seen_names:
                    continue
                seen_names.add(name.lower())
                presets_out.append(
                    {
                        "name": name,
                        "filters": self.sanitize_dashboard_filter_state(item.get("filters")),
                        "saved_at": str(item.get("saved_at") or ""),
                    }
                )

        active_preset_name = str(raw_doc.get("activePresetName") or "").strip()[:60]
        if active_preset_name:
            matched_preset = next(
                (p for p in presets_out if p["name"].lower() == active_preset_name.lower()),
                None,
            )
            active_preset_name = matched_preset["name"] if matched_preset is not None else ""

        return {
            "active": active,
            "activePresetName": active_preset_name,
            "presets": presets_out,
            "updated_at": str(raw_doc.get("updated_at") or ""),
        }

    def _save_dashboard_filters_doc_unlocked(
        self, conn: sqlite3.Connection, doc: Dict[str, Any]
    ) -> Dict[str, Any]:
        doc["updated_at"] = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO app_settings (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (self.DASHBOARD_FILTERS_SETTING_KEY, safe_json_dumps(doc)),
        )
        if conn.isolation_level is not None:
            conn.commit()
        return doc

    def get_dashboard_filter_settings(self) -> Dict[str, Any]:
        """Returns persisted active dashboard filters and named presets."""
        with self._lock, self._connection() as conn:
            return self._load_dashboard_filters_doc_unlocked(conn)

    def save_dashboard_filter_settings(
        self,
        active: Dict[str, Any],
        active_preset_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persists active dashboard filter state so it survives app restarts."""
        if not isinstance(active, dict):
            raise ValueError("Field 'active' must be a JSON object.")
        if active_preset_name is not None and not isinstance(active_preset_name, str):
            raise ValueError("Field 'activePresetName' must be a string.")
        with self._lock, self._immediate_transaction() as conn:
            doc = self._load_dashboard_filters_doc_unlocked(conn)
            doc["active"] = self.sanitize_dashboard_filter_state(active)
            if active_preset_name is not None:
                clean_name = active_preset_name.strip()[:60]
                matched_preset = (
                    next(
                        (p for p in doc["presets"] if p["name"].lower() == clean_name.lower()),
                        None,
                    )
                    if clean_name
                    else None
                )
                doc["activePresetName"] = (
                    matched_preset["name"] if matched_preset is not None else ""
                )
            return self._save_dashboard_filters_doc_unlocked(conn, doc)

    def save_dashboard_filter_preset(
        self, name: str, filters: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Creates or updates a named dashboard filter preset and marks it active."""
        if not isinstance(name, str):
            raise ValueError("Preset name must be a string.")
        if any(ord(c) < 32 or ord(c) == 127 for c in name):
            raise ValueError("Preset name cannot contain control characters.")
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Preset name cannot be empty.")
        if len(clean_name) > 60:
            raise ValueError("Preset name must be 60 characters or fewer.")
        if clean_name in (".", ".."):
            raise ValueError("Preset name cannot be '.' or '..'.")
        if "/" in clean_name or "\\" in clean_name:
            raise ValueError("Preset name cannot contain '/' or '\\'.")
        if not isinstance(filters, dict):
            raise ValueError("Field 'filters' must be a JSON object.")

        sanitized = self.sanitize_dashboard_filter_state(filters)
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock, self._immediate_transaction() as conn:
            doc = self._load_dashboard_filters_doc_unlocked(conn)
            presets = list(doc["presets"])
            idx = next(
                (i for i, p in enumerate(presets) if p["name"].lower() == clean_name.lower()),
                None,
            )
            entry = {"name": clean_name, "filters": sanitized, "saved_at": now_iso}
            if idx is not None:
                presets[idx] = entry
            else:
                if len(presets) >= self.MAX_DASHBOARD_FILTER_PRESETS:
                    raise ValueError(
                        f"Maximum of {self.MAX_DASHBOARD_FILTER_PRESETS} saved filter presets reached."
                    )
                presets.append(entry)
            doc["presets"] = presets
            doc["active"] = sanitized
            doc["activePresetName"] = clean_name
            return self._save_dashboard_filters_doc_unlocked(conn, doc)

    def delete_dashboard_filter_preset(self, name: str) -> Dict[str, Any]:
        """Deletes a named dashboard filter preset by name (case-insensitive)."""
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("Preset name cannot be empty.")

        with self._lock, self._immediate_transaction() as conn:
            doc = self._load_dashboard_filters_doc_unlocked(conn)
            before = len(doc["presets"])
            doc["presets"] = [
                p for p in doc["presets"] if p["name"].lower() != clean_name.lower()
            ]
            if len(doc["presets"]) == before:
                raise KeyError(f"Filter preset '{clean_name}' not found.")
            if doc["activePresetName"].lower() == clean_name.lower():
                doc["activePresetName"] = ""
            return self._save_dashboard_filters_doc_unlocked(conn, doc)

    @staticmethod
    def _row_to_prediction(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        milestones = json.loads(d["milestones_json"])
        summary = json.loads(d["summary_json"])
        if isinstance(summary, dict):
            horizons = summary.get("horizons")
            if isinstance(horizons, dict):
                d3 = horizons.get("3d")
                if isinstance(d3, dict) and summary.get("cum3d_ret_50") is None:
                    summary["cum3d_ret_10"] = d3.get("ret_10")
                    summary["cum3d_ret_25"] = d3.get("ret_25")
                    summary["cum3d_ret_50"] = d3.get("ret_50")
                    summary["cum3d_ret_75"] = d3.get("ret_75")
                    summary["cum3d_ret_90"] = d3.get("ret_90")
                    summary["price_3d_10"] = d3.get("price_10")
                    summary["price_3d_25"] = d3.get("price_25")
                    summary["price_3d_50"] = d3.get("price_50")
                    summary["price_3d_75"] = d3.get("price_75")
                    summary["price_3d_90"] = d3.get("price_90")
                    summary["volatility_spread_3d"] = d3.get("spread_80")
                    summary["skew_3d"] = d3.get("skew")
                d5 = horizons.get("5d")
                if isinstance(d5, dict) and summary.get("cum5d_ret_10") is None:
                    summary["cum5d_ret_10"] = d5.get("ret_10")
                    summary["cum5d_ret_90"] = d5.get("ret_90")
                    summary["price_5d_10"] = d5.get("price_10")
                    summary["price_5d_90"] = d5.get("price_90")
                    summary["volatility_spread_5d"] = d5.get("spread_80")
                    summary["skew_5d"] = d5.get("skew")

        ens = None
        if d.get("ensemble_json"):
            try:
                ens = json.loads(d["ensemble_json"])
            except Exception:
                ens = None

        return {
            "id": d["id"],
            "ticker": d["ticker"],
            "name": d.get("name") or d["ticker"],
            "sector": d.get("sector") or "Equities",
            "universe": d.get("universe") or "custom",
            "is_index": bool(d.get("is_index", 0)),
            "created_at": d["created_at"],
            "anchor_date": to_yyyy_mm_dd(d["anchor_date"]),
            "anchor_close": float(d["anchor_close"]),
            "source": d["source"],
            "screen_run_id": d.get("screen_run_id"),
            "screen_category": d.get("screen_category"),
            "model_type": d.get("model_type") or "patchtst",
            "checkpoint_path": d.get("checkpoint_path") or "",
            "run_id": d.get("run_id") or "default",
            "lookback": int(d.get("lookback", 60)),
            "num_samples": int(d.get("num_samples", 1)),
            "mc_dropout": bool(d.get("mc_dropout", 0)),
            "market_resampling": bool(d.get("market_resampling", 1)),
            "milestones": milestones,
            "quantiles": json.loads(d["quantiles_json"]),
            "cone": json.loads(d["cone_json"]),
            "summary": summary,
            "resolution": d.get("resolution") or "1d",
            "horizon_unit": d.get("horizon_unit") or "d",
            "anchor_timestamp": d.get("anchor_timestamp"),
            "ensemble": ens,
        }

    def save_prediction(
        self,
        ticker: str,
        anchor_date: str,
        anchor_close: float,
        milestones: List[int],
        quantiles: List[float],
        cone: Dict[str, Any],
        summary: Dict[str, Any],
        name: Optional[str] = None,
        sector: Optional[str] = None,
        universe: Optional[str] = None,
        is_index: bool = False,
        source: str = "manual",
        screen_run_id: Optional[int] = None,
        screen_category: Optional[str] = None,
        model_type: str = "market_query",
        checkpoint_path: str = "",
        run_id: Optional[str] = None,
        lookback: int = 60,
        num_samples: int = 1,
        mc_dropout: bool = False,
        market_resampling: bool = True,
        created_at: Optional[str] = None,
        resolution: str = "1d",
        horizon_unit: str = "d",
        anchor_timestamp: Optional[str] = None,
        ensemble: Optional[Dict[str, Any] | List[Any]] = None,
    ) -> Dict[str, Any]:
        """Inserts a prediction record and returns the stored dict."""
        ticker_clean = ticker.upper().strip()
        now_iso = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        run_identifier = run_id or "default"
        res = resolution or "1d"
        hunit = horizon_unit or "d"
        ensemble_json_str = safe_json_dumps(ensemble) if ensemble is not None else None

        with self._lock, self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions (
                    ticker, name, sector, universe, is_index,
                    created_at, anchor_date, anchor_close,
                    source, screen_run_id, screen_category,
                    model_type, checkpoint_path, run_id, lookback,
                    num_samples, mc_dropout, market_resampling,
                    milestones_json, quantiles_json, cone_json, summary_json,
                    resolution, horizon_unit, anchor_timestamp, ensemble_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker_clean,
                    name or ticker_clean,
                    sector or "Equities",
                    universe or "custom",
                    1 if is_index else 0,
                    now_iso,
                    to_yyyy_mm_dd(anchor_date),
                    float(anchor_close),
                    source,
                    screen_run_id,
                    screen_category,
                    model_type,
                    checkpoint_path,
                    run_identifier,
                    int(lookback),
                    int(num_samples),
                    1 if mc_dropout else 0,
                    1 if market_resampling else 0,
                    safe_json_dumps(milestones),
                    safe_json_dumps(quantiles),
                    safe_json_dumps(cone),
                    safe_json_dumps(summary),
                    res,
                    hunit,
                    anchor_timestamp,
                    ensemble_json_str,
                ),
            )
            pred_id = cur.lastrowid
            conn.commit()

            row = conn.execute(
                "SELECT * FROM predictions WHERE id = ?", (pred_id,)
            ).fetchone()
            return self._row_to_prediction(row)

    def save_screening_run(
        self,
        universe: str,
        top_n: int,
        min_price: float,
        interval: str,
        total_candidates: int,
        total_screened: int,
        checkpoint_path: str,
        duration_sec: float,
        results_payload: Dict[str, Any],
        hit_predictions: List[Dict[str, Any]],
        run_id: Optional[str] = None,
        resolution: Optional[str] = None,
        horizon_unit: str = "d",
        anchor_timestamp: Optional[str] = None,
        ensemble: Optional[Dict[str, Any] | List[Any]] = None,
    ) -> Dict[str, Any]:
        """Saves a screening run and stores prediction records for its hits."""
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        run_identifier = run_id or "default"
        res = resolution or interval or "1d"
        hunit = horizon_unit or "d"
        ensemble_json_str = safe_json_dumps(ensemble) if ensemble is not None else None

        with self._lock, self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO screening_runs (
                    created_at, universe, top_n, min_price, interval,
                    total_candidates, total_screened, checkpoint_path, run_id,
                    duration_sec, results_json, resolution, horizon_unit,
                    anchor_timestamp, ensemble_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    universe,
                    int(top_n),
                    float(min_price),
                    interval,
                    int(total_candidates),
                    int(total_screened),
                    checkpoint_path,
                    run_identifier,
                    round(float(duration_sec), 3),
                    safe_json_dumps(results_payload),
                    res,
                    hunit,
                    anchor_timestamp,
                    ensemble_json_str,
                ),
            )
            screening_db_id = cur.lastrowid

            # Insert associated screen-hit predictions in the same transaction
            for hp in hit_predictions:
                hp_res = hp.get("resolution") or res
                hp_hunit = hp.get("horizon_unit") or hunit
                hp_ts = hp.get("anchor_timestamp") or anchor_timestamp
                hp_ens = hp.get("ensemble") if "ensemble" in hp else ensemble
                hp_ens_json = safe_json_dumps(hp_ens) if hp_ens is not None else None

                conn.execute(
                    """
                    INSERT INTO predictions (
                        ticker, name, sector, universe, is_index,
                        created_at, anchor_date, anchor_close,
                        source, screen_run_id, screen_category,
                        model_type, checkpoint_path, run_id, lookback,
                        num_samples, mc_dropout, market_resampling,
                        milestones_json, quantiles_json, cone_json, summary_json,
                        resolution, horizon_unit, anchor_timestamp, ensemble_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        hp["ticker"].upper().strip(),
                        hp.get("name") or hp["ticker"],
                        hp.get("sector") or "Equities",
                        hp.get("universe") or universe,
                        1 if hp.get("is_index") else 0,
                        now_iso,
                        to_yyyy_mm_dd(hp["anchor_date"]),
                        float(hp["anchor_close"]),
                        "screen",
                        screening_db_id,
                        hp.get("screen_category", "screen"),
                        hp.get("model_type", "market_query"),
                        checkpoint_path,
                        run_identifier,
                        int(hp.get("lookback", 60)),
                        1,
                        0,
                        0,
                        safe_json_dumps(hp["milestones"]),
                        safe_json_dumps(hp["quantiles"]),
                        safe_json_dumps(hp["cone"]),
                        safe_json_dumps(hp["summary"]),
                        hp_res,
                        hp_hunit,
                        hp_ts,
                        hp_ens_json,
                    ),
                )

            conn.commit()
            return self.get_screening_run(screening_db_id)  # type: ignore

    def get_stock_predictions(
        self,
        ticker: str,
        limit: int = 200,
        model_run: Optional[str] = None,
        resolution: Optional[str] = None,
        horizon_unit: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Returns all stored predictions (manual + screen hits) for a stock, optionally filtered."""
        ticker_clean = ticker.upper().strip()
        clauses = ["ticker = ?"]
        params: List[Any] = [ticker_clean]
        if model_run and model_run != "all":
            clauses.append("run_id = ?")
            params.append(model_run)
        if resolution and resolution != "all":
            clauses.append("resolution = ?")
            params.append(resolution)
        if horizon_unit and horizon_unit != "all":
            clauses.append("horizon_unit = ?")
            params.append(horizon_unit)

        where_sql = f"WHERE {' AND '.join(clauses)}"
        params.append(int(limit))

        with self._lock, self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM predictions
                {where_sql}
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            return [self._row_to_prediction(r) for r in rows]

    def get_prediction_by_id(self, pred_id: int) -> Optional[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM predictions WHERE id = ?", (int(pred_id),)
            ).fetchone()
            return self._row_to_prediction(row) if row else None

    def delete_prediction(self, pred_id: int) -> bool:
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                "DELETE FROM predictions WHERE id = ?", (int(pred_id),)
            )
            conn.commit()
            return cur.rowcount > 0

    def delete_screening_run(self, run_id: int) -> bool:
        with self._lock, self._connection() as conn:
            conn.execute(
                "DELETE FROM predictions WHERE screen_run_id = ?", (int(run_id),)
            )
            cur = conn.execute(
                "DELETE FROM screening_runs WHERE id = ?", (int(run_id),)
            )
            conn.commit()
            return cur.rowcount > 0

    def get_tracked_stocks(
        self,
        model_run: Optional[str] = None,
        resolution: Optional[str] = None,
        horizon_unit: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Returns a summary list of all stocks that currently have predictions or screen hits."""
        clauses = []
        params: List[Any] = []
        if model_run and model_run != "all":
            clauses.append("run_id = ?")
            params.append(model_run)
        if resolution and resolution != "all":
            clauses.append("resolution = ?")
            params.append(resolution)
        if horizon_unit and horizon_unit != "all":
            clauses.append("horizon_unit = ?")
            params.append(horizon_unit)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock, self._connection() as conn:
            query = f"""
            WITH base AS (
                SELECT *
                FROM predictions
                {where_sql}
            ),
            ranked AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY ticker
                        ORDER BY anchor_date DESC, id DESC
                    ) AS rn
                FROM base
            ),
            stats AS (
                SELECT
                    ticker,
                    COUNT(*) AS total_predictions,
                    SUM(CASE WHEN source = 'manual' THEN 1 ELSE 0 END) AS manual_count,
                    SUM(CASE WHEN source = 'screen' THEN 1 ELSE 0 END) AS screen_hit_count,
                    GROUP_CONCAT(DISTINCT CASE WHEN screen_category IS NOT NULL AND screen_category != '' THEN screen_category ELSE NULL END) AS screen_categories_csv,
                    MAX(created_at) AS latest_created_at
                FROM base
                GROUP BY ticker
            )
            SELECT
                r.*,
                s.total_predictions,
                s.manual_count,
                s.screen_hit_count,
                s.screen_categories_csv
            FROM ranked r
            JOIN stats s ON r.ticker = s.ticker
            WHERE r.rn = 1
            ORDER BY s.latest_created_at DESC, r.ticker ASC
            """
            rows = conn.execute(query, tuple(params)).fetchall()

            tracked: List[Dict[str, Any]] = []
            for r in rows:
                latest_pred = self._row_to_prediction(r)
                raw_cats = r["screen_categories_csv"]
                categories = [c.strip() for c in raw_cats.split(",") if c.strip()] if raw_cats else []

                tracked.append(
                    {
                        "ticker": latest_pred["ticker"],
                        "name": latest_pred["name"],
                        "sector": latest_pred["sector"],
                        "universe": latest_pred["universe"],
                        "is_index": latest_pred["is_index"],
                        "total_predictions": int(r["total_predictions"]),
                        "manual_count": int(r["manual_count"]),
                        "screen_hit_count": int(r["screen_hit_count"]),
                        "screen_categories": categories,
                        "latest_prediction_id": latest_pred["id"],
                        "latest_created_at": latest_pred["created_at"],
                        "latest_anchor_date": latest_pred["anchor_date"],
                        "latest_anchor_close": latest_pred["anchor_close"],
                        "latest_source": latest_pred["source"],
                        "latest_screen_category": latest_pred["screen_category"],
                        "latest_run_id": latest_pred.get("run_id") or "default",
                        "latest_summary": latest_pred["summary"],
                        "latest_resolution": latest_pred.get("resolution", "1d"),
                        "latest_horizon_unit": latest_pred.get("horizon_unit", "d"),
                        "latest_anchor_timestamp": latest_pred.get("anchor_timestamp"),
                        "latest_ensemble": latest_pred.get("ensemble"),
                    }
                )
            return tracked

    def get_prediction_history(
        self,
        limit: int = 100,
        source: Optional[str] = None,
        ticker: Optional[str] = None,
        model_run: Optional[str] = None,
        resolution: Optional[str] = None,
        horizon_unit: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Returns history of specific prediction calls (and/or screen hit predictions)."""
        clauses = []
        params: List[Any] = []
        if source and source != "all":
            clauses.append("source = ?")
            params.append(source)
        if ticker:
            clauses.append("ticker = ?")
            params.append(ticker.upper().strip())
        if model_run and model_run != "all":
            clauses.append("run_id = ?")
            params.append(model_run)
        if resolution and resolution != "all":
            clauses.append("resolution = ?")
            params.append(resolution)
        if horizon_unit and horizon_unit != "all":
            clauses.append("horizon_unit = ?")
            params.append(horizon_unit)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))

        with self._lock, self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM predictions
                {where_sql}
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
            return [self._row_to_prediction(r) for r in rows]

    def get_screening_history(
        self,
        limit: int = 50,
        model_run: Optional[str] = None,
        resolution: Optional[str] = None,
        horizon_unit: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Returns summary list of all historical screening calls."""
        clauses = []
        params: List[Any] = []
        if model_run and model_run != "all":
            clauses.append("run_id = ?")
            params.append(model_run)
        if resolution and resolution != "all":
            clauses.append("resolution = ?")
            params.append(resolution)
        if horizon_unit and horizon_unit != "all":
            clauses.append("horizon_unit = ?")
            params.append(horizon_unit)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))

        with self._lock, self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    id, created_at, universe, top_n, min_price, interval,
                    total_candidates, total_screened, checkpoint_path, run_id,
                    duration_sec, results_json, resolution, horizon_unit,
                    anchor_timestamp, ensemble_json
                FROM screening_runs
                {where_sql}
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()

            history: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                res = json.loads(d.pop("results_json", "{}"))
                top_bull = res.get("top_bullish", [])
                top_bear = res.get("top_bearish", [])
                top_vol = res.get("top_volatility", [])
                indexes = res.get("indexes", [])

                ens = None
                if d.get("ensemble_json"):
                    try:
                        ens = json.loads(d["ensemble_json"])
                    except Exception:
                        ens = None

                history.append(
                    {
                        **d,
                        "run_id": d.get("run_id") or "default",
                        "resolution": d.get("resolution") or "1d",
                        "horizon_unit": d.get("horizon_unit") or "d",
                        "anchor_timestamp": d.get("anchor_timestamp"),
                        "ensemble": ens,
                        "milestones": res.get("milestones", [1, 2]),
                        "bullish_count": len(top_bull),
                        "bearish_count": len(top_bear),
                        "volatility_count": len(top_vol),
                        "index_count": len(indexes),
                        "top_bullish_preview": [
                            {
                                "ticker": x["ticker"],
                                "name": x.get("name", x["ticker"]),
                                "cum2d_ret_50": x.get("cum2d_ret_50", 0.0),
                            }
                            for x in top_bull[:3]
                        ],
                        "top_bearish_preview": [
                            {
                                "ticker": x["ticker"],
                                "name": x.get("name", x["ticker"]),
                                "cum2d_ret_50": x.get("cum2d_ret_50", 0.0),
                            }
                            for x in top_bear[:3]
                        ],
                    }
                )
            return history

    def get_screening_run(self, run_id: int) -> Optional[Dict[str, Any]]:
        """Returns full details of a specific screening call."""
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM screening_runs WHERE id = ?", (int(run_id),)
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            res = json.loads(d.pop("results_json", "{}"))
            if isinstance(res, dict):
                ms = res.get("milestones", [1, 2])
                has_20d = isinstance(ms, list) and (20 in ms)
                has_3d = isinstance(ms, list) and (3 in ms)
                for cat_key in ("top_bullish", "top_bearish", "top_volatility", "indexes"):
                    items = res.get(cat_key)
                    if isinstance(items, list):
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            if has_3d and item.get("cum3d_ret_50") is None and "ret_3d_50" in item:
                                item["cum3d_ret_50"] = item.get("ret_3d_50")
                                item["cum3d_ret_10"] = item.get("ret_3d_10")
                                item["cum3d_ret_90"] = item.get("ret_3d_90")
                            if not has_20d and "ret_20d_50" not in item:
                                item["cum20d_ret_50"] = None
                                item["price_20d_10"] = None
                                item["price_20d_50"] = None
                                item["price_20d_90"] = None

            ens = None
            if d.get("ensemble_json"):
                try:
                    ens = json.loads(d["ensemble_json"])
                except Exception:
                    ens = None

            return {
                **d,
                "run_id": d.get("run_id") or "default",
                "resolution": d.get("resolution") or "1d",
                "horizon_unit": d.get("horizon_unit") or "d",
                "anchor_timestamp": d.get("anchor_timestamp"),
                "ensemble": ens,
                "results": res,
            }

    def get_counts(
        self,
        model_run: Optional[str] = None,
        resolution: Optional[str] = None,
        horizon_unit: Optional[str] = None,
    ) -> Dict[str, int]:
        clauses = []
        params: List[Any] = []
        if model_run and model_run != "all":
            clauses.append("run_id = ?")
            params.append(model_run)
        if resolution and resolution != "all":
            clauses.append("resolution = ?")
            params.append(resolution)
        if horizon_unit and horizon_unit != "all":
            clauses.append("horizon_unit = ?")
            params.append(horizon_unit)

        where_pred = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        where_screen = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock, self._connection() as conn:
            total_preds = conn.execute(
                f"SELECT COUNT(*) FROM predictions {where_pred}", tuple(params)
            ).fetchone()[0]
            manual_clauses = ["source = 'manual'"] + clauses
            manual_preds = conn.execute(
                f"SELECT COUNT(*) FROM predictions WHERE {' AND '.join(manual_clauses)}",
                tuple(params),
            ).fetchone()[0]
            screen_clauses = ["source = 'screen'"] + clauses
            screen_preds = conn.execute(
                f"SELECT COUNT(*) FROM predictions WHERE {' AND '.join(screen_clauses)}",
                tuple(params),
            ).fetchone()[0]
            screen_runs = conn.execute(
                f"SELECT COUNT(*) FROM screening_runs {where_screen}", tuple(params)
            ).fetchone()[0]
            tracked_stocks = conn.execute(
                f"SELECT COUNT(DISTINCT ticker) FROM predictions {where_pred}",
                tuple(params),
            ).fetchone()[0]
            saved_ensembles = conn.execute(
                "SELECT COUNT(*) FROM model_configs WHERE kind = 'ensemble'"
            ).fetchone()[0]
            shortlist_count = conn.execute(
                "SELECT COUNT(*) FROM shortlist"
            ).fetchone()[0]
            return {
                "total_predictions": int(total_preds),
                "manual_predictions": int(manual_preds),
                "screen_hit_predictions": int(screen_preds),
                "screening_runs": int(screen_runs),
                "tracked_stocks": int(tracked_stocks),
                "saved_ensembles": int(saved_ensembles),
                "shortlist_count": int(shortlist_count),
            }

    @staticmethod
    def _row_to_model_config(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        return {
            "config_id": d["config_id"],
            "name": d["name"],
            "kind": d.get("kind") or "ensemble",
            "resolution": d.get("resolution") or "1d",
            "horizon_unit": d.get("horizon_unit") or "d",
            "milestones": json.loads(d["milestones_json"]) if d.get("milestones_json") else [],
            "quantiles": json.loads(d["quantiles_json"]) if d.get("quantiles_json") else [],
            "members": json.loads(d["members_json"]) if d.get("members_json") else [],
            "optimizer_mode": d.get("optimizer_mode") or "composite_ic_calib",
            "notes": d.get("notes") or "",
            "is_pinned": bool(d.get("is_pinned", 0)),
            "created_at": d["created_at"],
            "updated_at": d["updated_at"],
        }

    @staticmethod
    def _row_to_model_evaluation(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        members_snap = None
        if d.get("members_snapshot_json") is not None:
            try:
                members_snap = json.loads(d["members_snapshot_json"])
            except Exception:
                members_snap = None
        return {
            "id": int(d["id"]),
            "config_id": d["config_id"],
            "kind": d.get("kind") or "single",
            "created_at": d["created_at"],
            "window_start": d["window_start"],
            "window_end": d["window_end"],
            "trading_days": int(d.get("trading_days", 63)),
            "queries_per_date": int(d.get("queries_per_date", 256)),
            "top_k": int(d.get("top_k", 5)),
            "is_strictly_oos": bool(d.get("is_strictly_oos", 1)),
            "screen_mode": d.get("screen_mode") or ("multi_pass" if int(d.get("num_passes") or 1) > 1 else "single"),
            "num_passes": int(d.get("num_passes") or 1),
            "cohort_fraction": float(d["cohort_fraction"]) if d.get("cohort_fraction") is not None else 1.0,
            "ranking_mode": d.get("ranking_mode") or "q50",
            "risk_free_rate": float(d["risk_free_rate"]) if d.get("risk_free_rate") is not None else 0.04,
            "eval_source": d.get("eval_source") or "rolling_backtest",
            "position_mode": d.get("position_mode") or "long_only",
            "long_k": int(d["long_k"]) if d.get("long_k") is not None else int(d.get("top_k", 5)),
            "short_k": int(d["short_k"]) if d.get("short_k") is not None else 0,
            "short_borrow_rate": float(d["short_borrow_rate"]) if d.get("short_borrow_rate") is not None else 0.005,
            "metrics": json.loads(d["metrics_json"]) if d.get("metrics_json") else {},
            "equity_curves": json.loads(d["equity_curves_json"]) if d.get("equity_curves_json") else {},
            "members_snapshot": members_snap,
        }

    @staticmethod
    def _row_to_shortlist(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        tags = []
        if d.get("tags_json"):
            try:
                tags = json.loads(d["tags_json"])
            except Exception:
                tags = []
        return {
            "ticker": d["ticker"],
            "name": d.get("name") or d["ticker"],
            "sector": d.get("sector") or "Equities",
            "universe": d.get("universe") or "custom",
            "added_at": d["added_at"],
            "anchor_price": float(d["anchor_price"]) if d.get("anchor_price") is not None else None,
            "source_config_id": d.get("source_config_id"),
            "note": d.get("note") or "",
            "tags": tags,
        }

    def save_model_config(
        self,
        config_id: str,
        name: str,
        kind: str = "ensemble",
        resolution: str = "1d",
        horizon_unit: str = "d",
        milestones: Optional[List[int]] = None,
        quantiles: Optional[List[float]] = None,
        members: Optional[List[Dict[str, Any]]] = None,
        optimizer_mode: str = "composite_ic_calib",
        notes: str = "",
        is_pinned: bool = False,
    ) -> Dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        milestones_val = milestones if milestones is not None else [1, 2]
        quantiles_val = quantiles if quantiles is not None else [0.1, 0.5, 0.9]
        members_val = members if members is not None else []
        is_pinned_int = 1 if is_pinned else 0

        with self._lock, self._connection() as conn:
            conn.execute(
                """
                INSERT INTO model_configs (
                    config_id, name, kind, resolution, horizon_unit,
                    milestones_json, quantiles_json, members_json,
                    optimizer_mode, notes, is_pinned, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(config_id) DO UPDATE SET
                    name = excluded.name,
                    kind = excluded.kind,
                    resolution = excluded.resolution,
                    horizon_unit = excluded.horizon_unit,
                    milestones_json = excluded.milestones_json,
                    quantiles_json = excluded.quantiles_json,
                    members_json = excluded.members_json,
                    optimizer_mode = excluded.optimizer_mode,
                    notes = excluded.notes,
                    is_pinned = excluded.is_pinned,
                    updated_at = excluded.updated_at
                """,
                (
                    config_id,
                    name,
                    kind,
                    resolution,
                    horizon_unit,
                    safe_json_dumps(milestones_val),
                    safe_json_dumps(quantiles_val),
                    safe_json_dumps(members_val),
                    optimizer_mode,
                    notes,
                    is_pinned_int,
                    now_iso,
                    now_iso,
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM model_configs WHERE config_id = ?", (config_id,)
            ).fetchone()
            return self._row_to_model_config(row)

    def get_model_config(self, config_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM model_configs WHERE config_id = ?", (config_id,)
            ).fetchone()
            return self._row_to_model_config(row) if row else None

    def list_model_configs(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if kind and kind != "all":
            clauses.append("kind = ?")
            params.append(kind)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._lock, self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM model_configs
                {where_sql}
                ORDER BY is_pinned DESC, updated_at DESC
                """,
                tuple(params),
            ).fetchall()
            return [self._row_to_model_config(r) for r in rows]

    def delete_model_config(self, config_id: str) -> bool:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT kind FROM model_configs WHERE config_id = ?", (config_id,)
            ).fetchone()
            is_ensemble = bool(row is not None and row["kind"] == "ensemble")
            cur = conn.execute(
                "DELETE FROM model_configs WHERE config_id = ?", (config_id,)
            )
            if is_ensemble and cur.rowcount > 0:
                conn.execute(
                    "DELETE FROM model_evaluations WHERE config_id = ?", (config_id,)
                )
            conn.commit()
            return cur.rowcount > 0

    def save_model_evaluation(
        self,
        config_id: str,
        kind: str,
        window_start: str,
        window_end: str,
        trading_days: int,
        queries_per_date: int,
        top_k: int,
        is_strictly_oos: bool,
        metrics: Dict[str, Any],
        equity_curves: Dict[str, Any],
        members_snapshot: Optional[List[Dict[str, Any]]] = None,
        screen_mode: str = "single",
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        ranking_mode: str = "q50",
        risk_free_rate: float = 0.04,
        eval_source: str = "rolling_backtest",
        position_mode: Optional[str] = None,
        long_k: Optional[int] = None,
        short_k: int = 0,
        short_borrow_rate: float = 0.005,
        ticker_rows: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        members_snap_json = (
            safe_json_dumps(members_snapshot) if members_snapshot is not None else None
        )
        eff_passes = max(1, int(num_passes))
        eff_mode = str(screen_mode or ("multi_pass" if eff_passes > 1 else "single")).strip()
        eff_long_k = int(top_k) if long_k is None else max(0, int(long_k))
        eff_short_k = max(0, int(short_k or 0))
        raw_pos_mode = str(position_mode).strip() if position_mode is not None else ""
        eff_pos_mode = raw_pos_mode or (
            "long_short"
            if (eff_long_k > 0 and eff_short_k > 0)
            else ("short_only" if eff_short_k > 0 else "long_only")
        )

        with self._lock, self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_evaluations (
                    config_id, kind, created_at, window_start, window_end,
                    trading_days, queries_per_date, top_k, is_strictly_oos,
                    metrics_json, equity_curves_json, members_snapshot_json,
                    screen_mode, num_passes, cohort_fraction, ranking_mode,
                    risk_free_rate, eval_source, position_mode, long_k,
                    short_k, short_borrow_rate
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    config_id,
                    kind or "single",
                    now_iso,
                    str(window_start),
                    str(window_end),
                    int(trading_days),
                    int(queries_per_date),
                    int(top_k),
                    1 if is_strictly_oos else 0,
                    safe_json_dumps(metrics),
                    safe_json_dumps(equity_curves),
                    members_snap_json,
                    eff_mode,
                    eff_passes,
                    float(cohort_fraction),
                    str(ranking_mode or "q50"),
                    float(risk_free_rate),
                    str(eval_source or "rolling_backtest"),
                    eff_pos_mode,
                    eff_long_k,
                    eff_short_k,
                    float(short_borrow_rate if short_borrow_rate is not None else 0.005),
                ),
            )
            eval_id = int(cur.lastrowid)
            if ticker_rows:
                self._insert_ticker_metrics_on_conn(
                    conn=conn,
                    evaluation_id=eval_id,
                    config_id=str(config_id),
                    window_start=str(window_start),
                    window_end=str(window_end),
                    ticker_rows=ticker_rows,
                )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM model_evaluations WHERE id = ?", (eval_id,)
            ).fetchone()
            return self._row_to_model_evaluation(row)

    def get_latest_evaluations_map(self) -> Dict[str, Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                """
                WITH ranked AS (
                    SELECT
                        *,
                        ROW_NUMBER() OVER (
                            PARTITION BY config_id
                            ORDER BY created_at DESC, id DESC
                        ) AS rn
                    FROM model_evaluations
                )
                SELECT * FROM ranked WHERE rn = 1
                """
            ).fetchall()
            return {r["config_id"]: self._row_to_model_evaluation(r) for r in rows}

    def get_model_evaluations(
        self, config_id: str, limit: int = 20
    ) -> List[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM model_evaluations
                WHERE config_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (config_id, int(limit)),
            ).fetchall()
            return [self._row_to_model_evaluation(r) for r in rows]

    def get_model_evaluations_metadata(
        self, config_id: str, limit: int = 25
    ) -> List[Dict[str, Any]]:
        """Lightweight metadata-only query for evaluations (skips metrics_json & equity_curves_json)."""
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    me.id,
                    me.config_id,
                    me.kind,
                    me.created_at,
                    me.window_start,
                    me.window_end,
                    me.trading_days,
                    me.queries_per_date,
                    me.top_k,
                    me.is_strictly_oos,
                    me.screen_mode,
                    me.num_passes,
                    me.cohort_fraction,
                    me.ranking_mode,
                    me.risk_free_rate,
                    me.eval_source,
                    me.position_mode,
                    me.long_k,
                    me.short_k,
                    me.short_borrow_rate,
                    EXISTS (
                        SELECT 1 FROM model_evaluation_ticker_metrics tm
                        WHERE tm.evaluation_id = me.id
                    ) AS has_ticker_metrics
                FROM model_evaluations me
                WHERE me.config_id = ?
                ORDER BY me.created_at DESC, me.id DESC
                LIMIT ?
                """,
                (str(config_id), max(1, int(limit))),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                out.append(
                    {
                        "id": int(d["id"]),
                        "config_id": d["config_id"],
                        "kind": d.get("kind") or "single",
                        "created_at": d["created_at"],
                        "window_start": d["window_start"],
                        "window_end": d["window_end"],
                        "trading_days": int(d.get("trading_days", 63)),
                        "queries_per_date": int(d.get("queries_per_date", 256)),
                        "top_k": int(d.get("top_k", 5)),
                        "is_strictly_oos": bool(d.get("is_strictly_oos", 1)),
                        "screen_mode": d.get("screen_mode")
                        or ("multi_pass" if int(d.get("num_passes") or 1) > 1 else "single"),
                        "num_passes": int(d.get("num_passes") or 1),
                        "cohort_fraction": float(d["cohort_fraction"])
                        if d.get("cohort_fraction") is not None
                        else 1.0,
                        "ranking_mode": d.get("ranking_mode") or "q50",
                        "risk_free_rate": float(d["risk_free_rate"])
                        if d.get("risk_free_rate") is not None
                        else 0.04,
                        "eval_source": d.get("eval_source") or "rolling_backtest",
                        "position_mode": d.get("position_mode") or "long_only",
                        "long_k": int(d["long_k"])
                        if d.get("long_k") is not None
                        else int(d.get("top_k", 5)),
                        "short_k": int(d.get("short_k") or 0),
                        "short_borrow_rate": float(d["short_borrow_rate"])
                        if d.get("short_borrow_rate") is not None
                        else 0.005,
                        "has_ticker_metrics": bool(d.get("has_ticker_metrics", 0)),
                    }
                )
            return out

    def get_model_evaluation_by_id(
        self, evaluation_id: int
    ) -> Optional[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM model_evaluations WHERE id = ?",
                (int(evaluation_id),),
            ).fetchone()
            return self._row_to_model_evaluation(row) if row is not None else None

    def update_model_evaluation_metrics(
        self, evaluation_id: int, metrics: Dict[str, Any]
    ) -> bool:
        """Updates metrics_json for an existing evaluation (e.g., after lazy backfill)."""
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                "UPDATE model_evaluations SET metrics_json = ? WHERE id = ?",
                (safe_json_dumps(metrics), int(evaluation_id)),
            )
            conn.commit()
            return cur.rowcount > 0

    @staticmethod
    def _row_to_ticker_metric(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "evaluation_id": row["evaluation_id"],
            "config_id": row["config_id"],
            "window_start": row["window_start"],
            "window_end": row["window_end"],
            "horizon": row["horizon"],
            "ticker": row["ticker"],
            "name": row["name"] or row["ticker"],
            "sector": row["sector"] or "Unknown",
            "universe": row["universe"] or "custom",
            "region": row["region"] or "AMER",
            "vol_bucket": row["vol_bucket"] or "mid",
            "n_obs": int(row["n_obs"] or 0),
            "n_eff": row["n_eff"],
            "ts_ic_spearman": row["ts_ic_spearman"],
            "ts_ic_pearson": row["ts_ic_pearson"],
            "ic_shrunk": row["ic_shrunk"],
            "ic_t_stat": row["ic_t_stat"],
            "dir_hit_rate": row["dir_hit_rate"],
            "balanced_hit_rate": row["balanced_hit_rate"],
            "hit_rate_lift": row["hit_rate_lift"],
            "pred_pos_rate": row["pred_pos_rate"],
            "actual_pos_rate": row["actual_pos_rate"],
            "sign_bias": row["sign_bias"],
            "mae": row["mae"],
            "mean_bias": row["mean_bias"],
            "cov_80": row["cov_80"],
            "mean_width_80": row["mean_width_80"],
            "realized_vol": row["realized_vol"],
            "topk_long_picks": int(row["topk_long_picks"] or 0),
            "topk_short_picks": int(row["topk_short_picks"] or 0),
            "topk_picks": int(row["topk_picks"] or 0),
            "topk_win_rate": row["topk_win_rate"],
            "topk_avg_ret": row["topk_avg_ret"],
            "topk_pnl_contrib": row["topk_pnl_contrib"],
            "accuracy_tier": row["accuracy_tier"] or "neutral",
        }

    @staticmethod
    def _insert_ticker_metrics_on_conn(
        conn: sqlite3.Connection,
        evaluation_id: int,
        config_id: str,
        window_start: str,
        window_end: str,
        ticker_rows: List[Dict[str, Any]],
    ) -> int:
        """Sanitizes and inserts per-ticker rows onto an active SQLite connection/transaction."""
        if not ticker_rows:
            return 0
        eval_id_int = int(evaluation_id)
        params = []
        for r in ticker_rows:
            sym = str(r.get("ticker") or "").strip().upper()
            h_key = str(r.get("horizon") or "").strip()
            if not sym or not h_key:
                continue
            params.append(
                (
                    eval_id_int,
                    str(config_id),
                    str(window_start),
                    str(window_end),
                    h_key,
                    sym,
                    str(r.get("name") or sym),
                    str(r.get("sector") or "Unknown"),
                    str(r.get("universe") or "custom"),
                    str(r.get("region") or "AMER"),
                    str(r.get("vol_bucket") or "mid"),
                    _safe_int(r.get("n_obs"), 0),
                    _finite_float_or_none(r.get("n_eff")),
                    _finite_float_or_none(r.get("ts_ic_spearman")),
                    _finite_float_or_none(r.get("ts_ic_pearson")),
                    _finite_float_or_none(r.get("ic_shrunk")),
                    _finite_float_or_none(r.get("ic_t_stat")),
                    _finite_float_or_none(r.get("dir_hit_rate")),
                    _finite_float_or_none(r.get("balanced_hit_rate")),
                    _finite_float_or_none(r.get("hit_rate_lift")),
                    _finite_float_or_none(r.get("pred_pos_rate")),
                    _finite_float_or_none(r.get("actual_pos_rate")),
                    _finite_float_or_none(r.get("sign_bias")),
                    _finite_float_or_none(r.get("mae")),
                    _finite_float_or_none(r.get("mean_bias")),
                    _finite_float_or_none(r.get("cov_80")),
                    _finite_float_or_none(r.get("mean_width_80")),
                    _finite_float_or_none(r.get("realized_vol")),
                    _safe_int(r.get("topk_long_picks"), 0),
                    _safe_int(r.get("topk_short_picks"), 0),
                    _safe_int(r.get("topk_picks"), 0),
                    _finite_float_or_none(r.get("topk_win_rate")),
                    _finite_float_or_none(r.get("topk_avg_ret")),
                    _finite_float_or_none(r.get("topk_pnl_contrib")),
                    str(r.get("accuracy_tier") or "neutral"),
                )
            )
        if not params:
            return 0

        conn.execute(
            "DELETE FROM model_evaluation_ticker_metrics WHERE evaluation_id = ?",
            (eval_id_int,),
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO model_evaluation_ticker_metrics (
                evaluation_id, config_id, window_start, window_end, horizon,
                ticker, name, sector, universe, region, vol_bucket,
                n_obs, n_eff, ts_ic_spearman, ts_ic_pearson, ic_shrunk, ic_t_stat,
                dir_hit_rate, balanced_hit_rate, hit_rate_lift, pred_pos_rate,
                actual_pos_rate, sign_bias, mae, mean_bias, cov_80, mean_width_80,
                realized_vol, topk_long_picks, topk_short_picks, topk_picks,
                topk_win_rate, topk_avg_ret, topk_pnl_contrib, accuracy_tier
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?
            )
            """,
            params,
        )
        return len(params)

    def save_evaluation_ticker_metrics(
        self,
        evaluation_id: int,
        config_id: str,
        window_start: str,
        window_end: str,
        ticker_rows: List[Dict[str, Any]],
    ) -> int:
        """Persists full per-ticker accuracy rows for an evaluation inside one transaction."""
        if not ticker_rows:
            return 0
        with self._lock, self._connection() as conn:
            inserted = self._insert_ticker_metrics_on_conn(
                conn=conn,
                evaluation_id=int(evaluation_id),
                config_id=str(config_id),
                window_start=str(window_start),
                window_end=str(window_end),
                ticker_rows=ticker_rows,
            )
            conn.commit()
            return inserted

    def has_evaluation_ticker_metrics(self, evaluation_id: int) -> bool:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM model_evaluation_ticker_metrics WHERE evaluation_id = ? LIMIT 1",
                (int(evaluation_id),),
            ).fetchone()
            return row is not None

    def get_evaluation_ticker_metrics(
        self,
        evaluation_id: int,
        horizon: Optional[str] = None,
        min_obs: int = 0,
        sector: Optional[str] = None,
        region: Optional[str] = None,
        tier: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clauses = ["evaluation_id = ?"]
        params: List[Any] = [int(evaluation_id)]
        if horizon:
            clauses.append("horizon = ?")
            params.append(str(horizon).strip())
        if min_obs and int(min_obs) > 0:
            clauses.append("n_obs >= ?")
            params.append(int(min_obs))
        if sector and str(sector).strip().lower() not in ("all", ""):
            clauses.append("LOWER(sector) = LOWER(?)")
            params.append(str(sector).strip())
        if region and str(region).strip().lower() not in ("all", ""):
            clauses.append("UPPER(region) = UPPER(?)")
            params.append(str(region).strip())
        if tier and str(tier).strip().lower() not in ("all", ""):
            clauses.append("LOWER(accuracy_tier) = LOWER(?)")
            params.append(str(tier).strip())
        if search and str(search).strip():
            escaped = (
                str(search)
                .strip()
                .upper()
                .replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            like = f"%{escaped}%"
            clauses.append(
                "(UPPER(ticker) LIKE ? ESCAPE '\\' OR UPPER(name) LIKE ? ESCAPE '\\' OR UPPER(sector) LIKE ? ESCAPE '\\')"
            )
            params.extend([like, like, like])

        where_sql = " AND ".join(clauses)
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM model_evaluation_ticker_metrics
                WHERE {where_sql}
                ORDER BY
                    CASE WHEN ic_shrunk IS NULL THEN 1 ELSE 0 END ASC,
                    ic_shrunk DESC,
                    n_obs DESC,
                    ticker ASC
                """,
                params,
            ).fetchall()
            return [self._row_to_ticker_metric(r) for r in rows]

    def get_evaluation_horizons_with_ticker_metrics(self, evaluation_id: int) -> List[str]:
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT horizon FROM model_evaluation_ticker_metrics WHERE evaluation_id = ?",
                (int(evaluation_id),),
            ).fetchall()
            return [str(r["horizon"]) for r in rows]

    def get_latest_evaluation_with_ticker_metrics(
        self, config_id: str
    ) -> Optional[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            row = conn.execute(
                """
                SELECT me.*
                FROM model_evaluations me
                WHERE me.config_id = ?
                  AND EXISTS (
                      SELECT 1 FROM model_evaluation_ticker_metrics tm
                      WHERE tm.evaluation_id = me.id
                  )
                ORDER BY me.created_at DESC, me.id DESC
                LIMIT 1
                """,
                (str(config_id),),
            ).fetchone()
            return self._row_to_model_evaluation(row) if row is not None else None

    def get_ticker_reliability_history(
        self,
        ticker: str,
        config_id: Optional[str] = None,
        horizon: Optional[str] = None,
        limit: int = 20,
    ) -> Dict[str, Any]:
        """Returns latest + historical persisted backtest accuracy for a single ticker."""
        sym = str(ticker or "").strip().upper()
        if not sym:
            return {"ticker": "", "available": False, "latest": None, "history": [], "windows_count": 0}

        eff_limit = max(1, min(200, int(limit) if limit is not None else 20))
        req_cfg = str(config_id).strip() if config_id else None
        req_h = str(horizon).strip() if horizon else None

        with self._lock, self._connection() as conn:
            # 1. Resolve target config_id (prefer requested_config_id, else latest evaluated model for this ticker)
            matched_cfg: Optional[str] = None
            if req_cfg:
                if req_h:
                    probe = conn.execute(
                        """
                        SELECT tm.config_id
                        FROM model_evaluation_ticker_metrics tm
                        JOIN model_evaluations me ON me.id = tm.evaluation_id
                        WHERE tm.ticker = ? AND tm.config_id = ? AND tm.horizon = ?
                        ORDER BY me.created_at DESC, tm.evaluation_id DESC
                        LIMIT 1
                        """,
                        (sym, req_cfg, req_h),
                    ).fetchone()
                else:
                    probe = conn.execute(
                        """
                        SELECT tm.config_id
                        FROM model_evaluation_ticker_metrics tm
                        JOIN model_evaluations me ON me.id = tm.evaluation_id
                        WHERE tm.ticker = ? AND tm.config_id = ?
                        ORDER BY me.created_at DESC, tm.evaluation_id DESC
                        LIMIT 1
                        """,
                        (sym, req_cfg),
                    ).fetchone()
                if probe is not None:
                    matched_cfg = str(probe["config_id"])

            if matched_cfg is None:
                if req_h:
                    probe = conn.execute(
                        """
                        SELECT tm.config_id
                        FROM model_evaluation_ticker_metrics tm
                        JOIN model_evaluations me ON me.id = tm.evaluation_id
                        WHERE tm.ticker = ? AND tm.horizon = ?
                        ORDER BY me.created_at DESC, tm.evaluation_id DESC
                        LIMIT 1
                        """,
                        (sym, req_h),
                    ).fetchone()
                else:
                    probe = conn.execute(
                        """
                        SELECT tm.config_id
                        FROM model_evaluation_ticker_metrics tm
                        JOIN model_evaluations me ON me.id = tm.evaluation_id
                        WHERE tm.ticker = ?
                        ORDER BY me.created_at DESC, tm.evaluation_id DESC
                        LIMIT 1
                        """,
                        (sym,),
                    ).fetchone()
                if probe is None:
                    return {
                        "ticker": sym,
                        "available": False,
                        "requested_config_id": req_cfg,
                        "latest": None,
                        "history": [],
                        "windows_count": 0,
                    }
                matched_cfg = str(probe["config_id"])

            # 2. Resolve target horizon BEFORE applying LIMIT (prefer 2d -> 1d -> 5d -> lowest numeric)
            target_h = req_h
            if not target_h:
                latest_eval_row = conn.execute(
                    """
                    SELECT tm.evaluation_id
                    FROM model_evaluation_ticker_metrics tm
                    JOIN model_evaluations me ON me.id = tm.evaluation_id
                    WHERE tm.ticker = ? AND tm.config_id = ?
                    ORDER BY me.created_at DESC, tm.evaluation_id DESC
                    LIMIT 1
                    """,
                    (sym, matched_cfg),
                ).fetchone()
                h_avail: List[str] = []
                if latest_eval_row is not None:
                    h_rows = conn.execute(
                        """
                        SELECT DISTINCT horizon FROM model_evaluation_ticker_metrics
                        WHERE evaluation_id = ? AND ticker = ?
                        """,
                        (int(latest_eval_row["evaluation_id"]), sym),
                    ).fetchall()
                    h_avail = [str(r["horizon"]) for r in h_rows]
                if not h_avail:
                    h_rows = conn.execute(
                        """
                        SELECT DISTINCT horizon FROM model_evaluation_ticker_metrics
                        WHERE ticker = ? AND config_id = ?
                        """,
                        (sym, matched_cfg),
                    ).fetchall()
                    h_avail = [str(r["horizon"]) for r in h_rows]
                target_h = _pick_preferred_horizon(h_avail)

            if not target_h:
                return {
                    "ticker": sym,
                    "available": False,
                    "requested_config_id": req_cfg,
                    "latest": None,
                    "history": [],
                    "windows_count": 0,
                }

            # 3. Query locked to (ticker, matched_cfg, target_h) BEFORE LIMIT
            rows = conn.execute(
                """
                SELECT tm.*, me.created_at AS evaluated_at, me.trading_days, me.screen_mode
                FROM model_evaluation_ticker_metrics tm
                JOIN model_evaluations me ON me.id = tm.evaluation_id
                WHERE tm.ticker = ? AND tm.config_id = ? AND tm.horizon = ?
                ORDER BY me.created_at DESC, tm.evaluation_id DESC
                LIMIT ?
                """,
                (sym, matched_cfg, target_h, eff_limit),
            ).fetchall()

        if not rows:
            return {
                "ticker": sym,
                "available": False,
                "requested_config_id": req_cfg,
                "latest": None,
                "history": [],
                "windows_count": 0,
            }

        history: List[Dict[str, Any]] = []
        for r in rows:
            d = self._row_to_ticker_metric(r)
            d["evaluated_at"] = r["evaluated_at"]
            d["trading_days"] = int(r["trading_days"] or 63)
            d["screen_mode"] = r["screen_mode"] or "single"
            history.append(d)

        latest = history[0]
        # Deduplicate (window_start, window_end) keeping latest evaluation_id per window
        deduped_windows: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for h_item in history:
            w_key = (str(h_item["window_start"]), str(h_item["window_end"]))
            if w_key not in deduped_windows:
                deduped_windows[w_key] = h_item
        unique_window_rows = list(deduped_windows.values())
        ics = [float(h["ts_ic_spearman"]) for h in unique_window_rows if h.get("ts_ic_spearman") is not None]
        hrs = [float(h["dir_hit_rate"]) for h in unique_window_rows if h.get("dir_hit_rate") is not None]
        latest_trading_days = int(latest.get("trading_days") or 63)

        return {
            "ticker": sym,
            "available": True,
            "matched_config_id": matched_cfg,
            "requested_config_id": req_cfg,
            "is_active_model_match": bool(req_cfg and matched_cfg == req_cfg),
            "horizon": target_h,
            "latest": latest,
            "windows_count": len(unique_window_rows),
            "avg_ic_across_history": round(sum(ics) / len(ics), 4) if ics else None,
            "avg_hit_rate_across_history": round(sum(hrs) / len(hrs), 4) if hrs else None,
            "history": history,
            "caveat": (
                f"Based on rolling {latest_trading_days}-day historical backtest samples — use as diagnostic context "
                "rather than a hard exclusion filter to avoid overfitting."
            ),
        }

    def get_tickers_reliability_batch(
        self,
        tickers: List[str],
        config_id: Optional[str] = None,
        horizon: Optional[str] = None,
        allow_model_fallback: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Fast batch lookup of latest persisted reliability stats for a list of tickers."""
        clean = sorted({str(t or "").strip().upper() for t in (tickers or []) if str(t or "").strip()})
        if not clean:
            return {}

        req_cfg = str(config_id).strip() if config_id else None
        req_h = str(horizon).strip() if horizon else None
        resolved_h = req_h
        BATCH_CHUNK = 500

        with self._lock, self._connection() as conn:
            # Resolve target evaluation_id first (fast index lookup, filtered by horizon if specified)
            eval_id: Optional[int] = None
            matched_cfg: Optional[str] = None
            if req_cfg:
                if req_h:
                    row = conn.execute(
                        """
                        SELECT me.id, me.config_id
                        FROM model_evaluations me
                        WHERE me.config_id = ?
                          AND EXISTS (
                              SELECT 1 FROM model_evaluation_ticker_metrics tm
                              WHERE tm.evaluation_id = me.id AND tm.horizon = ?
                          )
                        ORDER BY me.created_at DESC, me.id DESC
                        LIMIT 1
                        """,
                        (req_cfg, req_h),
                    ).fetchone()
                else:
                    row = conn.execute(
                        """
                        SELECT me.id, me.config_id
                        FROM model_evaluations me
                        WHERE me.config_id = ?
                          AND EXISTS (
                              SELECT 1 FROM model_evaluation_ticker_metrics tm
                              WHERE tm.evaluation_id = me.id
                          )
                        ORDER BY me.created_at DESC, me.id DESC
                        LIMIT 1
                        """,
                        (req_cfg,),
                    ).fetchone()
                if row is not None:
                    eval_id = int(row["id"])
                    matched_cfg = str(row["config_id"])
                elif req_h:
                    # Prefer any persisted horizon of the requested model before falling
                    # back to other models (regardless of allow_model_fallback).
                    row = conn.execute(
                        """
                        SELECT me.id, me.config_id
                        FROM model_evaluations me
                        WHERE me.config_id = ?
                          AND EXISTS (
                              SELECT 1 FROM model_evaluation_ticker_metrics tm
                              WHERE tm.evaluation_id = me.id
                          )
                        ORDER BY me.created_at DESC, me.id DESC
                        LIMIT 1
                        """,
                        (req_cfg,),
                    ).fetchone()
                    if row is not None:
                        eval_id = int(row["id"])
                        matched_cfg = str(row["config_id"])
                        resolved_h = None
                if eval_id is None and not allow_model_fallback:
                    return {}

            if eval_id is None:
                if req_h:
                    row = conn.execute(
                        """
                        SELECT me.id, me.config_id
                        FROM model_evaluations me
                        WHERE EXISTS (
                            SELECT 1 FROM model_evaluation_ticker_metrics tm
                            WHERE tm.evaluation_id = me.id AND tm.horizon = ?
                        )
                        ORDER BY me.created_at DESC, me.id DESC
                        LIMIT 1
                        """,
                        (req_h,),
                    ).fetchone()
                else:
                    row = conn.execute(
                        """
                        SELECT me.id, me.config_id
                        FROM model_evaluations me
                        WHERE EXISTS (
                            SELECT 1 FROM model_evaluation_ticker_metrics tm
                            WHERE tm.evaluation_id = me.id
                        )
                        ORDER BY me.created_at DESC, me.id DESC
                        LIMIT 1
                        """
                    ).fetchone()
                if row is None:
                    return {}
                eval_id = int(row["id"])
                matched_cfg = str(row["config_id"])

            # Determine horizon if not specified (deterministically sorted: 2d -> 1d -> 5d -> numeric)
            target_h = resolved_h
            if not target_h:
                h_rows = conn.execute(
                    "SELECT DISTINCT horizon FROM model_evaluation_ticker_metrics WHERE evaluation_id = ?",
                    (eval_id,),
                ).fetchall()
                h_avail = [str(r["horizon"]) for r in h_rows]
                target_h = _pick_preferred_horizon(h_avail)
            if not target_h:
                return {}

            rows: List[sqlite3.Row] = []
            hist_counts: Dict[str, int] = {}
            for start_idx in range(0, len(clean), BATCH_CHUNK):
                chunk = clean[start_idx : start_idx + BATCH_CHUNK]
                placeholders = ",".join("?" for _ in chunk)
                rows.extend(
                    conn.execute(
                        f"""
                        SELECT * FROM model_evaluation_ticker_metrics
                        WHERE evaluation_id = ? AND horizon = ? AND ticker IN ({placeholders})
                        """,
                        [eval_id, target_h, *chunk],
                    ).fetchall()
                )
                c_rows = conn.execute(
                    f"""
                    SELECT ticker, COUNT(DISTINCT window_start || ':' || window_end) AS wc
                    FROM model_evaluation_ticker_metrics
                    WHERE config_id = ? AND horizon = ? AND ticker IN ({placeholders})
                    GROUP BY ticker
                    """,
                    [matched_cfg, target_h, *chunk],
                ).fetchall()
                for cr in c_rows:
                    hist_counts[str(cr["ticker"])] = int(cr["wc"] or 1)

        out: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            d = self._row_to_ticker_metric(r)
            sym = d["ticker"]
            out[sym] = {
                "ticker": sym,
                "config_id": matched_cfg,
                "is_active_model_match": bool(req_cfg and matched_cfg == req_cfg),
                "horizon": d["horizon"],
                "window_start": d["window_start"],
                "window_end": d["window_end"],
                "n_obs": d["n_obs"],
                "n_eff": d["n_eff"],
                "ts_ic_spearman": d["ts_ic_spearman"],
                "ic_shrunk": d["ic_shrunk"],
                "ic_t_stat": d["ic_t_stat"],
                "dir_hit_rate": d["dir_hit_rate"],
                "balanced_hit_rate": d["balanced_hit_rate"],
                "cov_80": d["cov_80"],
                "topk_picks": d["topk_picks"],
                "topk_win_rate": d["topk_win_rate"],
                "topk_pnl_contrib": d["topk_pnl_contrib"],
                "accuracy_tier": d["accuracy_tier"],
                "windows_count": hist_counts.get(sym, 1),
            }
        return out

    def upsert_shortlist_item(
        self,
        ticker: str,
        name: Optional[str] = None,
        sector: Optional[str] = None,
        universe: Optional[str] = None,
        anchor_price: Optional[float] = None,
        source_config_id: Optional[str] = None,
        note: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        ticker_clean = ticker.upper().strip()
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with self._lock, self._immediate_transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM shortlist WHERE ticker = ?", (ticker_clean,)
            ).fetchone()
            if existing is None:
                final_name = name or ticker_clean
                final_sector = sector or "Equities"
                final_universe = universe or "custom"
                final_price = float(anchor_price) if anchor_price is not None else None
                final_source = source_config_id
                final_note = note or ""
                final_tags = tags if tags is not None else []
                conn.execute(
                    """
                    INSERT INTO shortlist (
                        ticker, name, sector, universe, added_at,
                        anchor_price, source_config_id, note, tags_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticker_clean,
                        final_name,
                        final_sector,
                        final_universe,
                        now_iso,
                        final_price,
                        final_source,
                        final_note,
                        safe_json_dumps(final_tags),
                    ),
                )
            else:
                final_name = name if name is not None else existing["name"]
                final_sector = sector if sector is not None else existing["sector"]
                final_universe = universe if universe is not None else existing["universe"]
                final_price = (
                    float(anchor_price) if anchor_price is not None else existing["anchor_price"]
                )
                final_source = (
                    source_config_id if source_config_id is not None else existing["source_config_id"]
                )
                final_note = note if note is not None else (existing["note"] or "")
                final_tags = (
                    tags
                    if tags is not None
                    else (json.loads(existing["tags_json"]) if existing["tags_json"] else [])
                )
                conn.execute(
                    """
                    UPDATE shortlist SET
                        name = ?,
                        sector = ?,
                        universe = ?,
                        anchor_price = ?,
                        source_config_id = ?,
                        note = ?,
                        tags_json = ?
                    WHERE ticker = ?
                    """,
                    (
                        final_name,
                        final_sector,
                        final_universe,
                        final_price,
                        final_source,
                        final_note,
                        safe_json_dumps(final_tags),
                        ticker_clean,
                    ),
                )
            if conn.isolation_level is not None:
                conn.commit()
            row = conn.execute(
                "SELECT * FROM shortlist WHERE ticker = ?", (ticker_clean,)
            ).fetchone()
            return self._row_to_shortlist(row)

    def list_shortlist(self) -> List[Dict[str, Any]]:
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM shortlist
                ORDER BY added_at DESC, ticker ASC
                """
            ).fetchall()
            return [self._row_to_shortlist(r) for r in rows]

    def remove_shortlist_item(self, ticker: str) -> bool:
        ticker_clean = ticker.upper().strip()
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                "DELETE FROM shortlist WHERE ticker = ?", (ticker_clean,)
            )
            conn.commit()
            return cur.rowcount > 0

