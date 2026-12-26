"""Tests for database migration, run_id backfill, v3 schema, and optimized get_tracked_stocks.

Verifies:
1. Pre-existing databases with NULL run_id rows are properly backfilled to 'default'.
2. Pre-existing databases missing run_id columns migrate cleanly on initialization.
3. get_tracked_stocks returns accurate results matching single-stock predictions.
4. Filtering by model_run accurately filters tracked stocks, counts, and categories.
5. Elimination of N+1 query loop: single query execution with window functions.
6. Correctness with multiple stocks, categories, and duplicate hits.
7. v3 schema migration: resolution, horizon_unit, anchor_timestamp, ensemble_json round-trip and upgrade.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any, Dict, List
import unittest
from unittest import mock
import warnings

# Ensure Stock_app root is in sys.path
APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.db import StockAppDatabase


def _create_legacy_db_without_run_id(db_path: Path) -> None:
    """Creates a database schema mimicking the legacy schema before run_id was added."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE screening_runs (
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
            results_json TEXT NOT NULL
        );

        CREATE TABLE predictions (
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
            lookback INTEGER NOT NULL DEFAULT 60,
            num_samples INTEGER NOT NULL DEFAULT 1,
            mc_dropout INTEGER NOT NULL DEFAULT 0,
            market_resampling INTEGER NOT NULL DEFAULT 1,
            milestones_json TEXT NOT NULL,
            quantiles_json TEXT NOT NULL,
            cone_json TEXT NOT NULL,
            summary_json TEXT NOT NULL,
            FOREIGN KEY (screen_run_id) REFERENCES screening_runs(id) ON DELETE CASCADE
        );

        CREATE TABLE app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        INSERT INTO screening_runs (created_at, universe, top_n, min_price, interval, results_json)
        VALUES ('2026-03-01T10:00:00', 'sp500', 5, 10.0, '1d', '{}');
        """
    )
    conn.execute(
        """
        INSERT INTO predictions (
            ticker, name, sector, universe, is_index, created_at, anchor_date,
            anchor_close, source, screen_run_id, screen_category, milestones_json,
            quantiles_json, cone_json, summary_json
        ) VALUES (
            'AAPL', 'Apple Inc', 'Technology', 'sp500', 0, '2026-03-01T10:00:00',
            '2026-03-01', 180.0, 'manual', NULL, NULL, '[]', '[]', '{}', '{"score": 0.8}'
        );
        """
    )
    conn.commit()
    conn.close()


def _create_v2_db_without_v3_columns(db_path: Path) -> None:
    """Creates a database schema having run_id but lacking v3 multi-timeframe/ensemble columns."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE screening_runs (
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
            run_id TEXT DEFAULT 'default'
        );

        CREATE TABLE predictions (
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
            FOREIGN KEY (screen_run_id) REFERENCES screening_runs(id) ON DELETE CASCADE
        );

        CREATE TABLE app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        INSERT INTO predictions (
            ticker, name, sector, universe, is_index, created_at, anchor_date,
            anchor_close, source, screen_run_id, screen_category, milestones_json,
            quantiles_json, cone_json, summary_json, run_id
        ) VALUES (
            'IBM', 'IBM Corp', 'Technology', 'sp500', 0, '2026-03-01T10:00:00',
            '2026-03-01', 140.0, 'manual', NULL, NULL, '[]', '[]', '{}', '{"score": 0.7}', 'default'
        );
        """
    )
    conn.commit()
    conn.close()


def _create_db_with_null_run_id(db_path: Path) -> None:
    """Creates a database where run_id column exists but contains explicit NULL values."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE screening_runs (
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
            run_id TEXT
        );

        CREATE TABLE predictions (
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
            run_id TEXT,
            lookback INTEGER NOT NULL DEFAULT 60,
            num_samples INTEGER NOT NULL DEFAULT 1,
            mc_dropout INTEGER NOT NULL DEFAULT 0,
            market_resampling INTEGER NOT NULL DEFAULT 1,
            milestones_json TEXT NOT NULL,
            quantiles_json TEXT NOT NULL,
            cone_json TEXT NOT NULL,
            summary_json TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        INSERT INTO screening_runs (created_at, universe, top_n, min_price, interval, results_json, run_id)
        VALUES ('2026-03-01T10:00:00', 'sp500', 5, 10.0, '1d', '{}', NULL);
        """
    )
    conn.execute(
        """
        INSERT INTO screening_runs (created_at, universe, top_n, min_price, interval, results_json, run_id)
        VALUES ('2026-03-02T10:00:00', 'sp500', 5, 10.0, '1d', '{}', 'custom_run');
        """
    )
    conn.execute(
        """
        INSERT INTO predictions (
            ticker, name, sector, universe, is_index, created_at, anchor_date,
            anchor_close, source, screen_category, run_id, milestones_json,
            quantiles_json, cone_json, summary_json
        ) VALUES (
            'MSFT', 'Microsoft', 'Technology', 'sp500', 0, '2026-03-01T10:00:00',
            '2026-03-01', 400.0, 'manual', NULL, NULL, '[]', '[]', '{}', '{"score": 0.9}'
        );
        """
    )
    conn.execute(
        """
        INSERT INTO predictions (
            ticker, name, sector, universe, is_index, created_at, anchor_date,
            anchor_close, source, screen_category, run_id, milestones_json,
            quantiles_json, cone_json, summary_json
        ) VALUES (
            'GOOGL', 'Alphabet', 'Technology', 'sp500', 0, '2026-03-02T10:00:00',
            '2026-03-02', 170.0, 'manual', NULL, 'custom_run', '[]', '[]', '{}', '{"score": 0.85}'
        );
        """
    )
    conn.commit()
    conn.close()


class TestDatabaseMigration(unittest.TestCase):
    """Tests schema migration, run_id normalization, and v3 schema upgrade."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_dir = Path(self.tmp_dir.name)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_legacy_db_without_run_id_column_migrates_and_backfills(self) -> None:
        db_path = self.db_dir / "legacy_no_column.db"
        _create_legacy_db_without_run_id(db_path)

        db = StockAppDatabase(db_path)

        with db._connection() as conn:
            pred_cols = {c[1]: c for c in conn.execute("PRAGMA table_info(predictions)").fetchall()}
            self.assertIn("run_id", pred_cols)

            screen_cols = {c[1]: c for c in conn.execute("PRAGMA table_info(screening_runs)").fetchall()}
            self.assertIn("run_id", screen_cols)

            p_rows = conn.execute("SELECT ticker, run_id FROM predictions").fetchall()
            self.assertEqual(len(p_rows), 1)
            self.assertEqual(p_rows[0]["ticker"], "AAPL")
            self.assertEqual(p_rows[0]["run_id"], "default")

            s_rows = conn.execute("SELECT id, run_id FROM screening_runs").fetchall()
            self.assertEqual(len(s_rows), 1)
            self.assertEqual(s_rows[0]["run_id"], "default")

            indexes = [r[1] for r in conn.execute("PRAGMA index_list(predictions)").fetchall()]
            self.assertIn("idx_predictions_run_id", indexes)

    def test_db_with_null_run_id_values_unconditionally_backfilled(self) -> None:
        db_path = self.db_dir / "legacy_null_vals.db"
        _create_db_with_null_run_id(db_path)

        db = StockAppDatabase(db_path)

        with db._connection() as conn:
            msft_row = conn.execute("SELECT run_id FROM predictions WHERE ticker = 'MSFT'").fetchone()
            self.assertEqual(msft_row["run_id"], "default")

            googl_row = conn.execute("SELECT run_id FROM predictions WHERE ticker = 'GOOGL'").fetchone()
            self.assertEqual(googl_row["run_id"], "custom_run")

            s_rows = conn.execute("SELECT id, run_id FROM screening_runs ORDER BY id ASC").fetchall()
            self.assertEqual(s_rows[0]["run_id"], "default")
            self.assertEqual(s_rows[1]["run_id"], "custom_run")

    def test_fresh_db_initializes_with_v3_schema(self) -> None:
        db_path = self.db_dir / "fresh.db"
        db = StockAppDatabase(db_path)

        with db._connection() as conn:
            pred_cols = {c[1]: c for c in conn.execute("PRAGMA table_info(predictions)").fetchall()}
            self.assertIn("run_id", pred_cols)
            self.assertIn("resolution", pred_cols)
            self.assertIn("horizon_unit", pred_cols)
            self.assertIn("anchor_timestamp", pred_cols)
            self.assertIn("ensemble_json", pred_cols)

            screen_cols = {c[1]: c for c in conn.execute("PRAGMA table_info(screening_runs)").fetchall()}
            self.assertIn("run_id", screen_cols)
            self.assertIn("resolution", screen_cols)
            self.assertIn("horizon_unit", screen_cols)

    def test_v3_schema_migration_from_v2(self) -> None:
        """Verifies clean addition of v3 columns (resolution, horizon_unit, anchor_timestamp, ensemble_json)."""
        db_path = self.db_dir / "v2_db.db"
        _create_v2_db_without_v3_columns(db_path)

        # Opening via StockAppDatabase triggers schema upgrade
        db = StockAppDatabase(db_path)

        with db._connection() as conn:
            pred_cols = {c[1]: c for c in conn.execute("PRAGMA table_info(predictions)").fetchall()}
            self.assertIn("resolution", pred_cols)
            self.assertIn("horizon_unit", pred_cols)
            self.assertIn("anchor_timestamp", pred_cols)
            self.assertIn("ensemble_json", pred_cols)

            # Check migrated existing row
            ibm_row = conn.execute("SELECT ticker, resolution, horizon_unit, ensemble_json FROM predictions WHERE ticker = 'IBM'").fetchone()
            self.assertEqual(ibm_row["ticker"], "IBM")
            self.assertEqual(ibm_row["resolution"], "1d")
            self.assertEqual(ibm_row["horizon_unit"], "d")
            self.assertIsNone(ibm_row["ensemble_json"])

    def test_v3_fields_roundtrip_and_filtering(self) -> None:
        """Verifies v3 multi-timeframe and ensemble fields save, retrieve, and filter correctly."""
        db_path = self.db_dir / "v3_roundtrip.db"
        db = StockAppDatabase(db_path)

        ensemble_data = {
            "members": ["champ_model", "deep_model"],
            "weights": [0.65, 0.35],
        }

        saved = db.save_prediction(
            ticker="TSLA",
            name="Tesla Inc",
            sector="Consumer Discretionary",
            universe="sp500",
            anchor_date="2026-03-01",
            anchor_close=250.0,
            milestones=[1, 2, 4],
            quantiles=[0.1, 0.5, 0.9],
            cone={},
            summary={"score": 0.88},
            source="manual",
            run_id="ensemble_run",
            resolution="1h",
            horizon_unit="h",
            anchor_timestamp="2026-03-01T14:30:00",
            ensemble=ensemble_data,
        )

        pred_id = saved["id"]
        fetched = db.get_prediction_by_id(pred_id)
        self.assertIsNotNone(fetched)
        assert fetched is not None
        self.assertEqual(fetched["ticker"], "TSLA")
        self.assertEqual(fetched["resolution"], "1h")
        self.assertEqual(fetched["horizon_unit"], "h")
        self.assertEqual(fetched["anchor_timestamp"], "2026-03-01T14:30:00")
        self.assertEqual(fetched["ensemble"], ensemble_data)

        # Tracked stocks verification
        tracked_1h = db.get_tracked_stocks(resolution="1h")
        self.assertEqual(len(tracked_1h), 1)
        self.assertEqual(tracked_1h[0]["ticker"], "TSLA")
        self.assertEqual(tracked_1h[0]["latest_resolution"], "1h")
        self.assertEqual(tracked_1h[0]["latest_horizon_unit"], "h")
        self.assertEqual(tracked_1h[0]["latest_anchor_timestamp"], "2026-03-01T14:30:00")
        self.assertEqual(tracked_1h[0]["latest_ensemble"], ensemble_data)

        # Resolution filtering: 1d should return 0 stocks
        tracked_1d = db.get_tracked_stocks(resolution="1d")
        self.assertEqual(len(tracked_1d), 0)


class TestGetTrackedStocksAccuracyAndFiltering(unittest.TestCase):
    """Tests get_tracked_stocks correctness and filtering against single-stock predictions."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self.tmp_dir.name) / "test_tracked.db")
        self._populate_test_data()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _populate_test_data(self) -> None:
        dummy_cone = {
            "milestones": [
                {"horizon_days": 1, "prices": {"q50": 100.0}, "returns": {"q50": 0.01}},
                {"horizon_days": 2, "prices": {"q50": 102.0}, "returns": {"q50": 0.02}},
            ]
        }

        # 1. AAPL: 3 predictions under "default" (2 manual, 1 screen hit)
        self.db.save_prediction(
            ticker="AAPL",
            name="Apple Inc",
            sector="Technology",
            universe="sp500",
            anchor_date="2026-03-01",
            anchor_close=180.0,
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
            cone=dummy_cone,
            summary={"score": 0.70},
            source="manual",
            run_id="default",
            created_at="2026-03-01T10:00:00",
        )
        self.db.save_prediction(
            ticker="AAPL",
            name="Apple Inc",
            sector="Technology",
            universe="sp500",
            anchor_date="2026-03-02",
            anchor_close=182.0,
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
            cone=dummy_cone,
            summary={"score": 0.75},
            source="screen",
            screen_category="bullish",
            run_id="default",
            created_at="2026-03-02T10:00:00",
        )
        self.db.save_prediction(
            ticker="AAPL",
            name="Apple Inc",
            sector="Technology",
            universe="sp500",
            anchor_date="2026-03-03",
            anchor_close=185.0,
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
            cone=dummy_cone,
            summary={"score": 0.82},
            source="manual",
            run_id="default",
            created_at="2026-03-03T10:00:00",
        )

        # 2. MSFT: 2 predictions under "run_alpha" (both screen hits with different categories)
        self.db.save_prediction(
            ticker="MSFT",
            name="Microsoft Corp",
            sector="Technology",
            universe="sp500",
            anchor_date="2026-03-02",
            anchor_close=400.0,
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
            cone=dummy_cone,
            summary={"score": 0.65},
            source="screen",
            screen_category="bearish",
            run_id="run_alpha",
            created_at="2026-03-02T11:00:00",
        )
        self.db.save_prediction(
            ticker="MSFT",
            name="Microsoft Corp",
            sector="Technology",
            universe="sp500",
            anchor_date="2026-03-04",
            anchor_close=410.0,
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
            cone=dummy_cone,
            summary={"score": 0.88},
            source="screen",
            screen_category="volatility",
            run_id="run_alpha",
            created_at="2026-03-04T11:00:00",
        )

        # 3. NVDA: 1 prediction under "default", 1 prediction under "run_alpha"
        self.db.save_prediction(
            ticker="NVDA",
            name="Nvidia Corp",
            sector="Semiconductors",
            universe="sp500",
            anchor_date="2026-03-01",
            anchor_close=800.0,
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
            cone=dummy_cone,
            summary={"score": 0.90},
            source="manual",
            run_id="default",
            created_at="2026-03-01T12:00:00",
        )
        self.db.save_prediction(
            ticker="NVDA",
            name="Nvidia Corp",
            sector="Semiconductors",
            universe="sp500",
            anchor_date="2026-03-05",
            anchor_close=850.0,
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
            cone=dummy_cone,
            summary={"score": 0.95},
            source="screen",
            screen_category="bullish",
            run_id="run_alpha",
            created_at="2026-03-05T12:00:00",
        )

    def test_tracked_stocks_matches_single_stock_predictions_all(self) -> None:
        for model_run in [None, "all", "default", "run_alpha"]:
            tracked = self.db.get_tracked_stocks(model_run=model_run)
            for item in tracked:
                ticker = item["ticker"]
                single_preds = self.db.get_stock_predictions(ticker, model_run=model_run)
                self.assertGreater(len(single_preds), 0, f"No predictions found for {ticker}")

                latest = single_preds[0]
                self.assertEqual(item["latest_prediction_id"], latest["id"])
                self.assertEqual(item["latest_anchor_date"], latest["anchor_date"])
                self.assertEqual(item["latest_anchor_close"], latest["anchor_close"])
                self.assertEqual(item["latest_created_at"], latest["created_at"])
                self.assertEqual(item["latest_source"], latest["source"])
                self.assertEqual(item["latest_summary"], latest["summary"])
                self.assertEqual(item["latest_run_id"], latest["run_id"])
                self.assertEqual(item["name"], latest["name"])
                self.assertEqual(item["sector"], latest["sector"])
                self.assertEqual(item["universe"], latest["universe"])
                self.assertEqual(item["is_index"], latest["is_index"])

                expected_total = len(single_preds)
                expected_manual = sum(1 for p in single_preds if p["source"] == "manual")
                expected_screen = sum(1 for p in single_preds if p["source"] == "screen")
                expected_cats = set(p["screen_category"] for p in single_preds if p.get("screen_category"))

                self.assertEqual(item["total_predictions"], expected_total)
                self.assertEqual(item["manual_count"], expected_manual)
                self.assertEqual(item["screen_hit_count"], expected_screen)
                self.assertEqual(set(item["screen_categories"]), expected_cats)

    def test_tracked_stocks_filtering_by_model_run(self) -> None:
        tracked_all = self.db.get_tracked_stocks(model_run="all")
        self.assertEqual({s["ticker"] for s in tracked_all}, {"AAPL", "MSFT", "NVDA"})

        tracked_default = self.db.get_tracked_stocks(model_run="default")
        self.assertEqual({s["ticker"] for s in tracked_default}, {"AAPL", "NVDA"})
        aapl_item = next(s for s in tracked_default if s["ticker"] == "AAPL")
        self.assertEqual(aapl_item["total_predictions"], 3)
        self.assertEqual(aapl_item["latest_anchor_date"], "2026-03-03")

        tracked_alpha = self.db.get_tracked_stocks(model_run="run_alpha")
        self.assertEqual({s["ticker"] for s in tracked_alpha}, {"MSFT", "NVDA"})
        msft_item = next(s for s in tracked_alpha if s["ticker"] == "MSFT")
        self.assertEqual(msft_item["total_predictions"], 2)
        self.assertEqual(msft_item["screen_hit_count"], 2)
        self.assertEqual(set(msft_item["screen_categories"]), {"bearish", "volatility"})
        self.assertEqual(msft_item["latest_anchor_date"], "2026-03-04")
        self.assertEqual(msft_item["latest_screen_category"], "volatility")

        tracked_empty = self.db.get_tracked_stocks(model_run="nonexistent_run")
        self.assertEqual(tracked_empty, [])

    def test_counts_consistency(self) -> None:
        for run_id in [None, "all", "default", "run_alpha", "nonexistent"]:
            counts = self.db.get_counts(model_run=run_id)
            tracked = self.db.get_tracked_stocks(model_run=run_id)
            self.assertEqual(counts["tracked_stocks"], len(tracked))


class TestPerformanceAndSingleQueryExecution(unittest.TestCase):
    """Tests performance and verifies N+1 query loop elimination."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self.tmp_dir.name) / "test_perf.db")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_single_query_execution_no_n_plus_one(self) -> None:
        dummy_cone = {"milestones": []}
        dummy_summary = {"score": 0.5}

        for i in range(25):
            sym = f"SYM{i:02d}"
            self.db.save_prediction(
                ticker=sym,
                anchor_date="2026-03-01",
                anchor_close=100.0 + i,
                milestones=[1],
                quantiles=[0.5],
                cone=dummy_cone,
                summary=dummy_summary,
                source="screen" if i % 2 == 0 else "manual",
                screen_category="bullish" if i % 2 == 0 else None,
            )

        executed_queries: List[str] = []
        orig_connect = self.db._connect

        def traced_connect() -> sqlite3.Connection:
            conn = orig_connect()
            conn.set_trace_callback(executed_queries.append)
            return conn

        self.db._connect = traced_connect  # type: ignore[assignment]

        try:
            executed_queries.clear()
            tracked = self.db.get_tracked_stocks()
            self.assertEqual(len(tracked), 25)

            data_queries = [
                q for q in executed_queries
                if not q.strip().upper().startswith("PRAGMA")
            ]

            self.assertEqual(
                len(data_queries),
                1,
                f"Expected exactly 1 SQL query, but executed {len(data_queries)}: {data_queries}",
            )
            self.assertIn("ROW_NUMBER()", data_queries[0])
            self.assertIn("PARTITION BY ticker", data_queries[0])
        finally:
            self.db._connect = orig_connect  # type: ignore[assignment]

    def test_multiple_stocks_and_categories_correctness(self) -> None:
        dummy_cone = {"milestones": []}

        for i in range(50):
            sym = f"STK{i:03d}"
            self.db.save_prediction(
                ticker=sym,
                anchor_date="2026-03-01",
                anchor_close=50.0,
                milestones=[1],
                quantiles=[0.5],
                cone=dummy_cone,
                summary={"score": 0.1},
                source="screen",
                screen_category="bullish",
                created_at=f"2026-03-01T{i % 24:02d}:00:00",
            )
            self.db.save_prediction(
                ticker=sym,
                anchor_date="2026-03-02",
                anchor_close=55.0,
                milestones=[1],
                quantiles=[0.5],
                cone=dummy_cone,
                summary={"score": 0.2},
                source="screen",
                screen_category="bullish",
                created_at=f"2026-03-02T{i % 24:02d}:00:00",
            )
            self.db.save_prediction(
                ticker=sym,
                anchor_date="2026-03-05",
                anchor_close=60.0 + i,
                milestones=[1],
                quantiles=[0.5],
                cone=dummy_cone,
                summary={"score": 0.9, "idx": i},
                source="screen",
                screen_category="volatility",
                created_at=f"2026-03-05T{i % 24:02d}:00:00",
            )

        start = time.perf_counter()
        tracked = self.db.get_tracked_stocks()
        elapsed_sec = time.perf_counter() - start

        self.assertEqual(len(tracked), 50)
        self.assertLess(elapsed_sec, 0.5)

        for item in tracked:
            self.assertEqual(sorted(item["screen_categories"]), ["bullish", "volatility"])
            self.assertEqual(item["total_predictions"], 3)
            self.assertEqual(item["screen_hit_count"], 3)
            self.assertEqual(item["manual_count"], 0)
            self.assertEqual(item["latest_anchor_date"], "2026-03-05")
            self.assertEqual(item["latest_screen_category"], "volatility")
            self.assertEqual(item["latest_summary"]["score"], 0.9)


class TestConnectionLifecycle(unittest.TestCase):
    """Tests that SQLite connections are deterministically closed, rolled back on error, and emit no ResourceWarnings."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self.tmp_dir.name) / "test_conn_lifecycle.db")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_connections_closed_after_normal_operations(self) -> None:
        captured: List[sqlite3.Connection] = []
        orig_connect = self.db._connect

        def tracking_connect() -> sqlite3.Connection:
            conn = orig_connect()
            captured.append(conn)
            return conn

        self.db._connect = tracking_connect  # type: ignore[assignment]
        try:
            self.db.set_setting("theme", "dark")
            self.assertEqual(self.db.get_setting("theme"), "dark")

            pred = self.db.save_prediction(
                ticker="AAPL",
                anchor_date="2026-03-01",
                anchor_close=180.0,
                milestones=[1, 2],
                quantiles=[0.1, 0.5, 0.9],
                cone={"milestones": []},
                summary={"score": 0.8},
            )
            self.db.save_screening_run(
                universe="sp500",
                top_n=5,
                min_price=10.0,
                interval="1d",
                total_candidates=10,
                total_screened=10,
                checkpoint_path="",
                duration_sec=0.5,
                results_payload={"milestones": [1, 2], "top_bullish": []},
                hit_predictions=[],
            )
            self.assertEqual(len(self.db.get_tracked_stocks()), 1)
            self.assertEqual(self.db.get_counts()["total_predictions"], 1)
            self.db.upsert_shortlist_item(ticker="AAPL", note="watch")
            self.assertTrue(self.db.delete_prediction(pred["id"]))
        finally:
            self.db._connect = orig_connect  # type: ignore[assignment]

        self.assertGreaterEqual(len(captured), 8)
        for conn in captured:
            with self.assertRaises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")

    def test_connection_rolled_back_and_closed_on_exception(self) -> None:
        captured_conn: List[sqlite3.Connection] = []

        with self.assertRaises(RuntimeError):
            with self.db._connection() as conn:
                captured_conn.append(conn)
                conn.execute(
                    "INSERT INTO app_settings (key, value) VALUES (?, ?)",
                    ("rollback_key", "should_not_persist"),
                )
                raise RuntimeError("forced failure")

        self.assertEqual(len(captured_conn), 1)
        with self.assertRaises(sqlite3.ProgrammingError):
            captured_conn[0].execute("SELECT 1")
        self.assertIsNone(self.db.get_setting("rollback_key"))

    def test_connect_closes_connection_on_pragma_failure(self) -> None:
        real_conn = sqlite3.connect(str(self.db.db_path), timeout=30.0)

        class _FailingPragmaConn:
            def __init__(self, inner: sqlite3.Connection) -> None:
                self._inner = inner
                self.closed = False

            @property
            def row_factory(self) -> Any:
                return self._inner.row_factory

            @row_factory.setter
            def row_factory(self, value: Any) -> None:
                self._inner.row_factory = value

            def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
                if "journal_mode" in sql:
                    raise sqlite3.OperationalError("simulated pragma failure")
                return self._inner.execute(sql, *args, **kwargs)

            def close(self) -> None:
                self.closed = True
                self._inner.close()

        proxy = _FailingPragmaConn(real_conn)
        with mock.patch("stock_app.db.sqlite3.connect", return_value=proxy):
            with self.assertRaises(sqlite3.OperationalError):
                self.db._connect()

        self.assertTrue(proxy.closed)
        with self.assertRaises(sqlite3.ProgrammingError):
            real_conn.execute("SELECT 1")

    def test_no_resource_warnings_emitted(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            for i in range(10):
                self.db.set_setting(f"k_{i}", str(i))
                self.db.get_setting(f"k_{i}")
                pred = self.db.save_prediction(
                    ticker=f"T{i}",
                    anchor_date="2026-03-01",
                    anchor_close=100.0 + i,
                    milestones=[1],
                    quantiles=[0.5],
                    cone={},
                    summary={"score": 0.5},
                )
                self.db.get_prediction_by_id(pred["id"])
            self.db.get_tracked_stocks()
            self.db.get_counts()
            gc.collect()

        resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual(
            resource_warnings,
            [],
            f"Unexpected ResourceWarnings: {[str(w.message) for w in resource_warnings]}",
        )


if __name__ == "__main__":
    unittest.main()
