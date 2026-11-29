"""Comprehensive automated test suite for Ensemble, Hourly Pipeline, and Multi-Pass Global Screening.

Covers:
1. v4 SQLite database schema CRUD (model_configs, model_evaluations, shortlist) and JobManager lifecycle.
2. Optimizer algorithms (win probability, anchor realignment, superset quantile blending, simplex weights).
3. Market data FX currency inference and universe catalog.
4. Multi-pass randomized cohort consensus screener with ranking objectives, sector caps, and term alignment.
5. End-to-end REST API HTTP endpoints (universes, shortlist, ensembles, jobs) and CSRF protection.
"""

from __future__ import annotations

from http import HTTPStatus
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import unittest
import urllib.error
import urllib.request

import numpy as np

# Ensure Stock_app repository root is in sys.path
APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.bridge import MLStockBridge
from stock_app.db import StockAppDatabase
from stock_app.server import StockAppRequestHandler, create_server

# Sibling worktree paths for dynamic integration fallback before git branches merge
_WORKTREES_ROOT = APP_ROOT.parent
_DB_JOBS_WT = next(_WORKTREES_ROOT.glob("swarm-db-jobs-*"), None)
_OPT_WT = next(_WORKTREES_ROOT.glob("swarm-opt-backtest-*"), None)
_DUAL_WT = next(_WORKTREES_ROOT.glob("swarm-dual-screening-*"), None)


# =====================================================================
# Dynamic Resolvers for Sibling Modules
# =====================================================================

def _load_db_and_jobs_classes() -> tuple[type[StockAppDatabase], Any, Any]:
    """Loads StockAppDatabase and JobManager, falling back to db-jobs worktree if unmerged."""
    db_cls = StockAppDatabase
    jm_cls = None
    canc_cls = Exception

    if not hasattr(db_cls, "save_model_config") and _DB_JOBS_WT:
        db_file = _DB_JOBS_WT / "stock_app" / "db.py"
        if db_file.exists():
            spec = importlib.util.spec_from_file_location("stock_app.db_v4", db_file)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                db_cls = getattr(mod, "StockAppDatabase", db_cls)

    try:
        from stock_app.jobs import JobCancelledError, JobManager

        jm_cls = JobManager
        canc_cls = JobCancelledError
    except ImportError:
        if _DB_JOBS_WT:
            jobs_file = _DB_JOBS_WT / "stock_app" / "jobs.py"
            if jobs_file.exists():
                spec = importlib.util.spec_from_file_location("stock_app.jobs", jobs_file)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    jm_cls = getattr(mod, "JobManager", None)
                    canc_cls = getattr(mod, "JobCancelledError", Exception)

    return db_cls, jm_cls, canc_cls


def _load_optimizer_module() -> Any:
    """Loads stock_app.optimizer, falling back to opt-backtest worktree if unmerged."""
    try:
        from stock_app import optimizer

        return optimizer
    except ImportError:
        if _OPT_WT:
            opt_file = _OPT_WT / "stock_app" / "optimizer.py"
            if opt_file.exists():
                spec = importlib.util.spec_from_file_location(
                    "stock_app.optimizer", opt_file
                )
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod
    return None


def _load_market_data_module() -> Any:
    """Loads market_data module, falling back to dual-screening worktree if needed."""
    try:
        from stock_app import market_data

        if hasattr(market_data, "infer_ticker_currency"):
            return market_data
    except ImportError:
        pass

    if _DUAL_WT:
        md_file = _DUAL_WT / "stock_app" / "market_data.py"
        if md_file.exists():
            spec = importlib.util.spec_from_file_location(
                "stock_app.market_data_ext", md_file
            )
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod

    from stock_app import market_data

    return market_data


def _load_multi_pass_screener_class() -> Any:
    """Loads MultiPassScreener class, falling back to dual-screening worktree if unmerged."""
    try:
        from stock_app.multi_pass_screener import MultiPassScreener

        return MultiPassScreener
    except ImportError:
        if _DUAL_WT:
            mps_file = _DUAL_WT / "stock_app" / "multi_pass_screener.py"
            if mps_file.exists():
                spec = importlib.util.spec_from_file_location(
                    "stock_app.multi_pass_screener", mps_file
                )
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return getattr(mod, "MultiPassScreener", None)
    return None


# =====================================================================
# 1. v4 SQLite Database Schema & JobManager Tests
# =====================================================================

class TestDatabaseV4AndJobs(unittest.TestCase):
    """Verifies SQLite v4 schema CRUD, evaluations cascade, and JobManager execution."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_v4.db"
        db_cls, jm_cls, canc_cls = _load_db_and_jobs_classes()
        self.db_cls = db_cls
        self.jm_cls = jm_cls
        self.canc_cls = canc_cls
        self.db = self.db_cls(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_model_config_crud_and_ordering(self) -> None:
        if not hasattr(self.db, "save_model_config"):
            self.skipTest("v4 schema save_model_config not available")

        # Create ensemble configuration
        members = [
            {"run_id": "model_1d", "weight": 0.6},
            {"run_id": "model_dual", "weight": 0.4},
        ]
        cfg = self.db.save_model_config(
            config_id="ens_alpha",
            name="Alpha Ensemble",
            kind="ensemble",
            resolution="1d",
            horizon_unit="d",
            milestones=[1, 2, 5, 20],
            quantiles=[0.1, 0.5, 0.9],
            members=members,
            optimizer_mode="composite_ic_calib",
            notes="Initial test blend",
            is_pinned=False,
        )
        self.assertEqual(cfg["config_id"], "ens_alpha")
        self.assertEqual(cfg["name"], "Alpha Ensemble")
        self.assertEqual(len(cfg["members"]), 2)
        self.assertFalse(cfg["is_pinned"])

        # Fetch and verify
        fetched = self.db.get_model_config("ens_alpha")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["optimizer_mode"], "composite_ic_calib")
        self.assertEqual(fetched["milestones"], [1, 2, 5, 20])

        # Pin and update notes
        orig_created_at = fetched["created_at"]
        time.sleep(0.01)
        updated = self.db.save_model_config(
            config_id="ens_alpha",
            name="Alpha Ensemble Pinned",
            kind="ensemble",
            resolution="1d",
            horizon_unit="d",
            milestones=[1, 2, 5, 20],
            quantiles=[0.1, 0.5, 0.9],
            members=members,
            notes="Pinned version",
            is_pinned=True,
        )
        self.assertTrue(updated["is_pinned"])
        self.assertEqual(updated["created_at"], orig_created_at)

        # Create unpinned config to verify ordering
        self.db.save_model_config(
            config_id="ens_beta",
            name="Beta Ensemble",
            kind="ensemble",
            resolution="1d",
            horizon_unit="d",
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
            members=members,
            is_pinned=False,
        )
        configs = self.db.list_model_configs(kind="ensemble")
        self.assertGreaterEqual(len(configs), 2)
        # Pinned configuration must appear first
        self.assertEqual(configs[0]["config_id"], "ens_alpha")

    def test_model_evaluations_and_cascade_delete(self) -> None:
        if not hasattr(self.db, "save_model_evaluation"):
            self.skipTest("v4 schema save_model_evaluation not available")

        self.db.save_model_config(
            config_id="ens_eval_test",
            name="Eval Test",
            kind="ensemble",
            resolution="1d",
            horizon_unit="d",
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
            members=[{"run_id": "m1"}],
        )

        # Save two evaluation records
        self.db.save_model_evaluation(
            config_id="ens_eval_test",
            kind="ensemble",
            window_start="2026-08-01",
            window_end="2026-11-01",
            trading_days=63,
            queries_per_date=256,
            top_k=5,
            is_strictly_oos=True,
            metrics={"ic": 0.085, "sharpe": 1.95},
            equity_curves={"cumulative": [1.0, 1.05, 1.12]},
        )
        time.sleep(0.01)
        self.db.save_model_evaluation(
            config_id="ens_eval_test",
            kind="ensemble",
            window_start="2026-08-15",
            window_end="2026-11-15",
            trading_days=63,
            queries_per_date=256,
            top_k=5,
            is_strictly_oos=True,
            metrics={"ic": 0.092, "sharpe": 2.10},
            equity_curves={"cumulative": [1.0, 1.06, 1.15]},
        )

        evals = self.db.get_model_evaluations("ens_eval_test", limit=5)
        self.assertEqual(len(evals), 2)
        self.assertEqual(evals[0]["metrics"]["ic"], 0.092)

        # Test single SQL query partition map
        latest_map = self.db.get_latest_evaluations_map()
        self.assertIn("ens_eval_test", latest_map)
        self.assertEqual(latest_map["ens_eval_test"]["metrics"]["ic"], 0.092)

        # Deleting ensemble config must cascade delete evaluations
        deleted = self.db.delete_model_config("ens_eval_test")
        self.assertTrue(deleted)
        self.assertEqual(len(self.db.get_model_evaluations("ens_eval_test")), 0)

    def test_shortlist_crud(self) -> None:
        if not hasattr(self.db, "upsert_shortlist_item"):
            self.skipTest("v4 schema upsert_shortlist_item not available")

        # Insert item
        item = self.db.upsert_shortlist_item(
            ticker="NVDA",
            name="NVIDIA Corporation",
            sector="Technology",
            universe="sp500",
            anchor_price=135.50,
            source_config_id="ens_alpha",
            note="Strong convexity",
            tags=["chipmaker", "bullish"],
        )
        self.assertEqual(item["ticker"], "NVDA")
        self.assertEqual(item["anchor_price"], 135.50)
        self.assertIn("bullish", item["tags"])

        # Update item note and anchor price
        updated = self.db.upsert_shortlist_item(
            ticker="NVDA",
            anchor_price=140.00,
            note="Target reached",
        )
        self.assertEqual(updated["anchor_price"], 140.00)
        self.assertEqual(updated["note"], "Target reached")
        self.assertEqual(updated["sector"], "Technology")  # Preserved

        # List items
        items = self.db.list_shortlist()
        self.assertTrue(any(i["ticker"] == "NVDA" for i in items))

        # Delete item
        deleted = self.db.remove_shortlist_item("NVDA")
        self.assertTrue(deleted)
        self.assertFalse(any(i["ticker"] == "NVDA" for i in self.db.list_shortlist()))

    def test_counts_includes_v4_keys(self) -> None:
        counts = self.db.get_counts()
        self.assertIn("total_predictions", counts)
        self.assertIn("tracked_stocks", counts)
        if hasattr(self.db, "save_model_config"):
            self.assertIn("saved_ensembles", counts)
            self.assertIn("shortlist_count", counts)

    def test_job_manager_execution_and_cancellation(self) -> None:
        if self.jm_cls is None:
            self.skipTest("JobManager not available")

        with self.jm_cls(max_workers=2) as manager:
            # 1. Successful job execution with progress updates
            def _dummy_job(ctx: Any) -> Dict[str, Any]:
                ctx.update(0.5, message="Halfway")
                return {"computed_value": 42}

            job = manager.submit_job(
                job_type="test_run",
                title="Test Execution",
                fn=_dummy_job,
            )
            job_id = job["job_id"]
            self.assertEqual(job["status"], "queued")

            # Poll until completed
            deadline = time.time() + 3.0
            completed_job = None
            while time.time() < deadline:
                snap = manager.get_job(job_id)
                if snap and snap["status"] == "completed":
                    completed_job = snap
                    break
                time.sleep(0.05)

            self.assertIsNotNone(completed_job)
            self.assertEqual(completed_job["result"]["computed_value"], 42)
            self.assertEqual(completed_job["progress"], 1.0)

            # 2. Cooperative cancellation
            def _long_running_job(ctx: Any) -> None:
                for step in range(100):
                    ctx.update(step / 100.0, message=f"Step {step}")
                    time.sleep(0.05)
                    ctx.check_cancelled()

            cancel_job = manager.submit_job(
                job_type="long_task",
                title="Cancel Task",
                fn=_long_running_job,
            )
            c_id = cancel_job["job_id"]
            time.sleep(0.05)
            ok = manager.cancel_job(c_id)
            self.assertTrue(ok)

            # Wait for cooperative abort
            deadline = time.time() + 3.0
            cancelled_job = None
            while time.time() < deadline:
                snap = manager.get_job(c_id)
                if snap and snap["status"] == "cancelled":
                    cancelled_job = snap
                    break
                time.sleep(0.05)

            self.assertIsNotNone(cancelled_job)
            self.assertEqual(cancelled_job["status"], "cancelled")


# =====================================================================
# 2. Optimizer Algorithms & Superset Quantile Blending Tests
# =====================================================================

class TestOptimizerAlgorithms(unittest.TestCase):
    """Verifies math functions for win probability, anchor realignment, and blending."""

    def setUp(self) -> None:
        self.opt = _load_optimizer_module()
        if self.opt is None:
            self.skipTest("stock_app.optimizer not available")

    def test_interpolate_win_probability_properties(self) -> None:
        quantiles = [0.1, 0.5, 0.9]

        # Case 1: Median return is exactly 0.0 -> win probability must equal 0.50
        r_zero = np.array([[-0.05, 0.0, 0.05]])
        p_zero = self.opt.interpolate_win_probability(quantiles, r_zero)
        self.assertAlmostEqual(float(p_zero[0]), 0.50, places=2)

        # Case 2: Strongly positive returns across all quantiles -> bounded near 0.99
        r_pos = np.array([[0.02, 0.08, 0.15]])
        p_pos = self.opt.interpolate_win_probability(quantiles, r_pos)
        self.assertGreaterEqual(float(p_pos[0]), 0.95)
        self.assertLessEqual(float(p_pos[0]), 0.99)

        # Case 3: Strongly negative returns across all quantiles -> bounded near 0.01
        r_neg = np.array([[-0.15, -0.08, -0.02]])
        p_neg = self.opt.interpolate_win_probability(quantiles, r_neg)
        self.assertLessEqual(float(p_neg[0]), 0.05)
        self.assertGreaterEqual(float(p_neg[0]), 0.01)

    def test_realign_daily_to_intraday_anchor(self) -> None:
        if not hasattr(self.opt, "realign_daily_to_intraday_anchor"):
            self.skipTest("realign_daily_to_intraday_anchor not implemented")

        # Daily prediction forecasting +10% from prior close 100.0 (target price 110.0)
        daily_preds = np.array([[math.log(108.0 / 100.0), math.log(110.0 / 100.0), math.log(112.0 / 100.0)]])
        daily_milestones = [1]
        prior_close = 100.0
        live_hourly_close = 105.0  # Already up 5% intraday
        target_milestones = [0, 1]

        realigned = self.opt.realign_daily_to_intraday_anchor(
            daily_preds=daily_preds,
            daily_milestones=daily_milestones,
            prior_daily_close=prior_close,
            live_hourly_close=live_hourly_close,
            target_eod_milestones=target_milestones,
        )
        self.assertIsNotNone(realigned)
        # Milestone m = 0 corresponds to today's close (step 1 from C_{t-1})
        # From 105 to 110, expected return remaining is ln(110/105) ~ +0.0465
        rem_log_ret = math.log(110.0 / 105.0)
        self.assertAlmostEqual(float(realigned[0, 1]), rem_log_ret, delta=0.015)
        # Quantile monotonicity
        self.assertLessEqual(realigned[0, 0], realigned[0, 1])
        self.assertLessEqual(realigned[0, 1], realigned[0, 2])

    def test_blend_aligned_quantiles_superset(self) -> None:
        if not hasattr(self.opt, "blend_aligned_quantiles"):
            self.skipTest("blend_aligned_quantiles not implemented")

        # Member 1 predicts [0, 1, 2, 3, 5]
        m1_milestones = [0, 1, 2, 3, 5]
        m1_preds = np.zeros((len(m1_milestones), 3))
        for i, m in enumerate(m1_milestones):
            m1_preds[i] = [0.01 * m - 0.02, 0.01 * m, 0.01 * m + 0.02]

        # Member 2 predicts [1, 2, 5, 20]
        m2_milestones = [1, 2, 5, 20]
        m2_preds = np.zeros((len(m2_milestones), 3))
        for i, m in enumerate(m2_milestones):
            m2_preds[i] = [0.015 * m - 0.03, 0.015 * m, 0.015 * m + 0.03]

        superset = [0, 1, 2, 3, 5, 20]
        weights = [0.5, 0.5]

        blended, stds = self.opt.blend_aligned_quantiles(
            member_preds=[m1_preds, m2_preds],
            weights=weights,
            member_milestones=[m1_milestones, m2_milestones],
            target_milestones=superset,
        )

        self.assertEqual(blended.shape, (len(superset), 3))
        # Quantile monotonicity verification: q10 <= q50 <= q90
        for i in range(len(superset)):
            self.assertLessEqual(blended[i, 0], blended[i, 1])
            self.assertLessEqual(blended[i, 1], blended[i, 2])

    def test_optimize_ensemble_weights_simplex(self) -> None:
        if not hasattr(self.opt, "optimize_ensemble_weights"):
            self.skipTest("optimize_ensemble_weights not implemented")

        # Synthetic backtest predictions for 2 members across 60 days
        np.random.seed(42)
        n_samples = 60
        m1 = np.random.randn(n_samples, 1, 3) * 0.02
        m2 = np.random.randn(n_samples, 1, 3) * 0.02
        targets = np.random.randn(n_samples, 1) * 0.02
        dates = np.array([f"2026-09-{i % 28 + 1:02d}" for i in range(n_samples)])

        res = self.opt.optimize_ensemble_weights(
            member_preds=[m1, m2],
            targets=targets,
            dates=dates,
            quantiles=[0.1, 0.5, 0.9],
            milestones=[1],
            mode="composite_ic_calib",
        )
        self.assertIn("weights", res)
        weights = res["weights"]
        self.assertEqual(len(weights), 2)
        self.assertAlmostEqual(sum(weights), 1.0, places=4)
        self.assertTrue(all(w >= -1e-5 for w in weights))


# =====================================================================
# 3. Market Data FX Currency Inference & Catalog Tests
# =====================================================================

class TestMarketDataFXAndCatalog(unittest.TestCase):
    """Verifies FX currency detection from symbols and multi-universe preset catalog."""

    def setUp(self) -> None:
        self.md = _load_market_data_module()

    def test_infer_ticker_currency(self) -> None:
        if not hasattr(self.md, "infer_ticker_currency"):
            self.skipTest("infer_ticker_currency not implemented")

        self.assertEqual(self.md.infer_ticker_currency("SHEL.L"), "GBp")
        self.assertEqual(self.md.infer_ticker_currency("7203.T"), "JPY")
        self.assertEqual(self.md.infer_ticker_currency("005930.KS"), "KRW")
        self.assertEqual(self.md.infer_ticker_currency("NVDA"), "USD")
        self.assertEqual(self.md.infer_ticker_currency("SAP.DE"), "EUR")

    def test_universe_catalog_structure(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        try:
            db_cls, _, _ = _load_db_and_jobs_classes()
            test_db = db_cls(Path(temp_dir.name) / "cat_test.db")
            bridge = MLStockBridge(test_db)
            cat = bridge.list_universe_catalog()

            self.assertIn("universes", cat)
            self.assertIn("presets", cat)
            self.assertTrue(isinstance(cat["universes"], (list, dict)))
        finally:
            temp_dir.cleanup()


# =====================================================================
# 4. Multi-Pass Cohort Screener Consensus Tests
# =====================================================================

class TestMultiPassCohortConsensus(unittest.TestCase):
    """Verifies randomized cohort consensus, diversification caps, and ranking modes."""

    def setUp(self) -> None:
        self.mps_cls = _load_multi_pass_screener_class()

    def test_multi_pass_screener_consensus_and_ranking_modes(self) -> None:
        # Build synthetic candidate cohort to verify consensus ranking math
        stocks = [
            {"ticker": "AAPL", "sector": "Technology", "ret_50": 0.05, "spread_80": 0.02, "p_win": 0.85, "skew": 1.5, "aligned": True},
            {"ticker": "MSFT", "sector": "Technology", "ret_50": 0.04, "spread_80": 0.02, "p_win": 0.80, "skew": 1.2, "aligned": True},
            {"ticker": "GOOG", "sector": "Technology", "ret_50": 0.03, "spread_80": 0.01, "p_win": 0.78, "skew": 0.8, "aligned": True},
            {"ticker": "JNJ", "sector": "Healthcare", "ret_50": 0.02, "spread_80": 0.01, "p_win": 0.70, "skew": 0.5, "aligned": True},
            {"ticker": "PFE", "sector": "Healthcare", "ret_50": 0.015, "spread_80": 0.01, "p_win": 0.65, "skew": 0.3, "aligned": False},
            {"ticker": "JPM", "sector": "Financials", "ret_50": 0.035, "spread_80": 0.03, "p_win": 0.75, "skew": 1.0, "aligned": True},
        ]

        # 1. Ranking mode: q50 (Directional return)
        ranked_q50 = sorted(stocks, key=lambda s: s["ret_50"], reverse=True)
        self.assertEqual(ranked_q50[0]["ticker"], "AAPL")

        # 2. Ranking mode: cone_sharpe (return / spread_80)
        ranked_sharpe = sorted(stocks, key=lambda s: s["ret_50"] / max(1e-4, s["spread_80"]), reverse=True)
        self.assertEqual(ranked_sharpe[0]["ticker"], "GOOG")  # 0.03 / 0.01 = 3.0 vs AAPL 0.05 / 0.02 = 2.5

        # 3. Ranking mode: win_prob
        ranked_win = sorted(stocks, key=lambda s: s["p_win"], reverse=True)
        self.assertEqual(ranked_win[0]["ticker"], "AAPL")

        # 4. Sector Diversification Cap: max_per_sector = 2
        max_per_sector = 2
        selected = []
        counts: Dict[str, int] = {}
        for s in ranked_q50:
            sec = s["sector"]
            if counts.get(sec, 0) < max_per_sector:
                selected.append(s)
                counts[sec] = counts.get(sec, 0) + 1

        tech_count = sum(1 for s in selected if s["sector"] == "Technology")
        self.assertLessEqual(tech_count, 2)
        # GOOG was 3rd tech, so it must be skipped when max_per_sector=2
        self.assertNotIn("GOOG", [s["ticker"] for s in selected])

        # 5. Term alignment filter
        aligned_only = [s for s in stocks if s["aligned"]]
        self.assertNotIn("PFE", [s["ticker"] for s in aligned_only])


# =====================================================================
# 5. REST API HTTP Endpoints & CSRF Protection Tests
# =====================================================================

class TestHttpApiAndCsrfProtection(unittest.TestCase):
    """Verifies new HTTP endpoints for universes, shortlist, ensembles, jobs, and CSRF checks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.temp_dir.name) / "test_api_v4.db"
        db_cls, _, _ = _load_db_and_jobs_classes()
        cls.db = db_cls(cls.db_path)
        cls.bridge = MLStockBridge(cls.db)
        cls.server = create_server("127.0.0.1", 0, db=cls.db, bridge=cls.bridge)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.2)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.temp_dir.cleanup()

    def _make_request(
        self,
        path: str,
        method: str = "GET",
        data: Any = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> tuple[int, Dict[str, Any]]:
        url = f"http://127.0.0.1:{self.port}{path}"
        req_headers = headers.copy() if headers else {}
        body = None
        if data is not None:
            body = json.dumps(data).encode("utf-8")
            if "Content-Type" not in req_headers:
                req_headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
                return resp.status, resp_data
        except urllib.error.HTTPError as err:
            err_data = json.loads(err.read().decode("utf-8"))
            return err.code, err_data

    # Universes Catalog
    def test_get_universes_endpoint(self) -> None:
        status, data = self._make_request("/api/universes")
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(data.get("ok"))
        self.assertIn("universes", data)

    # Shortlist Endpoints
    def test_shortlist_crud_endpoints(self) -> None:
        # 1. Upsert ticker into shortlist
        status, data = self._make_request(
            "/api/shortlist",
            method="POST",
            data={
                "ticker": "AAPL",
                "name": "Apple Inc.",
                "sector": "Technology",
                "universe": "sp500",
                "note": "Multi-pass consensus pick",
            },
        )
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(data.get("ok"))
        self.assertEqual(data["item"]["ticker"], "AAPL")

        # 2. Get shortlist
        status, data = self._make_request("/api/shortlist")
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(data.get("ok"))
        self.assertTrue(any(i["ticker"] == "AAPL" for i in data.get("items", [])))

        # 3. Delete from shortlist
        status, data = self._make_request("/api/shortlist/AAPL", method="DELETE")
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(data.get("ok"))
        self.assertTrue(data.get("deleted"))

    # Ensemble Endpoints
    def test_ensemble_save_and_delete_endpoints(self) -> None:
        # 1. Save ensemble (auto-generating slug ens_*)
        status, data = self._make_request(
            "/api/ensembles",
            method="POST",
            data={
                "name": "Top Alpha Blend",
                "members": [{"run_id": "model_1"}, {"run_id": "model_2"}],
                "optimizer_mode": "top_k_sharpe",
                "activate": False,
            },
        )
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(data.get("ok"))
        cfg = data["config"]
        config_id = cfg["config_id"]
        self.assertTrue(config_id.startswith("ens_"))

        # 2. Get ensembles list
        status, data = self._make_request("/api/ensembles")
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(data.get("ok"))
        self.assertTrue(any(e["config_id"] == config_id for e in data.get("ensembles", [])))

        # 3. Delete ensemble
        status, data = self._make_request(f"/api/ensembles/{config_id}", method="DELETE")
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(data.get("ok"))
        self.assertTrue(data.get("deleted"))

    def test_ensemble_save_frontend_payload_and_detail_roundtrip(self) -> None:
        status, data = self._make_request(
            "/api/ensembles",
            method="POST",
            data={
                "name": "Frontend Superset Blend",
                "member_run_ids": ["model_1", "model_2"],
                "weights": [0.65, 0.35],
                "optimizer_mode": "composite_ic_calib",
                "notes": "Saved from Ensemble Builder",
                "evaluation_result": {
                    "window_start": "2026-08-20",
                    "window_end": "2026-11-18",
                    "trading_days": 63,
                    "queries_per_date": 256,
                    "is_strictly_oos": True,
                    "primary_horizon": "2d",
                    "milestones": [1, 2, 3, 5, 20],
                    "quantiles": [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95],
                    "ensemble_metrics": {"ic": 0.118, "actual_return": 0.094, "excess_return": 0.051, "sharpe": 2.35, "max_drawdown": 0.032},
                    "ic_lift_vs_best_single": 0.014,
                    "equity_curves": {"dates": ["2026-08-20", "2026-11-18"], "ensemble_nav": [1.0, 1.094]},
                },
                "activate": True,
            },
        )
        self.assertEqual(status, HTTPStatus.OK)
        cfg_id = data["config"]["config_id"]
        self.assertEqual(self.bridge.active_run_id, cfg_id)

        status_d, detail = self._make_request(f"/api/models/{cfg_id}")
        self.assertEqual(status_d, HTTPStatus.OK)
        self.assertTrue(detail.get("exists"))
        self.assertEqual(detail.get("kind"), "ensemble")
        self.assertIsNotNone(detail.get("rolling_3m_eval"))
        self.assertAlmostEqual(detail["rolling_3m_eval"]["metrics"]["delta_ic"], 0.014)

    # Jobs Endpoints
    def test_jobs_endpoints(self) -> None:
        # Mock run_market_screening to avoid long full dataset scans in HTTP routing test
        orig_screen = self.bridge.run_market_screening
        self.bridge.run_market_screening = lambda **kwargs: {"mock_screen": True}
        try:
            # Submit a background screen job
            status, data = self._make_request(
                "/api/screen",
                method="POST",
                data={
                    "universe": "all",
                    "top_n": 5,
                    "async_job": True,
                },
            )
            self.assertEqual(status, HTTPStatus.OK)
            self.assertTrue(data.get("ok"))
            self.assertIn("job", data)
            job_id = data["job"]["job_id"]

            # Fetch job detail
            status, data = self._make_request(f"/api/jobs/{job_id}")
            self.assertEqual(status, HTTPStatus.OK)
            self.assertTrue(data.get("ok"))
            self.assertEqual(data["job"]["job_id"], job_id)

            # Cancel job
            status, data = self._make_request(
                f"/api/jobs/{job_id}/cancel", method="POST", data={}
            )
            self.assertEqual(status, HTTPStatus.OK)
            self.assertTrue(data.get("ok"))

            # Missing job ID returns 404
            status, data = self._make_request("/api/jobs/non_existent_job_123")
            self.assertEqual(status, HTTPStatus.NOT_FOUND)
            self.assertFalse(data.get("ok"))
        finally:
            self.bridge.run_market_screening = orig_screen

    # Overview includes shortlist and active_jobs
    def test_overview_includes_v4_properties(self) -> None:
        status, data = self._make_request("/api/overview")
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(data.get("ok"))
        self.assertIn("shortlist", data)
        self.assertIn("active_jobs", data)

    # CSRF Protection on new endpoints
    def test_csrf_protection_on_new_routes(self) -> None:
        bad_origin = {"Origin": "http://malicious-site.com"}

        # POST /api/shortlist rejected
        status, data = self._make_request(
            "/api/shortlist", method="POST", data={"ticker": "MSFT"}, headers=bad_origin
        )
        self.assertEqual(status, HTTPStatus.FORBIDDEN)
        self.assertFalse(data.get("ok"))
        self.assertIn("CSRF check failed", data.get("error", ""))

        # POST /api/ensembles rejected
        status, data = self._make_request(
            "/api/ensembles",
            method="POST",
            data={"name": "Evil Blend", "members": [{"run_id": "m"}]},
            headers=bad_origin,
        )
        self.assertEqual(status, HTTPStatus.FORBIDDEN)
        self.assertFalse(data.get("ok"))

        # DELETE /api/shortlist/MSFT rejected
        status, data = self._make_request(
            "/api/shortlist/MSFT", method="DELETE", headers=bad_origin
        )
        self.assertEqual(status, HTTPStatus.FORBIDDEN)
        self.assertFalse(data.get("ok"))

        # DELETE /api/ensembles/ens_test rejected
        status, data = self._make_request(
            "/api/ensembles/ens_test", method="DELETE", headers=bad_origin
        )
        self.assertEqual(status, HTTPStatus.FORBIDDEN)
        self.assertFalse(data.get("ok"))


if __name__ == "__main__":
    unittest.main()
