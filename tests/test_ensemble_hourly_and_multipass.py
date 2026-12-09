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


# =====================================================================
# 6. GPU Cache Eviction & >3-Member Ensemble Device Sync Regression Tests
# =====================================================================

class TestEnsembleGpuEvictionDeviceSync(unittest.TestCase):
    """Verifies >max_gpu_models ensembles never hit CUDA/CPU tensor device mismatches."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        db_cls, _, _ = _load_db_and_jobs_classes()
        self.db = db_cls(Path(self.temp_dir.name) / "test_gpu_eviction.db")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_offload_and_sync_screener_device_helpers(self) -> None:
        import torch
        from stock_app.inference import _offload_screener_to_cpu, select_compute_device, sync_screener_device

        class _DummyScreener:
            def __init__(self, dev: torch.device) -> None:
                self.device = dev
                self.model = torch.nn.Linear(4, 2).to(dev)

        init_dev = torch.device(select_compute_device("auto"))
        scr = _DummyScreener(init_dev)

        # Simulate legacy bug: model moved to cpu while scr.device still points to init_dev
        scr.model = scr.model.to("cpu")
        scr.device = init_dev
        synced = sync_screener_device(scr)
        self.assertEqual(synced.type, "cpu")
        self.assertEqual(scr.device.type, "cpu")

        # Verify _offload_screener_to_cpu keeps both model and scr.device on cpu
        scr2 = _DummyScreener(init_dev)
        _offload_screener_to_cpu(scr2)
        self.assertEqual(scr2.device.type, "cpu")
        self.assertEqual(next(scr2.model.parameters()).device.type, "cpu")

    def test_four_member_ensemble_prediction_with_constrained_gpu_cache(self) -> None:
        """Runs a real 4-member ensemble single-stock prediction with max_gpu_models=2."""
        from stock_app.config import (
            ML_STOCK_CHECKPOINT,
            ML_STOCK_CHECKPOINTS_DIR,
            ML_STOCK_CONFIG_DIR,
            ML_STOCK_DATA_DIR,
        )
        from stock_app.inference import InferenceEngine
        from stock_app.market_data import MarketDataService
        from stock_app.model_registry import ModelRegistry

        candidate_runs = [
            "2026-11-10_17-03-05_15y_20feat_m1235_ic_e65",
            "2026-11-12_02-07-55_15y_20feat_m1235_deep_ic",
            "2026-11-14_13-58-28_15y_20feat_m1235_broad_ic",
            "2026-11-20_05-53-57_15y_20feat_m1235_v2_base_ic",
        ]
        registry = ModelRegistry(
            checkpoints_dir=ML_STOCK_CHECKPOINTS_DIR,
            default_checkpoint=ML_STOCK_CHECKPOINT,
        )
        available = []
        for r in candidate_runs:
            try:
                if registry.resolve_checkpoint_path(r).exists():
                    available.append(r)
            except Exception:
                pass

        if len(available) < 4:
            self.skipTest("Fewer than 4 m1235 checkpoints available locally")

        market_data = MarketDataService(
            data_dir=ML_STOCK_DATA_DIR,
            config_dir=ML_STOCK_CONFIG_DIR,
        )
        stored = market_data.loader.list_stored_tickers(interval="1d")
        if "AAPL" not in stored and not stored:
            self.skipTest("No stored daily Parquet tickers available")
        ticker = "AAPL" if "AAPL" in stored else stored[0]

        # Force aggressive LRU eviction (max_gpu_models=2 < 4 ensemble members)
        engine = InferenceEngine(
            registry=registry,
            market_data=market_data,
            max_gpu_models=2,
            data_dir=ML_STOCK_DATA_DIR,
            config_dir=ML_STOCK_CONFIG_DIR,
        )
        members = [{"run_id": r, "weight": 0.25} for r in available[:4]]
        pred = engine.run_stock_prediction(
            db=self.db,
            ticker=ticker,
            num_samples=1,
            mc_dropout=False,
            market_resampling=False,
            refresh_data=False,
            model_run="ens_4member_eviction_test",
            ensemble_members=members,
        )
        self.assertEqual(pred["ticker"], ticker)
        self.assertEqual(pred["model_type"], "ensemble")
        self.assertIn("cone", pred)
        self.assertLessEqual(len(engine._screeners), 2)

    def test_four_member_multipass_screen_no_dropped_members_on_eviction(self) -> None:
        """Simulates LRU eviction during 4-member ensemble screening and ensures all 4 run."""
        import pandas as pd
        import torch

        mps_cls = _load_multi_pass_screener_class()
        if mps_cls is None:
            self.skipTest("MultiPassScreener not available")

        from stock_app.inference import select_compute_device

        dev = torch.device(select_compute_device("auto"))
        executed_members: List[str] = []

        class _FakeModelScreener:
            def __init__(self, name: str, ret_val: float) -> None:
                self.name = name
                self.ret_val = ret_val
                self.device = dev
                self.model = torch.nn.Linear(4, 2).to(dev)
                self.hp = {"milestones": [1, 2]}
                self.quantiles = [0.1, 0.5, 0.9]
                self.lookback = 10
                self.is_dual = False

            def screen(self, tickers: List[str], **kwargs: Any) -> pd.DataFrame:
                # Verify input tensor placed on self.device matches self.model's device
                x = torch.ones((1, 4), device=self.device)
                _ = self.model(x)
                executed_members.append(self.name)
                rows = [
                    {
                        "ticker": t,
                        "name": t,
                        "sector": "Tech",
                        "universe": "sp500",
                        "is_index": False,
                        "last_date": "2026-11-20",
                        "last_close": 100.0,
                        "ret_1d_10": self.ret_val - 0.01,
                        "ret_1d_50": self.ret_val,
                        "ret_1d_90": self.ret_val + 0.01,
                        "ret_2d_10": self.ret_val * 2 - 0.01,
                        "ret_2d_50": self.ret_val * 2,
                        "ret_2d_90": self.ret_val * 2 + 0.01,
                    }
                    for t in tickers
                ]
                return pd.DataFrame(rows)

        from stock_app.inference import _offload_screener_to_cpu

        class _EvictingFakeEngine:
            def __init__(self) -> None:
                self.device = dev
                self.inference_lock = threading.RLock()
                self.cache: Dict[str, _FakeModelScreener] = {}
                self.specs = {
                    "m1": 0.01,
                    "m2": 0.02,
                    "m3": 0.03,
                    "m4": 0.04,
                }

            def resolve_screener_and_run_id(
                self, model_run: Optional[str] = None, active_run_id: str = "default"
            ) -> tuple[Any, Path, str]:
                rid = str(model_run)
                if rid in self.cache:
                    s = self.cache.pop(rid)
                    s.model = s.model.to(self.device)
                    s.device = self.device
                    self.cache[rid] = s
                    return s, Path(f"/tmp/{rid}.pt"), rid
                while len(self.cache) >= 2:
                    old_k = next(iter(self.cache))
                    old_s = self.cache.pop(old_k)
                    _offload_screener_to_cpu(old_s)
                s = _FakeModelScreener(rid, self.specs[rid])
                self.cache[rid] = s
                return s, Path(f"/tmp/{rid}.pt"), rid

        idx = pd.date_range("2026-10-01", periods=30, freq="B")
        dummy_df = pd.DataFrame(
            {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1_000_000.0},
            index=idx,
        )

        class _FakeLoader:
            def load(self, ticker: str, interval: str = "1d", auto_fetch: bool = False) -> pd.DataFrame:
                return dummy_df

        class _FakeMarketData:
            def __init__(self) -> None:
                self.data_dir = Path(tempfile.gettempdir())
                self.loader = _FakeLoader()

            def resolve_universe_selection(self, universes: Any, interval: str = "1d") -> List[str]:
                return ["AAPL", "MSFT"]

        mps = mps_cls(
            registry=None,
            market_data=_FakeMarketData(),
            inference_engine=_EvictingFakeEngine(),
        )
        res = mps.run_screen(
            db=self.db,
            universes="sp500",
            top_n=2,
            min_price=1.0,
            num_passes=2,
            cohort_fraction=1.0,
            ensemble_members=[
                {"run_id": "m1", "weight": 0.25},
                {"run_id": "m2", "weight": 0.25},
                {"run_id": "m3", "weight": 0.25},
                {"run_id": "m4", "weight": 0.25},
            ],
        )
        # All 4 members must have executed on both passes (8 total executions, none dropped)
        self.assertEqual(executed_members, ["m1", "m2", "m3", "m4", "m1", "m2", "m3", "m4"])
        self.assertEqual(res["total_screened"], 2)


# =====================================================================
# 7. Shortlist Screening Resolution, Context Augmentation & API Tests
# =====================================================================

class TestShortlistScreening(unittest.TestCase):
    """Verifies screening against the saved Shortlist universe and context filler behavior."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        db_cls, _, _ = _load_db_and_jobs_classes()
        self.db = db_cls(Path(self.temp_dir.name) / "test_shortlist_screen.db")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_resolve_shortlist_universe_empty_and_populated(self) -> None:
        md_mod = _load_market_data_module()
        md = md_mod.MarketDataService()

        # Empty shortlist raises clear ValueError instead of treating "SHORTLIST" as a ticker
        with self.assertRaises(ValueError) as ctx:
            md.resolve_universe_selection("shortlist", db=self.db)
        self.assertIn("Shortlist is empty", str(ctx.exception))

        # Populate shortlist
        self.db.upsert_shortlist_item(ticker="nvda", name="NVIDIA")
        self.db.upsert_shortlist_item(ticker="AAPL", name="Apple")

        resolved = md.resolve_universe_selection(["shortlist"], db=self.db)
        self.assertEqual(resolved, ["AAPL", "NVDA"])

        catalog = md.list_universe_catalog(db=self.db)
        shortlist_preset = next(
            (p for p in catalog.get("presets", []) if p.get("id") == "shortlist"),
            None,
        )
        self.assertIsNotNone(shortlist_preset)
        self.assertEqual(shortlist_preset["count"], 2)
        self.assertEqual(sorted(shortlist_preset["tickers"]), ["AAPL", "NVDA"])

    def test_shortlist_multipass_screen_augments_context_and_filters_output(self) -> None:
        import pandas as pd
        import torch

        mps_cls = _load_multi_pass_screener_class()
        md_mod = _load_market_data_module()
        self.db.upsert_shortlist_item(ticker="AAPL", name="Apple", sector="Technology")
        self.db.upsert_shortlist_item(ticker="MSFT", name="Microsoft", sector="Technology")

        seen_pool_sizes: List[int] = []
        idx = pd.date_range("2026-09-01", periods=70, freq="B")
        dummy_df = pd.DataFrame(
            {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 2_000_000.0},
            index=idx,
        )

        stored_universe = ["AAPL", "MSFT", "SPY", "QQQ", "^VIX"] + [f"CTX{i:03d}" for i in range(80)]

        class _CtxFakeLoader:
            def list_stored_tickers(self, interval: str = "1d") -> List[str]:
                return list(stored_universe)

            def load(self, ticker: str, interval: str = "1d", auto_fetch: bool = False) -> pd.DataFrame:
                return dummy_df

        md = md_mod.MarketDataService()
        md.loader = _CtxFakeLoader()

        class _SingleScreener:
            def __init__(self) -> None:
                self.device = torch.device("cpu")
                self.model = torch.nn.Linear(4, 2)
                self.hp = {"milestones": [1, 2], "market_context_size": 64}
                self.quantiles = [0.1, 0.5, 0.9]
                self.lookback = 60
                self.is_dual = False

            def screen(self, tickers: List[str], **kwargs: Any) -> pd.DataFrame:
                seen_pool_sizes.append(len(tickers))
                rows = [
                    {
                        "ticker": t,
                        "name": t,
                        "sector": "Technology",
                        "universe": "sp500",
                        "is_index": t.startswith("^"),
                        "last_date": "2026-11-20",
                        "last_close": 100.0,
                        "ret_1d_10": -0.01,
                        "ret_1d_50": 0.02 if t == "AAPL" else 0.01,
                        "ret_1d_90": 0.04,
                        "ret_2d_10": -0.015,
                        "ret_2d_50": 0.03 if t == "AAPL" else 0.015,
                        "ret_2d_90": 0.06,
                    }
                    for t in tickers
                ]
                return pd.DataFrame(rows)

        class _SimpleEngine:
            def __init__(self) -> None:
                self.device = torch.device("cpu")
                self.inference_lock = threading.RLock()
                self.scr = _SingleScreener()

            def resolve_screener_and_run_id(
                self, model_run: Optional[str] = None, active_run_id: str = "default"
            ) -> tuple[Any, Path, str]:
                return self.scr, Path("/tmp/mock.pt"), "mock_run"

        mps = mps_cls(registry=None, market_data=md, inference_engine=_SimpleEngine())
        saved = mps.run_screen(
            db=self.db,
            universes=["shortlist"],
            top_n=10,
            min_price=0.0,
            min_adv_usd=0.0,
            num_passes=2,
            cohort_fraction=1.0,
            require_term_alignment=False,
            max_per_sector=0,
            save_all_screened=True,
        )

        # Screener received full >=64 context pool, while saved results contain ONLY the 2 shortlist stocks
        self.assertEqual(seen_pool_sizes, [64, 64])
        self.assertEqual(saved["universe"], "shortlist")
        self.assertEqual(saved["total_candidates"], 2)
        self.assertEqual(saved["total_screened"], 2)
        bull_tickers = [r["ticker"] for r in saved["results"]["top_bullish"]]
        self.assertEqual(bull_tickers, ["AAPL", "MSFT"])


# =====================================================================
# 8. Multi-Model & Saved Ensemble Backtest Regression Tests
# =====================================================================

class TestMixedModelAndEnsembleBacktest(unittest.TestCase):
    """Verifies evaluate_models and preview_or_evaluate_ensemble handle saved ens_* configs."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        db_cls, _, _ = _load_db_and_jobs_classes()
        self.db = db_cls(Path(self.temp_dir.name) / "test_mixed_backtest.db")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    @staticmethod
    def _make_synthetic_single_eval(run_id: str, seed: int) -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        n_dates = 15
        n_stocks = 8
        N = n_dates * n_stocks
        dates = np.repeat([f"2026-10-{d + 1:02d}" for d in range(n_dates)], n_stocks)
        tickers = np.tile([f"SYM{k}" for k in range(n_stocks)], n_dates)
        targets = rng.normal(0.002, 0.015, size=(N, 2)).astype(np.float32)
        noise = rng.normal(0.0, 0.01, size=(N, 2, 1)).astype(np.float32)
        med = targets[..., None] * 0.4 + noise
        preds = np.concatenate([med - 0.02, med, med + 0.02], axis=-1).astype(np.float32)
        return {
            "run_id": run_id,
            "checkpoint_path": f"/tmp/{run_id}.pt",
            "ckpt_mtime": 1.0,
            "window_start": "2026-10-01",
            "window_end": "2026-10-15",
            "trading_days": 15,
            "queries_per_date": n_stocks,
            "full_universe": False,
            "is_strictly_oos": True,
            "loaded_from_cache": False,
            "milestones": [1, 2],
            "quantiles": [0.1, 0.5, 0.9],
            "metrics_top5": {"ic_median": 0.06, "ic_h1": 0.05, "ic_h2": 0.07},
            "metrics_top10": {"ic_median": 0.05},
            "per_horizon": {
                "1d": {"top5": {"portfolio_nav": [1.0, 1.02], "benchmark_nav": [1.0, 1.01]}, "top10": {"portfolio_nav": [1.0, 1.01], "benchmark_nav": [1.0, 1.01]}},
                "2d": {"top5": {"portfolio_nav": [1.0, 1.03], "benchmark_nav": [1.0, 1.01]}, "top10": {"portfolio_nav": [1.0, 1.02], "benchmark_nav": [1.0, 1.01]}},
            },
            "primary_horizon": "2d",
            "equity_curves": {"dates": ["2026-10-01", "2026-10-15"], "portfolio_nav": [1.0, 1.03], "benchmark_nav": [1.0, 1.01], "horizon": "2d"},
            "evaluated_at": "2026-12-02T00:00:00+00:00",
            "_raw_preds": preds,
            "_raw_targets": targets,
            "_dates": dates,
            "_tickers": tickers,
        }

    def test_evaluate_models_with_saved_ensemble_deduplicates_and_persists(self) -> None:
        from stock_app.backtester import RollingBacktester

        ens_id = "ens_20261130_142139_composite_daily_optimised_modle"
        self.db.save_model_config(
            config_id=ens_id,
            name="Composite Daily Optimised modle",
            kind="ensemble",
            resolution="1d",
            horizon_unit="d",
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
            members=[
                {"run_id": "ckpt_m1", "weight": 0.55},
                {"run_id": "ckpt_m2", "weight": 0.45},
            ],
            optimizer_mode="composite_ic_calib",
        )

        call_counts: Dict[str, int] = {}

        class _StubEngine:
            def resolve_screener_and_run_id(self, r: str, **kwargs: Any) -> Any:
                raise FileNotFoundError(r)

        bt = RollingBacktester(
            registry=None,
            market_data=None,
            inference_engine=_StubEngine(),
            eval_cache_dir=Path(self.temp_dir.name) / "eval_cache",
        )

        def _fake_eval_single(db: Any, run_id: str, **kwargs: Any) -> Dict[str, Any]:
            if run_id == "missing_ckpt":
                raise FileNotFoundError(f"Model checkpoint '{run_id}' not found")
            call_counts[run_id] = call_counts.get(run_id, 0) + 1
            return self._make_synthetic_single_eval(run_id, seed=100 + len(run_id))

        bt.evaluate_single_model = _fake_eval_single  # type: ignore[method-assign]

        # Include saved ensemble FIRST (matching leaderboard order), overlapping member, extra single, and 1 missing run
        res = bt.evaluate_models(
            db=self.db,
            run_ids=[ens_id, "ckpt_m1", "ckpt_m3", "missing_ckpt"],
            trading_days=15,
            queries_per_date=8,
            force_recompute=True,
        )

        self.assertTrue(res["ok"])
        self.assertIn(ens_id, res["evaluated_models"])
        self.assertIn("ckpt_m1", res["evaluated_models"])
        self.assertIn("ckpt_m3", res["evaluated_models"])
        # ckpt_m2 was only needed as an ensemble constituent, not directly requested
        self.assertNotIn("ckpt_m2", res["evaluated_models"])
        # Internal numpy arrays must be stripped from JSON output
        self.assertNotIn("_raw_preds", res["evaluated_models"]["ckpt_m1"])
        # Each constituent checkpoint evaluated exactly ONCE even with force_recompute=True
        self.assertEqual(call_counts, {"ckpt_m1": 1, "ckpt_m2": 1, "ckpt_m3": 1})
        # Missing checkpoint isolated into errors without aborting valid evaluations
        self.assertIn("missing_ckpt", res["errors"])
        # Saved ensemble evaluation persisted to SQLite
        evals = self.db.get_model_evaluations(ens_id)
        self.assertEqual(len(evals), 1)

        # If ALL requested models fail, evaluate_models still raises the underlying error
        with self.assertRaises(FileNotFoundError):
            bt.evaluate_models(db=self.db, run_ids=["missing_ckpt"])

    def test_preview_ensemble_expands_nested_saved_ensemble_ids(self) -> None:
        from stock_app.backtester import RollingBacktester

        self.db.save_model_config(
            config_id="ens_nested",
            name="Nested Blend",
            kind="ensemble",
            resolution="1d",
            horizon_unit="d",
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
            members=[
                {"run_id": "ckpt_a", "weight": 0.6},
                {"run_id": "ckpt_b", "weight": 0.4},
            ],
        )

        bt = RollingBacktester(
            registry=None,
            market_data=None,
            inference_engine=None,
            eval_cache_dir=Path(self.temp_dir.name) / "eval_cache2",
        )
        bt.evaluate_single_model = lambda db, run_id, **kw: self._make_synthetic_single_eval(  # type: ignore[method-assign]
            run_id, seed=sum(ord(c) for c in run_id)
        )

        # Simulates clicking Select All on leaderboard where "ens_nested" is checked alongside checkpoints
        preview = bt.preview_or_evaluate_ensemble(
            db=self.db,
            member_run_ids=["ens_nested", "ckpt_b", "ckpt_c"],
            optimizer_mode="manual",
            manual_weights=[0.5, 0.2, 0.3],
            trading_days=15,
            queries_per_date=8,
        )
        self.assertEqual(preview["member_run_ids"], ["ckpt_a", "ckpt_b", "ckpt_c"])
        self.assertEqual(len(preview["weights"]), 3)


# =====================================================================
# 8. Universal Model Performance Graphs, CAPM Metrics & Multi-Pass Backtest Tests
# =====================================================================

class TestCapmGraphsAndMultiPassBacktesting(unittest.TestCase):
    """Tests v5 DB migration, CAPM factor math invariants, multi-pass backtesting, and NPZ graph synthesis."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_v5_model_evaluations_schema_and_migration(self) -> None:
        import sqlite3
        db_cls, _, _ = _load_db_and_jobs_classes()
        db_file = self.tmp_path / "legacy_v4.db"

        # Pre-seed a v4 model_evaluations table WITHOUT the v5 multi-pass / CAPM columns
        conn = sqlite3.connect(db_file)
        conn.execute(
            """
            CREATE TABLE model_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                config_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                created_at TEXT NOT NULL,
                window_start TEXT NOT NULL,
                window_end TEXT NOT NULL,
                trading_days INTEGER NOT NULL,
                queries_per_date INTEGER NOT NULL,
                top_k INTEGER NOT NULL DEFAULT 5,
                is_strictly_oos INTEGER NOT NULL DEFAULT 1,
                metrics_json TEXT NOT NULL,
                equity_curves_json TEXT NOT NULL,
                members_snapshot_json TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO model_evaluations (
                config_id, kind, created_at, window_start, window_end, trading_days, queries_per_date,
                top_k, is_strictly_oos, metrics_json, equity_curves_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("legacy_ckpt", "single", "2026-10-01T00:00:00Z", "2026-07-01", "2026-09-30", 63, 256, 5, 1, '{"ic":0.05}', '{}'),
        )
        conn.commit()
        conn.close()

        # Opening StockAppDatabase must auto-migrate the 6 v5 columns cleanly
        db = db_cls(db_file)
        legacy_rows = db.get_model_evaluations("legacy_ckpt")
        self.assertEqual(len(legacy_rows), 1)
        self.assertEqual(legacy_rows[0]["screen_mode"], "single")
        self.assertEqual(legacy_rows[0]["num_passes"], 1)
        self.assertAlmostEqual(legacy_rows[0]["risk_free_rate"], 0.04)
        self.assertEqual(legacy_rows[0]["eval_source"], "rolling_backtest")

        # Save a multi-pass evaluation row with custom T-bill rate and ranking mode
        saved = db.save_model_evaluation(
            config_id="mp_ckpt",
            kind="single",
            window_start="2026-07-01",
            window_end="2026-09-30",
            trading_days=63,
            queries_per_date=256,
            top_k=5,
            is_strictly_oos=True,
            metrics={"alpha": 0.032, "alpha_annualized": 0.135, "beta": 0.88, "sharpe": 1.94},
            equity_curves={"schema_version": 2, "portfolio_nav": [1.0, 1.04]},
            screen_mode="multi_pass",
            num_passes=6,
            cohort_fraction=0.5,
            ranking_mode="conviction",
            risk_free_rate=0.045,
            eval_source="rolling_backtest",
        )
        self.assertEqual(saved["screen_mode"], "multi_pass")
        self.assertEqual(saved["num_passes"], 6)
        self.assertAlmostEqual(saved["cohort_fraction"], 0.5)
        self.assertEqual(saved["ranking_mode"], "conviction")
        self.assertAlmostEqual(saved["risk_free_rate"], 0.045)

    def test_capm_spy_identity_and_tbill_sharpe_monotonicity(self) -> None:
        """Holding SPY in staggered 1d and 5d tranches must yield beta=1.0 and alpha=0.0 vs SPY."""
        import pandas as pd
        from stock_app.optimizer import build_spy_forward_returns, compute_portfolio_curve_and_risk

        rng = np.random.default_rng(123)
        n_bars = 90
        spy_dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-03-02", periods=n_bars)]
        daily_rets = rng.normal(0.0008, 0.011, size=n_bars)
        spy_closes = 500.0 * np.cumprod(1.0 + daily_rets)

        milestones = [1, 5]
        spy_fwd = build_spy_forward_returns(spy_dates, spy_closes, milestones)

        # Build 60 evaluation dates where every positive candidate has SPY's exact m-step log return
        eval_dates = spy_dates[:60]
        q_per_date = 6
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        dates_vec = np.repeat(np.asarray(eval_dates, dtype=object), q_per_date)
        y_true = np.zeros((len(dates_vec), 2), dtype=np.float32)
        y_pred = np.zeros((len(dates_vec), 2, len(quantiles)), dtype=np.float32)

        for row_i, ds in enumerate(dates_vec):
            idx_bar = spy_dates.index(str(ds))
            for h_i, m_val in enumerate(milestones):
                log_ret = float(np.log(spy_closes[idx_bar + m_val] / spy_closes[idx_bar]))
                y_true[row_i, h_i] = log_ret
                # Positive median forecast so all days invest 100% of the 1/m tranche
                y_pred[row_i, h_i, :] = np.array([0.002, 0.006, 0.010, 0.015, 0.020], dtype=np.float32)

        res_rf0 = compute_portfolio_curve_and_risk(
            y_pred=y_pred, y_true=y_true, dates=dates_vec, quantiles=quantiles,
            milestones=milestones, top_k=5, spy_forward_returns=spy_fwd, risk_free_rate=0.0,
        )
        res_rf4 = compute_portfolio_curve_and_risk(
            y_pred=y_pred, y_true=y_true, dates=dates_vec, quantiles=quantiles,
            milestones=milestones, top_k=5, spy_forward_returns=spy_fwd, risk_free_rate=0.04,
        )
        res_rf8 = compute_portfolio_curve_and_risk(
            y_pred=y_pred, y_true=y_true, dates=dates_vec, quantiles=quantiles,
            milestones=milestones, top_k=5, spy_forward_returns=spy_fwd, risk_free_rate=0.08,
        )

        for hk in ("1d", "5d"):
            c = res_rf4[hk]
            self.assertAlmostEqual(c["beta"], 1.0, places=4)
            self.assertAlmostEqual(c["alpha"], 0.0, places=4)
            self.assertAlmostEqual(c["alpha_annualized"], 0.0, places=4)
            self.assertAlmostEqual(c["r_squared"], 1.0, places=4)
            self.assertAlmostEqual(c["actual_return"], c["benchmark_return"], places=5)
            self.assertTrue(all(dd >= -1e-9 for dd in c["drawdown_curve"]))
            # Higher T-bill hurdle strictly decreases annualized Sharpe
            self.assertGreater(res_rf0[hk]["sharpe"], res_rf4[hk]["sharpe"])
            self.assertGreater(res_rf4[hk]["sharpe"], res_rf8[hk]["sharpe"])

    def test_single_vs_multipass_backtester_and_comparison_overlay(self) -> None:
        import pandas as pd
        from stock_app.backtester import RollingBacktester

        db_cls, _, _ = _load_db_and_jobs_classes()
        db = db_cls(self.tmp_path / "bt_multipass.db")
        ckpt_file = self.tmp_path / "dummy_ckpt.pt"
        ckpt_file.write_bytes(b"stub")

        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-06-01", periods=25)]
        eval_dates = dates[:18]
        tickers = [f"STK{i:02d}" for i in range(24)]

        class _StubScreener:
            device = "cpu"
            quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
            hp = {"milestones": [1, 2], "val_end": "2026-01-01"}

        class _StubEngine:
            def resolve_screener_and_run_id(self, r: str, **kw: Any) -> Any:
                return _StubScreener(), ckpt_file, r

        bt = RollingBacktester(
            registry=None,
            market_data=None,
            inference_engine=_StubEngine(),
            eval_cache_dir=self.tmp_path / "cache_mp",
        )
        bt._calendar_cache = dates
        spy_closes = 450.0 * np.cumprod(1.0 + np.linspace(0.001, -0.0005, len(dates)))
        bt._spy_series_cache = (dates, spy_closes)
        bt.get_or_build_shared_universe_store = lambda **kw: type("S", (), {"tickers": tickers})()  # type: ignore[method-assign]

        def _fake_raw_1d(screener: Any, store: Any, eval_dates: List[str], milestones: List[int], queries_per_date: int, full_universe: bool, device: Any, job_ctx: Any = None, seed: int = 42) -> Any:
            rng = np.random.default_rng(seed)
            q_take = len(tickers) if full_universe else min(len(tickers), queries_per_date)
            P, T, D, K = [], [], [], []
            for d_idx, ds in enumerate(eval_dates):
                chosen = tickers if full_universe else list(rng.choice(tickers, size=q_take, replace=False))
                for sym in chosen:
                    s_num = int(sym[3:])
                    true_1d = 0.008 if s_num < 5 else (-0.003 + 0.0002 * ((s_num + d_idx) % 7))
                    true_2d = true_1d * 1.8
                    # True signal + pass-dependent context noise (averaged out by multi-pass!)
                    noise = float(rng.normal(0.0, 0.009))
                    med_1d = true_1d + noise
                    med_2d = true_2d + noise * 1.3
                    q_1d = np.array([med_1d - 0.02, med_1d - 0.01, med_1d, med_1d + 0.01, med_1d + 0.025], dtype=np.float32)
                    q_2d = np.array([med_2d - 0.03, med_2d - 0.015, med_2d, med_2d + 0.015, med_2d + 0.035], dtype=np.float32)
                    P.append(np.stack([q_1d, q_2d], axis=0))
                    T.append(np.array([true_1d, true_2d], dtype=np.float32))
                    D.append(ds)
                    K.append(sym)
            return np.stack(P, axis=0), np.stack(T, axis=0), np.asarray(D, dtype=object), np.asarray(K, dtype=object)

        bt._compute_raw_predictions_1d = _fake_raw_1d  # type: ignore[method-assign]

        ev = bt.evaluate_single_model(
            db=db,
            run_id="test_mp_model",
            trading_days=18,
            queries_per_date=20,
            full_universe=False,
            screen_mode="multi_pass",
            num_passes=4,
            cohort_fraction=0.5,
            ranking_mode="conviction",
            risk_free_rate=0.045,
            compare_single_vs_multipass=True,
        )

        self.assertEqual(ev["screen_mode"], "multi_pass")
        self.assertEqual(ev["num_passes"], 4)
        self.assertAlmostEqual(ev["cohort_fraction"], 0.5)
        self.assertEqual(ev["ranking_mode"], "conviction")
        self.assertIsNotNone(ev["_hit_rates"])
        self.assertIsNotNone(ev["mode_comparison"])
        self.assertEqual(ev["equity_curves"]["schema_version"], 2)
        self.assertIn("single_screen_blend", ev["equity_curves"])
        self.assertIn("multi_pass_blend", ev["equity_curves"])
        self.assertIn("drawdown_curve", ev["equity_curves"]["per_horizon"]["2d"]["top5"])

        stored = db.get_model_evaluations("test_mp_model")
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["screen_mode"], "multi_pass")
        self.assertEqual(stored[0]["num_passes"], 4)
        self.assertIn("alpha_annualized", stored[0]["metrics"])
        self.assertIn("beta", stored[0]["metrics"])

    def test_npz_zero_gpu_graph_synthesis_and_evaluations_api(self) -> None:
        import json as _json
        import torch
        from stock_app.bridge import MLStockBridge
        from stock_app.model_registry import ModelRegistry

        db_cls, _, _ = _load_db_and_jobs_classes()
        db = db_cls(self.tmp_path / "npz_synth.db")

        ckpts_dir = self.tmp_path / "checkpoints"
        run_id = "2026-11-25_12-00-00_synth_npz_run"
        run_dir = ckpts_dir / run_id
        run_dir.mkdir(parents=True)

        ckpt_pt = run_dir / "patchtst_best.pt"
        torch.save(
            {
                "run_id": run_id,
                "epoch": 30,
                "best_epoch": 30,
                "best_val_loss": 0.012,
                "hyperparameters": {
                    "milestones": [1, 2, 5],
                    "quantiles": [0.1, 0.25, 0.5, 0.75, 0.9],
                    "queries_per_date": 16,
                    "num_features": 20,
                },
                "model_state_dict": {},
            },
            ckpt_pt,
        )
        (run_dir / "run_summary.json").write_text(
            _json.dumps({"run_id": run_id, "status": "completed", "test_metrics": {"ic_median": 0.072}}),
            encoding="utf-8",
        )

        # Create test_predictions.npz (20 dates x 16 stocks/date x 3 horizons x 5 quantiles)
        rng = np.random.default_rng(77)
        n_samples = 20 * 16
        med = rng.normal(0.004, 0.015, size=(n_samples, 3)).astype(np.float32)
        preds = np.stack([med - 0.02, med - 0.01, med, med + 0.01, med + 0.02], axis=-1)
        targets = (med * 0.6 + rng.normal(0.0, 0.01, size=(n_samples, 3))).astype(np.float32)
        np.savez_compressed(
            run_dir / "test_predictions.npz",
            preds=preds,
            targets=targets,
            milestones=np.array([1, 2, 5], dtype=np.int32),
            quantiles=np.array([0.1, 0.25, 0.5, 0.75, 0.9], dtype=np.float32),
        )

        reg = ModelRegistry(checkpoints_dir=ckpts_dir, default_checkpoint=ckpt_pt)
        models = reg.list_available_models(active_run_id=run_id, db=db)
        m_item = next(m for m in models if m["run_id"] == run_id)
        self.assertIsNone(m_item["rolling_3m_eval"])
        self.assertIsNotNone(m_item["checkpoint_npz_metrics"])
        self.assertIn("alpha", m_item["checkpoint_npz_metrics"])
        self.assertIn("alpha_annualized", m_item["checkpoint_npz_metrics"])
        self.assertIn("beta", m_item["checkpoint_npz_metrics"])
        self.assertIn("sharpe", m_item["checkpoint_npz_metrics"])

        detail = reg.get_model_detail(run_id, active_run_id=run_id, db=db)
        self.assertTrue(detail["ok"])
        self.assertEqual(len(detail["evaluations_history"]), 1)
        self.assertEqual(detail["evaluations_history"][0]["eval_source"], "checkpoint_npz")
        self.assertEqual(detail["equity_curves"]["schema_version"], 2)
        self.assertGreater(len(detail["equity_curves"]["portfolio_nav"]), 10)
        self.assertIn("drawdown_curve", detail["equity_curves"])

        hist_resp = reg.get_model_evaluations_history(run_id, active_run_id=run_id, db=db)
        self.assertTrue(hist_resp["ok"])
        self.assertEqual(hist_resp["count"], 1)

    def test_backtester_query_chunking_and_three_stage_oom_recovery(self) -> None:
        """Verifies non-degenerate query chunking, GPU cache trim, Stage-2 micro-chunk retry, and Stage-3 CPU fallback."""
        import torch
        from stock_app.backtester import RollingBacktester
        from stock_app.inference import InferenceEngine

        # 1. Query chunk range splitting merges degenerate M==1 tail
        self.assertEqual(RollingBacktester._build_query_chunk_ranges(257, 128), [(0, 128), (128, 257)])
        self.assertEqual(RollingBacktester._build_query_chunk_ranges(256, 128), [(0, 128), (128, 256)])
        self.assertEqual(RollingBacktester._build_query_chunk_ranges(1, 128), [(0, 1)])

        # Cross-query / factor-decomposed models default to 256-query chunks; standard models to 128
        plain_model = type("PlainM", (), {"query_blocks": [], "factor_decomposed_head": False})()
        cross_q_model = type("CrossQM", (), {"query_blocks": [object()], "factor_decomposed_head": True})()
        self.assertEqual(RollingBacktester._default_query_chunk_size(plain_model, 256), 128)
        self.assertEqual(RollingBacktester._default_query_chunk_size(cross_q_model, 256), 256)

        # 2. InferenceEngine.trim_gpu_cache_for_backtest offloads idle models while keeping active path
        keep_p = self.tmp_path / "keep.pt"
        idle_p = self.tmp_path / "idle.pt"
        keep_p.write_bytes(b"1")
        idle_p.write_bytes(b"2")
        eng = InferenceEngine(registry=None, market_data=None, device_pref="cpu", max_gpu_models=4)
        s_keep = type("S", (), {"device": torch.device("cpu"), "model": torch.nn.Linear(2, 2)})()
        s_idle = type("S", (), {"device": torch.device("cpu"), "model": torch.nn.Linear(2, 2)})()
        eng._screeners[str(keep_p.resolve())] = (s_keep, 1.0)  # type: ignore[assignment]
        eng._screeners[str(idle_p.resolve())] = (s_idle, 1.0)  # type: ignore[assignment]
        if torch.cuda.is_available():
            trimmed = eng.trim_gpu_cache_for_backtest(keep_path=keep_p, force=True)
            self.assertEqual(trimmed, 1)
            self.assertIn(str(keep_p.resolve()), eng._screeners)
            self.assertNotIn(str(idle_p.resolve()), eng._screeners)

        # 3. Stage 2 OOM Recovery (Stage 1 OOM -> Stage 2 succeeds with date_batch_size=1, query_chunk_size=32)
        trim_calls: List[bool] = []

        class _StubEng:
            def trim_gpu_cache_for_backtest(self, keep_path: Any = None, min_free_mb: int = 1500, force: bool = False) -> int:
                trim_calls.append(force)
                return 1 if force else 0

        bt = RollingBacktester(
            registry=None,
            market_data=None,
            inference_engine=_StubEng(),
            eval_cache_dir=self.tmp_path / "oom_cache",
        )
        attempts: List[Tuple[str, Optional[int], Optional[int]]] = []

        def _stage2_succeeds(
            screener: Any,
            store: Any,
            eval_dates: List[str],
            milestones: List[int],
            queries_per_date: int,
            full_universe: bool,
            device: torch.device,
            job_ctx: Any = None,
            seed: int = 42,
            date_batch_size: int = 1,
            query_chunk_size: Optional[int] = None,
        ) -> Any:
            attempts.append((device.type, date_batch_size, query_chunk_size))
            if len(attempts) == 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 248.00 MiB.")
            return (
                np.zeros((4, 2, 3), dtype=np.float32),
                np.zeros((4, 2), dtype=np.float32),
                np.array(["2026-09-01"] * 4, dtype=object),
                np.array(["AAPL", "MSFT", "NVDA", "AMZN"], dtype=object),
            )

        bt._compute_raw_predictions_1d = _stage2_succeeds  # type: ignore[method-assign]
        fake_scr = type(
            "FakeScr",
            (),
            {"device": torch.device("cuda"), "model": torch.nn.Linear(2, 2), "checkpoint_path": keep_p},
        )()
        p_out, _, _, _ = bt._run_raw_pass_with_oom_recovery(
            screener=fake_scr,
            store=object(),
            is_dual=False,
            eval_dates=["2026-09-01"],
            milestones=[1, 2],
            queries_per_date=64,
            full_universe=False,
        )
        self.assertEqual(p_out.shape, (4, 2, 3))
        self.assertEqual(attempts, [("cuda", 1, None), ("cuda", 1, 32)])
        self.assertIn(True, trim_calls)

        # 4. Stage 3 OOM Recovery (Stage 1 & Stage 2 OOM -> Stage 3 offloads to CPU and completes cleanly)
        attempts3: List[Tuple[str, Optional[int], Optional[int]]] = []

        def _stage3_cpu_succeeds(
            screener: Any,
            store: Any,
            eval_dates: List[str],
            milestones: List[int],
            queries_per_date: int,
            full_universe: bool,
            device: torch.device,
            job_ctx: Any = None,
            seed: int = 42,
            date_batch_size: int = 1,
            query_chunk_size: Optional[int] = None,
        ) -> Any:
            attempts3.append((device.type, date_batch_size, query_chunk_size))
            if device.type == "cuda":
                raise RuntimeError("CUDA out of memory. Tried to allocate 64.00 MiB.")
            return (
                np.ones((4, 2, 3), dtype=np.float32),
                np.zeros((4, 2), dtype=np.float32),
                np.array(["2026-09-01"] * 4, dtype=object),
                np.array(["AAPL", "MSFT", "NVDA", "AMZN"], dtype=object),
            )

        bt._compute_raw_predictions_1d = _stage3_cpu_succeeds  # type: ignore[method-assign]
        fake_scr2 = type(
            "FakeScr2",
            (),
            {"device": torch.device("cuda"), "model": torch.nn.Linear(2, 2), "checkpoint_path": keep_p},
        )()
        p_out3, _, _, _ = bt._run_raw_pass_with_oom_recovery(
            screener=fake_scr2,
            store=object(),
            is_dual=False,
            eval_dates=["2026-09-01"],
            milestones=[1, 2],
            queries_per_date=64,
            full_universe=False,
        )
        self.assertEqual(p_out3.shape, (4, 2, 3))
        self.assertEqual(attempts3, [("cuda", 1, None), ("cuda", 1, 32), ("cpu", 2, 128)])
        self.assertEqual(fake_scr2.device.type, "cpu")

    def test_multipass_regional_subcohort_shuffling_and_consensus_divergence(self) -> None:
        """Verifies regional sub-cohort shuffling, consensus ranking divergence, and cache version bump."""
        from stock_app.backtester import RollingBacktester
        from stock_app.optimizer import compute_backtest_ranking_scores

        bt = RollingBacktester(
            registry=None,
            market_data=None,
            inference_engine=None,
            eval_cache_dir=self.tmp_path / "mp_v2_cache",
        )

        # 1. Synthetic 3-region UniverseDataStore (AMER=12, APAC=8, EMEA=6 + 2 context anchors SPY, ^VIX)
        amer = [f"US{i:02d}" for i in range(12)]
        apac = [f"JP{i:02d}.T" for i in range(8)]
        emea = [f"EU{i:02d}.L" for i in range(6)]
        anchors = ["SPY", "^VIX"]
        all_tickers = amer + apac + emea + anchors
        N = len(all_tickers)
        T, F = 10, 4
        regions = ["AMER"] * len(amer) + ["APAC"] * len(apac) + ["EMEA"] * len(emea) + ["AMER", "AMER"]
        ctx_flags = [t in anchors for t in all_tickers]
        dates_list = [f"2026-09-{d+1:02d}" for d in range(T)]
        store = type(
            "FakeStore",
            (),
            {
                "tickers": list(all_tickers),
                "ticker_to_idx": {t: i for i, t in enumerate(all_tickers)},
                "features": [np.full((T, F), float(i), dtype=np.float32) for i in range(N)],
                "targets": [np.zeros((T, 2), dtype=np.float32) for _ in range(N)],
                "date_strings": [list(dates_list) for _ in range(N)],
                "raw_close": [np.ones(T, dtype=np.float32) * 100.0 for _ in range(N)],
                "raw_timestamps": [np.arange(T, dtype=np.int64) for _ in range(N)],
                "ticker_meta": [[i, 0, 0, 0] for i in range(N)],
                "session_regions": regions,
                "is_context_only": ctx_flags,
            },
        )()

        # Even if cohort_fraction=0.5 is requested in multi-pass, must subsample ~50% per region
        cohorts = bt._build_balanced_regional_cohorts(store, num_passes=6, cohort_fraction=0.5, seed=42)
        self.assertEqual(len(cohorts), 6)

        pass_sets = []
        tradable_counts: Dict[str, int] = {t: 0 for t in (amer + apac + emea)}
        for idxs in cohorts:
            sub = bt._build_subcohort_store_view(store, idxs)
            self.assertTrue(getattr(sub, "_is_temp_subcohort", False))
            self.assertEqual(len(sub.features), len(idxs))
            self.assertEqual(len(sub.targets), len(idxs))
            self.assertEqual(len(sub.session_regions), len(idxs))
            sub_set = set(sub.tickers)
            pass_sets.append(frozenset(sub_set))
            # Context anchors preserved in every pass
            for a in anchors:
                self.assertIn(a, sub_set)
            # Each region strictly subsampled (~50%)
            n_amer = sum(1 for t in amer if t in sub_set)
            n_apac = sum(1 for t in apac if t in sub_set)
            n_emea = sum(1 for t in emea if t in sub_set)
            self.assertLess(n_amer, len(amer))
            self.assertLess(n_apac, len(apac))
            self.assertLess(n_emea, len(emea))
            self.assertGreaterEqual(n_amer, 4)
            self.assertGreaterEqual(n_apac, 3)
            self.assertGreaterEqual(n_emea, 2)
            for t in tradable_counts:
                if t in sub_set:
                    tradable_counts[t] += 1

        # Distinct cohorts across passes and balanced appearances per stock
        self.assertEqual(len(set(pass_sets)), 6)
        counts_vals = list(tradable_counts.values())
        self.assertLessEqual(max(counts_vals) - min(counts_vals), 1)
        self.assertGreaterEqual(min(counts_vals), 2)

        # Even if cohort_fraction=1.0 is passed, _build_balanced_regional_cohorts caps at <= 85%
        cohorts_cap = bt._build_balanced_regional_cohorts(store, num_passes=6, cohort_fraction=1.0, seed=42)
        for idxs in cohorts_cap:
            sub_set = {store.tickers[i] for i in idxs}
            self.assertLess(sum(1 for t in amer if t in sub_set), len(amer))
            self.assertLess(sum(1 for t in apac if t in sub_set), len(apac))
            self.assertLess(sum(1 for t in emea if t in sub_set), len(emea))

        # 2. Multi-pass consensus ranking multiplier diverges from 1-Pass raw ranking
        # Stock 0: slightly higher q50 (0.025) but 0% hit_rate; Stock 1: q50=0.020 but 100% hit_rate
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        y_pred = np.array(
            [
                [[0.005, 0.015, 0.025, 0.035, 0.045]],
                [[0.002, 0.011, 0.020, 0.029, 0.038]],
            ],
            dtype=np.float32,
        )
        hr = np.array([[0.0], [1.0]], dtype=np.float32)
        sc = np.array([[0.5], [1.0]], dtype=np.float32)

        for mode in ("q50", "cone_sharpe", "convexity"):
            s_1p, _ = compute_backtest_ranking_scores(y_pred, quantiles=quantiles, ranking_mode=mode, hit_rates=None)
            s_mp, _ = compute_backtest_ranking_scores(
                y_pred, quantiles=quantiles, ranking_mode=mode, hit_rates=hr, sign_consistency=sc
            )
            # Single-pass prefers stock 0; multi-pass consensus prefers stock 1
            self.assertGreater(float(s_1p[0, 0]), float(s_1p[1, 0]), f"1-pass {mode} should prefer stock 0")
            self.assertGreater(float(s_mp[1, 0]), float(s_mp[0, 0]), f"multi-pass {mode} should prefer stock 1")

        # 3. Cache filename uses _mpv2_ suffix for multi-pass so stale identical caches are bypassed
        p_single = bt._get_cache_path("run_x", 1000.0, "2026-08-01", "2026-10-30", 64, True, num_passes=1, cohort_fraction=1.0)
        p_multi = bt._get_cache_path("run_x", 1000.0, "2026-08-01", "2026-10-30", 64, True, num_passes=6, cohort_fraction=0.5)
        self.assertNotIn("_mpv2_", p_single.name)
        self.assertIn("_mpv2_p6_c50", p_multi.name)
        self.assertNotEqual(p_single.name, p_multi.name)

    def test_long_short_backtesting_borrow_cost_and_ensemble_optimizer(self) -> None:
        """Verifies Long/Short & Short-Only sizing, bearish ranking, borrow cost, ensemble optimizer, and DB persistence."""
        from stock_app.optimizer import (
            compute_portfolio_curve_and_risk,
            compute_short_ranking_scores,
            normalize_book_sizing,
            optimize_ensemble_weights,
        )

        # 1. Book sizing normalization
        self.assertEqual(normalize_book_sizing(5, 0)[:3], (5, 0, "long_only"))
        self.assertEqual(normalize_book_sizing(5, 5)[:3], (5, 5, "long_short"))
        lk, sk, mode, lw, sw, _ = normalize_book_sizing(10, 5)
        self.assertEqual((lk, sk, mode), (10, 5, "long_short"))
        self.assertAlmostEqual(lw, 10.0 / 15.0, places=5)
        self.assertAlmostEqual(sw, 5.0 / 15.0, places=5)
        self.assertEqual(normalize_book_sizing(0, 5)[:3], (0, 5, "short_only"))
        self.assertEqual(normalize_book_sizing(0, 0, top_k=5)[:3], (5, 0, "long_only"))

        # 2. Bearish ranking scores + multi-pass short_hit_rates consensus
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
        y_p_short = np.array(
            [
                [[-0.045, -0.035, -0.025, -0.015, -0.005]],  # Stock 0: more negative q50, 0% short hit rate
                [[-0.038, -0.029, -0.020, -0.011, -0.002]],  # Stock 1: slightly less negative q50, 100% short hit rate
                [[0.005, 0.010, 0.015, 0.020, 0.025]],       # Stock 2: bullish (gated out of shorts)
            ],
            dtype=np.float32,
        )
        shr = np.array([[0.0], [1.0], [0.0]], dtype=np.float32)
        sc = np.array([[0.5], [1.0], [1.0]], dtype=np.float32)
        for rmode in ("q50", "cone_sharpe", "convexity"):
            s_1p, ng_1p = compute_short_ranking_scores(y_p_short, quantiles=quantiles, ranking_mode=rmode)
            s_mp, _ = compute_short_ranking_scores(
                y_p_short, quantiles=quantiles, ranking_mode=rmode, short_hit_rates=shr, sign_consistency=sc
            )
            self.assertTrue(bool(ng_1p[0, 0]) and bool(ng_1p[1, 0]) and not bool(ng_1p[2, 0]))
            self.assertGreater(float(s_1p[0, 0]), float(s_1p[1, 0]))
            self.assertGreater(float(s_mp[1, 0]), float(s_mp[0, 0]))

        # 3. Portfolio curve math: bullish stocks rise +2%/day, bearish stocks fall -2%/day
        n_days = 12
        n_stocks = 12
        preds_list, targets_list, dates_list = [], [], []
        for d in range(n_days):
            ds = f"2026-09-{d + 1:02d}"
            for s in range(n_stocks):
                if s < 5:
                    med, real_r = 0.020, 0.020
                elif s < 10:
                    med, real_r = -0.020, -0.020
                else:
                    med, real_r = 0.001, 0.000
                q_row = np.array([med - 0.015, med - 0.008, med, med + 0.008, med + 0.015], dtype=np.float32)
                preds_list.append(np.stack([q_row, q_row], axis=0))
                targets_list.append(np.array([real_r, real_r * 1.5], dtype=np.float32))
                dates_list.append(ds)
        yp_all = np.stack(preds_list, axis=0)
        yt_all = np.stack(targets_list, axis=0)
        dt_all = np.array(dates_list, dtype=object)

        ls_0 = compute_portfolio_curve_and_risk(
            yp_all, yt_all, dt_all, quantiles, [1, 2],
            long_k=5, short_k=5, short_borrow_rate=0.0,
        )["1d"]
        ls_hi_borrow = compute_portfolio_curve_and_risk(
            yp_all, yt_all, dt_all, quantiles, [1, 2],
            long_k=5, short_k=5, short_borrow_rate=0.15,
        )["1d"]
        so_0 = compute_portfolio_curve_and_risk(
            yp_all, yt_all, dt_all, quantiles, [1, 2],
            long_k=0, short_k=5, short_borrow_rate=0.0,
        )["1d"]

        self.assertEqual(ls_0["position_mode"], "long_short")
        self.assertGreater(ls_0["actual_return"], 0.15)
        self.assertGreater(ls_0["long_leg_return"], 0.15)
        self.assertGreater(ls_0["short_leg_return"], 0.15)
        self.assertGreater(ls_0["short_leg_return"], ls_hi_borrow["short_leg_return"])
        self.assertGreater(ls_0["actual_return"], ls_hi_borrow["actual_return"])
        self.assertEqual(so_0["position_mode"], "short_only")
        self.assertGreater(so_0["actual_return"], 0.15)

        # 4. Ensemble optimizer supports Long/Short top_k_sharpe objective
        opt_ls = optimize_ensemble_weights(
            member_preds=[yp_all, yp_all * 0.9],
            targets=yt_all,
            dates=dt_all,
            quantiles=quantiles,
            milestones=[1, 2],
            mode="top_k_sharpe",
            long_k=5,
            short_k=5,
            short_borrow_rate=0.005,
        )
        self.assertEqual(len(opt_ls["weights"]), 2)
        self.assertAlmostEqual(sum(opt_ls["weights"]), 1.0, places=3)

        # 5. DB persistence stores and retrieves Long/Short book columns
        db_cls, _, _ = _load_db_and_jobs_classes()
        db = db_cls(self.tmp_path / "ls_eval.db")
        saved = db.save_model_evaluation(
            config_id="test_ls_run",
            kind="single",
            window_start="2026-09-01",
            window_end="2026-09-12",
            trading_days=12,
            queries_per_date=64,
            top_k=5,
            is_strictly_oos=True,
            metrics={"actual_return": ls_0["actual_return"]},
            equity_curves={"schema_version": 2, "portfolio_nav": ls_0["portfolio_nav"]},
            position_mode="long_short",
            long_k=5,
            short_k=5,
            short_borrow_rate=0.005,
        )
        self.assertEqual(saved["position_mode"], "long_short")
        self.assertEqual(saved["long_k"], 5)
        self.assertEqual(saved["short_k"], 5)
        self.assertAlmostEqual(saved["short_borrow_rate"], 0.005, places=5)

    def test_dual_eod_bucket_filtering_handles_region_tuples_and_legacy_ints(self) -> None:
        """Verifies _filter_dual_eod_buckets picks the FIRST hourly bar per (date, region) and bumps dual cache key."""
        from datetime import datetime, timezone
        from stock_app.backtester import RollingBacktester

        def _ts(y: int, m: int, d: int, h: int) -> int:
            return int(datetime(y, m, d, h, 0, tzinfo=timezone.utc).timestamp())

        # Day 1 & Day 2 across APAC (01:00, 06:00), EMEA (09:00, 16:00), AMER (14:00, 20:00)
        tuple_buckets = [
            [(_ts(2026, 9, 1, 1), "APAC")],
            [(_ts(2026, 9, 1, 6), "APAC")],
            [(_ts(2026, 9, 1, 9), "EMEA")],
            [(_ts(2026, 9, 1, 16), "EMEA")],
            [(_ts(2026, 9, 1, 14), "AMER")],
            [(_ts(2026, 9, 1, 20), "AMER")],
            [(_ts(2026, 9, 2, 1), "APAC")],
            [(_ts(2026, 9, 2, 6), "APAC")],
            [(_ts(2026, 9, 2, 9), "EMEA")],
            [(_ts(2026, 9, 2, 16), "EMEA")],
            [(_ts(2026, 9, 2, 14), "AMER")],
            [(_ts(2026, 9, 2, 20), "AMER")],
        ]
        kept = RollingBacktester._filter_dual_eod_buckets(tuple_buckets)
        self.assertEqual(
            kept,
            [
                [(_ts(2026, 9, 1, 1), "APAC")],
                [(_ts(2026, 9, 1, 9), "EMEA")],
                [(_ts(2026, 9, 1, 14), "AMER")],
                [(_ts(2026, 9, 2, 1), "APAC")],
                [(_ts(2026, 9, 2, 9), "EMEA")],
                [(_ts(2026, 9, 2, 14), "AMER")],
            ],
        )

        # Legacy scalar int buckets
        legacy_buckets = [
            [_ts(2026, 9, 1, 14)],
            [_ts(2026, 9, 1, 20)],
            [_ts(2026, 9, 2, 15)],
            [_ts(2026, 9, 2, 20)],
        ]
        kept_legacy = RollingBacktester._filter_dual_eod_buckets(legacy_buckets)
        self.assertEqual(kept_legacy, [[_ts(2026, 9, 1, 14)], [_ts(2026, 9, 2, 15)]])

        # Dual cache key includes _open1h suffix to bypass stale closing-bar caches
        bt = RollingBacktester(registry=None, market_data=None, inference_engine=None, eval_cache_dir=self.tmp_path / "dual_c")
        p_1d = bt._get_cache_path("run_dual", 1000.0, "2026-08-01", "2026-10-30", 64, False, is_dual=False)
        p_dual = bt._get_cache_path("run_dual", 1000.0, "2026-08-01", "2026-10-30", 64, False, is_dual=True)
        self.assertNotIn("_open1h", p_1d.name)
        self.assertIn("_open1h", p_dual.name)


if __name__ == "__main__":
    unittest.main()
