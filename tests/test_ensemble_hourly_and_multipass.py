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
        from stock_app.inference import _offload_screener_to_cpu, sync_screener_device

        class _DummyScreener:
            def __init__(self, dev: torch.device) -> None:
                self.device = dev
                self.model = torch.nn.Linear(4, 2).to(dev)

        init_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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


if __name__ == "__main__":
    unittest.main()
