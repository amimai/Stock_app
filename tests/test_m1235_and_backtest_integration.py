"""Comprehensive verification test suite for m1235 models, 20-feature cross-sectional pipeline,
best checkpoints discovery, backtest integration, and live HTTP API endpoints.
"""

from __future__ import annotations

from http import HTTPStatus
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List
import unittest
import urllib.request

# Ensure Stock_app root is in sys.path
APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import numpy as np
import pandas as pd
import torch

from stock_app.bridge import MLStockBridge
from stock_app.config import CHAMPION_RUN_ID, DESIGNATED_BEST_CHECKPOINTS
from stock_app.cones import build_cone_and_summary, enrich_prediction_with_realized
from stock_app.db import StockAppDatabase
from stock_app.inference import install_safe_meta_embedder_guard, is_cuda_oom
from stock_app.server import StockAppRequestHandler, create_server
from src.features import (
    CROSS_SECTIONAL_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    FeatureExtractor,
)


class TestConeUtils3dMilestones(unittest.TestCase):
    """Verifies cone_utils extraction of 3d milestone and dynamic horizon fields."""

    def setUp(self) -> None:
        self.anchor_date = "2026-03-02"
        self.anchor_close = 150.0

    def test_build_cone_and_summary_m1235(self) -> None:
        milestones = [1, 2, 3, 5]
        quantiles = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        pred_rets = np.array(
            [
                [-0.02, -0.01, -0.005, 0.008, 0.015, 0.025, 0.035],  # 1d
                [-0.03, -0.02, -0.010, 0.014, 0.025, 0.040, 0.055],  # 2d
                [-0.04, -0.025, -0.012, 0.021, 0.035, 0.052, 0.070], # 3d
                [-0.05, -0.035, -0.018, 0.030, 0.050, 0.075, 0.100], # 5d
            ],
            dtype=np.float64,
        )

        cone, summary = build_cone_and_summary(
            anchor_date=self.anchor_date,
            anchor_close=self.anchor_close,
            milestones=milestones,
            quantiles=quantiles,
            pred_cum_returns=pred_rets,
        )

        # Cone structure
        self.assertEqual(len(cone["milestones"]), 4)
        m3 = cone["milestones"][2]
        self.assertEqual(m3["horizon_days"], 3)
        self.assertAlmostEqual(m3["returns"]["q50"], 0.021, places=4)
        self.assertAlmostEqual(m3["prices"]["q50"], 150.0 * math.exp(0.021), places=4)
        self.assertGreater(m3["spread_50"], 0.0)
        self.assertGreater(m3["spread_80"], 0.0)

        # Summary structure for 3d
        self.assertIn("cum3d_ret_50", summary)
        self.assertAlmostEqual(summary["cum3d_ret_50"], 0.021, places=4)
        self.assertAlmostEqual(summary["cum3d_ret_10"], -0.025, places=4)
        self.assertAlmostEqual(summary["cum3d_ret_90"], 0.052, places=4)
        self.assertAlmostEqual(summary["price_3d_50"], 150.0 * math.exp(0.021), places=4)
        self.assertIsNotNone(summary["volatility_spread_3d"])
        self.assertGreater(summary["volatility_spread_3d"], 0.0)
        self.assertIsNotNone(summary["skew_3d"])

        # 5d summary
        self.assertAlmostEqual(summary["cum5d_ret_50"], 0.030, places=4)
        self.assertAlmostEqual(summary["price_5d_50"], 150.0 * math.exp(0.030), places=4)

        # 20d milestone is absent in m1235 -> must safely be None
        self.assertIsNone(summary["cum20d_ret_50"])
        self.assertIsNone(summary["price_20d_50"])
        self.assertIsNone(summary["volatility_spread_20d"])

        # Horizons map check
        horizons = summary["horizons"]
        self.assertIn("1d", horizons)
        self.assertIn("2d", horizons)
        self.assertIn("3d", horizons)
        self.assertIn("5d", horizons)
        self.assertNotIn("20d", horizons)

    def test_build_cone_and_summary_m12520(self) -> None:
        milestones = [1, 2, 5, 20]
        quantiles = [0.10, 0.50, 0.90]
        pred_rets = np.array(
            [
                [-0.01, 0.005, 0.02],   # 1d
                [-0.02, 0.012, 0.035],  # 2d
                [-0.04, 0.028, 0.07],   # 5d
                [-0.08, 0.065, 0.15],   # 20d
            ],
            dtype=np.float64,
        )

        cone, summary = build_cone_and_summary(
            anchor_date=self.anchor_date,
            anchor_close=self.anchor_close,
            milestones=milestones,
            quantiles=quantiles,
            pred_cum_returns=pred_rets,
        )

        self.assertIsNone(summary["cum3d_ret_50"])
        self.assertIsNone(summary["price_3d_50"])
        self.assertAlmostEqual(summary["cum20d_ret_50"], 0.065, places=4)
        self.assertAlmostEqual(summary["price_20d_50"], 150.0 * math.exp(0.065), places=4)

    def test_enrich_prediction_with_realized_3d(self) -> None:
        dates = pd.bdate_range("2026-03-02", periods=8)
        closes = [150.0, 152.0, 154.0, 156.0, 158.0, 160.0, 162.0, 164.0]
        df = pd.DataFrame(
            {
                "Open": [c - 0.5 for c in closes],
                "High": [c + 1.0 for c in closes],
                "Low": [c - 1.0 for c in closes],
                "Close": closes,
                "Volume": [500000] * len(closes),
            },
            index=dates,
        )

        pred = {
            "anchor_date": "2026-03-02",
            "anchor_close": 150.0,
            "cone": {
                "milestones": [
                    {
                        "horizon_days": 1,
                        "prices": {"q10": 148.0, "q50": 151.0, "q90": 153.0},
                        "returns": {"q10": -0.013, "q50": 0.007, "q90": 0.02},
                    },
                    {
                        "horizon_days": 2,
                        "prices": {"q10": 149.0, "q50": 153.0, "q90": 156.0},
                        "returns": {"q10": -0.007, "q50": 0.02, "q90": 0.04},
                    },
                    {
                        "horizon_days": 3,
                        "prices": {"q10": 151.0, "q50": 155.0, "q90": 159.0},
                        "returns": {"q10": 0.007, "q50": 0.033, "q90": 0.06},
                    },
                    {
                        "horizon_days": 5,
                        "prices": {"q10": 153.0, "q50": 158.0, "q90": 163.0},
                        "returns": {"q10": 0.02, "q50": 0.053, "q90": 0.086},
                    },
                ]
            },
        }

        enriched = enrich_prediction_with_realized(pred, df)
        ms = enriched["cone"]["milestones"]
        self.assertEqual(len(ms), 4)

        m3 = ms[2]
        self.assertEqual(m3["horizon_days"], 3)
        self.assertTrue(m3["is_realized"])
        self.assertEqual(m3["actual_close"], 156.0)
        self.assertTrue(m3["in_80_band"])
        self.assertTrue(m3["direction_correct"])


class TestCrossSectionalFeaturesPipeline(unittest.TestCase):
    """Verifies that 20-feature models compute non-zero cross-sectional features."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.test_db = StockAppDatabase(Path(cls.temp_dir.name) / "test_cs.db")
        cls.bridge = MLStockBridge(cls.test_db)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp_dir.cleanup()

    def test_feature_columns_definition(self) -> None:
        self.assertEqual(len(FEATURE_COLUMNS), 20)
        self.assertIn("excess_return_1d", CROSS_SECTIONAL_FEATURE_COLUMNS)
        self.assertIn("excess_return_5d", CROSS_SECTIONAL_FEATURE_COLUMNS)
        self.assertIn("return_rank_1d", CROSS_SECTIONAL_FEATURE_COLUMNS)
        self.assertIn("return_rank_5d", CROSS_SECTIONAL_FEATURE_COLUMNS)
        for col in CROSS_SECTIONAL_FEATURE_COLUMNS:
            self.assertIn(col, FEATURE_COLUMNS)

    def test_load_market_pool_cross_sectional_non_zero(self) -> None:
        fe = FeatureExtractor(feature_cols=FEATURE_COLUMNS)
        pool = self.bridge.market_data.load_market_pool_as_of(
            target_ticker="AAPL",
            lookback=60,
            fe=fe,
            as_of_date=None,
            max_pool_size=32,
        )
        self.assertGreater(len(pool), 0)
        ticker, arr = pool[0]
        self.assertEqual(arr.shape, (60, 20))

        cs_slice = arr[:, 16:]
        non_zero_elements = np.count_nonzero(cs_slice)
        self.assertGreater(non_zero_elements, 100, "Cross-sectional features should not be zeroed out")

        excess_1d = arr[:, 16]
        return_rank_1d = arr[:, 18]
        self.assertFalse(np.all(excess_1d == 0.0), "excess_return_1d should not be all zeros")
        self.assertFalse(np.all(return_rank_1d == 0.0), "return_rank_1d should not be all zeros")


class TestDesignatedBestCheckpointsAndDiscovery(unittest.TestCase):
    """Verifies discovery of champion and designated checkpoints, summaries, and backtest data."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.test_db = StockAppDatabase(Path(cls.temp_dir.name) / "test_disc.db")
        cls.bridge = MLStockBridge(cls.test_db)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp_dir.cleanup()

    def test_designated_checkpoints_config_mapping(self) -> None:
        self.assertEqual(CHAMPION_RUN_ID, "2026-11-10_17-03-05_15y_20feat_m1235_ic_e65")
        required_keys = [
            "2026-11-10_17-03-05_15y_20feat_m1235_ic_e65",
            "2026-11-14_13-58-28_15y_20feat_m1235_broad_ic",
            "2026-11-12_02-07-55_15y_20feat_m1235_deep_ic",
            "2026-11-05_19-13-29_15y_20feat_headsync_ic_60ep",
        ]
        for key in required_keys:
            self.assertIn(key, DESIGNATED_BEST_CHECKPOINTS)
            self.assertIn("role", DESIGNATED_BEST_CHECKPOINTS[key])

    def test_list_available_models_reconciliation(self) -> None:
        models = self.bridge.list_available_models()
        self.assertGreater(len(models), 0)

        model_ids = {m["run_id"]: m for m in models}

        self.assertIn(CHAMPION_RUN_ID, model_ids)
        champ = model_ids[CHAMPION_RUN_ID]
        self.assertTrue(champ["exists"])
        self.assertEqual(champ["champion_role"], "Overall Champion (m1235)")
        self.assertTrue(champ["is_recommended"])
        self.assertEqual(champ["milestones"], [1, 2, 3, 5])
        self.assertEqual(champ["num_features"], 20)
        self.assertIsNotNone(champ.get("backtest"))
        self.assertTrue(champ["has_test_predictions"])

        broad_id = "2026-11-14_13-58-28_15y_20feat_m1235_broad_ic"
        self.assertIn(broad_id, model_ids)
        broad = model_ids[broad_id]
        self.assertEqual(broad["market_context_size"], 256)
        self.assertTrue(broad["has_extrapolation"])

        deep_id = "2026-11-12_02-07-55_15y_20feat_m1235_deep_ic"
        self.assertIn(deep_id, model_ids)
        deep = model_ids[deep_id]
        self.assertEqual(deep["num_layers"], 8)

        headsync_id = "2026-11-05_19-13-29_15y_20feat_headsync_ic_60ep"
        self.assertIn(headsync_id, model_ids)
        headsync = model_ids[headsync_id]
        self.assertEqual(headsync["milestones"], [1, 2, 5, 20])

    def test_get_model_detail_champion(self) -> None:
        detail = self.bridge.get_model_detail(CHAMPION_RUN_ID)
        self.assertTrue(detail["ok"])
        self.assertEqual(detail["run_id"], CHAMPION_RUN_ID)

        self.assertTrue(detail["has_test_predictions"])
        npz_summary = detail["test_predictions_summary"]
        self.assertIsNotNone(npz_summary)
        self.assertTrue(npz_summary["exists"])
        self.assertEqual(npz_summary["num_samples"], 8064)
        self.assertEqual(npz_summary["num_horizons"], 4)
        self.assertEqual(npz_summary["num_quantiles"], 7)
        self.assertEqual(npz_summary["milestones"], [1, 2, 3, 5])
        self.assertEqual(npz_summary["preds_shape"], [8064, 4, 7])
        self.assertEqual(npz_summary["targets_shape"], [8064, 4])

        te = detail["summary"].get("test_evaluation", {})
        self.assertIn("per_horizon", te)
        self.assertIn("3d", te["per_horizon"])
        d3 = te["per_horizon"]["3d"]
        self.assertIn("mae", d3)
        self.assertIn("ic", d3)
        self.assertIn("backtest_actual_return", d3)

        self.assertIn("backtest", te)
        bt = te["backtest"]
        self.assertEqual(bt["top_k"], 5)
        self.assertIn("3d", bt["horizons"])

    def test_get_model_detail_extrapolation(self) -> None:
        broad_id = "2026-11-14_13-58-28_15y_20feat_m1235_broad_ic"
        detail = self.bridge.get_model_detail(broad_id)
        self.assertTrue(detail["ok"])
        self.assertTrue(detail["has_extrapolation"])
        extrap = detail.get("extrapolation") or detail["summary"].get("extrapolation")
        self.assertIsNotNone(extrap)
        self.assertIn("best_fit_model", extrap)
        self.assertIn("projected_target", extrap)


class TestCUDAOutOfMemoryGracefulFallback(unittest.TestCase):
    """Verifies that MLStockBridge catches CUDA OOM and seamlessly falls back to CPU."""

    def test_oom_resilience_helper(self) -> None:
        oom_exc = torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")
        self.assertTrue(is_cuda_oom(oom_exc))

        gen_exc = RuntimeError("CUDA out of memory on device 0")
        self.assertTrue(is_cuda_oom(gen_exc))

        other_exc = ValueError("Some other error")
        self.assertFalse(is_cuda_oom(other_exc))

    def test_safe_meta_embedder_guard_clamps_oov_indices(self) -> None:
        from src.metadata import StockMetadataEmbedder

        emb = StockMetadataEmbedder(
            num_tickers=1222,
            num_sectors=14,
            num_universes=16,
            num_asset_classes=4,
            d_model=32,
        )
        fake_hp = {"ticker_vocab": {"UNKNOWN": 0, "AAPL": 1, "MSFT": 1121}}
        fake_sd = {
            "ticker_embed.weight": torch.zeros(1222, 16),
            "sector_embed.weight": torch.zeros(14, 8),
            "universe_embed.weight": torch.zeros(9, 8),
            "is_index_embed.weight": torch.zeros(2, 4),
        }
        install_safe_meta_embedder_guard(emb, hp=fake_hp, state_dict=fake_sd)
        self.assertTrue(getattr(emb, "_safe_bounds_guarded", False))

        t_idx = torch.tensor([[0, 1121, 1150, 9999, -1]], dtype=torch.long)
        s_idx = torch.tensor([[0, 1, 13, 99, -2]], dtype=torch.long)
        u_idx = torch.tensor([[0, 1, 8, 15, -1]], dtype=torch.long)
        i_idx = torch.tensor([[0, 1, 2, 3, -1]], dtype=torch.long)

        t_ref = torch.tensor([[0, 1121, 0, 0, 0]], dtype=torch.long)
        s_ref = torch.tensor([[0, 1, 13, 0, 0]], dtype=torch.long)
        u_ref = torch.tensor([[0, 1, 8, 8, 0]], dtype=torch.long)
        i_ref = torch.tensor([[0, 1, 1, 1, 0]], dtype=torch.long)

        emb.eval()
        with torch.no_grad():
            expected = emb(t_ref, s_ref, u_ref, i_ref)
            out = emb(t_idx, s_idx, u_idx, i_idx)
            out_kw_new = emb(t_idx, s_idx, u_idx, asset_class_id=i_idx)
            out_kw_legacy = emb(t_idx, s_idx, u_idx, is_index=i_idx)

        self.assertEqual(tuple(out.shape), (1, 5, 32))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.equal(out, expected))
        self.assertTrue(torch.equal(out_kw_new, expected))
        self.assertTrue(torch.equal(out_kw_legacy, expected))

        with self.assertRaises(TypeError):
            emb(t_idx, s_idx, u_idx, asset_class_id=i_idx, is_index=i_idx)
        with self.assertRaises(TypeError):
            emb(t_idx, s_idx, u_idx)

    def test_safe_meta_embedder_guard_asset_class_sd_and_nested_prefix(self) -> None:
        from src.metadata import StockMetadataEmbedder

        class _Wrapper(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.meta_embedder = StockMetadataEmbedder(
                    num_tickers=32,
                    num_sectors=14,
                    num_universes=16,
                    num_asset_classes=4,
                    d_model=32,
                )

        wrapper = _Wrapper()
        install_safe_meta_embedder_guard(
            wrapper,
            state_dict={"meta_embedder.asset_class_embed.weight": torch.zeros(2, 4)},
        )
        self.assertTrue(getattr(wrapper.meta_embedder, "_safe_bounds_guarded", False))

        t_idx = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
        s_idx = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
        u_idx = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
        a_idx = torch.tensor([[0, 1, 2, 3, -1]], dtype=torch.long)
        a_ref = torch.tensor([[0, 1, 1, 1, 0]], dtype=torch.long)

        wrapper.meta_embedder.eval()
        with torch.no_grad():
            expected = wrapper.meta_embedder(t_idx, s_idx, u_idx, a_ref)
            out = wrapper.meta_embedder(t_idx, s_idx, u_idx, asset_class_id=a_idx)

        self.assertEqual(tuple(out.shape), (1, 5, 32))
        self.assertTrue(torch.equal(out, expected))

    def test_safe_meta_embedder_guard_legacy_is_index_embed_module(self) -> None:
        class _LegacyMetaEmbedder(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ticker_embed = torch.nn.Embedding(10, 4)
                self.sector_embed = torch.nn.Embedding(6, 4)
                self.universe_embed = torch.nn.Embedding(10, 4)
                self.is_index_embed = torch.nn.Embedding(3, 4)
                self.last_args: tuple[torch.Tensor, ...] | None = None

            def forward(
                self,
                ticker_idx: torch.Tensor,
                sector_idx: torch.Tensor,
                universe_idx: torch.Tensor,
                is_index: torch.Tensor,
            ) -> torch.Tensor:
                self.last_args = (ticker_idx, sector_idx, universe_idx, is_index)
                return (
                    self.ticker_embed(ticker_idx)
                    + self.sector_embed(sector_idx)
                    + self.universe_embed(universe_idx)
                    + self.is_index_embed(is_index)
                )

        legacy_emb = _LegacyMetaEmbedder()
        fake_sd = {
            "ticker_embed.weight": torch.zeros(8, 4),
            "sector_embed.weight": torch.zeros(5, 4),
            "universe_embed.weight": torch.zeros(9, 4),
            "is_index_embed.weight": torch.zeros(2, 4),
        }
        install_safe_meta_embedder_guard(legacy_emb, state_dict=fake_sd)
        self.assertTrue(getattr(legacy_emb, "_safe_bounds_guarded", False))

        wrapped_forward = legacy_emb.forward
        install_safe_meta_embedder_guard(legacy_emb, state_dict=fake_sd)
        self.assertIs(legacy_emb.forward, wrapped_forward)

        t_idx = torch.tensor([[0, 7, 8, 99, -1]], dtype=torch.long)
        s_idx = torch.tensor([[0, 4, 5, 12, -3]], dtype=torch.long)
        u_idx = torch.tensor([[0, 8, 9, 20, -2]], dtype=torch.long)
        i_idx = torch.tensor([[0, 1, 2, 5, -1]], dtype=torch.long)

        expected_t = torch.tensor([[0, 7, 0, 0, 0]], dtype=torch.long)
        expected_s = torch.tensor([[0, 4, 0, 0, 0]], dtype=torch.long)
        expected_u = torch.tensor([[0, 8, 8, 8, 0]], dtype=torch.long)
        expected_i = torch.tensor([[0, 1, 1, 1, 0]], dtype=torch.long)

        with torch.no_grad():
            out_pos = legacy_emb(t_idx, s_idx, u_idx, i_idx)
            self.assertIsNotNone(legacy_emb.last_args)
            assert legacy_emb.last_args is not None
            self.assertTrue(torch.equal(legacy_emb.last_args[0], expected_t))
            self.assertTrue(torch.equal(legacy_emb.last_args[1], expected_s))
            self.assertTrue(torch.equal(legacy_emb.last_args[2], expected_u))
            self.assertTrue(torch.equal(legacy_emb.last_args[3], expected_i))

            out_kw = legacy_emb(t_idx, s_idx, u_idx, is_index=i_idx)
            self.assertTrue(torch.equal(out_pos, out_kw))
            self.assertEqual(tuple(out_pos.shape), (1, 5, 4))
            self.assertTrue(torch.isfinite(out_pos).all())


class TestLiveHttpEndpoints(unittest.TestCase):
    """Live end-to-end HTTP tests verifying /api/models, /api/predict, /api/screen, and /api/overview."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.test_db = StockAppDatabase(Path(cls.temp_dir.name) / "test_live_http.db")
        cls.test_bridge = MLStockBridge(cls.test_db)
        cls.server = create_server("127.0.0.1", 0, db=cls.test_db, bridge=cls.test_bridge)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.2)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.temp_dir.cleanup()

    def test_http_get_models_includes_champion(self) -> None:
        url = f"http://127.0.0.1:{self.port}/api/models"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, HTTPStatus.OK)
            data = json.loads(resp.read().decode("utf-8"))

        self.assertTrue(data["ok"])
        self.assertIn("models", data)
        self.assertIn(data["active_run_id"], [CHAMPION_RUN_ID, "default"])

        champ_item = next((m for m in data["models"] if m["run_id"] == CHAMPION_RUN_ID), None)
        self.assertIsNotNone(champ_item)
        self.assertEqual(champ_item["milestones"], [1, 2, 3, 5])
        self.assertEqual(champ_item["num_features"], 20)
        self.assertTrue(champ_item["has_test_predictions"])

    def test_http_get_model_detail_backtest(self) -> None:
        url = f"http://127.0.0.1:{self.port}/api/models/{CHAMPION_RUN_ID}"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, HTTPStatus.OK)
            data = json.loads(resp.read().decode("utf-8"))

        self.assertTrue(data["ok"])
        self.assertIn("test_predictions_summary", data)
        self.assertEqual(data["test_predictions_summary"]["milestones"], [1, 2, 3, 5])

        te = data["summary"]["test_evaluation"]
        self.assertIn("backtest", te)
        self.assertIn("3d", te["per_horizon"])

    def test_http_predict_endpoint_m1235(self) -> None:
        url = f"http://127.0.0.1:{self.port}/api/predict"
        payload = json.dumps({"ticker": "MSFT", "num_samples": 1, "mc_dropout": False}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})

        with urllib.request.urlopen(req, timeout=30) as resp:
            self.assertEqual(resp.status, HTTPStatus.OK)
            data = json.loads(resp.read().decode("utf-8"))

        self.assertTrue(data["ok"])
        pred = data["prediction"]
        self.addCleanup(self.server.db.delete_prediction, pred["id"])
        self.assertEqual(pred["ticker"], "MSFT")
        self.assertEqual(pred["milestones"], [1, 2, 3, 5])

        summary = pred["summary"]
        self.assertIsNotNone(summary.get("cum3d_ret_50"))
        self.assertIsNotNone(summary.get("price_3d_50"))
        self.assertIsNone(summary.get("cum20d_ret_50"))

    def test_http_screen_endpoint_indexes(self) -> None:
        url = f"http://127.0.0.1:{self.port}/api/screen"
        payload = json.dumps({"universe": "indexes", "top_n": 2, "min_price": 0.0}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})

        with urllib.request.urlopen(req, timeout=30) as resp:
            self.assertEqual(resp.status, HTTPStatus.OK)
            data = json.loads(resp.read().decode("utf-8"))

        self.assertTrue(data["ok"])
        self.addCleanup(self.server.db.delete_screening_run, data["screening_run"]["id"])
        screen_res = data["screening_run"]["results"]
        self.assertEqual(screen_res["milestones"], [1, 2, 3, 5])

        indexes = screen_res.get("indexes", [])
        self.assertGreater(len(indexes), 0)
        first_idx = indexes[0]
        self.assertIsNotNone(first_idx.get("cum3d_ret_50"))
        self.assertIsNone(first_idx.get("cum20d_ret_50"))

    def test_http_overview_endpoint(self) -> None:
        url = f"http://127.0.0.1:{self.port}/api/overview"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, HTTPStatus.OK)
            data = json.loads(resp.read().decode("utf-8"))

        self.assertTrue(data["ok"])
        self.assertIn("counts", data)
        self.assertIn("active_run_id", data)
        self.assertIn("tracked_stocks", data)
        self.assertIn("prediction_history", data)


if __name__ == "__main__":
    unittest.main()
