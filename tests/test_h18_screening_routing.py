"""Unit tests for H1, H18, and H19 in ScreeningService and MLStockBridge."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import MagicMock, PropertyMock, patch

import pandas as pd
import torch

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.bridge import MLStockBridge
from stock_app.screening import ScreeningService


def _make_single_pass_df(is_hourly: bool = False) -> pd.DataFrame:
    u = "h" if is_hourly else "d"
    return pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "name": "Apple Inc.",
                "sector": "Technology",
                "universe": "us_core",
                "is_index": False,
                "last_date": "2026-03-10 15:00:00" if is_hourly else "2026-03-10",
                "last_close": 200.0,
                f"ret_1{u}_10": -0.01,
                f"ret_1{u}_50": 0.02,
                f"ret_1{u}_90": 0.05,
                f"ret_2{u}_10": -0.02,
                f"ret_2{u}_50": 0.03,
                f"ret_2{u}_90": 0.08,
                f"ret_5{u}_10": -0.03,
                f"ret_5{u}_50": 0.05,
                f"ret_5{u}_90": 0.12,
                "volatility_spread": 0.06,
            }
        ]
    )


def _make_fake_screener(
    is_dual: bool = False,
    hp: dict | None = None,
    df_results: pd.DataFrame | None = None,
) -> MagicMock:
    screener = MagicMock()
    screener.is_dual = is_dual
    screener.hp = hp if hp is not None else {"milestones": [1, 2, 5], "model_type": "patchtst"}
    screener.quantiles = [0.1, 0.5, 0.9]
    screener.lookback = 60
    screener.model = MagicMock()
    screener.device = torch.device("cpu")
    screener.allow_partial_daily = False
    screener.resolve_tickers.return_value = ["AAPL"]
    screener.screen.return_value = (
        df_results if df_results is not None else _make_single_pass_df(is_hourly=False)
    )
    return screener


def _make_screening_service(screener: MagicMock | None = None) -> tuple[ScreeningService, MagicMock, MagicMock]:
    registry = MagicMock()
    market_data = MagicMock()
    inference_engine = MagicMock()
    inference_engine.inference_lock = threading.RLock()
    inference_engine.device = torch.device("cpu")
    if screener is not None:
        inference_engine.resolve_screener_and_run_id.return_value = (
            screener,
            Path("/tmp/fake.pt"),
            "run_single",
        )
    svc = ScreeningService(
        registry=registry,
        market_data=market_data,
        inference_engine=inference_engine,
    )
    return svc, inference_engine, market_data


def _make_lightweight_bridge() -> MLStockBridge:
    bridge = MLStockBridge.__new__(MLStockBridge)
    bridge._db = MagicMock()
    bridge._lock = threading.RLock()
    bridge._switch_lock = threading.RLock()
    bridge._active_run_id = "run_alpha"
    bridge._checkpoint_path = Path("/tmp/run_alpha.pt")
    bridge.registry = MagicMock()
    bridge.market_data = MagicMock()
    bridge.inference = MagicMock()
    bridge.screening = MagicMock()
    bridge._multi_screener = None
    return bridge


class TestH18ScreeningRouting(unittest.TestCase):
    """Verifies H18 routing, H1 target_horizon parsing, and H19 dual horizon_unit in ScreeningService."""

    def test_routes_to_multipass_when_target_horizon_set(self) -> None:
        svc, inf, _ = _make_screening_service()
        db = MagicMock()

        for raw_h, expected_int in [(5, 5), (0, 0), ("5d", 5), ("0d", 0), ("2h", 2)]:
            with self.subTest(raw_h=raw_h):
                inf.resolve_screener_and_run_id.reset_mock()
                with patch("stock_app.multi_pass_screener.MultiPassScreener") as mock_mps_cls:
                    mock_mps = mock_mps_cls.return_value
                    mock_mps.run_screen.return_value = {"ok": True, "target_horizon": expected_int}

                    res = svc.run_market_screening(
                        db=db,
                        universe="us_core",
                        num_passes=1,
                        ranking_mode="q50",
                        target_horizon=raw_h,
                    )
                    self.assertEqual(res["target_horizon"], expected_int)
                    mock_mps.run_screen.assert_called_once()
                    self.assertEqual(
                        mock_mps.run_screen.call_args.kwargs["target_horizon"],
                        expected_int,
                    )
                    inf.resolve_screener_and_run_id.assert_not_called()

    def test_invalid_target_horizon_raises_value_error(self) -> None:
        svc, inf, _ = _make_screening_service()
        db = MagicMock()
        for bad_val in (True, False, -1, "-1d", "invalid", "1w"):
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError):
                    svc.run_market_screening(db=db, target_horizon=bad_val)
                inf.resolve_screener_and_run_id.assert_not_called()

    def test_routes_to_multipass_when_active_run_id_is_ensemble(self) -> None:
        svc, inf, _ = _make_screening_service()
        db = MagicMock()
        db.get_model_config.return_value = None

        for model_run in (None, "", "active"):
            with self.subTest(model_run=model_run):
                inf.resolve_screener_and_run_id.reset_mock()
                with patch("stock_app.multi_pass_screener.MultiPassScreener") as mock_mps_cls:
                    mock_mps = mock_mps_cls.return_value
                    mock_mps.run_screen.return_value = {"ok": True, "routed": "multipass"}

                    res = svc.run_market_screening(
                        db=db,
                        model_run=model_run,
                        active_run_id="ens_20261222_alpha",
                    )
                    self.assertEqual(res["routed"], "multipass")
                    mock_mps.run_screen.assert_called_once()
                    inf.resolve_screener_and_run_id.assert_not_called()

    def test_routes_to_multipass_for_custom_named_db_ensemble(self) -> None:
        svc, inf, _ = _make_screening_service()
        db = MagicMock()
        db.get_model_config.return_value = {
            "config_id": "my_custom_blend",
            "kind": "ensemble",
            "members": [{"run_id": "m1", "weight": 1.0}],
        }

        with patch("stock_app.multi_pass_screener.MultiPassScreener") as mock_mps_cls:
            mock_mps = mock_mps_cls.return_value
            mock_mps.run_screen.return_value = {"ok": True, "custom": True}

            res = svc.run_market_screening(
                db=db,
                model_run=None,
                active_run_id="my_custom_blend",
            )
            self.assertTrue(res["custom"])
            mock_mps.run_screen.assert_called_once()
            inf.resolve_screener_and_run_id.assert_not_called()

    def test_single_model_override_does_not_falsely_route_when_active_is_ensemble(self) -> None:
        screener = _make_fake_screener()
        svc, inf, _ = _make_screening_service(screener=screener)
        db = MagicMock()
        db.get_model_config.return_value = None
        db.save_screening_run.return_value = {"ok": True, "path": "single_pass"}

        with patch("stock_app.multi_pass_screener.MultiPassScreener") as mock_mps_cls:
            res = svc.run_market_screening(
                db=db,
                model_run="default",
                active_run_id="ens_20261222_alpha",
                num_passes=1,
                ranking_mode="q50",
                target_horizon="auto",
            )
            self.assertEqual(res["path"], "single_pass")
            mock_mps_cls.assert_not_called()
            inf.resolve_screener_and_run_id.assert_called_once_with(
                "default", active_run_id="ens_20261222_alpha"
            )

    def test_single_pass_guard_rejects_ensemble_id_with_value_error(self) -> None:
        """Exercises the defense-in-depth ensemble guard right before resolve_screener_and_run_id."""
        svc, inf, _ = _make_screening_service()
        db = MagicMock()

        # Simulate _is_ensemble_run_id returning False during initial should_use_multipass
        # and True at the single-pass guard (e.g., if routing were bypassed or DB changed).
        with patch.object(
            ScreeningService,
            "_is_ensemble_run_id",
            side_effect=[False, True],
        ):
            with self.assertRaises(ValueError) as ctx:
                svc.run_market_screening(
                    db=db,
                    model_run=None,
                    active_run_id="ens_20261222_alpha",
                )
            self.assertIn("Single-pass screening cannot execute ensemble model", str(ctx.exception))
            inf.resolve_screener_and_run_id.assert_not_called()

    def test_bridge_fallback_forwards_target_horizon_ensemble_members_interval_and_job_ctx(self) -> None:
        bridge = _make_lightweight_bridge()
        bridge.screening.run_market_screening.return_value = {"ok": True, "fallback": True}
        members = [{"run_id": "m1", "weight": 0.5}, {"run_id": "m2", "weight": 0.5}]
        job_ctx = MagicMock()

        with patch.object(
            MLStockBridge, "multi_screener", new_callable=PropertyMock, return_value=None
        ):
            res = bridge.run_market_screening(
                universe="us_core",
                interval="auto",
                target_horizon="5d",
                ensemble_members=members,
                job_ctx=job_ctx,
            )

        self.assertTrue(res["fallback"])
        bridge.screening.run_market_screening.assert_called_once()
        kwargs = bridge.screening.run_market_screening.call_args.kwargs
        self.assertEqual(kwargs["target_horizon"], "5d")
        self.assertEqual(kwargs["ensemble_members"], members)
        self.assertEqual(kwargs["interval"], "auto")
        self.assertEqual(kwargs["active_run_id"], "run_alpha")
        self.assertIs(kwargs["job_ctx"], job_ctx)

    def test_screening_service_dual_single_pass_uses_daily_horizon_unit(self) -> None:
        """H19: dual_1d_1h single-pass keeps horizon_unit='d', resolution='dual_1d_1h', and anchor_timestamp."""
        dual_df = pd.DataFrame(
            [
                {
                    "ticker": "NVDA",
                    "name": "NVIDIA",
                    "sector": "Technology",
                    "universe": "us_core",
                    "is_index": False,
                    "last_date": "2026-03-10T14:30:00",
                    "last_close": 120.0,
                    "ret_0d_10": -0.005,
                    "ret_0d_50": 0.004,
                    "ret_0d_90": 0.012,
                    "ret_1d_10": -0.01,
                    "ret_1d_50": 0.02,
                    "ret_1d_90": 0.05,
                    "ret_2d_10": -0.02,
                    "ret_2d_50": 0.03,
                    "ret_2d_90": 0.08,
                    "ret_5d_10": -0.03,
                    "ret_5d_50": 0.06,
                    "ret_5d_90": 0.14,
                    "volatility_spread": 0.06,
                }
            ]
        )
        for req_interval in ("auto", "1h"):
            with self.subTest(req_interval=req_interval):
                screener = _make_fake_screener(
                    is_dual=True,
                    hp={"milestones": [0, 1, 2, 5], "model_type": "dual_market_query", "resolution": "dual_1d_1h"},
                    df_results=dual_df,
                )
                svc, _, _ = _make_screening_service(screener=screener)
                db = MagicMock()
                db.get_model_config.return_value = None
                db.save_screening_run.side_effect = lambda **kw: kw

                saved = svc.run_market_screening(
                    db=db,
                    universe="us_core",
                    interval=req_interval,
                )
                # screener.screen should receive "1h" for dual model under both "auto" and "1h"
                self.assertEqual(screener.screen.call_args.kwargs["interval"], "1h")
                self.assertEqual(saved["interval"], "1h")
                self.assertEqual(saved["resolution"], "dual_1d_1h")
                self.assertEqual(saved["horizon_unit"], "d")
                self.assertTrue(len(saved["hit_predictions"]) >= 1)
                hit = saved["hit_predictions"][0]
                self.assertEqual(hit["horizon_unit"], "d")
                self.assertEqual(hit["resolution"], "dual_1d_1h")
                self.assertIn("anchor_timestamp", hit)
                self.assertEqual(hit["cone"]["horizon_unit"], "d")
                self.assertIsNotNone(hit["summary"]["day1_ret_50"])
                self.assertIsNotNone(hit["summary"]["cum2d_ret_50"])
                self.assertIsNotNone(hit["summary"]["cum5d_ret_50"])

    def test_screening_service_pure_1h_single_pass_uses_hourly_horizon_unit(self) -> None:
        """H19: pure 1h single-pass resolves interval='auto' -> '1h' and horizon_unit='h'."""
        screener = _make_fake_screener(
            is_dual=False,
            hp={"milestones": [1, 2, 5], "model_type": "patchtst", "resolution": "1h"},
            df_results=_make_single_pass_df(is_hourly=True),
        )
        svc, _, _ = _make_screening_service(screener=screener)
        db = MagicMock()
        db.get_model_config.return_value = None
        db.save_screening_run.side_effect = lambda **kw: kw

        saved = svc.run_market_screening(
            db=db,
            universe="us_core",
            interval="auto",
        )
        self.assertEqual(screener.screen.call_args.kwargs["interval"], "1h")
        self.assertEqual(saved["interval"], "1h")
        self.assertEqual(saved["resolution"], "1h")
        self.assertEqual(saved["horizon_unit"], "h")
        hit = saved["hit_predictions"][0]
        self.assertEqual(hit["horizon_unit"], "h")
        self.assertEqual(hit["resolution"], "1h")
        self.assertEqual(hit["cone"]["horizon_unit"], "h")


if __name__ == "__main__":
    unittest.main()
