"""Unit tests for H16 (dual member skip on empty 1h, no fallthrough) and H17 (heterogeneous quantile ensemble inference)."""

from __future__ import annotations

from pathlib import Path
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from stock_app.inference import InferenceEngine


def _make_daily_df(periods: int = 30) -> pd.DataFrame:
    idx = pd.date_range(start="2025-05-01", periods=periods, freq="D")
    closes = np.linspace(100.0, 129.0, periods)
    return pd.DataFrame({"Close": closes}, index=idx)


def _make_engine_and_db(df_1h: pd.DataFrame | None = None):
    df_1d = _make_daily_df()
    df_1h_use = df_1h if df_1h is not None else pd.DataFrame()
    loader = MagicMock()
    loader.load.side_effect = lambda ticker, interval="1d", auto_fetch=True: (
        df_1d.copy() if interval == "1d" else df_1h_use.copy()
    )
    market_data = MagicMock()
    market_data.loader = loader
    market_data.get_ticker_info.return_value = {
        "name": "Apple Inc.",
        "sector": "Technology",
        "universe": "sp500",
        "is_index": False,
    }
    engine = InferenceEngine(
        registry=MagicMock(),
        market_data=market_data,
        device_pref="cpu",
    )
    db = MagicMock()
    db.save_prediction.side_effect = lambda **kwargs: dict(kwargs)
    return engine, db


class TestH16DualEmptyHourly(unittest.TestCase):
    def test_mixed_ensemble_skips_dual_renormalizes_daily_weights_and_never_falls_through(self) -> None:
        engine, db = _make_engine_and_db(df_1h=pd.DataFrame())

        dual_scr = types.SimpleNamespace(
            is_dual=True,
            model=MagicMock(),
            hp={"milestones": [0, 1, 2]},
            milestones=[0, 1, 2],
            quantiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95],
        )
        daily_a = types.SimpleNamespace(
            is_dual=False,
            model=MagicMock(),
            hp={"milestones": [1, 2]},
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
        )
        daily_b = types.SimpleNamespace(
            is_dual=False,
            model=MagicMock(),
            hp={"milestones": [1, 2]},
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
        )
        scr_map = {"dual_1": dual_scr, "daily_a": daily_a, "daily_b": daily_b}
        engine.resolve_screener_and_run_id = MagicMock(
            side_effect=lambda m_id, active_run_id="default": (scr_map[m_id], Path(f"/tmp/{m_id}.pt"), m_id)
        )
        engine._execute_dual_forward = MagicMock()

        called_screeners = []

        def _fake_daily_forward(scr, sym, eval_df, **kwargs):
            called_screeners.append(scr)
            if scr is daily_a:
                preds = np.array([[0.00, 0.04, 0.08], [0.00, 0.08, 0.16]])
            else:
                preds = np.array([[0.00, 0.08, 0.16], [0.00, 0.12, 0.24]])
            return preds, np.zeros_like(preds), "2025-05-30", 129.0, None

        engine._execute_daily_forward = MagicMock(side_effect=_fake_daily_forward)

        with patch("stock_app.inference.enrich_prediction_with_realized", side_effect=lambda s, d: s):
            saved = engine._run_ensemble_prediction(
                db=db,
                sym="AAPL",
                ensemble_members=[
                    {"run_id": "dual_1", "weight": 0.2},
                    {"run_id": "daily_a", "weight": 0.2},
                    {"run_id": "daily_b", "weight": 0.6},
                ],
                ens_config_id="ens_mixed_empty_1h",
            )

        engine._execute_dual_forward.assert_not_called()
        self.assertEqual(called_screeners, [daily_a, daily_b])
        self.assertNotIn(0, saved["milestones"])
        self.assertEqual(saved["milestones"], [1, 2])
        self.assertEqual(saved["quantiles"], [0.1, 0.5, 0.9])
        self.assertEqual(saved["resolution"], "1d")
        self.assertIsNone(saved["anchor_timestamp"])
        self.assertEqual(saved["summary"]["skipped_members"], ["dual_1"])
        self.assertEqual(saved["cone"]["skipped_members"], ["dual_1"])

        # Renormalized weights: 0.2/(0.2+0.6)=0.25 and 0.6/0.8=0.75
        # Expected 1d q50 return: 0.25 * 0.04 + 0.75 * 0.08 = 0.07
        h1_ret_50 = saved["summary"]["horizons"]["1d"]["ret_50"]
        self.assertAlmostEqual(h1_ret_50, 0.07, places=5)

    def test_all_dual_ensemble_with_empty_1h_raises_value_error(self) -> None:
        engine, db = _make_engine_and_db(df_1h=pd.DataFrame())
        dual_scr = types.SimpleNamespace(
            is_dual=True,
            model=MagicMock(),
            hp={"milestones": [0, 1, 2]},
            milestones=[0, 1, 2],
            quantiles=[0.1, 0.5, 0.9],
        )
        engine.resolve_screener_and_run_id = MagicMock(
            return_value=(dual_scr, Path("/tmp/dual.pt"), "dual_1")
        )
        engine._execute_daily_forward = MagicMock()

        with self.assertRaises(ValueError) as ctx:
            engine._run_ensemble_prediction(
                db=db,
                sym="AAPL",
                ensemble_members=[{"run_id": "dual_1", "weight": 1.0}],
                ens_config_id="ens_all_dual",
            )
        self.assertIn("AAPL", str(ctx.exception))
        self.assertIn("hourly", str(ctx.exception).lower())
        engine._execute_daily_forward.assert_not_called()

    def test_execute_daily_forward_guard_rejects_dual_screener(self) -> None:
        engine, _ = _make_engine_and_db()
        dual_scr = types.SimpleNamespace(is_dual=True, model=MagicMock())
        with self.assertRaises(ValueError) as ctx:
            engine._execute_daily_forward(dual_scr, "AAPL", _make_daily_df())
        self.assertIn("dual-resolution", str(ctx.exception))


class TestH17HeterogeneousQuantileEnsembleInference(unittest.TestCase):
    def test_heterogeneous_3q_and_7q_ensemble_q50_sign_agreement_order_invariant(self) -> None:
        q3 = [0.1, 0.5, 0.9]
        q7 = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]

        # Member 3q: q50 = +0.02
        p3 = np.array(
            [
                [-0.02, 0.02, 0.06],
                [-0.03, 0.04, 0.10],
            ],
            dtype=np.float64,
        )
        # Member 7q: q10 = -0.05 (negative!), q50 = +0.03 (positive!)
        # Old bug read index 1 (q10 = -0.05) when 3q was first, giving sign_agreement=0.5,
        # and raised IndexError when 7q was first (index 3 out of bounds for 3q).
        p7 = np.array(
            [
                [-0.08, -0.05, -0.01, 0.03, 0.06, 0.09, 0.12],
                [-0.10, -0.06, -0.02, 0.05, 0.09, 0.13, 0.17],
            ],
            dtype=np.float64,
        )

        results = []
        for order in (["m3", "m7"], ["m7", "m3"]):
            engine, db = _make_engine_and_db()
            scr3 = types.SimpleNamespace(
                is_dual=False,
                model=MagicMock(),
                hp={"milestones": [1, 2]},
                milestones=[1, 2],
                quantiles=q3,
            )
            scr7 = types.SimpleNamespace(
                is_dual=False,
                model=MagicMock(),
                hp={"milestones": [1, 2]},
                milestones=[1, 2],
                quantiles=q7,
            )
            scr_map = {"m3": scr3, "m7": scr7}
            engine.resolve_screener_and_run_id = MagicMock(
                side_effect=lambda m_id, active_run_id="default": (scr_map[m_id], Path(f"/tmp/{m_id}.pt"), m_id)
            )
            engine._execute_daily_forward = MagicMock(
                side_effect=lambda scr, sym, eval_df, **kwargs: (
                    (p3.copy() if scr is scr3 else p7.copy()),
                    np.zeros((2, len(scr.quantiles))),
                    "2025-05-30",
                    129.0,
                    None,
                )
            )

            with patch("stock_app.inference.enrich_prediction_with_realized", side_effect=lambda s, d: s):
                saved = engine._run_ensemble_prediction(
                    db=db,
                    sym="AAPL",
                    ensemble_members=[{"run_id": rid, "weight": 0.5} for rid in order],
                    ens_config_id=f"ens_{'_'.join(order)}",
                )
            results.append(saved)

        for saved in results:
            self.assertEqual(saved["quantiles"], q7)
            self.assertEqual(saved["summary"]["ensemble_sign_agreement"], 1.0)
            self.assertAlmostEqual(saved["summary"]["ensemble_median_std"], 0.005, places=6)

        self.assertAlmostEqual(
            results[0]["summary"]["horizons"]["1d"]["ret_50"],
            results[1]["summary"]["horizons"]["1d"]["ret_50"],
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
