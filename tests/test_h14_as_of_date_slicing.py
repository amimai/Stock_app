"""Unit tests for H14 (as_of_date slicing in dual & ensemble inference) and H4 (get_screener_for_path containment)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import torch

from stock_app.inference import InferenceEngine, _slice_df_as_of
from stock_app.model_registry import ModelRegistry


def _make_daily_df(start: str = "2025-05-01", periods: int = 35, tz: str | None = None) -> pd.DataFrame:
    idx = pd.date_range(start=start, periods=periods, freq="D", tz=tz)
    closes = np.linspace(100.0, 100.0 + periods - 1, periods)
    return pd.DataFrame(
        {
            "Open": closes - 0.5,
            "High": closes + 1.0,
            "Low": closes - 1.0,
            "Close": closes,
            "Volume": np.full(periods, 1_000_000.0),
        },
        index=idx,
    )


def _make_hourly_df(start: str = "2025-05-01 09:30", periods: int = 24 * 35, tz: str | None = "UTC") -> pd.DataFrame:
    idx = pd.date_range(start=start, periods=periods, freq="h", tz=tz)
    closes = np.linspace(100.0, 200.0, periods)
    return pd.DataFrame(
        {
            "Open": closes - 0.2,
            "High": closes + 0.5,
            "Low": closes - 0.5,
            "Close": closes,
            "Volume": np.full(periods, 100_000.0),
        },
        index=idx,
    )


def _make_fake_db() -> MagicMock:
    db = MagicMock()
    db.get_model_config.return_value = None

    def _save_prediction(**kwargs):
        return dict(kwargs)

    db.save_prediction.side_effect = _save_prediction
    return db


def _make_fake_engine(df_1d: pd.DataFrame, df_1h: pd.DataFrame, registry=None) -> InferenceEngine:
    loader = MagicMock()

    def _load(ticker: str, interval: str = "1d", auto_fetch: bool = True):
        return df_1d.copy() if interval == "1d" else df_1h.copy()

    loader.load.side_effect = _load
    loader.list_stored_tickers.return_value = ["AAPL", "SPY"]

    market_data = MagicMock()
    market_data.loader = loader
    market_data.get_ticker_info.return_value = {
        "name": "Apple Inc.",
        "sector": "Technology",
        "universe": "sp500",
        "is_index": False,
    }
    return InferenceEngine(
        registry=registry or MagicMock(),
        market_data=market_data,
        device_pref="cpu",
    )


class TestSliceDfAsOf(unittest.TestCase):
    def test_naive_daily_date_only_inclusive(self) -> None:
        df = _make_daily_df("2025-05-10", periods=10, tz=None)
        sliced = _slice_df_as_of(df, "2025-05-15")
        self.assertEqual(sliced.index.max(), pd.Timestamp("2025-05-15"))
        self.assertEqual(len(sliced), 6)

    def test_tz_aware_utc_and_ny_hourly_date_only_retains_intraday_bars(self) -> None:
        for tz in ("UTC", "America/New_York"):
            df = _make_hourly_df("2025-05-14 00:00", periods=72, tz=tz)
            sliced = _slice_df_as_of(df, "2025-05-15")
            self.assertFalse(sliced.empty)
            self.assertEqual(sliced.index.max().strftime("%Y-%m-%d"), "2025-05-15")
            self.assertEqual(sliced.index.max().hour, 23)
            self.assertTrue((sliced.index.strftime("%Y-%m-%d") <= "2025-05-15").all())

    def test_tz_aware_hourly_explicit_iso_timestamp(self) -> None:
        df = _make_hourly_df("2025-05-15 12:00", periods=6, tz="UTC")
        sliced = _slice_df_as_of(df, "2025-05-15T14:30:00Z")
        self.assertEqual(len(sliced), 3)  # 12:00, 13:00, 14:00
        self.assertEqual(sliced.index.max(), pd.Timestamp("2025-05-15 14:00:00+00:00"))

    def test_tz_naive_hourly_with_tz_aware_iso_timestamp(self) -> None:
        df = _make_hourly_df("2025-05-15 12:00", periods=6, tz=None)
        sliced = _slice_df_as_of(df, "2025-05-15T14:30:00Z")
        self.assertEqual(len(sliced), 3)
        self.assertEqual(sliced.index.max(), pd.Timestamp("2025-05-15 14:00:00"))

    def test_non_monotonic_index_and_invalid_date(self) -> None:
        df = _make_daily_df("2025-05-13", periods=5, tz=None).iloc[[4, 0, 3, 1, 2]]
        sliced = _slice_df_as_of(df, "2025-05-15")
        self.assertEqual(len(sliced), 3)
        self.assertTrue((sliced.index <= pd.Timestamp("2025-05-15")).all())
        with self.assertRaises(ValueError):
            _slice_df_as_of(df, "not-a-valid-date")


class TestH14DualAndEnsembleAsOfDate(unittest.TestCase):
    def test_dual_single_model_slices_target_peers_and_preserves_realized_df(self) -> None:
        df_1d = _make_daily_df("2025-05-01", periods=35, tz=None)
        df_1h = _make_hourly_df("2025-05-01 09:00", periods=24 * 35, tz="UTC")
        engine = _make_fake_engine(df_1d, df_1h)
        db = _make_fake_db()

        dual_scr = types.SimpleNamespace(
            is_dual=True,
            model=MagicMock(),
            hp={"market_context_size": 8, "use_metadata": False},
            lookback_daily=5,
            lookback_hourly=10,
            daily_feature_cols=["Close"],
            hourly_feature_cols=["Close"],
            milestones=[0, 1, 2],
            quantiles=[0.1, 0.5, 0.9],
            device=torch.device("cpu"),
        )
        engine.resolve_screener_and_run_id = MagicMock(
            return_value=(dual_scr, Path("/tmp/dual.pt"), "dual_run")
        )

        captured_ctx_args = {}
        bar_ts_may15 = int(datetime(2025, 5, 15, 19, 0, tzinfo=timezone.utc).timestamp())
        close_may15 = float(df_1d.loc[pd.Timestamp("2025-05-15"), "Close"])

        def _fake_prepare(sym, eval_1d, eval_1h, screener, as_of_date=None):
            captured_ctx_args["eval_1d_max"] = eval_1d.index.max()
            captured_ctx_args["eval_1h_max"] = eval_1h.index.max()
            captured_ctx_args["as_of_date"] = as_of_date
            return (
                {
                    "rem_session_frac": 0.4,
                    "bar_end_utc": bar_ts_may15,
                    "last_close": close_may15,
                    "session_ymd": "20250515",
                },
                [],
                "America/New_York",
            )

        engine._prepare_dual_context = MagicMock(side_effect=_fake_prepare)
        engine._execute_dual_forward = MagicMock(
            return_value=(
                np.array([[0.0, 0.01, 0.02], [0.0, 0.02, 0.04], [0.0, 0.03, 0.06]]),
                np.zeros((3, 3)),
            )
        )

        with patch("stock_app.inference.enrich_prediction_with_realized", side_effect=lambda s, d: (s, d)) as mock_enrich:
            saved, realized_df = engine.run_stock_prediction(
                db=db, ticker="AAPL", as_of_date="2025-05-15", model_run="dual_run"
            )

        self.assertEqual(captured_ctx_args["as_of_date"], "2025-05-15")
        self.assertEqual(captured_ctx_args["eval_1d_max"], pd.Timestamp("2025-05-15"))
        self.assertEqual(captured_ctx_args["eval_1h_max"].strftime("%Y-%m-%d"), "2025-05-15")
        self.assertEqual(saved["anchor_date"], "2025-05-15")
        self.assertAlmostEqual(saved["anchor_close"], close_may15)
        self.assertEqual(realized_df.index.max(), df_1d.index.max())
        self.assertTrue(mock_enrich.called)

    def test_prepare_dual_context_slices_peer_dataframes_to_as_of_date(self) -> None:
        df_1d = _make_daily_df("2025-05-01", periods=35, tz=None)
        df_1h = _make_hourly_df("2025-05-01 09:00", periods=24 * 35, tz="UTC")
        engine = _make_fake_engine(df_1d, df_1h)

        dual_scr = types.SimpleNamespace(
            is_dual=True,
            hp={"market_context_size": 4},
            lookback_daily=5,
            lookback_hourly=10,
            daily_feature_cols=["Close"],
            hourly_feature_cols=["Close"],
            milestones=[0, 1, 2],
        )

        captured_raw_1d = {}
        captured_raw_1h = {}

        class _FakeFE:
            def __init__(self, **kwargs):
                pass

            def transform_universe(self, raw_dict, **kwargs):
                captured_raw_1d.update({k: v.index.max() for k, v in raw_dict.items()})
                return raw_dict

        class _FakeHourlyFE:
            def __init__(self, **kwargs):
                pass

            def transform_universe(self, raw_dict, **kwargs):
                captured_raw_1h.update({k: v.index.max() for k, v in raw_dict.items()})
                return raw_dict

            def _get_ticker_schedule(self, sym):
                return {"exchange_tz": "America/New_York"}

        with (
            patch("stock_app.inference.FeatureExtractor", _FakeFE),
            patch("stock_app.inference.HourlyFeatureExtractor", _FakeHourlyFE),
            patch("stock_app.inference.StockMetadataRegistry", MagicMock()),
            patch("stock_app.inference.extract_latest_dual_window", return_value={"bar_end_utc": 0}),
        ):
            engine._prepare_dual_context("AAPL", df_1d, df_1h, dual_scr, as_of_date="2025-05-15")

        self.assertIn("SPY", captured_raw_1d)
        self.assertIn("SPY", captured_raw_1h)
        self.assertLessEqual(captured_raw_1d["AAPL"], pd.Timestamp("2025-05-15"))
        self.assertLessEqual(captured_raw_1d["SPY"], pd.Timestamp("2025-05-15"))
        self.assertEqual(captured_raw_1h["SPY"].strftime("%Y-%m-%d"), "2025-05-15")

    def test_daily_only_ensemble_slices_eval_df_and_anchor_and_preserves_realized(self) -> None:
        df_1d = _make_daily_df("2025-05-01", periods=35, tz=None)
        engine = _make_fake_engine(df_1d, pd.DataFrame())
        db = _make_fake_db()

        scr = types.SimpleNamespace(
            is_dual=False,
            model=MagicMock(),
            hp={"milestones": [1, 2]},
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
        )
        engine.resolve_screener_and_run_id = MagicMock(
            return_value=(scr, Path("/tmp/daily.pt"), "daily_1")
        )

        seen_eval_max = []

        def _fake_daily_forward(screener, sym, eval_df, **kwargs):
            seen_eval_max.append(eval_df.index.max())
            return (
                np.array([[-0.01, 0.02, 0.05], [-0.02, 0.04, 0.08]]),
                np.zeros((2, 3)),
                "2025-05-15",
                114.0,
                None,
            )

        engine._execute_daily_forward = MagicMock(side_effect=_fake_daily_forward)

        with patch("stock_app.inference.enrich_prediction_with_realized", side_effect=lambda s, d: (s, d)):
            saved, realized_df = engine._run_ensemble_prediction(
                db=db,
                sym="AAPL",
                ensemble_members=[{"run_id": "daily_1", "weight": 1.0}],
                ens_config_id="ens_daily",
                as_of_date="2025-05-15",
            )

        self.assertEqual(seen_eval_max, [pd.Timestamp("2025-05-15")])
        self.assertEqual(saved["anchor_date"], "2025-05-15")
        self.assertAlmostEqual(
            saved["anchor_close"], float(df_1d.loc[pd.Timestamp("2025-05-15"), "Close"])
        )
        self.assertEqual(realized_df.index.max(), df_1d.index.max())

    def test_mixed_ensemble_as_of_date_slices_both_and_passes_completed_as_of(self) -> None:
        df_1d = _make_daily_df("2025-05-01", periods=35, tz=None)
        df_1h = _make_hourly_df("2025-05-01 09:00", periods=24 * 35, tz="UTC")
        engine = _make_fake_engine(df_1d, df_1h)
        db = _make_fake_db()

        dual_scr = types.SimpleNamespace(
            is_dual=True,
            model=MagicMock(),
            hp={"market_context_size": 8, "use_metadata": False, "milestones": [0, 1, 2]},
            lookback_daily=5,
            lookback_hourly=10,
            daily_feature_cols=["Close"],
            hourly_feature_cols=["Close"],
            milestones=[0, 1, 2],
            quantiles=[0.1, 0.5, 0.9],
            device=torch.device("cpu"),
        )
        daily_scr = types.SimpleNamespace(
            is_dual=False,
            model=MagicMock(),
            hp={"milestones": [1, 2]},
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
        )

        def _resolve(m_id, active_run_id="default"):
            if m_id == "dual_1":
                return dual_scr, Path("/tmp/dual.pt"), "dual_1"
            return daily_scr, Path("/tmp/daily.pt"), "daily_1"

        engine.resolve_screener_and_run_id = MagicMock(side_effect=_resolve)

        bar_ts_may15 = int(datetime(2025, 5, 15, 15, 0, tzinfo=timezone.utc).timestamp())
        seen_dual_as_of = []

        def _fake_prepare(sym, eval_1d, eval_1h, scr, as_of_date=None):
            seen_dual_as_of.append((eval_1d.index.max(), eval_1h.index.max(), as_of_date))
            return (
                {
                    "rem_session_frac": 0.5,
                    "bar_end_utc": bar_ts_may15,
                    "last_close": 114.5,
                    "session_ymd": "20250515",
                },
                [],
                "America/New_York",
            )

        seen_daily_calls = []

        def _fake_daily_forward(scr, sym, eval_df, **kwargs):
            seen_daily_calls.append((eval_df.index.max(), kwargs.get("as_of_date")))
            return (
                np.array([[-0.01, 0.02, 0.05], [-0.02, 0.04, 0.08]]),
                np.zeros((2, 3)),
                "2025-05-14",
                113.0,
                None,
            )

        engine._prepare_dual_context = MagicMock(side_effect=_fake_prepare)
        engine._execute_dual_forward = MagicMock(
            return_value=(
                np.array([[0.0, 0.01, 0.02], [0.0, 0.02, 0.04], [0.0, 0.03, 0.06]]),
                np.zeros((3, 3)),
            )
        )
        engine._execute_daily_forward = MagicMock(side_effect=_fake_daily_forward)

        with patch("stock_app.inference.enrich_prediction_with_realized", side_effect=lambda s, d: (s, d)):
            saved, realized_df = engine._run_ensemble_prediction(
                db=db,
                sym="AAPL",
                ensemble_members=[
                    {"run_id": "dual_1", "weight": 0.5},
                    {"run_id": "daily_1", "weight": 0.5},
                ],
                ens_config_id="ens_mixed",
                as_of_date="2025-05-15",
            )

        self.assertEqual(len(seen_dual_as_of), 1)
        self.assertEqual(seen_dual_as_of[0][0], pd.Timestamp("2025-05-15"))
        self.assertEqual(seen_dual_as_of[0][1].strftime("%Y-%m-%d"), "2025-05-15")
        self.assertEqual(seen_dual_as_of[0][2], "2025-05-15")
        # Completed daily bars must stop strictly before session_ymd 2025-05-15
        self.assertEqual(seen_daily_calls, [(pd.Timestamp("2025-05-14"), "2025-05-14")])
        self.assertEqual(saved["anchor_date"], "2025-05-15")
        self.assertAlmostEqual(saved["anchor_close"], 114.5)
        self.assertEqual(realized_df.index.max(), df_1d.index.max())

    def test_mixed_ensemble_historical_as_of_date_with_empty_sliced_1h_skips_dual(self) -> None:
        df_1d = _make_daily_df("2023-01-01", periods=40, tz=None)
        # 1h data only starts in 2025 -> df_1h_full is non-empty, but sliced eval_1h is empty!
        df_1h = _make_hourly_df("2025-05-01 09:00", periods=48, tz="UTC")
        engine = _make_fake_engine(df_1d, df_1h)
        db = _make_fake_db()

        dual_scr = types.SimpleNamespace(
            is_dual=True,
            model=MagicMock(),
            hp={"milestones": [0, 1, 2]},
            milestones=[0, 1, 2],
            quantiles=[0.1, 0.5, 0.9],
        )
        daily_scr = types.SimpleNamespace(
            is_dual=False,
            model=MagicMock(),
            hp={"milestones": [1, 2]},
            milestones=[1, 2],
            quantiles=[0.1, 0.5, 0.9],
        )
        engine.resolve_screener_and_run_id = MagicMock(
            side_effect=lambda m_id, active_run_id="default": (
                (dual_scr, Path("/tmp/dual.pt"), "dual_1")
                if m_id == "dual_1"
                else (daily_scr, Path("/tmp/daily.pt"), "daily_1")
            )
        )
        engine._prepare_dual_context = MagicMock()
        engine._execute_dual_forward = MagicMock()
        engine._execute_daily_forward = MagicMock(
            return_value=(
                np.array([[-0.01, 0.02, 0.05], [-0.02, 0.03, 0.07]]),
                np.zeros((2, 3)),
                "2023-01-20",
                119.0,
                None,
            )
        )

        with patch("stock_app.inference.enrich_prediction_with_realized", side_effect=lambda s, d: s):
            saved = engine._run_ensemble_prediction(
                db=db,
                sym="AAPL",
                ensemble_members=[
                    {"run_id": "dual_1", "weight": 0.5},
                    {"run_id": "daily_1", "weight": 0.5},
                ],
                ens_config_id="ens_hist",
                as_of_date="2023-01-20",
            )

        engine._prepare_dual_context.assert_not_called()
        engine._execute_dual_forward.assert_not_called()
        self.assertEqual(engine._execute_daily_forward.call_count, 1)
        self.assertEqual(saved["anchor_date"], "2023-01-20")
        self.assertEqual(saved["resolution"], "1d")
        self.assertEqual(saved["summary"]["skipped_members"], ["dual_1"])


class TestH4GetScreenerContainment(unittest.TestCase):
    def test_get_screener_for_path_rejects_outside_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ckpts_dir = root / "checkpoints"
            ckpts_dir.mkdir()
            outside = root / "outside"
            outside.mkdir()
            evil_pt = outside / "evil.pt"
            evil_pt.write_bytes(b"fake")

            registry = ModelRegistry(
                checkpoints_dir=ckpts_dir,
                default_checkpoint=ckpts_dir / "default.pt",
            )
            engine = _make_fake_engine(_make_daily_df(), pd.DataFrame(), registry=registry)
            with self.assertRaises(ValueError) as ctx:
                engine.get_screener_for_path(evil_pt)
            self.assertIn("outside checkpoints directory", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
