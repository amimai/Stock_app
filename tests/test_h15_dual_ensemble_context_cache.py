"""Unit tests for H15 (per-spec dual context cache in InferenceEngine._run_ensemble_prediction)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import torch

from stock_app.inference import InferenceEngine


def _make_daily_df(periods: int = 40) -> pd.DataFrame:
    idx = pd.date_range(start="2025-05-01", periods=periods, freq="D")
    closes = np.linspace(100.0, 140.0, periods)
    return pd.DataFrame({"Close": closes}, index=idx)


def _make_hourly_df(periods: int = 24 * 40) -> pd.DataFrame:
    idx = pd.date_range(start="2025-05-01 09:00", periods=periods, freq="h", tz="UTC")
    closes = np.linspace(100.0, 140.0, periods)
    return pd.DataFrame({"Close": closes}, index=idx)


def _make_dual_screener(
    lookback_daily: int = 60,
    lookback_hourly: int = 64,
    daily_cols: list[str] | None = None,
    hourly_cols: list[str] | None = None,
    market_context_size: int = 32,
    milestones: list[int] | None = None,
    ticker_vocab: dict[str, int] | None = None,
    model: object | None = None,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        is_dual=True,
        model=model or MagicMock(),
        hp={
            "market_context_size": market_context_size,
            "use_metadata": False,
            "milestones": milestones or [0, 1, 2],
            "ticker_vocab": ticker_vocab,
        },
        lookback_daily=lookback_daily,
        lookback_hourly=lookback_hourly,
        daily_feature_cols=daily_cols or ["f1", "f2"],
        hourly_feature_cols=hourly_cols or ["h1", "h2"],
        milestones=milestones or [0, 1, 2],
        quantiles=[0.1, 0.5, 0.9],
        device=torch.device("cpu"),
    )


class _DummyDualModel(torch.nn.Module):
    """Minimal torch.nn.Module verifying exact input tensor shapes from _execute_dual_forward."""

    def __init__(self, expected_d_shape, expected_h_shape, num_milestones=3, num_quantiles=3):
        super().__init__()
        self.expected_d_shape = expected_d_shape
        self.expected_h_shape = expected_h_shape
        self.num_milestones = num_milestones
        self.num_quantiles = num_quantiles
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))

    def encode_market(self, x_market_daily, x_market_hourly, session_market, key_padding_mask=None, meta_market=None):
        assert tuple(x_market_daily.shape[-2:]) == self.expected_d_shape, (
            f"Expected daily {self.expected_d_shape}, got {tuple(x_market_daily.shape[-2:])}"
        )
        assert tuple(x_market_hourly.shape[-2:]) == self.expected_h_shape, (
            f"Expected hourly {self.expected_h_shape}, got {tuple(x_market_hourly.shape[-2:])}"
        )
        return torch.zeros((1, 4))

    def forward_with_market_state(
        self,
        x_queries_daily,
        x_queries_hourly,
        h_market,
        session_queries,
        rem_session_frac,
        key_padding_mask=None,
        meta_queries=None,
    ):
        assert tuple(x_queries_daily.shape[-2:]) == self.expected_d_shape
        assert tuple(x_queries_hourly.shape[-2:]) == self.expected_h_shape
        return torch.full((1, 1, self.num_milestones, self.num_quantiles), 0.02, dtype=torch.float32)


def _make_engine_and_db():
    df_1d = _make_daily_df()
    df_1h = _make_hourly_df()
    loader = MagicMock()
    loader.load.side_effect = lambda ticker, interval="1d", auto_fetch=True: (
        df_1d.copy() if interval == "1d" else df_1h.copy()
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


def _make_window(lookback_d: int, n_d_cols: int, lookback_h: int, n_h_cols: int) -> dict:
    bar_ts = int(datetime(2025, 6, 1, 16, 0, tzinfo=timezone.utc).timestamp())
    return {
        "x_daily": torch.zeros((lookback_d, n_d_cols), dtype=torch.float32),
        "x_hourly": torch.zeros((lookback_h, n_h_cols), dtype=torch.float32),
        "session": (0.5, 0.5),
        "rem_session_frac": 0.4,
        "bar_end_utc": bar_ts,
        "last_close": 139.0,
        "session_ymd": "20250601",
    }


class TestH15DualEnsembleContextCache(unittest.TestCase):
    def test_identical_spec_dual_members_share_cache(self) -> None:
        engine, db = _make_engine_and_db()
        scr_a = _make_dual_screener(lookback_daily=60, lookback_hourly=64)
        scr_b = _make_dual_screener(lookback_daily=60, lookback_hourly=64)
        map_scr = {"dual_a": scr_a, "dual_b": scr_b}
        engine.resolve_screener_and_run_id = MagicMock(
            side_effect=lambda m_id, active_run_id="default": (map_scr[m_id], Path(f"/tmp/{m_id}.pt"), m_id)
        )

        win = _make_window(60, 2, 64, 2)
        engine._prepare_dual_context = MagicMock(return_value=(win, [], "America/New_York"))
        engine._execute_dual_forward = MagicMock(
            return_value=(np.full((3, 3), 0.01), np.zeros((3, 3)))
        )

        with patch("stock_app.inference.enrich_prediction_with_realized", side_effect=lambda s, d: s):
            engine._run_ensemble_prediction(
                db=db,
                sym="AAPL",
                ensemble_members=[
                    {"run_id": "dual_a", "weight": 0.5},
                    {"run_id": "dual_b", "weight": 0.5},
                ],
                ens_config_id="ens_same_spec",
            )

        self.assertEqual(engine._prepare_dual_context.call_count, 1)
        self.assertEqual(engine._execute_dual_forward.call_count, 2)

    def test_different_lookbacks_build_distinct_contexts_and_pad_without_runtime_error(self) -> None:
        engine, db = _make_engine_and_db()
        model_a = _DummyDualModel(expected_d_shape=(60, 2), expected_h_shape=(64, 2))
        model_b = _DummyDualModel(expected_d_shape=(30, 2), expected_h_shape=(32, 2))
        scr_a = _make_dual_screener(lookback_daily=60, lookback_hourly=64, market_context_size=8, model=model_a)
        scr_b = _make_dual_screener(lookback_daily=30, lookback_hourly=32, market_context_size=8, model=model_b)
        map_scr = {"dual_a": scr_a, "dual_b": scr_b}
        engine.resolve_screener_and_run_id = MagicMock(
            side_effect=lambda m_id, active_run_id="default": (map_scr[m_id], Path(f"/tmp/{m_id}.pt"), m_id)
        )

        def _fake_prepare(sym, eval_1d, eval_1h, scr, as_of_date=None):
            w = _make_window(
                scr.lookback_daily,
                len(scr.daily_feature_cols),
                scr.lookback_hourly,
                len(scr.hourly_feature_cols),
            )
            # Only 1 context peer -> pad_count = 6 > 0 exercises torch.stack padding path
            return w, [("SPY", w)], "America/New_York"

        engine._prepare_dual_context = MagicMock(side_effect=_fake_prepare)

        with (
            patch("stock_app.inference.StockMetadataRegistry", MagicMock()),
            patch("stock_app.inference.enrich_prediction_with_realized", side_effect=lambda s, d: s),
        ):
            saved = engine._run_ensemble_prediction(
                db=db,
                sym="AAPL",
                ensemble_members=[
                    {"run_id": "dual_a", "weight": 0.5},
                    {"run_id": "dual_b", "weight": 0.5},
                ],
                ens_config_id="ens_diff_lookback",
            )

        self.assertEqual(engine._prepare_dual_context.call_count, 2)
        self.assertEqual(saved["resolution"], "dual_1d_1h")

    def test_reordered_or_different_feature_columns_build_distinct_contexts(self) -> None:
        engine, db = _make_engine_and_db()
        scr_a = _make_dual_screener(daily_cols=["f1", "f2"], hourly_cols=["h1", "h2"])
        scr_b = _make_dual_screener(daily_cols=["f2", "f1"], hourly_cols=["h1", "h2"])
        scr_c = _make_dual_screener(daily_cols=["f1", "f2", "f3"], hourly_cols=["h1", "h2"])

        self.assertNotEqual(
            engine._dual_context_cache_key(scr_a),
            engine._dual_context_cache_key(scr_b),
        )
        self.assertNotEqual(
            engine._dual_context_cache_key(scr_a),
            engine._dual_context_cache_key(scr_c),
        )

        map_scr = {"dual_a": scr_a, "dual_b": scr_b}
        engine.resolve_screener_and_run_id = MagicMock(
            side_effect=lambda m_id, active_run_id="default": (map_scr[m_id], Path(f"/tmp/{m_id}.pt"), m_id)
        )
        engine._prepare_dual_context = MagicMock(
            side_effect=lambda sym, d, h, scr, as_of_date=None: (
                _make_window(scr.lookback_daily, len(scr.daily_feature_cols), scr.lookback_hourly, len(scr.hourly_feature_cols)),
                [],
                "America/New_York",
            )
        )
        engine._execute_dual_forward = MagicMock(
            return_value=(np.full((3, 3), 0.01), np.zeros((3, 3)))
        )

        with patch("stock_app.inference.enrich_prediction_with_realized", side_effect=lambda s, d: s):
            engine._run_ensemble_prediction(
                db=db,
                sym="AAPL",
                ensemble_members=[
                    {"run_id": "dual_a", "weight": 0.5},
                    {"run_id": "dual_b", "weight": 0.5},
                ],
                ens_config_id="ens_reordered_cols",
            )

        self.assertEqual(engine._prepare_dual_context.call_count, 2)

    def test_market_context_size_cand_limit_cache_sharing_and_splitting(self) -> None:
        engine, db = _make_engine_and_db()
        # 16 and 32 both have cand_limit = max(mkt_ctx_size * 2, 64) == 64 -> share cache
        # 64 has cand_limit == 128 -> separate cache entry
        scr_16 = _make_dual_screener(market_context_size=16)
        scr_32 = _make_dual_screener(market_context_size=32)
        scr_64 = _make_dual_screener(market_context_size=64)

        self.assertEqual(
            engine._dual_context_cache_key(scr_16),
            engine._dual_context_cache_key(scr_32),
        )
        self.assertNotEqual(
            engine._dual_context_cache_key(scr_32),
            engine._dual_context_cache_key(scr_64),
        )

        map_scr = {"m16": scr_16, "m32": scr_32, "m64": scr_64}
        engine.resolve_screener_and_run_id = MagicMock(
            side_effect=lambda m_id, active_run_id="default": (map_scr[m_id], Path(f"/tmp/{m_id}.pt"), m_id)
        )
        engine._prepare_dual_context = MagicMock(
            return_value=(_make_window(60, 2, 64, 2), [], "America/New_York")
        )
        engine._execute_dual_forward = MagicMock(
            return_value=(np.full((3, 3), 0.01), np.zeros((3, 3)))
        )

        with patch("stock_app.inference.enrich_prediction_with_realized", side_effect=lambda s, d: s):
            engine._run_ensemble_prediction(
                db=db,
                sym="AAPL",
                ensemble_members=[
                    {"run_id": "m16", "weight": 0.3},
                    {"run_id": "m32", "weight": 0.3},
                    {"run_id": "m64", "weight": 0.4},
                ],
                ens_config_id="ens_ctx_sizes",
            )

        self.assertEqual(engine._prepare_dual_context.call_count, 2)
        self.assertEqual(engine._execute_dual_forward.call_count, 3)


if __name__ == "__main__":
    unittest.main()
