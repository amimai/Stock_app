"""Unit tests for M18: InferenceEngine.run_stock_prediction handling of hp['milestones']."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List
import unittest
from unittest import mock

import numpy as np
import pandas as pd

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.inference import InferenceEngine


class _StubLoader:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def load(self, ticker: str, interval: str = "1d", auto_fetch: bool = True) -> pd.DataFrame:
        return self._df


class _StubMarketData:
    def __init__(self, df: pd.DataFrame) -> None:
        self.loader = _StubLoader(df)

    def get_ticker_info(self, sym: str) -> Dict[str, Any]:
        return {
            "name": f"{sym} Corp",
            "sector": "Technology",
            "universe": "sp500",
            "is_index": False,
        }


class _StubDB:
    def __init__(self) -> None:
        self.saved_kwargs: Dict[str, Any] = {}

    def get_model_config(self, config_id: str) -> Any:
        return None

    def save_prediction(self, **kwargs: Any) -> Dict[str, Any]:
        self.saved_kwargs = kwargs
        return dict(kwargs)


def _make_price_df() -> pd.DataFrame:
    idx = pd.date_range("2026-08-01", periods=5, freq="D")
    return pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "High": [101.0, 102.0, 103.0, 104.0, 105.0],
            "Low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "Close": [100.0, 101.0, 102.0, 103.0, 104.0],
            "Volume": [1000, 1000, 1000, 1000, 1000],
        },
        index=idx,
    )


class TestM18MilestonesNone(unittest.TestCase):
    """Verifies run_stock_prediction safely handles hp['milestones'] being None, omitted, empty, or explicit."""

    def _run_case(
        self,
        hp: Dict[str, Any],
        raw_pred_returns: np.ndarray,
    ) -> Dict[str, Any]:
        df = _make_price_df()
        market_data = _StubMarketData(df)
        db = _StubDB()
        eng = InferenceEngine(registry=None, market_data=market_data, device_pref="cpu")

        screener = type(
            "StubScreener",
            (),
            {
                "is_dual": False,
                "hp": hp,
                "lookback": 60,
                "quantiles": [0.1, 0.5, 0.9],
                "model": object(),
            },
        )()

        sample_std = np.zeros_like(raw_pred_returns)
        captured_cone_args: Dict[str, Any] = {}

        from stock_app.cones import build_cone_and_summary as real_build_cone

        def _spy_build_cone(**kwargs: Any) -> Any:
            captured_cone_args["milestones"] = kwargs["milestones"]
            captured_cone_args["pred_cum_returns"] = kwargs["pred_cum_returns"].copy()
            return real_build_cone(**kwargs)

        with (
            mock.patch.object(
                eng,
                "resolve_screener_and_run_id",
                return_value=(screener, Path("/tmp/fake.pt"), "run_test"),
            ),
            mock.patch.object(
                eng,
                "_execute_daily_forward",
                return_value=(
                    raw_pred_returns.copy(),
                    sample_std,
                    "2026-08-05",
                    104.0,
                    "2026-08-05T00:00:00Z",
                ),
            ),
            mock.patch("stock_app.inference.build_cone_and_summary", side_effect=_spy_build_cone),
        ):
            result = eng.run_stock_prediction(db=db, ticker="AAPL", model_run="run_test")

        return {
            "result": result,
            "saved": db.saved_kwargs,
            "cone_args": captured_cone_args,
        }

    def test_milestones_explicit_none_resolves_to_legacy_2day(self) -> None:
        raw_returns = np.array(
            [
                [0.01, 0.02, 0.03],
                [0.04, 0.05, 0.06],
            ],
            dtype=np.float64,
        )
        out = self._run_case(hp={"milestones": None}, raw_pred_returns=raw_returns)

        self.assertEqual(out["saved"]["milestones"], [1, 2])
        self.assertEqual(out["cone_args"]["milestones"], [1, 2])
        # Legacy 2-day cumulative summing: row 1 becomes row 0 + row 1
        expected = np.array(
            [
                [0.01, 0.02, 0.03],
                [0.05, 0.07, 0.09],
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(out["cone_args"]["pred_cum_returns"], expected)

    def test_milestones_omitted_resolves_to_legacy_2day(self) -> None:
        raw_returns = np.array(
            [
                [0.01, 0.02, 0.03],
                [0.04, 0.05, 0.06],
            ],
            dtype=np.float64,
        )
        out = self._run_case(hp={}, raw_pred_returns=raw_returns)

        self.assertEqual(out["saved"]["milestones"], [1, 2])
        self.assertEqual(out["cone_args"]["milestones"], [1, 2])
        expected = np.array(
            [
                [0.01, 0.02, 0.03],
                [0.05, 0.07, 0.09],
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(out["cone_args"]["pred_cum_returns"], expected)

    def test_milestones_explicit_list_no_legacy_summing(self) -> None:
        raw_returns = np.array(
            [
                [0.01, 0.02, 0.03],
                [0.04, 0.05, 0.06],
                [0.07, 0.08, 0.09],
            ],
            dtype=np.float64,
        )
        out = self._run_case(hp={"milestones": [1, 5, 10]}, raw_pred_returns=raw_returns)

        self.assertEqual(out["saved"]["milestones"], [1, 5, 10])
        self.assertEqual(out["cone_args"]["milestones"], [1, 5, 10])
        np.testing.assert_allclose(out["cone_args"]["pred_cum_returns"], raw_returns)

    def test_milestones_empty_list_falls_back_without_legacy_summing(self) -> None:
        raw_returns = np.array(
            [
                [0.01, 0.02, 0.03],
                [0.04, 0.05, 0.06],
            ],
            dtype=np.float64,
        )
        out = self._run_case(hp={"milestones": []}, raw_pred_returns=raw_returns)

        self.assertEqual(out["saved"]["milestones"], [1, 2])
        self.assertEqual(out["cone_args"]["milestones"], [1, 2])
        # Empty list is not None, so is_legacy_2day is False (no cumulative summing)
        np.testing.assert_allclose(out["cone_args"]["pred_cum_returns"], raw_returns)


if __name__ == "__main__":
    unittest.main()
