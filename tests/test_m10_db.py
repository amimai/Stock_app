"""Unit tests for M10: save_model_evaluation position_mode auto-inference."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.db import StockAppDatabase


class TestSaveModelEvaluationPositionMode(unittest.TestCase):
    """Verifies position_mode auto-inference and explicit overrides in save_model_evaluation."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db = StockAppDatabase(Path(self.tmp_dir.name) / "test_m10.db")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _base_kwargs(self, config_id: str) -> dict:
        return {
            "config_id": config_id,
            "kind": "single",
            "window_start": "2026-01-01",
            "window_end": "2026-03-31",
            "trading_days": 63,
            "queries_per_date": 128,
            "top_k": 5,
            "is_strictly_oos": True,
            "metrics": {"sharpe": 1.25},
            "equity_curves": {"dates": ["2026-01-01"], "values": [1.0]},
        }

    def test_omitted_position_mode_long_and_short_infers_long_short(self) -> None:
        saved = self.db.save_model_evaluation(
            **self._base_kwargs("cfg_ls"),
            long_k=5,
            short_k=5,
        )
        self.assertEqual(saved["position_mode"], "long_short")
        fetched = self.db.get_model_evaluations("cfg_ls")
        self.assertEqual(len(fetched), 1)
        self.assertEqual(fetched[0]["position_mode"], "long_short")

    def test_omitted_position_mode_short_only_infers_short_only(self) -> None:
        saved = self.db.save_model_evaluation(
            **self._base_kwargs("cfg_so"),
            long_k=0,
            short_k=5,
        )
        self.assertEqual(saved["position_mode"], "short_only")
        fetched = self.db.get_model_evaluations("cfg_so")
        self.assertEqual(fetched[0]["position_mode"], "short_only")

    def test_omitted_position_mode_long_only_infers_long_only(self) -> None:
        saved = self.db.save_model_evaluation(
            **self._base_kwargs("cfg_lo"),
            long_k=5,
            short_k=0,
        )
        self.assertEqual(saved["position_mode"], "long_only")

        saved_default = self.db.save_model_evaluation(
            **self._base_kwargs("cfg_lo_default"),
        )
        self.assertEqual(saved_default["position_mode"], "long_only")

    def test_whitespace_or_empty_position_mode_falls_back_to_inference(self) -> None:
        saved_ws = self.db.save_model_evaluation(
            **self._base_kwargs("cfg_ws"),
            position_mode="   ",
            long_k=5,
            short_k=5,
        )
        self.assertEqual(saved_ws["position_mode"], "long_short")

        saved_empty = self.db.save_model_evaluation(
            **self._base_kwargs("cfg_empty"),
            position_mode="",
            long_k=0,
            short_k=3,
        )
        self.assertEqual(saved_empty["position_mode"], "short_only")

        saved_none = self.db.save_model_evaluation(
            **self._base_kwargs("cfg_none"),
            position_mode=None,
            long_k=4,
            short_k=2,
        )
        self.assertEqual(saved_none["position_mode"], "long_short")

    def test_explicit_position_mode_is_honored_and_stripped(self) -> None:
        saved = self.db.save_model_evaluation(
            **self._base_kwargs("cfg_explicit"),
            position_mode="  long_only  ",
            long_k=5,
            short_k=5,
        )
        self.assertEqual(saved["position_mode"], "long_only")
        fetched = self.db.get_model_evaluations("cfg_explicit")
        self.assertEqual(fetched[0]["position_mode"], "long_only")


if __name__ == "__main__":
    unittest.main()
