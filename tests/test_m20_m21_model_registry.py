"""Unit tests for M20 (empty/dot checkpoint_path & run_id) and M21 (NPZ dates handling)."""

from __future__ import annotations

import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from stock_app.model_registry import ModelRegistry


def _make_valid_checkpoint(run_id: str) -> dict:
    return {
        "run_id": run_id,
        "epoch": 5,
        "best_epoch": 5,
        "best_val_loss": 0.1,
        "val_metrics": {"val_loss": 0.1},
        "test_loss": 0.11,
        "test_metrics": {"loss": 0.11},
        "hyperparameters": {
            "d_model": 32,
            "num_layers": 2,
            "milestones": [1, 2, 5, 20],
            "num_features": 20,
        },
        "model_state_dict": {"weight": torch.zeros(2, 2)},
    }


def _write_npz(
    folder: Path,
    n_total: int,
    dates: list[str] | None = None,
    milestones: list[int] | None = None,
    quantiles: list[float] | None = None,
) -> Path:
    rng = np.random.default_rng(42)
    ms = milestones or [1, 2, 5, 20]
    qs = quantiles or [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    preds = np.sort(
        rng.normal(0.01, 0.02, size=(n_total, len(ms), len(qs))).astype(np.float32),
        axis=-1,
    )
    targets = rng.normal(0.005, 0.02, size=(n_total, len(ms))).astype(np.float32)
    payload: dict[str, np.ndarray] = {
        "preds": preds,
        "targets": targets,
        "milestones": np.asarray(ms, dtype=np.int64),
        "quantiles": np.asarray(qs, dtype=np.float32),
    }
    if dates is not None:
        payload["dates"] = np.asarray(dates, dtype=str)
    npz_path = folder / "test_predictions.npz"
    np.savez(npz_path, **payload)
    return npz_path


class TestM20EmptyAndDotCheckpointPath(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.ckpts_dir = self.root / "checkpoints"
        self.ckpts_dir.mkdir(parents=True, exist_ok=True)
        self.default_ckpt = self.ckpts_dir / "patchtst_best.pt"
        self.registry = ModelRegistry(
            checkpoints_dir=self.ckpts_dir,
            default_checkpoint=self.default_ckpt,
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_empty_whitespace_and_dot_checkpoint_paths_not_registered(self) -> None:
        runs_index = self.ckpts_dir / "runs_index.csv"
        with open(runs_index, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["run_id", "checkpoint_path"])
            writer.writeheader()
            writer.writerow({"run_id": "empty_ckpt_run", "checkpoint_path": ""})
            writer.writerow({"run_id": "ws_ckpt_run", "checkpoint_path": "   "})
            writer.writerow({"run_id": "dot_ckpt_run", "checkpoint_path": "."})

        orig_cwd = os.getcwd()
        try:
            os.chdir(self.ckpts_dir)
            models = self.registry.list_available_models()
        finally:
            os.chdir(orig_cwd)

        run_ids = {m["run_id"] for m in models}
        self.assertNotIn("empty_ckpt_run", run_ids)
        self.assertNotIn("ws_ckpt_run", run_ids)
        self.assertNotIn("dot_ckpt_run", run_ids)

    def test_dot_run_id_with_empty_checkpoint_path_rejected_even_when_root_ckpt_exists(self) -> None:
        torch.save(_make_valid_checkpoint("root_default"), self.default_ckpt)
        runs_index = self.ckpts_dir / "runs_index.csv"
        with open(runs_index, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["run_id", "checkpoint_path"])
            writer.writeheader()
            writer.writerow({"run_id": ".", "checkpoint_path": ""})

        models = self.registry.list_available_models()
        run_ids = {m["run_id"] for m in models}
        self.assertNotIn(".", run_ids)


class TestM21NpzExplicitDatesSynthesis(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.ckpts_dir = self.root / "checkpoints"
        self.ckpts_dir.mkdir(parents=True, exist_ok=True)
        self.default_ckpt = self.ckpts_dir / "patchtst_best.pt"
        self.registry = ModelRegistry(
            checkpoints_dir=self.ckpts_dir,
            default_checkpoint=self.default_ckpt,
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_explicit_dates_ragged_non_divisible_synthesizes_eval_without_reshape_crash(self) -> None:
        folder = self.ckpts_dir / "ragged_run"
        folder.mkdir(parents=True, exist_ok=True)
        date_counts = [
            ("2026-01-05", 7),
            ("2026-01-06", 9),
            ("2026-01-07", 11),
            ("2026-01-08", 8),
            ("2026-01-09", 10),
            ("2026-01-12", 6),
        ]
        dates = [d for d, c in date_counts for _ in range(c)]
        self.assertEqual(len(dates), 51)
        _write_npz(folder, n_total=51, dates=dates)

        with mock.patch.object(
            self.registry, "_get_spy_series", return_value=([], np.array([], dtype=np.float64))
        ):
            info = self.registry.inspect_test_predictions_npz(folder, hp={})

        self.assertIsNotNone(info)
        assert info is not None
        self.assertEqual(info["num_dates"], 6)
        self.assertIsNone(info["_computed_bt_metrics"])
        synth = info["_synthesized_eval"]
        self.assertIsNotNone(synth)
        assert synth is not None
        self.assertEqual(synth["trading_days"], 6)
        self.assertEqual(synth["window_start"], "2026-01-05")
        self.assertEqual(synth["window_end"], "2026-01-12")
        self.assertTrue(len(synth["equity_curves"]["portfolio_nav"]) > 0)

    def test_explicit_dates_uniform_non_standard_q_per_date_invokes_backtest_metrics(self) -> None:
        folder = self.ckpts_dir / "uniform_nonstd_run"
        folder.mkdir(parents=True, exist_ok=True)
        unique_dates = [
            "2026-01-05",
            "2026-01-06",
            "2026-01-07",
            "2026-01-08",
            "2026-01-09",
        ]
        dates = [d for d in unique_dates for _ in range(10)]
        self.assertEqual(len(dates), 50)
        _write_npz(folder, n_total=50, dates=dates)

        fake_bt = {"backtest_actual_return_h1": 0.0123}
        with (
            mock.patch.object(
                self.registry, "_get_spy_series", return_value=([], np.array([], dtype=np.float64))
            ),
            mock.patch("stock_app.model_registry.compute_backtest_metrics", return_value=fake_bt) as bt_mock,
        ):
            info = self.registry.inspect_test_predictions_npz(folder, hp={})

        self.assertIsNotNone(info)
        assert info is not None
        self.assertEqual(info["num_dates"], 5)
        self.assertEqual(info["queries_per_date"], 10)
        self.assertIsNotNone(info["_synthesized_eval"])
        bt_mock.assert_called_once()
        self.assertEqual(info["_computed_bt_metrics"], fake_bt)

    def test_explicit_dates_fewer_than_5_dates_skips_synthesis(self) -> None:
        folder = self.ckpts_dir / "short_dates_run"
        folder.mkdir(parents=True, exist_ok=True)
        unique_dates = ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"]
        dates = [d for d in unique_dates for _ in range(10)]
        _write_npz(folder, n_total=40, dates=dates)

        with mock.patch.object(
            self.registry, "_get_spy_series", return_value=([], np.array([], dtype=np.float64))
        ):
            info = self.registry.inspect_test_predictions_npz(folder, hp={})

        self.assertIsNotNone(info)
        assert info is not None
        self.assertEqual(info["num_dates"], 4)
        self.assertIsNone(info["_synthesized_eval"])

    def test_no_dates_fallback_divisible_and_non_divisible(self) -> None:
        div_folder = self.ckpts_dir / "no_dates_div"
        div_folder.mkdir(parents=True, exist_ok=True)
        _write_npz(div_folder, n_total=5 * 128, dates=None)

        nondiv_folder = self.ckpts_dir / "no_dates_nondiv"
        nondiv_folder.mkdir(parents=True, exist_ok=True)
        _write_npz(nondiv_folder, n_total=51, dates=None)

        with mock.patch.object(
            self.registry, "_get_spy_series", return_value=([], np.array([], dtype=np.float64))
        ):
            div_info = self.registry.inspect_test_predictions_npz(div_folder, hp={})
            nondiv_info = self.registry.inspect_test_predictions_npz(nondiv_folder, hp={})

        self.assertIsNotNone(div_info)
        assert div_info is not None
        self.assertEqual(div_info["num_dates"], 5)
        self.assertEqual(div_info["queries_per_date"], 128)
        self.assertIsNotNone(div_info["_synthesized_eval"])

        self.assertIsNotNone(nondiv_info)
        assert nondiv_info is not None
        self.assertIsNone(nondiv_info["num_dates"])
        self.assertIsNone(nondiv_info["queries_per_date"])
        self.assertIsNone(nondiv_info["_synthesized_eval"])


if __name__ == "__main__":
    unittest.main()
