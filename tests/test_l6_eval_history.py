"""Unit tests for L6: get_model_evaluations_history(limit=...) forwarding and clamping."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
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


def _write_npz(folder: Path) -> Path:
    rng = np.random.default_rng(7)
    ms = [1, 2, 5, 20]
    qs = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    unique_dates = [
        "2026-01-05",
        "2026-01-06",
        "2026-01-07",
        "2026-01-08",
        "2026-01-09",
    ]
    dates = [d for d in unique_dates for _ in range(10)]
    n_total = len(dates)
    preds = np.sort(
        rng.normal(0.01, 0.02, size=(n_total, len(ms), len(qs))).astype(np.float32),
        axis=-1,
    )
    targets = rng.normal(0.005, 0.02, size=(n_total, len(ms))).astype(np.float32)
    npz_path = folder / "test_predictions.npz"
    np.savez(
        npz_path,
        preds=preds,
        targets=targets,
        milestones=np.asarray(ms, dtype=np.int64),
        quantiles=np.asarray(qs, dtype=np.float32),
        dates=np.asarray(dates, dtype=str),
    )
    return npz_path


class _FakeDB:
    def __init__(
        self,
        configs: Optional[Dict[str, Dict[str, Any]]] = None,
        evals: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    ) -> None:
        self._configs = configs or {}
        self._evals = evals or {}
        self.calls: List[tuple[str, int]] = []

    def get_model_config(self, config_id: str) -> Optional[Dict[str, Any]]:
        return self._configs.get(config_id)

    def get_model_evaluations(self, config_id: str, limit: int = 25) -> List[Dict[str, Any]]:
        self.calls.append((config_id, limit))
        rows = self._evals.get(config_id, [])
        if limit < 0:
            # Mirror SQLite LIMIT -1 returning all rows if unclamped
            return list(rows)
        return list(rows[:limit])


class TestL6EvaluationsHistoryLimit(unittest.TestCase):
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

        self.single_id = "single_run_l6"
        self.single_folder = self.ckpts_dir / self.single_id
        self.single_folder.mkdir(parents=True, exist_ok=True)
        torch.save(
            _make_valid_checkpoint(self.single_id),
            self.single_folder / "patchtst_best.pt",
        )

        self.ens_id = "ens_l6"
        self.ens_cfg = {
            "id": self.ens_id,
            "name": "Ensemble L6",
            "members": [{"run_id": self.single_id, "weight": 1.0}],
            "resolution": "1d",
        }

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_single_model_limit_above_25_not_silently_capped(self) -> None:
        rows = [{"id": i, "metrics": {"ic": 0.05}} for i in range(30)]
        db = _FakeDB(evals={self.single_id: rows})

        res = self.registry.get_model_evaluations_history(self.single_id, db=db, limit=30)

        self.assertTrue(res["ok"])
        self.assertEqual(res["kind"], "single")
        self.assertEqual(res["count"], 30)
        self.assertEqual(len(res["evaluations"]), 30)
        self.assertEqual(db.calls, [(self.single_id, 30)])

    def test_ensemble_model_limit_above_20_not_silently_capped(self) -> None:
        rows = [{"id": i, "metrics": {"ic": 0.06}} for i in range(25)]
        db = _FakeDB(configs={self.ens_id: self.ens_cfg}, evals={self.ens_id: rows})

        res = self.registry.get_model_evaluations_history(self.ens_id, db=db, limit=25)

        self.assertTrue(res["ok"])
        self.assertEqual(res["kind"], "ensemble")
        self.assertEqual(res["count"], 25)
        self.assertEqual(len(res["evaluations"]), 25)
        self.assertEqual(db.calls, [(self.ens_id, 25)])

    def test_limit_zero_returns_empty_for_single_even_with_synthesized_npz(self) -> None:
        _write_npz(self.single_folder)
        rows = [{"id": i, "metrics": {"ic": 0.05}} for i in range(5)]
        db = _FakeDB(evals={self.single_id: rows})

        with mock.patch.object(
            self.registry, "_get_spy_series", return_value=([], np.array([], dtype=np.float64))
        ):
            res = self.registry.get_model_evaluations_history(self.single_id, db=db, limit=0)

        self.assertTrue(res["ok"])
        self.assertEqual(res["run_id"], self.single_id)
        self.assertEqual(res["kind"], "single")
        self.assertEqual(res["count"], 0)
        self.assertEqual(res["evaluations"], [])
        self.assertEqual(db.calls, [(self.single_id, 0)])

    def test_limit_zero_returns_empty_for_ensemble(self) -> None:
        rows = [{"id": i, "metrics": {"ic": 0.06}} for i in range(5)]
        db = _FakeDB(configs={self.ens_id: self.ens_cfg}, evals={self.ens_id: rows})

        res = self.registry.get_model_evaluations_history(self.ens_id, db=db, limit=0)

        self.assertTrue(res["ok"])
        self.assertEqual(res["run_id"], self.ens_id)
        self.assertEqual(res["kind"], "ensemble")
        self.assertEqual(res["count"], 0)
        self.assertEqual(res["evaluations"], [])
        self.assertEqual(db.calls, [(self.ens_id, 0)])

    def test_negative_limit_clamped_to_zero_for_single_and_ensemble(self) -> None:
        single_rows = [{"id": i, "metrics": {"ic": 0.05}} for i in range(10)]
        ens_rows = [{"id": i, "metrics": {"ic": 0.06}} for i in range(10)]
        db = _FakeDB(
            configs={self.ens_id: self.ens_cfg},
            evals={self.single_id: single_rows, self.ens_id: ens_rows},
        )

        res_single = self.registry.get_model_evaluations_history(self.single_id, db=db, limit=-5)
        res_ens = self.registry.get_model_evaluations_history(self.ens_id, db=db, limit=-5)

        self.assertTrue(res_single["ok"])
        self.assertEqual(res_single["count"], 0)
        self.assertEqual(res_single["evaluations"], [])

        self.assertTrue(res_ens["ok"])
        self.assertEqual(res_ens["count"], 0)
        self.assertEqual(res_ens["evaluations"], [])

        self.assertEqual(db.calls, [(self.single_id, 0), (self.ens_id, 0)])

    def test_default_get_model_detail_preserves_db_limits(self) -> None:
        single_rows = [{"id": i} for i in range(30)]
        ens_rows = [{"id": i} for i in range(30)]
        db = _FakeDB(
            configs={self.ens_id: self.ens_cfg},
            evals={self.single_id: single_rows, self.ens_id: ens_rows},
        )

        d_single = self.registry.get_model_detail(self.single_id, db=db)
        d_ens = self.registry.get_model_detail(self.ens_id, db=db)

        self.assertTrue(d_single["ok"])
        self.assertTrue(d_ens["ok"])
        self.assertEqual(len(d_single["evaluations_history"]), 25)
        self.assertEqual(len(d_ens["evaluations_history"]), 20)
        self.assertEqual(db.calls, [(self.single_id, 25), (self.ens_id, 20)])


if __name__ == "__main__":
    unittest.main()
