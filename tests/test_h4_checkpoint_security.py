"""Unit and security regression tests for ModelRegistry (H4 + H11)."""

from __future__ import annotations

import csv
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import torch

from stock_app.config import ML_STOCK_CHECKPOINTS_DIR
from stock_app.model_registry import ModelRegistry, _atomic_copy_file


def _touch_marker(marker_path: str) -> str:
    Path(marker_path).write_text("pwned", encoding="utf-8")
    return "executed"


class _EvilPicklePayload:
    """Pickle gadget that creates a marker file if unsafe unpickling occurs."""

    def __init__(self, marker_path: str) -> None:
        self.marker_path = marker_path

    def __reduce__(self):
        return (_touch_marker, (self.marker_path,))


def _make_valid_checkpoint(run_id: str, epoch: int = 7, val_loss: float = 0.123) -> dict:
    return {
        "run_id": run_id,
        "epoch": epoch,
        "best_epoch": epoch,
        "best_val_loss": val_loss,
        "best_checkpoint_metric": 0.456,
        "val_metrics": {"val_loss": val_loss, "ic_median": 0.12},
        "test_loss": val_loss + 0.01,
        "test_metrics": {"loss": val_loss + 0.01, "ic_median": 0.11},
        "hyperparameters": {
            "d_model": 64,
            "num_layers": 4,
            "milestones": [1, 2, 5, 20],
            "num_features": 20,
            "ticker_vocab": {"AAPL": 0, "MSFT": 1},
        },
        "model_state_dict": {
            "weight": torch.randn(4, 4),
            "bias": torch.zeros(4),
        },
    }


class TestH4CheckpointSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.ckpts_dir = self.root / "checkpoints"
        self.ckpts_dir.mkdir(parents=True, exist_ok=True)
        self.outside_dir = self.root / "outside"
        self.outside_dir.mkdir(parents=True, exist_ok=True)
        self.default_ckpt = self.ckpts_dir / "patchtst_best.pt"
        self.registry = ModelRegistry(
            checkpoints_dir=self.ckpts_dir,
            default_checkpoint=self.default_ckpt,
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_malicious_pickle_gadget_rejected_by_weights_only(self) -> None:
        marker = self.root / "pwned_marker.txt"
        evil_dir = self.ckpts_dir / "evil_run"
        evil_dir.mkdir(parents=True, exist_ok=True)
        evil_pt = evil_dir / "patchtst_best.pt"
        torch.save({"gadget": _EvilPicklePayload(str(marker))}, evil_pt)

        meta = self.registry.get_cached_ckpt_meta(evil_pt)
        self.assertEqual(meta, {})
        self.assertFalse(marker.exists(), "Unsafe pickle __reduce__ payload must not execute")

        models = self.registry.list_available_models()
        self.assertFalse(marker.exists(), "list_available_models must not execute pickle payload")
        self.assertTrue(any(m["run_id"] == "evil_run" for m in models))

    def test_non_dict_checkpoint_payload_ignored(self) -> None:
        bad_dir = self.ckpts_dir / "tensor_only_run"
        bad_dir.mkdir(parents=True, exist_ok=True)
        bad_pt = bad_dir / "patchtst_best.pt"
        torch.save(torch.zeros(2, 2), bad_pt)

        meta = self.registry.get_cached_ckpt_meta(bad_pt)
        self.assertEqual(meta, {})

    def test_uncontained_runs_index_entries_skipped_without_loading(self) -> None:
        outside_pt = self.outside_dir / "evil.pt"
        torch.save(_make_valid_checkpoint("outside_run"), outside_pt)

        valid_dir = self.ckpts_dir / "valid_indexed_run"
        valid_dir.mkdir(parents=True, exist_ok=True)
        valid_pt = valid_dir / "patchtst_best.pt"
        torch.save(_make_valid_checkpoint("valid_indexed_run"), valid_pt)

        # Put a second contained run in a nested subfolder only discoverable via runs_index.csv
        nested_dir = self.ckpts_dir / "nested_parent" / "valid_csv_only"
        nested_dir.mkdir(parents=True, exist_ok=True)
        nested_pt = nested_dir / "patchtst_best.pt"
        torch.save(_make_valid_checkpoint("valid_csv_only"), nested_pt)

        runs_index = self.ckpts_dir / "runs_index.csv"
        with open(runs_index, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["run_id", "checkpoint_path"])
            writer.writeheader()
            writer.writerow({"run_id": "abs_outside", "checkpoint_path": str(outside_pt)})
            writer.writerow({"run_id": "rel_outside", "checkpoint_path": str(self.ckpts_dir / ".." / "outside" / "evil.pt")})
            writer.writerow({"run_id": "../outside", "checkpoint_path": ""})
            writer.writerow({"run_id": "valid_csv_only", "checkpoint_path": str(nested_pt)})

        orig_load = torch.load
        loaded_paths: list[Path] = []

        def spy_load(path, *args, **kwargs):
            loaded_paths.append(Path(path).resolve())
            return orig_load(path, *args, **kwargs)

        with mock.patch("stock_app.model_registry.torch.load", side_effect=spy_load):
            models = self.registry.list_available_models()

        run_ids = {m["run_id"] for m in models}
        self.assertIn("valid_indexed_run", run_ids)
        self.assertIn("valid_csv_only", run_ids)
        self.assertNotIn("abs_outside", run_ids)
        self.assertNotIn("rel_outside", run_ids)
        self.assertNotIn("../outside", run_ids)
        self.assertNotIn(outside_pt.resolve(), loaded_paths)

    def test_symlink_escapes_blocked_across_registry_methods(self) -> None:
        outside_pt = self.outside_dir / "patchtst_best.pt"
        torch.save(_make_valid_checkpoint("outside_sym"), outside_pt)

        # 1. Symlink file inside contained run directory
        sym_run_dir = self.ckpts_dir / "sym_run"
        sym_run_dir.mkdir(parents=True, exist_ok=True)
        sym_pt = sym_run_dir / "patchtst_best.pt"
        os.symlink(outside_pt, sym_pt)

        # 2. Symlink directory matching timestamp-renamed pattern
        sym_dir = self.ckpts_dir / "2026-11-10_00-00-00_sym_renamed"
        os.symlink(self.outside_dir, sym_dir, target_is_directory=True)

        models = self.registry.list_available_models()
        run_ids = {m["run_id"] for m in models}
        self.assertNotIn("sym_run", run_ids)
        self.assertNotIn("2026-11-10_00-00-00_sym_renamed", run_ids)

        with self.assertRaises(FileNotFoundError):
            self.registry.resolve_run_folder("2026-11-10_00-00-00_sym")

        with self.assertRaises(ValueError):
            self.registry.resolve_checkpoint_path("sym_run")

        self.assertEqual(self.registry.get_cached_ckpt_meta(sym_pt), {})

    def test_legitimate_checkpoint_metadata_loads_cleanly(self) -> None:
        valid_dir = self.ckpts_dir / "valid_run"
        valid_dir.mkdir(parents=True, exist_ok=True)
        valid_pt = valid_dir / "patchtst_best.pt"
        torch.save(_make_valid_checkpoint("valid_run", epoch=12, val_loss=0.088), valid_pt)

        meta = self.registry.get_cached_ckpt_meta(valid_pt)
        self.assertEqual(meta["run_id"], "valid_run")
        self.assertEqual(meta["epoch"], 12)
        self.assertAlmostEqual(meta["best_val_loss"], 0.088)
        self.assertEqual(meta["hyperparameters"]["ticker_vocab_size"], 2)
        self.assertNotIn("ticker_vocab", meta["hyperparameters"])

        models = self.registry.list_available_models()
        match = [m for m in models if m["run_id"] == "valid_run"]
        self.assertEqual(len(match), 1)
        self.assertEqual(match[0]["best_epoch"], 12)

    def test_real_disk_checkpoint_loads_with_weights_only(self) -> None:
        if not ML_STOCK_CHECKPOINTS_DIR.exists():
            self.skipTest("ML_STOCK_CHECKPOINTS_DIR not present")
        real_pts = sorted(ML_STOCK_CHECKPOINTS_DIR.glob("*/patchtst_best.pt"))
        if not real_pts:
            self.skipTest("No real checkpoints found in ML_STOCK_CHECKPOINTS_DIR")
        real_reg = ModelRegistry(checkpoints_dir=ML_STOCK_CHECKPOINTS_DIR)
        meta = real_reg.get_cached_ckpt_meta(real_pts[0])
        self.assertIsInstance(meta, dict)
        self.assertTrue(meta, f"Expected non-empty metadata for real checkpoint {real_pts[0]}")

    def test_default_checkpoint_override_outside_checkpoints_dir_allowed(self) -> None:
        custom_default_dir = self.root / "custom_default"
        custom_default_dir.mkdir(parents=True, exist_ok=True)
        custom_default_pt = custom_default_dir / "patchtst_best.pt"
        torch.save(_make_valid_checkpoint("custom_default_run", epoch=9), custom_default_pt)

        unrelated_pt = self.outside_dir / "bad.pt"
        torch.save(_make_valid_checkpoint("unrelated_run", epoch=3), unrelated_pt)

        custom_reg = ModelRegistry(
            checkpoints_dir=self.ckpts_dir,
            default_checkpoint=custom_default_pt,
        )
        meta = custom_reg.get_cached_ckpt_meta(custom_reg.default_checkpoint)
        self.assertEqual(meta["run_id"], "custom_default_run")
        self.assertEqual(meta["epoch"], 9)

        # Unrelated external path must still be refused
        self.assertEqual(custom_reg.get_cached_ckpt_meta(unrelated_pt), {})


class TestH11AtomicCheckpointPromotion(unittest.TestCase):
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

    def test_self_promotion_and_same_inode_no_op(self) -> None:
        torch.save(_make_valid_checkpoint("root_orig", epoch=5), self.default_ckpt)
        orig_bytes = self.default_ckpt.read_bytes()
        backup_pt = self.default_ckpt.with_suffix(".pt.bak")

        # Direct self-promotion
        self.registry.promote_checkpoint_to_root(self.default_ckpt)
        self.assertFalse(backup_pt.exists())
        self.assertEqual(self.default_ckpt.read_bytes(), orig_bytes)

        # Symlink pointing to default_checkpoint
        sym_link = self.ckpts_dir / "sym_to_root.pt"
        os.symlink(self.default_ckpt, sym_link)
        self.registry.promote_checkpoint_to_root(sym_link)
        self.assertFalse(backup_pt.exists())
        self.assertEqual(self.default_ckpt.read_bytes(), orig_bytes)

        # Hardlink pointing to default_checkpoint
        hard_link = self.ckpts_dir / "hard_to_root.pt"
        os.link(self.default_ckpt, hard_link)
        self.registry.promote_checkpoint_to_root(hard_link)
        self.assertFalse(backup_pt.exists())
        self.assertEqual(self.default_ckpt.read_bytes(), orig_bytes)

        # Root-level checkpoint where src_hist == dst_hist
        root_hist = self.ckpts_dir / "history.csv"
        root_hist.write_text("epoch,val_loss\n1,0.5\n", encoding="utf-8")
        alt_root_pt = self.ckpts_dir / "alt_root.pt"
        torch.save(_make_valid_checkpoint("alt_root", epoch=8), alt_root_pt)

        self.registry.promote_checkpoint_to_root(alt_root_pt)
        self.assertEqual(
            torch.load(self.default_ckpt, map_location="cpu", weights_only=True)["run_id"],
            "alt_root",
        )
        self.assertEqual(root_hist.read_text(encoding="utf-8"), "epoch,val_loss\n1,0.5\n")
        self.assertFalse((self.ckpts_dir / "history.csv.bak").exists())

    def test_promote_rejects_outside_and_missing_paths(self) -> None:
        outside_pt = self.root / "outside.pt"
        torch.save(_make_valid_checkpoint("outside"), outside_pt)
        with self.assertRaises(ValueError):
            self.registry.promote_checkpoint_to_root(outside_pt)

        with self.assertRaises(FileNotFoundError):
            self.registry.promote_checkpoint_to_root(self.ckpts_dir / "missing.pt")

    def test_atomic_promotion_updates_files_backups_cache_and_cleans_tmp(self) -> None:
        torch.save(_make_valid_checkpoint("old_root", epoch=2), self.default_ckpt)
        root_hist = self.ckpts_dir / "history.csv"
        root_hist.write_text("epoch,val_loss\n1,0.9\n", encoding="utf-8")

        # Prime metadata cache for root checkpoint
        cached_before = self.registry.get_cached_ckpt_meta(self.default_ckpt)
        self.assertEqual(cached_before["run_id"], "old_root")

        run_dir = self.ckpts_dir / "run_new"
        run_dir.mkdir(parents=True, exist_ok=True)
        src_pt = run_dir / "patchtst_best.pt"
        torch.save(_make_valid_checkpoint("run_new", epoch=15), src_pt)
        (run_dir / "history.csv").write_text("epoch,val_loss\n15,0.1\n", encoding="utf-8")

        self.registry.promote_checkpoint_to_root(src_pt)

        # Verify promoted checkpoint, backup, history, history backup
        self.assertEqual(
            torch.load(self.default_ckpt, map_location="cpu", weights_only=True)["run_id"],
            "run_new",
        )
        self.assertEqual(
            torch.load(self.default_ckpt.with_suffix(".pt.bak"), map_location="cpu", weights_only=True)["run_id"],
            "old_root",
        )
        self.assertEqual(root_hist.read_text(encoding="utf-8"), "epoch,val_loss\n15,0.1\n")
        self.assertEqual(
            (self.ckpts_dir / "history.csv.bak").read_text(encoding="utf-8"),
            "epoch,val_loss\n1,0.9\n",
        )

        # Cache invalidated and reflects new checkpoint
        cached_after = self.registry.get_cached_ckpt_meta(self.default_ckpt)
        self.assertEqual(cached_after["run_id"], "run_new")
        self.assertEqual(cached_after["epoch"], 15)

        # No leftover .tmp files
        leftover_tmps = list(self.ckpts_dir.glob("*.tmp"))
        self.assertEqual(leftover_tmps, [])

    def test_failed_atomic_copy_preserves_destination_and_cleans_temp(self) -> None:
        torch.save(_make_valid_checkpoint("orig_intact", epoch=4), self.default_ckpt)
        orig_bytes = self.default_ckpt.read_bytes()

        run_dir = self.ckpts_dir / "run_fail"
        run_dir.mkdir(parents=True, exist_ok=True)
        src_pt = run_dir / "patchtst_best.pt"
        torch.save(_make_valid_checkpoint("run_fail", epoch=99), src_pt)

        with mock.patch("stock_app.model_registry.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                _atomic_copy_file(src_pt, self.default_ckpt)

        self.assertEqual(self.default_ckpt.read_bytes(), orig_bytes)
        self.assertEqual(list(self.ckpts_dir.glob("*.tmp")), [])

        with mock.patch("stock_app.model_registry.shutil.copyfileobj", side_effect=OSError("io error")):
            with self.assertRaises(OSError):
                self.registry.promote_checkpoint_to_root(src_pt)

        self.assertEqual(self.default_ckpt.read_bytes(), orig_bytes)
        self.assertEqual(list(self.ckpts_dir.glob("*.tmp")), [])

    def test_concurrent_readers_during_checkpoint_promotion(self) -> None:
        run_a = self.ckpts_dir / "run_a"
        run_b = self.ckpts_dir / "run_b"
        run_a.mkdir(parents=True, exist_ok=True)
        run_b.mkdir(parents=True, exist_ok=True)
        pt_a = run_a / "patchtst_best.pt"
        pt_b = run_b / "patchtst_best.pt"
        torch.save(_make_valid_checkpoint("run_a", epoch=10, val_loss=0.10), pt_a)
        torch.save(_make_valid_checkpoint("run_b", epoch=20, val_loss=0.20), pt_b)
        shutil.copy2(pt_a, self.default_ckpt)

        stop_event = threading.Event()
        errors: list[BaseException] = []
        reads_completed = [0]
        reads_lock = threading.Lock()

        def reader_worker() -> None:
            while not stop_event.is_set():
                try:
                    payload = torch.load(self.default_ckpt, map_location="cpu", weights_only=True)
                    rid = payload.get("run_id")
                    if rid not in ("run_a", "run_b"):
                        raise AssertionError(f"Unexpected run_id: {rid!r}")
                    meta = self.registry.get_cached_ckpt_meta(self.default_ckpt)
                    if meta.get("run_id") not in ("run_a", "run_b"):
                        raise AssertionError(f"Unexpected cached meta run_id: {meta.get('run_id')!r}")
                    with reads_lock:
                        reads_completed[0] += 1
                except BaseException as exc:
                    errors.append(exc)
                    stop_event.set()
                    return

        readers = [threading.Thread(target=reader_worker) for _ in range(3)]
        for t in readers:
            t.start()

        try:
            for i in range(16):
                if stop_event.is_set():
                    break
                self.registry.promote_checkpoint_to_root(pt_b if i % 2 == 0 else pt_a)
        finally:
            stop_event.set()
            for t in readers:
                t.join(timeout=10.0)

        self.assertEqual(errors, [], f"Concurrent reader encountered errors: {errors}")
        self.assertGreater(reads_completed[0], 0)
        self.assertEqual(list(self.ckpts_dir.glob("*.tmp")), [])

    def test_get_model_detail_reports_has_checkpoint_false_for_escaped_symlink(self) -> None:
        outside_pt = self.root / "outside_target.pt"
        torch.save(_make_valid_checkpoint("outside_target"), outside_pt)

        run_dir = self.ckpts_dir / "escaped_run"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "patchtst_best.pt").symlink_to(outside_pt)

        detail = self.registry.get_model_detail("escaped_run", db=None)
        self.assertTrue(detail.get("ok"))
        self.assertFalse(detail.get("has_checkpoint"))


if __name__ == "__main__":
    unittest.main()
