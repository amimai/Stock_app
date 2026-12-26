"""Unit tests for High Bug H11 — Atomic File Overwrites for Checkpoint Promotion & .npz Cache."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from stock_app.backtester import _atomic_savez_compressed
from stock_app.model_registry import ModelRegistry, _atomic_copy_file


def _save_dummy_ckpt(path: Path, tag: str, val: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "tag": tag,
        "val": float(val),
        "hyperparameters": {
            "milestones": [1, 2, 5],
            "quantiles": [0.1, 0.5, 0.9],
        },
        "weights": torch.full((64, 64), float(val), dtype=torch.float32),
    }
    torch.save(payload, path)


class TestH11AtomicWrites(unittest.TestCase):
    """Tests for H11 atomic writes in ModelRegistry and RollingBacktester."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.ckpt_dir = self.tmp / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.registry = ModelRegistry(
            checkpoints_dir=self.ckpt_dir,
            default_checkpoint=self.ckpt_dir / "patchtst_best.pt",
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_self_promotion_and_same_inode_no_samefile_error(self) -> None:
        root_ckpt = self.registry.default_checkpoint
        _save_dummy_ckpt(root_ckpt, tag="root", val=1.0)
        orig_bytes = root_ckpt.read_bytes()
        bak_path = root_ckpt.with_suffix(".pt.bak")

        # Promoting root itself must be a clean no-op
        self.registry.promote_checkpoint_to_root(root_ckpt)
        self.assertEqual(root_ckpt.read_bytes(), orig_bytes)
        self.assertFalse(bak_path.exists())

        # Symlink pointing to root must also be a no-op
        sym_path = self.ckpt_dir / "alias_root.pt"
        sym_path.symlink_to(root_ckpt)
        self.registry.promote_checkpoint_to_root(sym_path)
        self.assertEqual(root_ckpt.read_bytes(), orig_bytes)
        self.assertFalse(bak_path.exists())

        # Hardlink pointing to root must also be a no-op
        hard_path = self.ckpt_dir / "hard_root.pt"
        os.link(root_ckpt, hard_path)
        self.registry.promote_checkpoint_to_root(hard_path)
        self.assertEqual(root_ckpt.read_bytes(), orig_bytes)
        self.assertFalse(bak_path.exists())

        # Promoting a different root-level checkpoint where src_hist == dst_hist
        root_hist = self.ckpt_dir / "history.csv"
        root_hist.write_text("epoch,loss\n1,0.5\n", encoding="utf-8")
        other_root_ckpt = self.ckpt_dir / "candidate_root.pt"
        _save_dummy_ckpt(other_root_ckpt, tag="candidate", val=2.0)

        self.registry.promote_checkpoint_to_root(other_root_ckpt)
        loaded = torch.load(root_ckpt, map_location="cpu", weights_only=True)
        self.assertEqual(loaded["tag"], "candidate")
        self.assertTrue(bak_path.exists())
        self.assertEqual(root_hist.read_text(encoding="utf-8"), "epoch,loss\n1,0.5\n")
        self.assertFalse((self.ckpt_dir / "history.csv.bak").exists())

    def test_atomic_promotion_updates_files_invalidates_cache_and_cleans_tmp(self) -> None:
        root_ckpt = self.registry.default_checkpoint
        root_hist = self.ckpt_dir / "history.csv"
        _save_dummy_ckpt(root_ckpt, tag="old", val=1.0)
        root_hist.write_text("epoch,loss\n1,0.9\n", encoding="utf-8")

        run_dir = self.ckpt_dir / "run_new"
        run_ckpt = run_dir / "patchtst_best.pt"
        run_hist = run_dir / "history.csv"
        _save_dummy_ckpt(run_ckpt, tag="new", val=2.5)
        run_hist.write_text("epoch,loss\n1,0.2\n", encoding="utf-8")

        # Populate metadata cache for root checkpoint
        with self.registry._lock:
            self.registry._ckpt_meta_cache[str(root_ckpt.resolve())] = {"stale": True}
            self.registry._ckpt_meta_cache[str(root_ckpt)] = {"stale": True}

        self.registry.promote_checkpoint_to_root(run_ckpt)

        self.assertEqual(torch.load(root_ckpt, map_location="cpu", weights_only=True)["tag"], "new")
        self.assertEqual(
            torch.load(root_ckpt.with_suffix(".pt.bak"), map_location="cpu", weights_only=True)["tag"],
            "old",
        )
        self.assertEqual(root_hist.read_text(encoding="utf-8"), "epoch,loss\n1,0.2\n")
        self.assertEqual(
            (self.ckpt_dir / "history.csv.bak").read_text(encoding="utf-8"),
            "epoch,loss\n1,0.9\n",
        )
        leftover_tmps = [p for p in self.ckpt_dir.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftover_tmps, [])
        with self.registry._lock:
            self.assertNotIn(str(root_ckpt.resolve()), self.registry._ckpt_meta_cache)
            self.assertNotIn(str(root_ckpt), self.registry._ckpt_meta_cache)

    def test_atomic_promotion_error_preserves_original_and_cleans_tmp(self) -> None:
        root_ckpt = self.registry.default_checkpoint
        _save_dummy_ckpt(root_ckpt, tag="orig", val=1.0)
        orig_bytes = root_ckpt.read_bytes()

        run_ckpt = self.ckpt_dir / "run_fail" / "patchtst_best.pt"
        _save_dummy_ckpt(run_ckpt, tag="broken", val=9.0)

        with patch("stock_app.model_registry.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.registry.promote_checkpoint_to_root(run_ckpt)

        self.assertEqual(root_ckpt.read_bytes(), orig_bytes)
        leftover_tmps = [p for p in self.ckpt_dir.iterdir() if ".tmp" in p.name]
        self.assertEqual(leftover_tmps, [])

        with patch("stock_app.model_registry.shutil.copyfileobj", side_effect=OSError("io error")):
            with self.assertRaises(OSError):
                _atomic_copy_file(run_ckpt, root_ckpt)

        self.assertEqual(root_ckpt.read_bytes(), orig_bytes)
        leftover_tmps = [p for p in self.ckpt_dir.iterdir() if ".tmp" in p.name]
        self.assertEqual(leftover_tmps, [])

    def test_concurrent_readers_during_checkpoint_promotion(self) -> None:
        root_ckpt = self.registry.default_checkpoint
        ckpt_a = self.ckpt_dir / "run_a" / "patchtst_best.pt"
        ckpt_b = self.ckpt_dir / "run_b" / "patchtst_best.pt"
        _save_dummy_ckpt(ckpt_a, tag="A", val=1.0)
        _save_dummy_ckpt(ckpt_b, tag="B", val=2.0)
        shutil.copy2(ckpt_a, root_ckpt)

        stop_evt = threading.Event()
        errors: list[Exception] = []
        reads_completed = [0]
        count_lock = threading.Lock()

        def _writer() -> None:
            try:
                for i in range(25):
                    src = ckpt_b if (i % 2 == 0) else ckpt_a
                    self.registry.promote_checkpoint_to_root(src)
            except Exception as exc:
                errors.append(exc)
            finally:
                stop_evt.set()

        def _reader() -> None:
            try:
                while not stop_evt.is_set():
                    data = torch.load(root_ckpt, map_location="cpu", weights_only=True)
                    tag = data["tag"]
                    expected_val = 1.0 if tag == "A" else 2.0
                    self.assertIn(tag, ("A", "B"))
                    self.assertTrue(torch.allclose(data["weights"], torch.full((64, 64), expected_val)))
                    with count_lock:
                        reads_completed[0] += 1
            except Exception as exc:
                errors.append(exc)

        writer_t = threading.Thread(target=_writer)
        reader_ts = [threading.Thread(target=_reader) for _ in range(3)]
        for rt in reader_ts:
            rt.start()
        writer_t.start()
        writer_t.join()
        for rt in reader_ts:
            rt.join()

        self.assertEqual(errors, [])
        self.assertGreater(reads_completed[0], 0)
        leftover_tmps = [p for p in self.ckpt_dir.iterdir() if ".tmp" in p.name]
        self.assertEqual(leftover_tmps, [])

    def test_atomic_savez_compressed_suffix_and_error_cleanup(self) -> None:
        cache_dir = self.tmp / "eval_cache"
        target = cache_dir / "sample_cache.npz"
        arr_a = np.arange(120, dtype=np.float32).reshape(10, 4, 3)

        _atomic_savez_compressed(target, preds=arr_a, dates=np.array(["2026-01-02"]))
        self.assertTrue(target.exists())
        with np.load(target, allow_pickle=False) as loaded:
            np.testing.assert_array_equal(loaded["preds"], arr_a)
            self.assertEqual(str(loaded["dates"][0]), "2026-01-02")
        self.assertEqual([p for p in cache_dir.iterdir() if ".tmp" in p.name], [])

        # Path without .npz suffix automatically gets .npz
        target_no_ext = cache_dir / "no_ext_cache"
        _atomic_savez_compressed(target_no_ext, preds=arr_a)
        expected_with_ext = cache_dir / "no_ext_cache.npz"
        self.assertTrue(expected_with_ext.exists())
        with np.load(expected_with_ext, allow_pickle=False) as loaded:
            np.testing.assert_array_equal(loaded["preds"], arr_a)

        # Error during os.replace preserves pre-existing cache_path and cleans temp file
        orig_bytes = target.read_bytes()
        arr_b = np.ones((10, 4, 3), dtype=np.float32) * 99.0
        with patch("stock_app.backtester.os.replace", side_effect=OSError("replace failed")):
            with self.assertRaises(OSError):
                _atomic_savez_compressed(target, preds=arr_b)
        self.assertEqual(target.read_bytes(), orig_bytes)
        self.assertEqual([p for p in cache_dir.iterdir() if ".tmp" in p.name], [])

        # Error during np.savez_compressed preserves pre-existing cache_path and cleans temp file
        with patch("stock_app.backtester.np.savez_compressed", side_effect=OSError("write failed")):
            with self.assertRaises(OSError):
                _atomic_savez_compressed(target, preds=arr_b)
        self.assertEqual(target.read_bytes(), orig_bytes)
        self.assertEqual([p for p in cache_dir.iterdir() if ".tmp" in p.name], [])

    def test_concurrent_npz_readers_and_writers(self) -> None:
        cache_path = self.tmp / "eval_cache" / "concurrent.npz"
        arr_a = np.full((32, 5, 7), 1.25, dtype=np.float32)
        arr_b = np.full((32, 5, 7), -3.5, dtype=np.float32)
        _atomic_savez_compressed(cache_path, preds=arr_a, tag=np.array([1], dtype=np.int32))

        stop_evt = threading.Event()
        errors: list[Exception] = []
        reads_completed = [0]
        lock = threading.Lock()

        def _writer(writer_id: int) -> None:
            try:
                for step in range(25):
                    use_a = ((step + writer_id) % 2) == 0
                    payload = arr_a if use_a else arr_b
                    tag_val = 1 if use_a else 2
                    _atomic_savez_compressed(
                        cache_path,
                        preds=payload,
                        tag=np.array([tag_val], dtype=np.int32),
                    )
            except Exception as exc:
                errors.append(exc)

        def _reader() -> None:
            try:
                while not stop_evt.is_set():
                    with np.load(cache_path, allow_pickle=False) as data:
                        tag = int(data["tag"][0])
                        preds = data["preds"]
                        expected = arr_a if tag == 1 else arr_b
                        self.assertIn(tag, (1, 2))
                        np.testing.assert_array_equal(preds, expected)
                    with lock:
                        reads_completed[0] += 1
            except Exception as exc:
                errors.append(exc)

        writers = [threading.Thread(target=_writer, args=(i,)) for i in range(2)]
        readers = [threading.Thread(target=_reader) for _ in range(3)]
        for r in readers:
            r.start()
        for w in writers:
            w.start()
        for w in writers:
            w.join()
        stop_evt.set()
        for r in readers:
            r.join()

        self.assertEqual(errors, [])
        self.assertGreater(reads_completed[0], 0)
        self.assertEqual(
            [p for p in cache_path.parent.iterdir() if ".tmp" in p.name],
            [],
        )


if __name__ == "__main__":
    unittest.main()
