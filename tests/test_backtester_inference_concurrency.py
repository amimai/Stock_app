"""Concurrency, locking, and OOM-fallback tests for RollingBacktester & InferenceEngine (C5)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from stock_app.backtester import RollingBacktester
from stock_app.bridge import MLStockBridge
from stock_app.inference import InferenceEngine, enable_mc_dropout


class _TrackingRLock:
    """RLock wrapper that tracks acquire/release counts and current thread ownership."""

    def __init__(self) -> None:
        self._rlock = threading.RLock()
        self._meta_lock = threading.Lock()
        self.enter_count = 0
        self.exit_count = 0
        self._owner: Optional[int] = None
        self._depth = 0

    def is_held_by_current_thread(self) -> bool:
        with self._meta_lock:
            return self._owner == threading.get_ident() and self._depth > 0

    def __enter__(self) -> "_TrackingRLock":
        self._rlock.acquire()
        with self._meta_lock:
            self.enter_count += 1
            self._owner = threading.get_ident()
            self._depth += 1
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        with self._meta_lock:
            self.exit_count += 1
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
        self._rlock.release()


class _Fake1DDataset(Dataset):
    """Minimal deterministic MultiQueryMarketDataset stand-in."""

    def __init__(self, dates: List[str], n_queries: int = 4, lookback: int = 4, n_feat: int = 4, horizon: int = 2) -> None:
        self.dates = list(dates)
        self.n_queries = n_queries
        self.lookback = lookback
        self.n_feat = n_feat
        self.horizon = horizon

    def __len__(self) -> int:
        return len(self.dates)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        g = torch.Generator().manual_seed(1000 + idx)
        x_m = torch.randn((3, self.lookback, self.n_feat), generator=g)
        x_q = torch.randn((self.n_queries, self.lookback, self.n_feat), generator=g)
        y = torch.zeros((self.n_queries, self.horizon), dtype=torch.float32)
        mask = torch.zeros((3,), dtype=torch.bool)
        q_mask = torch.zeros((self.n_queries,), dtype=torch.bool)
        meta_m = torch.arange(3, dtype=torch.long).unsqueeze(-1).repeat(1, 4)
        meta_q = torch.arange(self.n_queries, dtype=torch.long).unsqueeze(-1).repeat(1, 4)
        return {
            "x_market": x_m,
            "x_queries": x_q,
            "y": y,
            "key_padding_mask": mask,
            "query_padding_mask": q_mask,
            "meta_market": meta_m,
            "meta_queries": meta_q,
            "date": self.dates[idx],
        }


class _FakeDualDataset(Dataset):
    """Minimal deterministic DualResMultiQueryDataset stand-in."""

    def __init__(self, dates: List[str], n_queries: int = 4, horizon: int = 2) -> None:
        self.dates = list(dates)
        self.n_queries = n_queries
        self.horizon = horizon
        self._sample_buckets = list(range(len(dates)))

    def __len__(self) -> int:
        return len(self.dates)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        g = torch.Generator().manual_seed(2000 + idx)
        return {
            "x_market_daily": torch.randn((3, 4, 4), generator=g),
            "x_market_hourly": torch.randn((3, 4, 4), generator=g),
            "session_market": torch.zeros((3, 2), dtype=torch.float32),
            "key_padding_mask": torch.zeros((3,), dtype=torch.bool),
            "meta_market": torch.arange(3, dtype=torch.long).unsqueeze(-1).repeat(1, 4),
            "x_queries_daily": torch.randn((self.n_queries, 4, 4), generator=g),
            "x_queries_hourly": torch.randn((self.n_queries, 4, 4), generator=g),
            "session_queries": torch.zeros((self.n_queries, 2), dtype=torch.float32),
            "rem_session_frac": torch.ones((self.n_queries, 1), dtype=torch.float32),
            "query_padding_mask": torch.zeros((self.n_queries,), dtype=torch.bool),
            "meta_queries": torch.arange(self.n_queries, dtype=torch.long).unsqueeze(-1).repeat(1, 4),
            "y": torch.zeros((self.n_queries, self.horizon), dtype=torch.float32),
            "date": self.dates[idx],
        }


class _Dropout1DModel(nn.Module):
    """Small 1D market-query model with nn.Dropout(0.5) to detect training-mode races."""

    def __init__(self, n_feat: int = 4, horizon: int = 2, n_quantiles: int = 3, sleep_sec: float = 0.008) -> None:
        super().__init__()
        self.proj = nn.Linear(n_feat, horizon * n_quantiles)
        self.drop = nn.Dropout(p=0.5)
        self.horizon = horizon
        self.n_quantiles = n_quantiles
        self.sleep_sec = sleep_sec
        self.observed_training_flags: List[Tuple[bool, bool]] = []

    def encode_market(
        self,
        x_market: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        meta_market: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.observed_training_flags.append((bool(self.training), bool(self.drop.training)))
        if self.sleep_sec > 0:
            time.sleep(self.sleep_sec)
        return x_market.mean(dim=(1, 2))

    def forward_with_market_state(
        self,
        x_queries: torch.Tensor,
        h_m: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        meta_queries: Optional[torch.Tensor] = None,
        query_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.observed_training_flags.append((bool(self.training), bool(self.drop.training)))
        q_mean = x_queries.mean(dim=2) + h_m.unsqueeze(1)
        out = self.proj(self.drop(q_mean))
        return out.reshape(x_queries.shape[0], x_queries.shape[1], self.horizon, self.n_quantiles)


class _DualTrackingModel(nn.Module):
    """Small dual-resolution model that records eval() calls and lock ownership."""

    def __init__(self, lock: _TrackingRLock, horizon: int = 2, n_quantiles: int = 3) -> None:
        super().__init__()
        self.proj = nn.Linear(4, horizon * n_quantiles)
        self.horizon = horizon
        self.n_quantiles = n_quantiles
        self._lock = lock
        self.eval_calls_under_lock = 0
        self.forward_calls_under_lock = 0
        self.seen_meta_devices: List[str] = []

    def eval(self) -> "_DualTrackingModel":
        if self._lock.is_held_by_current_thread():
            self.eval_calls_under_lock += 1
        return super().eval()

    def encode_market(
        self,
        xmd: torch.Tensor,
        xmh: torch.Tensor,
        session_market: Any = None,
        key_padding_mask: Any = None,
        meta_market: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self._lock.is_held_by_current_thread(), "encode_market called without inference_lock"
        self.forward_calls_under_lock += 1
        if meta_market is not None:
            self.seen_meta_devices.append(str(meta_market.device))
        return xmd.mean(dim=(1, 2)) + xmh.mean(dim=(1, 2))

    def forward_with_market_state(
        self,
        xqd: torch.Tensor,
        xqh: torch.Tensor,
        h_m: torch.Tensor,
        session_queries: Any = None,
        rem_session_frac: Any = None,
        key_padding_mask: Any = None,
        meta_queries: Optional[torch.Tensor] = None,
        query_padding_mask: Any = None,
    ) -> torch.Tensor:
        assert self._lock.is_held_by_current_thread(), "forward_with_market_state called without inference_lock"
        q_mean = xqd.mean(dim=2) + xqh.mean(dim=2) + h_m.unsqueeze(1)
        out = self.proj(q_mean)
        return out.reshape(xqd.shape[0], xqd.shape[1], self.horizon, self.n_quantiles)


class TestBacktesterInferenceConcurrency(unittest.TestCase):
    """Tests per-batch inference_lock, Stage 3 OOM fallback, and switch_to_cpu_on_oom locking."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_backtest_1d_concurrent_mc_dropout_no_race_and_no_starvation(self) -> None:
        """Concurrent mc_dropout=True predictions cannot leak dropout into 1d backtest or be starved."""
        torch.manual_seed(7)
        eng = InferenceEngine(registry=None, market_data=None, device_pref="cpu")
        bt = RollingBacktester(
            registry=None,
            market_data=None,
            inference_engine=eng,
            eval_cache_dir=self.tmp_path / "c5_1d_cache",
        )
        model = _Dropout1DModel(n_feat=4, horizon=2, n_quantiles=3, sleep_sec=0.008)
        screener = type(
            "Scr1D",
            (),
            {
                "model": model,
                "hp": {"market_context_size": 3, "milestones": [1, 2]},
                "lookback": 4,
                "device": torch.device("cpu"),
            },
        )()
        store = type(
            "FakeStore",
            (),
            {
                "tickers": ["AAPL", "MSFT", "NVDA", "AMZN"],
                "feature_cols": ["f0", "f1", "f2", "f3"],
            },
        )()
        eval_dates = [f"2026-08-{d:02d}" for d in range(1, 13)]

        def _make_ds(**kwargs: Any) -> _Fake1DDataset:
            return _Fake1DDataset(dates=kwargs["dates"], n_queries=4, lookback=4, n_feat=4, horizon=2)

        with (
            mock.patch("stock_app.backtester.MultiQueryMarketDataset", side_effect=_make_ds),
            mock.patch.object(bt, "_get_model_store_view", return_value=store),
            mock.patch.object(bt, "_infer_feature_cols_for_checkpoint", return_value=["f0", "f1", "f2", "f3"]),
            mock.patch.object(bt, "_build_ckpt_meta_lut", return_value=None),
            mock.patch.object(
                bt,
                "_ticker_symbols_from_meta",
                side_effect=lambda st, tids: np.array([st.tickers[int(i) % len(st.tickers)] for i in tids.reshape(-1)], dtype=object),
            ),
        ):
            # Single-threaded deterministic baseline
            model.observed_training_flags.clear()
            base_preds, _, _, _ = bt._compute_raw_predictions_1d(
                screener=screener,
                store=store,
                eval_dates=eval_dates,
                milestones=[1, 2],
                queries_per_date=4,
                full_universe=True,
                device=torch.device("cpu"),
                date_batch_size=1,
            )

            # Concurrent MC-dropout thread simulating /api/predict(..., mc_dropout=True)
            model.observed_training_flags.clear()
            stop_ev = threading.Event()
            predict_calls_during_bt = 0
            predict_errors: List[BaseException] = []
            dummy_xq = torch.randn((1, 2, 4, 4))
            dummy_hm = torch.randn((1, 4))

            def _predict_worker() -> None:
                nonlocal predict_calls_during_bt
                try:
                    while not stop_ev.is_set():
                        with eng.inference_lock:
                            enable_mc_dropout(model)
                            with torch.no_grad():
                                _ = model.forward_with_market_state(dummy_xq, dummy_hm)
                            model.eval()
                            predict_calls_during_bt += 1
                        time.sleep(0.002)
                except BaseException as exc:  # pragma: no cover
                    predict_errors.append(exc)

            # Track only backtest's own forward observations (filter out predict thread by thread id)
            bt_tid = threading.get_ident()
            bt_observed_flags: List[Tuple[bool, bool]] = []
            orig_encode = model.encode_market
            orig_fwd = model.forward_with_market_state

            def _wrapped_encode(*args: Any, **kwargs: Any) -> torch.Tensor:
                if threading.get_ident() == bt_tid:
                    bt_observed_flags.append((bool(model.training), bool(model.drop.training)))
                return orig_encode(*args, **kwargs)

            def _wrapped_fwd(*args: Any, **kwargs: Any) -> torch.Tensor:
                if threading.get_ident() == bt_tid:
                    bt_observed_flags.append((bool(model.training), bool(model.drop.training)))
                return orig_fwd(*args, **kwargs)

            model.encode_market = _wrapped_encode  # type: ignore[method-assign]
            model.forward_with_market_state = _wrapped_fwd  # type: ignore[method-assign]

            t = threading.Thread(target=_predict_worker, daemon=True)
            t.start()
            try:
                conc_preds, _, _, _ = bt._compute_raw_predictions_1d(
                    screener=screener,
                    store=store,
                    eval_dates=eval_dates,
                    milestones=[1, 2],
                    queries_per_date=4,
                    full_universe=True,
                    device=torch.device("cpu"),
                    date_batch_size=1,
                )
            finally:
                stop_ev.set()
                t.join(timeout=5.0)

        self.assertFalse(t.is_alive())
        self.assertEqual(predict_errors, [])
        self.assertGreater(len(bt_observed_flags), 0)
        self.assertTrue(
            all((not m_tr and not d_tr) for m_tr, d_tr in bt_observed_flags),
            f"Backtest observed training/dropout active: {bt_observed_flags}",
        )
        np.testing.assert_array_equal(conc_preds, base_preds)
        self.assertGreaterEqual(
            predict_calls_during_bt,
            2,
            f"Expected predict thread to interleave between batches, got {predict_calls_during_bt} calls",
        )

    def test_backtest_dual_acquires_inference_lock_per_batch_and_tracks_device(self) -> None:
        """_compute_raw_predictions_dual acquires inference_lock once per batch, calls eval(), and tracks meta_lut device."""
        lock = _TrackingRLock()
        stub_eng = type("StubEng", (), {"inference_lock": lock, "device": torch.device("cpu")})()
        bt = RollingBacktester(
            registry=None,
            market_data=None,
            inference_engine=stub_eng,
            eval_cache_dir=self.tmp_path / "c5_dual_cache",
        )
        model = _DualTrackingModel(lock=lock, horizon=2, n_quantiles=3)
        screener = type(
            "ScrDual",
            (),
            {
                "model": model,
                "hp": {"market_context_size": 3, "seq_len_daily": 4, "seq_len_hourly": 4},
                "device": torch.device("cpu"),
            },
        )()
        dual_store = type(
            "FakeDualStore",
            (),
            {
                "tickers": ["AAPL", "MSFT", "NVDA", "AMZN"],
                "ticker_meta": np.array([[i, 0, 0, 0] for i in range(4)], dtype=np.int64),
            },
        )()
        eval_dates = [f"2026-08-{d:02d}" for d in range(1, 6)]
        meta_lut_cpu = torch.arange(16, dtype=torch.long).reshape(4, 4)

        to_calls: List[torch.device] = []
        orig_to = torch.Tensor.to

        def _spy_lut_to(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            if self_t is meta_lut_cpu and args:
                dev_arg = args[0] if isinstance(args[0], torch.device) else torch.device(str(args[0]))
                to_calls.append(dev_arg)
            return orig_to(self_t, *args, **kwargs)

        def _make_dual_ds(**kwargs: Any) -> _FakeDualDataset:
            return _FakeDualDataset(dates=eval_dates, n_queries=4, horizon=2)

        with (
            mock.patch("stock_app.backtester.DualResMultiQueryDataset", side_effect=_make_dual_ds),
            mock.patch.object(bt, "get_or_build_dual_store", return_value=dual_store),
            mock.patch.object(bt, "_filter_dual_eod_buckets", side_effect=lambda b: b),
            mock.patch.object(bt, "_build_ckpt_meta_lut", return_value=meta_lut_cpu),
            mock.patch.object(torch.Tensor, "to", _spy_lut_to),
        ):
            preds, targets, dates, ticks = bt._compute_raw_predictions_dual(
                screener=screener,
                eval_dates=eval_dates,
                milestones=[0, 1],
                queries_per_date=4,
                full_universe=True,
                device=torch.device("cpu"),
                date_batch_size=1,
            )

        self.assertEqual(preds.shape, (len(eval_dates) * 4, 2, 3))
        self.assertEqual(targets.shape, (len(eval_dates) * 4, 2))
        self.assertEqual(len(dates), len(eval_dates) * 4)
        self.assertEqual(len(ticks), len(eval_dates) * 4)
        # Exactly one inference_lock acquire/release per date batch
        self.assertEqual(lock.enter_count, len(eval_dates))
        self.assertEqual(lock.exit_count, len(eval_dates))
        self.assertEqual(model.eval_calls_under_lock, len(eval_dates))
        self.assertEqual(model.forward_calls_under_lock, len(eval_dates))
        self.assertEqual(len(model.seen_meta_devices), len(eval_dates))
        self.assertTrue(all(d == "cpu" for d in model.seen_meta_devices))
        # Lazy transfer: meta_lut_cpu.to(cpu) called once on first batch, cached across subsequent batches
        self.assertEqual(len(to_calls), 1)
        self.assertEqual(to_calls[0].type, "cpu")

    def test_stage3_oom_fallback_locks_offload_and_restores_gpu_device(self) -> None:
        """Stage 3 offloads under inference_lock, passes force_device=True, and restores GPU (or handles restore OOM)."""

        class _TrackingModel(nn.Module):
            def __init__(self, lock: _TrackingRLock, fail_cuda_restore: bool = False) -> None:
                super().__init__()
                self.lin = nn.Linear(2, 2)
                self._lock = lock
                self.fail_cuda_restore = fail_cuda_restore
                self.to_log: List[Tuple[str, bool]] = []

            def to(self, *args: Any, **kwargs: Any) -> "_TrackingModel":
                dev_arg = args[0] if args else kwargs.get("device", "cpu")
                dev = dev_arg if isinstance(dev_arg, torch.device) else torch.device(str(dev_arg))
                held = self._lock.is_held_by_current_thread()
                self.to_log.append((dev.type, held))
                if dev.type == "cuda":
                    if self.fail_cuda_restore:
                        raise RuntimeError("CUDA out of memory. Tried to allocate 128.00 MiB.")
                    return self
                return super().to(*args, **kwargs)

        # Subtest A: Stage 3 succeeds and restores screener to original CUDA device under inference_lock
        lock_a = _TrackingRLock()
        eng_a = type(
            "StubEngA",
            (),
            {
                "inference_lock": lock_a,
                "device": torch.device("cuda"),
                "trim_gpu_cache_for_backtest": lambda self, **kw: 0,
            },
        )()
        bt_a = RollingBacktester(
            registry=None,
            market_data=None,
            inference_engine=eng_a,
            eval_cache_dir=self.tmp_path / "c5_oom_a",
        )
        model_a = _TrackingModel(lock=lock_a, fail_cuda_restore=False)
        scr_a = type("ScrA", (), {"device": torch.device("cuda"), "model": model_a, "checkpoint_path": None})()
        stage_calls_a: List[Tuple[str, bool, str]] = []

        def _fake_1d_a(
            screener: Any,
            store: Any,
            eval_dates: List[str],
            milestones: List[int],
            queries_per_date: int,
            full_universe: bool,
            device: torch.device,
            job_ctx: Any = None,
            seed: int = 42,
            date_batch_size: int = 1,
            query_chunk_size: Optional[int] = None,
            force_device: bool = False,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            stage_calls_a.append((device.type, force_device, screener.device.type))
            if device.type == "cuda":
                raise RuntimeError("CUDA out of memory. Tried to allocate 64.00 MiB.")
            return (
                np.ones((2, 2, 3), dtype=np.float32),
                np.zeros((2, 2), dtype=np.float32),
                np.array(["2026-09-01", "2026-09-01"], dtype=object),
                np.array(["AAPL", "MSFT"], dtype=object),
            )

        bt_a._compute_raw_predictions_1d = _fake_1d_a  # type: ignore[method-assign]
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.empty_cache", return_value=None),
            mock.patch("stock_app.backtester._resolve_model_device", side_effect=lambda m, fb: fb),
        ):
            out_a, _, _, _ = bt_a._run_raw_pass_with_oom_recovery(
                screener=scr_a,
                store=object(),
                is_dual=False,
                eval_dates=["2026-09-01"],
                milestones=[1, 2],
                queries_per_date=2,
                full_universe=False,
            )

        self.assertEqual(out_a.shape, (2, 2, 3))
        self.assertEqual(
            stage_calls_a,
            [("cuda", False, "cuda"), ("cuda", False, "cuda"), ("cpu", True, "cpu")],
        )
        # Offload to CPU and restore to CUDA both occurred strictly under inference_lock
        self.assertEqual(model_a.to_log, [("cpu", True), ("cuda", True)])
        self.assertEqual(scr_a.device.type, "cuda")

        # Subtest B: GPU restore in finally hits OOM -> cleanly leaves screener on CPU without raising
        lock_b = _TrackingRLock()
        eng_b = type(
            "StubEngB",
            (),
            {
                "inference_lock": lock_b,
                "device": torch.device("cuda"),
                "trim_gpu_cache_for_backtest": lambda self, **kw: 0,
            },
        )()
        bt_b = RollingBacktester(
            registry=None,
            market_data=None,
            inference_engine=eng_b,
            eval_cache_dir=self.tmp_path / "c5_oom_b",
        )
        model_b = _TrackingModel(lock=lock_b, fail_cuda_restore=True)
        scr_b = type("ScrB", (), {"device": torch.device("cuda"), "model": model_b, "checkpoint_path": None})()
        bt_b._compute_raw_predictions_1d = _fake_1d_a  # type: ignore[method-assign]
        empty_cache_calls: List[int] = []
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.empty_cache", side_effect=lambda: empty_cache_calls.append(1)),
        ):
            out_b, _, _, _ = bt_b._run_raw_pass_with_oom_recovery(
                screener=scr_b,
                store=object(),
                is_dual=False,
                eval_dates=["2026-09-01"],
                milestones=[1, 2],
                queries_per_date=2,
                full_universe=False,
            )

        self.assertEqual(out_b.shape, (2, 2, 3))
        self.assertEqual(scr_b.device.type, "cpu")
        # cpu offload -> attempted cuda restore (OOM) -> cpu re-settle, all under inference_lock
        self.assertEqual(model_b.to_log, [("cpu", True), ("cuda", True), ("cpu", True)])
        self.assertGreaterEqual(len(empty_cache_calls), 3)

    def test_switch_to_cpu_on_oom_respects_inference_lock_and_is_reentrant(self) -> None:
        """switch_to_cpu_on_oom blocks while inference_lock is held and is reentrant under (inference_lock, lock)."""
        eng = InferenceEngine(registry=None, market_data=None, device_pref="cpu")
        eng.device = torch.device("cuda")
        eng.device_name = "cuda"
        scr = type("Scr", (), {"device": torch.device("cuda"), "model": nn.Linear(2, 2)})()
        eng._screeners["/tmp/fake_ckpt.pt"] = (scr, 1.0)  # type: ignore[assignment]

        entered_b = threading.Event()
        finished_b = threading.Event()
        errors_b: List[BaseException] = []

        def _worker_b() -> None:
            try:
                entered_b.set()
                eng.switch_to_cpu_on_oom()
            except BaseException as exc:  # pragma: no cover
                errors_b.append(exc)
            finally:
                finished_b.set()

        with eng.inference_lock:
            t = threading.Thread(target=_worker_b, daemon=True)
            t.start()
            self.assertTrue(entered_b.wait(timeout=2.0))
            # While Thread A holds inference_lock, Thread B must remain blocked and must not mutate state
            self.assertFalse(finished_b.wait(timeout=0.1))
            self.assertEqual(eng.device.type, "cuda")
            self.assertEqual(eng.device_name, "cuda")
            self.assertEqual(scr.device.type, "cuda")

        # After releasing inference_lock, Thread B finishes cleanly
        self.assertTrue(finished_b.wait(timeout=2.0))
        t.join(timeout=2.0)
        self.assertEqual(errors_b, [])
        self.assertEqual(eng.device.type, "cpu")
        self.assertEqual(eng.device_name, "cpu")
        self.assertEqual(scr.device.type, "cpu")

        # Reentrant call while already holding (inference_lock, lock) must not deadlock
        with eng.inference_lock, eng.lock:
            eng.switch_to_cpu_on_oom()
        self.assertEqual(eng.device.type, "cpu")

    def test_lock_hierarchy_no_deadlock_bridge_backtest_oom(self) -> None:
        """Stress-test concurrent bridge.set_active_model, backtester OOM pass, and switch_to_cpu_on_oom."""
        ckpt_a = self.tmp_path / "model_a.pt"
        ckpt_b = self.tmp_path / "model_b.pt"
        ckpt_a.write_bytes(b"a")
        ckpt_b.write_bytes(b"b")

        class _StubRegistry:
            def resolve_checkpoint_path(self, run_id: Optional[str] = None) -> Path:
                return ckpt_a if run_id == "run_a" else ckpt_b

            def list_model_runs(self, active_run_id: Optional[str] = None) -> List[Dict[str, Any]]:
                return []

        eng = InferenceEngine(registry=_StubRegistry(), market_data=None, device_pref="cpu")

        def _fake_get_screener(ckpt_path: Path, run_id: Optional[str] = None) -> Any:
            with eng.inference_lock, eng.lock:
                key = str(ckpt_path.resolve())
                scr = type(
                    "StressScr",
                    (),
                    {
                        "device": eng.device,
                        "model": nn.Linear(2, 2),
                        "checkpoint_path": ckpt_path,
                    },
                )()
                eng._screeners[key] = (scr, 1.0)  # type: ignore[assignment]
                return scr

        eng.get_screener_for_path = _fake_get_screener  # type: ignore[method-assign]

        bridge = object.__new__(MLStockBridge)
        bridge._lock = threading.RLock()
        bridge.registry = _StubRegistry()
        bridge.inference = eng
        bridge.active_run_id = None
        bridge.active_checkpoint_path = None
        bridge._screener = None

        bt = RollingBacktester(
            registry=bridge.registry,
            market_data=None,
            inference_engine=eng,
            eval_cache_dir=self.tmp_path / "c5_stress_cache",
        )

        def _fake_1d_stress(
            screener: Any,
            store: Any,
            eval_dates: List[str],
            milestones: List[int],
            queries_per_date: int,
            full_universe: bool,
            device: torch.device,
            job_ctx: Any = None,
            seed: int = 42,
            date_batch_size: int = 1,
            query_chunk_size: Optional[int] = None,
            force_device: bool = False,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            with bt._get_inference_lock():
                screener.model.eval()
                time.sleep(0.001)
            return (
                np.zeros((2, 2, 3), dtype=np.float32),
                np.zeros((2, 2), dtype=np.float32),
                np.array(["2026-09-01", "2026-09-01"], dtype=object),
                np.array(["AAPL", "MSFT"], dtype=object),
            )

        bt._compute_raw_predictions_1d = _fake_1d_stress  # type: ignore[method-assign]

        errors: List[BaseException] = []
        iters = 20

        def _t_bridge() -> None:
            try:
                for i in range(iters):
                    rid = "run_a" if (i % 2 == 0) else "run_b"
                    with bridge._lock:
                        p = bridge.registry.resolve_checkpoint_path(rid)
                        bridge._screener = bridge.inference.get_screener_for_path(p)
                        bridge.inference.evict_path(ckpt_b if rid == "run_a" else ckpt_a)
                    time.sleep(0.001)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def _t_backtest() -> None:
            try:
                scr = _fake_get_screener(ckpt_a)
                for _ in range(iters):
                    bt._run_raw_pass_with_oom_recovery(
                        screener=scr,
                        store=object(),
                        is_dual=False,
                        eval_dates=["2026-09-01"],
                        milestones=[1, 2],
                        queries_per_date=2,
                        full_universe=False,
                    )
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def _t_oom() -> None:
            try:
                for _ in range(iters):
                    eng.switch_to_cpu_on_oom()
                    time.sleep(0.001)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=_t_bridge, daemon=True),
            threading.Thread(target=_t_backtest, daemon=True),
            threading.Thread(target=_t_oom, daemon=True),
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)
            self.assertFalse(th.is_alive(), "Deadlock detected across bridge/backtester/switch_to_cpu_on_oom")
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
