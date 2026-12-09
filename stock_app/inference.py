"""Inference engine and model management for Stock_app.

Manages compute device selection, safe embedding bounds, LRU screener caching,
and single-stock PatchTST forecasting under concurrency locks.
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import gc
import logging
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from stock_app.cones import (
    build_cone_and_summary,
    enrich_prediction_with_realized,
    to_iso_timestamp,
    to_yyyy_mm_dd,
)
from stock_app.config import (
    CHAMPION_RUN_ID,
    ML_STOCK_CHECKPOINT,
    ML_STOCK_CONFIG_DIR,
    ML_STOCK_DATA_DIR,
    ML_STOCK_DIR,
    STOCK_APP_DEVICE,
    STOCK_APP_MAX_GPU_MODELS,
)

# Ensure ML_stock is importable without modifying its repository
if str(ML_STOCK_DIR) not in sys.path:
    sys.path.insert(0, str(ML_STOCK_DIR))

from predict import enable_mc_dropout  # noqa: E402
from screen import MarketScreener, is_dual_checkpoint  # noqa: E402
from src.dataset import extract_latest_dual_window  # noqa: E402
from src.features import (  # noqa: E402
    EXTENDED_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    FeatureExtractor,
    HOURLY_FEATURE_COLUMNS,
    HourlyFeatureExtractor,
    ISOLATED_FEATURE_COLUMNS,
    LEGACY_FEATURE_COLUMNS,
)
from src.metadata import StockMetadataRegistry  # noqa: E402
from src.models.market_query import DualResMarketQueryPatchTST, MarketQueryPatchTST  # noqa: E402

try:
    from src.run_manager import load_model_from_checkpoint  # noqa: E402
except Exception:
    load_model_from_checkpoint = None  # type: ignore

try:
    from stock_app.optimizer import (
        blend_aligned_quantiles,
        interpolate_win_probability,
        realign_daily_batch_to_intraday,
        realign_daily_to_intraday_anchor,
    )
except ImportError:

    def interpolate_win_probability(
        quantiles: List[float], ret_quantiles: np.ndarray
    ) -> np.ndarray:
        """Piecewise-linear CDF estimation of P(Return > 0) in [0.01, 0.99]."""
        qs = np.asarray(quantiles, dtype=np.float64)
        rets = np.asarray(ret_quantiles, dtype=np.float64)
        orig_shape = rets.shape
        Q = orig_shape[-1]
        flat_rets = rets.reshape(-1, Q)
        n_items = flat_rets.shape[0]
        out = np.zeros(n_items, dtype=np.float64)
        for i in range(n_items):
            r_row = flat_rets[i]
            if 0.0 <= r_row[0]:
                slope = (r_row[1] - r_row[0]) / max(1e-5, (qs[1] - qs[0]))
                excess = r_row[0] / max(1e-5, slope)
                out[i] = min(0.99, 1.0 - max(0.01, float(qs[0]) - excess))
            elif 0.0 >= r_row[-1]:
                slope = (r_row[-1] - r_row[-2]) / max(1e-5, (qs[-1] - qs[-2]))
                deficit = -r_row[-1] / max(1e-5, slope)
                out[i] = max(0.01, 1.0 - min(0.99, float(qs[-1]) + deficit))
            else:
                idx = int(np.searchsorted(r_row, 0.0))
                if idx == 0:
                    cdf_0 = qs[0]
                elif idx >= Q:
                    cdf_0 = qs[-1]
                else:
                    r_lo, r_hi = r_row[idx - 1], r_row[idx]
                    q_lo, q_hi = qs[idx - 1], qs[idx]
                    frac = (0.0 - r_lo) / max(1e-6, (r_hi - r_lo))
                    cdf_0 = q_lo + frac * (q_hi - q_lo)
                out[i] = float(np.clip(1.0 - cdf_0, 0.01, 0.99))
        return out.reshape(orig_shape[:-1])

    def realign_daily_to_intraday_anchor(
        daily_preds: np.ndarray,
        daily_milestones: List[int],
        prior_daily_close: float,
        live_hourly_close: float,
        target_eod_milestones: List[int],
    ) -> np.ndarray:
        """Zero-lookahead mid-session re-basing for mixing 1d with 1h/dual model."""
        if prior_daily_close <= 0 or live_hourly_close <= 0:
            delta_intraday = 0.0
        else:
            delta_intraday = float(np.log(live_hourly_close / prior_daily_close))
        H_target = len(target_eod_milestones)
        Q = daily_preds.shape[-1]
        realigned = np.zeros((H_target, Q), dtype=np.float64)
        x_points = [0] + [int(m) for m in daily_milestones]
        for q_i in range(Q):
            y_points = [0.0] + list(daily_preds[:, q_i])
            for h_i, m in enumerate(target_eod_milestones):
                step = m + 1
                if step <= x_points[-1]:
                    val = float(np.interp(step, x_points, y_points))
                else:
                    slope = (y_points[-1] - y_points[-2]) / max(
                        1, x_points[-1] - x_points[-2]
                    )
                    val = float(y_points[-1] + slope * (step - x_points[-1]))
                realigned[h_i, q_i] = val - delta_intraday
        return np.sort(realigned, axis=-1)

    def realign_daily_batch_to_intraday(
        daily_preds_batch: np.ndarray,
        daily_milestones: List[int],
        prior_closes: np.ndarray,
        live_closes: np.ndarray,
        target_eod_milestones: List[int],
    ) -> np.ndarray:
        """Batch version of realign_daily_to_intraday_anchor for [N, H, Q]."""
        N = daily_preds_batch.shape[0]
        out = np.zeros(
            (N, len(target_eod_milestones), daily_preds_batch.shape[-1]),
            dtype=np.float64,
        )
        for i in range(N):
            out[i] = realign_daily_to_intraday_anchor(
                daily_preds=daily_preds_batch[i],
                daily_milestones=daily_milestones,
                prior_daily_close=float(prior_closes[i]),
                live_hourly_close=float(live_closes[i]),
                target_eod_milestones=target_eod_milestones,
            )
        return out

    def blend_aligned_quantiles(
        member_preds: List[np.ndarray],
        weights: List[float],
        member_milestones: Optional[List[List[int]]] = None,
        target_milestones: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Blends quantile predictions across constituent models into target milestones."""
        if not member_preds:
            raise ValueError("No member predictions provided for blending.")
        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr = np.maximum(0.0, w_arr)
        w_sum = float(np.sum(w_arr))
        w_norm = (
            w_arr / w_sum
            if w_sum > 0
            else np.ones(len(member_preds), dtype=np.float64) / len(member_preds)
        )

        if target_milestones is not None:
            t_ms = [int(m) for m in target_milestones]
        elif member_milestones is not None:
            all_ms = set()
            for ms in member_milestones:
                all_ms.update([int(m) for m in ms])
            t_ms = sorted(list(all_ms))
        else:
            t_ms = list(range(member_preds[0].shape[-2]))

        is_3d = member_preds[0].ndim == 3
        aligned_members: List[np.ndarray] = []
        for i, p in enumerate(member_preds):
            m_ms = (
                [int(m) for m in member_milestones[i]]
                if member_milestones is not None
                else t_ms
            )
            if m_ms == t_ms:
                aligned_members.append(p)
            else:
                if not is_3d:
                    H_t = len(t_ms)
                    Q = p.shape[-1]
                    aligned = np.zeros((H_t, Q), dtype=np.float64)
                    for q_i in range(Q):
                        aligned[:, q_i] = np.interp(t_ms, m_ms, p[:, q_i])
                    aligned_members.append(np.sort(aligned, axis=-1))
                else:
                    N, _, Q = p.shape
                    H_t = len(t_ms)
                    aligned = np.zeros((N, H_t, Q), dtype=np.float64)
                    for n_i in range(N):
                        for q_i in range(Q):
                            aligned[n_i, :, q_i] = np.interp(
                                t_ms, m_ms, p[n_i, :, q_i]
                            )
                    aligned_members.append(np.sort(aligned, axis=-1))

        stacked = np.stack(aligned_members, axis=0)
        w_shape = [len(w_norm)] + [1] * (stacked.ndim - 1)
        blended = np.sum(stacked * w_norm.reshape(w_shape), axis=0)
        blended = np.sort(blended, axis=-1)
        member_stds = np.std(stacked, axis=0)
        return blended, member_stds


logger = logging.getLogger(__name__)


def is_cuda_oom(exc: BaseException) -> bool:
    """Returns True if an exception represents a CUDA / driver out-of-memory error."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    accel_err = getattr(torch, "AcceleratorError", None)
    msg = str(exc).lower()
    if accel_err is not None and isinstance(exc, accel_err) and (
        "out of memory" in msg or "cudaerrormemoryallocation" in msg
    ):
        return True
    return (
        "cuda out of memory" in msg
        or "out of memory" in msg
        or "cudaerrormemoryallocation" in msg
    )


def _resolve_model_device(model: Any, fallback: torch.device) -> torch.device:
    """Returns the actual device of a PyTorch model's parameters/buffers, or fallback."""
    if isinstance(model, torch.nn.Module):
        try:
            param = next(model.parameters(), None)
            if param is not None:
                return param.device
            buf = next(model.buffers(), None)
            if buf is not None:
                return buf.device
        except Exception:
            pass
    return fallback


def _offload_screener_to_cpu(scr: Any) -> None:
    """Moves an evicted screener's model to CPU while keeping scr.device synchronized."""
    cpu_dev = torch.device("cpu")
    if hasattr(scr, "device"):
        scr.device = cpu_dev
    if hasattr(scr, "model") and scr.model is not None:
        scr.model = scr.model.to(cpu_dev)


def sync_screener_device(
    scr: Any, fallback: Optional[torch.device] = None
) -> Optional[torch.device]:
    """Synchronizes scr.device with scr.model's actual parameter/buffer device."""
    fb = getattr(scr, "device", None) or fallback or torch.device("cpu")
    if not isinstance(fb, torch.device):
        fb = torch.device(str(fb))
    actual_dev = _resolve_model_device(getattr(scr, "model", None), fb)
    if hasattr(scr, "device"):
        scr.device = actual_dev
    return actual_dev


def select_compute_device(pref: str = STOCK_APP_DEVICE) -> str:
    """Selects 'cuda' or 'cpu' respecting STOCK_APP_DEVICE and available free VRAM."""
    clean_pref = (pref or "auto").strip().lower()
    if clean_pref == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    if clean_pref == "cuda":
        return "cuda"
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 550 * 1024 * 1024:
            logger.info(
                "Free GPU VRAM is %.1f MiB (< 550 MiB); defaulting Stock_app inference to CPU.",
                free_bytes / (1024 * 1024),
            )
            return "cpu"
    except Exception as exc:
        if is_cuda_oom(exc):
            logger.info(
                "GPU VRAM exhausted during device probe (%s); defaulting Stock_app inference to CPU.",
                exc,
            )
            return "cpu"
    return "cuda"


def install_safe_meta_embedder_guard(
    model: torch.nn.Module,
    hp: Optional[Dict[str, Any]] = None,
    state_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> None:
    """Clamps out-of-vocabulary / expanded taxonomy metadata indices before nn.Embedding lookup.

    Prevents CUDA ScatterGatherKernel out-of-bounds assertions and untrained-row lookups when
    ML_stock's universe or asset-class taxonomy expands beyond an existing checkpoint's tables.
    """
    hp_dict = hp or {}
    sd = state_dict or {}
    tv = hp_dict.get("ticker_vocab")
    max_trained_ticker = (
        (max(int(v) for v in tv.values()) + 1)
        if isinstance(tv, dict) and len(tv) > 1
        else None
    )

    for prefix, mod in model.named_modules():
        if not (
            hasattr(mod, "ticker_embed")
            and hasattr(mod, "sector_embed")
            and hasattr(mod, "universe_embed")
            and hasattr(mod, "is_index_embed")
        ):
            continue
        if getattr(mod, "_safe_bounds_guarded", False):
            continue

        key_prefix = f"{prefix}." if prefix else ""
        n_ticker = int(mod.ticker_embed.num_embeddings)
        if max_trained_ticker is not None:
            n_ticker = min(n_ticker, max_trained_ticker)
        t_key = f"{key_prefix}ticker_embed.weight"
        if t_key in sd:
            n_ticker = min(n_ticker, int(sd[t_key].shape[0]))

        n_sector = int(mod.sector_embed.num_embeddings)
        s_key = f"{key_prefix}sector_embed.weight"
        if s_key in sd:
            n_sector = min(n_sector, int(sd[s_key].shape[0]))

        n_universe = int(mod.universe_embed.num_embeddings)
        u_key = f"{key_prefix}universe_embed.weight"
        if u_key in sd:
            n_universe = min(n_universe, int(sd[u_key].shape[0]))

        n_asset = int(mod.is_index_embed.num_embeddings)
        i_key = f"{key_prefix}is_index_embed.weight"
        if i_key in sd:
            n_asset = min(n_asset, int(sd[i_key].shape[0]))

        orig_forward = mod.forward
        uni_fallback = 8 if n_universe > 8 else 0
        asset_fallback = 1 if n_asset >= 2 else 0

        def _make_safe_forward(
            _orig: Any,
            _nt: int,
            _ns: int,
            _nu: int,
            _na: int,
            _ufb: int,
            _afb: int,
        ) -> Any:
            def _safe_forward(
                ticker_idx: torch.Tensor,
                sector_idx: torch.Tensor,
                universe_idx: torch.Tensor,
                is_index: torch.Tensor,
            ) -> torch.Tensor:
                t_safe = torch.where(
                    (ticker_idx < 0) | (ticker_idx >= _nt),
                    torch.zeros_like(ticker_idx),
                    ticker_idx,
                )
                s_safe = torch.where(
                    (sector_idx < 0) | (sector_idx >= _ns),
                    torch.zeros_like(sector_idx),
                    sector_idx,
                )
                u_safe = torch.where(
                    universe_idx < 0,
                    torch.zeros_like(universe_idx),
                    torch.where(
                        universe_idx >= _nu,
                        torch.full_like(universe_idx, _ufb),
                        universe_idx,
                    ),
                )
                i_safe = torch.where(
                    is_index < 0,
                    torch.zeros_like(is_index),
                    torch.where(
                        is_index >= _na,
                        torch.full_like(is_index, _afb),
                        is_index,
                    ),
                )
                return _orig(t_safe, s_safe, u_safe, i_safe)

            return _safe_forward

        mod.forward = _make_safe_forward(  # type: ignore[method-assign]
            orig_forward,
            n_ticker,
            n_sector,
            n_universe,
            n_asset,
            uni_fallback,
            asset_fallback,
        )
        mod._safe_bounds_guarded = True  # type: ignore[attr-defined]


class InferenceEngine:
    """Manages neural network inference, device allocation, and screener instances."""

    def __init__(
        self,
        registry: Any,
        market_data: Any,
        device_pref: str = STOCK_APP_DEVICE,
        max_gpu_models: int = STOCK_APP_MAX_GPU_MODELS,
        data_dir: Optional[Path] = None,
        config_dir: Optional[Path] = None,
    ) -> None:
        self.registry = registry
        self.market_data = market_data
        self.data_dir: Path = (data_dir or getattr(market_data, "data_dir", ML_STOCK_DATA_DIR)).resolve()
        self.config_dir: Path = (config_dir or getattr(market_data, "config_dir", ML_STOCK_CONFIG_DIR)).resolve()

        self.device_name: str = select_compute_device(device_pref)
        self.device: torch.device = torch.device(self.device_name)
        self.max_models: int = max(1, int(max_gpu_models))

        self.lock = threading.RLock()
        self.inference_lock = threading.RLock()
        self._screeners: OrderedDict[str, Tuple[MarketScreener, float]] = OrderedDict()

    def switch_to_cpu_on_oom(self) -> None:
        """Switches engine and any cached screeners to CPU after a CUDA OOM error."""
        logger.warning("CUDA out of memory encountered; switching Stock_app inference to CPU.")
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        self.device_name = "cpu"
        self.device = torch.device("cpu")
        with self.lock:
            for key, (scr, mtime) in list(self._screeners.items()):
                try:
                    _offload_screener_to_cpu(scr)
                    scr.model.eval()
                    self._screeners[key] = (scr, mtime)
                except Exception:
                    self._screeners.pop(key, None)

    def evict_path(self, ckpt_path: Path) -> None:
        """Evicts a checkpoint from the LRU cache."""
        with self.inference_lock, self.lock:
            keys = [
                k for k in self._screeners
                if k in (str(ckpt_path.resolve()), str(ckpt_path))
            ]
            for k in keys:
                scr, _ = self._screeners.pop(k)
                try:
                    _offload_screener_to_cpu(scr)
                    del scr
                except Exception:
                    pass
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    def trim_gpu_cache_for_backtest(
        self,
        keep_path: Optional[Path] = None,
        min_free_mb: int = 1500,
        force: bool = False,
    ) -> int:
        """Offloads idle cached GPU screeners to CPU when free VRAM is below min_free_mb."""
        if not torch.cuda.is_available():
            return 0
        if not force:
            try:
                free_bytes, _ = torch.cuda.mem_get_info()
                if free_bytes >= int(min_free_mb) * 1024 * 1024:
                    return 0
            except Exception:
                return 0

        keep_keys = set()
        if keep_path is not None:
            try:
                keep_keys.add(str(keep_path.resolve()))
            except Exception:
                pass
            keep_keys.add(str(keep_path))

        offloaded = 0
        with self.inference_lock, self.lock:
            for k in list(self._screeners.keys()):
                if k in keep_keys:
                    continue
                scr, _ = self._screeners.pop(k)
                try:
                    _offload_screener_to_cpu(scr)
                    del scr
                    offloaded += 1
                except Exception:
                    pass
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        if offloaded > 0:
            logger.info(
                "Trimmed %d idle cached model(s) from GPU VRAM prior to backtest.",
                offloaded,
            )
        return offloaded

    def get_screener_for_path(self, ckpt_path: Path) -> MarketScreener:
        """Lazily loads or retrieves cached MarketScreener for a specific checkpoint file."""
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found at {ckpt_path}")
        mtime = ckpt_path.stat().st_mtime
        key = str(ckpt_path.resolve())

        with self.lock:
            if key in self._screeners:
                scr, cached_mtime = self._screeners[key]
                if cached_mtime == mtime:
                    actual_dev = _resolve_model_device(getattr(scr, "model", None), scr.device)
                    if actual_dev.type == self.device.type:
                        scr.device = actual_dev
                        self._screeners.move_to_end(key)
                        return scr

        with self.inference_lock, self.lock:
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Model checkpoint not found at {ckpt_path}")
            mtime = ckpt_path.stat().st_mtime
            if key in self._screeners:
                scr, cached_mtime = self._screeners[key]
                if cached_mtime == mtime:
                    if hasattr(scr, "model") and scr.model is not None:
                        try:
                            scr.model = scr.model.to(self.device)
                        except Exception as move_exc:
                            if is_cuda_oom(move_exc):
                                logger.warning(
                                    "Low GPU VRAM while restoring cached model %s; keeping on CPU for now.",
                                    ckpt_path.name,
                                )
                                _offload_screener_to_cpu(scr)
                                try:
                                    torch.cuda.empty_cache()
                                except Exception:
                                    pass
                            else:
                                raise
                    scr.device = _resolve_model_device(getattr(scr, "model", None), self.device)
                    self._screeners.move_to_end(key)
                    return scr

            # Evict oldest entry if capacity reached
            while len(self._screeners) >= self.max_models:
                old_key, (old_scr, _) = self._screeners.popitem(last=False)
                try:
                    _offload_screener_to_cpu(old_scr)
                    del old_scr
                except Exception:
                    pass
                if torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass

            logger.info("Loading ML_stock model from %s on %s...", ckpt_path, self.device_name)
            try:
                screener = MarketScreener(
                    checkpoint_path=ckpt_path,
                    data_dir=self.data_dir,
                    config_dir=self.config_dir,
                    device_name=self.device_name,
                )
                ckpt_sd: Optional[Dict[str, torch.Tensor]] = None
                if (
                    not getattr(screener, "is_dual", False)
                    and load_model_from_checkpoint is not None
                ):
                    try:
                        canonical_model, ckpt_payload = load_model_from_checkpoint(
                            ckpt_path, screener.device, strict=False
                        )
                        screener.model = canonical_model
                        if isinstance(ckpt_payload, dict):
                            ckpt_sd = ckpt_payload.get("model_state_dict")
                    except Exception as model_exc:
                        logger.debug(
                            "Fallback to MarketScreener model loader: %s",
                            model_exc,
                        )
                install_safe_meta_embedder_guard(
                    screener.model, hp=screener.hp, state_dict=ckpt_sd
                )
                if not getattr(screener, "milestones", None):
                    screener.milestones = [
                        int(m) for m in (screener.hp.get("milestones") or [1, 2])
                    ]
            except Exception as exc:
                if is_cuda_oom(exc) and self.device_name != "cpu":
                    self.switch_to_cpu_on_oom()
                    screener = MarketScreener(
                        checkpoint_path=ckpt_path,
                        data_dir=self.data_dir,
                        config_dir=self.config_dir,
                        device_name="cpu",
                    )
                    ckpt_sd = None
                    if (
                        not getattr(screener, "is_dual", False)
                        and load_model_from_checkpoint is not None
                    ):
                        try:
                            canonical_model, ckpt_payload = load_model_from_checkpoint(
                                ckpt_path, screener.device, strict=False
                            )
                            screener.model = canonical_model
                            if isinstance(ckpt_payload, dict):
                                ckpt_sd = ckpt_payload.get("model_state_dict")
                        except Exception:
                            pass
                    install_safe_meta_embedder_guard(
                        screener.model, hp=screener.hp, state_dict=ckpt_sd
                    )
                    if not getattr(screener, "milestones", None):
                        screener.milestones = [
                            int(m) for m in (screener.hp.get("milestones") or [1, 2])
                        ]
                else:
                    raise

            self._screeners[key] = (screener, mtime)
            return screener

    def resolve_screener_and_run_id(
        self,
        model_run: Optional[str] = None,
        active_run_id: str = "default",
    ) -> Tuple[MarketScreener, Path, str]:
        """Resolves screener, checkpoint path, and run_id given an optional model_run override."""
        target_run_id = (model_run or "").strip()
        if not target_run_id or target_run_id in ("active", ""):
            target_run_id = active_run_id
            target_path = self.registry.resolve_checkpoint_path(active_run_id)
        elif target_run_id in ("default", "root"):
            target_run_id = "default"
            target_path = self.registry.default_checkpoint.resolve()
        else:
            target_path = self.registry.resolve_checkpoint_path(target_run_id)

        if not target_path.exists():
            raise FileNotFoundError(f"Model checkpoint '{target_run_id}' not found at {target_path}")

        screener = self.get_screener_for_path(target_path)
        return screener, target_path, target_run_id

    def _prepare_dual_context(
        self,
        sym: str,
        df_1d: pd.DataFrame,
        df_1h: pd.DataFrame,
        screener: MarketScreener,
    ) -> Tuple[Dict[str, Any], List[Tuple[str, Dict[str, Any]]], str]:
        """Loads and extracts dual-resolution features and market context pool for a ticker."""
        macro_anchors = [
            "SPY", "QQQ", "IWM", "DIA", "TLT", "IEF", "HYG",
            "EURUSD=X", "JPY=X", "GC=F", "BZ=F", "^VIX",
            "^GSPC", "^FTSE", "^GDAXI", "^N225",
        ]
        stored_1d = set(self.market_data.loader.list_stored_tickers(interval="1d"))
        stored_1h = set(self.market_data.loader.list_stored_tickers(interval="1h"))
        cached_both = stored_1d.intersection(stored_1h)
        mkt_ctx_size = int(screener.hp.get("market_context_size", 64))

        anchor_cands = [s for s in macro_anchors if s in cached_both and s != sym]
        rng = np.random.default_rng(42)
        rem_cands = [s for s in sorted(list(cached_both)) if s not in anchor_cands and s != sym]
        shuffled_rem = rng.permutation(rem_cands).tolist() if rem_cands else []
        cand_syms = (anchor_cands + shuffled_rem)[:max(mkt_ctx_size * 2, 64)]

        lookback_d = screener.lookback_daily
        lookback_h = screener.lookback_hourly
        min_1d = lookback_d + 50
        min_1h = lookback_h + 100

        raw_1d_dict = {sym: df_1d}
        raw_1h_dict = {sym: df_1h}

        for c_sym in cand_syms:
            try:
                d_c = self.market_data.loader.load(c_sym, interval="1d", auto_fetch=False)
                h_c = self.market_data.loader.load(c_sym, interval="1h", auto_fetch=False)
                if not d_c.empty and not h_c.empty and len(d_c) >= lookback_d and len(h_c) >= lookback_h:
                    raw_1d_dict[c_sym] = d_c.iloc[-max(250, min_1d):] if len(d_c) > max(250, min_1d) else d_c
                    raw_1h_dict[c_sym] = h_c.iloc[-max(500, min_1h):] if len(h_c) > max(500, min_1h) else h_c
            except Exception:
                pass

        meta_reg = StockMetadataRegistry(
            config_dir=self.config_dir, ticker_vocab=screener.hp.get("ticker_vocab")
        )
        fe_daily = FeatureExtractor(feature_cols=screener.daily_feature_cols)
        feat_1d_dict = fe_daily.transform_universe(raw_1d_dict, include_targets=False, meta_registry=meta_reg)

        fe_hourly = HourlyFeatureExtractor(feature_cols=screener.hourly_feature_cols, milestones=screener.milestones)
        feat_1h_dict = fe_hourly.transform_universe(raw_1h_dict, daily_dfs=raw_1d_dict, include_targets=False, meta_registry=meta_reg)

        target_window = extract_latest_dual_window(
            feat_1d_dict[sym],
            feat_1h_dict[sym],
            daily_feature_cols=screener.daily_feature_cols,
            hourly_feature_cols=screener.hourly_feature_cols,
            lookback_daily=lookback_d,
            lookback_hourly=lookback_h,
        )

        context_pool: List[Tuple[str, Dict[str, Any]]] = []
        for c_sym in cand_syms:
            if c_sym in feat_1d_dict and c_sym in feat_1h_dict:
                try:
                    w = extract_latest_dual_window(
                        feat_1d_dict[c_sym],
                        feat_1h_dict[c_sym],
                        daily_feature_cols=screener.daily_feature_cols,
                        hourly_feature_cols=screener.hourly_feature_cols,
                        lookback_daily=lookback_d,
                        lookback_hourly=lookback_h,
                    )
                    context_pool.append((c_sym, w))
                except Exception:
                    continue

        sched = fe_hourly._get_ticker_schedule(sym)
        exchange_tz = sched.get("exchange_tz", "America/New_York")
        return target_window, context_pool, exchange_tz

    def _execute_dual_forward(
        self,
        model: torch.nn.Module,
        sym: str,
        target_window: Dict[str, Any],
        context_pool: List[Tuple[str, Dict[str, Any]]],
        market_context_size: int,
        lookback_daily: int,
        lookback_hourly: int,
        daily_feature_cols: List[str],
        hourly_feature_cols: List[str],
        meta_registry: StockMetadataRegistry,
        use_meta: bool,
        device: torch.device,
        num_samples: int = 1,
        mc_dropout: bool = False,
        market_resampling: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Runs single-query dual-resolution forward passes under inference lock."""
        all_pool_candidates = [(sym, target_window)] + context_pool
        newest_bar_end_utc = max(w["bar_end_utc"] for _, w in all_pool_candidates)
        n_take = min(market_context_size - 1, len(context_pool))
        rng = np.random.default_rng(42)

        def _forward_passes(dev: torch.device) -> List[np.ndarray]:
            sample_runs: List[np.ndarray] = []
            if mc_dropout:
                enable_mc_dropout(model)
            else:
                model.eval()

            try:
                with torch.no_grad():
                    for _ in range(num_samples):
                        if num_samples > 1 and market_resampling and len(context_pool) > n_take:
                            sampled_idx = rng.choice(len(context_pool), size=n_take, replace=False)
                            market_sub = [context_pool[i] for i in sampled_idx]
                        else:
                            market_sub = context_pool[:n_take]

                        market_items = [(sym, target_window)] + market_sub
                        actual_k = len(market_items)
                        pad_count = max(0, market_context_size - actual_k)

                        x_d_list = [item[1]["x_daily"] for item in market_items]
                        x_h_list = [item[1]["x_hourly"] for item in market_items]
                        sess_list = [
                            torch.tensor([
                                item[1]["session"][0],
                                item[1]["session"][1],
                                item[1]["rem_session_frac"],
                                1.0 if (newest_bar_end_utc - item[1]["bar_end_utc"] <= 3600) else 0.0,
                            ], dtype=torch.float32)
                            for item in market_items
                        ]

                        dummy_d = torch.zeros(lookback_daily, len(daily_feature_cols), dtype=torch.float32)
                        dummy_h = torch.zeros(lookback_hourly, len(hourly_feature_cols), dtype=torch.float32)
                        dummy_sess = torch.zeros(4, dtype=torch.float32)

                        for _ in range(pad_count):
                            x_d_list.append(dummy_d)
                            x_h_list.append(dummy_h)
                            sess_list.append(dummy_sess)

                        x_m_d = torch.stack(x_d_list, dim=0).unsqueeze(0).to(dev)
                        x_m_h = torch.stack(x_h_list, dim=0).unsqueeze(0).to(dev)
                        sess_m = torch.stack(sess_list, dim=0).unsqueeze(0).to(dev)

                        mask_t = None
                        if pad_count > 0:
                            mask_np = np.zeros(market_context_size, dtype=bool)
                            mask_np[actual_k:] = True
                            mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(dev)

                        meta_m_t = None
                        meta_q_t = None
                        if use_meta and getattr(model, "meta_embedder", None) is not None:
                            vocab_size = model.meta_embedder.ticker_embed.num_embeddings
                            m_meta_list = []
                            for item in market_items:
                                t_idx, s_idx, u_idx, i_idx = meta_registry.get_metadata_indices(item[0])
                                m_meta_list.append((t_idx if t_idx < vocab_size else 0, s_idx, u_idx, i_idx))
                            for _ in range(pad_count):
                                m_meta_list.append((0, 0, 0, 0))
                            meta_m_t = torch.tensor([m_meta_list], dtype=torch.long, device=dev)

                            t_idx, s_idx, u_idx, i_idx = meta_registry.get_metadata_indices(sym)
                            meta_q_t = torch.tensor([[(t_idx if t_idx < vocab_size else 0, s_idx, u_idx, i_idx)]], dtype=torch.long, device=dev)

                        h_market = model.encode_market(
                            x_market_daily=x_m_d,
                            x_market_hourly=x_m_h,
                            session_market=sess_m,
                            key_padding_mask=mask_t,
                            meta_market=meta_m_t,
                        )

                        x_q_d = target_window["x_daily"].unsqueeze(0).unsqueeze(0).to(dev)
                        x_q_h = target_window["x_hourly"].unsqueeze(0).unsqueeze(0).to(dev)
                        sess_q = torch.tensor([
                            [[target_window["session"][0], target_window["session"][1], target_window["rem_session_frac"], 1.0]]
                        ], dtype=torch.float32, device=dev)
                        rem_frac_q = torch.tensor([[target_window["rem_session_frac"]]], dtype=torch.float32, device=dev)

                        preds = model.forward_with_market_state(
                            x_queries_daily=x_q_d,
                            x_queries_hourly=x_q_h,
                            h_market=h_market,
                            session_queries=sess_q,
                            rem_session_frac=rem_frac_q,
                            key_padding_mask=mask_t,
                            meta_queries=meta_q_t,
                        )
                        sample_runs.append(preds.squeeze(0).squeeze(0).cpu().numpy())
            finally:
                model.eval()
            return sample_runs

        with self.inference_lock:
            exec_dev = _resolve_model_device(model, device)
            try:
                runs = _forward_passes(exec_dev)
            except Exception as exc:
                if is_cuda_oom(exc) and exec_dev.type != "cpu":
                    self.switch_to_cpu_on_oom()
                    model.to(self.device)
                    runs = _forward_passes(self.device)
                else:
                    raise

        stacked = np.stack(runs, axis=0)
        pred_returns = np.mean(stacked, axis=0)
        sample_std = np.std(stacked, axis=0) if num_samples > 1 else np.zeros_like(pred_returns)
        return pred_returns, sample_std

    def _execute_daily_forward(
        self,
        screener: MarketScreener,
        sym: str,
        eval_df: pd.DataFrame,
        num_samples: int = 1,
        mc_dropout: bool = False,
        market_resampling: bool = True,
        as_of_date: Optional[str] = None,
        interval: str = "1d",
    ) -> Tuple[np.ndarray, np.ndarray, str, float, Optional[str]]:
        """Runs standard daily forward passes returning predicted returns, std, and anchor metadata."""
        model = screener.model
        hp = screener.hp
        lookback = screener.lookback
        is_market_query = isinstance(model, MarketQueryPatchTST)
        market_context_size = int(hp.get("market_context_size", 64))

        feat_df, market_pool = self.market_data.prepare_target_features(
            ticker=sym,
            eval_df=eval_df,
            feature_cols=screener.feature_cols,
            lookback=lookback,
            is_market_query=is_market_query,
            market_context_size=market_context_size,
            as_of_date=as_of_date,
            interval=interval,
        )

        clean_df = feat_df.dropna(subset=screener.feature_cols)
        if len(clean_df) < lookback:
            raise ValueError(
                f"Insufficient clean history for {sym} (need {lookback} bars, got {len(clean_df)})."
            )

        window_df = clean_df.iloc[-lookback:]
        x_np = window_df[screener.feature_cols].values.astype(np.float32)
        anchor_date = to_yyyy_mm_dd(window_df.index[-1])
        anchor_ts = (
            to_iso_timestamp(window_df.index[-1]) if interval != "1d" else None
        )
        anchor_close = float(window_df["raw_close"].iloc[-1])

        use_meta = bool(hp.get("use_metadata", False))
        meta_registry = StockMetadataRegistry(
            config_dir=self.config_dir, ticker_vocab=hp.get("ticker_vocab")
        )

        num_samples = max(1, int(num_samples))
        rng = np.random.default_rng(42)

        def _forward_passes(dev: torch.device) -> List[np.ndarray]:
            runs: List[np.ndarray] = []
            x_t = torch.from_numpy(x_np).unsqueeze(0).to(dev)
            if mc_dropout:
                enable_mc_dropout(model)
            else:
                model.eval()
            try:
                with torch.no_grad():
                    for _ in range(num_samples):
                        if is_market_query and len(market_pool) >= 4:
                            n_take = min(market_context_size - 1, len(market_pool))
                            if (
                                num_samples > 1
                                and market_resampling
                                and len(market_pool) > n_take
                            ):
                                idx_sel = rng.choice(
                                    len(market_pool), size=n_take, replace=False
                                )
                                sub_pool = [market_pool[i] for i in idx_sel]
                            else:
                                sub_pool = market_pool[:n_take]

                            full_tuples = [(sym, x_np)] + sub_pool
                            actual_n = len(full_tuples)
                            pad_count = max(0, market_context_size - actual_n)

                            m_arrs = [item[1] for item in full_tuples]
                            for _ in range(pad_count):
                                m_arrs.append(np.zeros_like(x_np))

                            m_stack = np.stack(m_arrs, axis=0)
                            x_m = torch.from_numpy(m_stack).unsqueeze(0).to(dev)

                            mask_t = None
                            if pad_count > 0:
                                mask_np = np.zeros(market_context_size, dtype=bool)
                                mask_np[actual_n:] = True
                                mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(dev)

                            meta_m_t = None
                            meta_q_t = None
                            if use_meta:
                                m_meta = [
                                    meta_registry.get_metadata_indices(item[0])
                                    for item in full_tuples
                                ]
                                for _ in range(pad_count):
                                    m_meta.append((0, 0, 0, 0))
                                meta_m_t = torch.tensor(
                                    [m_meta], dtype=torch.long, device=dev
                                )
                                meta_q_t = torch.tensor(
                                    [[meta_registry.get_metadata_indices(sym)]],
                                    dtype=torch.long,
                                    device=dev,
                                )

                            h_m = model.encode_market(
                                x_m, key_padding_mask=mask_t, meta_market=meta_m_t
                            )
                            preds = model.forward_with_market_state(
                                x_t.unsqueeze(1),
                                h_market=h_m,
                                key_padding_mask=mask_t,
                                meta_queries=meta_q_t,
                            ).squeeze(1)
                        else:
                            preds = model(x_t)

                        runs.append(preds.squeeze(0).cpu().numpy())
            finally:
                model.eval()
            return runs

        with self.inference_lock:
            exec_dev = sync_screener_device(screener, self.device) or self.device
            try:
                sample_runs = _forward_passes(exec_dev)
            except Exception as exc:
                if is_cuda_oom(exc) and exec_dev.type != "cpu":
                    self.switch_to_cpu_on_oom()
                    screener.device = self.device
                    model.to(self.device)
                    sample_runs = _forward_passes(self.device)
                else:
                    raise

        stacked = np.stack(sample_runs, axis=0)
        pred_returns = np.mean(stacked, axis=0)
        sample_std = (
            np.std(stacked, axis=0) if num_samples > 1 else np.zeros_like(pred_returns)
        )
        return pred_returns, sample_std, anchor_date, anchor_close, anchor_ts

    def _run_dual_prediction(
        self,
        screener: MarketScreener,
        used_path: Path,
        used_run_id: str,
        db: Any,
        sym: str,
        num_samples: int = 1,
        mc_dropout: bool = False,
        market_resampling: bool = True,
        refresh_data: bool = False,
    ) -> Dict[str, Any]:
        """Runs dual-resolution PatchTST forecast."""
        if refresh_data:
            self.market_data.loader.fetch_and_save(ticker=sym, interval="1d")
            self.market_data.loader.fetch_and_save(ticker=sym, interval="1h")
            self.market_data.invalidate_caches()

        df_1d = self.market_data.loader.load(ticker=sym, interval="1d", auto_fetch=True)
        df_1h = self.market_data.loader.load(ticker=sym, interval="1h", auto_fetch=True)
        if df_1d.empty:
            raise ValueError(f"No historical daily data available for '{sym}'.")
        if df_1h.empty:
            raise ValueError(f"No historical hourly data available for '{sym}'.")

        target_window, context_pool, exchange_tz = self._prepare_dual_context(
            sym, df_1d, df_1h, screener
        )
        pred_returns, sample_std = self._execute_dual_forward(
            screener.model,
            sym,
            target_window,
            context_pool,
            int(screener.hp.get("market_context_size", 64)),
            screener.lookback_daily,
            screener.lookback_hourly,
            screener.daily_feature_cols,
            screener.hourly_feature_cols,
            StockMetadataRegistry(
                config_dir=self.config_dir, ticker_vocab=screener.hp.get("ticker_vocab")
            ),
            bool(screener.hp.get("use_metadata", False)),
            screener.device,
            num_samples=num_samples,
            mc_dropout=mc_dropout,
            market_resampling=market_resampling,
        )

        rem_session_frac = float(target_window["rem_session_frac"])
        bar_end_sec = int(target_window["bar_end_utc"])
        dt_utc = datetime.fromtimestamp(bar_end_sec, tz=timezone.utc)
        anchor_date = to_yyyy_mm_dd(dt_utc)
        anchor_ts = to_iso_timestamp(dt_utc)
        anchor_close = float(target_window["last_close"])

        if rem_session_frac <= 0.0 and 0 in screener.milestones:
            idx_0 = screener.milestones.index(0)
            pred_returns[idx_0] = 0.0
            sample_std[idx_0] = 0.0

        session_info = {
            "exchange_tz": exchange_tz,
            "bar_end_utc": bar_end_sec,
            "rem_session_frac": rem_session_frac,
        }

        cone, summary = build_cone_and_summary(
            anchor_date=anchor_date,
            anchor_close=anchor_close,
            milestones=screener.milestones,
            quantiles=screener.quantiles,
            pred_cum_returns=pred_returns,
            sample_std=sample_std,
            horizon_unit="d",
            anchor_timestamp=anchor_ts,
        )
        cone["session_info"] = session_info
        summary["session_info"] = session_info

        info = self.market_data.get_ticker_info(sym)
        saved = db.save_prediction(
            ticker=sym,
            name=info["name"],
            sector=info["sector"],
            universe=info["universe"],
            is_index=info["is_index"],
            anchor_date=anchor_date,
            anchor_close=anchor_close,
            source="manual",
            model_type="dual_market_query",
            checkpoint_path=str(used_path),
            run_id=used_run_id,
            lookback=screener.lookback_daily,
            num_samples=num_samples,
            mc_dropout=mc_dropout,
            market_resampling=market_resampling,
            milestones=screener.milestones,
            quantiles=screener.quantiles,
            cone=cone,
            summary=summary,
            resolution="dual_1d_1h",
            horizon_unit="d",
            anchor_timestamp=anchor_ts,
        )
        return enrich_prediction_with_realized(saved, df_1d)

    def _run_ensemble_prediction(
        self,
        db: Any,
        sym: str,
        ensemble_members: List[Dict[str, Any]],
        ens_config_id: str,
        as_of_date: Optional[str] = None,
        num_samples: int = 1,
        mc_dropout: bool = False,
        market_resampling: bool = True,
        refresh_data: bool = False,
        active_run_id: str = "default",
        interval: str = "1d",
    ) -> Dict[str, Any]:
        """Runs multi-model ensemble forecast with resolution alignment and quantile blending."""
        if not ensemble_members:
            raise ValueError(f"Ensemble '{ens_config_id}' has no members.")

        def _ms_of(s: Any) -> List[int]:
            return [int(m) for m in (getattr(s, "milestones", None) or s.hp.get("milestones") or [1, 2])]

        member_specs: List[Dict[str, Any]] = []
        for m in ensemble_members:
            m_id = m.get("run_id") or m.get("checkpoint_path")
            w = float(m.get("weight", 1.0))
            scr_meta, pth, rid = self.resolve_screener_and_run_id(
                m_id, active_run_id=active_run_id
            )
            scr_ms = _ms_of(scr_meta)
            member_specs.append(
                {
                    "m_id": m_id,
                    "path": pth,
                    "run_id": rid,
                    "weight": w,
                    "is_dual": bool(getattr(scr_meta, "is_dual", False)),
                    "milestones": scr_ms,
                    "quantiles": [float(q) for q in scr_meta.quantiles],
                    "is_leg_2d": scr_ms == [1, 2] and scr_meta.hp.get("milestones") is None,
                }
            )

        has_dual = any(spec["is_dual"] for spec in member_specs)

        if refresh_data:
            self.market_data.loader.fetch_and_save(ticker=sym, interval="1d")
            if has_dual:
                self.market_data.loader.fetch_and_save(ticker=sym, interval="1h")
            self.market_data.invalidate_caches()

        df_1d = self.market_data.loader.load(ticker=sym, interval="1d", auto_fetch=True)
        if df_1d.empty:
            raise ValueError(f"No historical daily data available for '{sym}'.")

        target_window = None
        context_pool = None
        exchange_tz = "America/New_York"
        rem_session_frac = 0.0
        live_hourly_close = float(df_1d["Close"].dropna().iloc[-1])
        session_ymd = to_yyyy_mm_dd(df_1d.index[-1]).replace("-", "")
        bar_end_sec = int(df_1d.index[-1].timestamp()) if hasattr(df_1d.index[-1], "timestamp") else 0

        if has_dual:
            df_1h = self.market_data.loader.load(ticker=sym, interval="1h", auto_fetch=True)
            if not df_1h.empty:
                dual_spec = next(spec for spec in member_specs if spec["is_dual"])
                dual_scr, _, _ = self.resolve_screener_and_run_id(
                    dual_spec["m_id"], active_run_id=active_run_id
                )
                target_window, context_pool, exchange_tz = self._prepare_dual_context(
                    sym, df_1d, df_1h, dual_scr
                )
                rem_session_frac = float(target_window["rem_session_frac"])
                live_hourly_close = float(target_window["last_close"])
                session_ymd = str(target_window["session_ymd"])
                bar_end_sec = int(target_window["bar_end_utc"])

        target_milestones = sorted(
            list(set().union(*[spec["milestones"] for spec in member_specs]))
        )
        if has_dual and rem_session_frac > 0.0 and 0 not in target_milestones:
            target_milestones = [0] + target_milestones

        quantiles = list(member_specs[0]["quantiles"])

        aligned_member_preds: List[np.ndarray] = []
        member_milestones_list: List[List[int]] = []
        weights_list = [spec["weight"] for spec in member_specs]

        for spec in member_specs:
            scr, _, _ = self.resolve_screener_and_run_id(
                spec["m_id"], active_run_id=active_run_id
            )
            scr_ms = _ms_of(scr)
            if getattr(scr, "is_dual", False) and target_window is not None and context_pool is not None:
                p_ret, _ = self._execute_dual_forward(
                    scr.model,
                    sym,
                    target_window,
                    context_pool,
                    int(scr.hp.get("market_context_size", 64)),
                    scr.lookback_daily,
                    scr.lookback_hourly,
                    scr.daily_feature_cols,
                    scr.hourly_feature_cols,
                    StockMetadataRegistry(
                        config_dir=self.config_dir,
                        ticker_vocab=scr.hp.get("ticker_vocab"),
                    ),
                    bool(scr.hp.get("use_metadata", False)),
                    scr.device,
                    num_samples=num_samples,
                    mc_dropout=mc_dropout,
                    market_resampling=market_resampling,
                )
                if rem_session_frac <= 0.0 and 0 in scr_ms:
                    idx_0 = scr_ms.index(0)
                    p_ret[idx_0] = 0.0
                aligned_member_preds.append(p_ret)
                member_milestones_list.append(scr_ms)
            else:
                is_leg_2d = scr_ms == [1, 2] and scr.hp.get("milestones") is None
                if has_dual and rem_session_frac > 0.0:
                    dates_ymd = [
                        to_yyyy_mm_dd(ts).replace("-", "") for ts in df_1d.index
                    ]
                    mask_completed = [d < session_ymd for d in dates_ymd]
                    df_1d_completed = df_1d[mask_completed]
                    if df_1d_completed.empty:
                        df_1d_completed = (
                            df_1d.iloc[:-1] if len(df_1d) > 1 else df_1d
                        )
                    prior_close = float(df_1d_completed["Close"].dropna().iloc[-1])
                    p_ret, _, _, _, _ = self._execute_daily_forward(
                        scr,
                        sym,
                        df_1d_completed,
                        num_samples=num_samples,
                        mc_dropout=mc_dropout,
                        market_resampling=market_resampling,
                        as_of_date=as_of_date,
                    )
                    if is_leg_2d and p_ret.shape[0] >= 2:
                        p_ret = p_ret.copy()
                        p_ret[1] = p_ret[0] + p_ret[1]
                    realigned_ret = realign_daily_to_intraday_anchor(
                        daily_preds=p_ret,
                        daily_milestones=scr_ms,
                        prior_daily_close=prior_close,
                        live_hourly_close=live_hourly_close,
                        target_eod_milestones=target_milestones,
                    )
                    aligned_member_preds.append(realigned_ret)
                    member_milestones_list.append(target_milestones)
                else:
                    p_ret, _, _, _, _ = self._execute_daily_forward(
                        scr,
                        sym,
                        df_1d,
                        num_samples=num_samples,
                        mc_dropout=mc_dropout,
                        market_resampling=market_resampling,
                        as_of_date=as_of_date,
                    )
                    if is_leg_2d and p_ret.shape[0] >= 2:
                        p_ret = p_ret.copy()
                        p_ret[1] = p_ret[0] + p_ret[1]
                    aligned_member_preds.append(p_ret)
                    member_milestones_list.append(scr_ms)

        blended_returns, member_stds = blend_aligned_quantiles(
            member_preds=aligned_member_preds,
            weights=weights_list,
            member_milestones=member_milestones_list,
            target_milestones=target_milestones,
        )

        primary_h_idx = (
            target_milestones.index(1) if 1 in target_milestones else 0
        )
        q50_idx = len(quantiles) // 2
        m_returns = []
        for p, ms in zip(aligned_member_preds, member_milestones_list):
            if ms == target_milestones:
                m_returns.append(float(p[primary_h_idx, q50_idx]))
            else:
                m_returns.append(
                    float(np.interp(target_milestones[primary_h_idx], ms, p[:, q50_idx]))
                )

        blended_val = float(blended_returns[primary_h_idx, q50_idx])
        b_sign = 1 if blended_val >= 0 else -1
        agreements = [
            1.0 if (1 if r >= 0 else -1) == b_sign else 0.0 for r in m_returns
        ]
        ensemble_sign_agreement = round(float(np.mean(agreements)), 4)
        ensemble_median_std = round(float(np.std(m_returns)), 6)

        if has_dual and rem_session_frac > 0.0:
            dt_utc = datetime.fromtimestamp(bar_end_sec, tz=timezone.utc)
            anchor_date = to_yyyy_mm_dd(dt_utc)
            anchor_ts = to_iso_timestamp(dt_utc)
            anchor_close = live_hourly_close
        else:
            anchor_close = float(df_1d["Close"].dropna().iloc[-1])
            anchor_date = to_yyyy_mm_dd(df_1d.index[-1])
            anchor_ts = None

        member_stds_2d = (
            np.repeat(member_stds[:, None], len(quantiles), axis=-1)
            if member_stds.ndim == 1
            else member_stds
        )
        cone, summary = build_cone_and_summary(
            anchor_date=anchor_date,
            anchor_close=anchor_close,
            milestones=target_milestones,
            quantiles=quantiles,
            pred_cum_returns=blended_returns,
            sample_std=member_stds_2d,
            horizon_unit="d",
            anchor_timestamp=anchor_ts,
        )
        cone["ensemble_sign_agreement"] = ensemble_sign_agreement
        cone["ensemble_median_std"] = ensemble_median_std
        summary["ensemble_sign_agreement"] = ensemble_sign_agreement
        summary["ensemble_median_std"] = ensemble_median_std

        if has_dual and rem_session_frac > 0.0:
            sess_info = {
                "exchange_tz": exchange_tz,
                "bar_end_utc": bar_end_sec,
                "rem_session_frac": rem_session_frac,
            }
            cone["session_info"] = sess_info
            summary["session_info"] = sess_info

        info = self.market_data.get_ticker_info(sym)
        saved = db.save_prediction(
            ticker=sym,
            name=info["name"],
            sector=info["sector"],
            universe=info["universe"],
            is_index=info["is_index"],
            anchor_date=anchor_date,
            anchor_close=anchor_close,
            source="manual",
            model_type="ensemble",
            checkpoint_path="",
            run_id=ens_config_id,
            lookback=60,
            num_samples=num_samples,
            mc_dropout=mc_dropout,
            market_resampling=market_resampling,
            milestones=target_milestones,
            quantiles=quantiles,
            cone=cone,
            summary=summary,
            resolution="dual_1d_1h" if (has_dual and rem_session_frac > 0.0) else "1d",
            horizon_unit="d",
            anchor_timestamp=anchor_ts,
            ensemble={"config_id": ens_config_id, "members": ensemble_members},
        )
        return enrich_prediction_with_realized(saved, df_1d)

    def run_stock_prediction(
        self,
        db: Any,
        ticker: str,
        as_of_date: Optional[str] = None,
        num_samples: int = 1,
        mc_dropout: bool = False,
        market_resampling: bool = True,
        refresh_data: bool = False,
        model_run: Optional[str] = None,
        active_run_id: str = "default",
        interval: str = "1d",
        ensemble_members: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Runs single-checkpoint or ensemble PatchTST forecast."""
        sym = ticker.upper().strip()

        # Check if requested model (or active fallback) is a saved or ad-hoc ensemble
        resolved_members = ensemble_members
        cand_ens_id = (model_run or "").strip()
        if not cand_ens_id or cand_ens_id == "active":
            cand_ens_id = (active_run_id or "").strip()
        ens_id = model_run or "ad_hoc_ensemble"
        if not resolved_members and cand_ens_id:
            if cand_ens_id.startswith("ens") or (
                db is not None
                and hasattr(db, "get_model_config")
                and db.get_model_config(cand_ens_id) is not None
            ):
                cfg = (
                    db.get_model_config(cand_ens_id)
                    if hasattr(db, "get_model_config")
                    else None
                )
                if cfg:
                    resolved_members = cfg.get("members", [])
                    ens_id = cfg.get("config_id", cand_ens_id)

        if resolved_members is not None:
            return self._run_ensemble_prediction(
                db=db,
                sym=sym,
                ensemble_members=resolved_members,
                ens_config_id=ens_id,
                as_of_date=as_of_date,
                num_samples=num_samples,
                mc_dropout=mc_dropout,
                market_resampling=market_resampling,
                refresh_data=refresh_data,
                active_run_id=active_run_id,
                interval=interval,
            )

        screener, used_path, used_run_id = self.resolve_screener_and_run_id(
            model_run, active_run_id=active_run_id
        )

        if getattr(screener, "is_dual", False):
            return self._run_dual_prediction(
                screener=screener,
                used_path=used_path,
                used_run_id=used_run_id,
                db=db,
                sym=sym,
                num_samples=num_samples,
                mc_dropout=mc_dropout,
                market_resampling=market_resampling,
                refresh_data=refresh_data,
            )

        # Standard daily or pure hourly single-stream inference
        if refresh_data:
            self.market_data.loader.fetch_and_save(ticker=sym, interval=interval)
            self.market_data.invalidate_caches()

        full_df = self.market_data.loader.load(
            ticker=sym, interval=interval, auto_fetch=True
        )
        if full_df.empty:
            raise ValueError(f"No historical market data available for '{sym}'.")

        if as_of_date:
            filter_fn = getattr(self.market_data.loader, "_filter_date_range", None)
            if callable(filter_fn):
                eval_df = filter_fn(full_df, start=None, end=as_of_date)
            else:
                eval_df = full_df.loc[:as_of_date]
        else:
            eval_df = full_df

        hp = screener.hp
        lookback = screener.lookback
        quantiles = [float(q) for q in screener.quantiles]
        milestones = [int(m) for m in hp.get("milestones", [1, 2])]
        is_legacy_2day = milestones == [1, 2] and hp.get("milestones") is None

        pred_returns, sample_std, anchor_date, anchor_close, anchor_ts = (
            self._execute_daily_forward(
                screener=screener,
                sym=sym,
                eval_df=eval_df,
                num_samples=num_samples,
                mc_dropout=mc_dropout,
                market_resampling=market_resampling,
                as_of_date=as_of_date,
                interval=interval,
            )
        )

        if is_legacy_2day and pred_returns.shape[0] >= 2:
            pred_returns = pred_returns.copy()
            pred_returns[1] = pred_returns[0] + pred_returns[1]

        horizon_unit = "h" if interval == "1h" else "d"

        cone, summary = build_cone_and_summary(
            anchor_date=anchor_date,
            anchor_close=anchor_close,
            milestones=milestones,
            quantiles=quantiles,
            pred_cum_returns=pred_returns,
            sample_std=sample_std,
            horizon_unit=horizon_unit,
            anchor_timestamp=anchor_ts,
        )

        is_market_query = isinstance(screener.model, MarketQueryPatchTST)
        info = self.market_data.get_ticker_info(sym)
        saved = db.save_prediction(
            ticker=sym,
            name=info["name"],
            sector=info["sector"],
            universe=info["universe"],
            is_index=info["is_index"],
            anchor_date=anchor_date,
            anchor_close=anchor_close,
            source="manual",
            model_type="market_query" if is_market_query else "patchtst",
            checkpoint_path=str(used_path),
            run_id=used_run_id,
            lookback=lookback,
            num_samples=num_samples,
            mc_dropout=mc_dropout,
            market_resampling=market_resampling,
            milestones=milestones,
            quantiles=quantiles,
            cone=cone,
            summary=summary,
            resolution=interval,
            horizon_unit=horizon_unit,
            anchor_timestamp=anchor_ts,
        )

        return enrich_prediction_with_realized(saved, full_df)
