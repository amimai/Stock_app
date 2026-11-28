"""Inference engine and model management for Stock_app.

Manages compute device selection, safe embedding bounds, LRU screener caching,
and single-stock PatchTST forecasting under concurrency locks.
"""

from __future__ import annotations

from collections import OrderedDict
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
from screen import MarketScreener  # noqa: E402
from src.metadata import StockMetadataRegistry  # noqa: E402
from src.models.market_query import MarketQueryPatchTST  # noqa: E402

try:
    from src.run_manager import load_model_from_checkpoint  # noqa: E402
except Exception:
    load_model_from_checkpoint = None  # type: ignore

logger = logging.getLogger(__name__)


def is_cuda_oom(exc: BaseException) -> bool:
    """Returns True if an exception represents a CUDA out-of-memory error."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "cuda out of memory" in msg or "out of memory" in msg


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
    except Exception:
        pass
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
        self.inference_lock = threading.Lock()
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
                    scr.device = self.device
                    scr.model = scr.model.to(self.device)
                    scr.model.eval()
                    self._screeners[key] = (scr, mtime)
                except Exception:
                    self._screeners.pop(key, None)

    def evict_path(self, ckpt_path: Path) -> None:
        """Evicts a checkpoint from the LRU cache."""
        with self.lock:
            keys = [
                k for k in self._screeners
                if k in (str(ckpt_path.resolve()), str(ckpt_path))
            ]
            for k in keys:
                scr, _ = self._screeners.pop(k)
                try:
                    if hasattr(scr, "model") and scr.model is not None:
                        scr.model.to("cpu")
                    del scr
                except Exception:
                    pass
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    def get_screener_for_path(self, ckpt_path: Path) -> MarketScreener:
        """Lazily loads or retrieves cached MarketScreener for a specific checkpoint file."""
        with self.lock:
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Model checkpoint not found at {ckpt_path}")
            mtime = ckpt_path.stat().st_mtime
            key = str(ckpt_path.resolve())

            if key in self._screeners:
                scr, cached_mtime = self._screeners[key]
                if cached_mtime == mtime:
                    self._screeners.move_to_end(key)
                    return scr

            # Evict oldest entry if capacity reached
            while len(self._screeners) >= self.max_models:
                old_key, (old_scr, _) = self._screeners.popitem(last=False)
                try:
                    if hasattr(old_scr, "model") and old_scr.model is not None:
                        old_scr.model.to("cpu")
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
                if load_model_from_checkpoint is not None:
                    try:
                        canonical_model, ckpt_payload = load_model_from_checkpoint(
                            ckpt_path, screener.device, strict=False
                        )
                        screener.model = canonical_model
                        if isinstance(ckpt_payload, dict):
                            ckpt_sd = ckpt_payload.get("model_state_dict")
                    except Exception as model_exc:
                        logger.debug("Fallback to MarketScreener model loader: %s", model_exc)
                install_safe_meta_embedder_guard(
                    screener.model, hp=screener.hp, state_dict=ckpt_sd
                )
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
                    if load_model_from_checkpoint is not None:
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
    ) -> Dict[str, Any]:
        """Runs a PatchTST forecast on a stock, saves to Stock_app DB, and returns enriched result."""
        sym = ticker.upper().strip()
        screener, used_path, used_run_id = self.resolve_screener_and_run_id(
            model_run, active_run_id=active_run_id
        )
        model = screener.model
        hp = screener.hp
        lookback = screener.lookback
        quantiles = [float(q) for q in screener.quantiles]
        milestones = [int(m) for m in hp.get("milestones", [1, 2])]
        is_legacy_2day = milestones == [1, 2] and hp.get("milestones") is None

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

        def _execute_forward_passes(dev: torch.device) -> List[np.ndarray]:
            rng = np.random.default_rng(42)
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
            try:
                sample_runs = _execute_forward_passes(screener.device)
            except Exception as exc:
                if is_cuda_oom(exc) and screener.device.type != "cpu":
                    self.switch_to_cpu_on_oom()
                    screener.device = self.device
                    model.to(self.device)
                    sample_runs = _execute_forward_passes(self.device)
                else:
                    raise

        stacked = np.stack(sample_runs, axis=0)
        pred_returns = np.mean(stacked, axis=0)
        sample_std = (
            np.std(stacked, axis=0) if num_samples > 1 else np.zeros_like(pred_returns)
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
