"""Bridge module connecting Stock_app to the external ML_stock repository.

All Parquet cache reads, metadata queries, and cache updates are strictly
delegated to ML_stock's `YahooParquetDataLoader` (src/data_loader.py).
Model inference and market screening hook directly into ML_stock's PatchTST /
MarketQueryPatchTST and MarketScreener classes.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from cone_utils import (
    build_cone_and_summary,
    enrich_prediction_with_realized,
    to_yyyy_mm_dd,
)
from config import (
    CHAMPION_RUN_ID,
    DESIGNATED_BEST_CHECKPOINTS,
    ML_STOCK_CHECKPOINT,
    ML_STOCK_CHECKPOINTS_DIR,
    ML_STOCK_CONFIG_DIR,
    ML_STOCK_DATA_DIR,
    ML_STOCK_DIR,
    STOCK_APP_DEVICE,
)
from database import StockAppDatabase

# Ensure ML_stock is importable without modifying its repository
if str(ML_STOCK_DIR) not in sys.path:
    sys.path.insert(0, str(ML_STOCK_DIR))

import src.metadata as ml_metadata  # noqa: E402
import src.universe as ml_universe  # noqa: E402
from predict import enable_mc_dropout, load_cached_market_context_pool  # noqa: E402
from screen import MarketScreener, load_universe_metadata  # noqa: E402
from src.data_loader import YahooParquetDataLoader  # noqa: E402
from src.features import (  # noqa: E402
    CROSS_SECTIONAL_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    ISOLATED_FEATURE_COLUMNS,
    LEGACY_FEATURE_COLUMNS,
    FeatureExtractor,
)
from src.metadata import StockMetadataRegistry  # noqa: E402
from src.models.market_query import MarketQueryPatchTST  # noqa: E402
from src.models.patchtst import PatchTST  # noqa: E402
from src.universe import UniverseManager  # noqa: E402

try:
    from src.losses import compute_backtest_metrics  # noqa: E402
except Exception:
    compute_backtest_metrics = None  # type: ignore

try:
    from src.run_manager import load_model_from_checkpoint  # noqa: E402
except Exception:
    load_model_from_checkpoint = None  # type: ignore

# Point ML_stock's default config dir to its absolute path so calls work from Stock_app CWD
ml_universe.DEFAULT_CONFIG_DIR = ML_STOCK_CONFIG_DIR
ml_metadata.DEFAULT_CONFIG_DIR = ML_STOCK_CONFIG_DIR

logger = logging.getLogger(__name__)


def _is_cuda_oom(exc: BaseException) -> bool:
    """Returns True if an exception represents a CUDA out-of-memory error."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "cuda out of memory" in msg or "out of memory" in msg


def _select_compute_device(pref: str = STOCK_APP_DEVICE) -> str:
    """Selects 'cuda' or 'cpu' respecting STOCK_APP_DEVICE and available free VRAM."""
    clean_pref = (pref or "auto").strip().lower()
    if clean_pref == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    if clean_pref == "cuda":
        return "cuda"
    # In 'auto' mode, verify at least 550 MB of free VRAM is available so we don't collide
    # with an active background training job on the same GPU.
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


def _install_safe_meta_embedder_guard(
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
            orig_forward, n_ticker, n_sector, n_universe, n_asset, uni_fallback, asset_fallback
        )
        mod._safe_bounds_guarded = True  # type: ignore[attr-defined]


class MLStockBridge:
    """Interfaces with ML_stock data_loader.py, PatchTST models, and MarketScreener."""

    def __init__(self, db: StockAppDatabase) -> None:
        self.db = db
        self.data_dir = ML_STOCK_DATA_DIR
        self.config_dir = ML_STOCK_CONFIG_DIR
        self.checkpoints_dir = ML_STOCK_CHECKPOINTS_DIR
        self.device_name = _select_compute_device(STOCK_APP_DEVICE)
        self.device = torch.device(self.device_name)

        # Delegate all Parquet operations to ML_stock's YahooParquetDataLoader
        self.loader = YahooParquetDataLoader(data_dir=self.data_dir)
        self.universe_mgr = UniverseManager(config_dir=self.config_dir)
        self.meta_lookup: Dict[str, Dict[str, str]] = load_universe_metadata(
            self.config_dir
        )

        self._lock = threading.RLock()
        self._inference_lock = threading.Lock()
        self._screeners: Dict[str, Tuple[MarketScreener, float]] = {}
        self._market_pool_cache: Optional[List[Tuple[str, np.ndarray]]] = None
        self._raw_pool_dfs_cache: Optional[Dict[str, pd.DataFrame]] = None
        self._featurized_pool_cache: Optional[Tuple[Tuple[str, ...], Dict[str, pd.DataFrame]]] = None
        self._ckpt_meta_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._npz_summary_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

        # Resolve active model run from database settings or default to champion if root is incomplete
        saved_active = self.db.get_setting("active_run_id", None)
        if not saved_active or saved_active == "default":
            if self._should_prefer_champion_over_root():
                self.active_run_id = CHAMPION_RUN_ID
                self.db.set_setting("active_run_id", self.active_run_id)
            else:
                self.active_run_id = saved_active or "default"
        else:
            self.active_run_id = saved_active

        try:
            self.checkpoint_path = self._resolve_checkpoint_path(self.active_run_id)
        except Exception:
            self.active_run_id = "default"
            self.checkpoint_path = ML_STOCK_CHECKPOINT.resolve()

    def _should_prefer_champion_over_root(self) -> bool:
        """Returns True if root patchtst_best.pt is an incomplete mid-training checkpoint and CHAMPION_RUN_ID exists."""
        champ_dir = self.checkpoints_dir / CHAMPION_RUN_ID
        if not (champ_dir / "patchtst_best.pt").exists():
            return False
        if not ML_STOCK_CHECKPOINT.exists():
            return True
        try:
            meta = self._get_cached_ckpt_meta(ML_STOCK_CHECKPOINT)
            # If root checkpoint has no out-of-sample test_metrics embedded (e.g. overwritten mid-training),
            # prefer the designated Overall Champion checkpoint.
            if not meta.get("test_metrics") and meta.get("test_loss") is None:
                return True
        except Exception:
            return True
        return False

    def _get_cached_ckpt_meta(self, ckpt_path: Path) -> Dict[str, Any]:
        """Reads and caches lightweight metadata from a .pt checkpoint without retaining model weights."""
        resolved = ckpt_path.resolve()
        if not resolved.exists():
            return {}
        mtime = resolved.stat().st_mtime
        key = str(resolved)
        cached = self._ckpt_meta_cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1]

        try:
            ckpt = torch.load(resolved, map_location="cpu", weights_only=False)
            hp_raw = ckpt.get("hyperparameters", {}) or {}
            hp_clean = {k: v for k, v in hp_raw.items() if k != "ticker_vocab"}
            if "ticker_vocab" in hp_raw and hp_raw["ticker_vocab"]:
                hp_clean["ticker_vocab_size"] = len(hp_raw["ticker_vocab"])
            meta = {
                "run_id": ckpt.get("run_id"),
                "epoch": ckpt.get("epoch"),
                "best_epoch": ckpt.get("best_epoch", ckpt.get("epoch")),
                "best_val_loss": ckpt.get("best_val_loss"),
                "best_checkpoint_metric": ckpt.get("best_checkpoint_metric"),
                "val_metrics": ckpt.get("val_metrics") or {},
                "test_loss": ckpt.get("test_loss"),
                "test_metrics": ckpt.get("test_metrics") or {},
                "hyperparameters": hp_clean,
            }
            self._ckpt_meta_cache[key] = (mtime, meta)
            return meta
        except Exception as exc:
            logger.debug("Could not read checkpoint metadata from %s: %s", resolved, exc)
            return {}

    def _resolve_run_folder(self, run_id: str) -> Path:
        """Resolves a run_id to its directory inside checkpoints_dir, supporting renamed run folders."""
        clean_id = (run_id or "").strip()
        if not clean_id or ".." in clean_id or clean_id.startswith("/") or clean_id.startswith("\\"):
            raise ValueError(f"Path traversal detected in model run_id: '{run_id}'")

        checkpoints_dir_resolved = self.checkpoints_dir.resolve()
        direct = (self.checkpoints_dir / clean_id).resolve()
        try:
            direct.relative_to(checkpoints_dir_resolved)
        except ValueError:
            raise ValueError(f"Path traversal detected in model run_id: '{run_id}'")

        if direct.exists() and direct.is_dir():
            return direct

        # Check if a folder on disk was renamed with a suffix (e.g. _e65, _.094-2d)
        if re.match(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", clean_id) and self.checkpoints_dir.exists():
            ts_prefix = clean_id[:19]
            for sub in sorted(self.checkpoints_dir.iterdir(), reverse=True):
                if not sub.is_dir():
                    continue
                if sub.name.startswith(clean_id + "_") or sub.name.startswith(ts_prefix + "_"):
                    if (sub / "patchtst_best.pt").exists() or (sub / "patchtst_checkpoint.pt").exists():
                        summary_file = sub / "run_summary.json"
                        if summary_file.exists():
                            try:
                                s_data = json.loads(summary_file.read_text(encoding="utf-8"))
                                if s_data.get("run_id") == clean_id or sub.name.startswith(clean_id + "_"):
                                    return sub.resolve()
                            except Exception:
                                pass
                        elif sub.name.startswith(clean_id + "_"):
                            return sub.resolve()

        raise FileNotFoundError(f"Model checkpoint '{run_id}' not found")

    def _resolve_checkpoint_path(self, run_id: Optional[str] = None) -> Path:
        """Resolves the checkpoint file Path for a given run_id or default."""
        clean_id = (run_id or "").strip()
        if not clean_id or clean_id in ("default", "root", "active"):
            return ML_STOCK_CHECKPOINT.resolve()

        # Reject path traversal attempts (e.g. '..' or absolute paths outside checkpoints_dir)
        if ".." in clean_id or clean_id.startswith("/") or clean_id.startswith("\\"):
            raise ValueError(f"Path traversal detected in model run_id: '{run_id}'")

        folder = self._resolve_run_folder(clean_id)
        for fname in ("patchtst_best.pt", "patchtst_checkpoint.pt"):
            cand = (folder / fname).resolve()
            if cand.exists() and cand.is_file():
                return cand

        raise FileNotFoundError(f"Model checkpoint '{run_id}' not found")

    def _switch_to_cpu_on_oom(self) -> None:
        """Switches bridge and any cached screeners to CPU after a CUDA OOM error."""
        logger.warning("CUDA out of memory encountered; switching Stock_app inference to CPU.")
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        self.device_name = "cpu"
        self.device = torch.device("cpu")
        for key, (scr, mtime) in list(self._screeners.items()):
            try:
                scr.device = self.device
                scr.model = scr.model.to(self.device)
                scr.model.eval()
                self._screeners[key] = (scr, mtime)
            except Exception:
                self._screeners.pop(key, None)

    def _get_screener_for_path(self, ckpt_path: Path) -> MarketScreener:
        """Lazily loads or retrieves cached MarketScreener for a specific checkpoint file."""
        with self._lock:
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Model checkpoint not found at {ckpt_path}")
            mtime = ckpt_path.stat().st_mtime
            key = str(ckpt_path.resolve())
            if key in self._screeners:
                scr, cached_mtime = self._screeners[key]
                if cached_mtime == mtime:
                    return scr

            logger.info(f"Loading ML_stock model from {ckpt_path} on {self.device_name}...")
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
                _install_safe_meta_embedder_guard(
                    screener.model, hp=screener.hp, state_dict=ckpt_sd
                )
            except Exception as exc:
                if _is_cuda_oom(exc) and self.device_name != "cpu":
                    self._switch_to_cpu_on_oom()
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
                    _install_safe_meta_embedder_guard(
                        screener.model, hp=screener.hp, state_dict=ckpt_sd
                    )
                else:
                    raise

            self._screeners[key] = (screener, mtime)
            return screener

    def _ensure_screener(self) -> MarketScreener:
        """Lazily loads or reloads MarketScreener for the current active checkpoint."""
        return self._get_screener_for_path(self.checkpoint_path)

    def _resolve_screener_and_run_id(
        self, model_run: Optional[str] = None
    ) -> Tuple[MarketScreener, Path, str]:
        """Resolves screener, checkpoint path, and run_id given an optional model_run override."""
        target_run_id = (model_run or "").strip()
        if not target_run_id or target_run_id in ("active", ""):
            target_run_id = self.active_run_id
            target_path = self.checkpoint_path
        elif target_run_id in ("default", "root"):
            target_run_id = "default"
            target_path = ML_STOCK_CHECKPOINT.resolve()
        else:
            target_path = self._resolve_checkpoint_path(target_run_id)

        if not target_path.exists():
            raise FileNotFoundError(f"Model checkpoint '{target_run_id}' not found at {target_path}")

        screener = self._get_screener_for_path(target_path)
        return screener, target_path, target_run_id

    def _inspect_test_predictions_npz(
        self, folder: Path, hp: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Loads summary metadata and backtest metrics (if needed) from test_predictions.npz."""
        npz_path = (folder / "test_predictions.npz").resolve()
        if not npz_path.exists() or not npz_path.is_file():
            return None

        mtime = npz_path.stat().st_mtime
        key = str(npz_path)
        cached = self._npz_summary_cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1]

        try:
            with np.load(npz_path, allow_pickle=False) as data:
                preds = data["preds"]
                targets = data["targets"]
                ms = (
                    [int(x) for x in data["milestones"].tolist()]
                    if "milestones" in data
                    else list(hp.get("milestones") or [1, 2, 5, 20])
                )
                qs = (
                    [round(float(x), 2) for x in data["quantiles"].tolist()]
                    if "quantiles" in data
                    else [round(float(x), 2) for x in (hp.get("quantiles") or [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])]
                )

                n_total = int(preds.shape[0])
                n_horizons = int(preds.shape[1]) if preds.ndim >= 2 else len(ms)
                n_quantiles = int(preds.shape[2]) if preds.ndim >= 3 else len(qs)
                q_per_date = int(hp.get("queries_per_date") or 128)
                if n_total > 0 and n_total % q_per_date == 0:
                    num_dates = n_total // q_per_date
                elif n_total > 0 and n_total % 128 == 0:
                    q_per_date = 128
                    num_dates = n_total // 128
                elif n_total > 0 and n_total % 63 == 0:
                    num_dates = 63
                    q_per_date = n_total // 63
                else:
                    num_dates = None

                computed_bt: Optional[Dict[str, float]] = None
                if (
                    compute_backtest_metrics is not None
                    and num_dates is not None
                    and num_dates >= 5
                    and preds.ndim == 3
                    and targets.ndim == 2
                ):
                    try:
                        p_4d = preds.astype(np.float32).reshape(num_dates, q_per_date, n_horizons, n_quantiles)
                        t_3d = targets.astype(np.float32).reshape(num_dates, q_per_date, n_horizons)
                        computed_bt = compute_backtest_metrics(
                            p_4d, t_3d, quantiles=qs, milestones=ms, top_k=5
                        )
                    except Exception as bt_exc:
                        logger.debug("Backtest synthesis from %s skipped: %s", npz_path, bt_exc)

                info: Dict[str, Any] = {
                    "exists": True,
                    "path": str(npz_path),
                    "file_size_kb": round(npz_path.stat().st_size / 1024.0, 1),
                    "num_samples": n_total,
                    "num_dates": num_dates,
                    "queries_per_date": q_per_date if num_dates is not None else None,
                    "num_horizons": n_horizons,
                    "num_quantiles": n_quantiles,
                    "milestones": ms,
                    "quantiles": qs,
                    "preds_shape": list(preds.shape),
                    "targets_shape": list(targets.shape),
                    "_computed_bt_metrics": computed_bt,
                }
                self._npz_summary_cache[key] = (mtime, info)
                return info
        except Exception as exc:
            logger.debug("Failed reading test_predictions.npz at %s: %s", npz_path, exc)
            return None

    def _enrich_and_normalize_summary(
        self,
        clean_id: str,
        folder: Path,
        ckpt_path: Path,
        raw_summary: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Normalizes run_summary.json + checkpoint metadata + extrapolation.json + test_predictions.npz."""
        summary_data: Dict[str, Any] = dict(raw_summary) if raw_summary else {}
        ckpt_meta = self._get_cached_ckpt_meta(ckpt_path) if ckpt_path.exists() else {}
        ckpt_hp = ckpt_meta.get("hyperparameters") or {}
        ckpt_tm = ckpt_meta.get("test_metrics") or {}
        ckpt_vm = ckpt_meta.get("val_metrics") or {}

        if not summary_data and ckpt_meta:
            summary_data = {
                "run_id": clean_id,
                "status": "completed" if ckpt_tm else "running",
                "architecture": dict(ckpt_hp),
                "training_hyperparameters": dict(ckpt_hp),
                "best_val_loss": ckpt_meta.get("best_val_loss"),
                "best_validation": {
                    "best_epoch": ckpt_meta.get("best_epoch"),
                    "val_loss": ckpt_meta.get("best_val_loss"),
                    **ckpt_vm,
                }
                if ckpt_meta.get("best_val_loss") is not None
                else None,
                "test_metrics": dict(ckpt_tm) if ckpt_tm else None,
            }

        # Clean ticker_vocab from training_hyperparameters if present
        train_hp = dict(summary_data.get("training_hyperparameters") or {})
        if "ticker_vocab" in train_hp:
            vocab = train_hp.pop("ticker_vocab")
            if isinstance(vocab, dict):
                train_hp["ticker_vocab_size"] = len(vocab)
        for k, v in ckpt_hp.items():
            if k not in train_hp and v is not None:
                train_hp[k] = v
        summary_data["training_hyperparameters"] = train_hp

        # Enrich architecture block with milestones, num_features, market_context_size, etc.
        arch = dict(summary_data.get("architecture") or {})
        milestones = (
            arch.get("milestones")
            or train_hp.get("milestones")
            or ckpt_hp.get("milestones")
            or ([1, 2, 3, 5] if "m1235" in clean_id else [1, 2, 5, 20])
        )
        milestones = [int(m) for m in milestones]
        num_features = (
            arch.get("num_features")
            or train_hp.get("num_features")
            or ckpt_hp.get("num_features")
            or (20 if "20feat" in clean_id else 16)
        )
        market_context_size = (
            arch.get("market_context_size")
            or train_hp.get("market_context_size")
            or ckpt_hp.get("market_context_size")
            or 128
        )
        arch.setdefault("milestones", milestones)
        arch.setdefault("num_features", int(num_features))
        arch.setdefault("market_context_size", int(market_context_size))
        arch.setdefault("seq_len", int(ckpt_hp.get("seq_len", train_hp.get("seq_len", 60))))
        arch.setdefault("patch_len", int(ckpt_hp.get("patch_len", train_hp.get("patch_len", 8))))
        arch.setdefault("stride", int(ckpt_hp.get("stride", train_hp.get("stride", 4))))
        arch.setdefault("quantiles", ckpt_hp.get("quantiles", train_hp.get("quantiles", [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])))
        short_l = int(arch.get("short_anchor_layers") or ckpt_hp.get("short_anchor_layers") or 1)
        long_l = int(arch.get("long_anchor_layers") or ckpt_hp.get("long_anchor_layers") or 1)
        vol_l = int(arch.get("vol_width_layers") or ckpt_hp.get("vol_width_layers") or 1)
        arch["short_anchor_layers"] = short_l
        arch["long_anchor_layers"] = long_l
        arch["vol_width_layers"] = vol_l
        if "1head" in clean_id:
            arch.setdefault("head_architecture", "1-Head")
        else:
            arch.setdefault("head_architecture", f"3-Head ({short_l}-{long_l}-{vol_l})")
        summary_data["architecture"] = arch

        # Ensure top-level best_epoch is populated from best_validation or checkpoint
        best_val = summary_data.get("best_validation") or {}
        if not isinstance(best_val, dict):
            best_val = {}
        best_ep = (
            summary_data.get("best_epoch")
            or best_val.get("best_epoch")
            or ckpt_meta.get("best_epoch")
            or ckpt_meta.get("epoch")
        )
        if best_ep is not None:
            summary_data["best_epoch"] = int(best_ep)
            best_val.setdefault("best_epoch", int(best_ep))
        if best_val:
            summary_data["best_validation"] = best_val

        # Inspect test_predictions.npz if present
        npz_info = self._inspect_test_predictions_npz(folder, {**train_hp, **arch})
        npz_bt = npz_info.get("_computed_bt_metrics") if isinstance(npz_info, dict) else None
        public_npz_info = (
            {k: v for k, v in npz_info.items() if not k.startswith("_")}
            if isinstance(npz_info, dict)
            else None
        )

        # Load extrapolation.json if present
        extrap_data = summary_data.get("extrapolation")
        extrap_file = folder / "extrapolation.json"
        if extrap_file.exists():
            try:
                extrap_json = json.loads(extrap_file.read_text(encoding="utf-8"))
                if isinstance(extrap_json, dict):
                    extrap_data = {**(extrap_data if isinstance(extrap_data, dict) else {}), **extrap_json}
            except Exception:
                pass
        if extrap_data:
            summary_data["extrapolation"] = extrap_data

        # Normalize test_evaluation & test_metrics
        test_eval = summary_data.get("test_evaluation") or summary_data.get("test_metrics") or {}
        merged_eval: Dict[str, Any] = {}
        if isinstance(ckpt_tm, dict) and ckpt_tm:
            merged_eval.update(ckpt_tm)
        if ckpt_meta.get("test_loss") is not None:
            merged_eval.setdefault("test_loss", ckpt_meta["test_loss"])
        if isinstance(test_eval, dict):
            merged_eval.update(test_eval)
        if isinstance(summary_data.get("test_metrics"), dict):
            merged_eval.update(summary_data["test_metrics"])
        if isinstance(summary_data.get("test_evaluation"), dict):
            merged_eval.update(summary_data["test_evaluation"])

        alias_map = [
            ("loss", "test_loss"),
            ("combined_score", "test_score"),
            ("score", "test_score"),
            ("mae_median", "test_mae"),
            ("mae", "test_mae"),
            ("directional_accuracy", "test_dir_acc"),
            ("dir_acc", "test_dir_acc"),
            ("ic_median", "test_ic"),
            ("information_coefficient", "test_ic"),
            ("ic", "test_ic"),
            ("pinball_loss", "test_pinball"),
            ("coverage_50pct_band", "test_cov50"),
            ("coverage_80pct_band", "test_cov80"),
            ("coverage_90pct_band", "test_cov90"),
            ("mean_interval_width_50pct", "test_width50"),
            ("mean_interval_width", "test_width80"),
            ("mean_interval_width_80pct", "test_width80"),
            ("mean_interval_width_90pct", "test_width90"),
            ("calibration_mae", "test_calib_mae"),
            ("cone_inversion_rate", "test_cone_inv"),
        ]
        for long_k, short_k in alias_map:
            if short_k in summary_data and short_k not in merged_eval and summary_data[short_k] is not None:
                merged_eval[short_k] = summary_data[short_k]
            if long_k in summary_data and long_k not in merged_eval and summary_data[long_k] is not None:
                merged_eval[long_k] = summary_data[long_k]
            if long_k in merged_eval and merged_eval[long_k] is not None and short_k not in merged_eval:
                merged_eval[short_k] = merged_eval[long_k]
            elif short_k in merged_eval and merged_eval[short_k] is not None and long_k not in merged_eval:
                merged_eval[long_k] = merged_eval[short_k]

        # Build or enrich per_horizon and backtest dicts
        per_horizon: Dict[str, Any] = dict(merged_eval.get("per_horizon") or {})
        bt_obj: Optional[Dict[str, Any]] = merged_eval.get("backtest")
        bt_horizons: Dict[str, Any] = (
            dict(bt_obj.get("horizons") or {}) if isinstance(bt_obj, dict) else {}
        )

        # Merge any h1..h4 metrics from ckpt_tm or npz_bt
        bt_source = {**(npz_bt or {}), **merged_eval}
        has_any_h_metrics = bool(per_horizon) or any(
            f"mae_h{i+1}" in merged_eval or f"ic_h{i+1}" in merged_eval
            for i in range(len(milestones))
        )
        has_any_bt = bool(bt_horizons) or any(
            f"backtest_actual_return_h{i+1}" in bt_source
            for i in range(len(milestones))
        )

        if has_any_h_metrics or has_any_bt:
            for h_i, m_val in enumerate(milestones):
                h_key = f"{m_val}d"
                idx1 = h_i + 1
                h_entry: Dict[str, Any] = dict(per_horizon.get(h_key) or {})

                def _pick(k_direct: str, k_h: str, src: Dict[str, Any] = merged_eval) -> Any:
                    if h_entry.get(k_direct) is not None:
                        return h_entry[k_direct]
                    return src.get(k_h)

                for field, h_field in [
                    ("mae", f"mae_h{idx1}"),
                    ("rmse", f"rmse_h{idx1}"),
                    ("pinball", f"pinball_h{idx1}"),
                    ("dir_acc", f"dir_acc_h{idx1}"),
                    ("ic", f"ic_h{idx1}"),
                    ("coverage_50", f"coverage_50_h{idx1}"),
                    ("width_50", f"width_50_h{idx1}"),
                    ("coverage_80", f"coverage_h{idx1}"),
                    ("width_80", f"width_h{idx1}"),
                    ("coverage_90", f"coverage_90_h{idx1}"),
                    ("width_90", f"width_90_h{idx1}"),
                ]:
                    val = _pick(field, h_field)
                    if val is not None:
                        h_entry[field] = val

                if has_any_bt:
                    bt_h: Dict[str, Any] = dict(bt_horizons.get(h_key) or {})
                    bt_h.setdefault("daily_allocation_fraction", round(1.0 / max(1, int(m_val)), 6))
                    for bt_k, h_bt_k, per_h_k in [
                        ("predicted_return", f"backtest_pred_return_h{idx1}", "backtest_pred_return"),
                        ("actual_return", f"backtest_actual_return_h{idx1}", "backtest_actual_return"),
                        ("benchmark_return", f"backtest_bench_return_h{idx1}", "backtest_bench_return"),
                        ("excess_return", f"backtest_excess_return_h{idx1}", "backtest_excess_return"),
                        ("win_rate", f"backtest_win_rate_h{idx1}", "backtest_win_rate"),
                        ("mean_predicted_trade_return", f"backtest_mean_pred_trade_h{idx1}", "backtest_mean_pred_trade"),
                        ("mean_actual_trade_return", f"backtest_mean_actual_trade_h{idx1}", "backtest_mean_actual_trade"),
                        ("active_days", f"backtest_active_days_h{idx1}", "backtest_active_days"),
                        ("total_days", f"backtest_total_days_h{idx1}", "backtest_total_days"),
                    ]:
                        v_bt = bt_h.get(bt_k)
                        if v_bt is None:
                            v_bt = h_entry.get(per_h_k)
                        if v_bt is None:
                            v_bt = bt_source.get(h_bt_k)
                        if v_bt is not None:
                            if "days" in bt_k:
                                v_bt = int(round(float(v_bt)))
                            bt_h[bt_k] = v_bt
                            h_entry[per_h_k] = v_bt
                    if bt_h.get("actual_return") is not None or bt_h.get("predicted_return") is not None:
                        bt_horizons[h_key] = bt_h

                if h_entry:
                    per_horizon[h_key] = h_entry
                    # Also populate flat aliases on merged_eval so both per_horizon and flat lookups work
                    for f_short, f_src in [
                        ("mae", "mae"),
                        ("rmse", "rmse"),
                        ("pinball", "pinball"),
                        ("dir_acc", "dir_acc"),
                        ("ic", "ic"),
                        ("cov50", "coverage_50"),
                        ("width50", "width_50"),
                        ("cov80", "coverage_80"),
                        ("width80", "width_80"),
                        ("cov90", "coverage_90"),
                        ("width90", "width_90"),
                        ("backtest_actual_return", "backtest_actual_return"),
                        ("backtest_excess_return", "backtest_excess_return"),
                        ("backtest_win_rate", "backtest_win_rate"),
                    ]:
                        if h_entry.get(f_src) is not None:
                            merged_eval.setdefault(f"test_{h_key}_{f_short}", h_entry[f_src])
                            merged_eval.setdefault(f"{h_key}_{f_short}", h_entry[f_src])

        if per_horizon:
            merged_eval["per_horizon"] = per_horizon
        if bt_horizons:
            bt_top_k = int(
                (bt_obj.get("top_k") if isinstance(bt_obj, dict) else None)
                or bt_source.get("backtest_top_k")
                or 5
            )
            merged_eval["backtest"] = {
                "top_k": bt_top_k,
                "long_only_positive": True,
                "compounding": True,
                "horizons": bt_horizons,
            }

        if merged_eval:
            summary_data["test_evaluation"] = merged_eval
            summary_data["test_metrics"] = merged_eval

        return summary_data, public_npz_info, extrap_data

    def list_available_models(self) -> List[Dict[str, Any]]:
        """Lists all available model runs reconciled across checkpoints directory and runs_index.csv."""
        models: List[Dict[str, Any]] = []
        runs_index_file = self.checkpoints_dir / "runs_index.csv"
        index_by_id: Dict[str, Dict[str, str]] = {}
        index_by_ts: Dict[str, Dict[str, str]] = {}

        if runs_index_file.exists():
            try:
                with open(runs_index_file, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for r in reader:
                        r_id = (r.get("run_id") or "").strip()
                        if not r_id:
                            continue
                        index_by_id[r_id] = r
                        if len(r_id) >= 19:
                            index_by_ts[r_id[:19]] = r
            except Exception as exc:
                logger.error(f"Failed parsing runs_index.csv: {exc}")

        def _round_opt(val: Any, digits: int = 5) -> Optional[float]:
            if val is None or val == "":
                return None
            try:
                fval = float(val)
                return round(fval, digits) if math.isfinite(fval) else None
            except Exception:
                return None

        def _build_model_item(
            r_id: str,
            folder: Path,
            ckpt_p: Path,
            idx_row: Optional[Dict[str, str]] = None,
        ) -> Dict[str, Any]:
            raw_sum: Dict[str, Any] = {}
            summary_path = folder / "run_summary.json"
            if summary_path.exists():
                try:
                    raw_sum = json.loads(summary_path.read_text(encoding="utf-8"))
                except Exception:
                    raw_sum = {}

            summary_data, npz_info, extrap_data = self._enrich_and_normalize_summary(
                r_id, folder, ckpt_p, raw_sum
            )
            arch = summary_data.get("architecture") or {}
            train_hp = summary_data.get("training_hyperparameters") or {}
            best_val = summary_data.get("best_validation") or {}
            test_eval = summary_data.get("test_evaluation") or {}
            idx_r = idx_row or {}

            run_tag = summary_data.get("run_tag") or idx_r.get("run_tag") or r_id
            status = summary_data.get("status") or idx_r.get("status") or "completed"
            model_type = arch.get("model_type") or idx_r.get("model_type") or "market_query"
            d_model = int(arch.get("d_model") or idx_r.get("d_model") or 64)
            num_l = int(arch.get("num_layers") or idx_r.get("num_layers") or 4)
            mkt_l = int(arch.get("market_layers") or idx_r.get("market_layers") or 4)
            short_l = int(arch.get("short_anchor_layers") or idx_r.get("short_layers") or 1)
            long_l = int(arch.get("long_anchor_layers") or idx_r.get("long_layers") or 1)
            vol_l = int(arch.get("vol_width_layers") or idx_r.get("vol_layers") or 1)
            milestones = arch.get("milestones") or [1, 2, 5, 20]
            num_features = int(arch.get("num_features") or 20)
            mkt_ctx = int(arch.get("market_context_size") or 128)

            # Determine epochs_ran and best_epoch
            epochs_ran = int(idx_r.get("epochs_ran") or 0)
            hist_p = folder / "history.csv"
            if hist_p.exists():
                try:
                    with open(hist_p, "r", encoding="utf-8") as hf:
                        h_rows = list(csv.DictReader(hf))
                        if len(h_rows) > epochs_ran:
                            epochs_ran = len(h_rows)
                except Exception:
                    pass
            best_epoch = int(
                summary_data.get("best_epoch")
                or best_val.get("best_epoch")
                or idx_r.get("best_epoch")
                or max(1, epochs_ran)
            )

            # Badge & Champion metadata (preserve exact "3-Head 4L" for legacy test_model_switching)
            champ_info = DESIGNATED_BEST_CHECKPOINTS.get(r_id)
            if "3head" in r_id or "3head" in run_tag:
                badge = f"3-Head {num_l}L"
            elif "1head" in r_id or "1head" in run_tag:
                badge = f"1-Head {num_l}L"
            elif champ_info:
                badge = champ_info["short_badge"]
            elif milestones == [1, 2, 3, 5] or "m1235" in r_id:
                if short_l > 1 or long_l > 1:
                    badge = f"2L-Head {num_l}L (m1235)"
                else:
                    badge = f"3-Head {num_l}L (m1235)"
            elif "headsync" in r_id:
                badge = f"3-Head {num_l}L (m12520)"
            else:
                badge = f"{num_l}L"

            val_loss = _round_opt(best_val.get("val_loss") if best_val.get("val_loss") is not None else idx_r.get("val_loss"))
            val_score = _round_opt(best_val.get("combined_score") if best_val.get("combined_score") is not None else idx_r.get("val_score"))
            val_dir_acc = _round_opt(best_val.get("directional_accuracy") if best_val.get("directional_accuracy") is not None else idx_r.get("val_dir_acc"))
            val_ic = _round_opt(best_val.get("ic_median") if best_val.get("ic_median") is not None else idx_r.get("val_ic"))

            test_loss = _round_opt(test_eval.get("test_loss") if test_eval.get("test_loss") is not None else idx_r.get("test_loss"))
            test_score = _round_opt(test_eval.get("test_score") if test_eval.get("test_score") is not None else idx_r.get("test_score"))
            test_mae = _round_opt(test_eval.get("test_mae") if test_eval.get("test_mae") is not None else idx_r.get("test_mae"))
            test_dir_acc = _round_opt(test_eval.get("test_dir_acc") if test_eval.get("test_dir_acc") is not None else idx_r.get("test_dir_acc"))
            test_ic = _round_opt(test_eval.get("test_ic") if test_eval.get("test_ic") is not None else idx_r.get("test_ic"))
            test_cov80 = _round_opt(test_eval.get("test_cov80") if test_eval.get("test_cov80") is not None else idx_r.get("test_cov80"))
            test_calib_mae = _round_opt(test_eval.get("test_calib_mae") if test_eval.get("test_calib_mae") is not None else idx_r.get("test_calib_mae"))
            test_cone_inv = _round_opt(test_eval.get("test_cone_inv") if test_eval.get("test_cone_inv") is not None else idx_r.get("test_cone_inv"))
            duration_sec = _round_opt(summary_data.get("duration_sec") or idx_r.get("duration_sec"), 2)

            # Treat 0.0 placeholder scores from early un-evaluated runs as None if test_loss is None
            if test_loss is None and test_score == 0.0 and test_mae == 0.0:
                test_score = None
                test_mae = None
                test_dir_acc = None
                test_ic = None
                test_cov80 = None
                test_calib_mae = None

            bt_data = test_eval.get("backtest")
            per_h_data = test_eval.get("per_horizon")

            return {
                "run_id": r_id,
                "run_tag": run_tag,
                "status": status,
                "model_type": model_type,
                "d_model": d_model,
                "num_layers": num_l,
                "market_layers": mkt_l,
                "short_layers": short_l,
                "long_layers": long_l,
                "vol_layers": vol_l,
                "num_features": num_features,
                "market_context_size": mkt_ctx,
                "milestones": milestones,
                "quantiles": arch.get("quantiles", [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]),
                "checkpoint_metric": train_hp.get("checkpoint_metric", "combined_ic"),
                "best_epoch": best_epoch,
                "epochs_ran": max(1, epochs_ran),
                "val_loss": val_loss,
                "val_score": val_score,
                "val_dir_acc": val_dir_acc,
                "val_ic": val_ic,
                "test_loss": test_loss,
                "test_score": test_score,
                "test_mae": test_mae,
                "test_dir_acc": test_dir_acc,
                "test_ic": test_ic,
                "test_cov80": test_cov80,
                "test_calib_mae": test_calib_mae,
                "test_cone_inv": test_cone_inv,
                "duration_sec": duration_sec,
                "checkpoint_path": str(ckpt_p),
                "badge_label": badge,
                "display_name": f"{badge} • {r_id}",
                "champion_role": champ_info["role"] if champ_info else None,
                "champion_description": champ_info["description"] if champ_info else None,
                "is_recommended": bool(champ_info),
                "has_test_predictions": bool(npz_info),
                "has_extrapolation": bool(extrap_data),
                "backtest": bt_data,
                "per_horizon": per_h_data,
                "is_active": (r_id == self.active_run_id),
                "exists": ckpt_p.exists(),
            }

        seen_folders: set[Path] = set()
        seen_ids: set[str] = set()

        # Scan all actual run directories in checkpoints_dir in chronological order
        if self.checkpoints_dir.exists():
            for sub in sorted(self.checkpoints_dir.iterdir()):
                if not sub.is_dir():
                    continue
                best_pt = sub / "patchtst_best.pt"
                ckpt_pt = sub / "patchtst_checkpoint.pt"
                pt = best_pt if best_pt.exists() else (ckpt_pt if ckpt_pt.exists() else None)
                if pt is None:
                    continue

                seen_folders.add(sub.resolve())
                seen_ids.add(sub.name)
                idx_match = index_by_id.get(sub.name) or (
                    index_by_ts.get(sub.name[:19]) if len(sub.name) >= 19 else None
                )
                models.append(_build_model_item(sub.name, sub, pt, idx_match))

        # Include any entry from runs_index.csv whose checkpoint file exists on disk and wasn't already added
        for r_id, r in index_by_id.items():
            if r_id in seen_ids:
                continue
            ckpt_p = Path(
                r.get("checkpoint_path", str(self.checkpoints_dir / r_id / "patchtst_best.pt"))
            )
            if ckpt_p.exists() and ckpt_p.parent.resolve() not in seen_folders:
                seen_ids.add(r_id)
                models.append(_build_model_item(r_id, ckpt_p.parent, ckpt_p, r))

        # Include default root option at index 0
        if ML_STOCK_CHECKPOINT.exists():
            root_meta = self._get_cached_ckpt_meta(ML_STOCK_CHECKPOINT)
            root_hp = root_meta.get("hyperparameters") or {}
            root_ms = [int(m) for m in (root_hp.get("milestones") or [1, 2, 3, 5])]
            models.insert(
                0,
                {
                    "run_id": "default",
                    "run_tag": "active_default",
                    "status": "completed" if root_meta.get("test_metrics") else "running",
                    "model_type": "active",
                    "d_model": int(root_hp.get("d_model") or 64),
                    "num_layers": int(root_hp.get("num_layers") or 6),
                    "market_layers": int(root_hp.get("market_layers") or 4),
                    "short_layers": int(root_hp.get("short_anchor_layers") or 1),
                    "long_layers": int(root_hp.get("long_anchor_layers") or 1),
                    "vol_layers": int(root_hp.get("vol_width_layers") or 1),
                    "num_features": int(root_hp.get("num_features") or 20),
                    "market_context_size": int(root_hp.get("market_context_size") or 256),
                    "milestones": root_ms,
                    "quantiles": root_hp.get("quantiles", [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]),
                    "best_epoch": root_meta.get("best_epoch"),
                    "val_loss": _round_opt(root_meta.get("best_val_loss")),
                    "badge_label": "Active Root",
                    "display_name": "Default Root Checkpoint (patchtst_best.pt)",
                    "checkpoint_path": str(ML_STOCK_CHECKPOINT),
                    "is_active": (self.active_run_id == "default"),
                    "exists": True,
                },
            )

        return models

    def get_model_detail(self, run_id: str) -> Dict[str, Any]:
        """Returns full summary, training history rows, backtest/npz metadata, and ASCII report for a model run."""
        clean_id = (run_id or "").strip()
        if not clean_id:
            clean_id = self.active_run_id

        if clean_id in ("default", "root"):
            folder = self.checkpoints_dir
            ckpt_path = ML_STOCK_CHECKPOINT
        else:
            # Reject path traversal
            if ".." in clean_id or clean_id.startswith("/") or clean_id.startswith("\\"):
                return {"ok": False, "exists": False, "error": f"Model run '{run_id}' not found"}

            try:
                folder = self._resolve_run_folder(clean_id)
            except (FileNotFoundError, ValueError):
                return {"ok": False, "exists": False, "error": f"Model run '{run_id}' not found"}

            try:
                ckpt_path = self._resolve_checkpoint_path(clean_id)
            except (FileNotFoundError, ValueError):
                ckpt_path = folder / "patchtst_best.pt"

        raw_summary: Dict[str, Any] = {}
        report_txt = ""
        history_rows: List[Dict[str, Any]] = []

        summary_path = folder / "run_summary.json"
        if summary_path.exists():
            try:
                with open(summary_path, "r", encoding="utf-8") as f:
                    raw_summary = json.load(f)
            except Exception as exc:
                logger.warning(f"Failed loading run_summary.json: {exc}")

        report_path = folder / "report.txt"
        if report_path.exists():
            try:
                report_txt = report_path.read_text(encoding="utf-8")
            except Exception:
                pass

        hist_path = folder / "history.csv"
        if hist_path.exists():
            try:
                with open(hist_path, "r", encoding="utf-8") as f:
                    raw_hist = list(csv.DictReader(f))
                for r in raw_hist:
                    row_copy = dict(r)
                    # Add aliases so frontend can access either val_score or combined_score
                    if not row_copy.get("val_score") and row_copy.get("combined_score"):
                        row_copy["val_score"] = row_copy["combined_score"]
                    if not row_copy.get("val_dir_acc") and row_copy.get("directional_accuracy"):
                        row_copy["val_dir_acc"] = row_copy["directional_accuracy"]
                    if not row_copy.get("val_ic") and row_copy.get("ic_median"):
                        row_copy["val_ic"] = row_copy["ic_median"]
                    if not row_copy.get("val_cov80") and row_copy.get("coverage_80pct"):
                        row_copy["val_cov80"] = row_copy["coverage_80pct"]
                    history_rows.append(row_copy)
            except Exception:
                pass

        has_checkpoint = ckpt_path.exists()
        summary_data, npz_info, extrap_data = self._enrich_and_normalize_summary(
            clean_id, folder, ckpt_path, raw_summary
        )

        # If best_epoch is still missing, infer from history_rows is_best
        if summary_data.get("best_epoch") is None and history_rows:
            for hr in history_rows:
                if str(hr.get("is_best", "")).lower() in ("true", "1") and hr.get("epoch"):
                    try:
                        summary_data["best_epoch"] = int(hr["epoch"])
                    except Exception:
                        pass

        champ_info = DESIGNATED_BEST_CHECKPOINTS.get(clean_id) or DESIGNATED_BEST_CHECKPOINTS.get(folder.name)

        return {
            "ok": True,
            "run_id": clean_id,
            "checkpoint_path": str(ckpt_path),
            "exists": has_checkpoint,
            "is_active": (clean_id == self.active_run_id),
            "champion_role": champ_info["role"] if champ_info else None,
            "champion_description": champ_info["description"] if champ_info else None,
            "is_recommended": bool(champ_info),
            "has_test_predictions": bool(npz_info),
            "has_extrapolation": bool(extrap_data),
            "test_predictions_summary": npz_info,
            "extrapolation": extrap_data,
            "summary": summary_data,
            "report_txt": report_txt,
            "history_rows": history_rows,
        }

    def set_active_model(
        self, run_id: str, promote_to_root: bool = False
    ) -> Dict[str, Any]:
        """Switches the active model used for subsequent predictions and screening calls."""
        with self._lock:
            clean_id = (run_id or "").strip()
            if not clean_id:
                raise ValueError("Model run_id cannot be empty")

            if clean_id in ("default", "root"):
                self.active_run_id = "default"
                self.checkpoint_path = ML_STOCK_CHECKPOINT
            else:
                # Reject path traversal
                if ".." in clean_id or clean_id.startswith("/") or clean_id.startswith("\\"):
                    raise ValueError(f"Path traversal detected in model run_id: '{run_id}'")

                target_path = self._resolve_checkpoint_path(clean_id)
                if not target_path.exists():
                    raise FileNotFoundError(
                        f"Checkpoint for run '{clean_id}' not found at {target_path}"
                    )
                self.active_run_id = clean_id
                self.checkpoint_path = target_path

            self.db.set_setting("active_run_id", self.active_run_id)

            # Invalidate market pool cache on model switch
            if self._market_pool_cache is not None:
                self._market_pool_cache.clear()
            self._market_pool_cache = None
            self._featurized_pool_cache = None

            # Reload / cache screener for active path
            screener = self._ensure_screener()

            if promote_to_root and clean_id not in ("default", "root"):
                # Validate source is strictly within checkpoints_dir
                src_path = self.checkpoint_path.resolve()
                try:
                    src_path.relative_to(self.checkpoints_dir.resolve())
                except ValueError:
                    raise ValueError(f"Cannot promote checkpoint outside checkpoints dir: {src_path}")

                logger.info(
                    f"Promoting checkpoint {self.checkpoint_path} to {ML_STOCK_CHECKPOINT}..."
                )
                # Make backup (.pt.bak) before copying
                if ML_STOCK_CHECKPOINT.exists():
                    backup_path = ML_STOCK_CHECKPOINT.with_suffix(".pt.bak")
                    shutil.copy2(ML_STOCK_CHECKPOINT, backup_path)

                shutil.copy2(self.checkpoint_path, ML_STOCK_CHECKPOINT)
                src_hist = self.checkpoint_path.parent / "history.csv"
                dst_hist = self.checkpoints_dir / "history.csv"
                if src_hist.exists():
                    if dst_hist.exists():
                        shutil.copy2(dst_hist, dst_hist.with_suffix(".csv.bak"))
                    shutil.copy2(src_hist, dst_hist)

                # Invalidate screeners & meta cache for root checkpoint path
                root_resolved = str(ML_STOCK_CHECKPOINT.resolve())
                self._screeners.pop(root_resolved, None)
                self._screeners.pop(str(ML_STOCK_CHECKPOINT), None)
                self._ckpt_meta_cache.pop(root_resolved, None)

            return {
                "ok": True,
                "active_run_id": self.active_run_id,
                "checkpoint_path": str(self.checkpoint_path),
                "model_type": screener.hp.get("model_type", "patchtst"),
                "milestones": [int(m) for m in screener.hp.get("milestones", [1, 2])],
                "num_features": int(screener.hp.get("num_features", len(screener.feature_cols))),
                "promoted_to_root": promote_to_root,
            }

    def get_system_status(self) -> Dict[str, Any]:
        """Returns ML_stock connection status, model info, and Parquet cache stats."""
        stored = self.loader.list_stored_tickers(interval="1d")
        universes = self.universe_mgr.list_universes()
        ckpt_exists = self.checkpoint_path.exists()
        model_info: Dict[str, Any] = {"checkpoint_exists": ckpt_exists}
        if ckpt_exists:
            try:
                scr = self._ensure_screener()
                hp = scr.hp
                champ_info = DESIGNATED_BEST_CHECKPOINTS.get(self.active_run_id)
                model_info.update(
                    {
                        "model_type": hp.get("model_type", "patchtst"),
                        "seq_len": hp.get("seq_len", 60),
                        "horizon": hp.get("horizon", 4),
                        "milestones": [int(m) for m in hp.get("milestones", [1, 2])],
                        "quantiles": hp.get("quantiles", [0.1, 0.5, 0.9]),
                        "num_features": hp.get("num_features", len(scr.feature_cols)),
                        "market_context_size": hp.get("market_context_size", 128),
                        "d_model": hp.get("d_model"),
                        "num_layers": hp.get("num_layers"),
                        "market_layers": hp.get("market_layers"),
                        "device": self.device_name,
                        "active_run_id": self.active_run_id,
                        "champion_role": champ_info["role"] if champ_info else None,
                    }
                )
            except Exception as exc:
                model_info["error"] = str(exc)

        return {
            "ml_stock_dir": str(ML_STOCK_DIR),
            "data_dir": str(self.data_dir),
            "checkpoints_dir": str(self.checkpoints_dir),
            "checkpoint_path": str(self.checkpoint_path),
            "active_run_id": self.active_run_id,
            "parquet_ticker_count": len(stored),
            "universes": universes,
            "model": model_info,
            "db_counts": self.db.get_counts(),
        }

    def get_ticker_info(self, ticker: str) -> Dict[str, Any]:
        sym = ticker.upper().strip()
        meta = self.meta_lookup.get(sym, {})
        return {
            "ticker": sym,
            "name": meta.get("name", sym),
            "sector": meta.get("sector", "Aggregate Index" if sym.startswith("^") else "Equities"),
            "universe": meta.get("universe", "indexes" if sym.startswith("^") else "custom"),
            "is_index": sym.startswith("^") or meta.get("universe") == "indexes",
        }

    def search_parquet_tickers(
        self,
        query: str = "",
        universe: str = "all",
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Searches tickers stored in ML_stock's Parquet memory with metadata."""
        stored_set = set(self.loader.list_stored_tickers(interval="1d"))
        tracked_map = {
            item["ticker"]: item for item in self.db.get_tracked_stocks()
        }

        q = query.strip().upper()
        u_filter = universe.strip().lower()

        results: List[Dict[str, Any]] = []
        for sym in sorted(stored_set):
            info = self.get_ticker_info(sym)
            if u_filter and u_filter != "all" and info["universe"].lower() != u_filter:
                continue
            if q:
                name_upper = info["name"].upper()
                sec_upper = info["sector"].upper()
                if q not in sym and q not in name_upper and q not in sec_upper:
                    continue

            t_stat = tracked_map.get(sym)
            results.append(
                {
                    **info,
                    "in_parquet": True,
                    "has_predictions": t_stat is not None,
                    "total_predictions": t_stat["total_predictions"] if t_stat else 0,
                    "screen_hit_count": t_stat["screen_hit_count"] if t_stat else 0,
                    "latest_anchor_date": t_stat["latest_anchor_date"] if t_stat else None,
                }
            )
            if len(results) >= limit:
                break

        # Sort exact prefix matches first when query is provided
        if q:
            results.sort(
                key=lambda x: (
                    0 if x["ticker"] == q else (1 if x["ticker"].startswith(q) else 2),
                    x["ticker"],
                )
            )
        return results

    def update_cached_data(
        self,
        tickers: List[str],
        interval: str = "1d",
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Delegates cache updates strictly to ML_stock's data_loader.py."""
        cleaned = [t.upper().strip() for t in tickers if t and t.strip()]
        if not cleaned:
            raise ValueError("No ticker symbols provided for cache update.")

        # Invalidate cached raw pool so fresh bars are picked up
        self._raw_pool_dfs_cache = None
        self._featurized_pool_cache = None
        self._market_pool_cache = None

        if len(cleaned) == 1:
            sym = cleaned[0]
            df = self.loader.fetch_and_save(
                ticker=sym, interval=interval, force_refresh=force_refresh
            )
            meta = (
                self.loader.get_metadata(sym, interval=interval)
                if not df.empty
                else {}
            )
            return {
                "updated": [sym] if not df.empty else [],
                "rows": len(df),
                "metadata": meta,
            }

        dfs = self.loader.fetch_multiple(
            tickers=cleaned, interval=interval, force_refresh=force_refresh
        )
        updated = [k for k, v in dfs.items() if v is not None and not v.empty]
        return {
            "requested": len(cleaned),
            "updated_count": len(updated),
            "updated": updated,
        }

    def get_stock_detail(
        self,
        ticker: str,
        bars_limit: int = 320,
        auto_fetch: bool = False,
        model_run: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Loads stock OHLCV chart data via data_loader.py and enriches all stored predictions."""
        sym = ticker.upper().strip()
        info = self.get_ticker_info(sym)

        df = pd.DataFrame()
        parquet_meta: Dict[str, Any] = {}
        try:
            df = self.loader.load(ticker=sym, interval="1d", auto_fetch=auto_fetch)
            parquet_meta = self.loader.get_metadata(ticker=sym, interval="1d")
        except FileNotFoundError:
            if auto_fetch:
                df = self.loader.fetch_and_save(ticker=sym, interval="1d")
                if not df.empty:
                    parquet_meta = self.loader.get_metadata(ticker=sym, interval="1d")

        bars: List[Dict[str, Any]] = []
        if not df.empty:
            close_c = "Close" if "Close" in df.columns else df.columns[0]
            df = df.dropna(subset=[close_c]).copy()

        if not df.empty:
            sub_df = df.iloc[-bars_limit:] if bars_limit > 0 else df
            close_c = "Close" if "Close" in sub_df.columns else sub_df.columns[0]
            open_c = "Open" if "Open" in sub_df.columns else close_c
            high_c = "High" if "High" in sub_df.columns else close_c
            low_c = "Low" if "Low" in sub_df.columns else close_c
            vol_c = "Volume" if "Volume" in sub_df.columns else None

            for ts, row in sub_df.iterrows():
                c_val = float(row[close_c])
                o_val = float(row[open_c]) if pd.notna(row[open_c]) else c_val
                h_val = float(row[high_c]) if pd.notna(row[high_c]) else max(o_val, c_val)
                l_val = float(row[low_c]) if pd.notna(row[low_c]) else min(o_val, c_val)
                v_raw = row[vol_c] if vol_c is not None else None
                v_val = int(v_raw) if (v_raw is not None and pd.notna(v_raw) and math.isfinite(float(v_raw))) else 0

                bars.append(
                    {
                        "date": to_yyyy_mm_dd(ts),
                        "open": round(float(o_val), 4),
                        "high": round(float(h_val), 4),
                        "low": round(float(l_val), 4),
                        "close": round(float(c_val), 4),
                        "volume": int(v_val),
                    }
                )

        raw_preds = self.db.get_stock_predictions(sym, limit=200, model_run=model_run)
        enriched_preds = [
            enrich_prediction_with_realized(p, df) for p in raw_preds
        ]

        latest_bar = bars[-1] if bars else None
        prev_bar = bars[-2] if len(bars) >= 2 else None
        day_change_pct = None
        if latest_bar and prev_bar and prev_bar["close"] > 0:
            day_change_pct = round(
                (latest_bar["close"] - prev_bar["close"]) / prev_bar["close"], 6
            )

        return {
            **info,
            "in_parquet": not df.empty,
            "parquet_metadata": parquet_meta,
            "latest_bar": latest_bar,
            "day_change_pct": day_change_pct,
            "bars": bars,
            "predictions": enriched_preds,
        }

    def _get_candidate_pool_tickers(self, target_sym: str, max_pool_size: int = 260) -> List[str]:
        """Selects a diverse candidate ticker pool prioritizing US/global anchors + deterministic shuffle."""
        list_fn = getattr(self.loader, "list_stored_tickers", None)
        stored = list_fn(interval="1d") if callable(list_fn) else []
        if not stored:
            return []
        stored_set = set(stored)
        anchors = [
            "SPY", "QQQ", "IWM", "DIA", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
            "META", "TSLA", "BRK-B", "JPM", "LLY", "AVGO", "V", "XOM", "UNH", "MA", "HD",
            "^GSPC", "^NDX", "^DJI", "^VIX",
        ]
        candidates = [s for s in anchors if s in stored_set and s != target_sym]
        rng = np.random.default_rng(42)
        rem = [s for s in stored if s not in candidates and s != target_sym]
        if rem:
            candidates.extend(rng.permutation(rem).tolist())
        return candidates[:max_pool_size]

    def _load_raw_pool_dfs(
        self, candidates: List[str], min_bars: int = 60, tail_bars: int = 220
    ) -> Dict[str, pd.DataFrame]:
        """Loads and caches raw OHLCV tail DataFrames for candidate market context tickers."""
        if self._raw_pool_dfs_cache is not None and len(self._raw_pool_dfs_cache) >= min(32, len(candidates)):
            return self._raw_pool_dfs_cache

        raw_dfs: Dict[str, pd.DataFrame] = {}

        def _load_one(sym: str) -> Tuple[str, Optional[pd.DataFrame]]:
            try:
                df_c = self.loader.load(ticker=sym, interval="1d", auto_fetch=False)
                if df_c is not None and not df_c.empty and len(df_c) >= min_bars:
                    return sym, (df_c.iloc[-tail_bars:] if len(df_c) > tail_bars else df_c)
            except Exception:
                pass
            return sym, None

        with ThreadPoolExecutor(max_workers=8) as executor:
            for sym, df_c in executor.map(_load_one, candidates):
                if df_c is not None:
                    raw_dfs[sym] = df_c

        if raw_dfs:
            self._raw_pool_dfs_cache = raw_dfs
        return raw_dfs

    def _load_market_pool_as_of(
        self,
        target_ticker: str,
        lookback: int,
        fe: FeatureExtractor,
        as_of_date: Optional[str] = None,
        max_pool_size: int = 260,
        target_eval_df: Optional[pd.DataFrame] = None,
    ) -> List[Tuple[str, np.ndarray]]:
        """Loads market context pool with full 20-feature cross-sectional support, optionally sliced to as_of_date."""
        target_sym = target_ticker.upper().strip()
        active_cols = list(fe.feature_cols)
        has_cs = any(col in active_cols for col in CROSS_SECTIONAL_FEATURE_COLUMNS)
        tail_bars = max(220, lookback + 60)

        if not as_of_date and (
            self._market_pool_cache is not None
            and len(self._market_pool_cache) > 0
            and self._market_pool_cache[0][1].shape == (lookback, len(active_cols))
        ):
            return [
                item for item in self._market_pool_cache if item[0] != target_sym
            ]

        candidates = self._get_candidate_pool_tickers(target_sym, max_pool_size=max_pool_size)
        if not candidates:
            return []

        if has_cs:
            # Build raw panel (sliced to as_of_date if historical point-in-time) and run transform_universe
            base_raw = self._load_raw_pool_dfs(candidates, min_bars=lookback, tail_bars=tail_bars if not as_of_date else 4000)
            panel_raw: Dict[str, pd.DataFrame] = {}
            for sym, df_c in base_raw.items():
                if as_of_date:
                    filter_fn = getattr(self.loader, "_filter_date_range", None)
                    df_sliced = (
                        filter_fn(df_c, start=None, end=as_of_date)
                        if callable(filter_fn)
                        else df_c.loc[:as_of_date]
                    )
                else:
                    df_sliced = df_c
                if not df_sliced.empty and len(df_sliced) >= lookback:
                    panel_raw[sym] = df_sliced.iloc[-tail_bars:] if len(df_sliced) > tail_bars else df_sliced

            if target_eval_df is not None and not target_eval_df.empty:
                panel_raw[target_sym] = (
                    target_eval_df.iloc[-tail_bars:]
                    if len(target_eval_df) > tail_bars
                    else target_eval_df
                )

            if len(panel_raw) > 1:
                feat_dfs = fe.transform_universe(panel_raw, include_targets=False)
                if not as_of_date:
                    self._featurized_pool_cache = (tuple(active_cols), feat_dfs)
                pool: List[Tuple[str, np.ndarray]] = []
                for sym in candidates:
                    f_df = feat_dfs.get(sym)
                    if f_df is None or f_df.empty:
                        continue
                    clean_c = f_df.dropna(subset=active_cols)
                    if len(clean_c) >= lookback:
                        arr = clean_c.iloc[-lookback:][active_cols].values.astype(np.float32)
                        pool.append((sym, arr))
                if not as_of_date:
                    self._market_pool_cache = pool
                return [item for item in pool if item[0] != target_sym]

        # Fallback for 10/16-feature isolated models
        if not as_of_date:
            self._market_pool_cache = load_cached_market_context_pool(
                loader=self.loader,
                target_ticker=target_sym,
                lookback=lookback,
                fe=fe,
                max_pool_size=max_pool_size,
            )
            return [
                item for item in self._market_pool_cache if item[0] != target_sym
            ]

        pool_iso: List[Tuple[str, np.ndarray]] = []
        for sym in candidates[:max_pool_size]:
            try:
                df_c = self.loader.load(
                    ticker=sym, interval="1d", end=as_of_date, auto_fetch=False
                )
                if df_c.empty or len(df_c) < lookback:
                    continue
                feat_c = fe.transform(df_c, include_targets=False)
                clean_c = feat_c.dropna(subset=active_cols)
                if len(clean_c) >= lookback:
                    arr = clean_c.iloc[-lookback:][active_cols].values.astype(np.float32)
                    pool_iso.append((sym, arr))
            except Exception:
                continue
        return pool_iso

    def run_stock_prediction(
        self,
        ticker: str,
        as_of_date: Optional[str] = None,
        num_samples: int = 1,
        mc_dropout: bool = False,
        market_resampling: bool = True,
        refresh_data: bool = False,
        model_run: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Runs a PatchTST forecast on a stock, saves to Stock_app DB, and returns enriched result."""
        sym = ticker.upper().strip()
        screener, used_path, used_run_id = self._resolve_screener_and_run_id(model_run)
        model = screener.model
        hp = screener.hp
        lookback = screener.lookback
        quantiles = [float(q) for q in screener.quantiles]
        milestones = [int(m) for m in hp.get("milestones", [1, 2])]
        is_legacy_2day = milestones == [1, 2] and hp.get("milestones") is None

        if refresh_data:
            self.loader.fetch_and_save(ticker=sym, interval="1d")
            self._raw_pool_dfs_cache = None
            self._featurized_pool_cache = None
            self._market_pool_cache = None

        # Load full series via data_loader.py (auto_fetch=True if not yet cached)
        full_df = self.loader.load(ticker=sym, interval="1d", auto_fetch=True)
        if full_df.empty:
            raise ValueError(f"No historical market data available for '{sym}'.")

        # Slice if point-in-time historical prediction requested
        if as_of_date:
            eval_df = self.loader._filter_date_range(full_df, start=None, end=as_of_date)
        else:
            eval_df = full_df

        fe = FeatureExtractor(feature_cols=screener.feature_cols)
        has_cs = any(col in screener.feature_cols for col in CROSS_SECTIONAL_FEATURE_COLUMNS)
        is_market_query = isinstance(model, MarketQueryPatchTST)
        market_context_size = int(hp.get("market_context_size", 64))
        pool_target_size = max(140, market_context_size + 32)

        market_pool: List[Tuple[str, np.ndarray]] = []
        feat_df: Optional[pd.DataFrame] = None

        # If model uses 20 features (with cross-sectional excess returns & ranks) or MarketQueryPatchTST,
        # compute universe-aligned features so target & market context have genuine cross-sectional signals.
        if is_market_query or has_cs:
            market_pool = self._load_market_pool_as_of(
                target_ticker=sym,
                lookback=lookback,
                fe=fe,
                as_of_date=as_of_date,
                max_pool_size=pool_target_size,
                target_eval_df=eval_df,
            )
            if (
                not as_of_date
                and self._featurized_pool_cache is not None
                and self._featurized_pool_cache[0] == tuple(screener.feature_cols)
                and sym in self._featurized_pool_cache[1]
            ):
                feat_df = self._featurized_pool_cache[1][sym]
            elif has_cs:
                # Transform target ticker alongside reference pool so excess_return and return_rank are populated
                tail_bars = max(220, lookback + 60)
                candidates = self._get_candidate_pool_tickers(sym, max_pool_size=min(80, pool_target_size))
                base_raw = self._load_raw_pool_dfs(candidates, min_bars=lookback, tail_bars=tail_bars if not as_of_date else 4000)
                panel_raw: Dict[str, pd.DataFrame] = {}
                for c_sym, df_c in list(base_raw.items())[:80]:
                    df_s = (
                        self.loader._filter_date_range(df_c, start=None, end=as_of_date)
                        if as_of_date and hasattr(self.loader, "_filter_date_range")
                        else (df_c.loc[:as_of_date] if as_of_date else df_c)
                    )
                    if not df_s.empty and len(df_s) >= lookback:
                        panel_raw[c_sym] = df_s.iloc[-tail_bars:] if len(df_s) > tail_bars else df_s
                panel_raw[sym] = eval_df.iloc[-tail_bars:] if len(eval_df) > tail_bars else eval_df
                if len(panel_raw) > 1:
                    feat_dfs = fe.transform_universe(panel_raw, include_targets=False)
                    feat_df = feat_dfs.get(sym)

        if feat_df is None or feat_df.empty:
            bench_df = None
            if has_cs:
                try:
                    bench_df = self.loader.load(ticker="SPY", interval="1d", end=as_of_date, auto_fetch=False)
                except Exception:
                    bench_df = None
            feat_df = fe.transform(eval_df, include_targets=False, benchmark_df=bench_df)

        clean_df = feat_df.dropna(subset=screener.feature_cols)

        if len(clean_df) < lookback:
            raise ValueError(
                f"Insufficient clean history for {sym} (need {lookback} trading days, got {len(clean_df)})."
            )

        window_df = clean_df.iloc[-lookback:]
        x_np = window_df[screener.feature_cols].values.astype(np.float32)
        anchor_date = to_yyyy_mm_dd(window_df.index[-1])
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
                            if num_samples > 1 and market_resampling and len(market_pool) > n_take:
                                idx_sel = rng.choice(len(market_pool), size=n_take, replace=False)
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
                                m_meta = [meta_registry.get_metadata_indices(item[0]) for item in full_tuples]
                                for _ in range(pad_count):
                                    m_meta.append((0, 0, 0, 0))
                                meta_m_t = torch.tensor([m_meta], dtype=torch.long, device=dev)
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

        with self._inference_lock:
            try:
                sample_runs = _execute_forward_passes(screener.device)
            except Exception as exc:
                if _is_cuda_oom(exc) and screener.device.type != "cpu":
                    self._switch_to_cpu_on_oom()
                    screener.device = self.device
                    model.to(self.device)
                    sample_runs = _execute_forward_passes(self.device)
                else:
                    raise

        stacked = np.stack(sample_runs, axis=0)
        pred_returns = np.mean(stacked, axis=0)
        sample_std = np.std(stacked, axis=0) if num_samples > 1 else np.zeros_like(pred_returns)

        # Convert legacy incremental Day 2 return into cumulative log return if legacy checkpoint
        if is_legacy_2day and pred_returns.shape[0] >= 2:
            pred_returns = pred_returns.copy()
            pred_returns[1] = pred_returns[0] + pred_returns[1]

        cone, summary = build_cone_and_summary(
            anchor_date=anchor_date,
            anchor_close=anchor_close,
            milestones=milestones,
            quantiles=quantiles,
            pred_cum_returns=pred_returns,
            sample_std=sample_std,
        )

        info = self.get_ticker_info(sym)
        saved = self.db.save_prediction(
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
        )

        return enrich_prediction_with_realized(saved, full_df)

    def _screen_row_to_prediction_payload(
        self,
        row: Dict[str, Any],
        milestones: List[int],
        quantiles: List[float],
        screen_category: str,
        model_type: str,
        lookback: int,
    ) -> Dict[str, Any]:
        """Reconstructs full probability cone and summary from a MarketScreener result row."""
        anchor_date = to_yyyy_mm_dd(row["last_date"])
        anchor_close = float(row["last_close"])
        is_legacy = milestones == [1, 2] and "ret_1d_50" not in row

        q_round = [round(float(q), 2) for q in quantiles]
        pred_mat = np.zeros((len(milestones), len(quantiles)), dtype=np.float64)

        def _interp_quantile(q: float, v10: float, v50: float, v90: float) -> float:
            min_spread = 0.002
            if v90 - v10 < min_spread:
                v10 = min(v10, v50 - min_spread / 2)
                v90 = max(v90, v50 + min_spread / 2)
            if v50 < v10:
                v50 = 0.5 * (v10 + v90)
            if v50 > v90:
                v50 = 0.5 * (v10 + v90)

            if q <= 0.10:
                return v10 - (v50 - v10) * ((0.10 - q) / 0.40)
            elif q <= 0.50:
                return v10 + (v50 - v10) * ((q - 0.10) / 0.40)
            elif q <= 0.90:
                return v50 + (v90 - v50) * ((q - 0.50) / 0.40)
            else:
                return v90 + (v90 - v50) * ((q - 0.90) / 0.40)

        if is_legacy:
            r1_50 = float(row.get("day1_ret_50") or 0.0)
            c2_10 = float(row.get("cum2d_ret_10") or 0.0)
            c2_50 = float(row.get("cum2d_ret_50") or 0.0)
            c2_90 = float(row.get("cum2d_ret_90") or 0.0)
            half_sp = 0.5 * (c2_90 - c2_10)
            if half_sp <= 0.001:
                half_sp = max(0.5 * abs(float(row.get("volatility_spread") or 0.0)), 0.005)
            r1_10 = float(row.get("day1_ret_10", r1_50 - half_sp * 0.6))
            r1_90 = float(row.get("day1_ret_90", r1_50 + half_sp * 0.6))
            for q_i, q_val in enumerate(q_round):
                pred_mat[0, q_i] = _interp_quantile(q_val, r1_10, r1_50, r1_90)
                pred_mat[1, q_i] = _interp_quantile(q_val, c2_10, c2_50, c2_90)
        else:
            for h_i, m in enumerate(milestones):
                r10 = float(row.get(f"ret_{m}d_10") or 0.0)
                r50 = float(row.get(f"ret_{m}d_50") or 0.0)
                r90 = float(row.get(f"ret_{m}d_90") or 0.0)
                if r10 == 0.0 and r90 == 0.0:
                    if m == 1 and "day1_ret_50" in row and row.get("day1_ret_50") is not None:
                        r50 = float(row.get("day1_ret_50") or 0.0)
                        r10 = float(row.get("day1_ret_10") or (r50 - 0.01))
                        r90 = float(row.get("day1_ret_90") or (r50 + 0.01))
                    elif m == 2 and "cum2d_ret_50" in row and row.get("cum2d_ret_50") is not None:
                        r50 = float(row.get("cum2d_ret_50") or 0.0)
                        r10 = float(row.get("cum2d_ret_10") or (r50 - 0.01))
                        r90 = float(row.get("cum2d_ret_90") or (r50 + 0.01))

                r25 = row.get(f"ret_{m}d_25")
                r75 = row.get(f"ret_{m}d_75")
                r05 = row.get(f"ret_{m}d_05")
                r95 = row.get(f"ret_{m}d_95")

                for q_i, q_val in enumerate(q_round):
                    if q_val == 0.10:
                        pred_mat[h_i, q_i] = r10
                    elif q_val == 0.50:
                        pred_mat[h_i, q_i] = r50
                    elif q_val == 0.90:
                        pred_mat[h_i, q_i] = r90
                    elif q_val == 0.25 and r25 is not None:
                        pred_mat[h_i, q_i] = float(r25)
                    elif q_val == 0.75 and r75 is not None:
                        pred_mat[h_i, q_i] = float(r75)
                    elif q_val == 0.05 and r05 is not None:
                        pred_mat[h_i, q_i] = float(r05)
                    elif q_val == 0.95 and r95 is not None:
                        pred_mat[h_i, q_i] = float(r95)
                    else:
                        pred_mat[h_i, q_i] = _interp_quantile(q_val, r10, r50, r90)

        cone, summary = build_cone_and_summary(
            anchor_date=anchor_date,
            anchor_close=anchor_close,
            milestones=milestones,
            quantiles=quantiles,
            pred_cum_returns=pred_mat,
        )
        return {
            "ticker": str(row["ticker"]).upper().strip(),
            "name": str(row.get("name") or row["ticker"]),
            "sector": str(row.get("sector") or "Equities"),
            "universe": str(row.get("universe") or "custom"),
            "is_index": bool(row.get("is_index", False)),
            "anchor_date": anchor_date,
            "anchor_close": anchor_close,
            "screen_category": screen_category,
            "model_type": model_type,
            "lookback": lookback,
            "milestones": milestones,
            "quantiles": quantiles,
            "cone": cone,
            "summary": summary,
        }

    def run_market_screening(
        self,
        universe: str = "all",
        top_n: int = 10,
        min_price: float = 5.0,
        interval: str = "1d",
        batch_size: int = 128,
        refresh_data: bool = False,
        save_all_screened: bool = False,
        model_run: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Executes ML_stock MarketScreener and persists the screening call and hit predictions."""
        t0 = time.time()
        screener, used_path, used_run_id = self._resolve_screener_and_run_id(model_run)
        u_clean = universe.lower().strip() or "all"
        top_n = max(1, min(100, int(top_n)))
        min_price = max(0.0, float(min_price))

        tickers = screener.resolve_tickers(u_clean)
        if not tickers:
            raise ValueError(f"No tickers resolved for universe '{u_clean}'.")

        if refresh_data:
            self.loader.fetch_multiple(
                tickers=tickers, interval=interval, force_refresh=False
            )
            self._raw_pool_dfs_cache = None
            self._featurized_pool_cache = None
            self._market_pool_cache = None

        try:
            df_results = screener.screen(
                tickers=tickers,
                interval=interval,
                batch_size=int(batch_size),
                min_price=min_price,
            )
        except Exception as exc:
            if _is_cuda_oom(exc) and screener.device.type != "cpu":
                self._switch_to_cpu_on_oom()
                screener.device = self.device
                screener.model.to(self.device)
                df_results = screener.screen(
                    tickers=tickers,
                    interval=interval,
                    batch_size=int(batch_size),
                    min_price=min_price,
                )
            else:
                raise

        if df_results.empty:
            raise ValueError(
                f"Screening produced no valid records for universe '{u_clean}'."
            )

        milestones = [int(m) for m in screener.hp.get("milestones", [1, 2])]
        quantiles = [float(q) for q in screener.quantiles]
        has_20d = 20 in milestones
        has_3d = 3 in milestones
        has_5d = 5 in milestones

        stocks_df = df_results[~df_results["is_index"]].copy()
        idx_df = df_results[df_results["is_index"]].copy()

        top_bull_df = stocks_df.sort_values(by="cum2d_ret_50", ascending=False).head(top_n)
        top_bear_df = stocks_df.sort_values(by="cum2d_ret_50", ascending=True).head(top_n)
        top_vol_df = stocks_df.sort_values(by="volatility_spread", ascending=False).head(top_n)

        benchmark_order = [
            "^GSPC", "^DJI", "^IXIC", "^NDX", "^RUT", "^FTSE",
            "^GDAXI", "^FCHI", "^STOXX50E", "^N225", "^KS11", "^KS200", "^VIX",
        ]
        if not idx_df.empty:
            idx_df = idx_df.assign(
                _order=idx_df["ticker"].apply(
                    lambda s: benchmark_order.index(s) if s in benchmark_order else 99
                )
            ).sort_values(by="_order").drop(columns=["_order"])

        def clean_records(sub_df: pd.DataFrame) -> List[Dict[str, Any]]:
            if sub_df.empty:
                return []
            recs = sub_df.to_dict(orient="records")
            cleaned_recs: List[Dict[str, Any]] = []
            for r in recs:
                c_r: Dict[str, Any] = {}
                for k, v in r.items():
                    if isinstance(v, (np.floating, float)):
                        c_r[k] = round(float(v), 6) if not np.isnan(v) else 0.0
                    elif isinstance(v, (np.integer, int)):
                        c_r[k] = int(v)
                    elif isinstance(v, (np.bool_, bool)):
                        c_r[k] = bool(v)
                    else:
                        c_r[k] = v

                # Populate 3d and 5d convenience aliases
                if has_3d and "ret_3d_50" in c_r:
                    c_r["cum3d_ret_50"] = c_r.get("ret_3d_50")
                    c_r["cum3d_ret_10"] = c_r.get("ret_3d_10")
                    c_r["cum3d_ret_90"] = c_r.get("ret_3d_90")
                    c_r["price_3d_50"] = c_r.get("price_3d_50")
                if has_5d and "ret_5d_50" in c_r:
                    c_r["cum5d_ret_50"] = c_r.get("ret_5d_50")
                    c_r["cum5d_ret_10"] = c_r.get("ret_5d_10")
                    c_r["cum5d_ret_90"] = c_r.get("ret_5d_90")
                    c_r["price_5d_50"] = c_r.get("price_5d_50")

                # Clear false 0.0 20d placeholders when 20d is not an active milestone
                if not has_20d:
                    c_r["cum20d_ret_50"] = None
                    c_r["price_20d_10"] = None
                    c_r["price_20d_50"] = None
                    c_r["price_20d_90"] = None

                cleaned_recs.append(c_r)
            return cleaned_recs

        bull_list = clean_records(top_bull_df)
        bear_list = clean_records(top_bear_df)
        vol_list = clean_records(top_vol_df)
        idx_list = clean_records(idx_df)

        model_type = (
            "market_query"
            if isinstance(screener.model, MarketQueryPatchTST)
            else "patchtst"
        )
        lookback = int(screener.lookback)

        # Build prediction payloads for each unique hit (preserving primary hit category tags)
        hit_map: Dict[str, Dict[str, Any]] = {}
        category_tags: Dict[str, List[str]] = {}

        def register_hits(rows: List[Dict[str, Any]], cat_label: str) -> None:
            for r in rows:
                sym = str(r["ticker"]).upper().strip()
                category_tags.setdefault(sym, [])
                if cat_label not in category_tags[sym]:
                    category_tags[sym].append(cat_label)
                if sym not in hit_map:
                    hit_map[sym] = r

        register_hits(bull_list, "bullish")
        register_hits(bear_list, "bearish")
        register_hits(vol_list, "volatility")
        register_hits(idx_list, "index")

        if save_all_screened:
            register_hits(clean_records(stocks_df), "screened")

        hit_predictions: List[Dict[str, Any]] = []
        for sym, r in hit_map.items():
            cat_str = ",".join(category_tags.get(sym, ["screen"]))
            hit_predictions.append(
                self._screen_row_to_prediction_payload(
                    row=r,
                    milestones=milestones,
                    quantiles=quantiles,
                    screen_category=cat_str,
                    model_type=model_type,
                    lookback=lookback,
                )
            )

        duration = round(time.time() - t0, 3)
        results_payload = {
            "top_bullish": bull_list,
            "top_bearish": bear_list,
            "top_volatility": vol_list,
            "indexes": idx_list,
            "milestones": milestones,
            "quantiles": quantiles,
        }

        saved_run = self.db.save_screening_run(
            universe=u_clean,
            top_n=top_n,
            min_price=min_price,
            interval=interval,
            total_candidates=len(tickers),
            total_screened=len(df_results),
            checkpoint_path=str(used_path),
            duration_sec=duration,
            results_payload=results_payload,
            hit_predictions=hit_predictions,
            run_id=used_run_id,
        )
        return saved_run
