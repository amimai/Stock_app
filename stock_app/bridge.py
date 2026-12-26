"""Bridge coordinator connecting Stock_app to ML_stock and underlying services.

Coordinates ModelRegistry, MarketDataService, InferenceEngine, ScreeningService,
JobManager, RollingBacktester, and MultiPassScreener.
"""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch

from stock_app.config import (
    CHAMPION_RUN_ID,
    DESIGNATED_BEST_CHECKPOINTS,
    ML_STOCK_CHECKPOINT,
    ML_STOCK_CHECKPOINTS_DIR,
    ML_STOCK_CONFIG_DIR,
    ML_STOCK_DATA_DIR,
    ML_STOCK_DIR,
    STOCK_APP_DEVICE,
    STOCK_APP_MAX_GPU_MODELS,
)
from stock_app.db import StockAppDatabase

from stock_app.backtester import RollingBacktester
from stock_app.inference import (
    InferenceEngine,
    install_safe_meta_embedder_guard,
    is_cuda_oom,
    select_compute_device,
)
from stock_app.jobs import JobCancelledError, JobContext, JobManager
from stock_app.market_data import MarketDataService
from stock_app.model_registry import ModelRegistry
from stock_app.multi_pass_screener import MultiPassScreener
from stock_app.screening import ScreeningService

logger = logging.getLogger(__name__)


def _filter_supported_kwargs(
    fn: Callable[..., Any],
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Filters kwargs to those accepted by `fn` using inspect.signature.

    Preserves compatibility with legacy/stub callables that omit newer optional
    parameters without wrapping the invocation in `except TypeError` (which
    would swallow real internal bugs and re-run expensive inference).
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs

    params = sig.parameters.values()
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return kwargs

    accepted = {
        name
        for name, p in sig.parameters.items()
        if p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    dropped = [k for k in kwargs if k not in accepted]
    if dropped:
        logger.debug(
            "Filtering unsupported kwargs %s for %r",
            dropped,
            getattr(fn, "__qualname__", repr(fn)),
        )
    return {k: v for k, v in kwargs.items() if k in accepted}


class MLStockBridge:
    """Coordinator interfacing with ML_stock data, models, and screener services."""

    def __init__(self, db: StockAppDatabase) -> None:
        self._db: StockAppDatabase = db
        self._lock = threading.RLock()
        self._switch_lock = threading.RLock()

        self.registry = ModelRegistry(
            checkpoints_dir=ML_STOCK_CHECKPOINTS_DIR,
            default_checkpoint=ML_STOCK_CHECKPOINT,
        )
        self.market_data = MarketDataService(
            data_dir=ML_STOCK_DATA_DIR,
            config_dir=ML_STOCK_CONFIG_DIR,
        )
        self.inference = InferenceEngine(
            registry=self.registry,
            market_data=self.market_data,
            device_pref=STOCK_APP_DEVICE,
            max_gpu_models=STOCK_APP_MAX_GPU_MODELS,
            data_dir=self.market_data.data_dir,
            config_dir=self.market_data.config_dir,
        )
        self.screening = ScreeningService(
            registry=self.registry,
            market_data=self.market_data,
            inference_engine=self.inference,
        )

        self._inference_lock = self.inference.inference_lock

        # Extended background jobs, backtester, and multi-pass screener services
        self._jobs: JobManager = JobManager(max_workers=2)
        self._backtester: RollingBacktester = RollingBacktester(
            self.registry, self.market_data, self.inference
        )
        self._multi_screener: MultiPassScreener = MultiPassScreener(
            self.registry, self.market_data, self.inference
        )

        # Resolve active model run from database settings or default to champion
        saved_active = self._db.get_setting("active_run_id", None)
        if not saved_active or saved_active == "default":
            if self.registry.should_prefer_champion_over_root():
                self._active_run_id = CHAMPION_RUN_ID
                self._db.set_setting("active_run_id", self._active_run_id)
            else:
                self._active_run_id = saved_active or "default"
        else:
            self._active_run_id = saved_active

        # Check if saved_active is a valid ensemble configuration in DB
        is_saved_ensemble = False
        if hasattr(self._db, "get_model_config"):
            try:
                cfg = self._db.get_model_config(self._active_run_id)
                if cfg is not None:
                    is_saved_ensemble = True
            except Exception:
                pass

        if is_saved_ensemble:
            # Keep active_run_id pointing to the ensemble, default checkpoint as fallback
            self._checkpoint_path = self.registry.default_checkpoint.resolve()
        else:
            try:
                self._checkpoint_path = self.registry.resolve_checkpoint_path(
                    self._active_run_id
                )
            except Exception:
                self._active_run_id = "default"
                self._checkpoint_path = self.registry.default_checkpoint.resolve()

    @property
    def active_run_id(self) -> str:
        with self._lock:
            return self._active_run_id

    @active_run_id.setter
    def active_run_id(self, value: str) -> None:
        with self._lock:
            self._active_run_id = value

    @property
    def checkpoint_path(self) -> Path:
        with self._lock:
            return self._checkpoint_path

    @checkpoint_path.setter
    def checkpoint_path(self, value: Path) -> None:
        with self._lock:
            self._checkpoint_path = value

    def get_active_model_snapshot(self) -> Tuple[str, Path]:
        """Returns an atomic (active_run_id, checkpoint_path) pair."""
        with self._lock:
            return self._active_run_id, self._checkpoint_path

    @property
    def db(self) -> StockAppDatabase:
        return self._db

    @property
    def data_dir(self) -> Path:
        return self.market_data.data_dir

    @property
    def config_dir(self) -> Path:
        return self.market_data.config_dir

    @property
    def checkpoints_dir(self) -> Path:
        return self.registry.checkpoints_dir

    @property
    def device_name(self) -> str:
        return self.inference.device_name

    @device_name.setter
    def device_name(self, val: str) -> None:
        self.inference.device_name = val

    @property
    def device(self) -> torch.device:
        return self.inference.device

    @device.setter
    def device(self, val: torch.device) -> None:
        self.inference.device = val

    @property
    def loader(self) -> Any:
        return self.market_data.loader

    @loader.setter
    def loader(self, val: Any) -> None:
        self.market_data.loader = val

    @property
    def universe_mgr(self) -> Any:
        return self.market_data.universe_mgr

    @property
    def meta_lookup(self) -> Dict[str, Dict[str, str]]:
        return self.market_data.meta_lookup

    @property
    def _screeners(self) -> Any:
        return self.inference._screeners

    @property
    def _market_pool_cache(self) -> Optional[List[Tuple[str, np.ndarray]]]:
        return self.market_data._legacy_market_pool_cache

    @_market_pool_cache.setter
    def _market_pool_cache(self, val: Optional[List[Tuple[str, np.ndarray]]]) -> None:
        self.market_data._legacy_market_pool_cache = val

    @property
    def _raw_pool_dfs_cache(self) -> Optional[Dict[str, pd.DataFrame]]:
        return self.market_data._legacy_raw_pool_dfs_cache

    @_raw_pool_dfs_cache.setter
    def _raw_pool_dfs_cache(self, val: Optional[Dict[str, pd.DataFrame]]) -> None:
        self.market_data._legacy_raw_pool_dfs_cache = val

    @property
    def _featurized_pool_cache(
        self,
    ) -> Optional[Tuple[Tuple[str, ...], Dict[str, pd.DataFrame]]]:
        return self.market_data._legacy_featurized_pool_cache

    @_featurized_pool_cache.setter
    def _featurized_pool_cache(
        self, val: Optional[Tuple[Tuple[str, ...], Dict[str, pd.DataFrame]]]
    ) -> None:
        self.market_data._legacy_featurized_pool_cache = val

    @property
    def jobs(self) -> Any:
        if self._jobs is None:
            self._jobs = JobManager(max_workers=2)
        return self._jobs

    @jobs.setter
    def jobs(self, val: Any) -> None:
        self._jobs = val

    @property
    def backtester(self) -> Any:
        if self._backtester is None:
            try:
                from stock_app.backtester import RollingBacktester as _RB

                self._backtester = _RB(
                    self.registry, self.market_data, self.inference
                )
            except Exception:
                pass
        return self._backtester

    @backtester.setter
    def backtester(self, val: Any) -> None:
        self._backtester = val

    @property
    def multi_screener(self) -> Any:
        if self._multi_screener is None:
            try:
                from stock_app.multi_pass_screener import MultiPassScreener as _MPS

                self._multi_screener = _MPS(
                    self.registry, self.market_data, self.inference
                )
            except Exception:
                pass
        return self._multi_screener

    @multi_screener.setter
    def multi_screener(self, val: Any) -> None:
        self._multi_screener = val

    def resolve_checkpoint_path(self, run_id: Optional[str] = None) -> Path:
        return self.registry.resolve_checkpoint_path(run_id)

    def _resolve_checkpoint_path(self, run_id: Optional[str] = None) -> Path:
        return self.resolve_checkpoint_path(run_id)

    def _resolve_run_folder(self, run_id: str) -> Path:
        return self.registry.resolve_run_folder(run_id)

    def resolve_screener_and_run_id(
        self, model_run: Optional[str] = None
    ) -> Tuple[Any, Path, str]:
        active_run_id, _ = self.get_active_model_snapshot()
        return self.inference.resolve_screener_and_run_id(
            model_run, active_run_id=active_run_id
        )

    def _resolve_screener_and_run_id(
        self, model_run: Optional[str] = None
    ) -> Tuple[Any, Path, str]:
        return self.resolve_screener_and_run_id(model_run)

    def _ensure_screener(self) -> Any:
        _, ckpt_path = self.get_active_model_snapshot()
        return self.inference.get_screener_for_path(ckpt_path)

    def _get_screener_for_path(self, ckpt_path: Path) -> Any:
        return self.inference.get_screener_for_path(ckpt_path)

    def _should_prefer_champion_over_root(self) -> bool:
        return self.registry.should_prefer_champion_over_root()

    def _switch_to_cpu_on_oom(self) -> None:
        self.inference.switch_to_cpu_on_oom()

    def _load_market_pool_as_of(
        self,
        target_ticker: str,
        lookback: int,
        fe: Any,
        as_of_date: Optional[str] = None,
        max_pool_size: int = 260,
        target_eval_df: Optional[pd.DataFrame] = None,
        interval: str = "1d",
    ) -> List[Tuple[str, np.ndarray]]:
        return self.market_data.load_market_pool_as_of(
            target_ticker=target_ticker,
            lookback=lookback,
            fe=fe,
            as_of_date=as_of_date,
            max_pool_size=max_pool_size,
            target_eval_df=target_eval_df,
            interval=interval,
        )

    def _screen_row_to_prediction_payload(
        self,
        row: Dict[str, Any],
        milestones: List[int],
        quantiles: List[float],
        screen_category: str,
        model_type: str,
        lookback: int,
        horizon_unit: str = "d",
    ) -> Dict[str, Any]:
        return self.screening.screen_row_to_prediction_payload(
            row=row,
            milestones=milestones,
            quantiles=quantiles,
            screen_category=screen_category,
            model_type=model_type,
            lookback=lookback,
            horizon_unit=horizon_unit,
        )

    def invalidate_caches(self) -> None:
        """Invalidates market data, registry, and backtester caches."""
        self.market_data.invalidate_caches()
        self.registry.invalidate_caches()
        if self._backtester is not None and hasattr(self._backtester, "invalidate_cache"):
            self._backtester.invalidate_cache()

    def list_available_models(self) -> List[Dict[str, Any]]:
        """Lists available models with db integration fallback."""
        active_run_id, _ = self.get_active_model_snapshot()
        try:
            return self.registry.list_available_models(
                active_run_id=active_run_id, db=self._db
            )
        except TypeError:
            return self.registry.list_available_models(
                active_run_id=active_run_id
            )

    def get_model_detail(self, run_id: str) -> Dict[str, Any]:
        """Returns model detail for checkpoint or saved ensemble."""
        clean_id = (run_id or "").strip()
        if ".." in clean_id or clean_id.startswith("/") or clean_id.startswith("\\"):
            return {
                "ok": False,
                "error": f"Model run '{run_id}' not found.",
            }

        active_run_id, _ = self.get_active_model_snapshot()
        try:
            return self.registry.get_model_detail(
                clean_id, active_run_id=active_run_id, db=self._db
            )
        except TypeError:
            return self.registry.get_model_detail(
                clean_id, active_run_id=active_run_id
            )

    def get_model_evaluations(self, run_id: str, limit: int = 25) -> Dict[str, Any]:
        """Returns stored SQLite evaluations plus any synthesized checkpoint NPZ evaluation."""
        clean_id = (run_id or "").strip()
        if ".." in clean_id or clean_id.startswith("/") or clean_id.startswith("\\"):
            return {
                "ok": False,
                "error": f"Model run '{run_id}' not found.",
            }
        if hasattr(self.registry, "get_model_evaluations_history"):
            active_run_id, _ = self.get_active_model_snapshot()
            return self.registry.get_model_evaluations_history(
                clean_id, active_run_id=active_run_id, db=self._db, limit=limit
            )
        detail = self.get_model_detail(clean_id)
        if not detail.get("ok"):
            return detail
        evals = list(detail.get("evaluations_history") or [])[: max(1, int(limit))]
        return {
            "ok": True,
            "run_id": detail.get("run_id", clean_id),
            "kind": detail.get("kind", "single"),
            "count": len(evals),
            "evaluations": evals,
        }

    def set_active_model(
        self, run_id: str, promote_to_root: bool = False
    ) -> Dict[str, Any]:
        """Switches the active model used for subsequent predictions and screening calls."""
        clean_id = (run_id or "").strip()
        if not clean_id:
            raise ValueError("Model run_id cannot be empty")

        with self._switch_lock:
            if clean_id in ("default", "root"):
                target_path = self.registry.default_checkpoint.resolve()
                screener = self.inference.get_screener_for_path(target_path)
                self._db.set_setting("active_run_id", "default")
                with self._lock:
                    self._active_run_id = "default"
                    self._checkpoint_path = target_path
                self.market_data.invalidate_caches()
                return {
                    "ok": True,
                    "active_run_id": "default",
                    "checkpoint_path": str(target_path),
                    "model_type": screener.hp.get("model_type", "patchtst"),
                    "milestones": [int(m) for m in screener.hp.get("milestones", [1, 2])],
                    "num_features": int(
                        screener.hp.get("num_features", len(screener.feature_cols))
                    ),
                    "promoted_to_root": False,
                }

            if ".." in clean_id or clean_id.startswith("/") or clean_id.startswith("\\"):
                raise ValueError(f"Path traversal detected in model run_id: '{run_id}'")

            # Check if clean_id is a saved ensemble in database
            ens_cfg: Optional[Dict[str, Any]] = None
            if hasattr(self._db, "get_model_config"):
                try:
                    ens_cfg = self._db.get_model_config(clean_id)
                except Exception:
                    ens_cfg = None

            if ens_cfg is not None:
                if promote_to_root:
                    raise ValueError(
                        "Cannot promote a multi-model ensemble to single root checkpoint."
                    )
                fallback_path = self.registry.default_checkpoint.resolve()
                self._db.set_setting("active_run_id", clean_id)
                with self._lock:
                    self._active_run_id = clean_id
                    self._checkpoint_path = fallback_path
                self.market_data.invalidate_caches()
                return {
                    "ok": True,
                    "active_run_id": clean_id,
                    "checkpoint_path": str(fallback_path),
                    "kind": "ensemble",
                    "name": ens_cfg.get("name", clean_id),
                    "model_type": "ensemble",
                    "milestones": [
                        int(m) for m in ens_cfg.get("milestones", [1, 2, 5, 20])
                    ],
                    "quantiles": ens_cfg.get("quantiles", [0.1, 0.5, 0.9]),
                    "num_features": 0,
                    "members": ens_cfg.get("members", []),
                    "promoted_to_root": False,
                }

            # Single checkpoint model switch: validate & load BEFORE mutating state
            target_path = self.registry.resolve_checkpoint_path(clean_id)
            if not target_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint for run '{clean_id}' not found at {target_path}"
                )
            screener = self.inference.get_screener_for_path(target_path)

            if promote_to_root:
                self.registry.promote_checkpoint_to_root(target_path)
                self.inference.evict_path(self.registry.default_checkpoint)

            self._db.set_setting("active_run_id", clean_id)
            with self._lock:
                self._active_run_id = clean_id
                self._checkpoint_path = target_path
            self.market_data.invalidate_caches()

            return {
                "ok": True,
                "active_run_id": clean_id,
                "checkpoint_path": str(target_path),
                "model_type": screener.hp.get("model_type", "patchtst"),
                "milestones": [int(m) for m in screener.hp.get("milestones", [1, 2])],
                "num_features": int(
                    screener.hp.get("num_features", len(screener.feature_cols))
                ),
                "promoted_to_root": promote_to_root,
            }

    def list_universe_catalog(self) -> Dict[str, Any]:
        """Lists universe catalog including presets and available constituents."""
        if hasattr(self.market_data, "list_universe_catalog"):
            try:
                return self.market_data.list_universe_catalog(db=self._db)
            except TypeError:
                return self.market_data.list_universe_catalog()

        universes = self.market_data.universe_mgr.list_universes()
        return {
            "universes": universes,
            "count": len(universes),
            "presets": {
                "all": "All Tracked Equities",
                "us_core": "S&P 500 & Mega-caps",
                "etfs": "Major Macro & Sector ETFs",
            },
        }

    def preview_ensemble(
        self,
        member_run_ids: List[str],
        optimizer_mode: str = "composite_ic_calib",
        manual_weights: Optional[Dict[str, float]] = None,
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        save_config: Optional[Dict[str, Any]] = None,
        force_recompute: bool = False,
        job_ctx: Any = None,
        screen_mode: str = "single",
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        ranking_mode: str = "q50",
        risk_free_rate: float = 0.04,
        compare_single_vs_multipass: bool = False,
        long_k: Optional[int] = None,
        short_k: int = 0,
        short_borrow_rate: float = 0.005,
        compare_long_short: bool = False,
    ) -> Dict[str, Any]:
        """Evaluates or previews ensemble combination across 63d rolling window."""
        if self.backtester is None:
            raise RuntimeError("RollingBacktester service is not available")
        return self.backtester.preview_or_evaluate_ensemble(
            db=self._db,
            member_run_ids=member_run_ids,
            optimizer_mode=optimizer_mode,
            manual_weights=manual_weights,
            trading_days=trading_days,
            queries_per_date=queries_per_date,
            full_universe=full_universe,
            top_k=top_k,
            save_config=save_config,
            force_recompute=force_recompute,
            job_ctx=job_ctx,
            screen_mode=screen_mode,
            num_passes=num_passes,
            cohort_fraction=cohort_fraction,
            ranking_mode=ranking_mode,
            risk_free_rate=risk_free_rate,
            compare_single_vs_multipass=compare_single_vs_multipass,
            long_k=long_k,
            short_k=short_k,
            short_borrow_rate=short_borrow_rate,
            compare_long_short=compare_long_short,
        )

    def save_ensemble_config(
        self,
        config_id: Optional[str] = None,
        name: str = "",
        members: Optional[List[Dict[str, Any]]] = None,
        optimizer_mode: str = "composite_ic_calib",
        resolution: str = "1d",
        horizon_unit: str = "d",
        milestones: Optional[List[int]] = None,
        quantiles: Optional[List[float]] = None,
        notes: str = "",
        is_pinned: bool = False,
    ) -> Dict[str, Any]:
        """Saves a configured ensemble to the database catalog."""
        if not name:
            name = config_id or "Ensemble"
        clean_id = (config_id or "").strip()
        if not clean_id:
            slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "ens"
            ts = time.strftime("%Y%m%d_%H%M%S")
            clean_id = f"ens_{ts}_{slug}"

        if not hasattr(self._db, "save_model_config"):
            raise RuntimeError("Database schema does not support save_model_config")

        return self._db.save_model_config(
            config_id=clean_id,
            name=name,
            kind="ensemble",
            resolution=resolution,
            horizon_unit=horizon_unit,
            milestones=milestones or [1, 2, 5, 20],
            quantiles=quantiles or [0.1, 0.5, 0.9],
            members=members or [],
            optimizer_mode=optimizer_mode,
            notes=notes,
            is_pinned=is_pinned,
        )

    def delete_ensemble_config(self, config_id: str) -> bool:
        """Deletes an ensemble configuration and resets active model if deleted."""
        clean_id = (config_id or "").strip()
        if not clean_id:
            return False
        with self._switch_lock:
            deleted = False
            if hasattr(self._db, "delete_model_config"):
                deleted = self._db.delete_model_config(clean_id)

            active_run_id, _ = self.get_active_model_snapshot()
            if active_run_id == clean_id:
                if self.registry.should_prefer_champion_over_root():
                    self.set_active_model(CHAMPION_RUN_ID)
                else:
                    self.set_active_model("default")
            return deleted

    def evaluate_models(
        self,
        run_ids: List[str],
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        force_recompute: bool = False,
        job_ctx: Any = None,
        screen_mode: str = "single",
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        ranking_mode: str = "q50",
        risk_free_rate: float = 0.04,
        compare_single_vs_multipass: bool = False,
        long_k: Optional[int] = None,
        short_k: int = 0,
        short_borrow_rate: float = 0.005,
        compare_long_short: bool = False,
    ) -> Dict[str, Any]:
        """Evaluates single models or ensembles over a rolling standardized test window."""
        if self.backtester is None:
            raise RuntimeError("RollingBacktester service is not available")

        if hasattr(self.backtester, "evaluate_models"):
            return self.backtester.evaluate_models(
                db=self._db,
                run_ids=run_ids,
                trading_days=trading_days,
                queries_per_date=queries_per_date,
                full_universe=full_universe,
                top_k=top_k,
                force_recompute=force_recompute,
                job_ctx=job_ctx,
                screen_mode=screen_mode,
                num_passes=num_passes,
                cohort_fraction=cohort_fraction,
                ranking_mode=ranking_mode,
                risk_free_rate=risk_free_rate,
                compare_single_vs_multipass=compare_single_vs_multipass,
                long_k=long_k,
                short_k=short_k,
                short_borrow_rate=short_borrow_rate,
                compare_long_short=compare_long_short,
            )

        results: Dict[str, Any] = {}
        total = len(run_ids)
        for idx, run_id in enumerate(run_ids):
            if job_ctx:
                if getattr(job_ctx, "check_cancelled", None):
                    job_ctx.check_cancelled()
                if getattr(job_ctx, "update", None):
                    job_ctx.update(
                        progress=idx / max(1, total),
                        message=f"Evaluating model {idx + 1}/{total}: {run_id}",
                        current_step=idx,
                        total_steps=total,
                    )
            eval_res = self.backtester.evaluate_single_model(
                db=self._db,
                run_id=run_id,
                trading_days=trading_days,
                queries_per_date=queries_per_date,
                full_universe=full_universe,
                top_k=top_k,
                force_recompute=force_recompute,
                job_ctx=job_ctx,
            )
            results[run_id] = eval_res

        if job_ctx and getattr(job_ctx, "update", None):
            job_ctx.update(
                progress=1.0,
                message=f"Completed evaluations for {total} models",
                current_step=total,
                total_steps=total,
            )
        return {"ok": True, "evaluated_models": results, "count": len(results)}

    def retest_all_configurations(
        self,
        trading_days: int = 63,
        queries_per_date: int = 256,
        full_universe: bool = False,
        top_k: int = 5,
        force_recompute: bool = True,
        job_ctx: Any = None,
        screen_mode: str = "single",
        num_passes: int = 1,
        cohort_fraction: float = 1.0,
        ranking_mode: str = "q50",
        risk_free_rate: float = 0.04,
        compare_single_vs_multipass: bool = False,
        long_k: Optional[int] = None,
        short_k: int = 0,
        short_borrow_rate: float = 0.005,
        compare_long_short: bool = False,
    ) -> Dict[str, Any]:
        """Retests all saved single checkpoints and ensembles across the latest 3M window."""
        if self.backtester is None:
            raise RuntimeError("RollingBacktester service is not available")

        return self.backtester.retest_all_saved_configs(
            db=self._db,
            trading_days=trading_days,
            queries_per_date=queries_per_date,
            full_universe=full_universe,
            top_k=top_k,
            force_recompute=force_recompute,
            job_ctx=job_ctx,
            screen_mode=screen_mode,
            num_passes=num_passes,
            cohort_fraction=cohort_fraction,
            ranking_mode=ranking_mode,
            risk_free_rate=risk_free_rate,
            compare_single_vs_multipass=compare_single_vs_multipass,
            long_k=long_k,
            short_k=short_k,
            short_borrow_rate=short_borrow_rate,
            compare_long_short=compare_long_short,
        )

    def get_system_status(self) -> Dict[str, Any]:
        """Returns ML_stock connection status, model info, and Parquet cache stats."""
        active_run_id, ckpt_path = self.get_active_model_snapshot()
        list_fn = getattr(self.loader, "list_stored_tickers", None)
        stored = list_fn(interval="1d") if callable(list_fn) else []
        universes = self.market_data.universe_mgr.list_universes()
        ckpt_exists = ckpt_path.exists()
        model_info: Dict[str, Any] = {"checkpoint_exists": ckpt_exists}

        # Check if active model is a saved ensemble
        if hasattr(self._db, "get_model_config"):
            cfg = self._db.get_model_config(active_run_id)
            if cfg is not None:
                model_info.update(
                    {
                        "model_type": "ensemble",
                        "kind": "ensemble",
                        "name": cfg.get("name", active_run_id),
                        "resolution": cfg.get("resolution", "1d"),
                        "horizon_unit": cfg.get("horizon_unit", "d"),
                        "milestones": cfg.get("milestones", [1, 2, 5, 20]),
                        "quantiles": cfg.get("quantiles", [0.1, 0.5, 0.9]),
                        "members": cfg.get("members", []),
                        "optimizer_mode": cfg.get("optimizer_mode", "composite_ic_calib"),
                        "device": self.device_name,
                        "active_run_id": active_run_id,
                    }
                )

        if "model_type" not in model_info and ckpt_exists:
            try:
                scr = self.inference.get_screener_for_path(ckpt_path)
                hp = scr.hp
                champ_info = DESIGNATED_BEST_CHECKPOINTS.get(active_run_id)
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
                        "active_run_id": active_run_id,
                        "champion_role": champ_info["role"] if champ_info else None,
                    }
                )
            except Exception as exc:
                model_info["error"] = str(exc)

        db_counts = self._db.get_counts() if hasattr(self._db, "get_counts") else {}
        return {
            "ml_stock_dir": str(ML_STOCK_DIR),
            "data_dir": str(self.data_dir),
            "checkpoints_dir": str(self.checkpoints_dir),
            "checkpoint_path": str(ckpt_path),
            "active_run_id": active_run_id,
            "parquet_ticker_count": len(stored),
            "universes": universes,
            "model": model_info,
            "db_counts": db_counts,
        }

    def get_ticker_info(self, ticker: str) -> Dict[str, Any]:
        return self.market_data.get_ticker_info(ticker)

    def search_parquet_tickers(
        self,
        query: str = "",
        universe: str = "all",
        limit: int = 100,
        interval: str = "1d",
    ) -> List[Dict[str, Any]]:
        return self.market_data.search_parquet_tickers(
            db=self._db, query=query, universe=universe, limit=limit, interval=interval
        )

    def update_cached_data(
        self,
        tickers: List[str],
        interval: str = "1d",
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        try:
            return self.market_data.update_cached_data(
                tickers=tickers, interval=interval, force_refresh=force_refresh
            )
        finally:
            if self._backtester is not None and hasattr(
                self._backtester, "invalidate_cache"
            ):
                self._backtester.invalidate_cache()

    def get_stock_detail(
        self,
        ticker: str,
        bars_limit: int = 320,
        auto_fetch: bool = False,
        model_run: Optional[str] = None,
        interval: str = "1d",
    ) -> Dict[str, Any]:
        return self.market_data.get_stock_detail(
            db=self._db,
            ticker=ticker,
            bars_limit=bars_limit,
            auto_fetch=auto_fetch,
            model_run=model_run,
            interval=interval,
        )

    def run_stock_prediction(
        self,
        ticker: str,
        as_of_date: Optional[str] = None,
        num_samples: int = 1,
        mc_dropout: bool = False,
        market_resampling: bool = True,
        refresh_data: bool = False,
        model_run: Optional[str] = None,
        interval: str = "1d",
        ensemble_members: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Runs single-model or multi-model ensemble forecast for ticker."""
        active_run_id, _ = self.get_active_model_snapshot()
        resolved_members = ensemble_members
        resolved_run = model_run

        # If model_run not explicitly provided and active model is a saved ensemble
        if not resolved_run and not resolved_members:
            if hasattr(self._db, "get_model_config"):
                try:
                    cfg = self._db.get_model_config(active_run_id)
                    if cfg and cfg.get("kind") == "ensemble":
                        resolved_members = cfg.get("members", [])
                        resolved_run = active_run_id
                except Exception:
                    pass

        kwargs: Dict[str, Any] = {
            "db": self._db,
            "ticker": ticker,
            "as_of_date": as_of_date,
            "num_samples": num_samples,
            "mc_dropout": mc_dropout,
            "market_resampling": market_resampling,
            "refresh_data": refresh_data,
            "model_run": resolved_run,
            "active_run_id": active_run_id,
            "interval": interval,
        }
        if resolved_members is not None:
            kwargs["ensemble_members"] = resolved_members

        filtered_kwargs = _filter_supported_kwargs(
            self.inference.run_stock_prediction, kwargs
        )
        return self.inference.run_stock_prediction(**filtered_kwargs)

    def run_market_screening(
        self,
        universe: str = "all",
        universes: Optional[Any] = None,
        top_n: int = 10,
        min_price: float = 5.0,
        min_adv_usd: float = 0.0,
        interval: str = "auto",
        batch_size: int = 128,
        refresh_data: bool = False,
        save_all_screened: bool = False,
        model_run: Optional[str] = None,
        ensemble_members: Optional[List[Dict[str, Any]]] = None,
        num_passes: int = 1,
        cohort_fraction: float = 0.5,
        ranking_mode: str = "q50",
        target_horizon: Optional[Union[int, str]] = None,
        require_term_alignment: bool = False,
        max_per_sector: int = 0,
        allow_partial_daily: bool = False,
        job_ctx: Any = None,
    ) -> Dict[str, Any]:
        """Runs market screening delegating to multi-pass screener when available."""
        if job_ctx is not None and hasattr(job_ctx, "check_cancelled"):
            job_ctx.check_cancelled()

        active_run_id, _ = self.get_active_model_snapshot()
        target_universes = universes if universes is not None else universe

        if self.multi_screener is not None and callable(
            getattr(self.multi_screener, "run_screen", None)
        ):
            try:
                return self.multi_screener.run_screen(
                    db=self._db,
                    universes=target_universes,
                    model_run=model_run,
                    ensemble_members=ensemble_members,
                    active_run_id=active_run_id,
                    top_n=top_n,
                    min_price=min_price,
                    min_adv_usd=min_adv_usd,
                    interval=interval,
                    batch_size=batch_size,
                    refresh_data=refresh_data,
                    save_all_screened=save_all_screened,
                    num_passes=num_passes,
                    cohort_fraction=cohort_fraction,
                    ranking_mode=ranking_mode,
                    target_horizon=target_horizon,
                    require_term_alignment=require_term_alignment,
                    max_per_sector=max_per_sector,
                    allow_partial_daily=allow_partial_daily,
                    job_ctx=job_ctx,
                )
            except JobCancelledError:
                raise
            except (ImportError, NotImplementedError) as exc:
                logger.warning(
                    "multi_screener.run_screen unavailable, falling back to legacy screening: %s",
                    exc,
                )

        if job_ctx is not None and hasattr(job_ctx, "check_cancelled"):
            job_ctx.check_cancelled()

        # Fallback to standard screening service (only when multi_screener is unavailable)
        legacy_universe = target_universes
        if isinstance(legacy_universe, list):
            legacy_universe = legacy_universe[0] if legacy_universe else "all"

        return self.screening.run_market_screening(
            db=self._db,
            universe=str(legacy_universe),
            top_n=top_n,
            min_price=min_price,
            interval=interval,
            batch_size=batch_size,
            refresh_data=refresh_data,
            save_all_screened=save_all_screened,
            model_run=model_run,
            active_run_id=active_run_id,
            target_horizon=target_horizon,
            ensemble_members=ensemble_members,
            allow_partial_daily=allow_partial_daily,
            job_ctx=job_ctx,
        )
