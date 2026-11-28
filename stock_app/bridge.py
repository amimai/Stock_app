"""Bridge coordinator connecting Stock_app to ML_stock and underlying services.

Coordinates ModelRegistry, MarketDataService, InferenceEngine, and ScreeningService.
"""

from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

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

from stock_app.inference import (
    InferenceEngine,
    install_safe_meta_embedder_guard,
    is_cuda_oom,
    select_compute_device,
)
from stock_app.market_data import MarketDataService
from stock_app.model_registry import ModelRegistry
from stock_app.screening import ScreeningService

logger = logging.getLogger(__name__)


class MLStockBridge:
    """Coordinator interfacing with ML_stock data, models, and screener services."""

    def __init__(self, db: StockAppDatabase) -> None:
        self._db: StockAppDatabase = db
        self._lock = threading.RLock()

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

        # Resolve active model run from database settings or default to champion
        saved_active = self._db.get_setting("active_run_id", None)
        if not saved_active or saved_active == "default":
            if self.registry.should_prefer_champion_over_root():
                self.active_run_id = CHAMPION_RUN_ID
                self._db.set_setting("active_run_id", self.active_run_id)
            else:
                self.active_run_id = saved_active or "default"
        else:
            self.active_run_id = saved_active

        try:
            self.checkpoint_path: Path = self.registry.resolve_checkpoint_path(
                self.active_run_id
            )
        except Exception:
            self.active_run_id = "default"
            self.checkpoint_path = self.registry.default_checkpoint.resolve()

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

    def resolve_checkpoint_path(self, run_id: Optional[str] = None) -> Path:
        return self.registry.resolve_checkpoint_path(run_id)

    def _resolve_checkpoint_path(self, run_id: Optional[str] = None) -> Path:
        return self.resolve_checkpoint_path(run_id)

    def _resolve_run_folder(self, run_id: str) -> Path:
        return self.registry.resolve_run_folder(run_id)

    def resolve_screener_and_run_id(
        self, model_run: Optional[str] = None
    ) -> Tuple[Any, Path, str]:
        return self.inference.resolve_screener_and_run_id(
            model_run, active_run_id=self.active_run_id
        )

    def _resolve_screener_and_run_id(
        self, model_run: Optional[str] = None
    ) -> Tuple[Any, Path, str]:
        return self.resolve_screener_and_run_id(model_run)

    def _ensure_screener(self) -> Any:
        return self.inference.get_screener_for_path(self.checkpoint_path)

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
        """Invalidates market data and registry caches."""
        self.market_data.invalidate_caches()
        self.registry.invalidate_caches()

    def list_available_models(self) -> List[Dict[str, Any]]:
        return self.registry.list_available_models(active_run_id=self.active_run_id)

    def get_model_detail(self, run_id: str) -> Dict[str, Any]:
        return self.registry.get_model_detail(run_id, active_run_id=self.active_run_id)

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
                self.checkpoint_path = self.registry.default_checkpoint.resolve()
            else:
                if ".." in clean_id or clean_id.startswith("/") or clean_id.startswith("\\"):
                    raise ValueError(f"Path traversal detected in model run_id: '{run_id}'")

                target_path = self.registry.resolve_checkpoint_path(clean_id)
                if not target_path.exists():
                    raise FileNotFoundError(
                        f"Checkpoint for run '{clean_id}' not found at {target_path}"
                    )
                self.active_run_id = clean_id
                self.checkpoint_path = target_path

            self._db.set_setting("active_run_id", self.active_run_id)

            # Invalidate market pool cache on model switch
            self.market_data.invalidate_caches()

            # Ensure screener is loaded for active path
            screener = self._ensure_screener()

            if promote_to_root and clean_id not in ("default", "root"):
                self.registry.promote_checkpoint_to_root(self.checkpoint_path)
                self.inference.evict_path(self.registry.default_checkpoint)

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
        list_fn = getattr(self.loader, "list_stored_tickers", None)
        stored = list_fn(interval="1d") if callable(list_fn) else []
        universes = self.market_data.universe_mgr.list_universes()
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

        db_counts = self._db.get_counts() if hasattr(self._db, "get_counts") else {}
        return {
            "ml_stock_dir": str(ML_STOCK_DIR),
            "data_dir": str(self.data_dir),
            "checkpoints_dir": str(self.checkpoints_dir),
            "checkpoint_path": str(self.checkpoint_path),
            "active_run_id": self.active_run_id,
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
        return self.market_data.update_cached_data(
            tickers=tickers, interval=interval, force_refresh=force_refresh
        )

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
    ) -> Dict[str, Any]:
        return self.inference.run_stock_prediction(
            db=self._db,
            ticker=ticker,
            as_of_date=as_of_date,
            num_samples=num_samples,
            mc_dropout=mc_dropout,
            market_resampling=market_resampling,
            refresh_data=refresh_data,
            model_run=model_run,
            active_run_id=self.active_run_id,
            interval=interval,
        )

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
        return self.screening.run_market_screening(
            db=self._db,
            universe=universe,
            top_n=top_n,
            min_price=min_price,
            interval=interval,
            batch_size=batch_size,
            refresh_data=refresh_data,
            save_all_screened=save_all_screened,
            model_run=model_run,
            active_run_id=self.active_run_id,
        )
