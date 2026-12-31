"""Bridge coordinator connecting Stock_app to ML_stock and underlying services.

Coordinates ModelRegistry, MarketDataService, InferenceEngine, ScreeningService,
JobManager, RollingBacktester, and MultiPassScreener.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import uuid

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
    filter_supported_kwargs as _filter_supported_kwargs,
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
import stock_app.ticker_diagnostics as _ticker_diagnostics_mod
from stock_app.ticker_diagnostics import (
    build_horizon_summary_from_rows,
    compare_model_ticker_diagnostics,
)


def _normalize_eval_run_id(run_id: Optional[str]) -> str:
    clean = str(run_id or "").strip()
    return "default" if clean == "root" else clean


def _reclassify_rows_for_min_obs_safe(
    rows: List[Dict[str, Any]],
    min_obs: int,
) -> List[Dict[str, Any]]:
    """Reclassifies accuracy_tier dynamically for min_obs using ticker_diagnostics if available."""
    fn = getattr(_ticker_diagnostics_mod, "reclassify_rows_for_min_obs", None)
    if callable(fn):
        return fn(rows, min_obs)
    out: List[Dict[str, Any]] = []
    eff_min = max(1, int(min_obs))
    for r in rows:
        rc = dict(r)
        n_obs = int(rc.get("n_obs") or 0)
        if n_obs < eff_min:
            rc["accuracy_tier"] = "insufficient"
        else:
            raw_ic = rc.get("ts_ic_spearman")
            ic_s = rc.get("ic_shrunk")
            bal = rc.get("balanced_hit_rate")
            lift = rc.get("hit_rate_lift")
            if raw_ic is None or ic_s is None:
                rc["accuracy_tier"] = "neutral"
            else:
                raw_ic_f = float(raw_ic)
                ic_s_f = float(ic_s)
                bal_ok = (bal is None or float(bal) > 0.50) or (lift is not None and float(lift) > 0.0)
                if raw_ic_f > 0.0 and ic_s_f >= 0.04 and bal_ok:
                    rc["accuracy_tier"] = "strong"
                elif raw_ic_f < 0.0 and ic_s_f <= -0.04:
                    rc["accuracy_tier"] = "weak"
                else:
                    rc["accuracy_tier"] = "neutral"
        out.append(rc)
    return out

logger = logging.getLogger(__name__)


class MLStockBridge:
    """Coordinator interfacing with ML_stock data, models, and screener services."""

    def __init__(self, db: StockAppDatabase) -> None:
        self._db: StockAppDatabase = db
        self._lock = threading.RLock()
        self._switch_lock = threading.RLock()
        self._backfill_locks_guard = threading.Lock()
        self._backfill_locks: Dict[int, threading.Lock] = {}
        self._backfill_negative_cache: set[int] = set()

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
            except Exception as exc:
                logger.debug("Could not inspect saved model config '%s': %s", self._active_run_id, exc)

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
        with self._lock:
            if self._jobs is None:
                self._jobs = JobManager(max_workers=2)
            return self._jobs

    @jobs.setter
    def jobs(self, val: Any) -> None:
        with self._lock:
            self._jobs = val

    @property
    def backtester(self) -> Any:
        with self._lock:
            if self._backtester is None:
                try:
                    from stock_app.backtester import RollingBacktester as _RB

                    self._backtester = _RB(
                        self.registry, self.market_data, self.inference
                    )
                except Exception as exc:
                    logger.debug("Lazy RollingBacktester init failed: %s", exc)
            return self._backtester

    @backtester.setter
    def backtester(self, val: Any) -> None:
        with self._lock:
            self._backtester = val

    @property
    def multi_screener(self) -> Any:
        with self._lock:
            if self._multi_screener is None:
                try:
                    from stock_app.multi_pass_screener import MultiPassScreener as _MPS

                    self._multi_screener = _MPS(
                        self.registry, self.market_data, self.inference
                    )
                except Exception as exc:
                    logger.debug("Lazy MultiPassScreener init failed: %s", exc)
            return self._multi_screener

    @multi_screener.setter
    def multi_screener(self, val: Any) -> None:
        with self._lock:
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
        guard = getattr(self, "_backfill_locks_guard", None)
        neg = getattr(self, "_backfill_negative_cache", None)
        if guard is not None and isinstance(neg, set):
            with guard:
                neg.clear()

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

    _MAX_BACKFILL_LOCKS = 256

    def _get_backfill_lock(self, eval_id: int) -> threading.Lock:
        guard = self.__dict__.setdefault("_backfill_locks_guard", threading.Lock())
        with guard:
            locks = self.__dict__.setdefault("_backfill_locks", {})
            lk = locks.get(eval_id)
            if lk is None:
                if len(locks) >= self._MAX_BACKFILL_LOCKS:
                    stale_ids = [
                        k for k, v in list(locks.items()) if not v.locked()
                    ]
                    for k in stale_ids[: max(1, len(locks) - self._MAX_BACKFILL_LOCKS + 1)]:
                        locks.pop(k, None)
                lk = threading.Lock()
                locks[eval_id] = lk
            return lk

    def _run_lazy_backfill(self, eval_row: Dict[str, Any]) -> bool:
        """Serialized per-eval_id lazy backfill with negative caching; skips ensembles."""
        if not isinstance(eval_row, dict) or not eval_row.get("id"):
            return False
        if str(eval_row.get("kind") or "single") != "single":
            return False
        eval_id = int(eval_row["id"])
        guard = self.__dict__.setdefault("_backfill_locks_guard", threading.Lock())
        neg_cache = self.__dict__.setdefault("_backfill_negative_cache", set())
        with guard:
            if eval_id in neg_cache:
                return False

        bt = self.backtester
        if bt is None or not hasattr(bt, "ensure_ticker_diagnostics_for_evaluation"):
            return False

        with self._get_backfill_lock(eval_id):
            if hasattr(self._db, "has_evaluation_ticker_metrics") and self._db.has_evaluation_ticker_metrics(eval_id):
                return True
            with guard:
                if eval_id in neg_cache:
                    return False
            try:
                ok = bool(bt.ensure_ticker_diagnostics_for_evaluation(self._db, eval_row))
            except Exception as exc:
                logger.debug("Lazy ticker diagnostics backfill failed for eval #%s: %s", eval_id, exc)
                ok = False
            if not ok:
                with guard:
                    neg_cache.add(eval_id)
            return ok

    def _get_evals_metadata_list(self, clean_id: str, limit: int = 25) -> List[Dict[str, Any]]:
        if hasattr(self._db, "get_model_evaluations_metadata"):
            return list(self._db.get_model_evaluations_metadata(clean_id, limit=limit) or [])
        if hasattr(self._db, "get_model_evaluations"):
            out: List[Dict[str, Any]] = []
            for e in self._db.get_model_evaluations(clean_id, limit=limit) or []:
                ec = dict(e)
                eid = int(ec["id"]) if ec.get("id") else 0
                ec["has_ticker_metrics"] = bool(
                    eid
                    and hasattr(self._db, "has_evaluation_ticker_metrics")
                    and self._db.has_evaluation_ticker_metrics(eid)
                )
                out.append(ec)
            return out
        return []

    def _resolve_eval_with_ticker_metrics(
        self,
        run_id: str,
        evaluation_id: Optional[int] = None,
        evals_meta: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Resolves a persisted evaluation row for run_id and lazily backfills ticker rows if needed.

        - If explicit `evaluation_id` is passed and not found or belongs to another model, returns None.
        - Otherwise prefers the newest evaluation (evals[0]) and attempts backfill on it first
          (skipping ensembles) before falling back to an older evaluation with ticker metrics.
        """
        clean_id = _normalize_eval_run_id(run_id)
        if not clean_id or ".." in clean_id or clean_id.startswith("/") or clean_id.startswith("\\"):
            return None

        if evaluation_id is not None:
            ev: Optional[Dict[str, Any]] = None
            if hasattr(self._db, "get_model_evaluation_by_id"):
                ev = self._db.get_model_evaluation_by_id(int(evaluation_id))
            if not ev or str(ev.get("config_id")) != clean_id:
                return None
            eval_id = int(ev["id"])
            if hasattr(self._db, "has_evaluation_ticker_metrics") and not self._db.has_evaluation_ticker_metrics(eval_id):
                self._run_lazy_backfill(ev)
            return ev

        evals = evals_meta if evals_meta is not None else self._get_evals_metadata_list(clean_id, limit=25)
        if not evals:
            return None

        # Prefer newest evaluation first: check if it has rows or can be lazily backfilled (single only)
        newest = evals[0]
        if newest.get("has_ticker_metrics"):
            return newest
        if str(newest.get("kind") or "single") == "single":
            if self._run_lazy_backfill(newest):
                newest["has_ticker_metrics"] = True
                return newest

        # Fallback to the most recent older evaluation that already has ticker metrics
        for ev in evals[1:]:
            if ev.get("has_ticker_metrics"):
                return ev

        # Return newest even if unavailable so caller can report accurate window metadata
        return newest

    def get_model_ticker_diagnostics(
        self,
        run_id: str,
        evaluation_id: Optional[int] = None,
        horizon: Optional[str] = None,
        min_obs: Optional[int] = None,
        sector: Optional[str] = None,
        region: Optional[str] = None,
        tier: Optional[str] = None,
        search: Optional[str] = None,
        filter_by_min_obs: bool = False,
    ) -> Dict[str, Any]:
        """Returns persisted per-ticker accuracy diagnostics, cohorts, and filtered rows for an evaluation."""
        clean_id = _normalize_eval_run_id(run_id)
        if not clean_id or ".." in clean_id or clean_id.startswith("/") or clean_id.startswith("\\"):
            return {"ok": False, "error": f"Model run '{run_id}' not found."}

        evals_meta = self._get_evals_metadata_list(clean_id, limit=25)
        eval_row = self._resolve_eval_with_ticker_metrics(
            clean_id, evaluation_id=evaluation_id, evals_meta=evals_meta
        )
        if evaluation_id is not None and eval_row is None:
            return {
                "ok": False,
                "error": f"Evaluation #{evaluation_id} not found for model '{clean_id}'.",
            }

        def _format_evals_hist() -> List[Dict[str, Any]]:
            return [
                {
                    "id": int(e["id"]),
                    "window_start": e.get("window_start"),
                    "window_end": e.get("window_end"),
                    "trading_days": e.get("trading_days"),
                    "screen_mode": e.get("screen_mode"),
                    "ranking_mode": e.get("ranking_mode"),
                    "created_at": e.get("created_at"),
                    "has_ticker_metrics": bool(e.get("has_ticker_metrics")),
                }
                for e in evals_meta
                if e.get("id")
            ]

        if eval_row is None:
            return {
                "ok": True,
                "available": False,
                "run_id": clean_id,
                "message": "No rolling backtest evaluation found for this model yet. Run a backtest to generate per-ticker accuracy diagnostics.",
                "available_horizons": [],
                "rows": [],
                "summary": None,
                "evaluations_history": _format_evals_hist(),
            }

        eval_id = int(eval_row["id"])
        avail_h = (
            self._db.get_evaluation_horizons_with_ticker_metrics(eval_id)
            if hasattr(self._db, "get_evaluation_horizons_with_ticker_metrics")
            else []
        )
        avail_h.sort(key=lambda h: int(h[:-1]) if h[:-1].isdigit() else 999)
        if avail_h:
            for e in evals_meta:
                if e.get("id") and int(e["id"]) == eval_id:
                    e["has_ticker_metrics"] = True
                    break

        evals_hist = _format_evals_hist()
        if not avail_h:
            return {
                "ok": True,
                "available": False,
                "run_id": clean_id,
                "evaluation_id": eval_id,
                "window_start": eval_row.get("window_start"),
                "window_end": eval_row.get("window_end"),
                "message": "Per-ticker diagnostics are not persisted for this older evaluation (cache file unavailable). Re-run backtest to generate and persist full ticker history.",
                "available_horizons": [],
                "rows": [],
                "summary": (eval_row.get("metrics") or {}).get("ticker_diagnostics_summary"),
                "evaluations_history": evals_hist,
            }

        req_h = str(horizon or "").strip()
        target_h = req_h if req_h in avail_h else ("2d" if "2d" in avail_h else avail_h[0])
        stored_summary = (eval_row.get("metrics") or {}).get("ticker_diagnostics_summary") or {}
        if stored_summary.get("min_obs"):
            default_min_obs = int(stored_summary["min_obs"])
        else:
            td = int(eval_row.get("trading_days") or 63)
            default_min_obs = 15 if td >= 40 else max(3, int(math.floor(0.35 * td)))
        eff_min_obs = max(1, int(min_obs)) if min_obs is not None else default_min_obs

        # Single SQL query per request; reclassify dynamically for eff_min_obs and filter in Python
        raw_h_rows = self._db.get_evaluation_ticker_metrics(eval_id, horizon=target_h)
        all_h_rows = _reclassify_rows_for_min_obs_safe(raw_h_rows, eff_min_obs)
        horizon_summary = build_horizon_summary_from_rows(
            all_h_rows, horizon=target_h, min_obs=eff_min_obs
        )

        sec_f = str(sector or "").strip().lower()
        reg_f = str(region or "").strip().upper()
        tier_f = str(tier or "").strip().lower()
        search_f = str(search or "").strip().upper()

        filtered_rows: List[Dict[str, Any]] = []
        for r in all_h_rows:
            if filter_by_min_obs and int(r.get("n_obs") or 0) < eff_min_obs:
                continue
            if sec_f and sec_f != "all" and str(r.get("sector") or "").strip().lower() != sec_f:
                continue
            if reg_f and reg_f != "ALL" and str(r.get("region") or "").strip().upper() != reg_f:
                continue
            if tier_f and tier_f != "all" and str(r.get("accuracy_tier") or "").strip().lower() != tier_f:
                continue
            if search_f:
                if (
                    search_f not in str(r.get("ticker") or "").upper()
                    and search_f not in str(r.get("name") or "").upper()
                    and search_f not in str(r.get("sector") or "").upper()
                ):
                    continue
            filtered_rows.append(r)

        return {
            "ok": True,
            "available": True,
            "run_id": clean_id,
            "evaluation_id": eval_id,
            "window_start": eval_row.get("window_start"),
            "window_end": eval_row.get("window_end"),
            "trading_days": eval_row.get("trading_days"),
            "queries_per_date": eval_row.get("queries_per_date"),
            "screen_mode": eval_row.get("screen_mode"),
            "ranking_mode": eval_row.get("ranking_mode"),
            "position_mode": eval_row.get("position_mode"),
            "available_horizons": avail_h,
            "horizon": target_h,
            "min_obs": eff_min_obs,
            "summary": horizon_summary,
            "rows": filtered_rows,
            "total_rows": len(all_h_rows),
            "filtered_count": len(filtered_rows),
            "evaluations_history": evals_hist,
        }

    def compare_models_ticker_diagnostics(
        self,
        run_a: str,
        run_b: str,
        horizon: Optional[str] = None,
        min_obs: int = 15,
        eval_id_a: Optional[int] = None,
        eval_id_b: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compares per-ticker and cohort accuracy side-by-side between two evaluated models."""
        clean_a = _normalize_eval_run_id(run_a)
        clean_b = _normalize_eval_run_id(run_b)
        if not clean_a or not clean_b:
            return {"ok": False, "error": "Both 'run_a' and 'run_b' are required."}

        ev_a = self._resolve_eval_with_ticker_metrics(clean_a, evaluation_id=eval_id_a)
        ev_b = self._resolve_eval_with_ticker_metrics(clean_b, evaluation_id=eval_id_b)
        if ev_a is None:
            return {"ok": False, "error": f"No persisted ticker diagnostics found for '{clean_a}'."}
        if ev_b is None:
            return {"ok": False, "error": f"No persisted ticker diagnostics found for '{clean_b}'."}

        ha = self._db.get_evaluation_horizons_with_ticker_metrics(int(ev_a["id"]))
        hb = self._db.get_evaluation_horizons_with_ticker_metrics(int(ev_b["id"]))
        shared_h = sorted(
            set(ha) & set(hb),
            key=lambda h: int(h[:-1]) if h[:-1].isdigit() else 999,
        )
        if not shared_h:
            return {
                "ok": False,
                "error": f"No shared horizons with persisted ticker diagnostics between '{clean_a}' and '{clean_b}'.",
            }

        req_h = str(horizon or "").strip()
        target_h = req_h if req_h in shared_h else ("2d" if "2d" in shared_h else shared_h[0])
        rows_a = self._db.get_evaluation_ticker_metrics(int(ev_a["id"]), horizon=target_h)
        rows_b = self._db.get_evaluation_ticker_metrics(int(ev_b["id"]), horizon=target_h)

        comp = compare_model_ticker_diagnostics(
            rows_a=rows_a,
            rows_b=rows_b,
            label_a=clean_a,
            label_b=clean_b,
            horizon=target_h,
            min_obs=max(1, int(min_obs)),
        )
        window_mismatch = bool(
            ev_a.get("window_start") != ev_b.get("window_start")
            or ev_a.get("window_end") != ev_b.get("window_end")
        )
        return {
            "ok": True,
            "run_a": clean_a,
            "run_b": clean_b,
            "eval_a": {
                "id": ev_a["id"],
                "window_start": ev_a.get("window_start"),
                "window_end": ev_a.get("window_end"),
                "screen_mode": ev_a.get("screen_mode"),
            },
            "eval_b": {
                "id": ev_b["id"],
                "window_start": ev_b.get("window_start"),
                "window_end": ev_b.get("window_end"),
                "screen_mode": ev_b.get("screen_mode"),
            },
            "window_mismatch": window_mismatch,
            "available_horizons": shared_h,
            "horizon": target_h,
            "comparison": comp,
        }

    def get_ticker_reliability(
        self,
        ticker: str,
        config_id: Optional[str] = None,
        horizon: Optional[str] = None,
        limit: int = 20,
    ) -> Dict[str, Any]:
        """Returns persisted historical accuracy reliability summary for one ticker (fast SQL only)."""
        if not hasattr(self._db, "get_ticker_reliability_history"):
            return {"ticker": str(ticker).upper(), "available": False, "latest": None, "history": [], "windows_count": 0}
        raw_cfg = config_id or self.active_run_id
        target_cfg = None if (not raw_cfg or raw_cfg == "all") else _normalize_eval_run_id(raw_cfg)
        return self._db.get_ticker_reliability_history(
            ticker=ticker,
            config_id=target_cfg,
            horizon=horizon,
            limit=limit,
        )

    def get_tickers_reliability_batch(
        self,
        tickers: List[str],
        config_id: Optional[str] = None,
        horizon: Optional[str] = None,
        allow_model_fallback: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Fast batch lookup of persisted reliability stats for Screener rows (fast SQL only)."""
        if not tickers or not hasattr(self._db, "get_tickers_reliability_batch"):
            return {}
        raw_cfg = config_id or self.active_run_id
        target_cfg = None if (not raw_cfg or raw_cfg == "all") else _normalize_eval_run_id(raw_cfg)
        fn = self._db.get_tickers_reliability_batch
        kwargs = _filter_supported_kwargs(
            fn,
            {
                "tickers": tickers,
                "config_id": target_cfg,
                "horizon": horizon,
                "allow_model_fallback": allow_model_fallback,
            },
        )
        return fn(**kwargs)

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
                    f"Checkpoint for run '{clean_id}' not found."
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
            suffix = uuid.uuid4().hex[:6]
            clean_id = f"ens_{ts}_{suffix}_{slug}"[:128]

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
            active_run_id, _ = self.get_active_model_snapshot()
            if active_run_id == clean_id:
                fallback_id = (
                    CHAMPION_RUN_ID
                    if self.registry.should_prefer_champion_over_root()
                    else "default"
                )
                try:
                    self.set_active_model(fallback_id)
                except Exception as exc:
                    logger.warning(
                        "Failed switching active model from deleted ensemble '%s' to '%s': %s; resetting to 'default'.",
                        clean_id,
                        fallback_id,
                        exc,
                    )
                    fallback_path = self.registry.default_checkpoint.resolve()
                    try:
                        self._db.set_setting("active_run_id", "default")
                    except Exception as db_exc:
                        logger.debug("Could not persist default active_run_id after delete: %s", db_exc)
                    with self._lock:
                        self._active_run_id = "default"
                        self._checkpoint_path = fallback_path

            deleted = False
            if hasattr(self._db, "delete_model_config"):
                deleted = self._db.delete_model_config(clean_id)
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
            if isinstance(eval_res, dict):
                eval_res = {k: v for k, v in eval_res.items() if not str(k).startswith("_")}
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
                logger.warning("Failed loading active model info for '%s': %s", active_run_id, exc)
                model_info["error"] = "Failed to load model metadata"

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
        sector: str = "all",
        tickers: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        return self.market_data.search_parquet_tickers(
            db=self._db,
            query=query,
            universe=universe,
            limit=limit,
            interval=interval,
            sector=sector,
            tickers=tickers,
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
        detail = self.market_data.get_stock_detail(
            db=self._db,
            ticker=ticker,
            bars_limit=bars_limit,
            auto_fetch=auto_fetch,
            model_run=model_run,
            interval=interval,
        )
        try:
            rel_cfg = (model_run if (model_run and model_run != "all") else None) or self.active_run_id
            detail["reliability"] = self.get_ticker_reliability(
                ticker=ticker,
                config_id=rel_cfg,
            )
        except Exception as exc:
            logger.debug("Could not attach ticker reliability for %s: %s", ticker, exc)
            detail["reliability"] = {"ticker": str(ticker).upper(), "available": False, "latest": None, "history": [], "windows_count": 0}
        return detail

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
                except Exception as exc:
                    logger.debug("Could not load active ensemble config '%s': %s", active_run_id, exc)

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
        min_ticker_ic: Optional[float] = None,
        min_ticker_hit_rate: Optional[float] = None,
        keep_unrated_reliability: bool = False,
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
                    min_ticker_ic=min_ticker_ic,
                    min_ticker_hit_rate=min_ticker_hit_rate,
                    keep_unrated_reliability=keep_unrated_reliability,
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
            min_ticker_ic=min_ticker_ic,
            min_ticker_hit_rate=min_ticker_hit_rate,
            keep_unrated_reliability=keep_unrated_reliability,
            job_ctx=job_ctx,
        )
