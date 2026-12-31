"""Model registry and checkpoint discovery for Stock_app.

Manages checkpoint resolution, metadata caching, lineage inspection,
and model promotion.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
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
    ML_STOCK_DATA_DIR,
    ML_STOCK_DIR,
)
from stock_app.optimizer import (
    DEFAULT_RISK_FREE_RATE,
    build_spy_forward_returns,
    compute_portfolio_curve_and_risk,
)
from stock_app.serialization import sanitize_for_json

if str(ML_STOCK_DIR) not in sys.path:
    sys.path.insert(0, str(ML_STOCK_DIR))

try:
    from src.losses import compute_backtest_metrics  # noqa: E402
except Exception:
    compute_backtest_metrics = None  # type: ignore

logger = logging.getLogger(__name__)


def _fsync_dir_best_effort(directory: Path) -> None:
    """Best-effort fsync of a parent directory after os.replace on POSIX."""
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _atomic_copy_file(src: Path, dst: Path) -> bool:
    """Atomically copies `src` to `dst` via same-dir temp file + fsync + os.replace.

    Returns False without modifying disk if `src` and `dst` already refer to the same inode.
    """
    if dst.exists() and os.path.samefile(src, dst):
        return False

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dst.parent,
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_f:
            tmp_path = Path(tmp_f.name)
            with open(src, "rb") as src_f:
                shutil.copyfileobj(src_f, tmp_f, length=1024 * 1024)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        try:
            shutil.copystat(src, tmp_path)
        except OSError:
            pass
        os.replace(tmp_path, dst)
        tmp_path = None
        _fsync_dir_best_effort(dst.parent)
        return True
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def compute_badge_variant(
    r_id: str,
    run_tag: str,
    champ_info: Optional[Dict[str, Any]],
    milestones: List[int],
    model_type: Optional[str] = None,
    resolution: Optional[str] = None,
    kind: Optional[str] = None,
) -> str:
    """Computes badge_variant: 'v3' | 'dual' | 'ensemble' | 'champion' | 'm1235' | 'v2' | '3head' | '1head' | 'legacy' | 'default'."""
    clean_id = (r_id or "").strip()
    clean_tag = (run_tag or "").strip()
    id_lower = clean_id.lower()
    tag_lower = clean_tag.lower()

    if kind == "ensemble" or clean_id.startswith("ens") or "ensemble" in id_lower or "ensemble" in tag_lower:
        return "ensemble"
    if clean_id in ("default", "root", "active_default"):
        return "default"
    if resolution == "dual_1d_1h" or model_type == "dual_market_query" or "dual" in id_lower or "dual" in tag_lower:
        return "dual"
    if "v3" in id_lower or "v3" in tag_lower or "30feat" in id_lower or "30feat" in tag_lower:
        return "v3"
    if (
        champ_info is not None
        or clean_id == CHAMPION_RUN_ID
        or "champion" in id_lower
        or "champion" in tag_lower
    ):
        return "champion"
    if "v2" in id_lower or "headsyncv2" in id_lower or "v2" in tag_lower:
        return "v2"
    if "3head" in id_lower or "3head" in tag_lower:
        return "3head"
    if "1head" in id_lower or "1head" in tag_lower:
        return "1head"
    if "m1235" in id_lower or "m1235" in tag_lower or milestones == [1, 2, 3, 5]:
        return "m1235"
    if "legacy" in id_lower or "legacy" in tag_lower:
        return "legacy"
    return "default"


class ModelRegistry:
    """Discovers, normalizes, and manages model checkpoints and metadata."""

    def __init__(
        self,
        checkpoints_dir: Optional[Path] = None,
        default_checkpoint: Optional[Path] = None,
    ) -> None:
        self.checkpoints_dir: Path = (
            checkpoints_dir or ML_STOCK_CHECKPOINTS_DIR
        ).resolve()
        self.default_checkpoint: Path = (
            default_checkpoint or ML_STOCK_CHECKPOINT
        ).resolve()

        self._lock = threading.RLock()
        self._promote_lock = threading.Lock()
        self._ckpt_meta_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._npz_summary_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._spy_series_cache: Optional[Tuple[float, List[str], np.ndarray]] = None

    def invalidate_caches(self) -> None:
        """Clears cached checkpoint metadata and npz summaries."""
        with self._lock:
            self._ckpt_meta_cache.clear()
            self._npz_summary_cache.clear()
            self._spy_series_cache = None

    def _is_contained_path(self, path: Path, *, allow_default: bool = False) -> bool:
        """Returns True if resolved path stays inside checkpoints_dir (or equals default_checkpoint when allowed)."""
        try:
            resolved = path.resolve()
            root = self.checkpoints_dir.resolve()
            if resolved.is_relative_to(root):
                return True
            if allow_default and resolved == self.default_checkpoint.resolve():
                return True
            return False
        except (OSError, ValueError):
            return False

    def _get_spy_series(self) -> Tuple[List[str], np.ndarray]:
        """Loads and caches (dates, closes) from ML_STOCK_DATA_DIR/1d/SPY.parquet for NPZ CAPM attribution."""
        spy_path = (ML_STOCK_DATA_DIR / "1d" / "SPY.parquet").resolve()
        if not spy_path.exists():
            return [], np.array([], dtype=np.float64)
        try:
            mtime = spy_path.stat().st_mtime
        except Exception:
            return [], np.array([], dtype=np.float64)

        with self._lock:
            if self._spy_series_cache is not None and self._spy_series_cache[0] == mtime:
                return self._spy_series_cache[1], self._spy_series_cache[2]

        dates_out: List[str] = []
        closes_out = np.array([], dtype=np.float64)
        try:
            df = pd.read_parquet(spy_path)
            if df is not None and not df.empty and "Close" in df.columns:
                clean = df["Close"].dropna()
                dates_out = [
                    d.strftime("%Y-%m-%d") if isinstance(d, pd.Timestamp) else str(d)[:10]
                    for d in clean.index
                ]
                closes_out = np.asarray(clean.values, dtype=np.float64)
        except Exception as exc:
            logger.debug("Could not read SPY.parquet for NPZ synthesis: %s", exc)

        with self._lock:
            self._spy_series_cache = (mtime, dates_out, closes_out)
        return dates_out, closes_out

    def should_prefer_champion_over_root(self) -> bool:
        """Returns True if root patchtst_best.pt is incomplete and CHAMPION_RUN_ID exists."""
        champ_dir = self.checkpoints_dir / CHAMPION_RUN_ID
        if not (champ_dir / "patchtst_best.pt").exists():
            return False
        if not self.default_checkpoint.exists():
            return True
        try:
            meta = self.get_cached_ckpt_meta(self.default_checkpoint)
            if not meta.get("test_metrics") and meta.get("test_loss") is None:
                return True
        except Exception:
            return True
        return False

    def get_cached_ckpt_meta(self, ckpt_path: Path) -> Dict[str, Any]:
        """Reads and caches lightweight metadata from a .pt checkpoint without retaining weights."""
        try:
            resolved = ckpt_path.resolve()
        except OSError:
            return {}
        if not self._is_contained_path(resolved, allow_default=True):
            logger.warning(
                "Refusing to read checkpoint metadata outside checkpoints_dir: %s",
                resolved,
            )
            return {}
        if not resolved.exists() or not resolved.is_file():
            return {}
        mtime = resolved.stat().st_mtime
        key = str(resolved)

        with self._lock:
            cached = self._ckpt_meta_cache.get(key)
            if cached and cached[0] == mtime:
                return cached[1]

        try:
            ckpt = torch.load(resolved, map_location="cpu", weights_only=True)
            if not isinstance(ckpt, dict):
                logger.warning(
                    "Ignoring non-dict checkpoint metadata payload at %s (%s)",
                    resolved,
                    type(ckpt).__name__,
                )
                return {}
            hp_raw = ckpt.get("hyperparameters", {}) or {}
            hp_clean = {k: v for k, v in hp_raw.items() if k != "ticker_vocab"}
            if "ticker_vocab" in hp_raw and hp_raw["ticker_vocab"]:
                hp_clean["ticker_vocab_size"] = len(hp_raw["ticker_vocab"])

            state_dict = ckpt.get("model_state_dict") or {}
            is_dual = (
                hp_raw.get("model_type") == "dual_market_query"
                or hp_raw.get("resolution") == "dual_1d_1h"
                or any(str(k).startswith("hourly_backbone.") for k in state_dict.keys())
            )
            if is_dual:
                hp_clean["model_type"] = "dual_market_query"
                hp_clean["resolution"] = "dual_1d_1h"

            r_name = str(resolved.name) + " " + str(resolved.parent.name)
            if "30feat" in r_name and not hp_clean.get("num_features"):
                hp_clean["num_features"] = 30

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
            with self._lock:
                self._ckpt_meta_cache[key] = (mtime, meta)
            return meta
        except Exception as exc:
            logger.warning(
                "Could not safely load checkpoint metadata from %s (weights_only=True): %s",
                resolved,
                exc,
            )
            return {}

    def resolve_run_folder(self, run_id: str) -> Path:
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
                try:
                    sub_resolved = sub.resolve()
                except OSError:
                    continue
                if not sub_resolved.is_relative_to(checkpoints_dir_resolved):
                    continue
                if sub.name.startswith(clean_id + "_") or sub.name.startswith(ts_prefix + "_"):
                    if (sub_resolved / "patchtst_best.pt").exists() or (sub_resolved / "patchtst_checkpoint.pt").exists():
                        summary_file = sub_resolved / "run_summary.json"
                        if summary_file.exists():
                            try:
                                s_data = json.loads(summary_file.read_text(encoding="utf-8"))
                                if s_data.get("run_id") == clean_id or sub.name.startswith(clean_id + "_"):
                                    return sub_resolved
                            except Exception:
                                pass
                        elif sub.name.startswith(clean_id + "_"):
                            return sub_resolved

        raise FileNotFoundError(f"Model checkpoint '{run_id}' not found")

    def resolve_checkpoint_path(self, run_id: Optional[str] = None) -> Path:
        """Resolves the checkpoint file Path for a given run_id or default."""
        clean_id = (run_id or "").strip()
        if not clean_id or clean_id in ("default", "root", "active"):
            return self.default_checkpoint.resolve()

        if ".." in clean_id or clean_id.startswith("/") or clean_id.startswith("\\"):
            raise ValueError(f"Path traversal detected in model run_id: '{run_id}'")

        folder = self.resolve_run_folder(clean_id)
        for fname in ("patchtst_best.pt", "patchtst_checkpoint.pt"):
            cand = (folder / fname).resolve()
            if not self._is_contained_path(cand):
                raise ValueError(f"Path traversal detected in checkpoint symlink for run_id: '{run_id}'")
            if cand.exists() and cand.is_file():
                return cand

        raise FileNotFoundError(f"Model checkpoint '{run_id}' not found")

    def inspect_test_predictions_npz(
        self, folder: Path, hp: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Loads summary metadata and backtest metrics from test_predictions.npz."""
        npz_path = (folder / "test_predictions.npz").resolve()
        if not npz_path.exists() or not npz_path.is_file():
            return None

        mtime = npz_path.stat().st_mtime
        key = str(npz_path)

        with self._lock:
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
                    else [
                        round(float(x), 2)
                        for x in (
                            hp.get("quantiles")
                            or [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
                        )
                    ]
                )

                n_total = int(preds.shape[0])
                n_horizons = int(preds.shape[1]) if preds.ndim >= 2 else len(ms)
                n_quantiles = int(preds.shape[2]) if preds.ndim >= 3 else len(qs)
                has_explicit_dates = (
                    "dates" in data.files and len(data["dates"]) == n_total and n_total > 0
                )
                sample_dates_arr: Optional[np.ndarray] = None
                date_list: List[str] = []
                if has_explicit_dates:
                    sample_dates_arr = np.array(
                        [str(x)[:10] for x in data["dates"]], dtype=object
                    )
                    date_list = sorted(set(sample_dates_arr.tolist()))
                    num_dates = len(date_list) if date_list else None
                    _, counts = np.unique(sample_dates_arr, return_counts=True)
                    can_reshape_uniform = bool(
                        num_dates
                        and len(counts) == num_dates
                        and np.all(counts == counts[0])
                    )
                    q_per_date = (
                        int(counts[0])
                        if can_reshape_uniform
                        else (max(1, int(round(n_total / num_dates))) if num_dates else 0)
                    )
                else:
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
                    can_reshape_uniform = num_dates is not None

                computed_bt: Optional[Dict[str, float]] = None
                synthesized_eval: Optional[Dict[str, Any]] = None
                if (
                    num_dates is not None
                    and num_dates >= 5
                    and preds.ndim == 3
                    and targets.ndim == 2
                ):
                    if compute_backtest_metrics is not None and can_reshape_uniform:
                        try:
                            p_4d = preds.astype(np.float32).reshape(
                                num_dates, q_per_date, n_horizons, n_quantiles
                            )
                            t_3d = targets.astype(np.float32).reshape(
                                num_dates, q_per_date, n_horizons
                            )
                            computed_bt = compute_backtest_metrics(
                                p_4d, t_3d, quantiles=qs, milestones=ms, top_k=5
                            )
                        except Exception as bt_exc:
                            logger.debug("Backtest synthesis from %s skipped: %s", npz_path, bt_exc)

                    try:
                        spy_dates, spy_closes = self._get_spy_series()
                        use_spy = False
                        has_real_dates = sample_dates_arr is not None

                        if sample_dates_arr is not None:
                            use_spy = bool(spy_dates and any(d in set(spy_dates) for d in date_list))
                        else:
                            max_m = max(ms) if ms else 5
                            if len(spy_dates) >= num_dates + max_m:
                                test_end_hp = str(hp.get("test_end") or "")[:10]
                                val_end_hp = str(hp.get("val_end") or hp.get("train_end") or "")[:10]
                                realized_spy = spy_dates[: len(spy_dates) - max_m] if max_m > 0 else list(spy_dates)
                                cand_dates: List[str] = []
                                if test_end_hp:
                                    le = [d for d in realized_spy if d <= test_end_hp]
                                    if len(le) >= num_dates:
                                        cand_dates = le[-num_dates:]
                                if not cand_dates and val_end_hp:
                                    gt = [d for d in realized_spy if d > val_end_hp]
                                    if len(gt) >= num_dates:
                                        cand_dates = gt[:num_dates]
                                if not cand_dates and len(realized_spy) >= num_dates:
                                    cand_dates = realized_spy[-num_dates:]
                                if len(cand_dates) == num_dates:
                                    date_list = cand_dates
                                    use_spy = True
                                    has_real_dates = True
                            if not date_list:
                                date_list = [
                                    d.strftime("%Y-%m-%d")
                                    for d in pd.bdate_range("2026-01-02", periods=num_dates)
                                ]
                            sample_dates_arr = np.repeat(np.asarray(date_list, dtype=object), q_per_date)

                        spy_fwd = (
                            build_spy_forward_returns(spy_dates, spy_closes, ms)
                            if use_spy and len(spy_dates) > 0
                            else None
                        )
                        p_sorted = np.sort(preds.astype(np.float32), axis=-1)
                        t_f32 = targets.astype(np.float32)
                        c5 = compute_portfolio_curve_and_risk(
                            y_pred=p_sorted,
                            y_true=t_f32,
                            dates=sample_dates_arr,
                            quantiles=qs,
                            milestones=ms,
                            top_k=5,
                            spy_forward_returns=spy_fwd,
                            risk_free_rate=DEFAULT_RISK_FREE_RATE,
                            ranking_mode="q50",
                        )
                        c10 = compute_portfolio_curve_and_risk(
                            y_pred=p_sorted,
                            y_true=t_f32,
                            dates=sample_dates_arr,
                            quantiles=qs,
                            milestones=ms,
                            top_k=10,
                            spy_forward_returns=spy_fwd,
                            risk_free_rate=DEFAULT_RISK_FREE_RATE,
                            ranking_mode="q50",
                        )
                        prim_h = "2d" if 2 in ms else f"{ms[0]}d"
                        prim_c = c5.get(prim_h, {})
                        c_dates = prim_c.get("curve_dates") or prim_c.get("dates", [])
                        curve_arr_keys = (
                            "portfolio_nav", "benchmark_nav", "spy_nav",
                            "universe_nav", "drawdown_curve", "curve_dates", "dates",
                        )
                        per_h_curves: Dict[str, Any] = {}
                        bt_top5: Dict[str, Any] = {}
                        bt_top10: Dict[str, Any] = {}
                        per_h_metrics: Dict[str, Any] = {}
                        for m_val in ms:
                            hk = f"{m_val}d"
                            h5 = c5.get(hk, {})
                            h10 = c10.get(hk, {})
                            per_h_curves[hk] = {
                                "dates": h5.get("dates", []),
                                "curve_dates": h5.get("curve_dates") or h5.get("dates", []),
                                "top5": dict(h5),
                                "top10": dict(h10),
                            }
                            bt_top5[hk] = {kk: vv for kk, vv in h5.items() if kk not in curve_arr_keys}
                            bt_top10[hk] = {kk: vv for kk, vv in h10.items() if kk not in curve_arr_keys}
                            per_h_metrics[hk] = {"milestone": m_val, "horizon_name": hk, **bt_top5[hk]}

                        synth_curves = {
                            "schema_version": 2,
                            "dates": prim_c.get("dates", []),
                            "curve_dates": c_dates,
                            "horizon": prim_h,
                            "portfolio_nav": prim_c.get("portfolio_nav", []),
                            "benchmark_nav": prim_c.get("benchmark_nav", []),
                            "spy_nav": prim_c.get("spy_nav", []),
                            "universe_nav": prim_c.get("universe_nav", []),
                            "drawdown_curve": prim_c.get("drawdown_curve", []),
                            "primary": {**dict(prim_c), "horizon": prim_h},
                            "per_horizon": per_h_curves,
                        }
                        synth_metrics = {
                            "primary_horizon": prim_h,
                            **{kk: vv for kk, vv in prim_c.items() if kk not in curve_arr_keys},
                            "per_horizon": per_h_metrics,
                            "backtest": {
                                "top5": bt_top5,
                                "top10": bt_top10,
                                "horizons": bt_top5,
                            },
                        }
                        synthesized_eval = sanitize_for_json({
                            "id": 0,
                            "config_id": folder.name,
                            "kind": "single",
                            "eval_source": "checkpoint_npz",
                            "screen_mode": "npz_test_split",
                            "num_passes": 1,
                            "cohort_fraction": 1.0,
                            "ranking_mode": "q50",
                            "risk_free_rate": DEFAULT_RISK_FREE_RATE,
                            "window_start": date_list[0] if date_list else "",
                            "window_end": date_list[-1] if date_list else "",
                            "trading_days": len(date_list),
                            "queries_per_date": q_per_date,
                            "top_k": 5,
                            "is_strictly_oos": bool(has_real_dates),
                            "metrics": synth_metrics,
                            "equity_curves": synth_curves,
                            "evaluated_at": datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
                        })
                    except Exception as synth_exc:
                        logger.debug("Full curve synthesis from %s skipped: %s", npz_path, synth_exc)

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
                    "_synthesized_eval": synthesized_eval,
                }
                with self._lock:
                    self._npz_summary_cache[key] = (mtime, info)
                return info
        except Exception as exc:
            logger.debug("Failed reading test_predictions.npz at %s: %s", npz_path, exc)
            return None

    def enrich_and_normalize_summary(
        self,
        clean_id: str,
        folder: Path,
        ckpt_path: Path,
        raw_summary: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Normalizes run_summary.json + checkpoint metadata + extrapolation.json + test_predictions.npz."""
        summary_data: Dict[str, Any] = dict(raw_summary) if raw_summary else {}
        ckpt_meta = self.get_cached_ckpt_meta(ckpt_path) if ckpt_path.exists() else {}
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

        train_hp = dict(summary_data.get("training_hyperparameters") or {})
        if "ticker_vocab" in train_hp:
            vocab = train_hp.pop("ticker_vocab")
            if isinstance(vocab, dict):
                train_hp["ticker_vocab_size"] = len(vocab)
        for k, v in ckpt_hp.items():
            if k not in train_hp and v is not None:
                train_hp[k] = v
        summary_data["training_hyperparameters"] = train_hp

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
            or (30 if ("30feat" in clean_id or "30feat" in str(folder.name)) else (20 if "20feat" in clean_id else 16))
        )
        if (
            ckpt_hp.get("model_type") == "dual_market_query"
            or ckpt_hp.get("resolution") == "dual_1d_1h"
            or "dual" in clean_id.lower()
            or "dual" in str(folder.name).lower()
        ):
            arch.setdefault("model_type", "dual_market_query")
            arch.setdefault("resolution", "dual_1d_1h")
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
        arch.setdefault(
            "quantiles",
            ckpt_hp.get("quantiles", train_hp.get("quantiles", [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])),
        )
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

        npz_info = self.inspect_test_predictions_npz(folder, {**train_hp, **arch})
        npz_bt = npz_info.get("_computed_bt_metrics") if isinstance(npz_info, dict) else None
        public_npz_info = (
            {k: v for k, v in npz_info.items() if not k.startswith("_")}
            if isinstance(npz_info, dict)
            else None
        )

        extrap_data = summary_data.get("extrapolation")
        extrap_file = folder / "extrapolation.json"
        if extrap_file.exists():
            try:
                extrap_json = json.loads(extrap_file.read_text(encoding="utf-8"))
                if isinstance(extrap_json, dict):
                    extrap_data = {
                        **(extrap_data if isinstance(extrap_data, dict) else {}),
                        **extrap_json,
                    }
            except Exception:
                pass
        if extrap_data:
            summary_data["extrapolation"] = extrap_data

        test_eval = (
            summary_data.get("test_evaluation") or summary_data.get("test_metrics") or {}
        )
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

        per_horizon: Dict[str, Any] = dict(merged_eval.get("per_horizon") or {})
        bt_obj: Optional[Dict[str, Any]] = merged_eval.get("backtest")
        bt_horizons: Dict[str, Any] = (
            dict(bt_obj.get("horizons") or {}) if isinstance(bt_obj, dict) else {}
        )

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

    def promote_checkpoint_to_root(self, ckpt_path: Path) -> None:
        """Promotes an existing checkpoint inside checkpoints_dir to root patchtst_best.pt."""
        src_path = ckpt_path.resolve()
        try:
            src_path.relative_to(self.checkpoints_dir.resolve())
        except ValueError:
            raise ValueError(f"Cannot promote checkpoint outside checkpoints dir: {src_path}")
        if not src_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {src_path}")

        with self._promote_lock:
            if self.default_checkpoint.exists() and os.path.samefile(src_path, self.default_checkpoint):
                logger.info(
                    "Checkpoint %s is already root checkpoint %s; skipping promotion.",
                    src_path,
                    self.default_checkpoint,
                )
                return

            logger.info("Promoting checkpoint %s to %s...", src_path, self.default_checkpoint)
            if self.default_checkpoint.exists():
                backup_path = self.default_checkpoint.with_suffix(".pt.bak")
                _atomic_copy_file(self.default_checkpoint, backup_path)

            _atomic_copy_file(src_path, self.default_checkpoint)

            src_hist = src_path.parent / "history.csv"
            dst_hist = self.checkpoints_dir / "history.csv"
            if src_hist.is_file() and not (dst_hist.exists() and os.path.samefile(src_hist, dst_hist)):
                if dst_hist.exists():
                    _atomic_copy_file(dst_hist, dst_hist.with_suffix(".csv.bak"))
                _atomic_copy_file(src_hist, dst_hist)

        with self._lock:
            root_resolved = str(self.default_checkpoint.resolve())
            self._ckpt_meta_cache.pop(root_resolved, None)
            self._ckpt_meta_cache.pop(str(self.default_checkpoint), None)

    def list_available_models(
        self, active_run_id: Optional[str] = None, db: Any = None
    ) -> List[Dict[str, Any]]:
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
                logger.error("Failed parsing runs_index.csv: %s", exc)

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

            summary_data, npz_info, extrap_data = self.enrich_and_normalize_summary(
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
            if "30feat" in r_id or "30feat" in run_tag:
                num_features = int(arch.get("num_features") or 30)
            else:
                num_features = int(arch.get("num_features") or idx_r.get("num_features") or 20)
            mkt_ctx = int(arch.get("market_context_size") or 128)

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

            champ_info = DESIGNATED_BEST_CHECKPOINTS.get(r_id)

            res_val = arch.get("resolution") or idx_r.get("resolution")
            int_val = arch.get("interval") or idx_r.get("interval")
            if model_type == "dual_market_query" or res_val == "dual_1d_1h" or "dual" in r_id.lower() or "dual" in run_tag.lower():
                resolution = "dual_1d_1h"
                model_type = "dual_market_query"
            elif int_val == "1h" or res_val == "1h":
                resolution = "1h"
            else:
                resolution = "1d"
            horizon_unit = "h" if resolution == "1h" else "d"

            badge_variant = compute_badge_variant(
                r_id, run_tag, champ_info, milestones,
                model_type=model_type, resolution=resolution, kind="single"
            )

            if badge_variant == "dual":
                badge = f"Dual {num_l}L"
            elif badge_variant == "v3":
                badge = f"v3 ({num_features}f) {num_l}L"
            elif "3head" in r_id or "3head" in run_tag:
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

            if test_loss is None and test_score == 0.0 and test_mae == 0.0:
                test_score = None
                test_mae = None
                test_dir_acc = None
                test_ic = None
                test_cov80 = None
                test_calib_mae = None

            bt_data = test_eval.get("backtest")
            per_h_data = test_eval.get("per_horizon")

            npz_full = self.inspect_test_predictions_npz(folder, {**train_hp, **arch})
            npz_synth = npz_full.get("_synthesized_eval") if isinstance(npz_full, dict) else None
            npz_metrics_summary: Optional[Dict[str, Any]] = None
            if isinstance(npz_synth, dict):
                sm = npz_synth.get("metrics") or {}
                npz_metrics_summary = {
                    "eval_source": "checkpoint_npz",
                    "screen_mode": "npz_test_split",
                    "window_start": npz_synth.get("window_start"),
                    "window_end": npz_synth.get("window_end"),
                    "trading_days": npz_synth.get("trading_days"),
                    "primary_horizon": sm.get("primary_horizon"),
                    "actual_return": sm.get("actual_return"),
                    "benchmark_return": sm.get("benchmark_return"),
                    "excess_return": sm.get("excess_return"),
                    "alpha": sm.get("alpha"),
                    "alpha_annualized": sm.get("alpha_annualized"),
                    "alpha_t_stat": sm.get("alpha_t_stat"),
                    "beta": sm.get("beta"),
                    "beta_active": sm.get("beta_active"),
                    "r_squared": sm.get("r_squared"),
                    "sharpe": sm.get("sharpe"),
                    "information_ratio": sm.get("information_ratio"),
                    "sortino": sm.get("sortino"),
                    "calmar": sm.get("calmar"),
                    "max_drawdown": sm.get("max_drawdown"),
                }

            return {
                "run_id": r_id,
                "kind": "single",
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
                "badge_variant": badge_variant,
                "resolution": resolution,
                "horizon_unit": horizon_unit,
                "display_name": f"{badge} • {r_id}",
                "champion_role": champ_info["role"] if champ_info else None,
                "champion_description": champ_info["description"] if champ_info else None,
                "is_recommended": bool(champ_info),
                "has_test_predictions": bool(npz_info),
                "has_extrapolation": bool(extrap_data),
                "backtest": bt_data,
                "per_horizon": per_h_data,
                "checkpoint_npz_metrics": npz_metrics_summary,
                "rolling_3m_eval": None,
                "is_active": (r_id == active_run_id),
                "exists": ckpt_p.exists(),
            }

        seen_folders: set[Path] = set()
        seen_ids: set[str] = set()

        if self.checkpoints_dir.exists():
            for sub in sorted(self.checkpoints_dir.iterdir()):
                if not sub.is_dir():
                    continue
                try:
                    sub_resolved = sub.resolve()
                except OSError:
                    continue
                if not self._is_contained_path(sub_resolved):
                    logger.warning(
                        "Skipping checkpoint directory symlink outside checkpoints_dir: %s -> %s",
                        sub,
                        sub_resolved,
                    )
                    continue
                best_pt = sub / "patchtst_best.pt"
                ckpt_pt = sub / "patchtst_checkpoint.pt"
                pt = best_pt if best_pt.exists() else (ckpt_pt if ckpt_pt.exists() else None)
                if pt is None:
                    continue
                try:
                    pt_resolved = pt.resolve()
                except OSError:
                    continue
                if not self._is_contained_path(pt_resolved):
                    logger.warning(
                        "Skipping checkpoint file symlink outside checkpoints_dir: %s -> %s",
                        pt,
                        pt_resolved,
                    )
                    continue

                seen_folders.add(sub_resolved)
                seen_ids.add(sub.name)
                idx_match = index_by_id.get(sub.name) or (
                    index_by_ts.get(sub.name[:19]) if len(sub.name) >= 19 else None
                )
                models.append(_build_model_item(sub.name, sub_resolved, pt_resolved, idx_match))

        for r_id, r in index_by_id.items():
            if r_id in seen_ids:
                continue
            if r_id in (".", "..") or ".." in r_id or "/" in r_id or "\\" in r_id:
                logger.warning("Skipping runs_index.csv entry with invalid run_id: %r", r_id)
                continue
            raw_ckpt = (r.get("checkpoint_path") or "").strip()
            ckpt_p = Path(raw_ckpt) if raw_ckpt else (self.checkpoints_dir / r_id / "patchtst_best.pt")
            try:
                ckpt_resolved = ckpt_p.resolve()
            except OSError:
                continue
            parent_resolved = ckpt_resolved.parent
            if not self._is_contained_path(ckpt_resolved) or not self._is_contained_path(parent_resolved):
                logger.warning(
                    "Skipping runs_index.csv entry '%s' with uncontained checkpoint_path: %s",
                    r_id,
                    ckpt_p,
                )
                continue
            if ckpt_resolved.is_file() and parent_resolved not in seen_folders:
                seen_folders.add(parent_resolved)
                seen_ids.add(r_id)
                models.append(_build_model_item(r_id, parent_resolved, ckpt_resolved, r))

        if self.default_checkpoint.exists():
            root_meta = self.get_cached_ckpt_meta(self.default_checkpoint)
            root_hp = root_meta.get("hyperparameters") or {}
            root_ms = [int(m) for m in (root_hp.get("milestones") or [1, 2, 3, 5])]
            root_mt = root_hp.get("model_type", "active")
            root_res = root_hp.get("resolution")
            root_int = root_hp.get("interval")
            if root_mt == "dual_market_query" or root_res == "dual_1d_1h":
                root_resolution = "dual_1d_1h"
            elif root_int == "1h" or root_res == "1h":
                root_resolution = "1h"
            else:
                root_resolution = "1d"
            root_horizon_unit = "h" if root_resolution == "1h" else "d"

            models.insert(
                0,
                {
                    "run_id": "default",
                    "kind": "single",
                    "run_tag": "active_default",
                    "status": "completed" if root_meta.get("test_metrics") else "running",
                    "model_type": root_mt,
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
                    "badge_variant": "default",
                    "resolution": root_resolution,
                    "horizon_unit": root_horizon_unit,
                    "display_name": "Default Root Checkpoint (patchtst_best.pt)",
                    "checkpoint_path": str(self.default_checkpoint),
                    "rolling_3m_eval": None,
                    "is_active": (active_run_id == "default"),
                    "exists": True,
                },
            )

        eval_map: Dict[str, Any] = {}
        if db is not None and hasattr(db, "get_latest_evaluations_map"):
            try:
                raw_eval_map = db.get_latest_evaluations_map() or {}
                eval_map = {
                    k: self._strip_heavy_eval_fields(v)
                    for k, v in raw_eval_map.items()
                }
            except Exception as exc:
                logger.debug("Failed loading evaluations map: %s", exc)

        for m in models:
            m.setdefault("kind", "single")
            m["rolling_3m_eval"] = eval_map.get(m["run_id"])

        if db is not None and hasattr(db, "list_model_configs"):
            try:
                saved_ensembles = db.list_model_configs(kind="ensemble") or []
                for cfg in saved_ensembles:
                    cfg_id = cfg.get("config_id") or ""
                    r_3m = eval_map.get(cfg_id) if eval_map else None
                    metrics = (r_3m.get("metrics") or {}) if isinstance(r_3m, dict) else {}
                    members = cfg.get("members") or []
                    ens_item = {
                        "run_id": cfg_id,
                        "kind": "ensemble",
                        "run_tag": cfg.get("name") or cfg_id,
                        "display_name": f"⚡ Ensemble • {cfg.get('name') or cfg_id}",
                        "badge_label": f"Ensemble ({len(members)}m)",
                        "badge_variant": "ensemble",
                        "resolution": cfg.get("resolution", "1d"),
                        "horizon_unit": cfg.get("horizon_unit", "d"),
                        "milestones": cfg.get("milestones", [1, 2, 3, 5]),
                        "quantiles": cfg.get("quantiles", [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]),
                        "members": members,
                        "optimizer_mode": cfg.get("optimizer_mode", "composite_ic_calib"),
                        "notes": cfg.get("notes", ""),
                        "is_pinned": bool(cfg.get("is_pinned", False)),
                        "rolling_3m_eval": r_3m,
                        "delta_ic": metrics.get("delta_ic", metrics.get("ic_lift_vs_best_single")),
                        "test_ic": metrics.get("test_ic", metrics.get("ic")),
                        "test_dir_acc": metrics.get("test_dir_acc", metrics.get("dir_acc")),
                        "test_mae": metrics.get("test_mae", metrics.get("mae")),
                        "test_calib_mae": metrics.get("test_calib_mae", metrics.get("calib_mae")),
                        "backtest": metrics.get("backtest"),
                        "per_horizon": metrics.get("per_horizon"),
                        "is_active": (cfg_id == active_run_id),
                        "status": "completed",
                        "exists": True,
                    }
                    models.append(ens_item)
            except Exception as exc:
                logger.debug("Failed listing saved ensembles from db: %s", exc)

        return models

    def get_model_detail(
        self,
        run_id: str,
        active_run_id: Optional[str] = None,
        db: Any = None,
        evaluations_limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Returns full summary, history, backtest/npz metadata, and report for a model run."""
        clean_id = (run_id or "").strip()
        if not clean_id:
            clean_id = active_run_id or "default"

        if db is not None and hasattr(db, "get_model_config"):
            try:
                cfg = db.get_model_config(clean_id)
                if cfg is not None:
                    db_limit = (
                        20
                        if evaluations_limit is None
                        else max(0, int(evaluations_limit))
                    )
                    raw_evals = (
                        db.get_model_evaluations(clean_id, limit=db_limit)
                        if hasattr(db, "get_model_evaluations")
                        else []
                    )
                    evals = [self._strip_heavy_eval_fields(e) for e in (raw_evals or [])]
                    latest_eval = evals[0] if evals else None
                    metrics = (
                        (latest_eval.get("metrics") or {})
                        if isinstance(latest_eval, dict)
                        else {}
                    )
                    members = cfg.get("members") or []
                    return {
                        "ok": True,
                        "exists": True,
                        "run_id": clean_id,
                        "kind": "ensemble",
                        "run_tag": cfg.get("name") or clean_id,
                        "display_name": f"⚡ Ensemble • {cfg.get('name') or clean_id}",
                        "badge_label": f"Ensemble ({len(members)}m)",
                        "badge_variant": "ensemble",
                        "resolution": cfg.get("resolution", "1d"),
                        "horizon_unit": cfg.get("horizon_unit", "d"),
                        "milestones": cfg.get("milestones", [1, 2, 3, 5]),
                        "quantiles": cfg.get(
                            "quantiles", [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
                        ),
                        "members": members,
                        "optimizer_mode": cfg.get("optimizer_mode", "composite_ic_calib"),
                        "notes": cfg.get("notes", ""),
                        "is_pinned": bool(cfg.get("is_pinned", False)),
                        "rolling_3m_eval": latest_eval,
                        "evaluations_history": evals,
                        "metrics": metrics,
                        "equity_curves": (
                            latest_eval.get("equity_curves")
                            if isinstance(latest_eval, dict)
                            else None
                        ),
                        "is_active": (clean_id == active_run_id),
                        "summary": {
                            "run_id": clean_id,
                            "kind": "ensemble",
                            "architecture": {
                                "model_type": "ensemble",
                                "resolution": cfg.get("resolution", "1d"),
                                "milestones": cfg.get("milestones", [1, 2, 3, 5]),
                                "quantiles": cfg.get(
                                    "quantiles",
                                    [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95],
                                ),
                                "members": members,
                            },
                            "test_evaluation": metrics,
                        },
                        "history": [],
                    }
            except Exception as exc:
                logger.debug("Failed getting ensemble config from db: %s", exc)

        if clean_id in ("default", "root"):
            folder = self.checkpoints_dir
            ckpt_path = self.default_checkpoint
        else:
            if ".." in clean_id or clean_id.startswith("/") or clean_id.startswith("\\"):
                return {"ok": False, "exists": False, "error": f"Model run '{run_id}' not found"}

            try:
                folder = self.resolve_run_folder(clean_id)
            except (FileNotFoundError, ValueError):
                return {"ok": False, "exists": False, "error": f"Model run '{run_id}' not found"}

            try:
                ckpt_path = self.resolve_checkpoint_path(clean_id)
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
                logger.warning("Failed loading run_summary.json: %s", exc)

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

        has_checkpoint = ckpt_path.exists() and self._is_contained_path(
            ckpt_path, allow_default=(clean_id in ("", "default", "root", "root_default"))
        )
        summary_data, npz_info, extrap_data = self.enrich_and_normalize_summary(
            clean_id, folder, ckpt_path, raw_summary
        )

        if summary_data.get("best_epoch") is None and history_rows:
            for hr in history_rows:
                if str(hr.get("is_best", "")).lower() in ("true", "1") and hr.get("epoch"):
                    try:
                        summary_data["best_epoch"] = int(hr["epoch"])
                    except Exception:
                        pass

        champ_info = DESIGNATED_BEST_CHECKPOINTS.get(clean_id) or DESIGNATED_BEST_CHECKPOINTS.get(folder.name)

        arch = summary_data.get("architecture") or {}
        res_val = arch.get("resolution")
        int_val = arch.get("interval")
        mt_val = arch.get("model_type")
        if mt_val == "dual_market_query" or res_val == "dual_1d_1h":
            resolution = "dual_1d_1h"
        elif int_val == "1h" or res_val == "1h":
            resolution = "1h"
        else:
            resolution = "1d"
        horizon_unit = "h" if resolution == "1h" else "d"
        badge_variant = compute_badge_variant(
            clean_id,
            summary_data.get("run_tag", ""),
            champ_info,
            arch.get("milestones") or [],
            model_type=mt_val,
            resolution=resolution,
            kind="single",
        )

        r_3m = None
        evals_history: List[Dict[str, Any]] = []
        if db is not None:
            if hasattr(db, "get_model_evaluations"):
                try:
                    db_limit = (
                        25
                        if evaluations_limit is None
                        else max(0, int(evaluations_limit))
                    )
                    s_evals = db.get_model_evaluations(clean_id, limit=db_limit) or []
                    evals_history = [self._strip_heavy_eval_fields(e) for e in s_evals]
                    if evals_history:
                        r_3m = evals_history[0]
                except Exception:
                    pass
            if r_3m is None and hasattr(db, "get_latest_evaluations_map"):
                try:
                    raw_r3m = db.get_latest_evaluations_map().get(clean_id)
                    r_3m = self._strip_heavy_eval_fields(raw_r3m)
                    if r_3m is not None and not evals_history:
                        evals_history = [r_3m]
                except Exception:
                    pass

        npz_full = self.inspect_test_predictions_npz(
            folder, {**(summary_data.get("training_hyperparameters") or {}), **arch}
        )
        npz_synth_eval: Optional[Dict[str, Any]] = None
        if isinstance(npz_full, dict) and isinstance(npz_full.get("_synthesized_eval"), dict):
            npz_synth_eval = dict(npz_full["_synthesized_eval"])
            npz_synth_eval["config_id"] = clean_id
            sm = dict(npz_synth_eval.get("metrics") or {})
            t_ev = summary_data.get("test_evaluation") or {}
            for alias_k in ("test_ic", "ic", "test_dir_acc", "test_mae", "test_calib_mae"):
                if t_ev.get(alias_k) is not None and sm.get(alias_k) is None:
                    sm[alias_k] = t_ev[alias_k]
            npz_synth_eval["metrics"] = sm
            evals_history.append(npz_synth_eval)

        active_eval = evals_history[0] if evals_history else r_3m

        return {
            "ok": True,
            "run_id": clean_id,
            "kind": "single",
            "checkpoint_path": str(ckpt_path),
            "exists": has_checkpoint,
            "is_active": (clean_id == active_run_id),
            "champion_role": champ_info["role"] if champ_info else None,
            "champion_description": champ_info["description"] if champ_info else None,
            "is_recommended": bool(champ_info),
            "badge_variant": badge_variant,
            "resolution": resolution,
            "horizon_unit": horizon_unit,
            "has_test_predictions": bool(npz_info),
            "has_extrapolation": bool(extrap_data),
            "test_predictions_summary": npz_info,
            "extrapolation": extrap_data,
            "summary": summary_data,
            "report_txt": report_txt,
            "history_rows": history_rows,
            "rolling_3m_eval": r_3m,
            "active_evaluation": active_eval,
            "evaluations_history": evals_history,
            "checkpoint_npz_eval": npz_synth_eval,
            "equity_curves": (
                active_eval.get("equity_curves") if isinstance(active_eval, dict) else None
            ),
        }

    @staticmethod
    def _strip_heavy_eval_fields(ev: Any) -> Any:
        """Strips large ticker_diagnostics_summary blobs from catalog/detail evaluation payloads."""
        if not isinstance(ev, dict):
            return ev
        metrics = ev.get("metrics")
        if isinstance(metrics, dict) and "ticker_diagnostics_summary" in metrics:
            ev_copy = dict(ev)
            has_summary = bool(metrics.get("ticker_diagnostics_summary"))
            m_copy = {k: v for k, v in metrics.items() if k != "ticker_diagnostics_summary"}
            m_copy["has_ticker_diagnostics_summary"] = has_summary
            ev_copy["metrics"] = m_copy
            return ev_copy
        return ev

    def get_model_evaluations_history(
        self,
        run_id: str,
        active_run_id: Optional[str] = None,
        db: Any = None,
        limit: Optional[int] = 25,
    ) -> Dict[str, Any]:
        """Returns stored SQLite evaluations plus any synthesized checkpoint NPZ evaluation."""
        effective_limit: Optional[int] = None if limit is None else max(0, int(limit))
        detail = self.get_model_detail(
            run_id=run_id,
            active_run_id=active_run_id,
            db=db,
            evaluations_limit=effective_limit,
        )
        if not detail.get("ok"):
            return detail
        evals = list(detail.get("evaluations_history") or [])
        if effective_limit is not None:
            evals = evals[:effective_limit]
        return {
            "ok": True,
            "run_id": detail.get("run_id"),
            "kind": detail.get("kind", "single"),
            "count": len(evals),
            "evaluations": evals,
        }
