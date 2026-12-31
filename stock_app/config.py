"""Configuration for Stock_app web application.

Connects to the external ML_stock repository without modifying it, while keeping
all Stock_app state (predictions, screening runs, screen hits) in an isolated
local SQLite database.
"""

from __future__ import annotations

import inspect
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int, min_val: int, max_val: int) -> int:
    """Parses a bounded integer environment variable with safe fallback."""
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        val = int(str(raw).strip())
    except ValueError:
        logger.warning(
            "Invalid integer for %s=%r; falling back to default %d",
            name,
            raw,
            default,
        )
        return default
    if val < min_val or val > max_val:
        logger.warning(
            "Out-of-range value for %s=%d (expected [%d, %d]); falling back to default %d",
            name,
            val,
            min_val,
            max_val,
            default,
        )
        return default
    return val


def filter_supported_kwargs(
    fn: Callable[..., Any],
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    """Filters kwargs to those accepted by `fn` using inspect.signature.

    Preserves compatibility with legacy/stub callables that omit newer optional
    parameters without wrapping the invocation in `except TypeError`.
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

# Mitigate CUDA reserved-but-unallocated memory fragmentation when sharing GPU with training jobs
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Base directory of Stock_app (repo root)
APP_DIR: Path = Path(__file__).resolve().parent.parent

# Static frontend assets directory
STATIC_DIR: Path = APP_DIR / "static"

# Path to the external ML_stock repository (defaults to sibling ML_stock directory)
ML_STOCK_DIR: Path = Path(
    os.environ.get("ML_STOCK_DIR", str(APP_DIR.parent / "ML_stock"))
).resolve()

# ML_stock resource paths (accessed via ML_stock modules / data_loader.py)
ML_STOCK_DATA_DIR: Path = Path(
    os.environ.get("ML_STOCK_DATA_DIR", str(ML_STOCK_DIR / "data" / "raw"))
).resolve()

ML_STOCK_CONFIG_DIR: Path = Path(
    os.environ.get(
        "ML_STOCK_CONFIG_DIR", str(ML_STOCK_DIR / "configs" / "universes")
    )
).resolve()

ML_STOCK_CHECKPOINT: Path = Path(
    os.environ.get(
        "ML_STOCK_CHECKPOINT",
        str(ML_STOCK_DIR / "checkpoints" / "patchtst_best.pt"),
    )
).resolve()

ML_STOCK_CHECKPOINTS_DIR: Path = Path(
    os.environ.get(
        "ML_STOCK_CHECKPOINTS_DIR",
        str(ML_STOCK_DIR / "checkpoints"),
    )
).resolve()

# Stock_app internal database path
DATA_DIR: Path = APP_DIR / "data"
# DO NOT call DATA_DIR.mkdir(...) at module import time!
DB_PATH: Path = Path(
    os.environ.get("STOCK_APP_DB_PATH", str(DATA_DIR / "stock_app.db"))
).resolve()

# Web server configuration
HOST: str = os.environ.get("STOCK_APP_HOST", "127.0.0.1")
PORT: int = _env_int("STOCK_APP_PORT", 8050, 1, 65535)

# Compute device preference ("auto", "cuda", or "cpu")
STOCK_APP_DEVICE: str = os.environ.get("STOCK_APP_DEVICE", "auto").strip().lower()

# Maximum number of models to cache in GPU memory concurrently
STOCK_APP_MAX_GPU_MODELS: int = _env_int("STOCK_APP_MAX_GPU_MODELS", 6, 1, 64)

# Designated best completed checkpoints in ML_stock
CHAMPION_RUN_ID: str = os.environ.get(
    "STOCK_APP_CHAMPION_RUN_ID",
    "2026-11-10_17-03-05_15y_20feat_m1235_ic_e65",
)

DESIGNATED_BEST_CHECKPOINTS: dict[str, dict[str, str]] = {
    "2026-11-10_17-03-05_15y_20feat_m1235_ic_e65": {
        "role": "Overall Champion (m1235)",
        "short_badge": "★ Champion m1235",
        "description": "Best overall Test IC (+0.0761), 2d IC (+0.0939), Calibration MAE (0.65%), and 63d Top-5 Backtest (+36.49% 1d, +30.72% 2d)",
    },
    "2026-11-10_21-31-58_15y_20feat_m1235_ic_.094-2d": {
        "role": "Overall Champion Eval Copy (m1235)",
        "short_badge": "★ Champion Eval",
        "description": "Evaluation copy of Overall Champion m1235 (2d IC +0.0939, +36.49% 1d / +30.72% 2d Backtest)",
    },
    "2026-11-14_13-58-28_15y_20feat_m1235_broad_ic": {
        "role": "Best 1d / Broad Context (K=256)",
        "short_badge": "★ Best 1d (K=256)",
        "description": "Best Combined Score (0.008865), Best 1d IC (+0.0490), Best 1d Hit Rate (51.31%), and 65.1% 5d Backtest Win Rate",
    },
    "2026-11-12_02-07-55_15y_20feat_m1235_deep_ic": {
        "role": "Best 5d / Deep 8L Encoder",
        "short_badge": "★ Best 5d (8L)",
        "description": "Deep 8-layer encoder; Best 5d IC (+0.0843) and 61.9% 2d Backtest Win Rate",
    },
    "2026-11-11_16-50-28_15y_20feat_m1235_extended_ic": {
        "role": "Extended 2L Heads (m1235)",
        "short_badge": "2L Heads m1235",
        "description": "2-layer short & long anchor heads on m1235 (+0.0417 Mean IC, +21.87% 1d Backtest)",
    },
    "2026-11-05_19-13-29_15y_20feat_headsync_ic_60ep": {
        "role": "Best 20d Horizon (m12520)",
        "short_badge": "★ Best 20d (m12520)",
        "description": "Best [1, 2, 5, 20]-day 20-feature model (Val Dir Acc 52.61%, 20d IC +0.0412)",
    },
    "2026-10-22_02-05-49_15y_20feat_headsyncv2": {
        "role": "Runner-Up 20d Horizon (m12520)",
        "short_badge": "m12520 v2",
        "description": "[1, 2, 5, 20]-day 20-feature headsync v2 (Test IC +0.0379)",
    },
}
