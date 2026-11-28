"""JSON serialization and data sanitization utilities for Stock_app.

Provides unified sanitization across database persistence, API responses,
and model outputs, replacing NaN/infinite float values with None and converting
numpy and pandas types into standard JSON-compliant primitives.
"""

from __future__ import annotations

from datetime import date, datetime
import json
import math
from typing import Any

import numpy as np
import pandas as pd


def sanitize_for_json(obj: Any) -> Any:
    """Recursively sanitize data structures for standard JSON serialization.

    - Converts non-finite floats (NaN, Inf, -Inf) to None.
    - Recursively traverses dicts, lists, tuples, and sets.
    - Converts numpy scalars and arrays to native Python types.
    - Handles pandas timestamps, datetime/date objects, and pandas NA/NaT.
    """
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(v) for v in obj.tolist()]
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    if isinstance(obj, (datetime, date, pd.Timestamp)):
        return obj.isoformat()
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return sanitize_for_json(obj.item())
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(getattr(obj, "tolist")):
        try:
            return sanitize_for_json(obj.tolist())
        except Exception:
            pass
    return obj


def safe_json_dumps(obj: Any) -> str:
    """Serializes object to strict JSON with allow_nan=False after sanitization."""
    sanitized = sanitize_for_json(obj)
    return json.dumps(sanitized, ensure_ascii=False, allow_nan=False)


def safe_json_bytes(obj: Any) -> bytes:
    """Serializes object to UTF-8 encoded JSON bytes with allow_nan=False."""
    return safe_json_dumps(obj).encode("utf-8")
