"""JSON serialization and data sanitization utilities for Stock_app.

Provides unified sanitization across database persistence, API responses,
and model outputs, replacing NaN/infinite float values with None and converting
numpy and pandas types into standard JSON-compliant primitives.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
import json
import math
from pathlib import Path
from typing import Any, Optional, Set

import numpy as np
import pandas as pd


def sanitize_for_json(obj: Any, _seen: Optional[Set[int]] = None) -> Any:
    """Recursively sanitize data structures for standard JSON serialization.

    - Converts non-finite floats (NaN, Inf, -Inf) to None.
    - Recursively traverses dicts, lists, tuples, and sets with cycle detection.
    - Converts Path, Decimal, bytes, numpy scalars/arrays, and pandas timestamps/NA.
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
    if isinstance(obj, Decimal):
        try:
            val = float(obj)
            return val if math.isfinite(val) else None
        except (ValueError, OverflowError):
            return None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, dict):
        obj_id = id(obj)
        seen = _seen if _seen is not None else set()
        if obj_id in seen:
            return "<circular>"
        seen.add(obj_id)
        try:
            return {str(k): sanitize_for_json(v, seen) for k, v in obj.items()}
        finally:
            seen.discard(obj_id)
    if isinstance(obj, (list, tuple, set)):
        obj_id = id(obj)
        seen = _seen if _seen is not None else set()
        if obj_id in seen:
            return "<circular>"
        seen.add(obj_id)
        try:
            return [sanitize_for_json(v, seen) for v in obj]
        finally:
            seen.discard(obj_id)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist(), _seen)
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    if isinstance(obj, (datetime, date, pd.Timestamp)):
        return obj.isoformat()
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return sanitize_for_json(obj.item(), _seen)
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(getattr(obj, "tolist")):
        try:
            return sanitize_for_json(obj.tolist(), _seen)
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
